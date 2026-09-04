"""
DINOv3ForensicsLoRA — LoRA-adapted DINOv3 for image manipulation localization.

Paper: "DINOv3 Beats Specialized Detectors: A Simple Foundation Model Baseline
        for Image Forensics"

Architecture:
  - DINOv3 ViT backbone (frozen, optionally with LoRA matrices)
  - LoRA, when enabled, is injected into QKV projections of every attention block
  - 3-conv or linear segmentation readout

Requires: torch, peft
Optional:  imdlbenco (for training only — install with: pip install imdlbenco)
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from peft import LoraConfig, inject_adapter_in_model

try:
    from IMDLBenCo.registry import MODELS
    def _register(cls): return MODELS.register_module()(cls)
except ImportError:
    def _register(cls): return cls


@_register
class DINOv3ForensicsLoRA(nn.Module):
    def __init__(
        self,
        dinov3_repo_path: str,
        dinov3_weights_path: str,
        dinov3_model_type: str = "dinov3_vitl16",
        image_size: int = 512,
        edge_lambda: float = 20.0,
        lora_rank: int = 32,
        lora_alpha: float = 64.0,
        adaptation: str = "lora",
        decoder_type: str = "conv3",
    ):
        """DINOv3 with LoRA fine-tuning on backbone attention QKV layers.

        Args:
            dinov3_repo_path: Path to local DINOv3 repo (for torch.hub.load).
            dinov3_weights_path: Path to .pth pretrained weights file.
            dinov3_model_type: One of dinov3_vits16, dinov3_vitb16, dinov3_vitl16.
            image_size: Input image size (must be divisible by 16).
            edge_lambda: Weight for edge-aware loss term.
            lora_rank: LoRA rank r. Best results: r=32 for ViT-L (9.0M trainable params).
            lora_alpha: LoRA scaling factor alpha (typically 2*rank).
            adaptation: ``lora`` for the released model or ``frozen`` for a
                frozen-backbone feature baseline.
            decoder_type: ``conv3`` for the released head or ``linear`` for a
                single 1x1-convolution readout.
        """
        super().__init__()
        self.image_size = image_size
        self.edge_lambda = edge_lambda
        self.adaptation = adaptation.lower()
        self.decoder_type = decoder_type.lower()

        if self.adaptation not in {"lora", "frozen"}:
            raise ValueError(
                f"Unsupported adaptation: {adaptation}. Choose from ['lora', 'frozen']"
            )
        if self.decoder_type not in {"conv3", "linear"}:
            raise ValueError(
                f"Unsupported decoder_type: {decoder_type}. "
                "Choose from ['conv3', 'linear']"
            )

        feat_dim_map = {
            "dinov3_vits16": 384,
            "dinov3_vitb16": 768,
            "dinov3_vitl16": 1024,
        }
        self.feat_dim = feat_dim_map.get(dinov3_model_type)
        if self.feat_dim is None:
            raise ValueError(
                f"Unsupported dinov3_model_type: {dinov3_model_type}. "
                f"Choose from {list(feat_dim_map.keys())}"
            )

        # Build the architecture from the pinned local repository, then read the
        # locked checkpoint path ourselves.  Passing a local path as ``weights``
        # to the upstream hub entrypoint routes through
        # ``load_state_dict_from_url(file://...)`` and can silently reuse a
        # same-named file in TORCH_HOME instead of consuming this exact file.
        weights_path = Path(dinov3_weights_path).expanduser().resolve()
        if not weights_path.is_file():
            raise FileNotFoundError(f"DINOv3 weights not found: {weights_path}")
        self.backbone = torch.hub.load(
            dinov3_repo_path,
            dinov3_model_type,
            source="local",
            pretrained=False,
        )
        backbone_state = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True,
        )
        self.backbone.load_state_dict(backbone_state, strict=True)

        # Freeze the pretrained backbone.  The released configuration then
        # injects trainable LoRA matrices into all QKV projections; the
        # ``frozen`` ablation deliberately leaves the backbone untouched.
        for name, param in self.backbone.named_parameters():
            param.requires_grad = False

        if self.adaptation == "lora":
            if lora_rank <= 0:
                raise ValueError("lora_rank must be positive when adaptation='lora'")
            lora_config = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                target_modules=["qkv"],
                lora_dropout=0.0,
                bias="none",
            )
            self.backbone = inject_adapter_in_model(lora_config, self.backbone)
            for name, param in self.backbone.named_parameters():
                param.requires_grad = "lora_" in name

        if self.decoder_type == "conv3":
            # Released head: feat_dim → feat_dim/2 → feat_dim/4 → 1.
            self.seg_head = nn.Sequential(
                nn.Conv2d(self.feat_dim, self.feat_dim // 2, 3, padding=1),
                nn.BatchNorm2d(self.feat_dim // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.feat_dim // 2, self.feat_dim // 4, 3, padding=1),
                nn.BatchNorm2d(self.feat_dim // 4),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.feat_dim // 4, 1, 1),
            )
        else:
            # Strict linear probe over the final normalized patch tokens.
            self.seg_head = nn.Sequential(nn.Conv2d(self.feat_dim, 1, 1))

        self.BCE_loss = nn.BCEWithLogitsLoss()
        self._init_seg_head()

    def _init_seg_head(self):
        for m in self.seg_head.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def train(self, mode: bool = True):
        """Keep the backbone deterministic in the frozen-feature ablation."""
        super().train(mode)
        if self.adaptation == "frozen":
            self.backbone.eval()
        return self

    def predict(self, image: torch.Tensor) -> torch.Tensor:
        """Inference only — returns sigmoid probability mask (B, 1, H, W)."""
        with torch.no_grad():
            features = self.backbone.get_intermediate_layers(
                image, n=1, reshape=True, norm=True
            )[0]
            logits = self.seg_head(features)
            logits = F.interpolate(
                logits, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            )
        return torch.sigmoid(logits)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, **kwargs) -> "DINOv3ForensicsLoRA":
        """Load model from a saved checkpoint.

        Args:
            checkpoint_path: Path to .pth checkpoint file.
            **kwargs: Constructor args (dinov3_repo_path, dinov3_weights_path, etc.)
        Returns:
            Model in eval mode with loaded weights.
        """
        model = cls(**kwargs)
        state = torch.load(checkpoint_path, map_location="cpu")
        sd = state.get("model", state)
        model.load_state_dict(sd)
        model.eval()
        return model

    def forward(self, image, mask, label, edge_mask=None, **kwargs):
        """IMDLBenCo training forward pass. Returns loss dict."""
        features = self.backbone.get_intermediate_layers(
            image, n=1, reshape=True, norm=True
        )[0]  # (B, feat_dim, H/16, W/16)

        logits = self.seg_head(features)
        logits = F.interpolate(
            logits, size=(self.image_size, self.image_size),
            mode="bilinear", align_corners=False,
        )

        predict_loss = self.BCE_loss(logits, mask)
        combined_loss = predict_loss
        edge_loss = torch.tensor(0.0, device=image.device)

        if edge_mask is not None and self.edge_lambda != 0:
            edge_loss = F.binary_cross_entropy_with_logits(
                input=logits, target=mask, weight=edge_mask,
            ) * self.edge_lambda
            combined_loss = predict_loss + edge_loss

        pred_mask = torch.sigmoid(logits)

        return {
            "backward_loss": combined_loss,
            "pred_mask": pred_mask,
            "pred_label": None,
            "visual_loss": {
                "predict_loss": predict_loss,
                "edge_loss": edge_loss,
                "combined_loss": combined_loss,
            },
            "visual_image": {"pred_mask": pred_mask},
        }
