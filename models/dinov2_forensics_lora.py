"""LoRA-adapted DINOv2 baseline for the matched 448-pixel comparison."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from peft import LoraConfig, inject_adapter_in_model

try:
    from IMDLBenCo.registry import MODELS

    def _register(cls):
        return MODELS.register_module()(cls)
except ImportError:

    def _register(cls):
        return cls


@_register
class DINOv2ForensicsLoRA(nn.Module):
    """DINOv2 counterpart of :class:`DINOv3ForensicsLoRA`.

    The comparison keeps adaptation, readout, loss, optimizer, training data,
    and effective batch size fixed.  A 448x448 input is divisible by both the
    DINOv2 patch size (14) and the DINOv3 patch size (16).
    """

    def __init__(
        self,
        dinov2_repo_path: str,
        dinov2_weights_path: str,
        dinov2_model_type: str = "dinov2_vitl14",
        image_size: int = 448,
        edge_lambda: float = 20.0,
        lora_rank: int = 32,
        lora_alpha: float = 64.0,
        decoder_type: str = "conv3",
    ):
        super().__init__()
        self.image_size = image_size
        self.edge_lambda = edge_lambda
        self.decoder_type = decoder_type.lower()

        feat_dim_map = {
            "dinov2_vits14": 384,
            "dinov2_vitb14": 768,
            "dinov2_vitl14": 1024,
        }
        self.feat_dim = feat_dim_map.get(dinov2_model_type)
        if self.feat_dim is None:
            raise ValueError(
                f"Unsupported dinov2_model_type: {dinov2_model_type}. "
                f"Choose from {list(feat_dim_map.keys())}"
            )
        if image_size % 14 != 0:
            raise ValueError("DINOv2 image_size must be divisible by patch size 14")
        if self.decoder_type not in {"conv3", "linear"}:
            raise ValueError(
                f"Unsupported decoder_type: {decoder_type}. "
                "Choose from ['conv3', 'linear']"
            )
        if lora_rank <= 0:
            raise ValueError("lora_rank must be positive")

        # Construct from the pinned local repository and load the locked file
        # directly.  The upstream hub loader converts paths to ``file://`` URLs,
        # whose cache lookup can otherwise substitute a same-named TORCH_HOME
        # checkpoint for the configured file.
        weights_path = Path(dinov2_weights_path).expanduser().resolve()
        if not weights_path.is_file():
            raise FileNotFoundError(f"DINOv2 weights not found: {weights_path}")
        self.backbone = torch.hub.load(
            dinov2_repo_path,
            dinov2_model_type,
            source="local",
            pretrained=False,
        )
        backbone_state = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True,
        )
        self.backbone.load_state_dict(backbone_state, strict=True)
        for param in self.backbone.parameters():
            param.requires_grad = False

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
            self.seg_head = nn.Sequential(nn.Conv2d(self.feat_dim, 1, 1))

        self.BCE_loss = nn.BCEWithLogitsLoss()
        self._init_seg_head()

    def _init_seg_head(self):
        for module in self.seg_head.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def _logits(self, image: torch.Tensor) -> torch.Tensor:
        features = self.backbone.get_intermediate_layers(
            image, n=1, reshape=True, norm=True
        )[0]
        logits = self.seg_head(features)
        return F.interpolate(
            logits,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )

    def predict(self, image: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits = self._logits(image)
        return torch.sigmoid(logits)

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, **kwargs) -> "DINOv2ForensicsLoRA":
        model = cls(**kwargs)
        state = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state.get("model", state))
        model.eval()
        return model

    def forward(self, image, mask, label, edge_mask=None, **kwargs):
        logits = self._logits(image)
        predict_loss = self.BCE_loss(logits, mask)
        edge_loss = torch.tensor(0.0, device=image.device)
        combined_loss = predict_loss
        if edge_mask is not None and self.edge_lambda != 0:
            edge_loss = F.binary_cross_entropy_with_logits(
                input=logits, target=mask, weight=edge_mask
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
