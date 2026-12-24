<a name="dinov3-iml"></a>
<p align="center">
  <a href="https://openreview.net/forum?id=0t8YwHS01y"><img src="assets/dinov3-iml.svg" width="100%" alt="DINOv3-IML · Image Manipulation Localization · Accepted at ICLR 2027"></a>
</p>

<h2 align="center">[ICLR 2027] DINOv3 Beats Specialized Detectors:<br>Revisiting Image Manipulation Localization<br>from a Foundation Model Perspective</h2>

<p align="center">
  <a href="https://irennnne.github.io/">Jieming&nbsp;Yu</a><sup>*</sup> &nbsp;·&nbsp;
  <a href="https://ma.xiaochen.world/">Xiaochen&nbsp;Ma</a><sup>*</sup> &nbsp;·&nbsp;
  <a href="https://github.com/LCJKwan">Leong&nbsp;Chit&nbsp;Jeff&nbsp;Kwan</a> &nbsp;·&nbsp;
  <a href="https://cse.hkust.edu.hk/~achung/">Albert&nbsp;Chung</a><br>
  <sup>*</sup> Equal contribution
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=0t8YwHS01y"><strong>OpenReview ↗</strong></a> &nbsp; · &nbsp;
  <a href="#quick-start"><strong>Quick start</strong></a> &nbsp; · &nbsp;
  <a href="#pretrained-weights"><strong>Weights</strong></a> &nbsp; · &nbsp;
  <a href="#results"><strong>Results</strong></a> &nbsp; · &nbsp;
  <a href="#training"><strong>Training</strong></a> &nbsp; · &nbsp;
  <a href="#citation"><strong>BibTeX</strong></a>
</p>

<p align="center">
  <img src="assets/teaser_input.jpg" width="46%" alt="A penguin spliced into a room">
  &nbsp;
  <img src="assets/teaser_mask.png" width="46%" alt="Predicted mask showing the penguin in white">
  <br><em>The penguin was spliced into the scene. DINOv3-IML marks the edited pixels in white.</em>
</p>

**DINOv3-IML** localizes edits such as splicing, copy-move and object removal. We freeze the pretrained DINOv3 weights, add LoRA to the attention layers and train a three-layer convolutional head to predict a mask. On ViT-L/16, the rank-32 model trains just **9.1M parameters**.

## Results

| Protocol | ViT-L/16 | Mean pixel F1 | Best prior in the paper | Gain |
|:--|:--|--:|:--|--:|
| CAT-Net · 4 datasets | LoRA r=32 | **0.847** | IML-ViT · 0.725 | **+12.2 pts** |
| MVSS-Net · 5 datasets | LoRA r=64 | **0.774** | TruFor · 0.530 | **+24.4 pts** |

We threshold predictions at 0.5, average pixel F1 over images within each dataset, then weight each dataset equally. Following the IMDL-BenCo protocol, we report the checkpoint with the highest mean F1 across each protocol’s target benchmarks.

<details>
<summary><strong>CAT-Net</strong> · All methods and per-dataset scores</summary>

Training uses CASIAv2, FantasticReality, IMD2020 and TampCOCO. DINOv3-IML uses 512 × 512 inputs. IML-ViT uses 1024 × 1024.

| Group | Method | CASIAv1 | Columbia | NIST16 | Coverage | Avg F1 |
|---|---|---:|---:|---:|---:|---:|
| Prior | MVSS-Net | 0.583 | 0.740 | 0.336 | 0.486 | 0.536 |
| Prior | PSCC-Net | 0.630 | 0.884 | 0.346 | 0.448 | 0.577 |
| Prior | CAT-Net | 0.808 | 0.915 | 0.252 | 0.427 | 0.601 |
| Prior | TruFor | 0.818 | 0.885 | 0.348 | 0.457 | 0.627 |
| Prior | Mesorch | 0.840 | 0.890 | 0.392 | 0.586 | 0.677 |
| Prior | IML-ViT | 0.795 | **0.948** | 0.501 | 0.654 | 0.725 |
| ViT-S | LoRA r=32 | 0.787 | 0.923 | 0.462 | 0.646 | 0.704 |
| ViT-S | LoRA r=64 | 0.803 | 0.918 | 0.457 | 0.671 | 0.712 |
| ViT-S | Full fine-tuning | 0.704 | 0.887 | 0.400 | 0.531 | 0.630 |
| ViT-B | LoRA r=32 | 0.840 | 0.938 | 0.565 | 0.715 | 0.764 |
| ViT-B | LoRA r=64 | 0.863 | 0.904 | 0.570 | 0.784 | 0.780 |
| ViT-B | Full fine-tuning | 0.815 | 0.918 | 0.518 | 0.652 | 0.726 |
| ViT-L | LoRA r=32 | 0.907 | 0.941 | **0.636** | **0.905** | **0.847** |
| ViT-L | LoRA r=64 | **0.908** | 0.927 | 0.633 | 0.882 | 0.837 |
| ViT-L | Full fine-tuning | 0.882 | 0.938 | 0.616 | 0.866 | 0.826 |

</details>

<details>
<summary><strong>MVSS-Net</strong> · All methods and per-dataset scores</summary>

Training uses only the 5,123 manipulated images from CASIAv2. IMD2020 joins the four test datasets above.

| Group | Method | Coverage | Columbia | NIST16 | CASIAv1 | IMD2020 | Avg F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Prior | Mantra-Net | 0.090 | 0.243 | 0.104 | 0.125 | 0.055 | 0.123 |
| Prior | ObjectFormer | 0.294 | 0.336 | 0.173 | 0.429 | 0.173 | 0.281 |
| Prior | PSCC-Net | 0.231 | 0.604 | 0.214 | 0.378 | 0.235 | 0.333 |
| Prior | NCL-IML | 0.225 | 0.446 | 0.260 | 0.502 | 0.237 | 0.334 |
| Prior | MVSS-Net | 0.259 | 0.386 | 0.246 | 0.534 | 0.279 | 0.341 |
| Prior | CAT-Net | 0.296 | 0.584 | 0.269 | 0.581 | 0.273 | 0.401 |
| Prior | IML-ViT | 0.435 | 0.780 | 0.331 | 0.721 | 0.327 | 0.519 |
| Prior | TruFor | 0.419 | 0.865 | 0.324 | 0.721 | 0.322 | 0.530 |
| ViT-S | LoRA r=32 | 0.363 | 0.646 | 0.324 | 0.622 | 0.346 | 0.460 |
| ViT-S | LoRA r=64 | 0.403 | 0.721 | 0.343 | 0.672 | 0.373 | 0.502 |
| ViT-S | Full fine-tuning | 0.154 | 0.364 | 0.189 | 0.209 | 0.186 | 0.221 |
| ViT-B | LoRA r=32 | 0.211 | 0.443 | 0.256 | 0.543 | 0.296 | 0.350 |
| ViT-B | LoRA r=64 | 0.545 | 0.820 | 0.465 | 0.761 | 0.475 | 0.613 |
| ViT-B | Full fine-tuning | 0.163 | 0.136 | 0.093 | 0.078 | 0.082 | 0.110 |
| ViT-L | LoRA r=32 | **0.822** | **0.943** | 0.589 | 0.867 | 0.628 | 0.770 |
| ViT-L | LoRA r=64 | 0.820 | 0.915 | **0.621** | **0.873** | **0.641** | **0.774** |
| ViT-L | Full fine-tuning | 0.679 | 0.842 | 0.532 | 0.852 | 0.499 | 0.681 |

</details>

<details>
<summary><strong>Visual comparison</strong> · Ground truth and six LoRA variants</summary>

![CAT-Net test images, reference masks and predictions from ViT-S, ViT-B and ViT-L at LoRA ranks 32 and 64](assets/cat_lora_samples.png)

Look at the two cereal boxes in the last row. Several models also flag the box on the left. Both ViT-L variants isolate the edited box on the right more closely.

</details>

## Architecture

![DINOv3 with LoRA on QKV projections and a three-layer convolutional mask decoder](assets/architecture.png)

LoRA adapts the query, key and value projections in each attention block. The [decoder](models/dinov3_forensics_lora.py) takes the final patch grid, applies two 3 × 3 convolutions with batch normalization and ReLU, then a 1 × 1 projection. We upsample the logits to the model input size before applying sigmoid.

### What changes with LoRA?

![Five examples with ground-truth contours, frozen and adapted feature maps, and score distributions for edited and unedited patches](assets/shared-readout.webp)

The white outlines mark the edits. For each encoder, we use the same scoring rule across images to measure how closely each patch matches the direction from unedited to edited features. With frozen features, the two score distributions overlap. After adaptation, edited patches stand out in red against the blue background.

## Quick start

Run the included penguin example with **ViT-L/16 · LoRA r=32**. Standalone inference works without IMDL-BenCo.

```bash
git clone https://github.com/Irennnne/DINOv3-IML.git
cd DINOv3-IML
git clone https://github.com/facebookresearch/dinov3.git ../dinov3
python -m pip install -r requirements.txt
mkdir -p checkpoints
```

Download both weight files and save them under the names below.

| File | Save as |
|:--|:--|
| [DINOv3 ViT-L/16 backbone · LVD-1689M](https://github.com/facebookresearch/dinov3#pretrained-models) | `checkpoints/dinov3_vitl16_pretrain.pth` |
| [DINOv3-IML · CAT-Net · rank 32](https://drive.google.com/drive/folders/125leLub_M-lICa1ILTOL-FCz4ZY6eutj) | `checkpoints/cat_vitl_lora_r32.pth` |

```bash
python inference.py \
  --image assets/teaser_input.jpg \
  --checkpoint checkpoints/cat_vitl_lora_r32.pth \
  --dinov3_repo ../dinov3 \
  --dinov3_weights checkpoints/dinov3_vitl16_pretrain.pth \
  --model_type dinov3_vitl16 --lora_rank 32 --lora_alpha 64 \
  --output mask.png
```

The CLI writes a **512 × 512 binary mask** to `mask.png`. White pixels exceed the default threshold of 0.5. With Matplotlib installed, it also writes `mask_heatmap.png`.

<details>
<summary><strong>Python API</strong> · Save a grayscale probability map</summary>

```python
from inference import predict

mask = predict(
    image_path="assets/teaser_input.jpg",
    checkpoint_path="checkpoints/cat_vitl_lora_r32.pth",
    dinov3_repo="../dinov3",
    dinov3_weights="checkpoints/dinov3_vitl16_pretrain.pth",
)
mask.save("probability.png")  # PIL grayscale image, 0–255
```

</details>

<details>
<summary><strong>Model API</strong> · Load a checkpoint and predict on a tensor</summary>

```python
import torch
from models import DINOv3ForensicsLoRA

model = DINOv3ForensicsLoRA.from_pretrained(
    "checkpoints/cat_vitl_lora_r32.pth",
    dinov3_repo_path="../dinov3",
    dinov3_weights_path="checkpoints/dinov3_vitl16_pretrain.pth",
    dinov3_model_type="dinov3_vitl16",
    lora_rank=32,
    lora_alpha=64,
)

# Replace the dummy input with ImageNet-normalized RGB images.
images = torch.randn(1, 3, 512, 512)
masks = model.predict(images)  # (1, 1, 512, 512), probabilities in [0, 1]
```

</details>

## Pretrained weights

All nine checkpoints below use the **CAT-Net** training protocol. Choose the matching [DINOv3 backbone](https://github.com/facebookresearch/dinov3) and follow the linked config for the model type, rank and alpha. Use `--variant fullft` for full fine-tuning.

| Config | Avg F1 | Trainable params | Download |
|---|---:|---:|---|
| [ViT-S LoRA r=32](configs/lora_vits_r32.yaml) | 0.704 | 1.4 M | [Google Drive](https://drive.google.com/drive/folders/1YtHrQ9-j74OK3XzhYVsIKZZAodhcCNsS) |
| [ViT-S LoRA r=64](configs/lora_vits_r64.yaml) | 0.712 | 2.0 M | [Google Drive](https://drive.google.com/drive/folders/1z--C_sdNFi4z7MTOnkT-Rjv7Bx99kwcT) |
| [ViT-S Full FT](configs/fullft_vits.yaml) | 0.630 | ≈22 M | [Google Drive](https://drive.google.com/drive/folders/1HgAHyNVeNfLYyUG-7xtJJvqixGBgXoDy) |
| [ViT-B LoRA r=32](configs/lora_vitb_r32.yaml) | 0.764 | 4.5 M | [Google Drive](https://drive.google.com/drive/folders/1pYOSBYGHg3Aby8MtvaXAXV5IhFdN7JYw) |
| [ViT-B LoRA r=64](configs/lora_vitb_r64.yaml) | 0.780 | 5.7 M | [Google Drive](https://drive.google.com/drive/folders/16c87obUh0VG0wzQP5lOWuEkjyLwo6toP) |
| [ViT-B Full FT](configs/fullft_vitb.yaml) | 0.726 | ≈89 M | [Google Drive](https://drive.google.com/drive/folders/1A-0Mmf_vXDHeHnfzsuUoSjU9LZOk8Yf4) |
| [ViT-L LoRA r=32](configs/lora_vitl_r32.yaml) | **0.847** | 9.1 M | [Google Drive](https://drive.google.com/drive/folders/125leLub_M-lICa1ILTOL-FCz4ZY6eutj) |
| [ViT-L LoRA r=64](configs/lora_vitl_r64.yaml) | 0.837 | 12.2 M | [Google Drive](https://drive.google.com/drive/folders/1ygQjiQqtd2C7aGL6TdPh7hQC-bXw4k45) |
| [ViT-L Full FT](configs/fullft_vitl.yaml) | 0.826 | ≈309 M | [Google Drive](https://drive.google.com/drive/folders/1PFpkmihTNFLdp5U3AFMVN92Sy3FxhNXd) |

## Training

1. Install the [quick start](#quick-start) dependencies and run `python -m pip install imdlbenco`.
2. Follow [IMDL-BenCo](https://github.com/scu-zjz/IMDLBenCo) to prepare the training and test datasets. Choose the protocol in [Results](#results).
3. Set `data_path`, `test_data_path` and `dinov3_repo_path` in [paths_template.yaml](configs/_base/paths_template.yaml). Set `dinov3_weights_path` in the [model config](configs/lora_vitl_r32.yaml).

| Protocol | Example training JSON | Example test JSON |
|:--|:--|:--|
| CAT-Net | `balanced_dataset_cat.json` | `test_datasets_cat.json` |
| MVSS-Net | `casia2_tampered.json` | `test_datasets_mvss.json` |

The [LoRA defaults](configs/_base/lora_common.yaml) use 512 × 512 inputs, AdamW with a learning rate of 3e-4, five warmup epochs and a cosine schedule over 100 epochs. Gradients accumulate over ten batches.

```bash
# Single GPU
bash scripts/train.sh configs/lora_vitl_r32.yaml

# Or launch on four GPUs
NPROC=4 bash scripts/train.sh configs/lora_vitl_r32.yaml
```

The launcher writes logs, checkpoints and the resolved config to `output/<config_name>/`. Set a new `OUTPUT_DIR` when switching protocols with the same config.

<details>
<summary><strong>Reproducibility</strong> · Ablation configs and checkpoint recovery</summary>

| Config | Question |
|---|---|
| [a1_frozen_vitl_conv3.yaml](configs/ablations/a1_frozen_vitl_conv3.yaml) | How strong is the frozen DINOv3 representation? |
| [e1_no_edge_vitl_r32.yaml](configs/ablations/e1_no_edge_vitl_r32.yaml) | Does the edge-aware loss help? |
| [d1_lora_vitl_linear.yaml](configs/ablations/d1_lora_vitl_linear.yaml) | Is the 3-conv decoder necessary? |
| [b0_dinov3_vitl_448.yaml](configs/ablations/b0_dinov3_vitl_448.yaml) | DINOv3-L at the matched 448 resolution |
| [b1_dinov2_vitl_448.yaml](configs/ablations/b1_dinov2_vitl_448.yaml) | Does the gain come specifically from DINOv3? |

For compact checkpoints, pin IMDLBenCo to commit
`7c4993e7cf13fdc3aa229e3e0867d4622b2e4ad7`, apply the checked-in patch, and
set `DINOIML_COMPACT_CHECKPOINTS=1`.

```bash
bash scripts/apply_imdlbenco_patch.sh /path/to/IMDLBenCo
DINOIML_COMPACT_CHECKPOINTS=1 \
  bash scripts/train.sh configs/ablations/e1_no_edge_vitl_r32.yaml
```

This keeps one atomic `checkpoint-latest.pth` and one
`checkpoint-best.pth`, embeds the fully resolved config in each checkpoint,
and restores the historical best-selection value when resuming.

</details>

## Citation

```bibtex
@inproceedings{yu2027dinov3,
  title     = {{DINOv3} Beats Specialized Detectors: Revisiting Image Manipulation Localization from a Foundation Model Perspective},
  author    = {Jieming Yu and Xiaochen Ma and Leong Chit Jeff Kwan and Albert Chung},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=0t8YwHS01y}
}
```

The [earlier technical report](https://arxiv.org/abs/2604.16083) has a different subtitle and author list.

## Acknowledgements

We build on [DINOv3](https://github.com/facebookresearch/dinov3), [DINOv2](https://github.com/facebookresearch/dinov2), [IMDL-BenCo](https://github.com/scu-zjz/IMDLBenCo) and [PEFT](https://github.com/huggingface/peft).

[MIT license for this code](LICENSE) &nbsp;·&nbsp; [Back to top ↑](#dinov3-iml)
