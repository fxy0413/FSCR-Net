<h1 align="center">FSCR-Net</h1>

<h3 align="center">Frequency-Spatial Decoupling and Bi-Temporal Consistency Refinement for Remote Sensing Change Detection</h3>

<p align="center">
  Xingyou Fang · Zhiyu Li · Zhirun Zheng · Xuanning Huang<br>
  Dekun Lin · Mingjian Fu · Qi Li · Wenxi Liu<br>
  <em>Fuzhou University</em>
</p>

<!-- Replace the arXiv href with the paper URL and change Coming%20soon to Paper once available. -->
<p align="center">
  <a href="https://www.grss-ieee.org/publications/transactions-on-geoscience-remote-sensing/"><img src="https://img.shields.io/badge/IEEE%20TGRS-Accepted-00629B?style=flat-square&amp;labelColor=202B3C" alt="IEEE TGRS — Accepted"></a>
  <a href="https://arxiv.org/"><img src="https://img.shields.io/badge/arXiv-Coming%20soon-B31B1B?style=flat-square&amp;labelColor=202B3C&amp;logo=arxiv&amp;logoColor=white" alt="arXiv — Coming soon"></a>
  <a href="#installation"><img src="https://img.shields.io/badge/PyTorch-2.9.1-D25334?style=flat-square&amp;labelColor=202B3C&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch 2.9.1"></a>
</p>

<p align="center">
  <a href="#overview"><strong>Overview</strong></a> ·
  <a href="#get-started"><strong>Get Started</strong></a> ·
  <a href="#evaluation"><strong>Evaluation</strong></a> ·
  <a href="#citation"><strong>Citation</strong></a>
</p>

---

## Updates

**Nov. 27, 2026** · Accepted by **IEEE TGRS**.

## Overview

**FSCR-Net** uses a weight-shared Siamese ResNet-18 backbone to extract multi-scale features from a bi-temporal image pair. It combines radiometric calibration, bi-temporal consistency refinement, and reliability-guided decoding to detect changes and recover their boundaries.

<p align="center">
  <img src="./figures/overview.png" width="94%" alt="FSCR-Net architecture from the paper, showing the Siamese encoder, EFSD, BCR, RGHCR, and the reliability-weighted loss">
</p>

- **Explicit Frequency-Spatial Decoupling (EFSD)** calibrates spectral amplitudes and reconstructs high-frequency structural priors while preserving the original phase.
- **Bi-Temporal Consistency Refinement (BCR)** compares directional change features in both temporal orders and combines their consistency residual with structural evidence to estimate a spatial inconsistency map.
- **Reliability-Guided Hierarchical Change Reconstruction (RGHCR)** uses structural differences and reliability weights to reconstruct the change map across scales. The reliability-weighted robust loss uses the BCR inconsistency map to weight pixel-level binary cross-entropy.

## Get Started

### Installation

The experiments used Linux, a single NVIDIA L20 GPU (48 GB), PyTorch 2.9.1, and CUDA 12.8. Run the following from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

TorchVision downloads the ImageNet initialization for ResNet-18 when needed. [PyTorch builds for other platforms](https://pytorch.org/get-started/previous-versions/)

### Data Preparation

Prepare aligned 512 × 512 RGB pairs and single-channel binary masks. Match each pair and its mask by filename stem. Use `0` for unchanged pixels and `1` or `255` for changed pixels.

```text
datasets/
└── SECOND/
    ├── train/  # A/, B/, label/
    ├── val/    # A/, B/, label/
    └── test/   # A/, B/, label/
```

Set `--data-root` to the directory containing the dataset folders.

### Training

```bash
python train.py --dataset SECOND --data-root datasets
```

Training starts from an ImageNet-pretrained ResNet-18 and uses random horizontal and vertical flips and color jitter. The default random seed is 2025. Adam runs for 200 epochs with batch size 4, a learning rate of `1e-4`, and weight decay of `5e-4`. Cosine annealing lowers the learning rate to `1e-6`. The structure support weight is γ = 1.5, and the loss uses α = 5 and λ = 0.10.

The trainer saves the checkpoint with the highest validation IoU to `checkpoints/SECOND/best.pt`.

## Evaluation

```bash
python evaluate.py --dataset SECOND --data-root datasets \
  --checkpoint checkpoints/SECOND/best.pt --save-masks
```

The evaluator reports IoU, F1, precision, recall, and overall accuracy in `outputs/SECOND/test/metrics.json`. It binarizes the change probability map at 0.5. With `--save-masks`, it also exports binary PNG masks.

<details>
<summary><strong>Reliability comparison</strong></summary>

Train a second model with α = 0 and pass its checkpoint to the same evaluator. The report in `outputs/SECOND/test/reliability.json` compares the full model, decoder gate-off, and the α = 0 model.

```bash
python train.py --dataset SECOND --data-root datasets \
  --alpha 0 --output-dir checkpoints/alpha0

python evaluate.py --dataset SECOND --data-root datasets \
  --checkpoint checkpoints/SECOND/best.pt \
  --alpha-zero-checkpoint checkpoints/alpha0/SECOND/best.pt
```

</details>

## Citation

```bibtex
@article{fang_fscrnet,
  author  = {Fang, Xingyou and Li, Zhiyu and Zheng, Zhirun and Huang, Xuanning
             and Lin, Dekun and Fu, Mingjian and Li, Qi and Liu, Wenxi},
  title   = {Frequency-Spatial Decoupling and Bi-Temporal Consistency Refinement
             for Remote Sensing Change Detection},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  note    = {Accepted for publication on November 27, 2026}
}
```
