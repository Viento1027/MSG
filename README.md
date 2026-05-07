# MSG: A Joint Masked Spectral Group Framework for Hyperspectral Representation Learning

[![Paper](https://img.shields.io/badge/Paper-IEEE%20TGRS-blue)](https://doi.org/10.1109/TGRS.2026.3674733)
[![Code](https://img.shields.io/badge/Code-PyTorch-orange)](https://github.com/Viento1027/MSG)

Official PyTorch implementation of the IEEE TGRS paper **"A Joint Masked Spectral Group Framework for Hyperspectral Representation Learning."**

**Authors:** Minzhen Cao, Hao Deng, Bowen Du, and Shengjie Zhao  
**Journal:** IEEE Transactions on Geoscience and Remote Sensing, vol. 64, 2026  
**DOI:** [10.1109/TGRS.2026.3674733](https://doi.org/10.1109/TGRS.2026.3674733)

---


## Introduction

Hyperspectral image (HSI) representation learning is challenged by limited annotations, high spectral redundancy, and variations across sensors and acquisition conditions. MSG is a self-supervised framework that coordinates masked reconstruction and contrastive learning through a shared spectral-group representation and objective-consistent structured masking.

The core module, **Spectral Group Embedding and Masking (SGEM)**, organizes contiguous spectral bands into compact spectral-spatial group tokens and applies group-wise masking. With a high-ratio reconstruction branch and a low-ratio contrastive branch, MSG learns HSI representations that are both fine-grained and discriminative.

---

## Framework

<p align="center">
  <img src="figures/MSG_framework.png" width="900">
</p>

<p align="center">
  <em>Overall architecture of MSG. The framework jointly optimizes spectral-group masked reconstruction and group-wise contrastive learning through SGEM and a partially shared encoder.</em>
</p>

---

## Highlights

- **Spectral Group Embedding and Masking (SGEM):** groups contiguous spectral bands to construct spectral-spatial tokens while preserving local spectral correlation and spatial structure.
- **Objective-consistent structured masking:** applies group-wise masking aligned with the spectral-group representation, reducing redundancy-induced shortcut solutions.
- **Joint self-supervised learning:** integrates masked reconstruction and contrastive learning in a unified framework.
- **Partially shared encoder with dual-task branches:** balances reconstruction-oriented spectral-spatial fidelity and contrastive feature discriminability.
- **Transferable HSI representation:** supports linear evaluation and fine-tuning on multiple hyperspectral image benchmarks.

---

## Dataset Preparation

MSG is pretrained on **HySpecNet-GlobalGWPCA** and evaluated on **Salinas**, **Berlin**, **WHU_Hi_LongKou**, and **Houston2013**.

The pretraining data are the **HySpecNet-11k** samples after **global GWPCA**, with the spectral dimension reduced to **128 channels**:

```text
./data/HyspecNet-GlobalGWPCA/
```

The downstream datasets should be organized as:

```text
./data/
├── Salinas/
│   ├── Salinas.mat
│   └── Salinas_gt.mat
├── Berlin/
│   ├── berlin_hsi.mat
│   └── berlin_gt.mat
├── WHU_Hi_LongKou/
│   ├── WHU_Hi_LongKou.mat
│   └── WHU_Hi_LongKou_gt.mat
└── Houston/
    ├── Houston.mat
    └── Houston_GT.mat
```

The `.mat` keys are:

- Salinas: `salinas`, `salinas_gt`
- Berlin: `berlin_hsi`, `berlin_gt`
- WHU_Hi_LongKou: `WHU_Hi_LongKou`, `WHU_Hi_LongKou_gt`
- Houston2013: `Houston`, `Houston_GT`

> Note: Please obtain the original datasets from their official sources and prepare them according to the structure above.

---

## Usage

Please prepare the datasets according to the structure above and modify the corresponding paths in the configuration files or scripts. The main experimental stages include:

1. Self-supervised pretraining on HySpecNet-GlobalGWPCA.
2. Linear evaluation on downstream HSI benchmarks.
3. Few-shot fine-tuning on downstream HSI benchmarks.

> Note: Due to differences in hardware, software environments, random seeds, and data sampling, reproduced results may have minor deviations from the reported results in the paper.

---

## Citation

If you find this repository useful, please cite our paper:

```bibtex
@ARTICLE{cao2026msg,
  author={Cao, Minzhen and Deng, Hao and Du, Bowen and Zhao, Shengjie},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={A Joint Masked Spectral Group Framework for Hyperspectral Representation Learning}, 
  year={2026},
  volume={64},
  number={},
  pages={1-18},
  doi={10.1109/TGRS.2026.3674733}
}
```
