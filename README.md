# MSG: A Joint Masked Spectral Group Framework for Hyperspectral Representation Learning

## Description
Official implementation of the IEEE TGRS paper **"A Joint Masked Spectral Group Framework for Hyperspectral Representation Learning."**

MSG is a dual-branch self-supervised framework for hyperspectral image representation learning. It introduces Spectral Group Embedding and Masking (SGEM) to group contiguous spectral bands into spectral-spatial tokens, and jointly optimizes masked reconstruction and contrastive learning within a partially shared encoder architecture.

---

## Highlights

- **Spectral Group Embedding and Masking (SGEM):** groups contiguous spectral bands to construct spectral-spatial tokens while preserving local spectral correlation and spatial structure.  
- **Joint self-supervised learning:** integrates masked reconstruction and contrastive learning in a unified framework.  
- **Partially shared encoder with dual-task branches:** balances reconstruction and representation learning objectives.  
- **Extensive evaluation:** supports linear evaluation and fine-tuning on multiple hyperspectral image benchmarks.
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