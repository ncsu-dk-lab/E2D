# 🚀 Accelerating Large-Scale Dataset Distillation via Exploration–Exploitation Optimization (E²D)


**Muhammad J. Alahmadi**<sup>1,2</sup> <a href="mailto:mjalahma@ncsu.edu" title="mjalahmadi@kau.edu.sa also available">📧</a>, **Peng Gao**<sup>1</sup>, **Feiyi Wang**<sup>3</sup>, **Dongkuan (DK) Xu**<sup>1</sup>  
<sup>1</sup>North Carolina State University · <sup>2</sup>King Abdulaziz University · <sup>3</sup>Oak Ridge National Laboratory

<p align="left">
  <img src="https://img.shields.io/badge/WACV-2027-4b44ce.svg" />
  <img src="https://img.shields.io/badge/License-MIT-blue.svg" />
  <img src="https://img.shields.io/badge/Python-3.9+-brightgreen.svg" />
  <img src="https://img.shields.io/badge/PyTorch-2.4-orange.svg" />
  <a href="https://arxiv.org/abs/2602.15277"><img src="https://img.shields.io/badge/arXiv-2602.15277-b31b1b.svg" /></a>
  <a href="https://huggingface.co/datasets/mjalahmadi/E2D"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Distilled%20Data-FFD21E.svg" /></a>
  <img src="https://img.shields.io/github/stars/ncsu-dk-lab/E2D?style=social" />
</p>


🧠 **TL;DR**  
**E²D** speeds up large-scale dataset distillation by removing redundancy in both initialization and optimization. Spectral initialization selects diverse, teacher-confident representative images, and exploration–exploitation accelerates optimization convergence. Empirically, E²D shifts the accuracy–efficiency Pareto frontier on both ImageNet-1K and ImageNet-21K.



<p align="center">
  <img src="fig/e2d_advantage.png" alt="E2D Advantage Overview" style="max-width:550px; width:100%; height:auto;" />
</p>


## 📰 News & Updates
- **2026-11**: E²D is accepted at **WACV 2027**. The code is updated to the revised camera-ready version.
- **2026-02**: Initial public release of the E²D codebase.


## 📚 Table of Contents
  - [📝 Abstract](#-abstract)
  - [🔍 Overview](#-overview)
    - [🔀 Branches](#-branches)
    - [➡️ Pipeline](#️-pipeline)
  - [⚙️ Requirements](#️-requirements)
    - [📦 Datasets](#-datasets)
    - [🧠 Teacher Models](#-teacher-models)
    - [🔽 Distilled datasets](#-distilled-datasets)
  - [🔁 Reproducing the Paper](#-reproducing-the-paper)
  - [🗂️ Folder Structure](#️-folder-structure)
  - [📖 References](#-references)
  - [📑 Bibliography](#-bibliography)



## 📝 Abstract

![E2D Overview](fig/e2d_overview.png)
Dataset distillation compresses large training sets into compact synthetic datasets that reduce training and storage costs while preserving downstream performance. Existing decoupled large-scale methods still face an efficiency–accuracy trade-off, spanning fast selection-based approaches and optimization-based approaches that achieve stronger performance but require extensive computation. We revisit this trade-off from a redundancy perspective and find that inefficiency arises from both redundant initialization and uniform optimization over regions with limited learning signal. We propose Exploration–Exploitation Distillation (E²D), which combines spectral initialization with targeted two-phase optimization. Spectral initialization selects full images by balancing residual teacher-feature coverage and teacher-confidence representativeness, producing a diverse and semantically reliable starting set. Exploration then identifies under-optimized high-loss regions, and exploitation concentrates updates on these regions to reduce unnecessary optimization. On ImageNet-1K, E²D substantially reduces synthesis cost while maintaining competitive accuracy. On ImageNet-21K, it improves accuracy by up to 9.6 percentage points while achieving 4.3× faster synthesis.


## 🔍 Overview

This repository contains the official implementation of  
**“Accelerating Large-Scale Dataset Distillation via Exploration–Exploitation Optimization”** (WACV 2027).


### 🔀 Branches
- `Branch_ImageNet_1K` — ImageNet-1K experiments  
- `Branch_ImageNet_21K` — ImageNet-21K experiments  

### ➡️ Pipeline
E²D follows a decoupled dataset distillation framework with four stages:

0. **Initialize** — select diverse, representative training images  
1. **Recover** — synthesize distilled images with exploration–exploitation optimization  
2. **Relabel** — generate soft labels  
3. **Train** — train student models using distilled data and its soft labels. 

For ImageNet-21K, IPC is specified as a range to support progressive synthesis.  
For ImageNet-1K, IPC denotes the total number of distilled images per class and supports multi-GPU execution.

For ImageNet-21K, following CDA, we do not store soft labels. The teacher generates them online during student training to save storage.

Baseline procedures follow **EDC** (ImageNet-1K) and **CDA** (ImageNet-21K).

To speed up subsequent runs, spectral initialization caches teacher features (about 7.7 GB) in `SYN_PATH/spectral_cache`, which can be deleted afterwards.


## ⚙️ Requirements

- Python **3.9+**
- Dependencies listed in `requirements.txt`

### 📦 Datasets
- **ImageNet-1K**
- **ImageNet-21K** (Winter 2021 release, preprocessed)

Datasets can be obtained from the official ImageNet website, and they must follow the directory structure required by the  `ImageFolder`. For additional guidance, refer to RDED repository.


### 🧠 Teacher Models
- **ImageNet-1K**: Official torchvision pretrained models (no download required)
- **ImageNet-21K**: Pretrained teacher model (from CDA). Download it from this [link](https://drive.google.com/file/d/1Pyq9afHP3NNpi5RAMWfmutJSGJLgPJcQ/view?usp=sharing) and place it at `Branch_ImageNet_21K/model/imagenet-21k_resnet18.pth`.

For faster setup, ImageNet-1K statistics can be downloaded from the **EDC** repository, this [link](https://drive.google.com/file/d/1dPlI0k0tGSgy6k4o4GCAckWvDhzF2Lad/view), or our [Hugging Face](https://huggingface.co/datasets/mjalahmadi/E2D) page, and placed at `Branch_ImageNet_1K/recover/statistic/`.


### 🔽 Distilled datasets
Our distilled datasets and the ImageNet-1K statistics can be downloaded from [Google Drive](https://drive.google.com/drive/folders/1cWBsUIghwAys8Um2F7n3prHgV6x1fYUd) or <a href="https://huggingface.co/datasets/mjalahmadi/E2D"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Distilled%20Data-FFD21E.svg" align="center" /></a>

| File | Content | Images |
|---|---|---|
| `E2D_ImageNet-1K_IPC10.zip` | ImageNet-1K, IPC 10 | 10,000 |
| `E2D_ImageNet-1K_IPC50.zip` | ImageNet-1K, IPC 50 | 50,000 |
| `E2D_ImageNet-21K_IPC10.zip` | ImageNet-21K, IPC 10 | 104,500 |
| `E2D_ImageNet-21K_IPC20.zip` | ImageNet-21K, IPC 20 | 209,000 |
| `E2D_ImageNet-1K_statistic.zip` | ImageNet-1K statistics | — |


## 🔁 Reproducing the Paper

The scripts execute the full pipeline, from initialization to student training: `run.sh` reproduces Table 1 (ImageNet-1K), and `run_recover.sh` then `run_validate.sh` reproduce Table 2 (ImageNet-21K). Script hyperparameters match the paper; IPC and dataset paths are configurable at the top of each script.

Top-1 accuracy of ResNet-18 students trained for 300 epochs with batch size 100.

| Dataset | IPC | Initialization | Relabeling teachers | Top-1 (%) |
|---|---|---|---|---|
| ImageNet-1K | 10 | Spectral, β = 2 | ResNet-18, MobileNet-V2, ShuffleNet-V2 (0.5×), DenseNet-121 | 50.2 ± 0.2 |
| ImageNet-1K | 50 | Spectral, β = 1 | ResNet-18 | 61.2 ± 0.2 |
| ImageNet-21K | 10 | Random image | ResNet-18 | 32.1 ± 0.4 |
| ImageNet-21K | 20 | Random image | ResNet-18 | 36.0 ± 0.1 |

**Note:** For ImageNet-1K relabeling, `--new-multi-teacher` uses the ensemble of four teachers (IPC 10), and `--candidate-number 1` uses a single ResNet-18 teacher (IPC 50).

To evaluate a downloaded set, unzip it into `SYN_PATH` and skip the initialization and recovery steps.


## 🗂️ Folder Structure


    E2D/
    ├─ Branch_ImageNet_1K/
    │  ├─ init/           # Spectral initialization
    │  ├─ recover/        # Data synthesis
    │  │  └─ statistic    # Statistics collected from squeeze stage
    │  │      ├─ BNFeatureHook
    │  │      └─ ConvFeatureHook
    │  ├─ relabel/        # Soft label generation
    │  ├─ train/          # Student model training and evaluation
    │  └─ run.sh          # Full experiment script (Table 1)
    ├─ Branch_ImageNet_21K/
    │  ├─ recover.py      # Data synthesis
    │  ├─ validate/       # Soft labeling + model training and evaluation
    │  ├─ model/          # Pretrained teacher model
    │  │   └─ imagenet-21k_resnet18.pth
    │  ├─ run_recover.sh  # Synthesis script (Table 2)
    │  └─ run_validate.sh # Student training script (Table 2)
    ├─ fig/
    ├─ requirements.txt
    └─ README.md





## 📖 References

- [**EDC** — Elucidating the Design Space of Dataset Condensation](https://github.com/shaoshitong/EDC)
- [**SRe2L** — Squeeze, Recover and Relabel](https://github.com/VILA-Lab/SRe2L)
- [**CDA** — Dataset Condensation via Curriculum Data Synthesis](https://github.com/VILA-Lab/SRe2L/tree/main/CDA)
- [**RDED** — On the Diversity and Realism of Distilled Dataset](https://github.com/LINs-lab/RDED)
- [**G-VBSM** — Generalized Large-Scale Data Condensation](https://github.com/shaoshitong/G_VBSM_Dataset_Condensation)


## 📑 Bibliography

If you find this work useful, please cite:

```bibtex
@inproceedings{alahmadi2027e2d,
  title     = {Accelerating Large-Scale Dataset Distillation via Exploration--Exploitation Optimization},
  author    = {Alahmadi, Muhammad J. and Gao, Peng and Wang, Feiyi and Xu, Dongkuan},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
