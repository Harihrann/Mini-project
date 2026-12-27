# Attention-Based Multimodal Fusion for Glioma Subtype Classification

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)
![Data](https://img.shields.io/badge/data-synthetic%20only-orange)

Fusing histopathology image patches with clinical data using modality-level attention, written in PyTorch with a Streamlit demo.

Mini Project (19AI701), Team 314, Department of Computer Science and Engineering, Saveetha Engineering College, Chennai.

> **Research demonstration only.** The model is trained and tested on **procedurally generated synthetic data**, not patient data. It is not a medical device and must not be used for diagnosis or treatment decisions.

## Contents
- [Overview](#overview)
- [Architecture](#architecture)
- [Getting started](#getting-started)
- [Results](#results)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limitations](#limitations)
- [Future work](#future-work)
- [Contributors](#contributors)
- [References](#references)

## Overview
Tissue slides show how cells look and are arranged, but not details such as age or molecular markers. This project combines both sources and lets an attention layer decide how much weight each one gets.

The current prototype is a **binary** classifier with two demonstration classes, *LGG-like* (lower-grade glioma) and *GBM-like* (glioblastoma).

## Architecture
```mermaid
flowchart TD
    A["Image patch (3 x 64 x 64)"] --> B["CNN encoder: 16, 32, 64 filters"]
    C["5 clinical values"] --> D["MLP encoder: 32, 64 units"]
    B -->|64 features| E["Attention: softmax over 2 modalities"]
    D -->|64 features| E
    E --> F["Weighted sum: α·image + β·clinical"]
    F --> G["Classifier"]
    G --> H["LGG-like / GBM-like"]
```

The two feature vectors are concatenated and scored, and a softmax gives the weights:

```
[α, β] = softmax(s([F_image ; F_clinical]))
F_fused = α · F_image + β · F_clinical
```

### Clinical inputs
The order matters. All values are standardised using the training-set mean and standard deviation.

| # | Feature | Values |
|---|---|---|
| 1 | `age_years` | 18 to 85 |
| 2 | `idh_mutation_status` | 1 mutated, 0 wild-type |
| 3 | `atrx_loss_status` | 1 present, 0 absent |
| 4 | `mgmt_methylation_status` | 1 methylated, 0 unmethylated |
| 5 | `necrosis_score` | 0.0 to 1.0 |

In the app, *Unknown* is encoded as 0.5.

## Getting started
You need Python 3.9 or newer. No GPU is required.

```bash
git clone https://github.com/Harihrann/Mini-project.git
cd Mini-project

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train_demo_model.py         # train and evaluate
streamlit run app.py               # open the demo
```

Run the training script first. It creates `glioma_attention_demo.pt`, which the app loads and which is not committed to Git.

## Results
| Setting | Value |
|---|---|
| Samples | 800 synthetic (640 train, 160 test, stratified) |
| Optimiser | Adam, learning rate 0.001 |
| Loss | Binary cross-entropy with logits |
| Batch size / epochs | 32 / 10 |
| Seed | 42 |

| Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|
| 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

**These scores do not indicate diagnostic performance.** The synthetic classes are easy to separate, so the scores only show that the pipeline runs end to end.

### How much each modality contributes
| Check on the 160 test samples | Result |
|---|---|
| Mean attention weight, image | 0.997 |
| Mean attention weight, clinical | 0.003 |
| Accuracy with clinical values set to the training mean | 1.00 |
| Accuracy with the image set to all zeros | 0.50 (chance) |

The model relies on the image and effectively ignores the clinical branch. This run therefore does **not** show that fusion is better than using images alone.

| Training loss | Confusion matrix | ROC curve |
|---|---|---|
| ![Training loss](outputs/training_loss.png) | ![Confusion matrix](outputs/confusion_matrix.png) | ![ROC curve](outputs/roc_curve.png) |

## Project structure
```text
Mini-project/
├── app.py                  # Streamlit demo
├── train_demo_model.py     # Training and evaluation
├── requirements.txt
├── src/
│   ├── data.py             # Synthetic data generator and Dataset
│   └── model.py            # CNN encoder, clinical MLP, attention fusion
├── tests/
│   └── test_pipeline.py    # Data, shape and input-validation tests
├── data/README.md          # Data policy
└── outputs/                # Metrics and plots from the demo run
```

## Testing
```bash
pip install pytest
python -m pytest
```

## Limitations
- Synthetic data only, with no real histopathology or patient records.
- Two classes, not a full subtype classification (astrocytoma, oligodendroglioma, glioblastoma).
- No image-only, clinical-only or concatenation baselines yet.
- Small patch-level CNN, with no pretrained backbone, stain normalisation, augmentation or whole-slide processing.
- No edge optimisation or latency benchmarking.

## Future work
1. Validate on real, paired data such as [TCGA](https://portal.gdc.cancer.gov/), split by patient.
2. Add image-only, clinical-only and concatenation baselines.
3. Improve the fusion so the clinical branch is not ignored (for example, gated or cross-modal attention, or modality dropout).
4. Extend to more subtypes and molecular markers such as 1p/19q codeletion.
5. Try transformer or pretrained image backbones.
6. Add explainability overlays.
7. Quantise and export the model (ONNX) for edge devices.

## Contributors
| Name | Details |
|---|---|
| Hariharan S ([@Harihrann](https://github.com/Harihrann)) | B.E. Computer Science and Engineering |
| Kevin P | B.E. Computer Science and Engineering, Reg. No. 212224040159 |

**Project guide:** Silambarasi C, Assistant Professor, Department of AIML

## References
1. S. Shirae et al., "Multimodal ensemble fusion deep learning using histopathological images and clinical data for glioma subtype classification," *IEEE Access*, vol. 13, 2025.
2. A. Yonekura et al., "Improving the generalization of disease stage classification with deep CNN for glioma histopathological images," *IEEE BIBM*, 2017.
3. K. Fukuma et al., "Feature extraction and disease stage classification for glioma histopathology images," *IEEE HealthCom*, 2015.
4. M. Abdar et al., "Hercules: Deep hierarchical attentive multilevel fusion model with uncertainty quantification for medical image classification," *IEEE Trans. Industrial Informatics*, vol. 19, no. 1, 2023.
5. P. Mobadersany et al., "Predicting cancer outcomes from histology and genomics using convolutional networks," *PNAS*, vol. 115, no. 13, 2018.
6. R. J. Chen et al., "Pathomic Fusion," *IEEE Trans. Medical Imaging*, vol. 41, no. 4, 2022.
7. M. Ilse, J. M. Tomczak, and M. Welling, "Attention-based deep multiple instance learning," *ICML*, 2018.
8. M. G. Ertosun and D. L. Rubin, "Automated grading of gliomas using deep learning in digital pathology images," *AMIA Annual Symposium*, 2015.
