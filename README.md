# Glioma-Multimodal-Fusion: Attention-Based Classification of Brain Tumor Subtypes

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)
![Data](https://img.shields.io/badge/data-synthetic%20only-orange)

A Python-based deep learning framework for glioma subtype classification using attention-based multimodal fusion of histopathological image patches and structured clinical data.

**Glioma Multimodal Fusion: Attention-Based Integration of Histopathological Images and Clinical Data for Subtype Classification**

* **Research Area:** Artificial Intelligence in Healthcare, Medical Image Analysis, Multimodal Deep Learning
* **Institution:** Saveetha Engineering College, Chennai, Tamil Nadu, India
* **Course:** Mini Project (19AI701), Team 314
* **Programme:** B.E. Computer Science and Engineering

### Team Members

| Register Number | Name |
|:---:|:---|
| 212224040159 | KEVIN P |
| 212224040101 | HARIHARAN S |
| 212224040355 | VAISHAK M |

---

## Table of Contents
1. [Overview](#1-overview)
2. [Problem Statement](#2-problem-statement)
3. [Research Objectives](#3-research-objectives)
4. [Methodology](#4-methodology)
5. [System Architecture](#5-system-architecture)
6. [Modules and Algorithms](#6-modules-and-algorithms)
7. [Technology Stack](#7-technology-stack)
8. [Installation and Usage](#8-installation-and-usage)
9. [Experimental Evaluation](#9-experimental-evaluation)
10. [Repository Structure](#10-repository-structure)
11. [Current Research Status](#11-current-research-status)
12. [Expected Research Contribution](#12-expected-research-contribution)
13. [Future Scope](#13-future-scope)
14. [Research Resources](#14-research-resources)
15. [References](#15-references)
16. [Academic Disclaimer](#16-academic-disclaimer)

---

## 1. Overview
Gliomas are brain tumours that start in glial cells. Their subtypes behave differently and are treated differently, so identifying the subtype correctly matters for prognosis and treatment planning. In clinical practice, pathologists rely on both the microscopic appearance of tissue and the patient's clinical and molecular profile.

A tissue slide shows how cells look and are arranged, but not details such as age or molecular markers. **Glioma Multimodal Fusion** combines both sources and uses an attention mechanism to decide how much weight each one receives.

The current prototype classifies two demonstration classes, **LGG-like** (lower-grade glioma) and **GBM-like** (glioblastoma), using synthetic data.

## 2. Problem Statement
Models that rely only on histopathology images, or only on clinical records, can miss information that the other source would have shown. Simple feature concatenation combines both in a fixed way and does not adapt to each case.

This project investigates whether a learned, per-sample attention weighting of the two modalities is a useful way to fuse them.

## 3. Research Objectives
- Study the contribution of image features and clinical variables to glioma classification.
- Build a modular preprocessing and feature-extraction pipeline for image patches and clinical values.
- Design and implement an attention-based multimodal fusion model.
- Evaluate it using Accuracy, Precision, Recall, F1-score and ROC-AUC.
- Provide an interactive demonstration application.
- *Planned:* compare against image-only, clinical-only and concatenation baselines.
- *Planned:* optimise the model for edge devices.

## 4. Methodology
| Stage | Description |
|---|---|
| 1. Data preparation | 800 synthetic samples, each with an image patch, five clinical values and a label |
| 2. Preprocessing | Image pixels in the range 0 to 1; clinical values standardised using training-set statistics |
| 3. Feature extraction | A CNN encodes the image and a Multi-Layer Perceptron (MLP) encodes the clinical values |
| 4. Attention fusion | Softmax attention weights the two 64-value feature vectors, which are then added |
| 5. Classification | A fully connected head outputs one logit; a sigmoid turns it into a score |
| 6. Evaluation | Metrics, confusion matrix, ROC curve and training-loss plot are saved to `outputs/` |

## 5. System Architecture
```mermaid
flowchart TD
    A["Histopathology patch (3 x 64 x 64)"] --> B["CNN encoder"]
    C["Clinical data (5 values)"] --> D["Clinical MLP"]
    B -->|image features, 64| E["Attention-based fusion"]
    D -->|clinical features, 64| E
    E --> F["Classification head"]
    F --> G["LGG-like / GBM-like prediction"]
    G --> H["Metrics and Streamlit demo"]
```

### Fusion equation
```text
[α, β]  = softmax(s([F_image ; F_clinical]))
F_fused = α · F_image + β · F_clinical
```
`α` is the image attention weight, `β` is the clinical attention weight, and `α + β = 1`.

### Model layers
| Component | Layers | Parameters |
|---|---|---:|
| Image encoder | 3 convolution blocks (16, 32, 64 filters) with batch normalisation, average pooling, linear layer | 27,968 |
| Clinical encoder | Linear 5 → 32 → 64 with ReLU and dropout | 2,304 |
| Attention | Linear 128 → 32 → 2 with Tanh, then softmax | 4,194 |
| Classifier | Linear 64 → 32 → 1 with ReLU and dropout | 2,113 |
| **Total** | | **36,579** |

## 6. Modules and Algorithms

### Module 1: Histopathological image processing
1. Read the image and convert it to RGB.
2. Resize it to 64 x 64 pixels.
3. Scale pixel values to the range 0 to 1.
4. Pass it through the CNN to get a 64-value feature vector.

### Module 2: Clinical data processing
1. Read the five clinical values.
2. Encode categorical values as 1 or 0, and *Unknown* as 0.5 (in the app).
3. Standardise using the training-set mean and standard deviation.
4. Pass them through the MLP to get a 64-value feature vector.

| Order | Feature | Values |
|:---:|---|---|
| 1 | `age_years` | 18 to 85 |
| 2 | `idh_mutation_status` | 1 mutated, 0 wild-type |
| 3 | `atrx_loss_status` | 1 present, 0 absent |
| 4 | `mgmt_methylation_status` | 1 methylated, 0 unmethylated |
| 5 | `necrosis_score` | 0.0 to 1.0 |

### Module 3: Attention-based fusion and classification
1. Concatenate the two feature vectors.
2. Compute two attention scores and normalise them with softmax.
3. Multiply each feature vector by its weight and add them.
4. Classify the fused vector.

## 7. Technology Stack
| Technology | Purpose |
|:---|:---|
| **Python** | Core programming and pipeline development |
| **PyTorch** | Model architecture, attention module and training |
| **NumPy** | Synthetic data generation and numerical operations |
| **Scikit-learn** | Data splitting and evaluation metrics |
| **Pillow** | Image loading and resizing |
| **Matplotlib** | Loss curve, confusion matrix and ROC curve |
| **Streamlit** | Interactive demonstration application |
| **Git and GitHub** | Version control and collaboration |

## 8. Installation and Usage
**Requirements:** Python 3.9 or newer. No GPU is needed.

```bash
git clone https://github.com/Harihrann/Mini-project.git
cd Mini-project

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train_demo_model.py         # train and evaluate
streamlit run app.py               # launch the demo
```

Run the training script first. It creates `glioma_attention_demo.pt`, which the app loads and which is not committed to Git.

**Using the app:** upload a PNG or JPEG patch, set the clinical values, then click **Run multimodal demonstration** to see the predicted class, model score and attention weights.

## 9. Experimental Evaluation

### Training configuration
| Setting | Value |
|---|---|
| Data | 800 synthetic samples (640 train, 160 test, stratified) |
| Optimiser | Adam, learning rate 0.001 |
| Loss | Binary cross-entropy with logits |
| Batch size / epochs | 32 / 10 |
| Seed | 42 |

### Results on the test set
| Accuracy | Precision | Recall | F1-score | ROC-AUC |
|:---:|:---:|:---:|:---:|:---:|
| 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

| Training loss | Confusion matrix | ROC curve |
|---|---|---|
| ![Training loss](outputs/training_loss.png) | ![Confusion matrix](outputs/confusion_matrix.png) | ![ROC curve](outputs/roc_curve.png) |

### Modality contribution
| Check on the 160 test samples | Result |
|---|:---:|
| Mean attention weight, image | 0.997 |
| Mean attention weight, clinical | 0.003 |
| Accuracy with clinical values set to the training mean | 1.00 |
| Accuracy with the image set to all zeros | 0.50 (chance) |

> **Interpretation:** the synthetic classes are easy to separate, so these scores show that the software works, not that it can diagnose tumours. The model relies on the image and effectively ignores the clinical branch, so this run does not show that fusion is better than using images alone.

## 10. Repository Structure
```text
Mini-project/
├── app.py                  # Streamlit demo
├── train_demo_model.py     # Training and evaluation
├── requirements.txt
├── README.md
├── src/
│   ├── data.py             # Synthetic data generator and Dataset
│   └── model.py            # CNN encoder, clinical MLP, attention fusion
├── data/README.md          # Data policy
└── outputs/                # Metrics and plots
```

## 11. Current Research Status
| Component | Status |
|---|:---:|
| Synthetic data pipeline | ✅ Completed |
| CNN and clinical MLP encoders | ✅ Completed |
| Attention-based fusion and classifier | ✅ Completed |
| Evaluation metrics and plots | ✅ Completed |
| Streamlit demonstration | ✅ Completed |
| Baseline comparisons | ⏳ Planned |
| Validation on real patient data | ⏳ Planned |
| Edge optimisation and benchmarking | ⏳ Planned |

## 12. Expected Research Contribution
The intended contribution is a reproducible multimodal deep learning framework for studying attention-guided fusion of histopathology and clinical data, with a clear path towards comparison with single-modality baselines and lightweight deployment.

## 13. Future Scope
- Validate on real, paired data such as TCGA, split by patient.
- Add image-only, clinical-only and concatenation baselines.
- Improve fusion so that the clinical branch is not ignored, using gated or cross-modal attention.
- Extend to Astrocytoma, Oligodendroglioma and Glioblastoma, with markers such as 1p/19q codeletion.
- Explore pretrained CNN or transformer backbones and whole-slide multiple instance learning.
- Add explainability overlays for pathologist interpretation.
- Quantise and export to ONNX for devices such as NVIDIA Jetson or Raspberry Pi.

## 14. Research Resources
| Resource | Link |
|:---|:---|
| The Cancer Genome Atlas (planned data source) | https://portal.gdc.cancer.gov/ |
| PyTorch | https://pytorch.org/ |
| Scikit-learn | https://scikit-learn.org/ |
| Streamlit | https://streamlit.io/ |
| ONNX Runtime (planned) | https://onnxruntime.ai/ |

## 15. References
1. S. Shirae et al., "Multimodal ensemble fusion deep learning using histopathological images and clinical data for glioma subtype classification," *IEEE Access*, vol. 13, 2025.
2. A. Yonekura et al., "Improving the generalization of disease stage classification with deep CNN for glioma histopathological images," *IEEE BIBM*, 2017.
3. K. Fukuma et al., "Feature extraction and disease stage classification for glioma histopathology images," *IEEE HealthCom*, 2015.
4. M. Abdar et al., "Hercules: Deep hierarchical attentive multilevel fusion model with uncertainty quantification for medical image classification," *IEEE Trans. Industrial Informatics*, vol. 19, no. 1, 2023.
5. P. Mobadersany et al., "Predicting cancer outcomes from histology and genomics using convolutional networks," *PNAS*, vol. 115, no. 13, 2018.
6. R. J. Chen et al., "Pathomic Fusion," *IEEE Trans. Medical Imaging*, vol. 41, no. 4, 2022.
7. M. Ilse, J. M. Tomczak, and M. Welling, "Attention-based deep multiple instance learning," *ICML*, 2018.
8. M. G. Ertosun and D. L. Rubin, "Automated grading of gliomas using deep learning in digital pathology images," *AMIA Annual Symposium*, 2015.

## 16. Academic Disclaimer
This project is an academic research and software simulation developed for educational purposes. It is trained only on synthetic data. It is **not** a clinically certified or regulatory-approved medical device and must not be used for diagnosis or treatment decisions.
