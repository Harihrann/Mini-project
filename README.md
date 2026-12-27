# Glioma-Multimodal-Fusion---Attention-Based-Classification-of-Brain-Tumor-Subtypes

A Python-based deep learning framework for automated glioma subtype classification using attention-based multimodal fusion of histopathological whole-slide image patches and structured clinical data. Evaluates cross-modal attention mechanisms against single-modality baselines and investigates model compression for edge-device deployment.

**Glioma Multimodal Fusion: Attention-Based Integration of Histopathological Images and Clinical Data for Subtype Classification**

* **Research Area:** Artificial Intelligence in Healthcare, Medical Image Analysis, Multimodal Deep Learning, Edge AI
* **Institution:** Saveetha Engineering College, Chennai, Tamil Nadu, India
* **Student:** Hariharan S (B.E. Computer Science and Engineering)
* **Project Guide:** *[Insert Project Guide Name, Designation, Department of CSE]*

---

## 1. Overview
Accurate classification of glioma subtypes (such as Astrocytoma, Oligodendroglioma, and Glioblastoma) is critical for prognosis estimation and personalized neuro-oncology treatment planning. In clinical practice, pathologists rely on both microscopic tissue morphology from histopathological slides and patient clinical/molecular profiles.

Single-modality AI models often overlook complementary diagnostic cues present across imaging and tabular clinical records. **Glioma Multimodal Fusion** proposes a software-based deep learning framework that integrates histopathological image features with structured clinical variables using attention-based fusion mechanisms, while also evaluating model efficiency for resource-constrained edge-device deployment.

## 2. Problem Statement
Unimodal classification models relying solely on histopathology images or tabular clinical data frequently suffer from diagnostic ambiguity across overlapping glioma grades and subtypes. Furthermore, naive feature concatenation treats all modalities equally, failing to capture complex cross-modal interactions or handle noisy inputs.

This research investigates how attention-based multimodal fusion improves subtype classification performance over single-modality baselines and examines the trade-offs between predictive accuracy and computational footprint for edge inference.

## 3. Research Objectives
- Study the diagnostic contribution of histopathological image features versus structured clinical variables in glioma subtype classification.
- Develop a modular preprocessing and feature-extraction pipeline for whole-slide image (WSI) patches and tabular clinical records.
- Design and implement an attention-based multimodal fusion architecture (e.g., Cross-Modal Attention / Gated Attention Fusion).
- Benchmark the multimodal architecture against image-only and clinical-only baseline models.
- Evaluate classification performance using standard medical AI metrics (Accuracy, Precision, Recall, F1-score, and ROC-AUC).
- Investigate model optimization and quantization techniques for lightweight edge-device integration.

## 4. Proposed Methodology
The proposed framework consists of the following stages:
1. **Data Preprocessing:** Patch extraction, stain normalization, and augmentation for histopathology images; missing-value imputation, encoding, and scaling for clinical data.
2. **Unimodal Feature Extraction:** Extract visual embeddings using a CNN/Vision backbone (e.g., ResNet / EfficientNet) and tabular representations using a Multi-Layer Perceptron (MLP).
3. **Attention-Based Multimodal Fusion:** Align and weight visual and clinical embeddings dynamically using an attention mechanism to emphasize diagnostically relevant features.
4. **Classification Head:** Predict glioma subtypes via a fully connected classification layer with Softmax probabilities.
5. **Edge Optimization & Evaluation:** Benchmark inference latency, memory footprint, and classification metrics across unimodal, naive-fusion, and attention-fusion configurations.

## 5. System Architecture
```text
   Histopathology Patches               Clinical / Tabular Data
             |                                     |
             v                                     v
    CNN / Vision Backbone                    Tabular MLP
    (Visual Embeddings)                 (Clinical Embeddings)
             |                                     |
             +------------------+------------------+
                                |
                                v
               Attention-Based Multimodal Fusion
               (Cross-Modal / Gated Attention)
                                |
                                v
                     Classification Head
                                |
                                v
               Glioma Subtype Prediction
                                |
                                v
           Metrics Logging & Edge Profiling
```

## 6. Technology Stack
| Technology | Purpose |
| :--- | :--- |
| **Python** | Core programming and pipeline development |
| **PyTorch** | Deep learning model architecture, attention modules, and training |
| **Torchvision / timm** | Pretrained CNN backbones and medical image transformations |
| **NumPy & Pandas** | Tabular clinical data preprocessing and numerical operations |
| **Scikit-learn** | Data splitting, feature scaling, and evaluation metric computation |
| **OpenCV / Pillow** | Histopathology patch loading and image processing |
| **Matplotlib / Seaborn** | Confusion matrices, ROC curves, and attention heatmaps |
| **ONNX / PyTorch Quantization** | Edge-device model export and latency profiling |
| **Git & GitHub** | Version control and collaborative repository management |

## 7. Experimental Evaluation
The research compares four model configurations:
- **Image-Only Baseline:** CNN classifier trained exclusively on histopathological patches.
- **Clinical-Only Baseline:** MLP classifier trained exclusively on structured clinical features.
- **Early/Concatenation Fusion:** Baseline multimodal model using simple feature concatenation.
- **Proposed Attention Fusion Model:** Multimodal architecture utilizing attention-weighted cross-modal integration.

### Evaluation Metrics
- Classification Accuracy
- Macro & Weighted Precision
- Macro & Weighted Recall (Sensitivity)
- F1-Score
- Area Under the ROC Curve (AUC-ROC)
- Model Size (MB) & Edge Inference Latency (ms)

All experimental results are logged systematically with reproducible seeds, configuration files, confusion matrices, and comparative plots.

## 8. Research Resources
The following publicly available datasets and frameworks provide technical foundations for this research:

| Resource | Link |
| :--- | :--- |
| The Cancer Genome Atlas (TCGA) | https://portal.gdc.cancer.gov/ |
| PyTorch | https://pytorch.org/ |
| MONAI (Medical Open Network for AI) | https://monai.io/ |
| Scikit-learn | https://scikit-learn.org/ |
| PyTorch Image Models (`timm`) | https://github.com/huggingface/pytorch-image-models |
| ONNX Runtime | https://onnxruntime.ai/ |

These resources are utilized for academic research, benchmarking, and comparative experimentation.

## 9. Repository Structure
```text
Glioma-Multimodal-Fusion/
├── docs/               # Project reports, architecture diagrams, and presentation slides
├── research/           # Literature survey notes and reference papers
├── data/               # Sample patches, metadata schemas, and preprocessing scripts
├── models/             # Unimodal encoders, attention fusion modules, and checkpoints
├── src/                # Training loops, evaluation pipelines, and edge export scripts
├── experiments/        # Hyperparameter configs and ablation study logs
├── tests/              # Unit tests for data loaders and tensor shapes
├── outputs/            # Confusion matrices, ROC curves, and attention visualizations
├── notebooks/          # Exploratory data analysis (EDA) and prototype notebooks
├── README.md
├── requirements.txt
└── LICENSE
```

## 10. Current Research Status
**Research Stage:** Architecture design, multimodal fusion experimentation, and evaluation pipeline development.  

Current efforts focus on validating attention-based fusion performance on paired histopathological and clinical records, followed by benchmarking lightweight quantized variants for edge deployment.

## 11. Expected Research Contribution
The intended contribution is a reproducible multimodal deep learning framework that demonstrates the diagnostic advantage of attention-guided feature integration over unimodal baselines for glioma subtyping, alongside practical insights into balancing classification accuracy and computational efficiency for edge-device clinical decision support.

## 12. Future Scope
- Integration of genomic/molecular biomarkers (e.g., IDH mutation, 1p/19q codeletion status).
- Whole-Slide Image (WSI) multi-instance learning (MIL) at gigapixel resolution.
- Explainable AI (XAI) spatial attention overlays for pathologist interpretability.
- Deployment and real-time benchmarking on physical edge hardware (e.g., NVIDIA Jetson / Raspberry Pi).

## 13. Academic Disclaimer
This project is an academic research and software simulation initiative developed for educational purposes. It is not a clinically certified or regulatory-approved medical diagnostic device. All public datasets and open-source libraries are acknowledged through their respective repositories and citations.
