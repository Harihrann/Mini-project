# Attention-Based Multimodal Fusion of Histopathological Images and Clinical Data for Glioma Subtype Classification

**Team:** TEAMNO314  
**Members:** Hariharan, Kevin, Vaishak  
**Guide:** Jaba Jasphin, Assistant Professor, Department of AIML

## Project overview

This repository contains an executable research prototype demonstrating a two-branch multimodal deep-learning pipeline:

1. **Image branch:** a compact CNN extracts visual representations from an uploaded histopathology image patch.
2. **Clinical branch:** a multilayer perceptron processes five structured clinical/molecular features.
3. **Attention fusion:** a learned attention module calculates normalized image and clinical modality weights.
4. **Classifier:** the weighted fused representation is passed to a binary demonstration classifier.

The interface is built with Streamlit. Training and evaluation are performed with PyTorch and scikit-learn.

## Important data and medical-use notice

The included training script generates **synthetic demonstration data**. The generated image textures are procedural patterns, not histopathology slides. The clinical values are artificial and do not represent real people.

The labels are named `LGG-like demo class` and `GBM-like demo class` only to illustrate a binary classification workflow. This prototype has **not** been trained, tested, or validated on TCGA, hospital, or other patient data. Its output is not a diagnosis, clinical probability, or treatment recommendation. Do not use it for medical decisions.

Any metrics produced by the bundled training script describe performance on a synthetic hold-out split only. They must not be reported as clinical or real-dataset performance.

## Repository structure

```text
Glioma_Multimodal_GitHub_Prototype/
├── app.py
├── train_demo_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── model.py
│   └── data.py
├── data/
│   └── README.md
└── outputs/
    └── README.md
```

After training, the following files are generated:
- `glioma_attention_demo.pt` - trained demonstration model and clinical normalization values
- `outputs/demo_metrics.json` - synthetic hold-out metrics
- `outputs/training_history.json` - training loss history
- `outputs/training_loss.png`
- `outputs/confusion_matrix.png`
- `outputs/roc_curve.png`

## Setup

Use Python 3.10 or 3.11.

### 1. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

For a CUDA-enabled system, install the PyTorch build compatible with your CUDA version using the official PyTorch installation selector.

### 3. Train the demonstration model

```bash
python train_demo_model.py
```

The script creates synthetic data, trains the model, evaluates it on a held-out synthetic test split, and saves the model and plots.

### 4. Launch the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser. Upload a PNG/JPG image patch, enter the demonstration clinical variables, and run the multimodal pipeline.

## Clinical feature schema used by this demo

The model expects these five features in this exact order:

| Feature | Encoding |
|---|---|
| `age_years` | Numeric age |
| `idh_mutation_status` | 1 = mutated, 0 = wild-type; UI unknown is represented by 0.5 |
| `atrx_loss_status` | 1 = present, 0 = absent; UI unknown is represented by 0.5 |
| `mgmt_methylation_status` | 1 = methylated, 0 = unmethylated; UI unknown is represented by 0.5 |
| `necrosis_score` | Demonstration numeric score from 0 to 1 |

These fields are a prototype input schema, not a claim that these are sufficient clinical variables for glioma classification. For a real study, the feature schema must be derived from the selected dataset and documented with its definitions, units, missingness and label criteria.

## Model architecture

Let `z_img` be the CNN image embedding and `z_clin` be the clinical MLP embedding. The attention module computes:

```text
[a_img, a_clin] = softmax(Attention(concat(z_img, z_clin)))
z_fused = a_img * z_img + a_clin * z_clin
prediction = sigmoid(Classifier(z_fused))
```

The two attention weights sum to one. They describe the model's learned modality weighting for an input; they should not be interpreted as clinical explanations or causal importance.

## Replacing synthetic data with a real research dataset

Before using a real dataset, you must:
1. Confirm that the dataset license and access conditions permit your use.
2. Obtain the required approvals and de-identification assurances where applicable.
3. Define the exact patient-level labels and inclusion/exclusion criteria.
4. Link image patches and clinical records using a valid, de-identified patient/sample key.
5. Split data at patient level before patch extraction or augmentation to prevent data leakage.
6. Fit preprocessing statistics on training data only.
7. Keep a separate validation set for model selection and a held-out test set for final evaluation.
8. Report class balance, missing clinical values, patient counts and image counts.
9. Compare image-only, clinical-only, simple concatenation and attention-fusion baselines.
10. Report confidence intervals and external validation where feasible.

The bundled synthetic generator is intentionally isolated in `src/data.py`; it is not a substitute for a real dataset loader.

## Suggested future work

- Replace synthetic data generation with a verified paired histopathology/clinical dataset loader.
- Add patient-level data splitting and reproducible experiment configuration.
- Compare unimodal and multimodal baselines.
- Add stratified cross-validation and confidence intervals.
- Evaluate robustness to missing modalities.
- Add model interpretability and external validation.
- Explore edge-device optimization only after the model is validated on an appropriate dataset.

## Team

- Hariharan
- Kevin
- Vaishak

**Guide:** Jaba Jasphin, Assistant Professor, Department of AIML  
**Team ID:** TEAMNO314
