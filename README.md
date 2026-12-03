<div align="center">

# Cross-Subject Classification of Acute Psychological Stress and Structured Exercise Using TabPFN v2

### Evaluating a Tabular Foundation Model on Multimodal Empatica E4 Wearable Biosignals Under Strict Leave-One-Subject-Out (LOSO) Validation

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![Model](https://img.shields.io/badge/Model-TabPFN%20v2-6A1B9A?style=for-the-badge)](https://www.nature.com/articles/s41586-024-08328-6)
[![Validation](https://img.shields.io/badge/Validation-LOSO%20%26%2010--Fold%20CV-0A66C2?style=for-the-badge)](#3-experimental-methodology)
[![YouTube](https://img.shields.io/badge/Presentation-Watch%20on%20YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtu.be/-0LD972IuQc)

**[English Report (PDF)](final_report/final-report-eng.pdf)** •
**[Indonesian Report (PDF)](final_report/final-report-id.pdf)** •
**[Presentation Slides (PDF)](slides/presentasi-akhir.pdf)** •
**[Notebooks](notebooks/)** •
**[Video Demo](https://youtu.be/-0LD972IuQc)**

---

**Dea Zasqia Pasaribu Malau** & **Adinda Muarriva**  
Department of Informatics, Faculty of Mathematics and Natural Sciences (FMIPA), Universitas Syiah Kuala  
*Course: Pemrograman untuk Sains Data dan Kecerdasan Artifisial (Master of Informatics, FMIPA USK)*

</div>

---

## Table of Contents

1. [Project Overview & Research Motivation](#1-project-overview--research-motivation)
2. [System Architecture & Pipeline](#2-system-architecture--pipeline)
3. [Dataset & Multimodal Feature Engineering](#3-dataset--multimodal-feature-engineering)
4. [Experimental Methodology](#4-experimental-methodology)
5. [Quantitative Results & Ablation Study](#5-quantitative-results--ablation-study)
6. [Visual Results Gallery](#6-visual-results-gallery)
7. [Presentation Video & Project Artifacts](#7-presentation-video--project-artifacts)
8. [Repository Structure](#8-repository-structure)
9. [Reproducibility Guide (Google Colab)](#9-reproducibility-guide-google-colab)
10. [Team & Author Contributions](#10-team--author-contributions)
11. [References & Citation](#11-references--citation)

---

## 1. Project Overview & Research Motivation

Distinguishing **acute psychological stress** from **structured physical exercise** using wrist-worn wearable sensors remains a challenging physiological confounding problem. Both states activate the sympathetic nervous system, elevating heart rate (HR) and electrodermal activity (EDA). Conventional wearable classification studies often rely on subject-dependent random splits (such as standard 10-Fold Cross-Validation), which introduce **subject leakage** and produce overly optimistic accuracy estimates that fail to generalize to unseen individuals.

This project investigates whether **TabPFN v2** (*Tabular Prior-data Fitted Network*, *Nature*, 2025), an in-context tabular foundation model pre-trained on millions of synthetic datasets, can outperform classical machine learning and gradient boosting baselines under strict **Leave-One-Subject-Out (LOSO)** validation on multimodal **Empatica E4** biosignals.

### Key Contributions
* **Subject-Leakage Audit (10-Fold CV vs. LOSO):** Systematically quantifies generalization drops when moving from subject-mixed 10-Fold CV to strict unseen-subject LOSO evaluation across 4 activity and affective classes (**Stress**, **Aerobic**, **Anaerobic**, and **Rest**).
* **Multimodal Feature Expansion with Peripheral Skin Temperature (`TEMP.csv`):** Extends the standard Empatica E4 biosignal feature set (BVP/HRV, HR, EDA, and 3-axis ACC) with dedicated peripheral skin temperature statistics and thermal trend descriptors.
* **Comprehensive Preprocessing & Modality Ablations:** Evaluates the real impact of correlation filtering ($r \le 0.8$), random oversampling, and individual sensor groups (ACC, EDA, BVP/HR, TEMP) on cross-subject Macro F1.
* **Physiological Explainability & Deployment Profiling:** Explains model decisions through **KernelSHAP** biomarker attribution and measures per-sample inference latency to assess feasibility in edge-to-cloud wearable monitoring architectures.

---

## 2. System Architecture & Pipeline

```mermaid
flowchart LR
    A[Empatica E4 Raw Signals<br/>BVP, HR, EDA, ACC, TEMP] --> B[Quality Control & Filtering<br/>Exclude f07 & f13 Stress<br/>562 Protocol Segments]
    B --> C[Multimodal Feature Extraction<br/>HRV, SCL/SCR, 3-Axis Kinematics,<br/>Skin Temp Dynamics]
    C --> D1[Unsupervised Diagnostics<br/>PCA & K-Means Clustering]
    C --> D2[Supervised Benchmark<br/>LR, SVM, RF, XGBoost,<br/>CatBoost, TabPFN v2]
    D2 --> E1[Validation Audit<br/>10-Fold CV vs. Strict LOSO]
    D2 --> E2[Ablation Studies<br/>Preprocessing & Sensor Modalities]
    D2 --> E3[Explainability & Latency<br/>KernelSHAP & Inference Profiling]
```

---

## 3. Dataset & Multimodal Feature Engineering

### Protocol & Class Distribution
Experiments are conducted on the **Wearable Device Dataset from Induced Stress and Structured Exercise Sessions** (*Scientific Data*, 2025) recorded with the **Empatica E4** wristband. Following the official dataset quality guidelines, corrupted stress recordings (`f07` and `f13`) are excluded, yielding **562 clean protocol segments**:

| Class Label | Protocol Description | Segments | Share (%) |
| :--- | :--- | :---: | :---: |
| **Stress** | Induced acute psychological stress (cognitive/mental stressors) | 234 | 41.64% |
| **Aerobic** | Structured aerobic physical exercise sessions | 120 | 21.35% |
| **Anaerobic** | High-intensity structured anaerobic exercise sessions | 106 | 18.86% |
| **Rest** | Baseline physiological resting intervals | 102 | 18.15% |
| **Total** | **All Curated Protocol Segments** | **562** | **100.00%** |

### Sensor Modalities & Engineered Features

| Modality | Source File | Sampling Rate | Extracted Signal Characteristics |
| :--- | :--- | :---: | :--- |
| **Blood Volume Pulse / HRV** | `BVP.csv`, `IBI.csv` | 64 Hz | Time-domain and variability descriptors capturing cardiovascular autonomic response |
| **Heart Rate** | `HR.csv` | 1 Hz | Central tendency, dispersion, range, and dynamic heart-rate response |
| **Electrodermal Activity** | `EDA.csv` | 4 Hz | Decomposition into tonic Skin Conductance Level (SCL) and phasic Skin Conductance Response (SCR) |
| **3-Axis Accelerometry** | `ACC.csv` | 32 Hz | Tri-axial motion intensity, vector magnitude statistics, and kinematic energy |
| **Skin Temperature (Expansion)** | `TEMP.csv` | 4 Hz | Mean, standard deviation, 5th-to-95th percentile change ratio, and linear thermal slope |

---

## 4. Experimental Methodology

1. **Unsupervised Exploratory Diagnostics:** Principal Component Analysis (PCA) and K-Means clustering are applied to inspect intrinsic class separability and confirm physiological overlap between acute stress and exercise states in reduced feature space.
2. **Model Benchmarking:** Six classifiers spanning linear, kernel, bagging, gradient boosting, and foundation model paradigms are evaluated under identical splits:
   * **Classical Baselines:** Logistic Regression, RBF-SVM, Random Forest
   * **Gradient Boosted Decision Trees:** XGBoost, CatBoost
   * **Tabular Foundation Model:** **TabPFN v2** (GPU-accelerated in-context learning, zero hyperparameter tuning)
3. **Validation Protocol:**
   * **10-Fold Stratified Cross-Validation:** Standard benchmark susceptible to subject leakage when segments from the same individual appear in both training and test folds.
   * **Leave-One-Subject-Out (LOSO):** Strict cross-subject evaluation where all segments of a held-out subject are reserved exclusively for testing.
4. **Ablation & Interpretability Suite:**
   * **Preprocessing Ablation:** Compares correlation filtering ($r \le 0.8$) and random oversampling against raw unpruned features.
   * **Sensor Modality Ablation:** Measures performance degradation when removing individual sensor streams and quantifies the added value of `TEMP.csv`.
   * **KernelSHAP & Latency Analysis:** Computes post-hoc feature attributions for the **Stress** class and benchmarks per-sample inference latency.

---

## 5. Quantitative Results & Ablation Study

### Table I: 4-Class Benchmark & Subject-Leakage Audit (10-Fold CV vs. LOSO)

| Model | 10-Fold Acc (%) | 10-Fold Macro F1 (%) | LOSO Acc (%) | LOSO Macro F1 (%) | LOSO Acc Drop |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | *See Report* | *See Report* | *See Report* | *See Report* | *See Report* |
| RBF-SVM | *See Report* | *See Report* | *See Report* | *See Report* | *See Report* |
| Random Forest | *See Report* | *See Report* | *See Report* | *See Report* | *See Report* |
| XGBoost | 88.79 | 87.94 | 84.34 | 83.19 | -4.45% |
| CatBoost | 88.26 | 87.65 | 85.23 | 84.42 | -3.03% |
| **TabPFN v2** | **93.24** | **92.98** | **92.88** | **92.38** | **-0.36%** |

> **Key Finding:** Under strict 4-class LOSO validation, **TabPFN v2** achieves **92.88% accuracy** and **92.38% Macro F1**, outperforming **CatBoost** by **+7.65%** in accuracy (+7.96% Macro F1) and **XGBoost** by **+8.54%** in accuracy (+9.19% Macro F1). Crucially, TabPFN v2 exhibits only a **-0.36%** accuracy drop from 10-Fold CV to LOSO, confirming superior cross-subject robustness compared to tree-based ensembles.

### Table II: Preprocessing Ablation Study (4-Class LOSO Macro F1 %)

| Preprocessing Configuration | XGBoost (%) | CatBoost (%) | TabPFN v2 (%) |
| :--- | :---: | :---: | :---: |
| Correlation Filter ($r \le 0.8$) Only | 80.46 | 83.70 | 90.17 |
| Baseline Pipeline (Corr Filter + Oversampling) | 79.58 | 83.16 | 88.75 |
| **Raw Features (No Oversampling)** | **83.19** | 84.42 | **92.38** |
| Raw Features + Oversampling | 82.87 | **85.87** | 91.22 |

> **Key Finding:** Aggressive correlation filtering ($r \le 0.8$) and synthetic/random oversampling degrade TabPFN v2 performance from **92.38%** down to **88.75%** (-3.63% Macro F1). Retaining raw multimodal features without oversampling preserves nuanced physiological interactions that TabPFN v2 leverages directly through in-context attention.

---

## 6. Visual Results Gallery

<table>
  <tr>
    <td align="center" width="50%">
      <img src="figures/fig1_pca_clusters.png" alt="PCA and K-Means Diagnostics" width="100%"/><br/>
      <b>Figure 1: PCA & K-Means Diagnostics</b><br/>
      <sub>Low-dimensional projection illustrating natural clustering structure and physiological overlap across Stress, Aerobic, Anaerobic, and Rest segments.</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/fig2_confusion_matrices_loso.png" alt="LOSO Confusion Matrices" width="100%"/><br/>
      <b>Figure 2: LOSO Confusion Matrices</b><br/>
      <sub>Class-wise error comparison showing how TabPFN v2 substantially reduces confusion between physiological stress and exercise states on unseen subjects.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="figures/fig3_sensor_ablation.png" alt="Sensor Modality Ablation" width="100%"/><br/>
      <b>Figure 3: Sensor Modality Ablation</b><br/>
      <sub>Impact of removing individual Empatica E4 sensor streams, highlighting the complementary roles of accelerometry, electrodermal, cardiovascular, and temperature signals.</sub>
    </td>
    <td align="center" width="50%">
      <img src="figures/fig4_shap_stress.png" alt="KernelSHAP Stress Attribution" width="100%"/><br/>
      <b>Figure 4: Stress Biomarker Attribution (KernelSHAP)</b><br/>
      <sub>Top physiological features driving acute psychological stress predictions, confirming alignment with autonomic nervous system responses.</sub>
    </td>
  </tr>
</table>

---

## 7. Presentation Video & Project Artifacts

### Video Presentation
Click the thumbnail below to watch the complete walkthrough of our methodology, experimental findings, and conclusions on YouTube:

<div align="center">
  <a href="https://youtu.be/-0LD972IuQc" target="_blank">
    <img src="https://img.youtube.com/vi/-0LD972IuQc/hqdefault.jpg" alt="Watch Presentation Video on YouTube" width="560" />
  </a>
  <br/>
  <sub><a href="https://youtu.be/-0LD972IuQc">https://youtu.be/-0LD972IuQc</a></sub>
</div>

### Complete Documentation & Deliverables

| Artifact | Language | Format | Path |
| :--- | :---: | :---: | :--- |
| Final Scientific Report (IEEEtran) | English | PDF / LaTeX | [`final-report-eng.pdf`](final_report/final-report-eng.pdf) · [`final-report-eng.tex`](final_report/final-report-eng.tex) |
| Final Scientific Report (IEEEtran) | Indonesian | PDF / LaTeX | [`final-report-id.pdf`](final_report/final-report-id.pdf) · [`final-report-id.tex`](final_report/final-report-id.tex) |
| Final Presentation Deck | Indonesian | PDF | [`presentasi-akhir.pdf`](slides/presentasi-akhir.pdf) |
| Feature Extraction Pipeline | Python | Jupyter Notebook | [`01_feature_extraction.ipynb`](notebooks/01_feature_extraction.ipynb) |
| LOSO Benchmark, Ablation & SHAP | Python | Jupyter Notebook | [`02_experiments_tabpfn_loso.ipynb`](notebooks/02_experiments_tabpfn_loso.ipynb) |

---

## 8. Repository Structure

```text
wearable-stress-exercise-tabpfn/
├── README.md                                 # Project documentation & results summary
├── figures/                                  # Publication-ready experimental visualizations
│   ├── fig1_pca_clusters.png                 # Unsupervised PCA & K-Means diagnostics
│   ├── fig2_confusion_matrices_loso.png      # Cross-subject LOSO confusion matrices
│   ├── fig3_sensor_ablation.png              # Multimodal sensor ablation chart
│   └── fig4_shap_stress.png                  # KernelSHAP biomarker attribution for stress
├── final_report/                             # Bilingual IEEE-formatted research reports
│   ├── final-report-eng.pdf                  # Compiled English report
│   ├── final-report-eng.tex                  # English LaTeX source
│   ├── final-report-id.pdf                   # Compiled Indonesian report
│   └── final-report-id.tex                   # Indonesian LaTeX source
├── notebooks/                                # Reproducible Google Colab notebooks
│   ├── 01_feature_extraction.ipynb           # Signal filtering & multimodal feature extraction
│   └── 02_experiments_tabpfn_loso.ipynb      # Benchmarking, ablations, SHAP, and latency
└── slides/                                   # Presentation materials
    └── presentasi-akhir.pdf                  # Final defense presentation slides
```

---

## 9. Reproducibility Guide (Google Colab)

### Prerequisites
* **Compute Environment:** Google Colab with GPU runtime enabled (tested on **NVIDIA Tesla T4**).
* **Dataset:** Download the *Wearable Device Dataset from Induced Stress and Structured Exercise Sessions* (Empatica E4) and place the archive inside `/content/drive/MyDrive/MegaProject_Wearable/`.
* **TabPFN Authentication:** Store your TabPFN access token securely in **Colab Secrets** (key icon on the left sidebar) under the name `TABPFN_TOKEN`. No API keys are hardcoded in this repository.

### Step 1: Signal Filtering & Feature Extraction
1. Open [`notebooks/01_feature_extraction.ipynb`](notebooks/01_feature_extraction.ipynb) in Google Colab.
2. Mount your Google Drive and verify the dataset path.
3. Run all cells sequentially to preprocess raw BVP, HR, EDA, ACC, and TEMP signals, apply subject quality filtering (`f07`, `f13`), and export `features_wearable.csv`.

### Step 2: LOSO Benchmarking, Ablations & Explainability
1. Open [`notebooks/02_experiments_tabpfn_loso.ipynb`](notebooks/02_experiments_tabpfn_loso.ipynb) in Google Colab and select **Runtime > Change runtime type > T4 GPU**.
2. Confirm that `TABPFN_TOKEN` is loaded safely via Colab Secrets:
   ```python
   import os
   from google.colab import userdata

   os.environ["TABPFN_TOKEN"] = userdata.get("TABPFN_TOKEN")
   ```
3. Run all cells to reproduce PCA/K-Means diagnostics, 10-Fold CV vs. LOSO benchmarks, preprocessing and sensor ablations, KernelSHAP explanations, latency profiles, and all 4 figures in `figures/`.

---

## 10. Team & Author Contributions

| Author | Affiliation | Key Contributions |
| :--- | :--- | :--- |
| **Dea Zasqia Pasaribu Malau** | Informatics, FMIPA, Universitas Syiah Kuala | Designed and implemented the Empatica E4 multimodal preprocessing and feature extraction pipeline (including `TEMP.csv` expansion), executed unsupervised PCA and K-Means diagnostics, and authored the methodology and discussion sections of the final report. |
| **Adinda Muarriva** | Informatics, FMIPA, Universitas Syiah Kuala | Implemented classical and gradient boosting baselines (Logistic Regression, RBF-SVM, Random Forest, XGBoost, CatBoost), executed TabPFN v2 LOSO benchmarks, preprocessing and sensor ablations, KernelSHAP attribution, latency profiling, and authored the literature review and experimental synthesis. |

---

## 11. References & Citation

### Primary References
1. Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025). *Accurate predictions on small data with a tabular foundation model*. **Nature**, 637, 319–326.
2. *Wearable Device Dataset from Induced Stress and Structured Exercise Sessions* (2025). **Scientific Data**.

### BibTeX Citation
```bibtex
@misc{malau2026tabpfn_wearable,
  author       = {Dea Zasqia Pasaribu Malau and Adinda Muarriva},
  title        = {Cross-Subject Classification of Acute Psychological Stress and Structured Exercise from Empatica E4 Biosignals Using TabPFN v2},
  year         = {2026},
  howpublished = {\url{[https://github.com/deazasqiamalau/wearable-stress-exercise-tabpfn](https://github.com/deazasqiamalau/wearable-stress-exercise-tabpfn)}},
  institution  = {Department of Informatics, FMIPA, Universitas Syiah Kuala}
}
```