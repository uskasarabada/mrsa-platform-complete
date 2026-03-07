# MRSA SNP Resistance Predictor
### A Machine Learning Research Platform for Antibiotic Resistance Genomics

> **Research Question:** *To what extent can machine learning models trained on genomic SNP features
> predict oxacillin resistance in Staphylococcus aureus, and which mutations most strongly drive
> MRSA-associated resistance patterns?*

---

## Background

Methicillin-resistant *Staphylococcus aureus* (MRSA) is one of the most clinically significant
antibiotic-resistant pathogens worldwide, responsible for over 100,000 deaths annually. Resistance
to oxacillin (a methicillin proxy) renders beta-lactam antibiotics — the most widely used antibiotic
class — ineffective. Early, accurate prediction of resistance phenotype from genomic data has direct
implications for treatment decisions and surveillance.

Single-nucleotide polymorphisms (SNPs) capture genome-wide variation across isolates without
requiring prior knowledge of which specific genes are involved. Machine learning models trained on
SNP matrices can identify resistance signatures across thousands of genomic positions simultaneously,
outperforming traditional single-marker association tests and enabling interpretable identification
of the most predictive mutations.

---

## Features

| Capability | Details |
|---|---|
| Data ingestion | CSV/TSV upload; flexible phenotype label normalization |
| Preprocessing | Missing value imputation, variance filtering, stratified split |
| Models | Logistic Regression, Random Forest, XGBoost, SVM |
| Evaluation | Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, 5-fold CV |
| Interpretability | Feature importance + SHAP values per model |
| Sample prediction | Per-isolate resistance probability + SHAP-based explanation |
| Demo data | Synthetic SNP dataset (clearly labeled as synthetic) |

---

## Project Structure

```
mrsa-platform/
├── backend/
│   ├── main.py          # FastAPI app — all API routes
│   ├── preprocess.py    # Data ingestion and preprocessing pipeline
│   ├── pipeline.py      # ML training, evaluation, SHAP, interpretability
│   └── requirements.txt
├── frontend/
│   ├── src/app/
│   │   ├── page.tsx           # Landing page
│   │   ├── dataset/page.tsx   # Dataset Explorer
│   │   ├── train/page.tsx     # Model Training Dashboard
│   │   ├── insights/page.tsx  # Mutation Insights / Interpretability
│   │   ├── predict/page.tsx   # Sample Prediction
│   │   └── methodology/page.tsx # Methodology + Why RMP
│   ├── src/components/        # Reusable UI components
│   └── src/lib/               # API client + utilities
├── data/
│   ├── demo_snp.csv           # Synthetic demo dataset
│   └── generate_demo.py       # Demo data generation script
├── docs/
│   └── datasets.md            # Dataset formatting guide + public data sources
└── README.md
```

---

## Quickstart

### 1. Backend

```bash
cd mrsa-platform/backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 2. Frontend

```bash
cd mrsa-platform/frontend
npm install
npm run dev
```

Open **http://localhost:3000** in your browser.

### 3. Run the Demo

1. Navigate to **Dataset** → click **Load Synthetic Demo**
2. Navigate to **Train** → select models → click **Run Training Pipeline**
3. Navigate to **Insights** → select a model to see top SNP rankings
4. Navigate to **Predict** → load test isolates → select one → **Generate Prediction**

---

## Input Data Format

See `docs/datasets.md` for the full guide.

**Minimum required:** a CSV where rows are isolates, columns are SNP features, and one column
contains a binary resistance label (1=Resistant, 0=Susceptible).

Configure column names in `backend/preprocess.py`:
```python
ISOLATE_ID_COL = "isolate_id"
LABEL_COL      = "oxacillin_resistance"
```

---

## Models

| Model | Notes |
|---|---|
| Logistic Regression | L2-regularized; class-balanced; requires scaling |
| Random Forest | 200 trees; balanced class weights; no scaling needed |
| XGBoost | Gradient boosting; handles sparse SNP matrices well |
| SVM | RBF kernel; class-balanced; requires scaling |

---

## Evaluation

Primary metric: **ROC-AUC** (accounts for class imbalance across all thresholds).
Secondary: **F1**, Precision, Recall. Accuracy is reported but deprioritized.

Cross-validation: Stratified 5-fold, using the full dataset.

---

## Interpretability

- **Feature importance** (RF / XGBoost native): global measure of each SNP's contribution.
- **SHAP values**: model-agnostic, additive decomposition of predictions. TreeExplainer used
  for tree models; LinearExplainer for Logistic Regression.
- Per-sample SHAP on the Prediction page shows which specific mutations pushed a given
  isolate toward or away from resistance.

---

## Scientific Limitations

- Predictive association does not imply causal mechanism.
- Results may not generalize across geographic regions, collection periods, or sequencing methods.
- High-dimensional SNP data with limited samples risks overfitting — regularization and CV are essential.
- All biological interpretations require independent wet-lab validation.
- Class imbalance in public datasets can bias models; balanced class weights partially mitigate this.

---

## Supported Public Datasets

- **PATRIC / BV-BRC** — curated S. aureus AMR phenotypes + genomes
- **NCBI Pathogen Detection** — real-time surveillance WGS data
- **ENA** — European sequencing archive
- **CARD** — resistance gene annotation and ontology
- **Published GWAS-style matrices** — Moradigaravand et al. (2017) and others

---

## Future Work

- Phylogeny-aware validation to prevent clonal overlap inflation
- Multi-drug resistance profiling (vancomycin, daptomycin, linezolid)
- Pan-genome feature integration (accessory gene presence/absence)
- GWAS baseline comparison (Fisher's exact test per SNP)
- Graph neural network approaches on genome graphs

---

## Why This Aligns with RMP

This project demonstrates interdisciplinary research at the intersection of computational biology,
statistics, and machine learning. It reflects the full scientific method in computational form:
hypothesis formation (which SNPs predict resistance?), experimental design (model selection, evaluation
strategy), data collection and cleaning, analysis, interpretation, and critical assessment of limitations.
RMP's mentorship model would enable deeper investigation — phylogeny-aware analysis, multi-drug resistance
extension, or wet-lab collaboration — that would strengthen both the scientific rigor and real-world
impact of this research.

---

*Demo data is synthetic and does not represent real bacterial isolates or patient data.*
