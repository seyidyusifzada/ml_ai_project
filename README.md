# End-to-End Machine Learning Study: Predicting Severe Social Media Addiction

- **Student Name:** Seyid Yusifzada
- **Group Number:** M636i
- **Dataset Source:** Kaggle — *Social Media Addiction and Mental Wellbeing Dataset* (`data/social_media_addiction_mental_wellbeing.csv`, 1,500 rows, 30 columns)
- **Chosen Extension (Twist):** Option 1 — Imbalance Study (Class Weighting, Inside-Fold Random Undersampling, and Out-of-Fold Decision-Threshold Tuning)

## Project Summary

This repository contains the complete, reproducible machine learning study predicting **Severe Social Media Addiction** (`Addiction_Level == "Severe"`, 18.0% positive class, n = 270 / 1,500) from behavioral, platform-usage, sleep, and psychological-symptom features. To prevent target leakage, `User_ID` (unique identifier) and `Mental_Wellbeing_Score` (composite co-outcome) are excluded prior to splitting, and all imputation, scaling, one-hot encoding, and resampling steps are fitted strictly inside training folds.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── run_pipeline.py                                  # Single-command reproducible pipeline script
├── ML_Project_Seyid_Yusifzada.ipynb                 # Reproducible Jupyter notebook wrapper
├── ML_Project_Report_Seyid_Yusifzada.pdf            # Final academic report (6 pages)
├── data/
│   └── social_media_addiction_mental_wellbeing.csv  # Kaggle dataset (1,500 rows, 30 columns)
├── src/
│   ├── __init__.py
│   └── pipeline.py                                  # Modular EDA, preprocessing, CV tuning, diagnostics & Twist 1
├── figures/                                         # High-DPI figures embedded in the PDF report
│   ├── fig1_eda_overview.png
│   ├── fig2_learning_curve.png
│   ├── fig3_feature_importance.png
│   ├── fig4_test_confusion_matrix.png
│   └── fig5_imbalance_threshold.png
└── results/                                         # Exported CSV tables and JSON summary
    ├── model_comparison.csv
    ├── imbalance_study.csv
    └── final_summary.json
```

## How to Run

1. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # On Windows: .venv\Scripts\activate
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the complete pipeline from start to finish:**
   ```bash
   python run_pipeline.py
   ```
   Using `RANDOM_STATE = 42`, the script reproduces every table in `results/` and every figure in `figures/` reported in the accompanying PDF report.
