# Diabetes Patient Risk Prediction (educational project)

> **Not a medical tool.** This model is trained on a small public research dataset to practise data science.
> Its output is a statistical risk score, not a diagnosis, and must never guide clinical decisions.

## Goal
Predict whether a patient has diabetes from routine measurements, compare two models, and present risk patterns
and model performance in a Power BI dashboard.

## Data
Pima Indians Diabetes dataset (NIDDK): 768 women aged 21+, 8 measurements + outcome. Downloaded from a public
GitHub mirror. **Before publishing, check the licence/terms on the original UCI/Kaggle page and cite the source here.**
The data is de-identified; no attempt was made to re-identify anyone.

## Method (`risk_prediction.py`)
1. **Data quality:** 0 nulls and 0 duplicates, but zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are
   impossible values, i.e. hidden missing data (Insulin 48.7%, SkinThickness 29.6%, BloodPressure 4.6%, BMI 1.4%, Glucose 0.7%).
   They were converted to missing and median-imputed inside the sklearn pipeline (fit on training data only, so no leakage).
2. **EDA:** class balance (34.9% positive), distributions by outcome, correlation heatmap.
3. **Feature engineering:** age group, BMI category, glucose band, Glucose x BMI, missing-value flags for Insulin and SkinThickness.
4. **Modelling:** stratified 80/20 split (614 train / 154 test); Logistic Regression and Random Forest (class_weight balanced);
   5-fold CV on the training set. The final model was chosen on CV ROC-AUC, never on the test set.
5. **Evaluation (test set, threshold 0.5):** see `powerbi/model_metrics.csv`.

| Model | CV ROC-AUC | Precision | Recall | F1 | Test ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.843 | 0.609 | 0.722 | 0.661 | 0.817 |
| Random Forest | 0.833 | 0.576 | 0.704 | 0.633 | 0.822 |

Confusion matrix (Logistic Regression): TN 75, FP 25, FN 15, TP 39.

## Findings
Diabetes rate rises from 8.6% (normal glucose band) to 59.3% (high band), and from 6.5% (normal BMI) to 46.2% (obese).
Glucose, a Glucose x BMI interaction, age and BMI are the strongest predictors.

## Limitations
- Small dataset (768 rows), one population (women of Pima heritage, 21+). Results will not generalise to other groups.
- Missing Insulin (about half) and SkinThickness values were imputed, which adds uncertainty.
- Precision about 0.6: roughly 4 in 10 high-risk flags are false alarms. Recall about 0.7: about 3 in 10 cases are missed.
- 154 test patients means wide confidence intervals; differences between the two models are within noise.
- Not clinically validated; no calibration, fairness or external validation done.
- `Risk_Score` for rows marked `Split = Train` is in-sample; use Test rows for any performance claim.

## Run it
```
pip install -r requirements.txt
python risk_prediction.py
```
Outputs: `outputs/figures/*.png`, `outputs/summary.json`, `powerbi/*.csv`. Dashboard steps: `powerbi/BUILD_DASHBOARD.md`.
