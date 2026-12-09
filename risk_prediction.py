"""Diabetes risk prediction (educational project, NOT a diagnostic tool).
Dataset: Pima Indians Diabetes (NIDDK), 768 women aged 21+, public. See README for source/licence note.
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve, ConfusionMatrixDisplay)
SEED = 42
OUT, PBI = "outputs/", "powerbi/"

# 1. Load + data quality ------------------------------------------------------
df = pd.read_csv("data/diabetes.csv")
quality = {"rows": len(df), "columns": df.shape[1], "duplicate_rows": int(df.duplicated().sum()),
           "true_nulls": int(df.isna().sum().sum())}
# Biologically impossible zeros are hidden missing values
zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
hidden = {c: int((df[c] == 0).sum()) for c in zero_cols}
quality["hidden_missing_zeros"] = hidden
quality["hidden_missing_pct"] = {c: round(100 * v / len(df), 1) for c, v in hidden.items()}
df[zero_cols] = df[zero_cols].replace(0, np.nan)
quality["outcome_positive_pct"] = round(100 * df["Outcome"].mean(), 1)

# 2. Feature engineering ------------------------------------------------------
df["Insulin_missing"] = df["Insulin"].isna().astype(int)
df["SkinThickness_missing"] = df["SkinThickness"].isna().astype(int)
df["AgeGroup"] = pd.cut(df["Age"], [20, 30, 40, 50, 100], labels=["21-30", "31-40", "41-50", "51+"])
df["BMICategory"] = pd.cut(df["BMI"], [0, 18.5, 25, 30, 100],
                           labels=["Underweight", "Normal", "Overweight", "Obese"])
df["GlucoseBand"] = pd.cut(df["Glucose"], [0, 100, 125, 300], labels=["Normal", "Elevated", "High"])
df["Glucose_BMI"] = df["Glucose"] * df["BMI"] / 100
features = [c for c in df.columns if c not in ("Outcome", "AgeGroup", "BMICategory", "GlucoseBand")]

# 3. EDA figures ----------------------------------------------------------------
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(df[[c for c in features if "missing" not in c] + ["Outcome"]].corr(), annot=True, fmt=".2f",
            cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 8})
ax.set_title("Correlation heatmap"); fig.tight_layout(); fig.savefig(OUT + "figures/correlation.png", dpi=130); plt.close(fig)
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for a, c in zip(axes, ["Glucose", "BMI", "Age"]):
    sns.kdeplot(data=df, x=c, hue="Outcome", fill=True, common_norm=False, ax=a)
    a.set_title(f"{c} by outcome")
fig.tight_layout(); fig.savefig(OUT + "figures/distributions.png", dpi=130); plt.close(fig)

# 4. Split, models, CV -----------------------------------------------------------
X, y = df[features], df["Outcome"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
models = {
    "Logistic Regression": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                                     ("m", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED))]),
    "Random Forest": Pipeline([("imp", SimpleImputer(strategy="median")),
                               ("m", RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                     class_weight="balanced", random_state=SEED))]),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows, fitted = [], {}
for name, pipe in models.items():
    cv_auc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc")
    pipe.fit(Xtr, ytr); fitted[name] = pipe
    prob = pipe.predict_proba(Xte)[:, 1]; pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    rows.append({"Model": name, "CV_ROC_AUC_mean": round(cv_auc.mean(), 3), "CV_ROC_AUC_std": round(cv_auc.std(), 3),
                 "Test_Precision": round(precision_score(yte, pred), 3), "Test_Recall": round(recall_score(yte, pred), 3),
                 "Test_F1": round(f1_score(yte, pred), 3), "Test_ROC_AUC": round(roc_auc_score(yte, prob), 3),
                 "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)})
metrics = pd.DataFrame(rows); metrics.to_csv(PBI + "model_metrics.csv", index=False)
best = metrics.sort_values("CV_ROC_AUC_mean", ascending=False).iloc[0]["Model"]  # chosen on CV only, never on the test set

# 5. Plots: confusion matrices, ROC -----------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for a, (name, pipe) in zip(axes, fitted.items()):
    ConfusionMatrixDisplay.from_estimator(pipe, Xte, yte, display_labels=["No diabetes", "Diabetes"],
                                          cmap="Blues", ax=a, colorbar=False); a.set_title(name)
fig.tight_layout(); fig.savefig(OUT + "figures/confusion_matrices.png", dpi=130); plt.close(fig)
fig, ax = plt.subplots(figsize=(5.5, 5))
for name, pipe in fitted.items():
    fpr, tpr, _ = roc_curve(yte, pipe.predict_proba(Xte)[:, 1])
    ax.plot(fpr, tpr, label=f"{name} (AUC {metrics.set_index('Model').loc[name,'Test_ROC_AUC']})")
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.legend(loc="lower right"); ax.set_title("ROC curves (held-out test set)")
fig.tight_layout(); fig.savefig(OUT + "figures/roc.png", dpi=130); plt.close(fig)

# 6. Feature importance ---------------------------------------------------------------
rf = fitted["Random Forest"].named_steps["m"].feature_importances_
lr = np.abs(fitted["Logistic Regression"].named_steps["m"].coef_[0])
imp = pd.DataFrame({"Feature": features, "RF_Importance": rf.round(4), "LR_AbsCoef": lr.round(4)}) \
        .sort_values("RF_Importance", ascending=False)
imp.to_csv(PBI + "feature_importance.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 5)); top = imp.head(8).iloc[::-1]
ax.barh(top["Feature"], top["RF_Importance"], color="#2b6cb0"); ax.set_title("Random Forest feature importance (top 8)")
fig.tight_layout(); fig.savefig(OUT + "figures/feature_importance.png", dpi=130); plt.close(fig)

# 7. Power BI exports ---------------------------------------------------------------------
full = df.copy()
full["Risk_Score"] = fitted[best].predict_proba(X)[:, 1].round(4)   # note: in-sample for train rows
full["Split"] = np.where(full.index.isin(Xte.index), "Test", "Train")
full["Risk_Band"] = pd.cut(full["Risk_Score"], [-0.01, 0.33, 0.66, 1.0], labels=["Low", "Medium", "High"])
full["Actual"] = full["Outcome"].map({0: "No diabetes", 1: "Diabetes"})
full.to_csv(PBI + "patients_scored.csv", index=False)
grp = pd.concat([full.groupby(col, observed=True)["Outcome"].agg(["count", "mean"]).reset_index()
                 .rename(columns={col: "Group", "count": "Patients", "mean": "Diabetes_Rate"}).assign(Dimension=col)
                 for col in ["AgeGroup", "BMICategory", "GlucoseBand"]])
grp["Diabetes_Rate"] = grp["Diabetes_Rate"].round(3); grp.to_csv(PBI + "risk_by_group.csv", index=False)

# 8. Dashboard preview (matplotlib stand-in for the Power BI page) -----------------------------
fig = plt.figure(figsize=(13, 7.5)); gs = fig.add_gridspec(2, 3)
for i, d in enumerate(["AgeGroup", "BMICategory", "GlucoseBand"]):
    a = fig.add_subplot(gs[0, i]); g = grp[grp.Dimension == d]
    a.bar(g["Group"].astype(str), g["Diabetes_Rate"] * 100, color="#2b6cb0"); a.set_title(f"Diabetes rate by {d} (%)")
a = fig.add_subplot(gs[1, 0]); m = metrics.set_index("Model")[["Test_Precision", "Test_Recall", "Test_F1", "Test_ROC_AUC"]]
m.T.plot.bar(ax=a, rot=20); a.set_title("Test-set model performance"); a.set_ylim(0, 1); a.legend(fontsize=7)
a = fig.add_subplot(gs[1, 1]); sns.countplot(data=full[full.Split == "Test"], x="Risk_Band", hue="Actual", ax=a,
                                             order=["Low", "Medium", "High"]); a.set_title("Test patients by risk band")
a = fig.add_subplot(gs[1, 2]); top = imp.head(6).iloc[::-1]; a.barh(top["Feature"], top["RF_Importance"], color="#2b6cb0")
a.set_title("Top drivers (RF)")
fig.suptitle("Preview of dashboard layout (educational model, not a diagnosis)", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT + "figures/dashboard_preview.png", dpi=120); plt.close(fig)

json.dump({"data_quality": quality, "best_model": best, "n_train": len(Xtr), "n_test": len(Xte)},
          open(OUT + "summary.json", "w"), indent=1)
print(json.dumps(quality, indent=1)); print(metrics.to_string(index=False)); print("best:", best)
print(imp.head(6).to_string(index=False)); print(grp.to_string(index=False))
