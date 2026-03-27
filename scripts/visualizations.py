"""
visualizations.py
Generates EDA and model performance charts saved to /outputs.
Run: python scripts/visualizations.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os, warnings, joblib
warnings.filterwarnings("ignore")

from sklearn.metrics import roc_curve, auc, confusion_matrix

RAW_PATH   = os.path.join(os.path.dirname(__file__), "../data/patient_data.csv")
PROC_PATH  = os.path.join(os.path.dirname(__file__), "../data/processed_data.csv")
PRED_PATH  = os.path.join(os.path.dirname(__file__), "../outputs/predictions.csv")
FI_PATH    = os.path.join(os.path.dirname(__file__), "../outputs/feature_importance.csv")
OUT_DIR    = os.path.join(os.path.dirname(__file__), "../outputs")
os.makedirs(OUT_DIR, exist_ok=True)

PALETTE = ["#2c3e50","#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6","#1abc9c"]
sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=1.1)
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})


def save_fig(name: str):
    plt.savefig(os.path.join(OUT_DIR, name)); plt.close()
    print(f"  💾  {name}")


def plot_readmission_rate_by_diagnosis(df):
    rates = df.groupby("primary_diagnosis")["readmitted_30days"].mean().sort_values(ascending=True) * 100
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [PALETTE[1] if v == rates.max() else PALETTE[2] for v in rates.values]
    ax.barh(rates.index, rates.values, color=colors, edgecolor="white")
    ax.axvline(df["readmitted_30days"].mean() * 100, color="black", lw=1.2, ls="--", label="Overall avg")
    ax.set_xlabel("Readmission Rate (%)")
    ax.set_title("30-Day Readmission Rate by Diagnosis", fontsize=13, fontweight="bold")
    ax.legend()
    for i, v in enumerate(rates.values):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)
    save_fig("01_readmission_by_diagnosis.png")


def plot_age_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].hist(df[df["readmitted_30days"]==0]["age"], bins=30, alpha=0.7,
                 color=PALETTE[2], label="Not Readmitted", edgecolor="white")
    axes[0].hist(df[df["readmitted_30days"]==1]["age"], bins=30, alpha=0.7,
                 color=PALETTE[1], label="Readmitted", edgecolor="white")
    axes[0].set_title("Age Distribution by Readmission", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Age"); axes[0].legend()

    age_rate = df.groupby(pd.cut(df["age"], bins=[18,30,45,60,75,100],
                                  labels=["18-30","31-45","46-60","61-75","75+"])
                          )["readmitted_30days"].mean() * 100
    axes[1].bar(age_rate.index.astype(str), age_rate.values, color=PALETTE[3], edgecolor="white")
    axes[1].set_title("Readmission Rate by Age Group", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Readmission Rate (%)")
    plt.tight_layout()
    save_fig("02_age_distribution.png")


def plot_length_of_stay(df):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.boxplot(
        [df[df["readmitted_30days"]==0]["length_of_stay"],
         df[df["readmitted_30days"]==1]["length_of_stay"]],
        labels=["Not Readmitted", "Readmitted"],
        patch_artist=True,
        boxprops=dict(facecolor=PALETTE[2], alpha=0.7),
    )
    ax.set_ylabel("Length of Stay (days)")
    ax.set_title("Length of Stay vs Readmission", fontsize=13, fontweight="bold")
    save_fig("03_length_of_stay.png")


def plot_insurance_readmission(df):
    ins = df.groupby("insurance")["readmitted_30days"].mean().sort_values(ascending=False) * 100
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(ins.index, ins.values,
                  color=[PALETTE[1] if v == ins.max() else PALETTE[2] for v in ins.values],
                  edgecolor="white")
    ax.set_ylabel("Readmission Rate (%)")
    ax.set_title("Readmission Rate by Insurance Type", fontsize=13, fontweight="bold")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f"{bar.get_height():.1f}%", ha="center", fontsize=10)
    save_fig("04_insurance_readmission.png")


def plot_feature_importance():
    if not os.path.exists(FI_PATH):
        print("  ⚠️  Feature importance file not found, skipping."); return
    fi = pd.read_csv(FI_PATH).head(12).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = [PALETTE[1] if i >= len(fi)-3 else PALETTE[2] for i in range(len(fi))]
    ax.barh(fi["feature"], fi["importance"], color=colors, edgecolor="white")
    ax.set_title("Top Feature Importances", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    save_fig("05_feature_importance.png")


def plot_roc_curve():
    if not os.path.exists(PRED_PATH):
        print("  ⚠️  Predictions file not found, skipping."); return
    preds = pd.read_csv(PRED_PATH)
    fpr, tpr, _ = roc_curve(preds["actual"], preds["probability"])
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color=PALETTE[2], lw=2.5, label=f"ROC Curve (AUC = {roc_auc:.3f})")
    ax.plot([0,1],[0,1], color="gray", lw=1, ls="--", label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.1, color=PALETTE[2])
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    save_fig("06_roc_curve.png")


def plot_confusion_matrix():
    if not os.path.exists(PRED_PATH):
        return
    preds = pd.read_csv(PRED_PATH)
    cm = confusion_matrix(preds["actual"], preds["predicted"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Readmit","Readmit"],
                yticklabels=["No Readmit","Readmit"],
                linewidths=0.5)
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
    ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold")
    save_fig("07_confusion_matrix.png")


def plot_risk_distribution():
    if not os.path.exists(PRED_PATH):
        return
    preds = pd.read_csv(PRED_PATH)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].hist(preds[preds["actual"]==0]["probability"], bins=30, alpha=0.7,
                 color=PALETTE[2], label="Not Readmitted", edgecolor="white")
    axes[0].hist(preds[preds["actual"]==1]["probability"], bins=30, alpha=0.7,
                 color=PALETTE[1], label="Readmitted", edgecolor="white")
    axes[0].set_title("Predicted Probability Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Readmission Probability"); axes[0].legend()

    risk_counts = preds["risk_level"].value_counts()
    axes[1].pie(risk_counts.values, labels=risk_counts.index, autopct="%1.1f%%",
                colors=[PALETTE[3], PALETTE[4], PALETTE[1]], startangle=140)
    axes[1].set_title("Patient Risk Level Distribution", fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_fig("08_risk_distribution.png")


def main():
    print("=" * 55)
    print("  GENERATING VISUALIZATIONS")
    print("=" * 55)
    df = pd.read_csv(RAW_PATH)
    print(f"✅  Loaded {len(df):,} patients\n")

    print("Generating EDA charts:")
    plot_readmission_rate_by_diagnosis(df)
    plot_age_distribution(df)
    plot_length_of_stay(df)
    plot_insurance_readmission(df)

    print("\nGenerating model performance charts:")
    plot_feature_importance()
    plot_roc_curve()
    plot_confusion_matrix()
    plot_risk_distribution()

    print(f"\n✅  All charts saved → {OUT_DIR}")


if __name__ == "__main__":
    main()
