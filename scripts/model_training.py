"""
model_training.py
Trains Random Forest & Logistic Regression models, evaluates them,
and saves the best model to /models/.
Run: python scripts/model_training.py
"""

import pandas as pd
import numpy as np
import os
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, accuracy_score, f1_score, precision_score, recall_score
)
from sklearn.model_selection import cross_val_score

TRAIN_PATH = os.path.join(os.path.dirname(__file__), "../data/train_data.csv")
TEST_PATH  = os.path.join(os.path.dirname(__file__), "../data/test_data.csv")
MODEL_DIR  = os.path.join(os.path.dirname(__file__), "../models")
OUT_DIR    = os.path.join(os.path.dirname(__file__), "../outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def load() -> tuple:
    train = pd.read_csv(TRAIN_PATH)
    test  = pd.read_csv(TEST_PATH)
    X_train = train.drop("readmitted_30days", axis=1)
    y_train = train["readmitted_30days"]
    X_test  = test.drop("readmitted_30days", axis=1)
    y_test  = test["readmitted_30days"]
    print(f"✅  Train: {X_train.shape}  |  Test: {X_test.shape}")
    print(f"    Positive rate (train): {y_train.mean()*100:.1f}%")
    return X_train, X_test, y_train, y_test


def train_models(X_train, y_train) -> dict:
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.1,
            subsample=0.8, random_state=42),
    }

    trained = {}
    print("\n── Training models ──────────────────────────")
    for name, model in models.items():
        print(f"  Training {name} …", end=" ")
        model.fit(X_train, y_train)
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
        print(f"CV AUC: {cv.mean():.3f} ± {cv.std():.3f}")
        trained[name] = model

    return trained


def evaluate(models: dict, X_test, y_test) -> str:
    print("\n── Test Set Evaluation ──────────────────────")
    results = {}

    for name, model in models.items():
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        auc  = roc_auc_score(y_test, y_proba)
        acc  = accuracy_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec  = recall_score(y_test, y_pred)

        results[name] = {"AUC": auc, "Accuracy": acc, "F1": f1,
                         "Precision": prec, "Recall": rec}

        print(f"\n  {name}:")
        print(f"    AUC={auc:.3f}  Acc={acc:.3f}  F1={f1:.3f}  "
              f"Prec={prec:.3f}  Recall={rec:.3f}")

    best_name = max(results, key=lambda k: results[k]["AUC"])
    print(f"\n🏆  Best model: {best_name}  (AUC={results[best_name]['AUC']:.3f})")

    # Save results summary
    results_df = pd.DataFrame(results).T.round(4)
    results_df.to_csv(os.path.join(OUT_DIR, "model_results.csv"))
    print(f"💾  Results saved → outputs/model_results.csv")

    return best_name


def save_best(models: dict, best_name: str, X_test, y_test):
    model   = models[best_name]
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred  = model.predict(X_test)

    joblib.dump(model, os.path.join(MODEL_DIR, "readmission_model.pkl"))
    joblib.dump(best_name, os.path.join(MODEL_DIR, "best_model_name.pkl"))
    print(f"\n💾  Best model saved → models/readmission_model.pkl")

    # Save predictions
    preds_df = pd.DataFrame({
        "actual":        y_test.values,
        "predicted":     y_pred,
        "probability":   y_proba.round(4),
        "risk_level":    pd.cut(y_proba, bins=[0, 0.3, 0.6, 1.0],
                                labels=["Low", "Medium", "High"])
    })
    preds_df.to_csv(os.path.join(OUT_DIR, "predictions.csv"), index=False)
    print(f"💾  Predictions saved → outputs/predictions.csv")

    # Feature importance (if applicable)
    if hasattr(model, "feature_importances_"):
        feat_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))
        fi = pd.DataFrame({
            "feature":   feat_cols,
            "importance": model.feature_importances_
        }).sort_values("importance", ascending=False)
        fi.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"), index=False)
        print(f"💾  Feature importance saved → outputs/feature_importance.csv")
        print(f"\n🔑  Top 10 features:")
        print(fi.head(10).to_string(index=False))

    # Confusion matrix summary
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n📊  Confusion Matrix:\n{cm}")

    auc = roc_auc_score(y_test, y_proba)
    print(f"\n✅  Final Model AUC: {auc:.4f}")


def main():
    print("=" * 55)
    print("  HOSPITAL READMISSION — MODEL TRAINING")
    print("=" * 55)

    X_train, X_test, y_train, y_test = load()
    models   = train_models(X_train, y_train)
    best     = evaluate(models, X_test, y_test)
    save_best(models, best, X_test, y_test)

    print("\n✅  Model training complete!")


if __name__ == "__main__":
    main()
