import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Import the exact feature contract from Person 1's pipeline
from data_pipeline import ALL_FEATURES

KNOWN_PATH = os.path.join("data", "processed_known.csv")
CAND_PATH = os.path.join("data", "processed_candidates.csv")
MODEL_OUT_PATH = "model_kepler.pkl"
EVAL_OUT_PATH = os.path.join("data", "model_evaluation.json")


def main():
    # ==========================================================================
    # STEP 1: Load Person 1's Cleaned & Engineered Datasets
    # ==========================================================================
    if not os.path.exists(KNOWN_PATH) or not os.path.exists(CAND_PATH):
        raise FileNotFoundError(
            "Missing processed CSV files in 'data/'. Run 'python data_pipeline.py' first."
        )

    print("1. Loading processed datasets from Person 1...")
    known_df = pd.read_csv(KNOWN_PATH)
    cand_df = pd.read_csv(CAND_PATH)

    X = known_df[ALL_FEATURES]
    y = known_df["target"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"   Train samples: {len(X_train):,} | Test samples: {len(X_test):,} | Features: {len(ALL_FEATURES)}")

    # ==========================================================================
    # STEP 2: Train Baseline Models (k-NN + Default HistGradientBoosting)
    # ==========================================================================
    print("\n2. Training baseline models (k-NN & HistGradientBoosting)...")

    # StandardScaler is required for distance-based k-NN (and used by Person 3's /api/predict)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    knn_model = KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)
    knn_model.fit(X_train_scaled, y_train)
    knn_probs = knn_model.predict_proba(X_test_scaled)[:, 1]
    knn_auc = roc_auc_score(y_test, knn_probs)
    knn_acc = accuracy_score(y_test, (knn_probs >= 0.5).astype(int))

    base_hgb = HistGradientBoostingClassifier(random_state=42)
    base_hgb.fit(X_train, y_train)
    base_hgb_probs = base_hgb.predict_proba(X_test)[:, 1]
    base_hgb_auc = roc_auc_score(y_test, base_hgb_probs)

    print(f"   [Baseline k-NN]              ROC AUC: {knn_auc:.4f} | Accuracy: {knn_acc:.4f}")
    print(f"   [Baseline HistGradBoosting]  ROC AUC: {base_hgb_auc:.4f}")

    # ==========================================================================
    # STEP 3: Hyperparameter Tuning via Stratified 5-Fold RandomizedSearchCV
    # ==========================================================================
    print("\n3. Tuning HistGradientBoostingClassifier with RandomizedSearchCV...")
    param_distributions = {
        "learning_rate": [0.02, 0.04, 0.06, 0.08, 0.1],
        "max_iter": [200, 300, 450, 600],
        "max_leaf_nodes": [15, 31, 63],
        "max_depth": [None, 6, 10, 14],
        "min_samples_leaf": [15, 25, 40, 60],
        "l2_regularization": [0.0, 0.5, 2.0, 5.0, 10.0],
    }

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        estimator=HistGradientBoostingClassifier(random_state=42),
        param_distributions=param_distributions,
        n_iter=25,
        scoring="roc_auc",
        cv=cv_strategy,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)

    best_hgb = search.best_estimator_
    opt_probs = best_hgb.predict_proba(X_test)[:, 1]
    opt_preds = (opt_probs >= 0.5).astype(int)

    opt_auc = roc_auc_score(y_test, opt_probs)
    opt_acc = accuracy_score(y_test, opt_preds)
    cm = confusion_matrix(y_test, opt_preds)

    print(f"   [Tuned HistGradBoosting]     ROC AUC: {opt_auc:.4f} | Accuracy: {opt_acc:.4f}")
    print(f"   Best Hyperparameters: {search.best_params_}")
    print(f"   Confusion Matrix (Test):\n{cm}")

    # ==========================================================================
    # STEP 4: Feature Importance Analysis (Permutation Importance)
    # ==========================================================================
    print("\n4. Computing astrophysical feature importances...")
    perm = permutation_importance(
        best_hgb,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )
    importance_df = pd.DataFrame({
        "feature": ALL_FEATURES,
        "importance": perm.importances_mean,
        "std": perm.importances_std,
    }).sort_values(by="importance", ascending=False)

    print("\n=== TOP 10 MOST IMPORTANT ASTROPHYSICAL FEATURES ===")
    print(importance_df.head(10).to_string(index=False))

    # ==========================================================================
    # STEP 5: Score Unconfirmed Candidates & Update Catalog for Person 3
    # ==========================================================================
    print("\n5. Scoring unconfirmed NASA Kepler candidates...")
    cand_probs = best_hgb.predict_proba(cand_df[ALL_FEATURES])[:, 1]
    cand_df["planet_prob"] = np.round(cand_probs, 4)

    high_conf_count = int((cand_df["planet_prob"] > 0.90).sum())
    habitable_high_conf = cand_df[
        (cand_df["planet_prob"] > 0.90) & (cand_df["is_habitable_zone"] == True)
    ]

    # Save updated candidate catalog (sorted by highest probability)
    cand_df = cand_df.sort_values(by="planet_prob", ascending=False)
    cand_df.to_csv(CAND_PATH, index=False)

    print(f"   Total candidates scored: {len(cand_df):,}")
    print(f"   High-confidence (>90%) candidates: {high_conf_count}")
    print(f"   Habitable-zone (>90%) Super-Earths: {len(habitable_high_conf)}")
    print(f"   [Saved] Updated '{CAND_PATH}' with 'planet_prob' column.")

    # ==========================================================================
    # STEP 6: Export Model Bundle & Evaluation Metrics for Person 3's Web App
    # ==========================================================================
    model_bundle = {
        "model_avansat": best_hgb,   # Tuned HistGradientBoostingClassifier
        "model": knn_model,          # Distance-weighted k-NN Classifier
        "scaler": scaler,            # Fitted StandardScaler for k-NN
        "features": ALL_FEATURES,    # Exact 19-feature order
        "metrics": {
            "hgb_roc_auc": round(float(opt_auc), 4),
            "hgb_accuracy": round(float(opt_acc), 4),
            "knn_roc_auc": round(float(knn_auc), 4),
            "knn_accuracy": round(float(knn_acc), 4),
        },
    }
    joblib.dump(model_bundle, MODEL_OUT_PATH)
    print(f"   [Saved] Exported production ML bundle to '{MODEL_OUT_PATH}'.")

    eval_report = {
        "metrics": model_bundle["metrics"],
        "best_params": search.best_params_,
        "confusion_matrix": cm.tolist(),
        "top_features": importance_df.head(12).round(5).to_dict(orient="records"),
        "high_confidence_candidates": high_conf_count,
        "habitable_zone_candidates": int(len(habitable_high_conf)),
    }
    with open(EVAL_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2)
    print(f"   [Saved] Exported evaluation report to '{EVAL_OUT_PATH}'.")


if __name__ == "__main__":
    main()