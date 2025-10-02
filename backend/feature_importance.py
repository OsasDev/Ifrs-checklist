# feature_importance.py

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
import joblib

from app.models.ml_model import IFRSEnsembleModel


def compute_feature_importance(model_path="models/ifrs_ensemble_model.pkl",
                               data_path="data/training_data.xlsx",
                               output_dir="reports/feature_importance",
                               top_n=20):

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Load data
    df = pd.read_excel(data_path)
    df["combined_text"] = (
        df["financial_text_excerpt"].astype(str) + " " +
        df["correct_checklist_item"].astype(str) + " " +
        df["incorrect_checklist_item"].astype(str)
    )
    texts = df["combined_text"].astype(str).tolist()
    labels = df["label"].astype(int).tolist()

    # Load trained model
    payload = joblib.load(model_path)
    vectorizer = payload["vectorizer"]
    classifier = payload["classifier"]

    X = vectorizer.transform(texts)
    y = np.array(labels)

    # Split data same way as training
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    # Convert sparse matrix → dense
    X_test_dense = X_test.toarray()

    # Compute permutation importance
    print("🔄 Computing permutation importance...")
    result = permutation_importance(
        classifier,
        X_test_dense,
        y_test,
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    # Get feature names
    feature_names = vectorizer.get_feature_names_out()
    importances = result.importances_mean
    stds = result.importances_std

    # Sort and select top features
    sorted_idx = importances.argsort()[-top_n:]
    top_features = feature_names[sorted_idx]
    top_importances = importances[sorted_idx]
    top_stds = stds[sorted_idx]

    # Save results to CSV
    csv_path = os.path.join(output_dir, "feature_importance.csv")
    importance_df = pd.DataFrame({
        "feature": top_features,
        "importance_mean": top_importances,
        "importance_std": top_stds
    }).sort_values(by="importance_mean", ascending=False)
    importance_df.to_csv(csv_path, index=False)
    print(f"✅ Feature importance saved to {csv_path}")

    # Plot feature importance
    plt.figure(figsize=(10, 6))
    plt.barh(top_features, top_importances, xerr=top_stds, color="skyblue")
    plt.xlabel("Mean Importance (permutation)")
    plt.title(f"Top {top_n} Important Features - Ensemble")
    plt.tight_layout()

    plot_path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Feature importance plot saved to {plot_path}")


if __name__ == "__main__":
    compute_feature_importance()
