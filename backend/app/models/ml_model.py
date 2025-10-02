import os
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)
import xgboost as xgb
import logging
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

DEFAULT_MODEL_PATH = "models/ifrs_ensemble_model.pkl"


class IFRSEnsembleModel:
    def __init__(self):
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.classifier: Optional[VotingClassifier] = None
        self.is_fitted = False
        # store test data for evaluation
        self.X_test = None
        self.y_test = None

    def build_pipeline(self):
        self.vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
        lr = ("lr", LogisticRegression(max_iter=200))
        xg = ("xgb", xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss"))
        knn = ("knn", KNeighborsClassifier(n_neighbors=5))
        self.classifier = VotingClassifier(estimators=[lr, xg, knn], voting="soft")

    def train_from_dataframe(
        self,
        df: pd.DataFrame,
        text_col: str,
        label_col: str,
        save_path: str = None
    ):
        if self.vectorizer is None or self.classifier is None:
            self.build_pipeline()
        texts = df[text_col].astype(str).tolist()
        labels = df[label_col].astype(int).tolist()
        self.vectorizer.fit(texts)
        X = self.vectorizer.transform(texts)
        y = np.array(labels)

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.30, random_state=42
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42
        )

        self.classifier.fit(X_train, y_train)
        preds = self.classifier.predict(X_test)
        acc = accuracy_score(y_test, preds)
        self.is_fitted = True

        # ✅ Save test data for evaluation
        self.X_test, self.y_test = X_test, y_test

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            self.save_model(save_path)
        return {"accuracy": float(acc)}

    def save_model(self, path: str = DEFAULT_MODEL_PATH):
        payload = {"vectorizer": self.vectorizer, "classifier": self.classifier}
        joblib.dump(payload, path)
        logger.info(f"Model saved to {path}")

    def load_model(self, path: str = DEFAULT_MODEL_PATH):
        payload = joblib.load(path)
        self.vectorizer = payload["vectorizer"]
        self.classifier = payload["classifier"]
        self.is_fitted = True
        logger.info(f"Model loaded from {path}")

    def predict(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.is_fitted:
            raise RuntimeError("Model not loaded or trained")
        texts = [
            c.get("financial_text", "") + " " + c.get("question", "")
            for c in candidates
        ]
        X = self.vectorizer.transform(texts)
        proba = self.classifier.predict_proba(X)
        results = []
        for i, c in enumerate(candidates):
            yes_prob = float(proba[i][1])
            label = "YES" if yes_prob >= 0.5 else "NO"
            results.append({**c, "ml_validation": label, "ml_confidence": yes_prob})
        return results

    # ✅ New: Evaluation Method
    def evaluate(self, output_dir: str = "reports/plots"):
        if self.X_test is None or self.y_test is None:
            raise RuntimeError("No test data found. Train the model first before evaluation.")

        os.makedirs(output_dir, exist_ok=True)

        y_pred = self.classifier.predict(self.X_test)

        acc = accuracy_score(self.y_test, y_pred)
        prec = precision_score(self.y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(self.y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(self.y_test, y_pred, average="weighted", zero_division=0)

        print("\n📊 IFRSEnsembleModel Evaluation Results:")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1 Score:  {f1:.4f}")

        # ✅ Save metrics to a JSON file
        metrics_path = os.path.join(output_dir, "metrics.json")
        metrics = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1
        }
        import json
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=4)

        # ✅ Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(cmap=plt.cm.Blues)
        plt.title("Confusion Matrix")
        cm_path = os.path.join(output_dir, "confusion_matrix.png")
        plt.savefig(cm_path, dpi=300, bbox_inches="tight")
        plt.close()

        # ✅ ROC Curve (binary only)
        if len(np.unique(self.y_test)) == 2:
            y_prob = self.classifier.predict_proba(self.X_test)[:, 1]
            fpr, tpr, _ = roc_curve(self.y_test, y_prob)
            roc_auc = auc(fpr, tpr)

            plt.figure()
            plt.plot(fpr, tpr, color="blue", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
            plt.plot([0, 1], [0, 1], color="gray", lw=2, linestyle="--")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("ROC Curve")
            plt.legend(loc="lower right")

            roc_path = os.path.join(output_dir, "roc_curve.png")
            plt.savefig(roc_path, dpi=300, bbox_inches="tight")
            plt.close()

        print(f"\n✅ Plots and metrics saved to: {output_dir}")
