# train_model.py
import pandas as pd
from app.models.ml_model import IFRSEnsembleModel

if __name__ == "__main__":
    data_path = "data/training_data.xlsx"
    df = pd.read_excel(data_path, engine="openpyxl")

    # Combine text columns
    df["combined_text"] = (
        df["financial_text_excerpt"].astype(str) + " " +
        df["correct_checklist_item"].astype(str) + " " +
        df["incorrect_checklist_item"].astype(str)
    )

    # Initialize model and train
    model = IFRSEnsembleModel()
    results = model.train_from_dataframe(
        df=df,
        text_col="combined_text",
        label_col="label",
        save_path="models/ifrs_ensemble_model.pkl"
    )

    print("✅ Training complete. Metrics:", results)

    # 🔑 New: Run evaluation (prints metrics, shows confusion matrix + ROC curve if binary)
    model.evaluate()
