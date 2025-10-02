# services/ifrs_processor.py
import logging
from typing import List, Dict, Any
from app.models.ml_model import IFRSEnsembleModel
from app.models.llm_model import LLMModel
from knowledge_base import CHECKLIST_ITEMS

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class IFRSProcessor:
    def __init__(self):
        # Knowledge Base (dict)
        self.kb_items = CHECKLIST_ITEMS
        logger.info("Knowledge Base loaded.")

        # ML Ensemble
        self.ensemble = IFRSEnsembleModel()
        try:
            self.ensemble.load_model("models/ifrs_ensemble_model.pkl")
            logger.info("ML Ensemble loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load ML Ensemble: {e}")

        # LLM
        self.llm = LLMModel()
        if self.llm.is_ready:
            logger.info("LLM model ready.")
        else:
            logger.warning("LLM not ready; only ML + KB will be used.")

    # -----------------------
    # Step 1: Knowledge Base
    # -----------------------
    def query_knowledge_base(self, standard: str) -> List[Dict[str, Any]]:
        items = self.kb_items.get(standard, [])
        kb_results = [
            {"checklist_item": i, "source": "knowledge_base", "standard": standard} 
            for i in items
        ]
        logger.info(f"KB returned {len(kb_results)} items for standard {standard}.")
        return kb_results

    # -----------------------
    # Step 2: LLM Layer
    # -----------------------
    def generate_llm_items(
        self, financial_text: str, standard: str, existing_items: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        if not self.llm.is_ready:
            return []

        llm_raw_items = self.llm.generate_items(financial_text, standard)
        seen = set(i["checklist_item"] for i in existing_items)
        llm_results = []

        for item in llm_raw_items:
            question = item.get("question")
            if question and question not in seen:
                llm_results.append({
                    "checklist_item": question,
                    "source": "llm_generated",
                    "standard": standard
                })
                seen.add(question)

        logger.info(f"LLM generated {len(llm_results)} additional items.")
        return llm_results

    # -----------------------
    # Step 3: ML Validation
    # -----------------------
    def ml_validate_items(
        self, financial_text: str, checklist_items: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:

        candidates = [
            {"question": i["checklist_item"], "financial_text": financial_text}
            for i in checklist_items
        ]

        try:
            predictions = self.ensemble.predict(candidates)
        except Exception as e:
            logger.warning(f"ML prediction failed: {e}")
            predictions = [{"ml_validation": "PENDING", "ml_confidence": 0.0} for _ in candidates]

        results = []
        for idx, (item, pred) in enumerate(zip(checklist_items, predictions), start=1):
            shap_exp = {}
            if hasattr(self.ensemble, "shap_explainer") and self.ensemble.shap_explainer:
                try:
                    shap_exp = self.ensemble.explain_instance(financial_text, item["checklist_item"])
                except Exception:
                    shap_exp = {}

            results.append({
                "item_id": f"{item['standard'].replace(' ','')}_{idx:03d}",
                "standard": item["standard"],
                "checklist_item": item["checklist_item"],
                "validation": pred.get("ml_validation", "PENDING"),
                "confidence": pred.get("ml_confidence", 0.0),
                "source": item["source"],
                "shap_contributions": shap_exp.get("shap_contributions", [])
            })

        return results

    # -----------------------
    # Full Flow: KB → LLM → ML → Output
    # -----------------------
    def generate_validated_checklist(self, financial_text: str, standard: str) -> List[Dict[str, Any]]:
        kb_items = self.query_knowledge_base(standard)
        llm_items = self.generate_llm_items(financial_text, standard, kb_items)
        all_items = kb_items + llm_items
        final_results = self.ml_validate_items(financial_text, all_items)
        return final_results


# -----------------------
# Quick Test
# -----------------------
if __name__ == "__main__":
    processor = IFRSProcessor()
    sample_text = "Company leases office building for 5 years with renewal options and variable payments."
    checklist = processor.generate_validated_checklist(sample_text, "IFRS 16")
    for c in checklist:
        print(c)
