# app/models/llm_model.py
import os
import logging
from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

DEFAULT_MODEL_PATH = os.environ.get("LLM_MODEL_ID", "microsoft/DialoGPT-medium")

# Custom prompts per IFRS standard
IFRS_PROMPTS = {
    "IFRS 16": (
        "You are an audit expert. Based on the financial statement excerpt below, generate 4-6 actionable audit checklist items "
        "specifically for IFRS 16 (leases). Each item must start with 'Verify that', 'Ensure that', or 'Check that' and be concise.\n\n"
        "Excerpt:\n{text}\nChecklist items:\n"
    ),
    "IFRS 1": (
        "You are an audit expert. Generate 4-6 actionable audit checklist items based on the financial statement excerpt "
        "focused on IFRS 1 (first-time adoption). Each item must start with 'Verify that', 'Ensure that', or 'Check that'.\n\n"
        "Excerpt:\n{text}\nChecklist items:\n"
    ),
    # Add more standards here
}

class LLMModel:
    def __init__(self, model_id: str = None):
        self.model_id = model_id or DEFAULT_MODEL_PATH
        self.generator = None
        self.is_ready = False
        self._initialize()

    def _initialize(self):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id)
            self.generator = pipeline("text-generation", model=self.model, tokenizer=self.tokenizer)
            self.is_ready = True
            logger.info(f"LLM ({self.model_id}) initialized.")
        except Exception as e:
            logger.warning(f"LLM init failed ({e})")
            self.is_ready = False

    def generate_items(self, financial_text: str, standard: str, max_items: int = 6) -> List[Dict[str, Any]]:
        if not self.is_ready:
            return []

        prompt_template = IFRS_PROMPTS.get(standard, IFRS_PROMPTS["IFRS 16"])
        prompt = prompt_template.format(text=(financial_text[:2000] + "..." if len(financial_text) > 2000 else financial_text))

        try:
            out = self.generator(prompt, max_new_tokens=250, num_return_sequences=1)
            raw = out[0]["generated_text"].replace(prompt, "")
            lines = [ln.strip() for ln in raw.split("\n") if ln.strip()]
            items = []

            for idx, ln in enumerate(lines[:max_items], start=1):
                # Enforce actionable start
                if not ln.lower().startswith(("verify that", "ensure that", "check that")):
                    ln = "Verify that " + ln[0].lower() + ln[1:] if ln else ln
                # Ensure each item ends with a period
                if not ln.endswith("."):
                    ln += "."
                items.append({
                    "item_id": f"llm_{standard.lower().replace(' ','_')}_{idx}",
                    "question": ln,
                    "standard": standard,
                    "source": "llm_generated",
                    "confidence": 0.75
                })

            return items

        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            return []
