# test_backend.py
from services.ifrs_processor import IFRSProcessor

# Initialize processor
processor = IFRSProcessor()

# Example text
financial_text = """
Company leases office building for 5 years with renewal options and variable payments.
All lease obligations are recognized under IFRS 16.
"""

# Generate validated checklist
standard = "IFRS 16"
checklist_items = processor.generate_validated_checklist(financial_text, standard)

# Print results
for i, item in enumerate(checklist_items, 1):
    print(f"{i}. {item['question']} -> ML Validation: {item.get('ml_validation', 'PENDING')}")
