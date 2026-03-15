
import requests

clinical_text = """
RADIOLOGY REPORT
Patient Name: Sarah Johnson
MRN: MRN2024001
Date of Birth: 04/12/1975
Age: 49 years old

Attending Physician: Dr. Michael Ramirez

CHEST FINDINGS:
The chest X-ray shows normal bilateral lung fields.
No pleural effusion noted.

HEAD AND NECK FINDINGS:
The head CT is within normal limits.
Neck soft tissues are unremarkable.

PROCEDURE:
Standard PA and Lateral chest views performed.

IMPRESSION:
No acute cardiopulmonary disease.
"""

print("Testing clinical section exclusion + age generalization...")
res = requests.post("http://127.0.0.1:8001/api/process-text", json={
    "text": clinical_text,
    "anonymization_strategy": "redaction",
    "include_age": True,
    "include_location": True
})

if res.status_code == 200:
    data = res.json()
    print(f"\nEntities found: {len(data.get('phi_entities', []))}")
    print("\nLabeled entities (should NOT include Chest, Head, Neck, Findings, Procedure):")
    for e in data.get('phi_entities', []):
        print(f"  [{e['entity_type']:20}] '{e['text']}'")

    print(f"\nScrubbed text preview:")
    print(data.get('scrubbed_text', '')[:500])
else:
    print(f"ERROR {res.status_code}: {res.text}")
