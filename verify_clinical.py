
import requests

def test_clinical_report():
    url = "http://127.0.0.1:8001/api/process-text"
    
    # A complex clinical report sample
    clinical_text = """
ADMISSION NOTES
Patient Name: Sarah Johnson
MRN: MRN2024001
Date of Birth: 04/12/1975
Age: 49 years old
Insurance: Policy #HX-5839-20

Attending Physician: Dr. Michael Ramirez, MD
Referring Physician: Dr. Emily Watson

Hospital: City General Medical Center
Address: 742 Evergreen Blvd, Springfield, IL 62701
Phone: 555-867-5309
Email: patient.services@citygen.org

Admission Date: March 10, 2024
Discharge Date: March 15, 2024

Chief Complaint:
The patient presents with chest pain radiating to the left arm.
"""
    
    payload = {
        "text": clinical_text,
        "anonymization_strategy": "redaction",
        "include_age": True,
        "include_location": True
    }
    
    print("Testing complex clinical report detection...")
    try:
        response = requests.post(url, json=payload, timeout=15)
        if response.status_code == 200:
            data = response.json()
            print(f"\nEntities detected: {len(data.get('phi_entities', []))}")
            print("\nDetailed entity list:")
            for e in data.get('phi_entities', []):
                eid = e.get('id', 'NULL')
                print(f"  [{e['entity_type']:20}] '{e['text']:30}' id={eid[:8] if eid != 'NULL' else 'NULL'}...")
        else:
            print(f"FAILED: {response.status_code} -> {response.text}")
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    test_clinical_report()
