
import requests
import json

def final_verify():
    url = "http://127.0.0.1:8001/api/process-text"
    text = "Patient: John Doe, DOB: 01/01/1980."
    payload = {
        "text": text,
        "anonymization_strategy": "redaction",
        "include_age": True,
        "include_location": True
    }
    
    print(f"Testing connectivity and entity detection on {url}...")
    try:
        response = requests.post(url, json=payload, timeout=10)
        if response.status_code == 200:
            data = response.json()
            print("SUCCESS: Response received.")
            print(f"Original: {data.get('original_text')}")
            print(f"Scrubbed: {data.get('scrubbed_text')}")
            print("Entities identified:")
            for e in data.get('phi_entities', []):
                print(f" - {e['text']} ({e['entity_type']}) at [{e['start']}:{e['end']}]")
            
            # Simple check: does the text at indices match?
            for e in data.get('phi_entities', []):
                extracted = text[e['start']:e['end']]
                if extracted == e['text']:
                    print(f"   [OK] Index match: '{extracted}'")
                else:
                    print(f"   [FAIL] Index mismatch! Expected '{e['text']}', got '{extracted}'")
        else:
            print(f"FAILED: Status {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    final_verify()
