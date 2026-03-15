
import requests
import os

def final_verify():
    url = "http://127.0.0.1:8001/api/process-text"
    payload = {
        "text": "Patient: John Doe, DOB: 01/01/1980.",
        "anonymization_strategy": "redaction",
        "include_age": True,
        "include_location": True
    }
    
    print(f"Testing connectivity to {url}...")
    try:
        response = requests.post(url, json=payload, timeout=10)
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            print("SUCCESS: Connectivity verified.")
            print("Response:", response.json().get('scrubbed_text'))
        else:
            print(f"FAILED: Server returned {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"ERROR: Connectivity failed: {e}")

if __name__ == "__main__":
    final_verify()
