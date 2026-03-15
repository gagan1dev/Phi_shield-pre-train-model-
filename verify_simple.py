
import requests
import os

def test_text_file_upload():
    url = "http://127.0.0.1:8000/api/process-file"
    file_path = "test_clinical.txt"
    
    with open(file_path, "w") as f:
        f.write("Clinical Note\nPatient: John Doe\nDOB: 01/01/1980\nHospital: St. Mary's\nPhone: 555-123-4567")
    
    print(f"Uploading {file_path} to {url}...")
    try:
        with open(file_path, "rb") as f:
            files = {"file": (file_path, f, "text/plain")}
            data = {
                "anonymization_strategy": "redaction",
                "include_age": "true",
                "include_location": "true"
            }
            response = requests.post(url, files=files, data=data, timeout=30)
            
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print("PHI Identified:", [e['text'] for e in result.get('phi_entities', [])])
        else:
            print("Error:", response.text)
    except Exception as e:
        print(f"Exception during request: {e}")
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

if __name__ == "__main__":
    test_text_file_upload()
