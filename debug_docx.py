
import requests
import os
from docx import Document

def test_docx_upload():
    # Create a docx file
    doc = Document()
    doc.add_heading('Clinical Note', 0)
    doc.add_paragraph('Patient: Michael Scott')
    doc.add_paragraph('Hospital: Scranton Memorial')
    doc.add_paragraph('DOB: 15/03/1964')
    
    docx_path = "debug_upload.docx"
    doc.save(docx_path)
    
    url = "http://localhost:8000/api/process-file"
    print(f"Uploading {docx_path} to {url}...")
    
    try:
        with open(docx_path, "rb") as f:
            files = {"file": (docx_path, f, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")}
            data = {
                "anonymization_strategy": "redaction",
                "include_age": "true",
                "include_location": "true"
            }
            response = requests.post(url, files=files, data=data, timeout=30)
            
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print("Successfully processed DOCX!")
            print("Detected Entities:", [e['text'] for e in result.get('phi_entities', [])])
        else:
            print(f"Error: {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"Request failed: {e}")
    finally:
        if os.path.exists(docx_path):
            os.remove(docx_path)

if __name__ == "__main__":
    test_docx_upload()
