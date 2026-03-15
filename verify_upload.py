
import requests
import os

def test_text_file_upload():
    url = "http://127.0.0.1:8000/api/process-file"
    file_path = "test_clinical.txt"
    
    with open(file_path, "w") as f:
        f.write("Clinical Note\nPatient: John Doe\nDOB: 01/01/1980\nHospital: St. Mary's\nPhone: 555-123-4567")
    
    try:
        with open(file_path, "rb") as f:
            files = {"file": (file_path, f, "text/plain")}
            data = {
                "anonymization_strategy": "redaction",
                "include_age": "true",
                "include_location": "true"
            }
            response = requests.post(url, files=files, data=data)
            
        print(f"Text File Upload Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print("PHI Identified:", [e['text'] for e in result.get('phi_entities', [])])
            print("Scrubbed Text Snippet:", result.get('scrubbed_text')[:100])
        else:
            print("Error:", response.text)
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

def test_pdf_file_upload():
    # Use fpdf2 to create a simple PDF
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="Clinical Report for Scanned Doc Emulation", ln=1, align='C')
    pdf.cell(200, 10, txt="Patient: Jane Smith", ln=2)
    pdf.cell(200, 10, txt="Hospital: City Clinic", ln=3)
    
    pdf_path = "test_clinical.pdf"
    pdf.output(pdf_path)
    
    url = "http://127.0.0.1:8000/api/process-file"
    
    try:
        with open(pdf_path, "rb") as f:
            files = {"file": (pdf_path, f, "application/pdf")}
            data = {
                "anonymization_strategy": "redaction",
                "include_age": "true",
                "include_location": "true"
            }
            response = requests.post(url, files=files, data=data)
            
        print(f"PDF File Upload Status: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print("PHI Identified:", [e['text'] for e in result.get('phi_entities', [])])
        else:
            print("Error:", response.text)
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

if __name__ == "__main__":
    print("Testing Text File Upload...")
    test_text_file_upload()
    print("\nTesting PDF File Upload...")
    test_pdf_file_upload()
