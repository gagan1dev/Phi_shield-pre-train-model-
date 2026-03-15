
import requests
import os
from fpdf import FPDF

def test_pdf_upload():
    # Create a PDF with text
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=12)
    pdf.cell(w=0, h=10, txt="Clinical Document Test", align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.cell(w=0, h=10, txt="Patient Name: John Smith", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(w=0, h=10, txt="Date of Birth: 05/05/1990", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(w=0, h=10, txt="Diagnosis: Hypertension", new_x="LMARGIN", new_y="NEXT")
    
    pdf_path = "debug_upload.pdf"
    pdf.output(pdf_path)
    
    url = "http://localhost:8000/api/process-file"
    print(f"Uploading {pdf_path} to {url}...")
    
    try:
        with open(pdf_path, "rb") as f:
            files = {"file": (pdf_path, f, "application/pdf")}
            data = {
                "anonymization_strategy": "redaction",
                "include_age": "true",
                "include_location": "true"
            }
            response = requests.post(url, files=files, data=data, timeout=30)
            
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print("Successfully processed PDF!")
            print("Detected Entities:", [e['text'] for e in result.get('phi_entities', [])])
        else:
            print(f"Error: {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"Request failed: {e}")
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

if __name__ == "__main__":
    test_pdf_upload()
