
import requests
import os
from fpdf import FPDF

def test_pdf_file_upload():
    # Use fpdf2 to create a simple PDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=12)
    # Corrected fpdf2 syntax
    pdf.cell(w=0, h=10, txt="Clinical Report for Scanned Doc Emulation", align='C', new_x="LMARGIN", new_y="NEXT")
    pdf.cell(w=0, h=10, txt="Patient: Jane Smith", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(w=0, h=10, txt="Hospital: City Clinic", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(w=0, h=10, txt="Phone: 555-987-6543", new_x="LMARGIN", new_y="NEXT")
    
    pdf_path = "test_clinical.pdf"
    pdf.output(pdf_path)
    
    url = "http://127.0.0.1:8000/api/process-file"
    print(f"Uploading {pdf_path} to {url}...")
    
    try:
        with open(pdf_path, "rb") as f:
            files = {"file": (pdf_path, f, "application/pdf")}
            data = {
                "anonymization_strategy": "redaction",
                "include_age": "true",
                "include_location": "true"
            }
            response = requests.post(url, files=files, data=data, timeout=60)
            
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            result = response.json()
            print("PHI Identified:", [e['text'] for e in result.get('phi_entities', [])])
        else:
            print("Error:", response.text)
    except Exception as e:
        print(f"Exception during request: {e}")
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

if __name__ == "__main__":
    test_pdf_file_upload()
