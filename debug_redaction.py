import fitz
import json

def test_redaction():
    try:
        # Create a dummy PDF
        doc = fitz.open()
        page = doc.new_page()
        text = "Confidential: Patient John Smith was here."
        page.insert_text((50, 50), text)
        doc.save("test_input.pdf")
        doc.close()
        
        # Redact it
        doc = fitz.open("test_input.pdf")
        entities = [{"text": "John Smith", "entity_type": "PATIENT_NAME"}]
        
        for page in doc:
            for entity in entities:
                areas = page.search_for(entity['text'])
                for area in areas:
                    page.add_redact_annot(area, fill=(0, 0, 0))
            page.apply_redactions()
            
        doc.save("test_redacted.pdf")
        doc.close()
        print("Redaction successful. test_redacted.pdf created.")
        
        # Verify text is gone
        doc = fitz.open("test_redacted.pdf")
        new_text = doc[0].get_text()
        print(f"Text in redacted PDF: '{new_text.strip()}'")
        if "John Smith" not in new_text:
            print("SUCCESS: John Smith was erased.")
        else:
            print("FAILURE: John Smith still present.")
        doc.close()
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_redaction()
