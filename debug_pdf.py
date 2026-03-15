from fpdf import FPDF
import io

def test_pdf():
    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=12) # Use Helvetica as Arial is a name for it in FPDF
        
        text = "Patient John Doe was seen on 05/12/1995 at General Hospital."
        lines = text.split('\n')
        for line in lines:
            pdf.multi_cell(0, 10, txt=line)
            
        pdf_output = pdf.output()
        print(f"Output type: {type(pdf_output)}")
        print(f"Output size: {len(pdf_output)}")
        
        # Save to file to manually check if it's valid if possible
        with open("test_output.pdf", "wb") as f:
            f.write(pdf_output)
        print("PDF saved to test_output.pdf")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_pdf()
