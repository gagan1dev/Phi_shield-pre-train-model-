import asyncio
import logging
import os
from typing import Dict, List, Optional
from pathlib import Path
import tempfile
import shutil

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Response
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from fpdf import FPDF
import io
import fitz # PyMuPDF

from src.phi_detector import PHIDetector
from src.anonymizer import Anonymizer, AnonymizationStrategy
from src.text_normalizer import TextNormalizer
from src.document_processor import DocumentProcessor
from src.ocr_processor import OCRProcessor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="Stack Medical PHI De-identification API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize models
phi_detector = PHIDetector()
anonymizer = Anonymizer()
text_normalizer = TextNormalizer()
document_processor = DocumentProcessor()
ocr_processor = OCRProcessor(engine="easyocr")

class TextRequest(BaseModel):
    text: str
    anonymization_strategy: str = "redaction"
    include_age: bool = True
    include_location: bool = True

@app.post("/api/process-text")
async def process_text(request: TextRequest):
    """
    Phase 1: Identification (Detect PHI)
    Phase 2: Eradication (Scrub PHI)
    """
    strategy_map = {
        "redaction": AnonymizationStrategy.REDACTION,
        "pseudonymization": AnonymizationStrategy.PSEUDONYMIZATION,
        "generalization": AnonymizationStrategy.GENERALIZATION,
    }
    
    try:
        strategy = strategy_map.get(request.anonymization_strategy.lower(), AnonymizationStrategy.REDACTION)
        
        # Phase 1: Detect on original text to maintain index synchronization for UI highlights
        detection_result = phi_detector.detect_phi(request.text)
        entities = detection_result.get("entities", [])
        
        # Filter based on user request (Age and Location are optional)
        filtered_entities = entities
        if not request.include_age:
            filtered_entities = [e for e in filtered_entities if e['entity_type'] != 'AGE']
        if not request.include_location:
            filtered_entities = [e for e in filtered_entities if e['entity_type'] not in ['ADDRESS', 'LOCATION', 'CITY', 'STATE', 'ZIP_CODE', 'ZIP']]
        
        # Phase 2: Eradicate using original text
        anonymization_result = anonymizer.anonymize_text(request.text, filtered_entities, strategy=strategy)
        
        return {
            "original_text": request.text,
            "scrubbed_text": anonymization_result.get("anonymized_text", ""),
            "phi_entities": filtered_entities,
            "anonymizations": anonymization_result.get("anonymizations", []),
            "stats": anonymization_result.get("statistics", {})
        }
    except Exception as e:
        import traceback
        logger.error(f"Error in process_text: {e}\n{traceback.format_exc()}")
        return {"error": str(e)}

@app.post("/api/process-file")
async def process_file(
    file: UploadFile = File(...),
    anonymization_strategy: str = Form("redaction"),
    include_age: bool = Form(True),
    include_location: bool = Form(True)
):
    """Universal clinical file processor with OCR for image-based and scanned PDFs."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    suffix = Path(file.filename).suffix.lower()
    tmp_path = None
    full_text = ""
    ocr_confidence_scores = []

    try:
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        try:
            doc_content = document_processor.process_document(tmp_path)
        except Exception as e:
            logger.error(f"DocumentProcessor failed: {e}")
            raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")

        full_text = doc_content.get('full_text', '').strip()

        # ── Universal OCR pass for PDFs ──
        # For every page, if text is sparse OR the page had to be rendered,
        # we run OCR over the page image to capture photo-embedded clinical reports.
        if suffix == '.pdf':
            for page in doc_content.get('pages', []):
                page_img_bytes = page.get('page_image_bytes')
                if not page_img_bytes:
                    continue

                digital_text = page.get('text', '')
                needs_ocr = page.get('needs_ocr', False) or len(digital_text.strip()) < 50

                if needs_ocr:
                    try:
                        import numpy as np
                        from PIL import Image
                        import io
                        pil_img = Image.open(io.BytesIO(page_img_bytes)).convert('RGB')
                        img_array = np.array(pil_img)
                        ocr_results = ocr_processor.extract_text([img_array])
                        for res in ocr_results:
                            ocr_text = res.get('text', '').strip()
                            conf = res.get('confidence', 0.0)
                            if ocr_text:
                                full_text += '\n' + ocr_text
                                ocr_confidence_scores.append(conf)
                                # Store OCR word bboxes back on page for redaction
                                page['ocr_words'] = res.get('words', [])
                    except Exception as ocr_err:
                        logger.warning(f"OCR failed on page {page.get('page_number')}: {ocr_err}")

        full_text = full_text.strip()
        if not full_text:
            raise HTTPException(status_code=422, detail="No text could be extracted from the document.")

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    avg_ocr_confidence = (
        sum(ocr_confidence_scores) / len(ocr_confidence_scores)
        if ocr_confidence_scores else None
    )

    strategy_map = {
        "redaction": AnonymizationStrategy.REDACTION,
        "pseudonymization": AnonymizationStrategy.PSEUDONYMIZATION,
        "generalization": AnonymizationStrategy.GENERALIZATION,
    }
    strategy = strategy_map.get(anonymization_strategy.lower(), AnonymizationStrategy.REDACTION)

    # Phase 1: Detect
    detection_result = phi_detector.detect_phi(full_text)
    entities = detection_result.get("entities", [])

    # Filter
    filtered_entities = entities
    if not include_age:
        filtered_entities = [e for e in filtered_entities if e.get('entity_type') != 'AGE']
    if not include_location:
        filtered_entities = [e for e in filtered_entities if e.get('entity_type') not in
                             ['ADDRESS', 'LOCATION', 'CITY', 'STATE', 'ZIP_CODE', 'ZIP']]

    # Phase 2: Anonymize
    anonymization_result = anonymizer.anonymize_text(full_text, filtered_entities, strategy=strategy)

    return {
        "original_text": full_text,
        "scrubbed_text": anonymization_result.get("anonymized_text", ""),
        "phi_entities": filtered_entities,
        "anonymizations": anonymization_result.get("anonymizations", []),
        "stats": anonymization_result.get("statistics", {}),
        "ocr_confidence": avg_ocr_confidence,
        "total_entities": len(filtered_entities)
    }

class DownloadRequest(BaseModel):
    text: str
    filename: str = "deidentified_document.pdf"

def extract_text_from_pdf(content: bytes) -> str:
    """Extract text from PDF content using PyMuPDF."""
    text = ""
    try:
        with fitz.open(stream=content, filetype="pdf") as doc:
            for page in doc:
                text += page.get_text()
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {e}")
        raise ValueError(f"Could not extract text from PDF: {str(e)}")
    return text

@app.post("/api/download-pdf")
async def download_pdf(request: DownloadRequest):
    """
    Generate and return a PDF from the scrubbed text.
    """
    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("helvetica", size=12)
        
        # Split text into lines to handle multiline input
        lines = request.text.split('\n')
        for line in lines:
            # Core fonts only support latin-1. Sanitize to avoid corruption.
            sanitized_line = line.encode('latin-1', 'replace').decode('latin-1')
            pdf.multi_cell(0, 10, txt=sanitized_line)
            
        # Get PDF output as bytes
        pdf_bytes = bytes(pdf.output())
        
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename={request.filename}",
                "Content-Length": str(len(pdf_bytes)),
                "Access-Control-Expose-Headers": "Content-Disposition"
            }
        )
    except Exception as e:
        logger.error(f"Error generating PDF: {e}")
        raise HTTPException(status_code=500, detail=f"Error generating PDF: {str(e)}")

@app.post("/api/redact-pdf-file")
async def redact_pdf_file(
    file: UploadFile = File(...),
    entities_json: str = Form(...)
):
    """
    Precisely redact the original PDF file.
    Uses multi-word search, word-by-word fallback, and vertical expansion
    to ensure black stripes are properly aligned over the PHI text.
    """
    import json
    try:
        entities = json.loads(entities_json)
        content = await file.read()

        doc = fitz.open(stream=content, filetype="pdf")

        HIGH_SENSITIVITY_ENTITIES = [
            'PATIENT_NAME', 'DOCTOR_NAME', 'PHONE', 'EMAIL', 'SSN',
            'ADDRESS', 'ORGANIZATION', 'AGE', 'DATE', 'HOSPITAL_ID',
            'MRN', 'NPI', 'INSURANCE', 'ZIP_CODE', 'MEDICAL_RECORD'
        ]
        BLUR_ENTITIES = ['AGE', 'ZIP_CODE', 'ADDRESS']

        for page in doc:
            for entity in entities:
                entity_type = entity.get('entity_type', '')
                if entity_type not in HIGH_SENSITIVITY_ENTITIES:
                    continue

                text_to_redact = entity.get('text', '').strip()
                if not text_to_redact or len(text_to_redact) < 2:
                    continue

                # Decide fill color: solid black for sensitive, grey for low-risk
                if entity.get('strategy') == 'blur' or entity_type in BLUR_ENTITIES:
                    fill_color = (0.75, 0.75, 0.75)  # light grey
                else:
                    fill_color = (0, 0, 0)           # solid black

                # ── Strategy 1: Search full entity text ──
                areas = page.search_for(text_to_redact, quads=False)

                # ── Strategy 2: Search word-by-word if multi-word fails ──
                if not areas and " " in text_to_redact:
                    word_rects = []
                    all_found = True
                    for word in text_to_redact.split():
                        if len(word) < 2:
                            continue
                        hits = page.search_for(word, quads=False)
                        if hits:
                            word_rects.extend(hits)
                        else:
                            all_found = False
                    if word_rects:
                        areas = word_rects

                # ── Strategy 3: Case-insensitive substring on first word ──
                if not areas:
                    first_word = text_to_redact.split()[0]
                    areas = page.search_for(first_word, quads=False)

                for rect in areas:
                    # Expand vertically by 2pt for clean coverage of descenders/ascenders
                    expanded = fitz.Rect(
                        rect.x0 - 1,
                        rect.y0 - 2,
                        rect.x1 + 1,
                        rect.y1 + 2
                    )
                    page.add_redact_annot(expanded, fill=fill_color)

            page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS)

        pdf_bytes = doc.tobytes(garbage=4, deflate=True)
        doc.close()

        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename=redacted_{file.filename}",
                "Content-Length": str(len(pdf_bytes)),
                "Access-Control-Expose-Headers": "Content-Disposition"
            }
        )
    except Exception as e:
        logger.error(f"Error redacting PDF: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Error redacting PDF: {str(e)}")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
