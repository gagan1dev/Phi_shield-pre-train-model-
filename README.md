# PHI Shield: AI-Based Healthcare Data De-Identification Engine

A state-of-the-art system for automatically detecting and anonymizing Protected Health Information (PHI) from clinical documents while preserving medical context for secondary use.

## 🚀 Key Features

- **Multi-format Support**: Native processing for PDF, DOCX, and plain text.
- **OCR Integration**: Robust text extraction from scanned documents using EasyOCR/Tesseract.
- **Hybrid Detection Engine**: Combines Transformer-based NER (ClinicalBERT/BioBERT), spaCy, and custom regex patterns.
- **Flexible Anonymization**: Multiple strategies including full redaction, masking, and surrogate data generation.
- **Explainable AI**: Provides detection reasoning, confidence scores, and quality metrics.
- **Modern UI**: Two frontend options—a Streamlit dashboard for quick analysis and a Next.js web application for a premium experience.
- **HIPAA Compliance**: Designed to align with healthcare data privacy and de-identification standards.

## 📂 Project Structure

```text
phi shield/
├── src/                        # Core Engine Source Code
│   ├── phi_detector.py         # Multi-model PHI detection logic
│   ├── phi_aggregator.py       # Entity consolidation and scoring
│   ├── anonymizer.py           # Redaction and masking strategies
│   ├── document_processor.py   # PDF/DOCX/Text parsing
│   ├── ocr_processor.py        # OCR pipeline for scanned images
│   ├── text_normalizer.py      # Text cleaning and standardization
│   ├── deidentification_pipeline.py # Main orchestration logic
│   ├── output_generator.py     # Redacted document and JSON report generation
│   ├── evaluation.py           # Performance metrics (P/R/F1)
│   └── bilstm_crf_model.py     # Custom deep learning components
├── frontend/                   # Modern Web Application (Next.js)
│   └── src/app                 # Frontend pages and components
├── app.py                      # Streamlit Dashboard UI
├── main.py                     # FastAPI Backend Server
├── config.py                   # System configuration and model paths
├── requirements.txt            # Python dependencies
└── Dockerfile                  # Containerization support
```

## 🛠️ Performance & Functionality

### 1. Document Ingestion
- Scalable parsing of `pdf`, `docx`, and `txt` files.
- Visual redaction of PDF files with coordinate-accurate blackouts.

### 2. PHI Detection
- Supports detection of 18+ PHI categories including:
  - **Identifiers**: Names, SSNs, IDs, Emails, Phone Numbers.
  - **Demographics**: Addresses, Dates, AGES (with 89+ generalization logic).
  - **Medical**: Hospital names, Department info.

### 3. Anonymization Strategies
- **Redaction**: Replaces PHI with entity labels like `[NAME]`.
- **Masking**: Partially hides data (e.g., `555-***-****`).
- **Surrogacy**: Generates realistic synthetic replacements to maintain document utility.

## 🌟 Advanced Privacy Controls (Special Features)

### 🔞 Intelligent Age Generalization
To comply with HIPAA Safe Harbor and protect elderly patients, the system implements specialized age logic:
- **Rule**: All ages over 89 are automatically generalized to `89+` or a custom bucket (e.g., `90` becomes `85+`).
- **Context Preservation**: Maintains the clinical relevance of age-related findings while removing the unique identifier risk of extreme longevity.

### 📍 Selective Location Filtration
Provides granular control over geographical data:
- **Full Redaction**: Blackouts specific addresses, street names, and zip codes.
- **Selective Preservation**: Option to keep State/City level information if it doesn't lead to re-identification (population > 20,000).
- **Coordinate Blackout**: Accurate visual redaction on PDF layers specifically for location strings.

## 🚦 Getting Started

### Prerequisites
- Python 3.9+
- Node.js (for Next.js frontend)

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd "phi shield"

# Install backend dependencies
pip install -r requirements.txt
```

### Running the Application

#### Option A: Streamlit Dashboard (Data Science View)
```bash
streamlit run app.py
```

#### Option B: Full Application (API + Modern Frontend)
```bash
# Start the FastAPI Backend
python main.py

# In a separate terminal, start the Next.js Frontend
cd frontend
npm install
npm run dev
```

## 📊 Evaluation
The system includes built-in evaluation tools in `src/evaluation.py` to measure:
- **Precision & Recall**: Accuracy of PHI detection.
- **Context Preservation**: Metrics on how well medical knowledge is maintained.
- **Compliance Audit**: Verification against HIPAA Safe Harbor rules.

## 📄 License
MIT License
