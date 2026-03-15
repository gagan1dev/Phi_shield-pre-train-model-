import os
from typing import Dict, List, Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Model Configuration
    CLINICAL_BERT_MODEL: str = "emilyalsentzer/Bio_ClinicalBERT"
    BIOBERT_MODEL: str = "dmis-lab/biobert-v1.1"
    PUBMEDBERT_MODEL: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
    
    # spaCy Models
    SPACY_MODEL: str = "en_core_web_sm"
    SCISPACY_MODEL: str = "en_core_sci_sm"
    
    # OCR Configuration
    OCR_ENGINE: str = "easyocr"  # Options: easyocr, tesseract
    TESSERACT_PATH: Optional[str] = None
    OCR_CONFIDENCE_THRESHOLD: float = 0.5
    
    # Detection Thresholds
    NER_CONFIDENCE_THRESHOLD: float = 0.7
    REGEX_CONFIDENCE_WEIGHT: float = 0.8
    AGGREGATION_THRESHOLD: float = 0.6
    
    # Anonymization Settings
    DEFAULT_ANONYMIZATION_STRATEGY: str = "redaction"  # Options: redaction, masking, surrogate
    MASKING_CHAR: str = "*"
    SURROGATE_LOCALE: str = "en_US"
    
    # File Processing
    MAX_FILE_SIZE: int = 50 * 1024 * 1024  # 50MB
    SUPPORTED_FORMATS: List[str] = [".pdf", ".txt", ".png", ".jpg", ".jpeg", ".tiff"]
    
    # API Configuration
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_WORKERS: int = 1
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/deidentification.log"
    
    # Multilingual Support
    SUPPORTED_LANGUAGES: List[str] = ["en", "hi"]  # English and Hindi
    
    # PHI Entity Types
    PHI_ENTITY_TYPES: List[str] = [
        "PATIENT_NAME", "PHONE", "EMAIL", "ADDRESS", 
        "HOSPITAL_ID", "DATE", "DOCTOR_NAME", "ORGANIZATION",
        "MEDICAL_RECORD", "SSN", "LICENSE_NUMBER"
    ]
    
    # Medical Entity Types to Preserve
    MEDICAL_ENTITY_TYPES: List[str] = [
        "DIAGNOSIS", "MEDICATION", "LAB_RESULT", "PROCEDURE",
        "SYMPTOM", "TREATMENT", "MEASUREMENT"
    ]
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Global settings instance
settings = Settings()

# PHI Detection Patterns
PHI_PATTERNS = {
    "PHONE": [
        r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",  # US phone numbers
        r"\+?\d{1,3}[-.\s]?\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b",  # International
    ],
    "EMAIL": [
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
    ],
    "SSN": [
        r"\b\d{3}-\d{2}-\d{4}\b",
        r"\b\d{9}\b"
    ],
    "DATE": [
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b",
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b"
    ],
    "HOSPITAL_ID": [
        r"\b(?:MRN|Patient ID|Medical Record)\s*[:#]?\s*\w+\b",
        r"\b[A-Z]{2,}\d{4,8}\b"
    ]
}

# Context Keywords for PHI Detection
PHI_CONTEXT_KEYWORDS = {
    "PATIENT_NAME": ["patient", "name", "called", "referred"],
    "DOCTOR_NAME": ["dr", "doctor", "physician", "md", "attended"],
    "ORGANIZATION": ["hospital", "clinic", "medical center", "healthcare"],
    "ADDRESS": ["address", "location", "street", "city", "state", "zip"]
}
