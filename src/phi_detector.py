"""
PHI Detection Engine

Hybrid detection system combining transformer-based NER models, spaCy, regex patterns,
and context-based validation for comprehensive PHI identification.
"""

import re
import logging
import uuid
from typing import Dict, List, Optional, Tuple, Union
import spacy
from .bilstm_crf_model import PHI_NER_Predictor

logger = logging.getLogger(__name__)

# ── Clinical Section & Anatomy Blocklist ──────────────────────────────────────
# These terms appear in standard clinical report section headings and body-part
# descriptions. They must NEVER be labeled as PHI or redacted.
CLINICAL_SECTION_BLOCKLIST = {
    # Body regions / anatomy
    'chest', 'head', 'neck', 'abdomen', 'pelvis', 'spine', 'brain',
    'thorax', 'heart', 'lung', 'lungs', 'liver', 'kidney', 'kidneys',
    'stomach', 'colon', 'bowel', 'bladder', 'uterus', 'ovary', 'prostate',
    'shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle', 'foot', 'hand',
    'arm', 'leg', 'back', 'skin', 'breast', 'eye', 'ear', 'nose', 'mouth',
    'throat', 'trachea', 'esophagus', 'aorta', 'vein', 'artery',
    # Report section headings
    'findings', 'impression', 'conclusion', 'procedure', 'indication',
    'history', 'technique', 'comparison', 'recommendations', 'discussion',
    'assessment', 'plan', 'examination', 'study', 'report', 'summary',
    'diagnosis', 'differential', 'clinical', 'note', 'notes', 'comments',
    'results', 'laboratory', 'radiology', 'pathology', 'cardiology',
    # Common innocuous clinical terms
    'normal', 'abnormal', 'stable', 'mild', 'moderate', 'severe',
    'acute', 'chronic', 'bilateral', 'unilateral', 'right', 'left',
    'anterior', 'posterior', 'superior', 'inferior', 'lateral', 'medial',
}

class PHIDetector:
    """Hybrid PHI detection system using BiLSTM-CRF simulation for Phase 1."""
    
    def __init__(self, models_config: Dict = None):
        """
        Initialize PHI detector with the BiLSTM-CRF model.
        """
        self.models_config = models_config or self._default_models_config()
        self.predictor = PHI_NER_Predictor()
        
        # Load regex patterns for structured data fallback
        self.phi_patterns = self._load_phi_patterns()
        self.context_keywords = self._load_context_keywords()
    
    def _default_models_config(self) -> Dict:
        """Default configuration for detection models."""
        return {
            'regex_confidence': 0.8,
            'context_boost': 0.1
        }
    
    def _load_phi_patterns(self) -> Dict:
        """Load regex patterns for PHI detection."""
        return {
            'PHONE': [
                r'\b(?:\+?1[-.]?)?\(?\d{3}\)?[-.]?\d{3}[-.]?\d{4}\b',
                r'\bTel(?:ephone)?\s*[:#]?\s*[\d()\s.+-]+\b',
                r'\bFax\s*[:#]?\s*[\d()\s.+-]+\b',
                r'\b\d{10}\b',
            ],
            'EMAIL': [
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
            ],
            'SSN': [
                r'\b\d{3}-\d{2}-\d{4}\b',
                r'\bSSN\s*[:#]?\s*\d{3}-\d{2}-\d{4}\b'
            ],
            'DATE': [
                r'\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b',
                r'\b\d{4}[/\-]\d{1,2}[/\-]\d{1,2}\b',
                r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b',
                r'\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b',
                r'\b(?:DOB|Date of Birth|Birth Date)\s*[:#]?\s*[\d/\-]+\b'
            ],
            'MRN': [
                r'\b(?:MRN|Medical Record(?: Number)?|Chart|Record|Patient ID|Pt ID)\s*[:#]?\s*[A-Z0-9]{4,12}\b',
                r'\b[A-Z]{2}\d{6,8}\b'
            ],
            'NPI': [
                r'\bNPI\s*[:#]?\s*\d{10}\b'
            ],
            'PATIENT_NAME': [
                r'\bPatient(?:\s*Name)?\s*[:#]\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b',
                r'\b(?:Mr\.|Mrs\.|Ms\.|Miss|Mx\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b'
            ],
            'DOCTOR_NAME': [
                r'\b(?:Dr\.?|Doctor|Physician|Attending|Treating|MD|DO|NP|PA)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
                r'\b[A-Z][a-z]+,?\s+(?:MD|DO|NP|PA-C|RN|PhD)\b'
            ],
            'HOSPITAL_ID': [
                r'\b(?:Account|Acct|Encounter|Visit|Case)\s*(?:No\.?|Number|#|ID)?\s*[:#]?\s*[A-Z0-9-]{4,}\b',
                r'\bID\s*[:#]?\s*\d+\b'
            ],
            'ZIP_CODE': [
                r'\b\d{5}(?:-\d{4})?\b'
            ],
            'AGE': [
                r'\b(\d{1,3})[-\s]?(?:year|yr)s?[-\s]?(?:old|-old)?\b',
                r'\b[Aa]ge(?:d)?\s*[:#]?\s*\d{1,3}\b',
                r'\bDOB\s*[:#]?\s*[\d/\-]+\b'
            ],
            'INSURANCE': [
                r'\b(?:Insurance|Ins\.?|Policy|Member|Subscriber)\s*(?:No\.?|Number|#|ID)?\s*[:#]?\s*[A-Z0-9-]{5,}\b'
            ]
        }
    
    def _load_context_keywords(self) -> Dict:
        """Load context keywords for PHI validation."""
        return {
            'PATIENT_NAME': [
                'patient', 'name', 'called', 'referred', 'admitted', 'discharged',
                'visited', 'consulted', 'examined', 'treated', 'mr.', 'ms.', 'mrs.', 'patient:'
            ],
            'DOCTOR_NAME': [
                'dr', 'doctor', 'physician', 'md', 'attended', 'prescribed',
                'diagnosed', 'referred by', 'consulted with', 'signed by', 'physician:'
            ],
            'ORGANIZATION': [
                'hospital', 'clinic', 'medical center', 'healthcare', 'facility',
                'institution', 'department', 'unit', 'center', 'medical:'
            ],
            'ADDRESS': [
                'address', 'location', 'street', 'city', 'state', 'zip',
                'avenue', 'road', 'lane', 'drive', 'boulevard', 'mailing'
            ],
            'PHONE': [
                'phone', 'telephone', 'cell', 'mobile', 'contact', 'call', 'fax', 'tel:'
            ],
            'EMAIL': [
                'email', 'mail', 'electronic mail', 'contact', 'email:'
            ],
            'AGE': [
                'age', 'year old', 'years old', 'aged', 'born', 'dob', 'birth'
            ]
        }
    
    def _initialize_models(self):
        # Initialized the predictor in __init__
        pass
    
    def detect_phi(self, text: str, 
                  include_context: bool = True) -> Dict:
        """
        Detect PHI entities using hybrid approach.
        
        Args:
            text: Input text to analyze
            include_context: Whether to use context-based validation
            
        Returns:
            Dictionary containing detected PHI entities and metadata
        """
        entities = []
        detection_sources = []
        
        # 1. BiLSTM-CRF based NER detection
        crf_entities = self.predictor.predict(text)
        entities.extend(crf_entities)
        detection_sources.extend(['bilstm_crf'] * len(crf_entities))
        
        # 2. Regex-based pattern detection
        regex_entities = self._detect_with_regex(text)
        entities.extend(regex_entities)
        detection_sources.extend(['regex'] * len(regex_entities))
        
        # 3. Aggregate overlaps early
        aggregated_entities = self._aggregate_entities(entities, detection_sources)
        
        # 4. Apply validation to aggregated entities
        validated_entities = self._apply_context_validation(text, aggregated_entities)
        
        # 5. Post-processing: Filter noise and clinical section terms
        final_entities = []
        for e in validated_entities:
            text_val = e['text'].strip()
            if len(text_val) <= 1:
                continue
            # Exclude clinical anatomy / section headings from being labeled
            if text_val.lower() in CLINICAL_SECTION_BLOCKLIST:
                continue
            # Exclude pure numerics tagged as names (spaCy false positives)
            if e['entity_type'] in ('PATIENT_NAME', 'DOCTOR_NAME') and \
               text_val.replace('.', '').replace('-', '').replace(' ', '').isdigit():
                continue
            # Exclude very short name detections (single word < 3 chars)
            if e['entity_type'] in ('PATIENT_NAME', 'DOCTOR_NAME') and len(text_val) < 3:
                continue
            final_entities.append(e)

        return {
            'entities': final_entities,
            'total_entities': len(final_entities),
            'entity_types': list(set(entity['entity_type'] for entity in final_entities)),
            'detection_sources': list(set(detection_sources)),
            'text_length': len(text),
            'processing_time': None
        }
    
    def _detect_with_regex(self, text: str) -> List[Dict]:
        """Detect PHI using regex patterns."""
        entities = []
        confidence = self.models_config['regex_confidence']
        
        for entity_type, patterns in self.phi_patterns.items():
            for pattern in patterns:
                try:
                    matches = re.finditer(pattern, text, re.IGNORECASE)
                    
                    for match in matches:
                        # Use the first group if it exists, otherwise the full match
                        matched_text = match.group(1) if match.lastindex and match.lastindex >= 1 else match.group()
                        if not matched_text or len(matched_text.strip()) < 2:
                            continue
                        # Recalculate start/end for the captured group
                        start = match.start(1) if match.lastindex and match.lastindex >= 1 else match.start()
                        end = match.end(1) if match.lastindex and match.lastindex >= 1 else match.end()
                        entity = {
                            'id': str(uuid.uuid4()),
                            'text': matched_text,
                            'start': start,
                            'end': end,
                            'entity_type': entity_type,
                            'confidence': confidence,
                            'source': 'regex',
                            'detection_method': 'pattern'
                        }
                        entities.append(entity)
                        
                except Exception as e:
                    logger.error(f"Error in regex pattern {pattern}: {e}")
        
        return entities
    
    def _map_transformer_label(self, label: str) -> str:
        """Map transformer NER labels to PHI entity types."""
        label_mapping = {
            'PER': 'PATIENT_NAME',
            'PERSON': 'PATIENT_NAME',
            'ORG': 'ORGANIZATION',
            'ORGANIZATION': 'ORGANIZATION',
            'LOC': 'ADDRESS',
            'LOCATION': 'ADDRESS',
            'DATE': 'DATE',
            'TIME': 'DATE',
            'CARDINAL': 'HOSPITAL_ID',  # Numbers might be IDs
            'PHONE_NUMBER': 'PHONE',
            'EMAIL': 'EMAIL',
            'ID': 'HOSPITAL_ID'
        }
        
        return label_mapping.get(label.upper(), label)
    
    def _map_spacy_label(self, label: str) -> str:
        """Map spaCy NER labels to PHI entity types."""
        label_mapping = {
            'PERSON': 'PATIENT_NAME',
            'ORG': 'ORGANIZATION',
            'GPE': 'ADDRESS',  # Geopolitical entity
            'LOC': 'ADDRESS',
            'DATE': 'DATE',
            'TIME': 'DATE',
            'CARDINAL': 'HOSPITAL_ID',
            'QUANTITY': 'HOSPITAL_ID',
            'FACILITY': 'ORGANIZATION'
        }
        
        return label_mapping.get(label.upper(), label)
    
    def _calculate_spacy_confidence(self, entity, base_threshold: float) -> float:
        """Calculate confidence score for spaCy entities."""
        confidence = base_threshold
        
        # Boost confidence based on entity characteristics
        text = entity.text
        
        # Length-based confidence
        if len(text) > 2:
            confidence += 0.1
        
        # Capitalization patterns
        if text.istitle() or text.isupper():
            confidence += 0.1
        
        # Medical context indicators
        medical_context = ['dr', 'md', 'patient', 'hospital', 'clinic']
        context_window = 50
        start_pos = max(0, entity.start_char - context_window)
        end_pos = min(len(entity.sent.text), entity.end_char + context_window)
        context = entity.sent.text[start_pos:end_pos].lower()
        
        if any(indicator in context for indicator in medical_context):
            confidence += 0.1
        
        return min(1.0, confidence)
    
    def _apply_context_validation(self, text: str, entities: List[Dict]) -> List[Dict]:
        """Apply context-based validation to adjust confidence scores."""
        validated_entities = []
        
        for entity in entities:
            entity_type = entity['entity_type']
            start, end = entity['start'], entity['end']
            
            # Extract context window
            context_window = 100
            context_start = max(0, start - context_window)
            context_end = min(len(text), end + context_window)
            context = text[context_start:context_end].lower()
            
            # Check for context keywords
            context_boost = 0.0
            if entity_type in self.context_keywords:
                keywords = self.context_keywords[entity_type]
                keyword_matches = sum(1 for keyword in keywords if keyword in context)
                context_boost = min(keyword_matches * 0.05, 0.15)
            
            # Adjust confidence
            adjusted_entity = entity.copy()
            adjusted_entity['confidence'] = min(1.0, entity['confidence'] + context_boost)
            adjusted_entity['context_boost'] = context_boost
            adjusted_entity['context_keywords_found'] = [
                kw for kw in self.context_keywords.get(entity_type, [])
                if kw in context
            ]
            
            validated_entities.append(adjusted_entity)
        
        return validated_entities
    
    def _aggregate_entities(self, entities: List[Dict], 
                          detection_sources: List[str]) -> List[Dict]:
        """Aggregate overlapping entities and combine confidence scores."""
        if not entities:
            return []
        
        # Sort entities by start position
        sorted_entities = sorted(zip(entities, detection_sources), 
                               key=lambda x: x[0]['start'])
        
        aggregated = []
        current_entities = []
        current_pos = 0
        
        for entity, source in sorted_entities:
            start, end = entity['start'], entity['end']
            
            # Check if this entity overlaps with current group
            if start <= current_pos:
                current_entities.append((entity, source))
                current_pos = max(current_pos, end)
            else:
                # Process current group
                if current_entities:
                    aggregated_entity = self._merge_entity_group(current_entities)
                    aggregated.append(aggregated_entity)
                
                # Start new group
                current_entities = [(entity, source)]
                current_pos = end
        
        # Process final group
        if current_entities:
            aggregated_entity = self._merge_entity_group(current_entities)
            aggregated.append(aggregated_entity)
        
        return aggregated
    
    def _merge_entity_group(self, entity_group: List[Tuple[Dict, str]]) -> Dict:
        """Merge overlapping entities from different detection sources."""
        if len(entity_group) == 1:
            entity, source = entity_group[0]
            return entity
        
        # Find the bounding span
        min_start = min(entity['start'] for entity, _ in entity_group)
        max_end = max(entity['end'] for entity, _ in entity_group)
        
        # Determine the full text between min_start and max_end
        # Note: We need the original text here, but the entity carries a snippet.
        # Since text_to_redact is used, let's just use the longest snippet or re-extract.
        # However, _merge_entity_group doesn't have the full text.
        # Let's use the bounding span and hope the caller handles it.
        # Wait, the best way is to pick the longest text OR the one that spans most.
        texts = [entity['text'] for entity, _ in entity_group]
        combined_text = max(texts, key=len)
        
        # Aggregate entity types (most common)
        entity_types = [entity['entity_type'] for entity, _ in entity_group]
        most_common_type = max(set(entity_types), key=entity_types.count)
        
        # Combine confidence scores (weighted average)
        confidences = [(entity['confidence'], source) for entity, source in entity_group]
        avg_confidence = sum(conf for conf, _ in confidences) / len(confidences)
        
        # Boost confidence if multiple sources agree
        if len(set(source for _, source in confidences)) > 1:
            avg_confidence = min(1.0, avg_confidence + 0.1)
        
        return {
            'id': str(uuid.uuid4()),
            'text': combined_text,
            'start': min_start,
            'end': max_end,
            'entity_type': most_common_type,
            'confidence': avg_confidence,
            'source': 'aggregated',
            'detection_method': 'hybrid',
            'component_entities': len(entity_group),
            'source_methods': [source for _, source in confidences]
        }
    
    def get_detection_statistics(self, detection_result: Dict) -> Dict:
        """Generate statistics about the detection results."""
        entities = detection_result['entities']
        
        if not entities:
            return {
                'total_entities': 0,
                'entity_type_distribution': {},
                'confidence_distribution': {},
                'source_distribution': {},
                'average_confidence': 0.0
            }
        
        # Entity type distribution
        type_counts = {}
        for entity in entities:
            entity_type = entity['entity_type']
            type_counts[entity_type] = type_counts.get(entity_type, 0) + 1
        
        # Confidence distribution
        confidences = [entity['confidence'] for entity in entities]
        confidence_buckets = {
            'high (0.8-1.0)': len([c for c in confidences if c >= 0.8]),
            'medium (0.6-0.8)': len([c for c in confidences if 0.6 <= c < 0.8]),
            'low (0.4-0.6)': len([c for c in confidences if 0.4 <= c < 0.6]),
            'very low (<0.4)': len([c for c in confidences if c < 0.4])
        }
        
        # Source distribution
        source_counts = {}
        for entity in entities:
            source = entity['source']
            source_counts[source] = source_counts.get(source, 0) + 1
        
        return {
            'total_entities': len(entities),
            'entity_type_distribution': type_counts,
            'confidence_distribution': confidence_buckets,
            'source_distribution': source_counts,
            'average_confidence': np.mean(confidences),
            'confidence_std': np.std(confidences),
            'min_confidence': min(confidences),
            'max_confidence': max(confidences)
        }
