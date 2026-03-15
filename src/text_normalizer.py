"""
Text Normalization Layer

Cleans OCR artifacts, standardizes text formatting, and prepares text for NLP processing.
Handles common OCR errors, formatting issues, and text quality improvements.
"""

import re
import logging
from typing import Dict, List, Optional, Tuple
import unicodedata
from spellchecker import SpellChecker

logger = logging.getLogger(__name__)

class TextNormalizer:
    """Normalizes and cleans text from OCR and document processing."""
    
    def __init__(self):
        # Common OCR error patterns
        self.ocr_error_patterns = {
            # Character substitutions
            r'0': ['O', 'o'],  # Zero vs letter O
            r'1': ['I', 'l', '|'],  # One vs letter I/l
            r'5': ['S', 's'],  # Five vs letter S
            r'8': ['B', 'b'],  # Eight vs letter B
            
            # Common OCR artifacts
            r'\|': ['I', 'l', '1'],
            r'l': ['1', 'I'],
            r'I': ['1', 'l'],
            r'O': ['0'],
            r'o': ['0'],
            r'S': ['5'],
            r's': ['5'],
            r'B': ['8'],
            r'b': ['8'],
        }
        
        # Medical term corrections (common OCR errors in medical context)
        self.medical_corrections = {
            'rn': 'mg',  # Common OCR error
            'mg': 'mg',
            'mcg': 'mcg',
            'ug': 'mcg',
            'm1': 'ml',
            'rn1': 'ml',
            'b1': 'bp',  # blood pressure
            'hr': 'hr',  # heart rate
            'temp': 'temp',  # temperature
            'wbc': 'wbc',  # white blood count
            'rbc': 'rbc',  # red blood count
            'hgb': 'hgb',  # hemoglobin
            'hct': 'hct',  # hematocrit
        }
        
        # Initialize spell checker for medical context
        self.spell_checker = SpellChecker()
        
        # Common medical terms to add to dictionary
        medical_terms = [
            'patient', 'doctor', 'hospital', 'clinic', 'medication', 'diagnosis',
            'treatment', 'therapy', 'surgery', 'procedure', 'examination',
            'symptom', 'disease', 'condition', 'disorder', 'syndrome',
            'blood', 'pressure', 'heart', 'rate', 'temperature', 'weight',
            'height', 'laboratory', 'test', 'result', 'normal', 'abnormal',
            'acute', 'chronic', 'mild', 'moderate', 'severe', 'stable',
            'improved', 'worsened', 'unchanged', 'history', 'family',
            'allergy', 'allergic', 'reaction', 'adverse', 'effect', 'dose',
            'dosage', 'frequency', 'duration', 'prescription', 'medication',
            'administered', 'intravenous', 'oral', 'topical', 'injection'
        ]
        
        for term in medical_terms:
            self.spell_checker.word_frequency.load_words([term])
    
    def normalize_text(self, text: str, 
                      preserve_structure: bool = True) -> Dict:
        """
        Normalize text by applying various cleaning and correction techniques.
        
        Args:
            text: Input text to normalize
            preserve_structure: Whether to preserve original line structure
            
        Returns:
            Dictionary with normalized text and metadata
        """
        if not text:
            return {
                'original_text': text,
                'normalized_text': text,
                'corrections_made': [],
                'quality_score': 0.0,
                'statistics': {}
            }
        
        original_text = text
        corrections = []
        
        # Step 1: Basic cleaning
        text = self._basic_cleaning(text)
        
        # Step 2: Fix common OCR errors
        text, ocr_corrections = self._fix_ocr_errors(text)
        corrections.extend(ocr_corrections)
        
        # Step 3: Normalize whitespace
        text = self._normalize_whitespace(text, preserve_structure)
        
        # Step 4: Fix medical term OCR errors
        text, medical_corrections = self._fix_medical_ocr_errors(text)
        corrections.extend(medical_corrections)
        
        # Step 5: Spell checking (conservative approach)
        text, spell_corrections = self._conservative_spell_check(text)
        corrections.extend(spell_corrections)
        
        # Step 6: Normalize special characters
        text = self._normalize_special_characters(text)
        
        # Calculate quality score
        quality_score = self._calculate_text_quality(original_text, text)
        
        # Generate statistics
        statistics = self._generate_text_statistics(text)
        
        return {
            'original_text': original_text,
            'normalized_text': text,
            'corrections_made': corrections,
            'quality_score': quality_score,
            'statistics': statistics
        }
    
    def _basic_cleaning(self, text: str) -> str:
        """Apply basic text cleaning operations."""
        # Remove control characters except newlines and tabs
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
        
        # Remove weird characters that often appear in OCR but are noise
        text = re.sub(r'[^\x20-\x7E\n\t]', ' ', text)
        
        # Remove excessive punctuation
        text = re.sub(r'([.,;:!]){3,}', r'\1', text)
        
        return text
    
    def _fix_ocr_errors(self, text: str) -> Tuple[str, List[Dict]]:
        """Fix common OCR character recognition errors."""
        corrections = []
        
        # Context-aware corrections for common OCR mistakes
        ocr_fixes = [
            # Medical context patterns
            (r'\b(\d+)\s?rn\b', r'\1mg', 'rn to mg'),
            (r'\bm1\b', 'ml', 'm1 to ml'),
            (r'\bbl00d\b', 'blood', 'bl00d to blood'),
            (r'\bpres5ure\b', 'pressure', 'pres5ure to pressure'),
            (r'\btemp5rature\b', 'temperature', 'temp5rature to temperature'),
            
            # Number/letter confusion in context
            (r'\bO(\d{2,})\b', r'0\1', 'Letter O to zero in numbers'),
            (r'\b(\d{2,})O\b', r'\1 0', 'Letter O to zero in numbers'),
            (r'\bI(\d{2,})\b', r'1\1', 'Letter I to one in numbers'),
            (r'\b(\d{2,})I\b', r'\1 1', 'Letter I to one in numbers'),
            
            # Common word substitutions
            (r'\bcl1nic\b', 'clinic', 'cl1nic to clinic'),
            (r'\bhospita1\b', 'hospital', 'hospita1 to hospital'),
            (r'\bmed1cation\b', 'medication', 'med1cation to medication'),
            (r'\bdiagno5is\b', 'diagnosis', 'diagno5is to diagnosis'),
            (r'\ba[dt][dt][re]ss\b', 'address', 'fuzzy address'),
        ]
        
        for pattern, replacement, description in ocr_fixes:
            matches = re.findall(pattern, text, flags=re.IGNORECASE)
            if matches:
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
                corrections.append({
                    'type': 'ocr_correction',
                    'description': description,
                    'matches': len(matches)
                })
        
        return text, corrections
    
    def _normalize_whitespace(self, text: str, preserve_structure: bool) -> str:
        """Normalize whitespace while preserving structure if requested."""
        if preserve_structure:
            # Preserve line breaks but normalize spaces within lines
            lines = text.split('\n')
            normalized_lines = []
            
            for line in lines:
                # Normalize multiple spaces to single space
                line = re.sub(r'[ \t]{2,}', ' ', line)
                # Remove leading/trailing spaces
                line = line.strip()
                if line:
                    normalized_lines.append(line)
            
            return '\n'.join(normalized_lines)
        else:
            # Complete whitespace normalization
            text = re.sub(r'\s+', ' ', text)
            return text.strip()
    
    def _fix_medical_ocr_errors(self, text: str) -> Tuple[str, List[Dict]]:
        """Fix OCR errors specific to medical terminology."""
        corrections = []
        
        # Apply medical term corrections
        for incorrect, correct in self.medical_corrections.items():
            pattern = r'\b' + re.escape(incorrect) + r'\b'
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                text = re.sub(pattern, correct, text, flags=re.IGNORECASE)
                corrections.append({
                    'type': 'medical_correction',
                    'description': f'{incorrect} to {correct}',
                    'matches': len(matches)
                })
        
        # Fix common medical abbreviation OCR errors
        medical_abbrev_fixes = [
            (r'\bBP\b', 'blood pressure', 'BP expansion'),
            (r'\bHR\b', 'heart rate', 'HR expansion'),
            (r'\bRR\b', 'respiratory rate', 'RR expansion'),
            (r'\bT\b', 'temperature', 'T expansion'),
            (r'\bWBC\b', 'white blood cell', 'WBC expansion'),
            (r'\bRBC\b', 'red blood cell', 'RBC expansion'),
        ]
        
        for pattern, replacement, description in medical_abbrev_fixes:
            matches = re.findall(pattern, text)
            if matches:
                text = re.sub(pattern, replacement, text)
                corrections.append({
                    'type': 'abbreviation_expansion',
                    'description': description,
                    'matches': len(matches)
                })
        
        return text, corrections
    
    def _conservative_spell_check(self, text: str) -> Tuple[str, List[Dict]]:
        """Apply conservative spell checking to avoid over-correction."""
        corrections = []
        
        # Only check words that are clearly misspelled (high confidence)
        words = re.findall(r'\b[a-zA-Z]+\b', text)
        
        for word in words:
            if len(word) > 3:  # Skip very short words
                if word.lower() not in self.spell_checker:
                    # Get suggestions
                    suggestions = list(self.spell_checker.candidates(word.lower()))
                    
                    # Only correct if high confidence and medical context
                    if suggestions and len(suggestions) == 1:
                        suggestion = suggestions[0]
                        # Check if suggestion is more likely in medical context
                        if self._is_medical_context_correction(word, suggestion):
                            text = re.sub(r'\b' + re.escape(word) + r'\b', 
                                        suggestion, text, flags=re.IGNORECASE)
                            corrections.append({
                                'type': 'spell_correction',
                                'description': f'{word} to {suggestion}',
                                'matches': 1
                            })
        
        return text, corrections
    
    def _is_medical_context_correction(self, original: str, suggestion: str) -> bool:
        """Determine if a spell correction is appropriate in medical context."""
        # Add medical context logic here
        medical_indicators = ['patient', 'doctor', 'hospital', 'clinic', 'medication']
        
        # Simple heuristic: if the word contains medical indicators, be more conservative
        original_lower = original.lower()
        suggestion_lower = suggestion.lower()
        
        # Prefer corrections that result in valid medical terms
        medical_terms = ['diagnosis', 'treatment', 'medication', 'symptom', 'therapy']
        
        if suggestion_lower in medical_terms:
            return True
        
        # Be conservative with corrections that change meaning significantly
        if len(original) != len(suggestion):
            return False
        
        return False
    
    def _normalize_special_characters(self, text: str) -> str:
        """Normalize special characters and encoding."""
        # Normalize Unicode characters
        text = unicodedata.normalize('NFKC', text)
        
        # Fix common encoding issues
        encoding_fixes = [
            ('â€™', "'"),  # Apostrophe
            ('â€œ', '"'),  # Opening quote
            ('â€', '"'),   # Closing quote
            ('â€¦', '...'), # Ellipsis
            ('â€"', '-'),  # En dash
            ('â€"', '—'),  # Em dash
        ]
        
        for wrong, correct in encoding_fixes:
            text = text.replace(wrong, correct)
        
        return text
    
    def _calculate_text_quality(self, original: str, normalized: str) -> float:
        """Calculate text quality score based on various metrics."""
        if not original:
            return 0.0
        
        # Base score starts at 1.0
        score = 1.0
        
        # Penalty for excessive corrections (over-normalization)
        correction_ratio = len(normalized) / max(len(original), 1)
        if correction_ratio < 0.8 or correction_ratio > 1.2:
            score -= 0.2
        
        # Penalty for remaining OCR artifacts
        artifact_patterns = [r'\d{3,}[a-zA-Z]+', r'[a-zA-Z]+\d{3,}']
        for pattern in artifact_patterns:
            artifacts = len(re.findall(pattern, normalized))
            score -= min(artifacts * 0.1, 0.3)
        
        # Bonus for medical term preservation
        medical_terms = ['patient', 'doctor', 'hospital', 'medication', 'diagnosis']
        medical_preserved = sum(1 for term in medical_terms if term in normalized.lower())
        score += min(medical_preserved * 0.05, 0.2)
        
        return max(0.0, min(1.0, score))
    
    def _generate_text_statistics(self, text: str) -> Dict:
        """Generate statistics about the normalized text."""
        words = re.findall(r'\b\w+\b', text)
        sentences = re.split(r'[.!?]+', text)
        lines = text.split('\n')
        
        return {
            'character_count': len(text),
            'word_count': len(words),
            'sentence_count': len([s for s in sentences if s.strip()]),
            'line_count': len(lines),
            'avg_word_length': sum(len(word) for word in words) / len(words) if words else 0,
            'numeric_ratio': len(re.findall(r'\b\d+\b', text)) / len(words) if words else 0,
            'uppercase_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0
        }
    
    def normalize_batch(self, texts: List[str]) -> List[Dict]:
        """Normalize multiple texts in batch."""
        results = []
        
        for text in texts:
            result = self.normalize_text(text)
            results.append(result)
        
        return results
