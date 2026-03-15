"""
OCR Processing Layer

Handles text extraction from scanned documents using EasyOCR and Tesseract.
Includes preprocessing, confidence scoring, and multilingual support.
"""

import os
import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import cv2
import easyocr
import pytesseract
from pytesseract import Output

logger = logging.getLogger(__name__)

class OCRProcessor:
    """OCR processing for scanned documents with multiple engine support."""
    
    def __init__(self, engine: str = "easyocr", languages: List[str] = ["en"]):
        """
        Initialize OCR processor.
        
        Args:
            engine: OCR engine to use ("easyocr" or "tesseract")
            languages: List of language codes for OCR
        """
        self.engine = engine
        self.languages = languages
        self.confidence_threshold = 0.5
        
        # Initialize OCR engine
        if engine == "easyocr":
            try:
                self.reader = easyocr.Reader(languages)
                logger.info(f"EasyOCR initialized with languages: {languages}")
            except Exception as e:
                logger.error(f"Failed to initialize EasyOCR: {e}")
                raise
                
        elif engine == "tesseract":
            try:
                # Check if Tesseract is available
                pytesseract.get_tesseract_version()
                logger.info(f"Tesseract initialized with languages: {languages}")
            except Exception as e:
                logger.error(f"Failed to initialize Tesseract: {e}")
                raise
                
        else:
            raise ValueError(f"Unsupported OCR engine: {engine}")
    
    def extract_text(self, images: List[np.ndarray], 
                    preprocess: bool = True) -> List[Dict]:
        """
        Extract text from images using OCR.
        
        Args:
            images: List of image arrays
            preprocess: Whether to apply additional preprocessing
            
        Returns:
            List of dictionaries containing extracted text and metadata
        """
        results = []
        
        for img_idx, image in enumerate(images):
            try:
                if preprocess:
                    processed_img = self._preprocess_for_ocr(image)
                else:
                    processed_img = image
                
                if self.engine == "easyocr":
                    result = self._extract_with_easyocr(processed_img, img_idx)
                else:
                    result = self._extract_with_tesseract(processed_img, img_idx)
                
                results.append(result)
                
            except Exception as e:
                logger.error(f"OCR processing failed for image {img_idx}: {e}")
                # Add empty result to maintain consistency
                results.append({
                    'image_index': img_idx,
                    'text': '',
                    'confidence': 0.0,
                    'words': [],
                    'engine': self.engine,
                    'error': str(e)
                })
        
        return results
    
    def _extract_with_easyocr(self, image: np.ndarray, 
                            image_index: int) -> Dict:
        """Extract text using EasyOCR."""
        try:
            # EasyOCR expects RGB images
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            results = self.reader.readtext(image)
            
            words = []
            full_text = ""
            total_confidence = 0.0
            word_count = 0
            
            for (bbox, text, confidence) in results:
                if confidence >= self.confidence_threshold:
                    words.append({
                        'text': text,
                        'confidence': confidence,
                        'bbox': bbox,
                        'start_pos': len(full_text),
                        'end_pos': len(full_text) + len(text)
                    })
                    full_text += text + " "
                    total_confidence += confidence
                    word_count += 1
            
            avg_confidence = total_confidence / word_count if word_count > 0 else 0.0
            
            return {
                'image_index': image_index,
                'text': full_text.strip(),
                'confidence': avg_confidence,
                'words': words,
                'engine': 'easyocr',
                'raw_results': results
            }
            
        except Exception as e:
            logger.error(f"EasyOCR extraction failed: {e}")
            raise
    
    def _extract_with_tesseract(self, image: np.ndarray, 
                              image_index: int) -> Dict:
        """Extract text using Tesseract."""
        try:
            # Configure Tesseract
            config = f'--oem 3 --psm 6 -l {"+".join(self.languages)}'
            
            # Get detailed OCR data
            data = pytesseract.image_to_data(
                image, config=config, output_type=Output.DICT
            )
            
            words = []
            full_text = ""
            total_confidence = 0.0
            word_count = 0
            
            n_boxes = len(data['text'])
            for i in range(n_boxes):
                if int(data['conf'][i]) > 0:  # Filter out empty entries
                    text = data['text'][i].strip()
                    confidence = float(data['conf'][i]) / 100.0
                    
                    if text and confidence >= self.confidence_threshold:
                        bbox = [
                            [data['left'][i], data['top'][i]],
                            [data['left'][i] + data['width'][i], data['top'][i]],
                            [data['left'][i] + data['width'][i], data['top'][i] + data['height'][i]],
                            [data['left'][i], data['top'][i] + data['height'][i]]
                        ]
                        
                        words.append({
                            'text': text,
                            'confidence': confidence,
                            'bbox': bbox,
                            'start_pos': len(full_text),
                            'end_pos': len(full_text) + len(text)
                        })
                        full_text += text + " "
                        total_confidence += confidence
                        word_count += 1
            
            avg_confidence = total_confidence / word_count if word_count > 0 else 0.0
            
            return {
                'image_index': image_index,
                'text': full_text.strip(),
                'confidence': avg_confidence,
                'words': words,
                'engine': 'tesseract',
                'raw_data': data
            }
            
        except Exception as e:
            logger.error(f"Tesseract extraction failed: {e}")
            raise
    
    def _preprocess_for_ocr(self, image: np.ndarray) -> np.ndarray:
        """
        Additional preprocessing specifically for OCR.
        
        Args:
            image: Input image array
            
        Returns:
            Preprocessed image
        """
        # Ensure image is in the right format
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply denoising
        denoised = cv2.fastNlMeansDenoising(gray)
        
        # Contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        
        # Sharpening
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        
        return sharpened
    
    def extract_structured_text(self, images: List[np.ndarray]) -> Dict:
        """
        Extract text with structure preservation (lines, paragraphs).
        
        Args:
            images: List of image arrays
            
        Returns:
            Dictionary with structured text data
        """
        structured_results = {
            'full_text': '',
            'pages': [],
            'confidence_scores': [],
            'word_details': []
        }
        
        for img_idx, image in enumerate(images):
            page_result = self.extract_text([image], preprocess=True)
            
            if page_result:
                result = page_result[0]
                
                # Analyze text structure
                lines = self._analyze_text_structure(result['text'])
                
                page_data = {
                    'page_number': img_idx + 1,
                    'text': result['text'],
                    'confidence': result['confidence'],
                    'lines': lines,
                    'words': result['words']
                }
                
                structured_results['pages'].append(page_data)
                structured_results['full_text'] += result['text'] + '\n'
                structured_results['confidence_scores'].append(result['confidence'])
                structured_results['word_details'].extend(result['words'])
        
        # Calculate overall confidence
        if structured_results['confidence_scores']:
            structured_results['overall_confidence'] = np.mean(
                structured_results['confidence_scores']
            )
        else:
            structured_results['overall_confidence'] = 0.0
        
        return structured_results
    
    def _analyze_text_structure(self, text: str) -> List[Dict]:
        """
        Analyze text structure to identify lines and paragraphs.
        
        Args:
            text: Extracted text
            
        Returns:
            List of line dictionaries with position information
        """
        lines = text.split('\n')
        structured_lines = []
        
        current_pos = 0
        for line_idx, line in enumerate(lines):
            if line.strip():  # Skip empty lines
                line_data = {
                    'line_number': line_idx + 1,
                    'text': line,
                    'start_pos': current_pos,
                    'end_pos': current_pos + len(line),
                    'is_paragraph': len(line) > 50,  # Heuristic
                    'indentation': len(line) - len(line.lstrip())
                }
                structured_lines.append(line_data)
            
            current_pos += len(line) + 1  # +1 for newline
        
        return structured_lines
    
    def get_engine_info(self) -> Dict:
        """Get information about the OCR engine."""
        info = {
            'engine': self.engine,
            'languages': self.languages,
            'confidence_threshold': self.confidence_threshold
        }
        
        if self.engine == "tesseract":
            try:
                info['tesseract_version'] = str(pytesseract.get_tesseract_version())
                info['available_languages'] = pytesseract.get_languages(config='')
            except:
                pass
        
        return info
