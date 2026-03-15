"""
Document Processing Layer

Handles ingestion and processing of PDF, text, and scanned documents.
Supports multiple file formats and prepares documents for OCR processing.
"""

import os
import logging
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import numpy as np
from PIL import Image
import fitz  # PyMuPDF
import pdfplumber
import cv2
import docx

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """Processes various document formats for PHI detection."""
    
    def __init__(self):
        self.supported_formats = {'.pdf', '.txt', '.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.docx'}
        
    def process_document(self, file_path: str) -> Dict:
        """
        Process document and extract text content.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Dictionary containing document metadata and content
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
            
        if file_path.suffix.lower() not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
            
        try:
            if file_path.suffix.lower() == '.pdf':
                return self._process_pdf(file_path)
            elif file_path.suffix.lower() == '.txt':
                return self._process_text(file_path)
            elif file_path.suffix.lower() == '.docx':
                return self._process_docx(file_path)
            else:
                return self._process_image(file_path)
                
        except Exception as e:
            logger.error(f"Error processing document {file_path}: {str(e)}")
            raise
    
    def _process_pdf(self, file_path: Path) -> Dict:
        """Process PDF document — always renders to images for universal OCR support."""
        content = {
            'file_path': str(file_path),
            'file_type': 'pdf',
            'pages': [],
            'full_text': '',
            'metadata': {},
            'is_scanned': False
        }
        
        try:
            doc = fitz.open(str(file_path))
            content['metadata'] = doc.metadata
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                digital_text = page.get_text().strip()
                
                # Render page to image at high DPI for OCR
                # mat = 2x scale = ~144 dpi which is good for OCR.
                mat = fitz.Matrix(2, 2)   # 2×scale → ~144 DPI
                pix = page.get_pixmap(matrix=mat, alpha=False)
                page_img_bytes = pix.tobytes("png")
                pix = None

                # Determine if we need OCR: threshold = fewer than 50 printable chars
                needs_ocr = len(digital_text) < 50
                if needs_ocr:
                    content['is_scanned'] = True

                page_content = {
                    'page_number': page_num + 1,
                    'text': digital_text,
                    'page_image_bytes': page_img_bytes,   # always store for redaction
                    'needs_ocr': needs_ocr,
                    'is_scanned': needs_ocr,
                    'ocr_words': [],    # will be filled after OCR
                    'images': []        # embedded image metadata (kept for compat)
                }

                content['pages'].append(page_content)
                if digital_text:
                    content['full_text'] += digital_text + '\n'
                    
            doc.close()
            
        except Exception as e:
            logger.error(f"Error processing PDF with PyMuPDF: {e}")
            
        return content

    
    def _process_docx(self, file_path: Path) -> Dict:
        """Process Word document."""
        content = {
            'file_path': str(file_path),
            'file_type': 'docx',
            'pages': [],
            'full_text': '',
            'metadata': {},
            'is_scanned': False
        }
        
        try:
            doc = docx.Document(file_path)
            full_text = []
            for para in doc.paragraphs:
                full_text.append(para.text)
            
            content['full_text'] = '\n'.join(full_text)
            
            # Create a virtual page for compatibility
            content['pages'].append({
                'page_number': 1,
                'text': content['full_text'],
                'images': [],
                'is_scanned': False
            })
            
        except Exception as e:
            logger.error(f"Error processing Word document: {e}")
            
        return content

    def _process_text(self, file_path: Path) -> Dict:
        """Process plain text document."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                text = f.read()
                
        content = {
            'file_path': str(file_path),
            'file_type': 'txt',
            'pages': [{
                'page_number': 1,
                'text': text,
                'images': [],
                'is_scanned': False,
                'tables': []
            }],
            'full_text': text,
            'metadata': {'filename': file_path.name},
            'is_scanned': False
        }
        
        return content
    
    def _process_image(self, file_path: Path) -> Dict:
        """Process image document (scanned document)."""
        try:
            with Image.open(file_path) as img:
                # Convert to RGB if necessary
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Preprocess image for better OCR
                processed_img = self._preprocess_image(np.array(img))
                
                content = {
                    'file_path': str(file_path),
                    'file_type': 'image',
                    'pages': [{
                        'page_number': 1,
                        'text': '',  # Will be filled by OCR
                        'images': [{
                            'page': 0,
                            'image_index': 0,
                            'data': processed_img.tobytes(),
                            'width': processed_img.shape[1],
                            'height': processed_img.shape[0]
                        }],
                        'is_scanned': True,
                        'tables': []
                    }],
                    'full_text': '',
                    'metadata': {
                        'filename': file_path.name,
                        'width': img.width,
                        'height': img.height
                    },
                    'is_scanned': True
                }
                
                return content
                
        except Exception as e:
            logger.error(f"Error processing image {file_path}: {e}")
            raise
    
    def _is_scanned_page(self, text: str, page_rect) -> bool:
        """
        Determine if a PDF page is likely scanned based on text density.
        
        Args:
            text: Extracted text from the page
            page_rect: Page rectangle dimensions
            
        Returns:
            Boolean indicating if page is likely scanned
        """
        if not text or len(text.strip()) < 50:
            return True
            
        # Calculate text density
        page_area = page_rect.width * page_rect.height
        text_density = len(text) / page_area if page_area > 0 else 0
        
        # Threshold for scanned pages (empirically determined)
        return text_density < 0.0001
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for better OCR results.
        
        Args:
            image: Input image as numpy array
            
        Returns:
            Preprocessed image
        """
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # Apply adaptive thresholding
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Noise reduction
        denoised = cv2.medianBlur(binary, 3)
        
        # Optional: Deskewing (simplified approach)
        try:
            # Find the angle of the text
            coords = np.column_stack(np.where(denoised > 0))
            if len(coords) > 0:
                angle = cv2.minAreaRect(coords)[-1]
                if angle < -45:
                    angle = -(90 + angle)
                else:
                    angle = -angle
                    
                # Rotate the image
                (h, w) = denoised.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(denoised, M, (w, h), 
                                       borderMode=cv2.BORDER_REPLICATE)
                return rotated
        except:
            pass
            
        return denoised
    
    def get_page_images(self, content: Dict, page_num: int) -> List[np.ndarray]:
        """
        Extract images from a specific page for OCR processing.
        
        Args:
            content: Document content dictionary
            page_num: Page number (1-indexed)
            
        Returns:
            List of numpy arrays representing images
        """
        images = []
        
        if page_num <= len(content['pages']):
            page = content['pages'][page_num - 1]
            for img_info in page.get('images', []):
                try:
                    # Convert image data back to numpy array
                    img_array = np.frombuffer(img_info['data'], dtype=np.uint8)
                    img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        images.append(img)
                except Exception as e:
                    logger.warning(f"Error decoding image: {e}")
                    
        return images
    
    def extract_tables(self, content: Dict) -> List[Dict]:
        """
        Extract table data from document.
        
        Args:
            content: Document content dictionary
            
        Returns:
            List of dictionaries containing table data
        """
        tables = []
        
        for page_num, page in enumerate(content['pages']):
            page_tables = page.get('tables', [])
            for table_idx, table in enumerate(page_tables):
                if table and len(table) > 1:  # Ensure table has header and data
                    table_data = {
                        'page': page_num + 1,
                        'table_index': table_idx,
                        'headers': table[0],
                        'rows': table[1:],
                        'text': ' '.join([' '.join(row) for row in table if row])
                    }
                    tables.append(table_data)
                    
        return tables
