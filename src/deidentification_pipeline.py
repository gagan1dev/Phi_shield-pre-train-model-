"""
Main De-Identification Pipeline

Orchestrates the entire healthcare data de-identification process:
document processing, OCR, text normalization, PHI detection, aggregation,
anonymization, and output generation.
"""

import time
import logging
from typing import Dict, List, Optional, Union
from pathlib import Path
import asyncio
from concurrent.futures import ThreadPoolExecutor

from .document_processor import DocumentProcessor
from .ocr_processor import OCRProcessor
from .text_normalizer import TextNormalizer
from .phi_detector import PHIDetector
from .phi_aggregator import PHIAggregator
from .anonymizer import Anonymizer
from .output_generator import OutputGenerator

logger = logging.getLogger(__name__)

class DeIdentificationPipeline:
    """Main pipeline for healthcare data de-identification."""
    
    def __init__(self, config: Dict = None):
        """
        Initialize the de-identification pipeline.
        
        Args:
            config: Configuration dictionary for all components
        """
        self.config = config or {}
        
        # Initialize pipeline components
        self.document_processor = DocumentProcessor()
        self.ocr_processor = OCRProcessor(
            engine=self.config.get('ocr_engine', 'easyocr'),
            languages=self.config.get('ocr_languages', ['en'])
        )
        self.text_normalizer = TextNormalizer()
        self.phi_detector = PHIDetector(self.config.get('models_config'))
        self.phi_aggregator = PHIAggregator(self.config.get('aggregation_config'))
        self.anonymizer = Anonymizer(self.config.get('anonymization_config'))
        self.output_generator = OutputGenerator(self.config.get('output_config'))
        
        # Processing statistics
        self.processing_stats = {}
    
    async def process_document(self, file_path: str, 
                            output_filename: str = None,
                            anonymization_strategy: str = None) -> Dict:
        """
        Process a document through the complete de-identification pipeline.
        
        Args:
            file_path: Path to the document file
            output_filename: Base filename for outputs (optional)
            anonymization_strategy: Override anonymization strategy (optional)
            
        Returns:
            Complete processing result with all outputs
        """
        start_time = time.time()
        
        try:
            logger.info(f"Starting de-identification pipeline for: {file_path}")
            
            # Step 1: Document Ingestion
            logger.info("Step 1: Document ingestion")
            document_content = await self._process_step_async(
                self.document_processor.process_document, file_path
            )
            
            # Step 2: OCR Processing (if needed)
            logger.info("Step 2: OCR processing")
            ocr_results = await self._process_ocr_if_needed(document_content)
            
            # Step 3: Text Normalization
            logger.info("Step 3: Text normalization")
            normalized_text = await self._process_step_async(
                self._normalize_document_text, document_content, ocr_results
            )
            
            # Step 4: PHI Detection
            logger.info("Step 4: PHI detection")
            phi_detection_result = await self._process_step_async(
                self.phi_detector.detect_phi, normalized_text
            )
            
            # Step 5: PHI Aggregation
            logger.info("Step 5: PHI aggregation")
            aggregated_phi = await self._process_step_async(
                self.phi_aggregator.aggregate_detections, [phi_detection_result]
            )
            
            # Step 6: Anonymization
            logger.info("Step 6: Anonymization")
            anonymization_result = await self._process_step_async(
                self.anonymizer.anonymize_text, 
                normalized_text, 
                aggregated_phi['entities'],
                anonymization_strategy
            )
            
            # Step 7: Quality Evaluation
            logger.info("Step 7: Quality evaluation")
            quality_metrics = await self._process_step_async(
                self._evaluate_processing_quality,
                normalized_text,
                anonymization_result,
                aggregated_phi['entities']
            )
            
            # Step 8: Output Generation
            logger.info("Step 8: Output generation")
            output_results = await self._process_step_async(
                self.output_generator.generate_complete_output,
                self._build_processing_result(
                    file_path, document_content, normalized_text,
                    phi_detection_result, aggregated_phi,
                    anonymization_result, quality_metrics
                ),
                output_filename
            )
            
            # Calculate total processing time
            total_time = time.time() - start_time
            
            # Build final result
            final_result = {
                'status': 'success',
                'file_path': file_path,
                'processing_time': total_time,
                'output_results': output_results,
                'pipeline_summary': self._generate_pipeline_summary(
                    document_content, phi_detection_result, 
                    anonymization_result, quality_metrics
                )
            }
            
            logger.info(f"Pipeline completed successfully in {total_time:.2f} seconds")
            return final_result
            
        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            return {
                'status': 'error',
                'file_path': file_path,
                'error': str(e),
                'processing_time': time.time() - start_time
            }
    
    async def _process_step_async(self, func, *args, **kwargs):
        """Execute a processing step asynchronously."""
        loop = asyncio.get_event_loop()
        
        with ThreadPoolExecutor() as executor:
            result = await loop.run_in_executor(executor, func, *args, **kwargs)
        
        return result
    
    async def _process_ocr_if_needed(self, document_content: Dict) -> Dict:
        """Process OCR if document contains scanned pages."""
        ocr_results = {'processed_pages': 0, 'ocr_text': '', 'full_text': ''}
        
        if not document_content.get('is_scanned', False):
            # No OCR needed
            ocr_results['full_text'] = document_content.get('full_text', '')
            return ocr_results
        
        # Process each scanned page
        for page in document_content.get('pages', []):
            if page.get('is_scanned', False):
                # Extract images from page
                images = self.document_processor.get_page_images(
                    document_content, page['page_number']
                )
                
                if images:
                    # Run OCR on images
                    page_ocr_results = self.ocr_processor.extract_text(images)
                    
                    for result in page_ocr_results:
                        ocr_results['ocr_text'] += result['text'] + '\n'
                        ocr_results['processed_pages'] += 1
        
        # Combine OCR text with existing text
        existing_text = document_content.get('full_text', '')
        ocr_results['full_text'] = existing_text + '\n' + ocr_results['ocr_text']
        
        return ocr_results
    
    async def _normalize_document_text(self, document_content: Dict, 
                                     ocr_results: Dict) -> str:
        """Normalize text from document processing and OCR."""
        # Get the full text (combination of original and OCR)
        full_text = ocr_results.get('full_text', document_content.get('full_text', ''))
        
        if not full_text:
            return ""
        
        # Normalize the text
        normalization_result = self.text_normalizer.normalize_text(full_text)
        
        # Return the normalized text
        return normalization_result['normalized_text']
    
    async def _evaluate_processing_quality(self, original_text: str,
                                          anonymization_result: Dict,
                                          phi_entities: List[Dict]) -> Dict:
        """Evaluate the quality of the de-identification process."""
        return self.anonymizer.evaluate_anonymization_quality(
            original_text,
            anonymization_result.get('anonymized_text', ''),
            phi_entities
        )
    
    def _build_processing_result(self, file_path: str,
                               document_content: Dict,
                               normalized_text: str,
                               phi_detection_result: Dict,
                               aggregated_phi: Dict,
                               anonymization_result: Dict,
                               quality_metrics: Dict) -> Dict:
        """Build comprehensive processing result for output generation."""
        return {
            'document_info': {
                'filename': Path(file_path).name,
                'file_type': document_content.get('file_type', 'unknown'),
                'text_length': len(normalized_text),
                'is_scanned': document_content.get('is_scanned', False),
                'pages_processed': len(document_content.get('pages', []))
            },
            'processing_steps': {
                'document_ingestion': 'completed',
                'ocr_processing': 'completed' if document_content.get('is_scanned') else 'skipped',
                'text_normalization': 'completed',
                'phi_detection': 'completed',
                'phi_aggregation': 'completed',
                'anonymization': 'completed',
                'quality_evaluation': 'completed'
            },
            'phi_detection': phi_detection_result,
            'aggregated_phi': aggregated_phi,
            'anonymization_result': anonymization_result,
            'quality_metrics': quality_metrics
        }
    
    def _generate_pipeline_summary(self, document_content: Dict,
                                 phi_detection_result: Dict,
                                 anonymization_result: Dict,
                                 quality_metrics: Dict) -> Dict:
        """Generate summary of pipeline execution."""
        return {
            'document_summary': {
                'file_type': document_content.get('file_type', 'unknown'),
                'pages': len(document_content.get('pages', [])),
                'is_scanned': document_content.get('is_scanned', False),
                'text_length': len(document_content.get('full_text', ''))
            },
            'detection_summary': {
                'entities_found': len(phi_detection_result.get('entities', [])),
                'entity_types': phi_detection_result.get('entity_types', []),
                'average_confidence': self._calculate_avg_confidence(
                    phi_detection_result.get('entities', [])
                )
            },
            'anonymization_summary': {
                'entities_anonymized': len(anonymization_result.get('anonymizations', [])),
                'strategies_used': list(set(
                    anon.get('strategy') for anon in anonymization_result.get('anonymizations', [])
                ))
            },
            'quality_summary': {
                'overall_score': quality_metrics.get('quality_score', 0),
                'coverage_rate': quality_metrics.get('coverage_rate', 0),
                'format_preservation': quality_metrics.get('format_preservation', 0)
            }
        }
    
    def _calculate_avg_confidence(self, entities: List[Dict]) -> float:
        """Calculate average confidence from entities."""
        if not entities:
            return 0.0
        
        confidences = [entity.get('confidence', 0) for entity in entities]
        return sum(confidences) / len(confidences)
    
    def process_batch(self, file_paths: List[str],
                     output_dir: str = None) -> List[Dict]:
        """
        Process multiple documents in batch.
        
        Args:
            file_paths: List of file paths to process
            output_dir: Output directory for batch results
            
        Returns:
            List of processing results
        """
        if output_dir:
            self.output_generator.output_dir = Path(output_dir)
            self.output_generator.output_dir.mkdir(exist_ok=True)
        
        results = []
        
        for file_path in file_paths:
            try:
                result = asyncio.run(self.process_document(file_path))
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {e}")
                results.append({
                    'status': 'error',
                    'file_path': file_path,
                    'error': str(e)
                })
        
        return results
    
    def get_pipeline_info(self) -> Dict:
        """Get information about the pipeline configuration and capabilities."""
        return {
            'pipeline_version': '1.0.0',
            'components': {
                'document_processor': {
                    'supported_formats': ['.pdf', '.txt', '.png', '.jpg', '.jpeg', '.tiff'],
                    'ocr_capable': True
                },
                'ocr_processor': {
                    'engine': self.ocr_processor.engine,
                    'languages': self.ocr_processor.languages
                },
                'phi_detector': {
                    'transformer_models': list(self.phi_detector.transformer_models.keys()),
                    'spacy_models': list(self.phi_detector.nlp_models.keys()),
                    'regex_patterns': len(self.phi_detector.phi_patterns)
                },
                'anonymizer': {
                    'supported_strategies': ['redaction', 'masking', 'surrogate', 'generalization'],
                    'entity_types': list(self.anonymizer.entity_configs.keys())
                },
                'output_generator': {
                    'output_formats': ['json', 'txt', 'pdf', 'csv', 'html'],
                    'output_directory': str(self.output_generator.output_dir)
                }
            },
            'capabilities': [
                'Multi-format document processing',
                'OCR for scanned documents',
                'Hybrid PHI detection',
                'Multiple anonymization strategies',
                'Comprehensive output generation',
                'Quality evaluation',
                'Batch processing'
            ]
        }
    
    def update_config(self, new_config: Dict):
        """Update pipeline configuration."""
        self.config.update(new_config)
        
        # Reinitialize components if needed
        if 'ocr_engine' in new_config or 'ocr_languages' in new_config:
            self.ocr_processor = OCRProcessor(
                engine=self.config.get('ocr_engine', 'easyocr'),
                languages=self.config.get('ocr_languages', ['en'])
            )
        
        if 'anonymization_config' in new_config:
            self.anonymizer = Anonymizer(self.config.get('anonymization_config'))
        
        if 'output_config' in new_config:
            self.output_generator = OutputGenerator(self.config.get('output_config'))
    
    def validate_file(self, file_path: str) -> Dict:
        """Validate if file can be processed by the pipeline."""
        file_path = Path(file_path)
        
        validation_result = {
            'valid': False,
            'file_exists': False,
            'supported_format': False,
            'file_size_ok': False,
            'errors': []
        }
        
        # Check if file exists
        if not file_path.exists():
            validation_result['errors'].append(f"File not found: {file_path}")
            return validation_result
        
        validation_result['file_exists'] = True
        
        # Check file format
        supported_formats = {'.pdf', '.txt', '.png', '.jpg', '.jpeg', '.tiff', '.bmp'}
        if file_path.suffix.lower() not in supported_formats:
            validation_result['errors'].append(f"Unsupported format: {file_path.suffix}")
        else:
            validation_result['supported_format'] = True
        
        # Check file size (50MB limit)
        max_size = 50 * 1024 * 1024  # 50MB
        file_size = file_path.stat().st_size
        if file_size > max_size:
            validation_result['errors'].append(f"File too large: {file_size / (1024*1024):.1f}MB")
        else:
            validation_result['file_size_ok'] = True
        
        # Overall validation
        validation_result['valid'] = (
            validation_result['file_exists'] and
            validation_result['supported_format'] and
            validation_result['file_size_ok']
        )
        
        return validation_result
