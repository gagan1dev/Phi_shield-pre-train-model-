"""
Test Suite for Healthcare Data De-Identification Pipeline

Comprehensive tests for all pipeline components and functionality.
"""

import pytest
import asyncio
import tempfile
import shutil
from pathlib import Path
import json
from unittest.mock import Mock, patch

# Add src to path for imports
import sys
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from deidentification_pipeline import DeIdentificationPipeline
from document_processor import DocumentProcessor
from ocr_processor import OCRProcessor
from text_normalizer import TextNormalizer
from phi_detector import PHIDetector
from phi_aggregator import PHIAggregator
from anonymizer import Anonymizer, AnonymizationStrategy
from output_generator import OutputGenerator
from evaluation import EvaluationMetrics, ExplainabilityAnalyzer

class TestDocumentProcessor:
    """Test document processing functionality."""
    
    def setup_method(self):
        """Setup test environment."""
        self.processor = DocumentProcessor()
        self.temp_dir = Path(tempfile.mkdtemp())
    
    def teardown_method(self):
        """Cleanup test environment."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_process_text_file(self):
        """Test processing of text files."""
        # Create test text file
        test_file = self.temp_dir / "test.txt"
        test_content = "Patient: John Smith\nPhone: (555) 123-4567"
        test_file.write_text(test_content)
        
        # Process file
        result = self.processor.process_document(str(test_file))
        
        assert result['file_type'] == 'txt'
        assert result['full_text'] == test_content
        assert len(result['pages']) == 1
        assert result['pages'][0]['text'] == test_content
        assert not result['is_scanned']
    
    def test_process_unsupported_format(self):
        """Test handling of unsupported file formats."""
        test_file = self.temp_dir / "test.xyz"
        test_file.write_text("test content")
        
        with pytest.raises(ValueError, match="Unsupported file format"):
            self.processor.process_document(str(test_file))
    
    def test_process_nonexistent_file(self):
        """Test handling of non-existent files."""
        with pytest.raises(FileNotFoundError):
            self.processor.process_document("nonexistent.txt")

class TestTextNormalizer:
    """Test text normalization functionality."""
    
    def setup_method(self):
        """Setup test environment."""
        self.normalizer = TextNormalizer()
    
    def test_basic_normalization(self):
        """Test basic text normalization."""
        text = "Patient:  John  Smith\n\nPhone: (555)  123-4567"
        result = self.normalizer.normalize_text(text)
        
        assert result['normalized_text'] == "Patient: John Smith\nPhone: (555) 123-4567"
        assert result['quality_score'] > 0.0
        assert isinstance(result['corrections_made'], list)
    
    def test_ocr_error_correction(self):
        """Test OCR error correction."""
        text = "Patient: J0hn Sm1th\nM1: 5mg"
        result = self.normalizer.normalize_text(text)
        
        # Should correct common OCR errors
        assert "J0hn" not in result['normalized_text']
        assert "Sm1th" not in result['normalized_text']
    
    def test_empty_text(self):
        """Test handling of empty text."""
        result = self.normalizer.normalize_text("")
        
        assert result['normalized_text'] == ""
        assert result['quality_score'] == 0.0

class TestAnonymizer:
    """Test anonymization functionality."""
    
    def setup_method(self):
        """Setup test environment."""
        self.anonymizer = Anonymizer()
    
    def test_redaction_strategy(self):
        """Test redaction anonymization strategy."""
        text = "Patient: John Smith"
        entities = [{
            'text': 'John Smith',
            'start': 9,
            'end': 19,
            'entity_type': 'PATIENT_NAME',
            'confidence': 0.9
        }]
        
        result = self.anonymizer.anonymize_text(text, entities, AnonymizationStrategy.REDACTION)
        
        assert '[NAME]' in result['anonymized_text']
        assert 'John Smith' not in result['anonymized_text']
        assert len(result['anonymizations']) == 1
    
    def test_masking_strategy(self):
        """Test masking anonymization strategy."""
        text = "Phone: (555) 123-4567"
        entities = [{
            'text': '(555) 123-4567',
            'start': 7,
            'end': 20,
            'entity_type': 'PHONE',
            'confidence': 0.9
        }]
        
        result = self.anonymizer.anonymize_text(text, entities, AnonymizationStrategy.MASKING)
        
        assert '***-***-####' in result['anonymized_text']
        assert '(555) 123-4567' not in result['anonymized_text']
    
    def test_surrogate_strategy(self):
        """Test surrogate anonymization strategy."""
        text = "Email: user@example.com"
        entities = [{
            'text': 'user@example.com',
            'start': 6,
            'end': 21,
            'entity_type': 'EMAIL',
            'confidence': 0.9
        }]
        
        result = self.anonymizer.anonymize_text(text, entities, AnonymizationStrategy.SURROGATE)
        
        assert 'user@example.com' not in result['anonymized_text']
        assert '@example.com' in result['anonymized_text']  # Preserves domain
    
    def test_no_entities(self):
        """Test anonymization with no entities."""
        text = "No PHI here"
        entities = []
        
        result = self.anonymizer.anonymize_text(text, entities)
        
        assert result['anonymized_text'] == text
        assert len(result['anonymizations']) == 0

class TestEvaluationMetrics:
    """Test evaluation metrics functionality."""
    
    def setup_method(self):
        """Setup test environment."""
        self.evaluator = EvaluationMetrics()
    
    def test_detection_metrics_perfect_match(self):
        """Test detection metrics with perfect matching."""
        predicted = [
            {'text': 'John Smith', 'start': 0, 'end': 10, 'entity_type': 'PATIENT_NAME', 'confidence': 0.9}
        ]
        ground_truth = [
            {'text': 'John Smith', 'start': 0, 'end': 10, 'entity_type': 'PATIENT_NAME'}
        ]
        
        metrics = self.evaluator.calculate_detection_metrics(predicted, ground_truth)
        
        assert metrics['overall_metrics']['precision'] == 1.0
        assert metrics['overall_metrics']['recall'] == 1.0
        assert metrics['overall_metrics']['f1_score'] == 1.0
        assert metrics['overall_metrics']['true_positives'] == 1
        assert metrics['overall_metrics']['false_positives'] == 0
        assert metrics['overall_metrics']['false_negatives'] == 0
    
    def test_detection_metrics_no_match(self):
        """Test detection metrics with no matching."""
        predicted = [
            {'text': 'John Smith', 'start': 0, 'end': 10, 'entity_type': 'PATIENT_NAME', 'confidence': 0.9}
        ]
        ground_truth = [
            {'text': 'Jane Doe', 'start': 20, 'end': 28, 'entity_type': 'PATIENT_NAME'}
        ]
        
        metrics = self.evaluator.calculate_detection_metrics(predicted, ground_truth)
        
        assert metrics['overall_metrics']['precision'] == 0.0
        assert metrics['overall_metrics']['recall'] == 0.0
        assert metrics['overall_metrics']['f1_score'] == 0.0
        assert metrics['overall_metrics']['true_positives'] == 0
        assert metrics['overall_metrics']['false_positives'] == 1
        assert metrics['overall_metrics']['false_negatives'] == 1
    
    def test_anonymization_metrics(self):
        """Test anonymization quality metrics."""
        original = "Patient: John Smith"
        anonymized = "Patient: [NAME]"
        entities = [{'text': 'John Smith', 'start': 9, 'end': 19, 'entity_type': 'PATIENT_NAME'}]
        
        metrics = self.evaluator.calculate_anonymization_metrics(original, anonymized, entities)
        
        assert 'coverage' in metrics
        assert 'privacy' in metrics
        assert 'utility' in metrics
        assert 'format' in metrics
        
        # Should have 100% coverage
        assert metrics['coverage']['coverage_rate'] == 1.0

class TestExplainabilityAnalyzer:
    """Test explainability functionality."""
    
    def setup_method(self):
        """Setup test environment."""
        self.analyzer = ExplainabilityAnalyzer()
    
    def test_detection_explanation(self):
        """Test detection explanation generation."""
        entity = {
            'text': 'John Smith',
            'entity_type': 'PATIENT_NAME',
            'confidence': 0.9,
            'detection_method': 'transformer',
            'source': 'clinical_bert'
        }
        context = "Patient: John Smith came to the hospital"
        
        explanation = self.analyzer.generate_detection_explanation(entity, context)
        
        assert explanation['entity'] == 'John Smith'
        assert explanation['entity_type'] == 'PATIENT_NAME'
        assert explanation['confidence'] == 0.9
        assert len(explanation['reasoning']) > 0
        assert 'context_analysis' in explanation
        assert 'confidence_factors' in explanation
    
    def test_anonymization_explanation(self):
        """Test anonymization explanation generation."""
        anonymization = {
            'original_text': 'John Smith',
            'replacement': '[NAME]',
            'entity_type': 'PATIENT_NAME',
            'strategy': 'redaction'
        }
        
        explanation = self.analyzer.generate_anonymization_explanation(anonymization)
        
        assert explanation['original_text'] == 'John Smith'
        assert explanation['replacement'] == '[NAME]'
        assert explanation['strategy'] == 'redaction'
        assert len(explanation['reasoning']) > 0
        assert 'privacy_impact' in explanation
        assert 'utility_impact' in explanation
        assert 'alternatives' in explanation

class TestOutputGenerator:
    """Test output generation functionality."""
    
    def setup_method(self):
        """Setup test environment."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.config = {'output_dir': str(self.temp_dir)}
        self.generator = OutputGenerator(self.config)
    
    def teardown_method(self):
        """Cleanup test environment."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_json_report_generation(self):
        """Test JSON report generation."""
        processing_result = {
            'document_info': {'filename': 'test.txt', 'file_type': 'txt'},
            'phi_detection': {'entities': []},
            'anonymization_result': {'anonymized_text': 'test', 'anonymizations': []},
            'quality_metrics': {'quality_score': 0.8}
        }
        
        output_file = self.generator.generate_json_report(processing_result, "test_report.json")
        
        assert output_file.exists()
        assert output_file.suffix == '.json'
        
        # Verify content
        with open(output_file) as f:
            report = json.load(f)
        
        assert 'metadata' in report
        assert 'document_info' in report
        assert 'phi_detection' in report
        assert 'anonymization' in report
        assert 'quality_metrics' in report
    
    def test_text_output_generation(self):
        """Test text output generation."""
        processing_result = {
            'anonymization_result': {
                'original_text': 'Patient: John Smith',
                'anonymized_text': 'Patient: [NAME]',
                'anonymizations': []
            }
        }
        
        output_file = self.generator.generate_text_output(processing_result, "test_redacted.txt")
        
        assert output_file.exists()
        assert output_file.suffix == '.txt'
        
        # Verify content
        content = output_file.read_text()
        assert "DE-IDENTIFIED HEALTHCARE DOCUMENT" in content
        assert "Patient: [NAME]" in content

class TestIntegration:
    """Integration tests for the complete pipeline."""
    
    def setup_method(self):
        """Setup test environment."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.pipeline = DeIdentificationPipeline()
    
    def teardown_method(self):
        """Cleanup test environment."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @pytest.mark.asyncio
    async def test_complete_pipeline(self):
        """Test complete pipeline with a simple document."""
        # Create test document
        test_file = self.temp_dir / "test_document.txt"
        test_content = """
        Patient Medical Record
        
        Patient Name: John Smith
        Phone: (555) 123-4567
        Email: john.smith@email.com
        
        Diagnosis: Type 2 Diabetes
        Treatment: Metformin 500mg twice daily
        Doctor: Dr. Jane Johnson, MD
        """
        test_file.write_text(test_content)
        
        # Process document
        result = await self.pipeline.process_document(
            str(test_file),
            output_filename="integration_test"
        )
        
        assert result['status'] == 'success'
        assert result['processing_time'] > 0
        assert 'output_results' in result
        assert 'pipeline_summary' in result
        
        summary = result['pipeline_summary']
        assert summary['detection_summary']['entities_found'] > 0
        assert summary['anonymization_summary']['entities_anonymized'] > 0
    
    def test_file_validation(self):
        """Test file validation functionality."""
        # Test valid file
        valid_file = self.temp_dir / "valid.txt"
        valid_file.write_text("test content")
        
        validation = self.pipeline.validate_file(str(valid_file))
        assert validation['valid'] == True
        assert validation['file_exists'] == True
        assert validation['supported_format'] == True
        assert validation['file_size_ok'] == True
        
        # Test invalid file
        invalid_file = self.temp_dir / "invalid.xyz"
        invalid_file.write_text("test content")
        
        validation = self.pipeline.validate_file(str(invalid_file))
        assert validation['valid'] == False
        assert validation['supported_format'] == False
    
    def test_pipeline_info(self):
        """Test pipeline information retrieval."""
        info = self.pipeline.get_pipeline_info()
        
        assert 'pipeline_version' in info
        assert 'components' in info
        assert 'capabilities' in info
        assert len(info['capabilities']) > 0

# Performance tests
class TestPerformance:
    """Performance tests for the pipeline."""
    
    def setup_method(self):
        """Setup test environment."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.pipeline = DeIdentificationPipeline()
    
    def teardown_method(self):
        """Cleanup test environment."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @pytest.mark.asyncio
    async def test_processing_performance(self):
        """Test processing performance with larger document."""
        # Create larger test document
        test_file = self.temp_dir / "large_document.txt"
        
        # Generate content with multiple PHI instances
        content = []
        for i in range(100):
            content.append(f"Patient {i}: John Smith{i}")
            content.append(f"Phone: (555) {i:03d}-{i:04d}")
            content.append(f"Email: john{i}@email.com")
            content.append("Diagnosis: Hypertension")
            content.append("")  # Empty line
        
        test_file.write_text("\n".join(content))
        
        # Process and measure time
        import time
        start_time = time.time()
        
        result = await self.pipeline.process_document(str(test_file))
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        assert result['status'] == 'success'
        assert processing_time < 30  # Should complete within 30 seconds
        assert result['pipeline_summary']['detection_summary']['entities_found'] > 200

# Error handling tests
class TestErrorHandling:
    """Test error handling in various scenarios."""
    
    def setup_method(self):
        """Setup test environment."""
        self.temp_dir = Path(tempfile.mkdtemp())
        self.pipeline = DeIdentificationPipeline()
    
    def teardown_method(self):
        """Cleanup test environment."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    @pytest.mark.asyncio
    async def test_corrupted_file_handling(self):
        """Test handling of corrupted files."""
        # Create a file with invalid encoding
        corrupted_file = self.temp_dir / "corrupted.txt"
        corrupted_file.write_bytes(b'\x00\x01\x02\x03\x04\x05')
        
        result = await self.pipeline.process_document(str(corrupted_file))
        
        assert result['status'] == 'error'
        assert 'error' in result
    
    @pytest.mark.asyncio
    async def test_empty_file_handling(self):
        """Test handling of empty files."""
        empty_file = self.temp_dir / "empty.txt"
        empty_file.write_text("")
        
        result = await self.pipeline.process_document(str(empty_file))
        
        # Should handle empty files gracefully
        assert result['status'] == 'success'
        assert result['pipeline_summary']['detection_summary']['entities_found'] == 0

# Configuration tests
class TestConfiguration:
    """Test configuration management."""
    
    def setup_method(self):
        """Setup test environment."""
        self.temp_dir = Path(tempfile.mkdtemp())
    
    def teardown_method(self):
        """Cleanup test environment."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_custom_configuration(self):
        """Test pipeline with custom configuration."""
        custom_config = {
            'ocr_engine': 'tesseract',
            'anonymization_config': {
                'default_strategy': 'masking',
                'masking_char': '#'
            },
            'output_config': {
                'output_dir': str(self.temp_dir)
            }
        }
        
        pipeline = DeIdentificationPipeline(custom_config)
        
        # Verify configuration was applied
        assert pipeline.ocr_processor.engine == 'tesseract'
        assert pipeline.anonymizer.config['masking_char'] == '#'
        assert str(pipeline.output_generator.output_dir) == str(self.temp_dir)

if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
