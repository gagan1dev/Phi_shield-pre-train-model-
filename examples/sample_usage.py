"""
Sample Usage Examples for Healthcare Data De-Identification Engine

Demonstrates how to use the system for various de-identification tasks.
"""

import asyncio
import sys
from pathlib import Path
import json

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from deidentification_pipeline import DeIdentificationPipeline
from anonymizer import AnonymizationStrategy
from evaluation import EvaluationMetrics, ExplainabilityAnalyzer

async def basic_document_processing():
    """Example 1: Basic document processing."""
    print("=" * 60)
    print("Example 1: Basic Document Processing")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = DeIdentificationPipeline()
    
    # Process a document (you would replace this with your actual file path)
    file_path = "sample_document.txt"
    
    # For demonstration, create a sample document
    sample_text = """
    Patient Medical Record
    
    Patient Name: John Smith
    Date of Birth: 01/15/1980
    Phone: (555) 123-4567
    Email: john.smith@email.com
    Address: 123 Main St, Anytown, CA 12345
    
    Diagnosis: Type 2 Diabetes
    Treatment: Metformin 500mg twice daily
    Doctor: Dr. Jane Johnson, MD
    Hospital ID: MRN123456
    
    Follow-up appointment: 03/15/2024
    """
    
    # Save sample text to file
    with open(file_path, 'w') as f:
        f.write(sample_text)
    
    try:
        # Process the document
        result = await pipeline.process_document(
            file_path,
            output_filename="basic_example",
            anonymization_strategy=AnonymizationStrategy.REDACTION.value
        )
        
        # Display results
        print(f"Processing Status: {result['status']}")
        print(f"Processing Time: {result['processing_time']:.2f} seconds")
        
        if result['status'] == 'success':
            summary = result['pipeline_summary']
            print(f"PHI Entities Found: {summary['detection_summary']['entities_found']}")
            print(f"Entities Anonymized: {summary['anonymization_summary']['entities_anonymized']}")
            print(f"Quality Score: {summary['quality_summary']['overall_score']:.2%}")
            
            # Show generated files
            print("\nGenerated Files:")
            for file_type, file_path in result['output_results']['generated_files'].items():
                print(f"  {file_type}: {file_path}")
        
    except Exception as e:
        print(f"Error: {e}")
    
    finally:
        # Cleanup
        Path(file_path).unlink(missing_ok=True)

async def batch_processing_example():
    """Example 2: Batch processing multiple documents."""
    print("\n" + "=" * 60)
    print("Example 2: Batch Processing")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = DeIdentificationPipeline()
    
    # Create sample documents
    sample_documents = [
        ("patient1.txt", "Patient: Alice Brown, Phone: (555) 111-2222, Email: alice@email.com"),
        ("patient2.txt", "Patient: Bob Davis, Phone: (555) 333-4444, Address: 456 Oak St"),
        ("patient3.txt", "Patient: Carol White, Doctor: Dr. Smith, Hospital ID: MRN789")
    ]
    
    # Save sample documents
    file_paths = []
    for filename, content in sample_documents:
        with open(filename, 'w') as f:
            f.write(content)
        file_paths.append(filename)
    
    try:
        # Process batch
        results = pipeline.process_batch(
            file_paths,
            output_dir="batch_outputs"
        )
        
        print(f"Processed {len(results)} documents")
        
        successful = [r for r in results if r.get('status') == 'success']
        failed = [r for r in results if r.get('status') == 'error']
        
        print(f"Successful: {len(successful)}")
        print(f"Failed: {len(failed)}")
        
        # Show summary for successful results
        for result in successful:
            summary = result.get('pipeline_summary', {})
            print(f"\n{Path(result['file_path']).name}:")
            print(f"  PHI Entities: {summary.get('detection_summary', {}).get('entities_found', 0)}")
            print(f"  Quality Score: {summary.get('quality_summary', {}).get('overall_score', 0):.2%}")
    
    except Exception as e:
        print(f"Error: {e}")
    
    finally:
        # Cleanup
        for file_path in file_paths:
            Path(file_path).unlink(missing_ok=True)

async def different_anonymization_strategies():
    """Example 3: Different anonymization strategies."""
    print("\n" + "=" * 60)
    print("Example 3: Different Anonymization Strategies")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = DeIdentificationPipeline()
    
    # Sample document with various PHI types
    sample_text = """
    Patient Record
    
    Name: Robert Johnson
    Phone: (555) 987-6543
    Email: robert.johnson@workplace.com
    SSN: 123-45-6789
    Date: 02/20/2024
    Hospital ID: HOSP001234
    
    Diagnosis: Hypertension
    Medication: Lisinopril 10mg daily
    """
    
    file_path = "strategies_example.txt"
    with open(file_path, 'w') as f:
        f.write(sample_text)
    
    strategies = [
        AnonymizationStrategy.REDACTION.value,
        AnonymizationStrategy.MASKING.value,
        AnonymizationStrategy.SURROGATE.value
    ]
    
    try:
        for strategy in strategies:
            print(f"\n--- Strategy: {strategy.upper()} ---")
            
            result = await pipeline.process_document(
                file_path,
                output_filename=f"strategy_{strategy}",
                anonymization_strategy=strategy
            )
            
            if result['status'] == 'success':
                # Get anonymized text
                processing_result = result['output_results']['processing_result']
                anonymization_result = processing_result.get('anonymization_result', {})
                anonymized_text = anonymization_result.get('anonymized_text', '')
                
                print("Anonymized Text:")
                print(anonymized_text[:200] + "..." if len(anonymized_text) > 200 else anonymized_text)
                
                # Show anonymization statistics
                stats = anonymization_result.get('statistics', {})
                print(f"Total Anonymizations: {stats.get('total_anonymizations', 0)}")
                print(f"Strategies Used: {list(stats.get('strategy_distribution', {}).keys())}")
    
    except Exception as e:
        print(f"Error: {e}")
    
    finally:
        Path(file_path).unlink(missing_ok=True)

def evaluation_example():
    """Example 4: Evaluation and metrics."""
    print("\n" + "=" * 60)
    print("Example 4: Evaluation and Metrics")
    print("=" * 60)
    
    # Initialize evaluation components
    evaluator = EvaluationMetrics()
    explainability = ExplainabilityAnalyzer()
    
    # Sample predicted and ground truth entities
    predicted_entities = [
        {'text': 'John Smith', 'start': 20, 'end': 30, 'entity_type': 'PATIENT_NAME', 'confidence': 0.9},
        {'text': '(555) 123-4567', 'start': 40, 'end': 53, 'entity_type': 'PHONE', 'confidence': 0.85},
        {'text': 'john.smith@email.com', 'start': 60, 'end': 80, 'entity_type': 'EMAIL', 'confidence': 0.95},
        {'text': 'Dr. Jane Johnson', 'start': 100, 'end': 115, 'entity_type': 'DOCTOR_NAME', 'confidence': 0.7}
    ]
    
    ground_truth_entities = [
        {'text': 'John Smith', 'start': 20, 'end': 30, 'entity_type': 'PATIENT_NAME'},
        {'text': '(555) 123-4567', 'start': 40, 'end': 53, 'entity_type': 'PHONE'},
        {'text': 'john.smith@email.com', 'start': 60, 'end': 80, 'entity_type': 'EMAIL'},
        {'text': 'Dr. Jane Johnson', 'start': 100, 'end': 115, 'entity_type': 'DOCTOR_NAME'},
        {'text': 'MRN123456', 'start': 120, 'end': 128, 'entity_type': 'HOSPITAL_ID'}  # Missed by prediction
    ]
    
    # Calculate detection metrics
    detection_metrics = evaluator.calculate_detection_metrics(
        predicted_entities, ground_truth_entities
    )
    
    print("Detection Metrics:")
    overall = detection_metrics['overall_metrics']
    print(f"  Precision: {overall['precision']:.3f}")
    print(f"  Recall: {overall['recall']:.3f}")
    print(f"  F1 Score: {overall['f1_score']:.3f}")
    print(f"  True Positives: {overall['true_positives']}")
    print(f"  False Positives: {overall['false_positives']}")
    print(f"  False Negatives: {overall['false_negatives']}")
    
    # Type-specific metrics
    print("\nType-Specific Metrics:")
    for entity_type, metrics in detection_metrics['type_specific_metrics'].items():
        print(f"  {entity_type}:")
        print(f"    Precision: {metrics['precision']:.3f}")
        print(f"    Recall: {metrics['recall']:.3f}")
        print(f"    F1 Score: {metrics['f1_score']:.3f}")
    
    # Generate explanations
    print("\nExplainability Examples:")
    
    for i, entity in enumerate(predicted_entities[:2]):  # Show first 2
        explanation = explainability.generate_detection_explanation(entity)
        print(f"\nEntity {i+1}: {entity['text']}")
        print(f"  Type: {entity['entity_type']}")
        print(f"  Confidence: {entity['confidence']:.2f}")
        print(f"  Reasoning: {'; '.join(explanation['reasoning'])}")
        if explanation['recommendations']:
            print(f"  Recommendations: {'; '.join(explanation['recommendations'])}")

async def pipeline_configuration_example():
    """Example 5: Pipeline configuration."""
    print("\n" + "=" * 60)
    print("Example 5: Pipeline Configuration")
    print("=" * 60)
    
    # Custom configuration
    custom_config = {
        'ocr_engine': 'tesseract',  # Use Tesseract instead of EasyOCR
        'ocr_languages': ['en'],
        'aggregation_config': {
            'confidence_threshold': 0.8  # Higher threshold
        },
        'anonymization_config': {
            'default_strategy': 'masking',
            'masking_char': '#',
            'entity_configs': {
                'PATIENT_NAME': {
                    'strategy': 'redaction',
                    'replacement': '[PATIENT]'
                },
                'PHONE': {
                    'strategy': 'masking',
                    'mask_pattern': '###-###-####'
                }
            }
        },
        'output_config': {
            'include_confidence_scores': True,
            'json_pretty_print': True,
            'generate_summary_report': True
        }
    }
    
    # Initialize pipeline with custom config
    pipeline = DeIdentificationPipeline(custom_config)
    
    # Get pipeline info
    info = pipeline.get_pipeline_info()
    print("Pipeline Configuration:")
    print(f"  Version: {info['pipeline_version']}")
    print(f"  OCR Engine: {info['components']['ocr_processor']['engine']}")
    print(f"  Supported Formats: {', '.join(info['components']['document_processor']['supported_formats'])}")
    print(f"  Anonymization Strategies: {', '.join(info['components']['anonymizer']['supported_strategies'])}")
    print(f"  Output Formats: {', '.join(info['components']['output_generator']['output_formats'])}")
    
    # Sample document
    sample_text = """
    Patient: Sarah Williams
    Contact: (555) 555-5555
    Email: sarah.w@email.com
    """
    
    file_path = "config_example.txt"
    with open(file_path, 'w') as f:
        f.write(sample_text)
    
    try:
        # Process with custom configuration
        result = await pipeline.process_document(
            file_path,
            output_filename="config_example"
        )
        
        if result['status'] == 'success':
            print("\nProcessing with Custom Configuration:")
            summary = result['pipeline_summary']
            print(f"  PHI Entities: {summary['detection_summary']['entities_found']}")
            print(f"  Quality Score: {summary['quality_summary']['overall_score']:.2%}")
            
            # Show anonymization strategy used
            anon_summary = summary['anonymization_summary']
            print(f"  Strategies Used: {', '.join(anon_summary['strategies_used'])}")
    
    except Exception as e:
        print(f"Error: {e}")
    
    finally:
        Path(file_path).unlink(missing_ok=True)

async def main():
    """Run all examples."""
    print("Healthcare Data De-Identification Engine - Usage Examples")
    print("=" * 60)
    
    # Run examples
    await basic_document_processing()
    await batch_processing_example()
    await different_anonymization_strategies()
    evaluation_example()
    await pipeline_configuration_example()
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
    
    print("\nNext Steps:")
    print("1. Replace sample file paths with your actual healthcare documents")
    print("2. Adjust configuration based on your specific requirements")
    print("3. Run the FastAPI service: python main.py")
    print("4. Launch the Streamlit interface: streamlit run app.py")
    print("5. Check the generated output files in the 'outputs' directory")

if __name__ == "__main__":
    asyncio.run(main())
