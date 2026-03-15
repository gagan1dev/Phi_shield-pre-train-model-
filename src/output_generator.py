"""
Output Generation Layer

Generates redacted documents and structured JSON reports containing PHI entities,
confidence scores, and processing metadata. Supports multiple output formats.
"""

import json
import logging
from typing import Dict, List, Optional, Union
from pathlib import Path
import pandas as pd
from datetime import datetime
import base64
import io
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors

logger = logging.getLogger(__name__)

class OutputGenerator:
    """Generates various output formats for de-identification results."""
    
    def __init__(self, output_config: Dict = None):
        """
        Initialize output generator.
        
        Args:
            output_config: Configuration for output formats and options
        """
        self.config = output_config or self._default_config()
        self.output_dir = Path(self.config.get('output_dir', 'outputs'))
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize report styles
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
    
    def _default_config(self) -> Dict:
        """Default configuration for output generation."""
        return {
            'output_dir': 'outputs',
            'include_confidence_scores': True,
            'include_explanations': True,
            'include_statistics': True,
            'json_pretty_print': True,
            'pdf_page_size': A4,
            'csv_delimiter': ',',
            'generate_summary_report': True
        }
    
    def _setup_custom_styles(self):
        """Setup custom styles for PDF generation."""
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=18,
            spaceAfter=30,
            textColor=colors.darkblue
        ))
        
        # PHI entity style
        self.styles.add(ParagraphStyle(
            name='PHIEntity',
            parent=self.styles['Normal'],
            fontSize=10,
            textColor=colors.red,
            backColor=colors.lightgrey
        ))
    
    def generate_complete_output(self, processing_result: Dict, 
                               output_filename: str = None) -> Dict:
        """
        Generate complete output package with all formats.
        
        Args:
            processing_result: Complete processing result from de-identification pipeline
            output_filename: Base filename for outputs (without extension)
            
        Returns:
            Dictionary containing paths to all generated files
        """
        if not output_filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"deidentification_{timestamp}"
        
        generated_files = {}
        
        try:
            # 1. JSON report
            json_file = self.generate_json_report(
                processing_result, f"{output_filename}.json"
            )
            generated_files['json_report'] = str(json_file)
            
            # 2. Redacted text file
            if 'anonymization_result' in processing_result:
                txt_file = self.generate_text_output(
                    processing_result, f"{output_filename}_redacted.txt"
                )
                generated_files['redacted_text'] = str(txt_file)
            
            # 3. PDF report
            pdf_file = self.generate_pdf_report(
                processing_result, f"{output_filename}_report.pdf"
            )
            generated_files['pdf_report'] = str(pdf_file)
            
            # 3a. Redacted PDF (The actual document)
            if 'phi_detection' in processing_result and processing_result.get('document_info', {}).get('file_type') == 'pdf':
                try:
                    redacted_pdf = self.generate_redacted_pdf(
                        processing_result, 
                        f"{output_filename}_redacted.pdf",
                        strategy=processing_result.get('anonymization_strategy')
                    )
                    generated_files['redacted_pdf'] = str(redacted_pdf)
                except Exception as e:
                    logger.error(f"Failed to generate redacted PDF: {e}")
            
            # 4. CSV summary
            csv_file = self.generate_csv_summary(
                processing_result, f"{output_filename}_summary.csv"
            )
            generated_files['csv_summary'] = str(csv_file)
            
            # 5. HTML report
            html_file = self.generate_html_report(
                processing_result, f"{output_filename}_report.html"
            )
            generated_files['html_report'] = str(html_file)
            
            # 6. Summary statistics
            if self.config.get('generate_summary_report'):
                summary = self._generate_processing_summary(processing_result)
                summary_file = self.output_dir / f"{output_filename}_summary.json"
                with open(summary_file, 'w', encoding='utf-8') as f:
                    json.dump(summary, f, indent=2, ensure_ascii=False)
                generated_files['summary'] = str(summary_file)
            
            logger.info(f"Generated complete output package: {output_filename}")
            
            return {
                'status': 'success',
                'output_filename': output_filename,
                'generated_files': generated_files,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error generating output package: {e}")
            return {
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def generate_json_report(self, processing_result: Dict, 
                           filename: str) -> Path:
        """
        Generate comprehensive JSON report.
        
        Args:
            processing_result: Processing result data
            filename: Output filename
            
        Returns:
            Path to generated JSON file
        """
        output_file = self.output_dir / filename
        
        # Build comprehensive report structure
        report = {
            'metadata': {
                'generated_at': datetime.now().isoformat(),
                'version': '1.0',
                'processing_pipeline': 'AI-Based Healthcare Data De-Identification Engine'
            },
            'document_info': processing_result.get('document_info', {}),
            'processing_steps': processing_result.get('processing_steps', {}),
            'phi_detection': processing_result.get('phi_detection', {}),
            'anonymization': processing_result.get('anonymization_result', {}),
            'quality_metrics': processing_result.get('quality_metrics', {}),
            'statistics': self._calculate_comprehensive_statistics(processing_result)
        }
        
        # Add explanations if enabled
        if self.config.get('include_explanations'):
            report['explanations'] = self._generate_explanations(processing_result)
        
        # Write JSON file
        with open(output_file, 'w', encoding='utf-8') as f:
            if self.config.get('json_pretty_print', True):
                json.dump(report, f, indent=2, ensure_ascii=False)
            else:
                json.dump(report, f, ensure_ascii=False)
        
        return output_file
    
    def generate_text_output(self, processing_result: Dict, 
                           filename: str) -> Path:
        """
        Generate redacted text output.
        
        Args:
            processing_result: Processing result containing anonymization
            filename: Output filename
            
        Returns:
            Path to generated text file
        """
        output_file = self.output_dir / filename
        
        anonymization_result = processing_result.get('anonymization_result', {})
        anonymized_text = anonymization_result.get('anonymized_text', '')
        
        # Add header information
        header_lines = [
            "=" * 80,
            "DE-IDENTIFIED HEALTHCARE DOCUMENT",
            "=" * 80,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Original Length: {len(anonymization_result.get('original_text', ''))} characters",
            f"PHI Entities Found: {len(anonymization_result.get('anonymizations', []))}",
            "=" * 80,
            ""
        ]
        
        # Combine header and anonymized text
        full_output = '\n'.join(header_lines) + anonymized_text
        
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(full_output)
        
        return output_file
    
    def generate_pdf_report(self, processing_result: Dict, 
                          filename: str) -> Path:
        """
        Generate comprehensive PDF report.
        
        Args:
            processing_result: Processing result data
            filename: Output filename
            
        Returns:
            Path to generated PDF file
        """
        output_file = self.output_dir / filename
        
        # Create PDF document
        doc = SimpleDocTemplate(
            str(output_file),
            pagesize=self.config.get('pdf_page_size', A4),
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=18
        )
        
        story = []
        
        # Title
        title = Paragraph("De-Identification Report", self.styles['CustomTitle'])
        story.append(title)
        story.append(Spacer(1, 12))
        
        # Document Information
        doc_info = processing_result.get('document_info', {})
        story.append(Paragraph("Document Information", self.styles['Heading2']))
        
        info_data = [
            ['Filename', doc_info.get('filename', 'N/A')],
            ['File Type', doc_info.get('file_type', 'N/A')],
            ['Processing Date', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            ['Text Length', str(doc_info.get('text_length', 'N/A'))]
        ]
        
        info_table = Table(info_data, colWidths=[2*inch, 3*inch])
        info_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(info_table)
        story.append(Spacer(1, 12))
        
        # PHI Detection Results
        phi_detection = processing_result.get('phi_detection', {})
        entities = phi_detection.get('entities', [])
        
        story.append(Paragraph("PHI Detection Results", self.styles['Heading2']))
        
        if entities:
            # Entity summary table
            entity_data = [['Type', 'Text', 'Confidence', 'Position']]
            
            for entity in entities[:20]:  # Limit to first 20 entities
                entity_data.append([
                    entity.get('entity_type', 'N/A'),
                    entity.get('text', 'N/A')[:30] + '...' if len(entity.get('text', '')) > 30 else entity.get('text', 'N/A'),
                    f"{entity.get('confidence', 0):.2f}",
                    f"{entity.get('start', 0)}-{entity.get('end', 0)}"
                ])
            
            entity_table = Table(entity_data, colWidths=[1.5*inch, 2.5*inch, 1*inch, 1*inch])
            entity_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                ('FONTSIZE', (0, 1), (-1, -1), 8)
            ]))
            
            story.append(entity_table)
            
            if len(entities) > 20:
                story.append(Paragraph(f"... and {len(entities) - 20} more entities", self.styles['Normal']))
        else:
            story.append(Paragraph("No PHI entities detected.", self.styles['Normal']))
        
        story.append(Spacer(1, 12))
        
        # Anonymization Summary
        anonymization = processing_result.get('anonymization_result', {})
        if anonymization:
            story.append(Paragraph("Anonymization Summary", self.styles['Heading2']))
            
            anon_stats = anonymization.get('statistics', {})
            stats_text = f"""
            Total Anonymizations: {anon_stats.get('total_anonymizations', 0)}
            Strategies Used: {', '.join(anon_stats.get('strategy_distribution', {}).keys())}
            Average Confidence: {anon_stats.get('average_confidence', 0):.2f}
            """
            
            story.append(Paragraph(stats_text, self.styles['Normal']))
        
        # Quality Metrics
        quality = processing_result.get('quality_metrics', {})
        if quality:
            story.append(Spacer(1, 12))
            story.append(Paragraph("Quality Metrics", self.styles['Heading2']))
            
            quality_text = f"""
            Detection Coverage: {quality.get('coverage_rate', 0):.2%}
            Text Similarity: {quality.get('text_similarity', 0):.2%}
            Format Preservation: {quality.get('format_preservation', 0):.2%}
            Overall Quality Score: {quality.get('quality_score', 0):.2%}
            """
            
            story.append(Paragraph(quality_text, self.styles['Normal']))
        
        # Build PDF
        doc.build(story)
        
        return output_file
    
    def generate_csv_summary(self, processing_result: Dict, 
                            filename: str) -> Path:
        """
        Generate CSV summary of PHI entities.
        
        Args:
            processing_result: Processing result data
            filename: Output filename
            
        Returns:
            Path to generated CSV file
        """
        output_file = self.output_dir / filename
        
        # Extract PHI entities
        phi_detection = processing_result.get('phi_detection', {})
        entities = phi_detection.get('entities', [])
        
        if not entities:
            # Create empty CSV with headers
            df = pd.DataFrame(columns=[
                'entity_type', 'text', 'start', 'end', 'confidence', 
                'source', 'detection_method'
            ])
        else:
            # Create DataFrame from entities
            data = []
            for entity in entities:
                data.append({
                    'entity_type': entity.get('entity_type', ''),
                    'text': entity.get('text', ''),
                    'start': entity.get('start', 0),
                    'end': entity.get('end', 0),
                    'confidence': entity.get('confidence', 0.0),
                    'source': entity.get('source', ''),
                    'detection_method': entity.get('detection_method', '')
                })
            
            df = pd.DataFrame(data)
        
        # Save to CSV
        df.to_csv(
            output_file, 
            index=False, 
            sep=self.config.get('csv_delimiter', ','),
            encoding='utf-8'
        )
        
        return output_file
    
    def generate_html_report(self, processing_result: Dict, 
                           filename: str) -> Path:
        """
        Generate HTML report with interactive features.
        
        Args:
            processing_result: Processing result data
            filename: Output filename
            
        Returns:
            Path to generated HTML file
        """
        output_file = self.output_dir / filename
        
        # HTML template
        html_template = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>De-Identification Report</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                .header { background-color: #f0f0f0; padding: 20px; border-radius: 5px; }
                .section { margin: 20px 0; }
                .entity-table { border-collapse: collapse; width: 100%; }
                .entity-table th, .entity-table td { border: 1px solid #ddd; padding: 8px; text-align: left; }
                .entity-table th { background-color: #f2f2f2; }
                .high-confidence { color: green; font-weight: bold; }
                .medium-confidence { color: orange; }
                .low-confidence { color: red; }
                .phi-text { background-color: #ffe6e6; padding: 2px 4px; border-radius: 3px; }
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Healthcare Data De-Identification Report</h1>
                <p>Generated: {timestamp}</p>
            </div>
            
            <div class="section">
                <h2>Document Information</h2>
                <p><strong>Filename:</strong> {filename}</p>
                <p><strong>File Type:</strong> {file_type}</p>
                <p><strong>Text Length:</strong> {text_length} characters</p>
            </div>
            
            <div class="section">
                <h2>PHI Detection Results</h2>
                <p><strong>Total Entities Found:</strong> {total_entities}</p>
                
                {entity_table}
            </div>
            
            <div class="section">
                <h2>Anonymization Summary</h2>
                {anonymization_summary}
            </div>
            
            <div class="section">
                <h2>Quality Metrics</h2>
                {quality_metrics}
            </div>
        </body>
        </html>
        """
        
        # Extract data
        doc_info = processing_result.get('document_info', {})
        phi_detection = processing_result.get('phi_detection', {})
        entities = phi_detection.get('entities', [])
        anonymization = processing_result.get('anonymization_result', {})
        quality = processing_result.get('quality_metrics', {})
        
        # Generate entity table
        entity_table_html = ""
        if entities:
            entity_table_html = '<table class="entity-table"><tr><th>Type</th><th>Text</th><th>Confidence</th><th>Position</th><th>Source</th></tr>'
            
            for entity in entities:
                confidence_class = ""
                confidence = entity.get('confidence', 0)
                if confidence >= 0.8:
                    confidence_class = "high-confidence"
                elif confidence >= 0.6:
                    confidence_class = "medium-confidence"
                else:
                    confidence_class = "low-confidence"
                
                entity_table_html += f"""
                <tr>
                    <td>{entity.get('entity_type', '')}</td>
                    <td class="phi-text">{entity.get('text', '')}</td>
                    <td class="{confidence_class}">{confidence:.2f}</td>
                    <td>{entity.get('start', 0)}-{entity.get('end', 0)}</td>
                    <td>{entity.get('source', '')}</td>
                </tr>
                """
            
            entity_table_html += '</table>'
        else:
            entity_table_html = '<p>No PHI entities detected.</p>'
        
        # Generate anonymization summary
        anon_stats = anonymization.get('statistics', {})
        anonymization_summary = f"""
        <p><strong>Total Anonymizations:</strong> {anon_stats.get('total_anonymizations', 0)}</p>
        <p><strong>Strategies Used:</strong> {', '.join(anon_stats.get('strategy_distribution', {}).keys())}</p>
        <p><strong>Average Confidence:</strong> {anon_stats.get('average_confidence', 0):.2f}</p>
        """
        
        # Generate quality metrics
        quality_metrics = f"""
        <p><strong>Detection Coverage:</strong> {quality.get('coverage_rate', 0):.2%}</p>
        <p><strong>Text Similarity:</strong> {quality.get('text_similarity', 0):.2%}</p>
        <p><strong>Format Preservation:</strong> {quality.get('format_preservation', 0):.2%}</p>
        <p><strong>Overall Quality Score:</strong> {quality.get('quality_score', 0):.2%}</p>
        """
        
        # Fill template
        html_content = html_template.format(
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            filename=doc_info.get('filename', 'N/A'),
            file_type=doc_info.get('file_type', 'N/A'),
            text_length=doc_info.get('text_length', 0),
            total_entities=len(entities),
            entity_table=entity_table_html,
            anonymization_summary=anonymization_summary,
            quality_metrics=quality_metrics
        )
        
        # Write HTML file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return output_file
    
    def generate_redacted_pdf(self, processing_result: Dict, 
                             filename: str,
                             strategy: str = 'redaction') -> Path:
        """
        Produce a physically redacted PDF document using PyMuPDF.
        
        Args:
            processing_result: Complete result containing PHI entities and source file path
            filename: Output filename
            strategy: 'redaction' (black) or 'blur' (grey)
            
        Returns:
            Path to the redacted PDF
        """
        import fitz
        
        doc_info = processing_result.get('document_info', {})
        original_path = processing_result.get('file_path')
        if not original_path or not Path(original_path).exists():
            # Try to get from metadata if not in root
            original_path = doc_info.get('file_path')
            
        if not original_path or not Path(original_path).exists():
            raise FileNotFoundError("Original PDF path not found for physical redaction")
            
        output_file = self.output_dir / filename
        entities = processing_result.get('phi_detection', {}).get('entities', [])
        
        # Open source document
        doc = fitz.open(original_path)
        
        # Color strategy
        # Black for redaction, Grey/Silver for 'blur' simulation
        fill_color = (0, 0, 0) if strategy != 'blur' else (0.75, 0.75, 0.75)
        
        for page in doc:
            for entity in entities:
                # We search for the exact text found by the detector
                # Note: This is a simple phrase search. In advanced pipelines,
                # we would use coordinate mapping from the ingestion layer.
                text_to_redact = entity['text']
                
                # Apply search with case sensitivity if possible to avoid over-redaction
                search_areas = page.search_for(text_to_redact)
                
                for area in search_areas:
                    # In a production environment, we'd verify if this area
                    # matches the detected context to avoid false hits
                    page.add_redact_annot(area, fill=fill_color)
            
            # Commit redactions for this page
            page.apply_redactions()
            
        # Clean up and save
        doc.save(str(output_file))
        doc.close()
        
        logger.info(f"Physically redacted PDF saved to {output_file}")
        return output_file

    def _calculate_comprehensive_statistics(self, processing_result: Dict) -> Dict:
        """Calculate comprehensive statistics for the processing result."""
        stats = {
            'processing_summary': {},
            'phi_detection_stats': {},
            'anonymization_stats': {},
            'quality_stats': {}
        }
        
        # Processing summary
        processing_steps = processing_result.get('processing_steps', {})
        stats['processing_summary'] = {
            'total_processing_time': processing_steps.get('total_time', 0),
            'steps_completed': len(processing_steps.get('completed_steps', [])),
            'errors': len(processing_steps.get('errors', []))
        }
        
        # PHI detection stats
        phi_detection = processing_result.get('phi_detection', {})
        entities = phi_detection.get('entities', [])
        
        if entities:
            entity_types = [e.get('entity_type', '') for e in entities]
            confidences = [e.get('confidence', 0) for e in entities]
            
            stats['phi_detection_stats'] = {
                'total_entities': len(entities),
                'unique_entity_types': len(set(entity_types)),
                'entity_type_distribution': {t: entity_types.count(t) for t in set(entity_types)},
                'average_confidence': sum(confidences) / len(confidences) if confidences else 0,
                'confidence_distribution': {
                    'high': len([c for c in confidences if c >= 0.8]),
                    'medium': len([c for c in confidences if 0.6 <= c < 0.8]),
                    'low': len([c for c in confidences if c < 0.6])
                }
            }
        
        # Anonymization stats
        anonymization = processing_result.get('anonymization_result', {})
        anon_stats = anonymization.get('statistics', {})
        stats['anonymization_stats'] = anon_stats
        
        # Quality stats
        quality = processing_result.get('quality_metrics', {})
        stats['quality_stats'] = quality
        
        return stats
    
    def _generate_explanations(self, processing_result: Dict) -> Dict:
        """Generate explanations for the processing results."""
        explanations = {
            'detection_explanations': [],
            'anonymization_explanations': [],
            'quality_explanations': []
        }
        
        # Detection explanations
        phi_detection = processing_result.get('phi_detection', {})
        entities = phi_detection.get('entities', [])
        
        for entity in entities:
            explanation = {
                'entity': entity.get('text', ''),
                'entity_type': entity.get('entity_type', ''),
                'confidence': entity.get('confidence', 0),
                'detection_method': entity.get('detection_method', ''),
                'source': entity.get('source', ''),
                'reasoning': self._generate_entity_reasoning(entity)
            }
            explanations['detection_explanations'].append(explanation)
        
        # Anonymization explanations
        anonymization = processing_result.get('anonymization_result', {})
        anonymizations = anonymization.get('anonymizations', [])
        
        for anon in anonymizations:
            explanation = {
                'original_text': anon.get('original_text', ''),
                'replacement': anon.get('replacement', ''),
                'strategy': anon.get('strategy', ''),
                'entity_type': anon.get('entity_type', ''),
                'reasoning': self._generate_anonymization_reasoning(anon)
            }
            explanations['anonymization_explanations'].append(explanation)
        
        return explanations
    
    def _generate_entity_reasoning(self, entity: Dict) -> str:
        """Generate reasoning for entity detection."""
        entity_type = entity.get('entity_type', '')
        confidence = entity.get('confidence', 0)
        method = entity.get('detection_method', '')
        
        reasoning_parts = []
        
        # Method-based reasoning
        if method == 'transformer':
            reasoning_parts.append("Detected by transformer-based NER model")
        elif method == 'spacy':
            reasoning_parts.append("Detected by spaCy NER model")
        elif method == 'regex':
            reasoning_parts.append("Detected by regex pattern matching")
        elif method == 'hybrid':
            reasoning_parts.append("Detected by multiple methods (aggregated)")
        
        # Confidence-based reasoning
        if confidence >= 0.8:
            reasoning_parts.append("High confidence based on strong contextual evidence")
        elif confidence >= 0.6:
            reasoning_parts.append("Medium confidence with supporting context")
        else:
            reasoning_parts.append("Lower confidence, may require manual review")
        
        # Entity-type specific reasoning
        type_reasoning = {
            'PATIENT_NAME': "Identified as personal name in medical context",
            'PHONE': "Matches phone number pattern",
            'EMAIL': "Matches email address format",
            'ADDRESS': "Contains address-like elements",
            'DATE': "Matches date format",
            'HOSPITAL_ID': "Matches medical ID pattern"
        }
        
        if entity_type in type_reasoning:
            reasoning_parts.append(type_reasoning[entity_type])
        
        return "; ".join(reasoning_parts)
    
    def _generate_anonymization_reasoning(self, anonymization: Dict) -> str:
        """Generate reasoning for anonymization choice."""
        strategy = anonymization.get('strategy', '')
        entity_type = anonymization.get('entity_type', '')
        
        reasoning_parts = []
        
        # Strategy-based reasoning
        strategy_reasoning = {
            'redaction': "Complete removal of sensitive information",
            'masking': "Partial preservation of format while hiding sensitive data",
            'surrogate': "Replacement with realistic but synthetic data",
            'generalization': "Replacement with broader category"
        }
        
        if strategy in strategy_reasoning:
            reasoning_parts.append(strategy_reasoning[strategy])
        
        # Entity-type specific reasoning
        if entity_type == 'PHONE':
            reasoning_parts.append("Phone number masked to preserve format")
        elif entity_type == 'EMAIL':
            reasoning_parts.append("Email replaced with synthetic address")
        elif entity_type == 'NAME':
            reasoning_parts.append("Name completely redacted for privacy")
        elif entity_type == 'DATE':
            reasoning_parts.append("Date generalized to remove temporal information")
        
        return "; ".join(reasoning_parts)
    
    def _generate_processing_summary(self, processing_result: Dict) -> Dict:
        """Generate high-level processing summary."""
        return {
            'summary': {
                'document_processed': True,
                'phi_detected': len(processing_result.get('phi_detection', {}).get('entities', [])) > 0,
                'anonymization_applied': 'anonymization_result' in processing_result,
                'quality_acceptable': processing_result.get('quality_metrics', {}).get('quality_score', 0) >= 0.7
            },
            'recommendations': self._generate_recommendations(processing_result)
        }
    
    def _generate_recommendations(self, processing_result: Dict) -> List[str]:
        """Generate recommendations based on processing results."""
        recommendations = []
        
        # Quality-based recommendations
        quality_score = processing_result.get('quality_metrics', {}).get('quality_score', 0)
        if quality_score < 0.7:
            recommendations.append("Consider manual review due to lower quality score")
        
        # Entity-based recommendations
        entities = processing_result.get('phi_detection', {}).get('entities', [])
        low_confidence_entities = [e for e in entities if e.get('confidence', 0) < 0.6]
        
        if len(low_confidence_entities) > len(entities) * 0.3:
            recommendations.append("High number of low-confidence detections detected")
        
        # Anonymization-based recommendations
        anonymizations = processing_result.get('anonymization_result', {}).get('anonymizations', [])
        if not anonymizations and entities:
            recommendations.append("PHI detected but no anonymization applied")
        
        if not recommendations:
            recommendations.append("Processing completed successfully with good quality")
        
        return recommendations
