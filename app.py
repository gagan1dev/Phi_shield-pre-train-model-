"""
Streamlit Web Interface for Healthcare Data De-Identification Engine

User-friendly web interface for document processing, visualization,
and results exploration.
"""

import streamlit as st
import pandas as pd
import json
import time
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
import asyncio
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import base64
import io

from src.deidentification_pipeline import DeIdentificationPipeline
from src.anonymizer import AnonymizationStrategy
from config import settings

# Page configuration
st.set_page_config(
    page_title="Healthcare Data De-Identification",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.25rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.25rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 0.25rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize pipeline
@st.cache_resource
def get_pipeline():
    """Initialize and cache the de-identification pipeline."""
    return DeIdentificationPipeline()

pipeline = get_pipeline()

# Helper functions
def display_file_upload():
    """Display file upload interface."""
    st.subheader("📁 Upload Document")
    
    supported_formats = ['.pdf', '.txt', '.png', '.jpg', '.jpeg', '.tiff', '.bmp']
    
    uploaded_file = st.file_uploader(
        "Choose a healthcare document",
        type=[fmt.lstrip('.') for fmt in supported_formats],
        help=f"Supported formats: {', '.join(supported_formats)}"
    )
    
    if uploaded_file:
        # Display file info
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Filename", uploaded_file.name)
        
        with col2:
            st.metric("Size", f"{uploaded_file.size / 1024:.1f} KB")
        
        with col3:
            file_type = Path(uploaded_file.name).suffix.upper()
            st.metric("Type", file_type)
        
        # Preview if possible
        if uploaded_file.type.startswith('image/'):
            st.image(uploaded_file, caption="Document Preview", width=400)
        elif uploaded_file.type == 'text/plain':
            try:
                text = uploaded_file.read().decode('utf-8')[:500]
                st.text_area("Text Preview", text, height=200)
            except:
                st.warning("Cannot preview text file")
        
        return uploaded_file
    
    return None

def display_processing_options():
    """Display processing configuration options."""
    st.subheader("⚙️ Processing Options")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Anonymization strategy
        strategies = [strategy.value for strategy in AnonymizationStrategy]
        selected_strategy = st.selectbox(
            "Anonymization Strategy",
            strategies,
            index=0,
            help="Choose how PHI should be anonymized"
        )
        
        # OCR engine selection
        ocr_engine = st.selectbox(
            "OCR Engine",
            ["easyocr", "tesseract"],
            index=0,
            help="Choose OCR engine for scanned documents"
        )
    
    with col2:
        # Confidence threshold
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.05,
            help="Minimum confidence for PHI detection"
        )
        
        # Include quality metrics
        include_quality = st.checkbox(
            "Include Quality Metrics",
            value=True,
            help="Generate quality evaluation metrics"
        )
    
    return {
        'anonymization_strategy': selected_strategy,
        'ocr_engine': ocr_engine,
        'confidence_threshold': confidence_threshold,
        'include_quality': include_quality
    }

def process_document(uploaded_file, options):
    """Process uploaded document."""
    # Create temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as temp_file:
        shutil.copyfileobj(uploaded_file, temp_file)
        temp_file_path = temp_file.name
    
    try:
        # Update pipeline configuration
        pipeline_config = {
            'ocr_engine': options['ocr_engine'],
            'aggregation_config': {
                'confidence_threshold': options['confidence_threshold']
            }
        }
        
        # Handle tesseract path issue
        if options['ocr_engine'] == 'tesseract':
            try:
                import pytesseract
                # Test if tesseract is available
                pytesseract.get_tesseract_version()
            except Exception as e:
                st.warning(f"Tesseract not available: {e}. Using EasyOCR instead.")
                pipeline_config['ocr_engine'] = 'easyocr'
        
        pipeline.update_config(pipeline_config)
        
        # Process document
        with st.spinner("Processing document... This may take a few minutes."):
            start_time = time.time()
            
            # Create async event loop if needed
            try:
                import asyncio
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            
            result = loop.run_until_complete(pipeline.process_document(
                temp_file_path,
                output_filename=Path(uploaded_file.name).stem,
                anonymization_strategy=options['anonymization_strategy']
            ))
            processing_time = time.time() - start_time
        
        return result, processing_time
        
    except Exception as e:
        st.error(f"Processing failed: {str(e)}")
        return None, 0
    finally:
        # Cleanup
        Path(temp_file_path).unlink(missing_ok=True)

def display_results(result, processing_time):
    """Display processing results."""
    if result['status'] != 'success':
        st.error(f"Processing failed: {result.get('error', 'Unknown error')}")
        return
    
    st.success("✅ Document processed successfully!")
    
    # Processing summary
    st.subheader("📊 Processing Summary")
    
    summary = result['pipeline_summary']
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Processing Time",
            f"{result['processing_time']:.2f}s"
        )
    
    with col2:
        st.metric(
            "PHI Entities Found",
            summary['detection_summary']['entities_found']
        )
    
    with col3:
        st.metric(
            "Entities Anonymized",
            summary['anonymization_summary']['entities_anonymized']
        )
    
    with col4:
        quality_score = summary['quality_summary']['overall_score']
        st.metric(
            "Quality Score",
            f"{quality_score:.2%}",
            delta=f"{quality_score - 0.7:+.1%}" if quality_score >= 0.7 else "⚠️"
        )
    
    # Detailed results tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📋 PHI Detection", "🔒 Anonymization", "📈 Analytics", 
        "📄 Document View", "💾 Downloads"
    ])
    
    with tab1:
        display_phi_detection_results(result)
    
    with tab2:
        display_anonymization_results(result)
    
    with tab3:
        display_analytics(result)
    
    with tab4:
        display_document_view(result)
    
    with tab5:
        display_downloads(result)

def display_phi_detection_results(result):
    """Display PHI detection results."""
    phi_detection = result['output_results'].get('processing_result', {}).get('phi_detection', {})
    entities = phi_detection.get('entities', [])
    
    if not entities:
        st.info("No PHI entities detected.")
        return
    
    st.subheader(f"🔍 Found {len(entities)} PHI Entities")
    
    # Entity type distribution
    entity_types = [e['entity_type'] for e in entities]
    type_counts = pd.Series(entity_types).value_counts()
    
    fig = px.bar(
        x=type_counts.index,
        y=type_counts.values,
        title="PHI Entity Types Distribution",
        labels={'x': 'Entity Type', 'y': 'Count'}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Entity details table
    df = pd.DataFrame(entities)
    
    # Format for display
    display_df = df[['entity_type', 'text', 'confidence', 'source', 'detection_method']].copy()
    display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.2%}")
    display_df.columns = ['Type', 'Text', 'Confidence', 'Source', 'Method']
    
    st.dataframe(display_df, use_container_width=True)
    
    # Confidence distribution
    confidences = [e['confidence'] for e in entities]
    fig_hist = px.histogram(
        x=confidences,
        nbins=20,
        title="Confidence Score Distribution",
        labels={'x': 'Confidence Score', 'y': 'Count'}
    )
    st.plotly_chart(fig_hist, use_container_width=True)

def display_anonymization_results(result):
    """Display anonymization results."""
    st.subheader("🔒 Anonymization Results")
    
    # Get processing result with better error handling
    processing_result = result.get('output_results', {}).get('processing_result', {})
    anonymization = processing_result.get('anonymization_result', {})
    
    if not anonymization:
        st.info("No anonymization applied.")
        return
    
    anonymizations = anonymization.get('anonymizations', [])
    stats = anonymization.get('statistics', {})
    
    # Show anonymized text preview
    anonymized_text = processing_result.get('anonymized_text', '')
    if anonymized_text:
        st.subheader("📄 Anonymized Document Preview")
        st.text_area("Anonymized Text:", anonymized_text, height=200)
    
    # Statistics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Anonymizations", stats.get('total_anonymizations', 0))
    
    with col2:
        st.metric("Average Confidence", f"{stats.get('average_confidence', 0):.2%}")
    
    with col3:
        st.metric("Surrogates Generated", stats.get('surrogates_generated', 0))
    
    # Strategy distribution
    strategy_dist = stats.get('strategy_distribution', {})
    if strategy_dist:
        fig = px.pie(
            values=list(strategy_dist.values()),
            names=list(strategy_dist.keys()),
            title="Anonymization Strategies Used"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Anonymization details
    if anonymizations:
        df = pd.DataFrame(anonymizations)
        if not df.empty:
            display_df = df[['original_text', 'replacement', 'entity_type', 'strategy', 'confidence']].copy()
            display_df['confidence'] = display_df['confidence'].apply(lambda x: f"{x:.2%}")
            display_df.columns = ['Original', 'Replacement', 'Type', 'Strategy', 'Confidence']
            
            st.dataframe(display_df, use_container_width=True)

def display_analytics(result):
    """Display analytics and insights."""
    st.subheader("📈 Processing Analytics")
    
    summary = result['pipeline_summary']
    
    # Quality metrics
    quality_summary = summary['quality_summary']
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Coverage Rate", f"{quality_summary['coverage_rate']:.2%}")
    
    with col2:
        st.metric("Format Preservation", f"{quality_summary['format_preservation']:.2%}")
    
    with col3:
        st.metric("Overall Quality", f"{quality_summary['overall_score']:.2%}")
    
    with col4:
        detection_conf = summary['detection_summary']['average_confidence']
        st.metric("Avg Detection Confidence", f"{detection_conf:.2%}")
    
    # Quality gauge chart
    quality_score = quality_summary['overall_score']
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = quality_score * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Overall Quality Score"},
        delta = {'reference': 70},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 50], 'color': "lightgray"},
                {'range': [50, 80], 'color': "gray"},
                {'range': [80, 100], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Processing insights
    st.subheader("💡 Processing Insights")
    
    insights = []
    
    if quality_score >= 0.8:
        insights.append("✅ High-quality processing with excellent PHI coverage")
    elif quality_score >= 0.6:
        insights.append("⚠️ Good quality processing, consider manual review for critical documents")
    else:
        insights.append("❌ Lower quality detected, manual review recommended")
    
    if summary['detection_summary']['entities_found'] > 20:
        insights.append("📊 High PHI density detected - ensure compliance requirements")
    
    if summary['anonymization_summary']['entities_anonymized'] == 0:
        insights.append("🔓 No anonymization applied - verify if this is intended")
    
    for insight in insights:
        st.info(insight)

def display_document_view(result):
    """Display document comparison view."""
    st.subheader("📄 Document Comparison")
    
    processing_result = result['output_results'].get('processing_result', {})
    
    # Original vs Anonymized text
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Original Text**")
        original_text = processing_result.get('document_info', {}).get('text_length', 'N/A')
        if isinstance(original_text, int):
            st.info(f"Document contains {original_text} characters")
        else:
            st.text_area("Original", original_text[:1000] + "..." if len(str(original_text)) > 1000 else str(original_text), height=300)
    
    with col2:
        st.write("**Anonymized Text**")
        anonymization_result = processing_result.get('anonymization_result', {})
        anonymized_text = anonymization_result.get('anonymized_text', '')
        
        if anonymized_text:
            # Highlight PHI replacements
            highlighted_text = anonymized_text
            for entity in processing_result.get('phi_detection', {}).get('entities', []):
                replacement = f"[{entity['entity_type']}]"
                if replacement in highlighted_text:
                    highlighted_text = highlighted_text.replace(
                        replacement, 
                        f"**{replacement}**"
                    )
            
            st.markdown(highlighted_text[:1000] + "..." if len(highlighted_text) > 1000 else highlighted_text)
        else:
            st.info("No anonymized text available")

def display_downloads(result):
    """Display download options."""
    st.subheader("💾 Download Results")
    
    generated_files = result['output_results'].get('generated_files', {})
    
    if not generated_files:
        st.info("No files available for download.")
        return
    
    # File information
    file_info = []
    for file_type, file_path in generated_files.items():
        path = Path(file_path)
        if path.exists():
            file_info.append({
                'Type': file_type.replace('_', ' ').title(),
                'Filename': path.name,
                'Size': f"{path.stat().st_size / 1024:.1f} KB",
                'Path': str(path)
            })
    
    if file_info:
        df = pd.DataFrame(file_info)
        st.dataframe(df[['Type', 'Filename', 'Size']], use_container_width=True)
        
        # Download buttons
        st.write("**Download Files:**")
        
        for file_data in file_info:
            file_path = Path(file_data['Path'])
            if file_path.exists():
                with open(file_path, 'rb') as f:
                    file_bytes = f.read()
                
                st.download_button(
                    label=f"📥 {file_data['Type']}",
                    data=file_bytes,
                    file_name=file_path.name,
                    mime=get_mime_type(file_path.suffix)
                )

def get_mime_type(file_extension):
    """Get MIME type for file extension."""
    mime_types = {
        '.pdf': 'application/pdf',
        '.json': 'application/json',
        '.csv': 'text/csv',
        '.html': 'text/html',
        '.txt': 'text/plain'
    }
    return mime_types.get(file_extension.lower(), 'application/octet-stream')

def main():
    """Main application function."""
    # Header
    st.markdown('<h1 class="main-header">🏥 Healthcare Data De-Identification</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Configuration")
        
        # Pipeline info
        with st.expander("Pipeline Information"):
            info = pipeline.get_pipeline_info()
            st.json({
                'Version': info['pipeline_version'],
                'Components': len(info['components']),
                'Capabilities': len(info['capabilities'])
            })
        
        # Supported formats
        with st.expander("Supported Formats"):
            formats = info['components']['document_processor']['supported_formats']
            st.write(", ".join(formats))
        
        # Entity types
        with st.expander("PHI Entity Types"):
            entity_types = settings.PHI_ENTITY_TYPES
            st.write(", ".join(entity_types))
    
    # Main content area
    tab_upload, tab_batch, tab_history = st.tabs(["📤 Single Document", "📁 Batch Processing", "📜 Processing History"])
    
    with tab_upload:
        # File upload
        uploaded_file = display_file_upload()
        
        if uploaded_file:
            st.markdown("---")
            
            # Processing options
            options = display_processing_options()
            
            # Process button
            if st.button("🚀 Process Document", type="primary"):
                with st.spinner("Initializing pipeline..."):
                    result, processing_time = process_document(uploaded_file, options)
                
                if result:
                    display_results(result, processing_time)
    
    with tab_batch:
        st.subheader("📁 Batch Processing")
        st.info("Batch processing feature coming soon! This will allow processing multiple documents simultaneously.")
        
        # Placeholder for batch processing
        uploaded_files = st.file_uploader(
            "Choose multiple documents",
            accept_multiple_files=True,
            help="Select multiple healthcare documents for batch processing"
        )
        
        if uploaded_files:
            st.write(f"Selected {len(uploaded_files)} files")
            
            # Display file list
            file_info = []
            for file in uploaded_files:
                file_info.append({
                    'Filename': file.name,
                    'Size': f"{file.size / 1024:.1f} KB",
                    'Type': Path(file.name).suffix.upper()
                })
            
            df = pd.DataFrame(file_info)
            st.dataframe(df, use_container_width=True)
            
            if st.button("🚀 Process Batch", type="primary"):
                st.info("Batch processing will be implemented in the next version!")
    
    with tab_history:
        st.subheader("📜 Processing History")
        st.info("Processing history feature coming soon! This will show past processing results and analytics.")
        
        # Placeholder for history
        st.write("No processing history available yet.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>AI-Based Healthcare Data De-Identification Engine v1.0.0</p>
    <p>Built with ❤️ for healthcare data privacy and security</p>
</div>
""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
