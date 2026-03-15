import streamlit as st
import pandas as pd
import json
import time
from pathlib import Path

st.set_page_config(
    page_title="Medical PHI De-identification",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🏥 Medical PHI De-identification Test")

# Simple file upload
uploaded_file = st.file_uploader(
    "Upload medical document",
    type=['txt', 'pdf'],
    help="Upload a healthcare document for PHI detection and anonymization"
)

if uploaded_file:
    st.success(f"File uploaded: {uploaded_file.name}")
    
    # Show file content
    if uploaded_file.type == "text/plain":
        content = uploaded_file.read().decode("utf-8")
        st.subheader("Original Text:")
        st.text_area("Content:", content, height=200)
        
        # Simple mock processing
        with st.spinner("Processing document..."):
            time.sleep(2)
            
        st.success("✅ Document processed successfully!")
        
        # Mock anonymized text
        anonymized = content.replace("John Smith", "[NAME]")
        anonymized = anonymized.replace("(555) 123-4567", "[PHONE]")
        anonymized = anonymized.replace("john.smith@email.com", "[EMAIL]")
        
        st.subheader("Anonymized Text:")
        st.text_area("Anonymized Content:", anonymized, height=200)
        
        # Show detected entities
        entities = [
            {"text": "John Smith", "type": "NAME", "confidence": 0.95},
            {"text": "(555) 123-4567", "type": "PHONE", "confidence": 0.98},
            {"text": "john.smith@email.com", "type": "EMAIL", "confidence": 0.92}
        ]
        
        st.subheader("Detected PHI Entities:")
        df = pd.DataFrame(entities)
        st.dataframe(df, use_container_width=True)

else:
    st.info("Please upload a medical document to begin processing.")

st.sidebar.markdown("---")
st.sidebar.info("Test version - Basic functionality check")
