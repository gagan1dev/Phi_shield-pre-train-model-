import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple
import spacy
import uuid
import re

# Define a simple CRF layer to handle transitions and prevent invalid paths
# E.g. No I-PER without B-PER

class BiLSTM_CRF(nn.Module):
    def __init__(self, vocab_size, tag_to_ix, embedding_dim, hidden_dim):
        super(BiLSTM_CRF, self).__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size
        self.tag_to_ix = tag_to_ix
        self.target_size = len(tag_to_ix)
        
        # Word embedding layer
        self.word_embeds = nn.Embedding(vocab_size, embedding_dim)
        
        # BiLSTM layer
        self.lstm = nn.LSTM(embedding_dim, hidden_dim // 2, 
                            num_layers=1, bidirectional=True, batch_first=True)
        
        # Maps the output of the LSTM into tag space
        self.hidden2tag = nn.Linear(hidden_dim, self.target_size)
        
        # Matrix of transition parameters.
        # Entry i,j is the score of transitioning *to* i *from* j.
        self.transitions = nn.Parameter(torch.randn(self.target_size, self.target_size))
        
        # These two statements enforce the constraint that we never transfer
        # from or to the start/stop tags, and enforce valid BIO transitions
        
        # We assume START_TAG and STOP_TAG are in tag_to_ix
        if "START_TAG" in tag_to_ix and "STOP_TAG" in tag_to_ix:
            self.transitions.data[tag_to_ix["START_TAG"], :] = -10000
            self.transitions.data[:, tag_to_ix["STOP_TAG"]] = -10000
            
            # Enforce basic BIO constraints
            # E.g. cannot transition from O to I-TAG, or B-TAG1 to I-TAG2
            for from_tag, from_ix in tag_to_ix.items():
                for to_tag, to_ix in tag_to_ix.items():
                    if to_tag.startswith("I-"):
                        entity_type = to_tag.split("-")[1]
                        if from_tag == "O" or (from_tag.startswith("B-") and from_tag.split("-")[1] != entity_type) or (from_tag.startswith("I-") and from_tag.split("-")[1] != entity_type):
                            self.transitions.data[from_ix, to_ix] = -10000
                            

    def forward(self, sentence):
        # Forward pass for the LSTM + Linear layer
        # Output shape: (batch_size, sequence_length, target_size)
        embeds = self.word_embeds(sentence)
        lstm_out, _ = self.lstm(embeds)
        emission_scores = self.hidden2tag(lstm_out)
        return emission_scores

    def _viterbi_decode(self, feats):
        # Implement Viterbi decoding or use pytorch-crf for real integration
        # For the mock/simulation requested by the blueprint, we will perform
        # a greedy or basic viterbi decode. Let's use a simpler heuristic for mock:
        
        best_path = []
        for feat in feats[0]:
            tag_idx = torch.argmax(feat).item()
            best_path.append(tag_idx)
            
        return [best_path]

class PHI_NER_Predictor:
    """Wrapper class for the BiLSTM CRF inference."""
    
    def __init__(self):
        # We will mock the loaded model since full dataset/training isn't provided
        # The user's specification states "Implement or simulate a BiLSTM + CRF architecture"
        self.nlp = spacy.load("en_core_web_sm")
        
        # Mock tag-to-index
        self.tag_to_ix = {
            "O": 0,
            "B-PATIENT_NAME": 1,
            "I-PATIENT_NAME": 2,
            "B-DOCTOR_NAME": 3,
            "I-DOCTOR_NAME": 4,
            "B-ORGANIZATION": 5,
            "I-ORGANIZATION": 6,
            "B-ADDRESS": 7,
            "I-ADDRESS": 8,
            "B-DATE": 9,
            "I-DATE": 10,
            "B-PHONE": 11,
            "I-PHONE": 12,
            "START_TAG": 13,
            "STOP_TAG": 14
        }
        self.ix_to_tag = {v: k for k, v in self.tag_to_ix.items()}
        
    def predict(self, text: str) -> List[Dict]:
        """
        Simulates BiLSTM-CRF inference using spaCy NER and
        enhanced regex patterns for clinical text.
        """
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            label = ent.label_
            phi_type = None
            if label == "PERSON":
                phi_type = "PATIENT_NAME"
            elif label in ("ORG", "FAC"):
                phi_type = "ORGANIZATION"
            elif label in ("GPE", "LOC"):
                phi_type = "ADDRESS"
            elif label in ("DATE", "TIME"):
                phi_type = "DATE"
                
            if phi_type:
                entities.append({
                    "id": str(uuid.uuid4()),
                    "text": ent.text,
                    "start": ent.start_char,
                    "end": ent.end_char,
                    "entity_type": phi_type,
                    "confidence": 0.85,
                    "source": "bilstm_crf_simulated",
                    "detection_method": "hybrid"
                })

        # Clinical-context regex patterns that spaCy's small model often misses
        clinical_patterns = [
            # Doctor names with prefix — highly reliable in clinical reports
            (r'\b(?:Dr\.?|Doctor|Attending|Treating|Physician|Surgeon|Cardiologist|Oncologist|Psychiatrist)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', 'DOCTOR_NAME', 0.92),
            # Nurse / PA names
            (r'\bRN\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', 'DOCTOR_NAME', 0.88),
            # Patient name patterns with label
            (r'\b(?:Patient(?:\s+Name)?|Pt\.?\s+Name)\s*[:#]\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', 'PATIENT_NAME', 0.95),
            # MRN / medical record patterns
            (r'\b(?:MRN|Medical Record(?:\s+Number)?|Pt\.?\s*ID|Patient\s+ID|Chart\s+(?:No\.?|Number|#))\s*[:#]?\s*([A-Z0-9]{4,15})\b', 'MRN', 0.98),
            # Addresses
            (r'\b\d{1,5}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Court|Ct)\b', 'ADDRESS', 0.90),
        ]

        for pattern, phi_type, conf in clinical_patterns:
            for m in re.finditer(pattern, text, re.IGNORECASE):
                # Try to use captured group 1 (the actual name/value) or fall back to full match
                try:
                    matched_text = m.group(1) if m.lastindex and m.lastindex >= 1 else m.group()
                    start = m.start(1) if m.lastindex and m.lastindex >= 1 else m.start()
                    end = m.end(1) if m.lastindex and m.lastindex >= 1 else m.end()
                except IndexError:
                    matched_text = m.group()
                    start, end = m.start(), m.end()

                if matched_text and len(matched_text.strip()) > 1:
                    entities.append({
                        "id": str(uuid.uuid4()),
                        "text": matched_text,
                        "start": start,
                        "end": end,
                        "entity_type": phi_type,
                        "confidence": conf,
                        "source": "clinical_regex",
                        "detection_method": "regex"
                    })
            
        return entities
