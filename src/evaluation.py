"""
Evaluation and Explainability Layer

Provides comprehensive evaluation metrics, explainability features, and
quality assessment for the de-identification pipeline.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
from enum import Enum
import json
from datetime import datetime

logger = logging.getLogger(__name__)

class EvaluationMetric(Enum):
    """Available evaluation metrics."""
    PRECISION = "precision"
    RECALL = "recall"
    F1_SCORE = "f1_score"
    ACCURACY = "accuracy"
    COVERAGE = "coverage"
    FALSE_POSITIVE_RATE = "false_positive_rate"
    FALSE_NEGATIVE_RATE = "false_negative_rate"

@dataclass
class EvaluationResult:
    """Data class for evaluation results."""
    metric: str
    value: float
    description: str
    timestamp: datetime
    details: Dict = None

class ExplainabilityAnalyzer:
    """Analyzes and explains PHI detection and anonymization decisions."""
    
    def __init__(self):
        """Initialize explainability analyzer."""
        self.explanation_templates = self._load_explanation_templates()
        self.context_patterns = self._load_context_patterns()
    
    def _load_explanation_templates(self) -> Dict:
        """Load templates for generating explanations."""
        return {
            'detection_reasoning': {
                'high_confidence': "High confidence detection based on strong contextual evidence and multiple method agreement",
                'medium_confidence': "Medium confidence detection with supporting context from medical terminology",
                'low_confidence': "Lower confidence detection, may require manual verification",
                'transformer_based': "Detected by transformer-based clinical NER model trained on medical text",
                'regex_based': "Detected by pattern matching against known PHI formats",
                'context_supported': "Context keywords support this PHI classification",
                'multi_method': "Multiple detection methods agree on this entity"
            },
            'anonymization_reasoning': {
                'redaction': "Complete removal to ensure privacy protection",
                'masking': "Partial masking to preserve format while hiding sensitive data",
                'surrogate': "Replacement with realistic synthetic data for utility",
                'generalization': "Generalization to broader category for privacy"
            },
            'quality_factors': {
                'high_coverage': "Excellent PHI detection coverage",
                'good_format': "Good document format preservation",
                'low_similarity': "Low text similarity indicates effective anonymization",
                'multi_source': "Multi-source detection improves reliability"
            }
        }
    
    def _load_context_patterns(self) -> Dict:
        """Load context patterns for explainability."""
        return {
            'patient_context': ['patient', 'client', 'individual', 'person'],
            'medical_context': ['diagnosis', 'treatment', 'medication', 'therapy', 'procedure'],
            'provider_context': ['doctor', 'physician', 'nurse', 'hospital', 'clinic'],
            'identifier_context': ['id', 'number', 'record', 'file', 'chart']
        }
    
    def generate_detection_explanation(self, entity: Dict, 
                                    context: str = "") -> Dict:
        """
        Generate detailed explanation for PHI detection.
        
        Args:
            entity: Detected PHI entity
            context: Surrounding text context
            
        Returns:
            Detailed explanation dictionary
        """
        explanation = {
            'entity': entity.get('text', ''),
            'entity_type': entity.get('entity_type', ''),
            'confidence': entity.get('confidence', 0),
            'detection_method': entity.get('detection_method', ''),
            'source': entity.get('source', ''),
            'reasoning': [],
            'context_analysis': {},
            'confidence_factors': [],
            'recommendations': []
        }
        
        # Confidence-based reasoning
        confidence = entity.get('confidence', 0)
        if confidence >= 0.8:
            explanation['reasoning'].append(self.explanation_templates['detection_reasoning']['high_confidence'])
        elif confidence >= 0.6:
            explanation['reasoning'].append(self.explanation_templates['detection_reasoning']['medium_confidence'])
        else:
            explanation['reasoning'].append(self.explanation_templates['detection_reasoning']['low_confidence'])
            explanation['recommendations'].append("Manual review recommended for low-confidence detection")
        
        # Method-based reasoning
        detection_method = entity.get('detection_method', '')
        if detection_method == 'transformer':
            explanation['reasoning'].append(self.explanation_templates['detection_reasoning']['transformer_based'])
        elif detection_method == 'regex':
            explanation['reasoning'].append(self.explanation_templates['detection_reasoning']['regex_based'])
        elif detection_method == 'hybrid':
            explanation['reasoning'].append(self.explanation_templates['detection_reasoning']['multi_method'])
        
        # Context analysis
        if context:
            context_analysis = self._analyze_context(context, entity.get('entity_type', ''))
            explanation['context_analysis'] = context_analysis
            
            if context_analysis.get('has_medical_context', False):
                explanation['confidence_factors'].append("Medical context supports PHI classification")
            
            if context_analysis.get('has_identifier_context', False):
                explanation['confidence_factors'].append("Identifier context detected")
        
        # Entity-type specific reasoning
        entity_type = entity.get('entity_type', '')
        type_reasoning = self._get_entity_type_reasoning(entity_type)
        explanation['reasoning'].extend(type_reasoning)
        
        return explanation
    
    def _analyze_context(self, context: str, entity_type: str) -> Dict:
        """Analyze surrounding context for PHI detection."""
        context_lower = context.lower()
        
        analysis = {
            'has_medical_context': False,
            'has_patient_context': False,
            'has_provider_context': False,
            'has_identifier_context': False,
            'context_keywords': [],
            'context_score': 0.0
        }
        
        # Check for different context types
        for context_type, keywords in self.context_patterns.items():
            matches = [kw for kw in keywords if kw in context_lower]
            if matches:
                analysis[f'has_{context_type}'] = True
                analysis['context_keywords'].extend(matches)
                analysis['context_score'] += len(matches) * 0.1
        
        return analysis
    
    def _get_entity_type_reasoning(self, entity_type: str) -> List[str]:
        """Get entity-type specific reasoning."""
        reasoning_map = {
            'PATIENT_NAME': [
                "Identified as personal name in healthcare context",
                "Name format matches person naming patterns"
            ],
            'DOCTOR_NAME': [
                "Identified as healthcare provider name",
                "Medical title or context indicates provider"
            ],
            'PHONE': [
                "Matches phone number pattern",
                "Format consistent with contact information"
            ],
            'EMAIL': [
                "Matches email address format",
                "Contains domain and username structure"
            ],
            'ADDRESS': [
                "Contains address-like elements",
                "Includes street, city, or location indicators"
            ],
            'DATE': [
                "Matches date format patterns",
                "Temporal information detected"
            ],
            'HOSPITAL_ID': [
                "Matches medical ID pattern",
                "Healthcare identifier format detected"
            ],
            'SSN': [
                "Matches social security number pattern",
                "Government identifier format"
            ]
        }
        
        return reasoning_map.get(entity_type, ["PHI entity detected"])
    
    def generate_anonymization_explanation(self, anonymization: Dict) -> Dict:
        """
        Generate explanation for anonymization decision.
        
        Args:
            anonymization: Anonymization result
            
        Returns:
            Detailed explanation dictionary
        """
        explanation = {
            'original_text': anonymization.get('original_text', ''),
            'replacement': anonymization.get('replacement', ''),
            'entity_type': anonymization.get('entity_type', ''),
            'strategy': anonymization.get('strategy', ''),
            'reasoning': [],
            'privacy_impact': {},
            'utility_impact': {},
            'alternatives': []
        }
        
        # Strategy-based reasoning
        strategy = anonymization.get('strategy', '')
        if strategy in self.explanation_templates['anonymization_reasoning']:
            explanation['reasoning'].append(
                self.explanation_templates['anonymization_reasoning'][strategy]
            )
        
        # Privacy impact assessment
        explanation['privacy_impact'] = self._assess_privacy_impact(anonymization)
        
        # Utility impact assessment
        explanation['utility_impact'] = self._assess_utility_impact(anonymization)
        
        # Alternative strategies
        explanation['alternatives'] = self._suggest_alternatives(anonymization)
        
        return explanation
    
    def _assess_privacy_impact(self, anonymization: Dict) -> Dict:
        """Assess privacy impact of anonymization."""
        strategy = anonymization.get('strategy', '')
        entity_type = anonymization.get('entity_type', '')
        
        privacy_scores = {
            'redaction': 0.95,  # High privacy protection
            'masking': 0.85,   # Good privacy protection
            'surrogate': 0.75,  # Moderate privacy protection
            'generalization': 0.70  # Lower privacy protection
        }
        
        base_score = privacy_scores.get(strategy, 0.5)
        
        # Adjust based on entity type sensitivity
        sensitive_entities = ['SSN', 'PHONE', 'EMAIL']
        if entity_type in sensitive_entities:
            base_score = min(1.0, base_score + 0.1)
        
        return {
            'privacy_score': base_score,
            'protection_level': 'High' if base_score >= 0.8 else 'Medium' if base_score >= 0.6 else 'Low',
            'reidentification_risk': 'Low' if base_score >= 0.8 else 'Medium' if base_score >= 0.6 else 'High'
        }
    
    def _assess_utility_impact(self, anonymization: Dict) -> Dict:
        """Assess utility impact of anonymization."""
        strategy = anonymization.get('strategy', '')
        
        utility_scores = {
            'redaction': 0.3,      # Low utility preservation
            'masking': 0.6,        # Medium utility preservation
            'surrogate': 0.8,      # High utility preservation
            'generalization': 0.7  # Good utility preservation
        }
        
        base_score = utility_scores.get(strategy, 0.5)
        
        return {
            'utility_score': base_score,
            'data_usability': 'High' if base_score >= 0.7 else 'Medium' if base_score >= 0.5 else 'Low',
            'format_preservation': 'High' if strategy in ['masking', 'surrogate'] else 'Low'
        }
    
    def _suggest_alternatives(self, anonymization: Dict) -> List[Dict]:
        """Suggest alternative anonymization strategies."""
        current_strategy = anonymization.get('strategy', '')
        entity_type = anonymization.get('entity_type', '')
        
        alternatives = []
        all_strategies = ['redaction', 'masking', 'surrogate', 'generalization']
        
        for strategy in all_strategies:
            if strategy != current_strategy:
                alternatives.append({
                    'strategy': strategy,
                    'reasoning': self.explanation_templates['anonymization_reasoning'].get(strategy, ''),
                    'privacy_impact': self._estimate_strategy_privacy(strategy),
                    'utility_impact': self._estimate_strategy_utility(strategy)
                })
        
        return alternatives
    
    def _estimate_strategy_privacy(self, strategy: str) -> str:
        """Estimate privacy impact for strategy."""
        privacy_map = {
            'redaction': 'Very High',
            'masking': 'High',
            'surrogate': 'Medium',
            'generalization': 'Medium'
        }
        return privacy_map.get(strategy, 'Unknown')
    
    def _estimate_strategy_utility(self, strategy: str) -> str:
        """Estimate utility impact for strategy."""
        utility_map = {
            'redaction': 'Low',
            'masking': 'Medium',
            'surrogate': 'High',
            'generalization': 'High'
        }
        return utility_map.get(strategy, 'Unknown')

class EvaluationMetrics:
    """Comprehensive evaluation metrics for de-identification quality."""
    
    def __init__(self):
        """Initialize evaluation metrics."""
        self.metrics_history = []
    
    def calculate_detection_metrics(self, 
                                  predicted_entities: List[Dict],
                                  ground_truth_entities: List[Dict],
                                  tolerance: int = 5) -> Dict:
        """
        Calculate PHI detection metrics against ground truth.
        
        Args:
            predicted_entities: Predicted PHI entities
            ground_truth_entities: Ground truth PHI entities
            tolerance: Character tolerance for entity matching
            
        Returns:
            Dictionary of detection metrics
        """
        # Match predicted entities with ground truth
        matches = self._match_entities(predicted_entities, ground_truth_entities, tolerance)
        
        # Calculate basic metrics
        true_positives = len(matches['matches'])
        false_positives = len(predicted_entities) - true_positives
        false_negatives = len(ground_truth_entities) - true_positives
        
        # Calculate precision, recall, F1
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # Calculate entity-type specific metrics
        type_metrics = self._calculate_type_metrics(matches, predicted_entities, ground_truth_entities)
        
        # Calculate confidence-based metrics
        confidence_metrics = self._calculate_confidence_metrics(predicted_entities, matches)
        
        return {
            'overall_metrics': {
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'true_positives': true_positives,
                'false_positives': false_positives,
                'false_negatives': false_negatives,
                'total_predicted': len(predicted_entities),
                'total_ground_truth': len(ground_truth_entities)
            },
            'type_specific_metrics': type_metrics,
            'confidence_metrics': confidence_metrics,
            'matches': matches
        }
    
    def _match_entities(self, predicted: List[Dict], 
                       ground_truth: List[Dict],
                       tolerance: int) -> Dict:
        """Match predicted entities with ground truth entities."""
        matches = {'matches': [], 'unmatched_predicted': [], 'unmatched_ground_truth': []}
        
        used_ground_truth = set()
        
        for pred_idx, pred_entity in enumerate(predicted):
            best_match = None
            best_score = 0
            
            for gt_idx, gt_entity in enumerate(ground_truth):
                if gt_idx in used_ground_truth:
                    continue
                
                # Calculate match score
                score = self._calculate_match_score(pred_entity, gt_entity, tolerance)
                
                if score > best_score and score >= 0.5:  # Minimum threshold for match
                    best_score = score
                    best_match = (gt_idx, score)
            
            if best_match:
                gt_idx, score = best_match
                matches['matches'].append({
                    'predicted_index': pred_idx,
                    'ground_truth_index': gt_idx,
                    'score': score,
                    'predicted_entity': predicted[pred_idx],
                    'ground_truth_entity': ground_truth[gt_idx]
                })
                used_ground_truth.add(gt_idx)
            else:
                matches['unmatched_predicted'].append({
                    'index': pred_idx,
                    'entity': predicted[pred_idx]
                })
        
        # Add unmatched ground truth
        for gt_idx, gt_entity in enumerate(ground_truth):
            if gt_idx not in used_ground_truth:
                matches['unmatched_ground_truth'].append({
                    'index': gt_idx,
                    'entity': gt_entity
                })
        
        return matches
    
    def _calculate_match_score(self, pred_entity: Dict, 
                             gt_entity: Dict, 
                             tolerance: int) -> float:
        """Calculate match score between predicted and ground truth entities."""
        score = 0.0
        
        # Entity type match (40% weight)
        if pred_entity.get('entity_type') == gt_entity.get('entity_type'):
            score += 0.4
        
        # Position overlap (40% weight)
        pred_start, pred_end = pred_entity.get('start', 0), pred_entity.get('end', 0)
        gt_start, gt_end = gt_entity.get('start', 0), gt_entity.get('end', 0)
        
        # Calculate overlap
        overlap_start = max(pred_start, gt_start)
        overlap_end = min(pred_end, gt_end)
        overlap = max(0, overlap_end - overlap_start)
        
        # Calculate union length
        union_start = min(pred_start, gt_start)
        union_end = max(pred_end, gt_end)
        union_length = union_end - union_start
        
        if union_length > 0:
            overlap_ratio = overlap / union_length
            score += overlap_ratio * 0.4
        
        # Text similarity (20% weight)
        pred_text = pred_entity.get('text', '').lower()
        gt_text = gt_entity.get('text', '').lower()
        
        if pred_text and gt_text:
            # Simple character similarity
            common_chars = set(pred_text) & set(gt_text)
            total_chars = set(pred_text) | set(gt_text)
            
            if total_chars:
                text_similarity = len(common_chars) / len(total_chars)
                score += text_similarity * 0.2
        
        return score
    
    def _calculate_type_metrics(self, matches: Dict, 
                               predicted: List[Dict], 
                               ground_truth: List[Dict]) -> Dict:
        """Calculate entity-type specific metrics."""
        type_metrics = {}
        
        # Get all unique entity types
        all_types = set()
        for entity in predicted + ground_truth:
            all_types.add(entity.get('entity_type', 'UNKNOWN'))
        
        for entity_type in all_types:
            # Count entities by type
            pred_type = [e for e in predicted if e.get('entity_type') == entity_type]
            gt_type = [e for e in ground_truth if e.get('entity_type') == entity_type]
            
            # Count matches by type
            type_matches = [m for m in matches['matches'] 
                          if m['predicted_entity'].get('entity_type') == entity_type]
            
            true_positives = len(type_matches)
            false_positives = len(pred_type) - true_positives
            false_negatives = len(gt_type) - true_positives
            
            # Calculate metrics
            precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
            recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            type_metrics[entity_type] = {
                'precision': precision,
                'recall': recall,
                'f1_score': f1_score,
                'true_positives': true_positives,
                'false_positives': false_positives,
                'false_negatives': false_negatives,
                'support': len(gt_type)
            }
        
        return type_metrics
    
    def _calculate_confidence_metrics(self, predicted: List[Dict], 
                                    matches: Dict) -> Dict:
        """Calculate confidence-based metrics."""
        confidences = [e.get('confidence', 0) for e in predicted]
        
        if not confidences:
            return {}
        
        # Overall confidence statistics
        confidence_stats = {
            'mean': np.mean(confidences),
            'std': np.std(confidences),
            'min': np.min(confidences),
            'max': np.max(confidences),
            'median': np.median(confidences)
        }
        
        # Confidence calibration
        matched_confidences = [m['predicted_entity'].get('confidence', 0) for m in matches['matches']]
        unmatched_confidences = [e.get('confidence', 0) for e in matches['unmatched_predicted']]
        
        calibration = {
            'matched_mean': np.mean(matched_confidences) if matched_confidences else 0,
            'unmatched_mean': np.mean(unmatched_confidences) if unmatched_confidences else 0,
            'calibration_score': np.mean(matched_confidences) - np.mean(unmatched_confidences) if matched_confidences and unmatched_confidences else 0
        }
        
        return {
            'confidence_statistics': confidence_stats,
            'confidence_calibration': calibration
        }
    
    def calculate_anonymization_metrics(self, 
                                      original_text: str,
                                      anonymized_text: str,
                                      phi_entities: List[Dict]) -> Dict:
        """
        Calculate anonymization quality metrics.
        
        Args:
            original_text: Original text
            anonymized_text: Anonymized text
            phi_entities: PHI entities that should be anonymized
            
        Returns:
            Dictionary of anonymization metrics
        """
        metrics = {}
        
        # Coverage metrics
        coverage_metrics = self._calculate_coverage_metrics(original_text, anonymized_text, phi_entities)
        metrics['coverage'] = coverage_metrics
        
        # Privacy metrics
        privacy_metrics = self._calculate_privacy_metrics(original_text, anonymized_text)
        metrics['privacy'] = privacy_metrics
        
        # Utility metrics
        utility_metrics = self._calculate_utility_metrics(original_text, anonymized_text)
        metrics['utility'] = utility_metrics
        
        # Format preservation
        format_metrics = self._calculate_format_metrics(original_text, anonymized_text)
        metrics['format'] = format_metrics
        
        return metrics
    
    def _calculate_coverage_metrics(self, original: str, anonymized: str, 
                                 entities: List[Dict]) -> Dict:
        """Calculate PHI coverage metrics."""
        total_entities = len(entities)
        covered_entities = 0
        
        for entity in entities:
            start, end = entity.get('start', 0), entity.get('end', 0)
            if start < len(anonymized) and end <= len(anonymized):
                original_text = original[start:end]
                anonymized_text = anonymized[start:end]
                
                if original_text != anonymized_text:
                    covered_entities += 1
        
        coverage_rate = covered_entities / total_entities if total_entities > 0 else 1.0
        
        return {
            'total_entities': total_entities,
            'covered_entities': covered_entities,
            'coverage_rate': coverage_rate,
            'uncovered_entities': total_entities - covered_entities
        }
    
    def _calculate_privacy_metrics(self, original: str, anonymized: str) -> Dict:
        """Calculate privacy protection metrics."""
        # Text similarity (lower is better for privacy)
        similarity = self._calculate_text_similarity(original, anonymized)
        
        # Information loss
        information_loss = 1.0 - similarity
        
        # Re-identification risk (simplified)
        remaining_phi_patterns = self._count_remaining_phi_patterns(anonymized)
        
        return {
            'text_similarity': similarity,
            'information_loss': information_loss,
            'remaining_phi_patterns': remaining_phi_patterns,
            'privacy_score': 1.0 - similarity  # Higher is better for privacy
        }
    
    def _calculate_utility_metrics(self, original: str, anonymized: str) -> Dict:
        """Calculate data utility metrics."""
        # Text structure preservation
        structure_preservation = self._calculate_structure_preservation(original, anonymized)
        
        # Word count preservation
        original_words = len(original.split())
        anonymized_words = len(anonymized.split())
        word_preservation = min(anonymized_words / original_words, 1.0) if original_words > 0 else 1.0
        
        # Character preservation (non-PHI)
        char_preservation = len(anonymized) / len(original) if len(original) > 0 else 1.0
        
        return {
            'structure_preservation': structure_preservation,
            'word_preservation': word_preservation,
            'character_preservation': char_preservation,
            'utility_score': (structure_preservation + word_preservation + char_preservation) / 3
        }
    
    def _calculate_format_metrics(self, original: str, anonymized: str) -> Dict:
        """Calculate format preservation metrics."""
        # Line structure
        original_lines = original.split('\n')
        anonymized_lines = anonymized.split('\n')
        
        line_structure_score = min(len(anonymized_lines) / len(original_lines), 1.0) if original_lines else 1.0
        
        # Whitespace preservation
        original_whitespace = original.count(' ') + original.count('\t')
        anonymized_whitespace = anonymized.count(' ') + anonymized.count('\t')
        
        whitespace_score = min(anonymized_whitespace / original_whitespace, 1.0) if original_whitespace > 0 else 1.0
        
        return {
            'line_structure_preservation': line_structure_score,
            'whitespace_preservation': whitespace_score,
            'format_preservation_score': (line_structure_score + whitespace_score) / 2
        }
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate text similarity using character n-grams."""
        # Simple character-based similarity
        chars1 = set(text1.lower())
        chars2 = set(text2.lower())
        
        intersection = len(chars1 & chars2)
        union = len(chars1 | chars2)
        
        return intersection / union if union > 0 else 1.0
    
    def _count_remaining_phi_patterns(self, text: str) -> int:
        """Count remaining PHI patterns in anonymized text."""
        # Simple pattern matching for common PHI
        phi_patterns = [
            r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',  # Phone
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',  # Email
            r'\b\d{3}-\d{2}-\d{4}\b',  # SSN
        ]
        
        import re
        total_matches = 0
        for pattern in phi_patterns:
            matches = len(re.findall(pattern, text))
            total_matches += matches
        
        return total_matches
    
    def _calculate_structure_preservation(self, original: str, anonymized: str) -> float:
        """Calculate text structure preservation."""
        # Compare sentence structure
        original_sentences = len(original.split('.'))
        anonymized_sentences = len(anonymized.split('.'))
        
        sentence_preservation = min(anonymized_sentences / original_sentences, 1.0) if original_sentences > 0 else 1.0
        
        # Compare paragraph structure
        original_paragraphs = len([p for p in original.split('\n\n') if p.strip()])
        anonymized_paragraphs = len([p for p in anonymized.split('\n\n') if p.strip()])
        
        paragraph_preservation = min(anonymized_paragraphs / original_paragraphs, 1.0) if original_paragraphs > 0 else 1.0
        
        return (sentence_preservation + paragraph_preservation) / 2
    
    def generate_evaluation_report(self, detection_metrics: Dict, 
                                 anonymization_metrics: Dict) -> Dict:
        """Generate comprehensive evaluation report."""
        report = {
            'timestamp': datetime.now().isoformat(),
            'detection_evaluation': self._summarize_detection_metrics(detection_metrics),
            'anonymization_evaluation': self._summarize_anonymization_metrics(anonymization_metrics),
            'overall_assessment': self._generate_overall_assessment(detection_metrics, anonymization_metrics),
            'recommendations': self._generate_recommendations(detection_metrics, anonymization_metrics)
        }
        
        return report
    
    def _summarize_detection_metrics(self, metrics: Dict) -> Dict:
        """Summarize detection metrics."""
        overall = metrics.get('overall_metrics', {})
        
        return {
            'precision': overall.get('precision', 0),
            'recall': overall.get('recall', 0),
            'f1_score': overall.get('f1_score', 0),
            'grade': self._calculate_grade(overall.get('f1_score', 0)),
            'strengths': self._identify_detection_strengths(metrics),
            'weaknesses': self._identify_detection_weaknesses(metrics)
        }
    
    def _summarize_anonymization_metrics(self, metrics: Dict) -> Dict:
        """Summarize anonymization metrics."""
        coverage = metrics.get('coverage', {})
        privacy = metrics.get('privacy', {})
        utility = metrics.get('utility', {})
        
        return {
            'coverage_rate': coverage.get('coverage_rate', 0),
            'privacy_score': privacy.get('privacy_score', 0),
            'utility_score': utility.get('utility_score', 0),
            'grade': self._calculate_anonymization_grade(coverage, privacy, utility),
            'strengths': self._identify_anonymization_strengths(metrics),
            'weaknesses': self._identify_anonymization_weaknesses(metrics)
        }
    
    def _calculate_grade(self, f1_score: float) -> str:
        """Calculate grade based on F1 score."""
        if f1_score >= 0.9:
            return 'A'
        elif f1_score >= 0.8:
            return 'B'
        elif f1_score >= 0.7:
            return 'C'
        elif f1_score >= 0.6:
            return 'D'
        else:
            return 'F'
    
    def _calculate_anonymization_grade(self, coverage: Dict, privacy: Dict, utility: Dict) -> str:
        """Calculate anonymization grade."""
        coverage_score = coverage.get('coverage_rate', 0)
        privacy_score = privacy.get('privacy_score', 0)
        utility_score = utility.get('utility_score', 0)
        
        # Weighted average
        overall_score = (coverage_score * 0.4 + privacy_score * 0.4 + utility_score * 0.2)
        
        return self._calculate_grade(overall_score)
    
    def _identify_detection_strengths(self, metrics: Dict) -> List[str]:
        """Identify detection strengths."""
        strengths = []
        overall = metrics.get('overall_metrics', {})
        
        if overall.get('precision', 0) >= 0.8:
            strengths.append("High precision - few false positives")
        
        if overall.get('recall', 0) >= 0.8:
            strengths.append("High recall - most PHI detected")
        
        if overall.get('f1_score', 0) >= 0.8:
            strengths.append("Excellent overall detection performance")
        
        return strengths
    
    def _identify_detection_weaknesses(self, metrics: Dict) -> List[str]:
        """Identify detection weaknesses."""
        weaknesses = []
        overall = metrics.get('overall_metrics', {})
        
        if overall.get('precision', 0) < 0.6:
            weaknesses.append("Low precision - many false positives")
        
        if overall.get('recall', 0) < 0.6:
            weaknesses.append("Low recall - missing PHI entities")
        
        if overall.get('false_positives', 0) > overall.get('true_positives', 0):
            weaknesses.append("More false positives than true detections")
        
        return weaknesses
    
    def _identify_anonymization_strengths(self, metrics: Dict) -> List[str]:
        """Identify anonymization strengths."""
        strengths = []
        
        coverage = metrics.get('coverage', {})
        if coverage.get('coverage_rate', 0) >= 0.9:
            strengths.append("Excellent PHI coverage")
        
        privacy = metrics.get('privacy', {})
        if privacy.get('privacy_score', 0) >= 0.8:
            strengths.append("Strong privacy protection")
        
        utility = metrics.get('utility', {})
        if utility.get('utility_score', 0) >= 0.7:
            strengths.append("Good data utility preservation")
        
        return strengths
    
    def _identify_anonymization_weaknesses(self, metrics: Dict) -> List[str]:
        """Identify anonymization weaknesses."""
        weaknesses = []
        
        coverage = metrics.get('coverage', {})
        if coverage.get('coverage_rate', 0) < 0.7:
            weaknesses.append("Incomplete PHI coverage")
        
        privacy = metrics.get('privacy', {})
        if privacy.get('privacy_score', 0) < 0.6:
            weaknesses.append("Insufficient privacy protection")
        
        utility = metrics.get('utility', {})
        if utility.get('utility_score', 0) < 0.5:
            weaknesses.append("Poor data utility preservation")
        
        return weaknesses
    
    def _generate_overall_assessment(self, detection: Dict, anonymization: Dict) -> Dict:
        """Generate overall assessment."""
        detection_summary = self._summarize_detection_metrics(detection)
        anonymization_summary = self._summarize_anonymization_metrics(anonymization)
        
        detection_grade = detection_summary.get('grade', 'F')
        anonymization_grade = anonymization_summary.get('grade', 'F')
        
        # Overall grade (weighted towards detection)
        if detection_grade in ['A', 'B'] and anonymization_grade in ['A', 'B']:
            overall_grade = 'A'
        elif detection_grade in ['B', 'C'] and anonymization_grade in ['B', 'C']:
            overall_grade = 'B'
        elif detection_grade in ['C', 'D'] and anonymization_grade in ['C', 'D']:
            overall_grade = 'C'
        else:
            overall_grade = 'D'
        
        return {
            'overall_grade': overall_grade,
            'detection_grade': detection_grade,
            'anonymization_grade': anonymization_grade,
            'ready_for_production': overall_grade in ['A', 'B'],
            'quality_score': self._calculate_overall_quality_score(detection, anonymization)
        }
    
    def _calculate_overall_quality_score(self, detection: Dict, anonymization: Dict) -> float:
        """Calculate overall quality score."""
        detection_f1 = detection.get('overall_metrics', {}).get('f1_score', 0)
        coverage_rate = anonymization.get('coverage', {}).get('coverage_rate', 0)
        privacy_score = anonymization.get('privacy', {}).get('privacy_score', 0)
        
        # Weighted average
        overall_score = (detection_f1 * 0.4 + coverage_rate * 0.3 + privacy_score * 0.3)
        
        return overall_score
    
    def _generate_recommendations(self, detection: Dict, anonymization: Dict) -> List[str]:
        """Generate improvement recommendations."""
        recommendations = []
        
        # Detection recommendations
        detection_overall = detection.get('overall_metrics', {})
        
        if detection_overall.get('precision', 0) < 0.7:
            recommendations.append("Improve precision by adjusting confidence thresholds or adding context validation")
        
        if detection_overall.get('recall', 0) < 0.7:
            recommendations.append("Improve recall by adding more detection patterns or better models")
        
        # Anonymization recommendations
        coverage_rate = anonymization.get('coverage', {}).get('coverage_rate', 0)
        if coverage_rate < 0.8:
            recommendations.append("Ensure all detected PHI is properly anonymized")
        
        privacy_score = anonymization.get('privacy', {}).get('privacy_score', 0)
        if privacy_score < 0.7:
            recommendations.append("Consider stronger anonymization strategies for better privacy protection")
        
        utility_score = anonymization.get('utility', {}).get('utility_score', 0)
        if utility_score < 0.6:
            recommendations.append("Balance privacy protection with data utility preservation")
        
        if not recommendations:
            recommendations.append("System performs well - consider for production deployment")
        
        return recommendations
