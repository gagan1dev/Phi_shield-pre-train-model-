"""
PHI Aggregation Layer

Combines outputs from multiple PHI detectors, removes duplicates, assigns confidence scores,
and provides unified entity detection results with explainability.
"""

import logging
from typing import Dict, List, Optional, Tuple, Set
import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

class DetectionMethod(Enum):
    """Detection method types."""
    TRANSFORMER = "transformer"
    SPACY = "spacy"
    REGEX = "regex"
    HYBRID = "hybrid"

@dataclass
class PHIEntity:
    """Data class for PHI entity."""
    text: str
    start: int
    end: int
    entity_type: str
    confidence: float
    source: str
    detection_method: DetectionMethod
    context_boost: float = 0.0
    context_keywords: List[str] = None
    
    def __post_init__(self):
        if self.context_keywords is None:
            self.context_keywords = []

class PHIAggregator:
    """Aggregates and processes PHI detection results from multiple sources."""
    
    def __init__(self, aggregation_config: Dict = None):
        """
        Initialize PHI aggregator.
        
        Args:
            aggregation_config: Configuration for aggregation parameters
        """
        self.config = aggregation_config or self._default_config()
        self.entity_weights = self.config['entity_weights']
        self.method_weights = self.config['method_weights']
        self.overlap_threshold = self.config['overlap_threshold']
        self.confidence_threshold = self.config['confidence_threshold']
        
    def _default_config(self) -> Dict:
        """Default configuration for aggregation."""
        return {
            'entity_weights': {
                'PATIENT_NAME': 1.0,
                'DOCTOR_NAME': 0.9,
                'PHONE': 0.9,
                'EMAIL': 0.9,
                'ADDRESS': 0.7,
                'DATE': 0.6,
                'HOSPITAL_ID': 0.9,
                'ORGANIZATION': 0.7,
                'SSN': 1.0,
                'LICENSE_NUMBER': 0.9,
                'AGE': 0.8
            },
            'method_weights': {
                DetectionMethod.TRANSFORMER: 0.5,
                DetectionMethod.SPACY: 0.3,
                DetectionMethod.REGEX: 0.4,
                DetectionMethod.HYBRID: 0.6
            },
            'overlap_threshold': 0.3,  # Lower threshold to catch partial overlaps
            'confidence_threshold': 0.6,  # Higher threshold to reduce "guessing"
            'boost_multi_source': 0.15,  # Stronger boost for consensus
            'penalty_low_confidence': 0.15  # Stronger penalty for noise
        }
    
    def aggregate_detections(self, detection_results: List[Dict]) -> Dict:
        """
        Aggregate detection results from multiple sources.
        
        Args:
            detection_results: List of detection result dictionaries
            
        Returns:
            Aggregated detection results with metadata
        """
        if not detection_results:
            return self._empty_result()
        
        # Convert all results to PHIEntity objects
        all_entities = []
        source_counts = defaultdict(int)
        
        for result in detection_results:
            entities = result.get('entities', [])
            source = result.get('source', 'unknown')
            
            for entity_dict in entities:
                entity = self._dict_to_entity(entity_dict, source)
                if entity.confidence >= self.confidence_threshold:
                    all_entities.append(entity)
                    source_counts[entity.detection_method.value] += 1
        
        # Remove duplicates and merge overlapping entities
        merged_entities = self._merge_overlapping_entities(all_entities)
        
        # Apply final confidence adjustments
        final_entities = self._adjust_final_confidence(merged_entities)
        
        # Sort by confidence and position
        final_entities.sort(key=lambda x: (-x.confidence, x.start))
        
        # Generate aggregation statistics
        statistics = self._generate_aggregation_statistics(
            all_entities, final_entities, source_counts
        )
        
        # Convert back to dictionary format
        result_entities = [self._entity_to_dict(entity) for entity in final_entities]
        
        return {
            'entities': result_entities,
            'total_entities': len(final_entities),
            'entity_types': list(set(entity.entity_type for entity in final_entities)),
            'detection_methods': list(set(entity.detection_method.value for entity in final_entities)),
            'statistics': statistics,
            'aggregation_metadata': {
                'original_entities': len(all_entities),
                'merged_entities': len(final_entities),
                'duplicate_removals': len(all_entities) - len(final_entities),
                'sources_processed': len(detection_results)
            }
        }
    
    def _dict_to_entity(self, entity_dict: Dict, source: str) -> PHIEntity:
        """Convert dictionary to PHIEntity object."""
        detection_method = DetectionMethod(
            entity_dict.get('detection_method', 'hybrid')
        )
        
        return PHIEntity(
            text=entity_dict['text'],
            start=entity_dict['start'],
            end=entity_dict['end'],
            entity_type=entity_dict['entity_type'],
            confidence=entity_dict['confidence'],
            source=entity_dict.get('source', source),
            detection_method=detection_method,
            context_boost=entity_dict.get('context_boost', 0.0),
            context_keywords=entity_dict.get('context_keywords', [])
        )
    
    def _entity_to_dict(self, entity: PHIEntity) -> Dict:
        """Convert PHIEntity object back to dictionary."""
        return {
            'text': entity.text,
            'start': entity.start,
            'end': entity.end,
            'entity_type': entity.entity_type,
            'confidence': entity.confidence,
            'source': entity.source,
            'detection_method': entity.detection_method.value,
            'context_boost': entity.context_boost,
            'context_keywords': entity.context_keywords
        }
    
    def _merge_overlapping_entities(self, entities: List[PHIEntity]) -> List[PHIEntity]:
        """Merge overlapping entities based on spatial overlap."""
        if not entities:
            return []
        
        # Sort entities by start position
        sorted_entities = sorted(entities, key=lambda x: x.start)
        
        merged = []
        current_group = [sorted_entities[0]]
        
        for entity in sorted_entities[1:]:
            # Check if entity overlaps with current group
            if self._has_overlap(entity, current_group):
                current_group.append(entity)
            else:
                # Merge current group and start new one
                merged_entity = self._merge_entity_group(current_group)
                merged.append(merged_entity)
                current_group = [entity]
        
        # Merge final group
        if current_group:
            merged_entity = self._merge_entity_group(current_group)
            merged.append(merged_entity)
        
        return merged
    
    def _has_overlap(self, entity: PHIEntity, group: List[PHIEntity]) -> bool:
        """Check if entity overlaps with any entity in the group."""
        for group_entity in group:
            overlap_ratio = self._calculate_overlap_ratio(entity, group_entity)
            if overlap_ratio >= self.overlap_threshold:
                return True
        return False
    
    def _calculate_overlap_ratio(self, entity1: PHIEntity, entity2: PHIEntity) -> float:
        """Calculate overlap ratio between two entities."""
        # Calculate intersection
        start = max(entity1.start, entity2.start)
        end = min(entity1.end, entity2.end)
        intersection = max(0, end - start)
        
        # Calculate union
        union = max(entity1.end, entity2.end) - min(entity1.start, entity2.start)
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def _merge_entity_group(self, group: List[PHIEntity]) -> PHIEntity:
        """Merge a group of overlapping entities."""
        if len(group) == 1:
            return group[0]
        
        # Find bounding span
        min_start = min(entity.start for entity in group)
        max_end = max(entity.end for entity in group)
        
        # Select best text (longest and most confident)
        best_entity = max(group, key=lambda x: (len(x.text), x.confidence))
        
        # Determine entity type (most common, weighted by confidence)
        type_scores = defaultdict(float)
        for entity in group:
            type_scores[entity.entity_type] += entity.confidence
        
        best_type = max(type_scores.items(), key=lambda x: x[1])[0]
        
        # Calculate aggregated confidence
        confidence = self._calculate_aggregated_confidence(group)
        
        # Combine context keywords
        all_context_keywords = []
        for entity in group:
            all_context_keywords.extend(entity.context_keywords)
        
        # Create merged entity
        merged = PHIEntity(
            text=best_entity.text,
            start=min_start,
            end=max_end,
            entity_type=best_type,
            confidence=confidence,
            source='aggregated',
            detection_method=DetectionMethod.HYBRID,
            context_boost=sum(entity.context_boost for entity in group) / len(group),
            context_keywords=list(set(all_context_keywords))
        )
        
        # Add metadata about merging
        merged.source_methods = [entity.detection_method for entity in group]
        merged.component_entities = len(group)
        
        return merged
    
    def _calculate_aggregated_confidence(self, group: List[PHIEntity]) -> float:
        """Calculate aggregated confidence for a group of entities."""
        if not group:
            return 0.0
        
        # Weight by detection method
        weighted_confidences = []
        for entity in group:
            method_weight = self.method_weights.get(entity.detection_method, 0.5)
            entity_weight = self.entity_weights.get(entity.entity_type, 0.5)
            
            weighted_confidence = (
                entity.confidence * method_weight * entity_weight
            )
            weighted_confidences.append(weighted_confidence)
        
        base_confidence = np.mean(weighted_confidences)
        
        # Multi-source boost: significantly higher if multiple distinct methods agree
        unique_methods = len(set(entity.detection_method for entity in group))
        if unique_methods > 1:
            base_confidence += self.config['boost_multi_source'] * (unique_methods - 1)
        
        # Cross-validation: if regex and transformer agree, it's very likely correct
        methods = [e.detection_method for e in group]
        if DetectionMethod.REGEX in methods and DetectionMethod.TRANSFORMER in methods:
            base_confidence += 0.1
        
        # Context boost
        avg_context_boost = np.mean([entity.context_boost for entity in group])
        base_confidence += avg_context_boost
        
        return min(1.0, base_confidence)
    
    def _adjust_final_confidence(self, entities: List[PHIEntity]) -> List[PHIEntity]:
        """Apply final confidence adjustments based on various factors."""
        adjusted_entities = []
        
        for entity in entities:
            adjusted_entity = entity
            
            # Penalty for very short entities (likely false positives)
            if len(entity.text) <= 2:
                adjusted_entity.confidence -= self.config['penalty_low_confidence']
            
            # Penalty for entities without context
            if not entity.context_keywords:
                adjusted_entity.confidence -= self.config['penalty_low_confidence'] * 0.5
            
            # Boost for high-confidence entity types
            type_boost = self.entity_weights.get(entity.entity_type, 0.5)
            if type_boost > 0.8:
                adjusted_entity.confidence += 0.05
            
            # Ensure confidence stays within bounds
            adjusted_entity.confidence = max(0.0, min(1.0, adjusted_entity.confidence))
            
            # Only keep entities above threshold
            if adjusted_entity.confidence >= self.confidence_threshold:
                adjusted_entities.append(adjusted_entity)
        
        return adjusted_entities
    
    def _generate_aggregation_statistics(self, 
                                       original_entities: List[PHIEntity],
                                       final_entities: List[PHIEntity],
                                       source_counts: Dict) -> Dict:
        """Generate statistics about the aggregation process."""
        # Entity type distribution
        type_distribution = defaultdict(int)
        for entity in final_entities:
            type_distribution[entity.entity_type] += 1
        
        # Detection method distribution
        method_distribution = defaultdict(int)
        for entity in final_entities:
            method_distribution[entity.detection_method.value] += 1
        
        # Confidence statistics
        confidences = [entity.confidence for entity in final_entities]
        
        # Overlap analysis
        overlap_stats = self._analyze_overlap_patterns(original_entities)
        
        return {
            'original_entity_count': len(original_entities),
            'final_entity_count': len(final_entities),
            'duplicate_removal_rate': (len(original_entities) - len(final_entities)) / max(len(original_entities), 1),
            'entity_type_distribution': dict(type_distribution),
            'detection_method_distribution': dict(method_distribution),
            'source_counts': dict(source_counts),
            'confidence_statistics': {
                'mean': np.mean(confidences) if confidences else 0.0,
                'std': np.std(confidences) if confidences else 0.0,
                'min': min(confidences) if confidences else 0.0,
                'max': max(confidences) if confidences else 0.0,
                'median': np.median(confidences) if confidences else 0.0
            },
            'overlap_analysis': overlap_stats
        }
    
    def _analyze_overlap_patterns(self, entities: List[PHIEntity]) -> Dict:
        """Analyze overlap patterns in original entities."""
        overlap_counts = defaultdict(int)
        multi_source_entities = 0
        
        for i, entity1 in enumerate(entities):
            overlapping_sources = set()
            
            for j, entity2 in enumerate(entities):
                if i != j:
                    overlap_ratio = self._calculate_overlap_ratio(entity1, entity2)
                    if overlap_ratio >= self.overlap_threshold:
                        overlapping_sources.add(entity2.detection_method)
            
            if len(overlapping_sources) > 0:
                overlap_counts[len(overlapping_sources)] += 1
                if len(overlapping_sources) > 1:
                    multi_source_entities += 1
        
        return {
            'entities_with_overlaps': sum(overlap_counts.values()),
            'multi_source_entities': multi_source_entities,
            'overlap_distribution': dict(overlap_counts),
            'multi_source_rate': multi_source_entities / max(len(entities), 1)
        }
    
    def _empty_result(self) -> Dict:
        """Return empty result structure."""
        return {
            'entities': [],
            'total_entities': 0,
            'entity_types': [],
            'detection_methods': [],
            'statistics': {},
            'aggregation_metadata': {
                'original_entities': 0,
                'merged_entities': 0,
                'duplicate_removals': 0,
                'sources_processed': 0
            }
        }
    
    def filter_entities_by_confidence(self, entities: List[PHIEntity], 
                                     min_confidence: float) -> List[PHIEntity]:
        """Filter entities by minimum confidence threshold."""
        return [entity for entity in entities if entity.confidence >= min_confidence]
    
    def filter_entities_by_type(self, entities: List[PHIEntity], 
                               entity_types: List[str]) -> List[PHIEntity]:
        """Filter entities by specified types."""
        return [entity for entity in entities if entity.entity_type in entity_types]
    
    def get_entity_summary(self, entities: List[PHIEntity]) -> Dict:
        """Get summary statistics for entities."""
        if not entities:
            return {'total': 0, 'by_type': {}, 'by_method': {}, 'confidence_stats': {}}
        
        # Count by type
        type_counts = defaultdict(int)
        for entity in entities:
            type_counts[entity.entity_type] += 1
        
        # Count by detection method
        method_counts = defaultdict(int)
        for entity in entities:
            method_counts[entity.detection_method.value] += 1
        
        # Confidence statistics
        confidences = [entity.confidence for entity in entities]
        
        return {
            'total': len(entities),
            'by_type': dict(type_counts),
            'by_method': dict(method_counts),
            'confidence_stats': {
                'mean': np.mean(confidences),
                'std': np.std(confidences),
                'min': min(confidences),
                'max': max(confidences),
                'median': np.median(confidences)
            }
        }
