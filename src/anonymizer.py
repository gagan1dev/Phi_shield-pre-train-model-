"""
Anonymization Layer

Supports multiple anonymization strategies: redaction, masking, and surrogate generation.
Handles different PHI entity types with customizable anonymization approaches.
"""

import re
import logging
from typing import Dict, List, Optional, Tuple, Union
from faker import Faker
import random
from datetime import datetime, timedelta
from enum import Enum

logger = logging.getLogger(__name__)

class AnonymizationStrategy(Enum):
    """Anonymization strategy types."""
    REDACTION = "redaction"
    MASKING = "masking"
    PSEUDONYMIZATION = "pseudonymization"
    GENERALIZATION = "generalization"

class Anonymizer:
    """Handles PHI anonymization with multiple strategies."""
    
    def __init__(self, config: Dict = None):
        """
        Initialize anonymizer with configuration.
        
        Args:
            config: Configuration for anonymization strategies
        """
        self.config = config if config is not None else self._default_config()
        self.faker = Faker(self.config.get('locale', 'en_US'))
        
        # Initialize surrogates for consistency
        self.surrogate_mappings = {}
        self.used_surrogates = set()
        
        # Entity-specific configurations
        self.entity_configs = self.config.get('entity_configs', {})
        
    def _default_config(self) -> Dict:
        """Default configuration for anonymization."""
        return {
            'default_strategy': AnonymizationStrategy.REDACTION,
            'masking_char': '*',
            'locale': 'en_US',
            'preserve_format': True,
            'entity_configs': {
                'PATIENT_NAME': {
                    'strategy': AnonymizationStrategy.REDACTION,
                    'replacement': '[NAME]'
                },
                'DOCTOR_NAME': {
                    'strategy': AnonymizationStrategy.REDACTION,
                    'replacement': '[DOCTOR]'
                },
                'PHONE': {
                    'strategy': AnonymizationStrategy.MASKING,
                    'mask_pattern': '***-***-####'
                },
                'EMAIL': {
                    'strategy': AnonymizationStrategy.PSEUDONYMIZATION,
                    'domain': 'example.com'
                },
                'ADDRESS': {
                    'strategy': AnonymizationStrategy.GENERALIZATION,
                    'replacement': '[ADDRESS]'
                },
                'DATE': {
                    'strategy': AnonymizationStrategy.GENERALIZATION,
                    'replacement': '[DATE]',
                    'preserve_year': False
                },
                'HOSPITAL_ID': {
                    'strategy': AnonymizationStrategy.PSEUDONYMIZATION,
                    'format': 'ID{:06d}'
                },
                'ORGANIZATION': {
                    'strategy': AnonymizationStrategy.REDACTION,
                    'replacement': '[ORGANIZATION]'
                },
                'SSN': {
                    'strategy': AnonymizationStrategy.MASKING,
                    'mask_pattern': '***-**-####'
                },
                'LICENSE_NUMBER': {
                    'strategy': AnonymizationStrategy.MASKING,
                    'mask_pattern': '****-****-****'
                }
            }
        }
    
    def anonymize_text(self, text: str, phi_entities: List[Dict], 
                      strategy: AnonymizationStrategy = None) -> Dict:
        """
        Anonymize text containing PHI entities.
        
        Args:
            text: Original text containing PHI
            phi_entities: List of PHI entities with positions
            strategy: Override strategy (optional)
            
        Returns:
            Dictionary containing anonymized text and metadata
        """
        if not phi_entities:
            return {
                'original_text': text,
                'anonymized_text': text,
                'anonymizations': [],
                'statistics': {'total_anonymizations': 0}
            }
        
        # Sort entities by start position (Forward order for straightforward delta tracking)
        sorted_entities = sorted(phi_entities, key=lambda x: x['start'])
        
        anonymized_text = text
        anonymizations = []
        delta = 0  # Track cumulative offset shifts
        
        for entity in sorted_entities:
            entity_strategy = strategy or self._get_entity_strategy(entity['entity_type'])
            
            anonymization = self._anonymize_entity(
                text, entity, entity_strategy
            )
            
            if anonymization:
                start, end = entity['start'], entity['end']
                replacement = anonymization['replacement']
                
                # Calculate coordinates in the evolving anonymized_text
                anonymized_start = start + delta
                anonymized_end = anonymized_start + len(replacement)
                
                # Apply replacement to the current state of anonymized_text
                prefix = anonymized_text[:anonymized_start]
                # Note: end + delta is the current position of the original 'end'
                suffix = anonymized_text[end + delta:]
                
                anonymized_text = prefix + replacement + suffix
                
                # Update delta for all subsequent entities
                delta += (len(replacement) - (end - start))
                
                # Record the precise positions in the final text
                anonymization['anonymized_start'] = anonymized_start
                anonymization['anonymized_end'] = anonymized_end
                
                anonymizations.append(anonymization)
        
        # Sort anonymizations by their position in the final text for easy UI rendering
        anonymizations.sort(key=lambda x: x['anonymized_start'])
        
        # Generate statistics
        statistics = self._generate_anonymization_statistics(anonymizations)
        
        return {
            'original_text': text,
            'anonymized_text': anonymized_text,
            'anonymizations': anonymizations,
            'statistics': statistics
        }
    
    def _get_entity_strategy(self, entity_type: str) -> AnonymizationStrategy:
        """Get anonymization strategy for entity type."""
        entity_config = self.entity_configs.get(entity_type, {})
        return entity_config.get('strategy', self.config['default_strategy'])
    
    def _anonymize_entity(self, text: str, entity: Dict, 
                         strategy: AnonymizationStrategy) -> Optional[Dict]:
        """Anonymize a single PHI entity."""
        entity_type = entity['entity_type']
        entity_text = entity['text']
        start, end = entity['start'], entity['end']
        confidence = entity.get('confidence', 0.0)

        try:
            # ── Age Generalization ── Always replace exact age with a decade range.
            # e.g. "45 year old" / "Age: 45" → "40-50 years"
            if entity_type == 'AGE':
                age_match = re.search(r'\b(\d{1,3})\b', entity_text)
                if age_match:
                    age_val = int(age_match.group(1))
                    decade_low = (age_val // 10) * 10
                    decade_high = decade_low + 10
                    age_range = f"{decade_low}-{decade_high} years"
                else:
                    age_range = '[AGE_RANGE]'
                return {
                    'original_text': entity_text,
                    'replacement': age_range,
                    'start': start,
                    'end': end,
                    'entity_type': entity_type,
                    'strategy': 'generalization',
                    'confidence': confidence
                }

            if strategy == AnonymizationStrategy.REDACTION:
                return self._redact_entity(entity_type, entity_text, start, end)

            elif strategy == AnonymizationStrategy.MASKING:
                return self._mask_entity(entity_type, entity_text, start, end)

            elif strategy == AnonymizationStrategy.PSEUDONYMIZATION:
                return self._generate_pseudonym(entity_type, entity_text, start, end)

            elif strategy == AnonymizationStrategy.GENERALIZATION:
                return self._generalize_entity(entity_type, entity_text, start, end)

            else:
                logger.warning(f"Unknown anonymization strategy: {strategy}")
                return None

        except Exception as e:
            logger.error(f"Error anonymizing entity {entity_type}: {e}")
            return None

    
    def _redact_entity(self, entity_type: str, text: str, 
                      start: int, end: int) -> Dict:
        """Redact entity with replacement tag."""
        entity_config = self.entity_configs.get(entity_type, {})
        replacement = entity_config.get('replacement', '***')
        
        return {
            'original_text': text,
            'replacement': replacement,
            'start': start,
            'end': end,
            'entity_type': entity_type,
            'strategy': AnonymizationStrategy.REDACTION.value,
            'confidence': 1.0
        }
    
    def _mask_entity(self, entity_type: str, text: str, 
                    start: int, end: int) -> Dict:
        """Mask entity while preserving format."""
        entity_config = self.entity_configs.get(entity_type, {})
        mask_pattern = entity_config.get('mask_pattern')
        masking_char = self.config.get('masking_char', '*')
        
        if mask_pattern:
            # Use pattern-based masking
            replacement = self._apply_mask_pattern(text, mask_pattern, masking_char)
        else:
            # Default: mask all but first and last characters
            if len(text) <= 2:
                replacement = masking_char * len(text)
            else:
                replacement = text[0] + masking_char * (len(text) - 2) + text[-1]
        
        return {
            'original_text': text,
            'replacement': replacement,
            'start': start,
            'end': end,
            'entity_type': entity_type,
            'strategy': AnonymizationStrategy.MASKING.value,
            'confidence': 0.9
        }
    
    def _apply_mask_pattern(self, text: str, pattern: str, 
                           masking_char: str) -> str:
        """Apply masking pattern to text."""
        # Simple pattern matching
        # '#' means preserve character, '*' means mask
        result = []
        pattern_index = 0
        
        for char in text:
            if pattern_index < len(pattern):
                pattern_char = pattern[pattern_index]
                if pattern_char == '#':
                    result.append(char)
                else:
                    result.append(masking_char)
                pattern_index += 1
            else:
                # Default to masking if pattern is shorter
                result.append(masking_char)
        
        return ''.join(result)
    
    def _generate_pseudonym(self, entity_type: str, text: str, 
                           start: int, end: int) -> Dict:
        """Generate realistic pseudonym for entity."""
        entity_config = self.entity_configs.get(entity_type, {})
        
        # Check if we already have a pseudonym for this original value
        surrogate_key = f"{entity_type}:{text}"
        if surrogate_key in self.surrogate_mappings:
            replacement = self.surrogate_mappings[surrogate_key]
        else:
            replacement = self._create_new_pseudonym(entity_type, entity_config)
            self.surrogate_mappings[surrogate_key] = replacement
        
        return {
            'original_text': text,
            'replacement': replacement,
            'start': start,
            'end': end,
            'entity_type': entity_type,
            'strategy': AnonymizationStrategy.PSEUDONYMIZATION.value,
            'confidence': 0.8,
            'is_pseudonym': True
        }
    
    def _create_new_pseudonym(self, entity_type: str, 
                            entity_config: Dict) -> str:
        """Create a new pseudonym value for entity type."""
        if entity_type == 'PHONE':
            # Generate realistic phone number
            return self.faker.phone_number()
        
        elif entity_type == 'EMAIL':
            # Generate email with specific domain
            domain = entity_config.get('domain', 'example.com')
            username = self.faker.user_name()
            return f"{username}@{domain}"
        
        elif entity_type == 'HOSPITAL_ID':
            # Generate ID in specified format
            format_str = entity_config.get('format', 'ID{:06d}')
            id_num = random.randint(1, 999999)
            return format_str.format(id_num)
        
        elif entity_type == 'DATE':
            # Generate date within reasonable range
            start_date = datetime.now() - timedelta(days=365*10)
            end_date = datetime.now()
            random_date = start_date + timedelta(
                days=random.randint(0, (end_date - start_date).days)
            )
            return random_date.strftime('%m/%d/%Y')
        
        elif entity_type in ['PATIENT_NAME', 'DOCTOR_NAME']:
            # Generate realistic name
            return self.faker.name()
        
        elif entity_type == 'ADDRESS':
            # Generate realistic address
            return f"{self.faker.street_address()}, {self.faker.city()}, {self.faker.state_abbr()}"
        
        elif entity_type == 'ORGANIZATION':
            # Generate realistic organization name
            return self.faker.company()
        
        else:
            # Default surrogate
            return f"[SURROGATE-{entity_type}]"
    
    def _generalize_entity(self, entity_type: str, text: str, 
                          start: int, end: int) -> Dict:
        """Generalize entity to broader category."""
        entity_config = self.entity_configs.get(entity_type, {})
        
        if entity_type in ['DATE', 'DEATH_DATE']:
            # Date generalization: Extract year and convert to decade (e.g., 1990s)
            year_match = re.search(r'\b(19|20)\d{2}\b', text)
            if year_match:
                year = int(year_match.group())
                decade = (year // 10) * 10
                replacement = f"{decade}s"
            else:
                replacement = "[DATE]"
        
        elif entity_type in ['PATIENT_NAME', 'DOCTOR_NAME', 'NAME']:
            # Generalize to a neutral category
            replacement = "Health Consumer"
        
        elif entity_type in ['ADDRESS', 'LOCATION', 'CITY', 'STATE']:
            # Address generalization
            replacement = "Regional Location"
            
        elif entity_type in ['ORGANIZATION', 'HOSPITAL']:
            # Generalize to facility category
            replacement = "Medical Facility"
        
        elif entity_type == 'AGE':
            # Specialized age generalization: 85+ becomes 80+, others become decades
            age_match = re.search(r'\b(\d{1,3})\b', text)
            if age_match:
                try:
                    age = int(age_match.group())
                    if age >= 85:
                        replacement = "80+"
                    else:
                        decade = (age // 10) * 10
                        replacement = f"{decade}s"
                except:
                    replacement = "[AGE]"
            else:
                replacement = "[AGE]"
        
        else:
            # Default generalization
            replacement = entity_config.get('replacement', f'[{entity_type}]')
        
        return {
            'original_text': text,
            'replacement': replacement,
            'start': start,
            'end': end,
            'entity_type': entity_type,
            'strategy': AnonymizationStrategy.GENERALIZATION.value,
            'confidence': 0.7
        }
    
    def _generate_anonymization_statistics(self, anonymizations: List[Dict]) -> Dict:
        """Generate statistics about anonymization process."""
        if not anonymizations:
            return {'total_anonymizations': 0}
        
        # Count by strategy
        strategy_counts = {}
        for anon in anonymizations:
            strategy = anon['strategy']
            strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
        
        # Count by entity type
        type_counts = {}
        for anon in anonymizations:
            entity_type = anon['entity_type']
            type_counts[entity_type] = type_counts.get(entity_type, 0) + 1
        
        # Average confidence
        confidences = [anon.get('confidence', 0.0) for anon in anonymizations]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return {
            'total_anonymizations': len(anonymizations),
            'strategy_distribution': strategy_counts,
            'entity_type_distribution': type_counts,
            'average_confidence': avg_confidence,
            'surrogates_generated': len(self.surrogate_mappings)
        }
    
    def anonymize_batch(self, texts: List[str], 
                       phi_entities_list: List[List[Dict]]) -> List[Dict]:
        """Anonymize multiple texts in batch."""
        if len(texts) != len(phi_entities_list):
            raise ValueError("Texts and PHI entities lists must have same length")
        
        results = []
        for text, phi_entities in zip(texts, phi_entities_list):
            result = self.anonymize_text(text, phi_entities)
            results.append(result)
        
        return results
    
    def get_surrogate_mappings(self) -> Dict:
        """Get all surrogate mappings for reproducibility."""
        return self.surrogate_mappings.copy()
    
    def set_surrogate_mappings(self, mappings: Dict):
        """Set surrogate mappings for consistent anonymization."""
        self.surrogate_mappings = mappings.copy()
    
    def reset_surrogates(self):
        """Reset all surrogate mappings."""
        self.surrogate_mappings.clear()
        self.used_surrogates.clear()
    
    def evaluate_anonymization_quality(self, original_text: str, 
                                      anonymized_text: str,
                                      phi_entities: List[Dict]) -> Dict:
        """Evaluate the quality of anonymization."""
        # Check if all PHI entities were anonymized
        remaining_phi = []
        for entity in phi_entities:
            start, end = entity['start'], entity['end']
            if start < len(anonymized_text) and end <= len(anonymized_text):
                remaining_text = anonymized_text[start:end]
                if remaining_text == entity['text']:
                    remaining_phi.append(entity)
        
        # Calculate metrics
        total_entities = len(phi_entities)
        anonymized_entities = total_entities - len(remaining_phi)
        coverage_rate = anonymized_entities / total_entities if total_entities > 0 else 1.0
        
        # Text similarity (should be lower for good anonymization)
        similarity = self._calculate_text_similarity(original_text, anonymized_text)
        
        # Format preservation
        format_preservation = self._evaluate_format_preservation(
            original_text, anonymized_text, phi_entities
        )
        
        return {
            'total_entities': total_entities,
            'anonymized_entities': anonymized_entities,
            'remaining_phi': remaining_phi,
            'coverage_rate': coverage_rate,
            'text_similarity': similarity,
            'format_preservation': format_preservation,
            'quality_score': (coverage_rate + format_preservation) / 2
        }
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate simple text similarity metric."""
        # Simple character-based similarity
        common_chars = set(text1) & set(text2)
        total_chars = set(text1) | set(text2)
        
        if not total_chars:
            return 1.0
        
        return len(common_chars) / len(total_chars)
    
    def _evaluate_format_preservation(self, original: str, anonymized: str,
                                    phi_entities: List[Dict]) -> float:
        """Evaluate how well the original format was preserved."""
        # Check line structure preservation
        original_lines = original.split('\n')
        anonymized_lines = anonymized.split('\n')
        
        if len(original_lines) != len(anonymized_lines):
            return 0.5  # Penalty for structure change
        
        # Check word count preservation (excluding PHI)
        original_words = original.split()
        anonymized_words = anonymized.split()
        
        word_ratio = len(anonymized_words) / len(original_words) if original_words else 1.0
        
        # Good format preservation should maintain similar word count
        if 0.8 <= word_ratio <= 1.2:
            return 1.0
        else:
            return max(0.0, 1.0 - abs(word_ratio - 1.0))
    
    def export_anonymization_report(self, results: List[Dict]) -> Dict:
        """Export comprehensive anonymization report."""
        if not results:
            return {'summary': 'No anonymization results to report'}
        
        total_texts = len(results)
        total_anonymizations = sum(len(r['anonymizations']) for r in results)
        
        # Aggregate statistics
        all_strategies = {}
        all_entity_types = {}
        
        for result in results:
            stats = result['statistics']
            
            # Strategy distribution
            for strategy, count in stats.get('strategy_distribution', {}).items():
                all_strategies[strategy] = all_strategies.get(strategy, 0) + count
            
            # Entity type distribution
            for entity_type, count in stats.get('entity_type_distribution', {}).items():
                all_entity_types[entity_type] = all_entity_types.get(entity_type, 0) + count
        
        return {
            'summary': {
                'total_texts_processed': total_texts,
                'total_anonymizations': total_anonymizations,
                'avg_anonymizations_per_text': total_anonymizations / total_texts,
                'surrogates_generated': len(self.surrogate_mappings)
            },
            'strategy_distribution': all_strategies,
            'entity_type_distribution': all_entity_types,
            'surrogate_mappings': self.surrogate_mappings
        }
