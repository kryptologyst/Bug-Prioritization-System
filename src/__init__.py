"""Bug Prioritization System - Main Package."""

__version__ = "1.0.0"
__author__ = "Security Research Team"
__email__ = "research@example.com"

from .config import Config, get_default_config
from .data.synthetic_data import generate_synthetic_bug_dataset, BugReport, BugDataset
from .models.bug_classifier import BugPrioritizer, BaselineBugPrioritizer
from .eval.metrics import BugPrioritizationEvaluator, EvaluationMetrics

__all__ = [
    'Config',
    'get_default_config',
    'generate_synthetic_bug_dataset',
    'BugReport',
    'BugDataset',
    'BugPrioritizer',
    'BaselineBugPrioritizer',
    'BugPrioritizationEvaluator',
    'EvaluationMetrics'
]
