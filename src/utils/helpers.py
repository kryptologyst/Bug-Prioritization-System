"""Bug Prioritization System - Utility Functions."""

import torch
import numpy as np
import random
from typing import Any, Dict, List, Optional, Union
import logging
from pathlib import Path
import json
import pickle


def set_random_seeds(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Setup logging configuration."""
    log_level = getattr(logging, level.upper())
    
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


def save_json(data: Dict[str, Any], file_path: Union[str, Path]) -> None:
    """Save data to JSON file."""
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2, default=str)


def load_json(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Load data from JSON file."""
    with open(file_path, 'r') as f:
        return json.load(f)


def save_pickle(obj: Any, file_path: Union[str, Path]) -> None:
    """Save object to pickle file."""
    with open(file_path, 'wb') as f:
        pickle.dump(obj, f)


def load_pickle(file_path: Union[str, Path]) -> Any:
    """Load object from pickle file."""
    with open(file_path, 'rb') as f:
        return pickle.load(f)


def ensure_dir(path: Union[str, Path]) -> Path:
    """Ensure directory exists."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def format_time(seconds: float) -> str:
    """Format time in seconds to human readable format."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


def format_number(num: Union[int, float]) -> str:
    """Format number with appropriate units."""
    if num < 1000:
        return str(num)
    elif num < 1000000:
        return f"{num/1000:.1f}K"
    else:
        return f"{num/1000000:.1f}M"


def calculate_class_weights(labels: List[str]) -> Dict[str, float]:
    """Calculate class weights for imbalanced datasets."""
    from collections import Counter
    
    label_counts = Counter(labels)
    total_samples = len(labels)
    num_classes = len(label_counts)
    
    weights = {}
    for label, count in label_counts.items():
        weights[label] = total_samples / (num_classes * count)
    
    return weights


def validate_config(config: Dict[str, Any]) -> bool:
    """Validate configuration parameters."""
    required_keys = ['model', 'data', 'evaluation']
    
    for key in required_keys:
        if key not in config:
            logging.error(f"Missing required config key: {key}")
            return False
    
    # Validate model config
    model_config = config['model']
    if 'name' not in model_config:
        logging.error("Missing model name in config")
        return False
    
    # Validate data config
    data_config = config['data']
    if 'random_seed' not in data_config:
        logging.error("Missing random_seed in data config")
        return False
    
    return True


def get_model_size(model: torch.nn.Module) -> Dict[str, int]:
    """Get model size information."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params
    }


def log_model_info(model: torch.nn.Module, logger: logging.Logger) -> None:
    """Log model information."""
    size_info = get_model_size(model)
    
    logger.info(f"Model total parameters: {format_number(size_info['total_parameters'])}")
    logger.info(f"Model trainable parameters: {format_number(size_info['trainable_parameters'])}")
    logger.info(f"Model non-trainable parameters: {format_number(size_info['non_trainable_parameters'])}")


def create_progress_bar(total: int, desc: str = "Processing") -> Any:
    """Create progress bar for iterations."""
    try:
        from tqdm import tqdm
        return tqdm(total=total, desc=desc, unit="item")
    except ImportError:
        # Fallback to simple counter
        class SimpleProgress:
            def __init__(self, total, desc):
                self.total = total
                self.desc = desc
                self.current = 0
            
            def update(self, n=1):
                self.current += n
                if self.current % max(1, self.total // 10) == 0:
                    print(f"{self.desc}: {self.current}/{self.total}")
            
            def close(self):
                print(f"{self.desc}: Completed {self.current}/{self.total}")
        
        return SimpleProgress(total, desc)


def hash_text(text: str, algorithm: str = "sha256") -> str:
    """Hash text for privacy protection."""
    import hashlib
    
    if algorithm == "sha256":
        return hashlib.sha256(text.encode()).hexdigest()
    elif algorithm == "md5":
        return hashlib.md5(text.encode()).hexdigest()
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")


def anonymize_text(text: str, replace_with: str = "[REDACTED]") -> str:
    """Anonymize text by replacing sensitive patterns."""
    import re
    
    # Common patterns to anonymize
    patterns = [
        (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]'),
        (r'\b(?:\d{1,3}\.){3}\d{1,3}\b', '[IP_ADDRESS]'),
        (r'\b\d{4}-\d{2}-\d{2}\b', '[DATE]'),
        (r'\b[A-Z]{2,}\b', '[ACRONYM]'),  # Simple acronym detection
    ]
    
    anonymized = text
    for pattern, replacement in patterns:
        anonymized = re.sub(pattern, replacement, anonymized)
    
    return anonymized


def calculate_text_similarity(text1: str, text2: str, method: str = "jaccard") -> float:
    """Calculate similarity between two texts."""
    if method == "jaccard":
        set1 = set(text1.lower().split())
        set2 = set(text2.lower().split())
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        return intersection / union if union > 0 else 0.0
    else:
        raise ValueError(f"Unsupported similarity method: {method}")


def extract_keywords(text: str, top_k: int = 10) -> List[str]:
    """Extract top keywords from text."""
    from collections import Counter
    import re
    
    # Simple keyword extraction
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    
    # Remove common stop words
    stop_words = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 'its', 'may', 'new', 'now', 'old', 'see', 'two', 'who', 'boy', 'did', 'she', 'use', 'way', 'will', 'with', 'this', 'that', 'have', 'been', 'from', 'they', 'know', 'want', 'been', 'good', 'much', 'some', 'time', 'very', 'when', 'come', 'here', 'just', 'like', 'long', 'make', 'many', 'over', 'such', 'take', 'than', 'them', 'well', 'were'}
    
    filtered_words = [word for word in words if word not in stop_words]
    
    # Count word frequencies
    word_counts = Counter(filtered_words)
    
    return [word for word, count in word_counts.most_common(top_k)]


def validate_bug_description(description: str, min_length: int = 10) -> bool:
    """Validate bug description format."""
    if not description or not isinstance(description, str):
        return False
    
    if len(description.strip()) < min_length:
        return False
    
    # Check for suspicious patterns (basic validation)
    suspicious_patterns = [
        r'<script.*?>',
        r'javascript:',
        r'data:text/html',
    ]
    
    import re
    for pattern in suspicious_patterns:
        if re.search(pattern, description, re.IGNORECASE):
            return False
    
    return True


def format_priority_score(score: float) -> str:
    """Format priority score for display."""
    if score >= 0.8:
        return "🔴 Critical"
    elif score >= 0.6:
        return "🟠 High"
    elif score >= 0.4:
        return "🟡 Medium"
    else:
        return "🟢 Low"


def create_summary_stats(data: List[Any], field: str) -> Dict[str, Any]:
    """Create summary statistics for a field."""
    import statistics
    
    values = [getattr(item, field, None) for item in data if hasattr(item, field)]
    
    if not values:
        return {}
    
    return {
        'count': len(values),
        'mean': statistics.mean(values),
        'median': statistics.median(values),
        'min': min(values),
        'max': max(values),
        'std': statistics.stdev(values) if len(values) > 1 else 0
    }
