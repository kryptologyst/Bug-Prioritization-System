"""Bug Prioritization System - Main Configuration."""

from dataclasses import dataclass
from typing import Dict, List, Optional
from omegaconf import OmegaConf
import yaml
from pathlib import Path


@dataclass
class ModelConfig:
    """Model configuration parameters."""
    name: str = "bert-base-uncased"
    max_length: int = 512
    batch_size: int = 16
    learning_rate: float = 2e-5
    num_epochs: int = 3
    dropout: float = 0.1
    weight_decay: float = 0.01


@dataclass
class DataConfig:
    """Data configuration parameters."""
    train_size: float = 0.7
    val_size: float = 0.15
    test_size: float = 0.15
    random_seed: int = 42
    max_samples: Optional[int] = None
    min_description_length: int = 10


@dataclass
class EvaluationConfig:
    """Evaluation configuration parameters."""
    metrics: List[str] = None
    cost_weights: Dict[str, float] = None
    threshold_optimization: bool = True
    cross_validation_folds: int = 5
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ["precision", "recall", "f1", "aucpr", "precision_at_k"]
        if self.cost_weights is None:
            self.cost_weights = {
                "critical": 10.0,
                "high": 5.0,
                "medium": 2.0,
                "low": 1.0
            }


@dataclass
class Config:
    """Main configuration class."""
    model: ModelConfig
    data: DataConfig
    evaluation: EvaluationConfig
    device: str = "auto"
    log_level: str = "INFO"
    output_dir: str = "outputs"
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "Config":
        """Load configuration from YAML file."""
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(
            model=ModelConfig(**config_dict.get("model", {})),
            data=DataConfig(**config_dict.get("data", {})),
            evaluation=EvaluationConfig(**config_dict.get("evaluation", {})),
            device=config_dict.get("device", "auto"),
            log_level=config_dict.get("log_level", "INFO"),
            output_dir=config_dict.get("output_dir", "outputs")
        )
    
    def to_yaml(self, output_path: str) -> None:
        """Save configuration to YAML file."""
        config_dict = {
            "model": self.model.__dict__,
            "data": self.data.__dict__,
            "evaluation": self.evaluation.__dict__,
            "device": self.device,
            "log_level": self.log_level,
            "output_dir": self.output_dir
        }
        
        with open(output_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)


def get_default_config() -> Config:
    """Get default configuration."""
    return Config(
        model=ModelConfig(),
        data=DataConfig(),
        evaluation=EvaluationConfig()
    )
