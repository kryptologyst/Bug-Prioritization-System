# Bug Prioritization System

A research-focused bug prioritization system for application security and code quality analysis. This system automatically classifies bug reports by priority level using advanced NLP techniques and provides explainable predictions.

## DISCLAIMER

**This is a defensive research demonstration tool for educational purposes only.**
- Not intended for production security operations
- May contain inaccuracies and should not be used as a SOC tool
- Designed for research and learning about bug prioritization techniques
- No offensive capabilities or exploitation tools included

## Features

- **Advanced NLP Models**: BERT-based transformers for context-aware bug classification
- **Cost-Aware Prioritization**: Considers business impact and resolution costs
- **Explainable AI**: SHAP-based feature importance and rule evidence
- **Interactive Demo**: Streamlit-based web interface
- **Comprehensive Evaluation**: Business-relevant metrics and operational KPIs
- **Modern Architecture**: Clean, typed code with proper testing and documentation

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Bug-Prioritization-System.git
cd Bug-Prioritization-System

# Install dependencies
pip install -e .

# Install development dependencies (optional)
pip install -e ".[dev]"
```

### Basic Usage

```python
from src.models.bug_classifier import BugPrioritizer
from src.data.synthetic_data import generate_bug_dataset

# Generate synthetic dataset
dataset = generate_bug_dataset(n_samples=1000)

# Initialize and train model
prioritizer = BugPrioritizer()
prioritizer.fit(dataset['train'])

# Predict priority for new bug
bug_description = "Critical security vulnerability in authentication module"
priority = prioritizer.predict(bug_description)
print(f"Predicted priority: {priority}")
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run demo/app.py
```

## Dataset Schema

The system works with bug reports containing:

- **description**: Text description of the bug
- **priority**: Target priority level (Low, Medium, High, Critical)
- **category**: Bug category (Security, Performance, UI/UX, etc.)
- **severity**: Impact severity (1-5 scale)
- **affected_users**: Number of users affected
- **reproduction_steps**: Steps to reproduce the issue
- **environment**: Environment where bug occurs
- **reported_by**: Reporter identifier (hashed for privacy)
- **timestamp**: When bug was reported

### Data Privacy

- All personal identifiers are hashed or obfuscated
- IP addresses and usernames are anonymized
- No PII is stored in plain text
- Synthetic data generation for demonstration purposes

## Model Architecture

### Baseline Models
- **TF-IDF + Logistic Regression**: Fast, interpretable baseline
- **TF-IDF + Random Forest**: Ensemble method with feature importance
- **TF-IDF + XGBoost**: Gradient boosting with cost-aware learning

### Advanced Models
- **BERT-based Classifier**: Context-aware text understanding
- **Multi-task Learning**: Joint priority and category prediction
- **Cost-Sensitive Learning**: Incorporates business impact weights

### Feature Engineering
- Text embeddings (TF-IDF, BERT, sentence transformers)
- Metadata features (user count, environment, category)
- Temporal features (time since report, day of week)
- Cost features (estimated resolution effort)

## Evaluation Metrics

### Classification Metrics
- **Precision@K**: Precision for top-K predictions
- **AUCPR**: Area under precision-recall curve
- **F1-Score**: Balanced precision and recall
- **Calibration**: Reliability of probability estimates

### Business Metrics
- **Cost Reduction**: Estimated savings from proper prioritization
- **Time to Resolution**: Impact on resolution timelines
- **Alert Volume**: Number of high-priority alerts generated
- **False Positive Rate**: Incorrect high-priority classifications

### Operational Metrics
- **Prediction Latency**: Time to generate predictions
- **Model Drift**: Performance degradation over time
- **Human Agreement**: Correlation with expert annotations

## Configuration

The system uses YAML configuration files in `configs/`:

```yaml
# configs/default.yaml
model:
  name: "bert-base-uncased"
  max_length: 512
  batch_size: 16
  learning_rate: 2e-5
  num_epochs: 3

data:
  train_size: 0.7
  val_size: 0.15
  test_size: 0.15
  random_seed: 42

evaluation:
  metrics: ["precision", "recall", "f1", "aucpr"]
  cost_weights:
    critical: 10.0
    high: 5.0
    medium: 2.0
    low: 1.0
```

## API Usage

### REST API

```bash
# Start API server
uvicorn src.api.main:app --reload

# Predict bug priority
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"description": "App crashes on startup", "category": "Stability"}'
```

### Python API

```python
from src.api.client import BugPrioritizationClient

client = BugPrioritizationClient("http://localhost:8000")
result = client.predict_priority(
    description="Security vulnerability in login",
    category="Security"
)
```

## Development

### Code Quality

```bash
# Format code
black src tests

# Lint code
ruff check src tests

# Type checking
mypy src

# Run tests
pytest tests/
```

### Pre-commit Hooks

```bash
# Install pre-commit hooks
pre-commit install

# Run hooks manually
pre-commit run --all-files
```

## Limitations

- **Research Focus**: Not validated for production use
- **Synthetic Data**: Demonstrations use generated data
- **Limited Context**: May not capture all business nuances
- **Domain Specific**: Optimized for software development contexts
- **Privacy Constraints**: Limited by data anonymization requirements

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Citation

If you use this system in research, please cite:

```bibtex
@software{bug_prioritization_system,
  title={Bug Prioritization System: A Modern Approach to AppSec Quality Analysis},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Bug-Prioritization-System}
}
```
# Bug-Prioritization-System
