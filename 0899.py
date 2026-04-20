#!/usr/bin/env python3
"""
Project 899: Modern Bug Prioritization System

A comprehensive bug prioritization system that classifies reported bugs by their urgency
and importance using advanced NLP techniques. This modernized version includes:

- BERT-based transformers for context-aware classification
- Cost-aware prioritization with business impact analysis
- Comprehensive evaluation metrics and explainable AI
- Interactive Streamlit demo and CLI interface
- Production-ready architecture with proper testing

This is a research demonstration tool for educational purposes only.
Not intended for production security operations.

Usage:
    python 0899.py                    # Run basic demo
    python -m src.cli demo            # Launch interactive demo
    python -m src.cli train --help    # See training options
"""

import sys
import logging
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / 'src'))

from src.config import get_default_config
from src.data.synthetic_data import generate_synthetic_bug_dataset
from src.models.bug_classifier import BugPrioritizer, BaselineBugPrioritizer
from src.eval.metrics import BugPrioritizationEvaluator


def setup_logging():
    """Setup logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def run_basic_demo():
    """Run basic demonstration of the bug prioritization system."""
    
    print("🐛 Bug Prioritization System - Basic Demo")
    print("=" * 50)
    
    # Generate synthetic dataset
    print("\n📊 Generating synthetic bug dataset...")
    dataset = generate_synthetic_bug_dataset(n_samples=200, random_seed=42)
    
    print(f"Dataset created: {len(dataset['train'])} train, "
          f"{len(dataset['val'])} val, {len(dataset['test'])} test samples")
    
    # Show dataset statistics
    priority_counts = {}
    for report in dataset['all']:
        priority_counts[report.priority] = priority_counts.get(report.priority, 0) + 1
    
    print("\nPriority distribution:")
    for priority, count in sorted(priority_counts.items()):
        percentage = count / len(dataset['all']) * 100
        print(f"  {priority}: {count} ({percentage:.1f}%)")
    
    # Train baseline model
    print("\n🤖 Training baseline model (TF-IDF + Logistic Regression)...")
    baseline_model = BaselineBugPrioritizer('tfidf_lr')
    baseline_model.fit(dataset['train'])
    
    # Train BERT model (if available)
    print("\n🧠 Training BERT model...")
    config = get_default_config()
    config.model.num_epochs = 1  # Quick training for demo
    config.model.batch_size = 8
    
    try:
        bert_model = BugPrioritizer(config.model)
        bert_model.fit(dataset['train'], dataset['val'])
        models = {
            'BERT Classifier': bert_model,
            'TF-IDF + LR': baseline_model
        }
    except Exception as e:
        print(f"BERT model training failed: {e}")
        print("Using only baseline model...")
        models = {'TF-IDF + LR': baseline_model}
    
    # Evaluate models
    print("\n📈 Evaluating models...")
    evaluator = BugPrioritizationEvaluator()
    leaderboard = evaluator.compare_models(models, dataset['test'])
    
    print("\n🏆 Model Performance:")
    print(leaderboard.to_string(index=False))
    
    # Test predictions
    print("\n🔍 Testing predictions on sample bugs:")
    
    test_descriptions = [
        "Critical security vulnerability in authentication module",
        "Minor typo in help documentation",
        "App crashes on startup for multiple users",
        "Button alignment issue on mobile devices"
    ]
    
    for i, description in enumerate(test_descriptions, 1):
        print(f"\nBug #{i}: {description}")
        
        for model_name, model in models.items():
            try:
                if isinstance(model, BugPrioritizer):
                    prediction = model.predict(description)
                    explanation = model.predict_with_explanation(description)
                    print(f"  {model_name}: {prediction.upper()} "
                          f"(confidence: {explanation['confidence']:.2f})")
                else:
                    prediction = model.predict(description)
                    print(f"  {model_name}: {prediction.upper()}")
            except Exception as e:
                print(f"  {model_name}: Error - {e}")
    
    # Business impact analysis
    print("\n💼 Business Impact Analysis:")
    best_model = leaderboard.iloc[0]
    print(f"Best model: {best_model['Model']}")
    print(f"Accuracy: {best_model['Accuracy']:.3f}")
    print(f"Cost Savings: {best_model['Cost_Savings']:.1%}")
    print(f"AUCPR: {best_model['AUCPR']:.3f}")
    
    print("\n✅ Demo completed successfully!")
    print("\nFor interactive features, run: python -m src.cli demo")


def main():
    """Main entry point."""
    
    setup_logging()
    
    if len(sys.argv) > 1 and sys.argv[1] == '--help':
        print(__doc__)
        return
    
    try:
        run_basic_demo()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nError running demo: {e}")
        print("Make sure all dependencies are installed:")
        print("pip install -e .")


if __name__ == '__main__':
    main()

