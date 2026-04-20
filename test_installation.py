#!/usr/bin/env python3
"""Quick installation and setup test for Bug Prioritization System."""

import sys
import subprocess
from pathlib import Path


def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    
    try:
        import numpy as np
        print("✓ numpy")
    except ImportError as e:
        print(f"✗ numpy: {e}")
        return False
    
    try:
        import pandas as pd
        print("✓ pandas")
    except ImportError as e:
        print(f"✗ pandas: {e}")
        return False
    
    try:
        import sklearn
        print("✓ scikit-learn")
    except ImportError as e:
        print(f"✗ scikit-learn: {e}")
        return False
    
    try:
        import torch
        print("✓ torch")
    except ImportError as e:
        print(f"✗ torch: {e}")
        return False
    
    try:
        import transformers
        print("✓ transformers")
    except ImportError as e:
        print(f"✗ transformers: {e}")
        return False
    
    try:
        import streamlit
        print("✓ streamlit")
    except ImportError as e:
        print(f"✗ streamlit: {e}")
        return False
    
    return True


def test_basic_functionality():
    """Test basic functionality of the bug prioritization system."""
    print("\nTesting basic functionality...")
    
    try:
        # Add src to path
        sys.path.append(str(Path(__file__).parent / 'src'))
        
        from src.config import get_default_config
        config = get_default_config()
        print("✓ Configuration system")
        
        from src.data.synthetic_data import generate_synthetic_bug_dataset
        dataset = generate_synthetic_bug_dataset(n_samples=100, random_seed=42)
        print("✓ Data generation")
        
        from src.models.bug_classifier import BaselineBugPrioritizer
        model = BaselineBugPrioritizer('tfidf_lr')
        model.fit(dataset['train'])
        prediction = model.predict("Test bug description")
        print("✓ Baseline model training and prediction")
        
        from src.eval.metrics import BugPrioritizationEvaluator
        evaluator = BugPrioritizationEvaluator()
        metrics = evaluator.evaluate_model(model, dataset['test'], "Test Model")
        print("✓ Model evaluation")
        
        return True
        
    except Exception as e:
        print(f"✗ Basic functionality test failed: {e}")
        return False


def main():
    """Main test function."""
    print("Bug Prioritization System - Installation Test")
    print("=" * 50)
    
    # Test imports
    if not test_imports():
        print("\n❌ Import test failed. Please install missing dependencies:")
        print("pip install -e .")
        return False
    
    # Test basic functionality
    if not test_basic_functionality():
        print("\n❌ Basic functionality test failed.")
        return False
    
    print("\n✅ All tests passed! The system is ready to use.")
    print("\nNext steps:")
    print("1. Run basic demo: python 0899.py")
    print("2. Launch interactive demo: python -m src.cli demo")
    print("3. Train models: python -m src.cli train --help")
    
    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
