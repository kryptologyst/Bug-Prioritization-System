"""Bug Prioritization System - Test Suite."""

import pytest
import torch
import numpy as np
from pathlib import Path
import tempfile
import shutil

from src.config import Config, get_default_config
from src.data.synthetic_data import generate_synthetic_bug_dataset, BugReport, BugDataset
from src.models.bug_classifier import BugPrioritizer, BaselineBugPrioritizer
from src.eval.metrics import BugPrioritizationEvaluator


class TestConfig:
    """Test configuration management."""
    
    def test_default_config(self):
        """Test default configuration creation."""
        config = get_default_config()
        assert config.model.name == "bert-base-uncased"
        assert config.data.random_seed == 42
        assert config.evaluation.cost_weights['critical'] == 10.0
    
    def test_config_from_yaml(self):
        """Test configuration loading from YAML."""
        config = get_default_config()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            config.to_yaml(f.name)
            loaded_config = Config.from_yaml(f.name)
            
        assert loaded_config.model.name == config.model.name
        assert loaded_config.data.random_seed == config.data.random_seed


class TestDataGeneration:
    """Test synthetic data generation."""
    
    def test_generate_dataset(self):
        """Test dataset generation."""
        dataset = generate_synthetic_bug_dataset(n_samples=100, random_seed=42)
        
        assert 'train' in dataset
        assert 'val' in dataset
        assert 'test' in dataset
        assert 'all' in dataset
        
        assert len(dataset['all']) == 100
        assert len(dataset['train']) + len(dataset['val']) + len(dataset['test']) == 100
    
    def test_bug_report_structure(self):
        """Test bug report data structure."""
        dataset = generate_synthetic_bug_dataset(n_samples=10)
        report = dataset['all'][0]
        
        assert isinstance(report.description, str)
        assert report.priority in ['critical', 'high', 'medium', 'low']
        assert report.category in ['Security', 'Performance', 'UI/UX', 'Stability', 'Functionality']
        assert 1 <= report.severity <= 5
        assert report.affected_users >= 0
    
    def test_dataset_splits(self):
        """Test dataset splitting."""
        dataset = generate_synthetic_bug_dataset(n_samples=1000, random_seed=42)
        
        # Check split proportions
        train_ratio = len(dataset['train']) / len(dataset['all'])
        val_ratio = len(dataset['val']) / len(dataset['all'])
        test_ratio = len(dataset['test']) / len(dataset['all'])
        
        assert 0.6 <= train_ratio <= 0.8  # Should be around 0.7
        assert 0.1 <= val_ratio <= 0.2   # Should be around 0.15
        assert 0.1 <= test_ratio <= 0.2  # Should be around 0.15


class TestModels:
    """Test bug prioritization models."""
    
    @pytest.fixture
    def sample_dataset(self):
        """Create sample dataset for testing."""
        return generate_synthetic_bug_dataset(n_samples=50, random_seed=42)
    
    def test_baseline_model_training(self, sample_dataset):
        """Test baseline model training."""
        model = BaselineBugPrioritizer('tfidf_lr')
        metrics = model.fit(sample_dataset['train'])
        
        assert model.is_fitted
        assert 'method' in metrics
        assert metrics['method'] == 'tfidf_lr'
    
    def test_baseline_model_prediction(self, sample_dataset):
        """Test baseline model prediction."""
        model = BaselineBugPrioritizer('tfidf_lr')
        model.fit(sample_dataset['train'])
        
        # Test single prediction
        prediction = model.predict("Critical security vulnerability")
        assert prediction in ['critical', 'high', 'medium', 'low']
        
        # Test batch prediction
        predictions = model.predict([
            "Critical security vulnerability",
            "Minor typo in documentation"
        ])
        assert len(predictions) == 2
        assert all(p in ['critical', 'high', 'medium', 'low'] for p in predictions)
    
    def test_baseline_model_probabilities(self, sample_dataset):
        """Test baseline model probability prediction."""
        model = BaselineBugPrioritizer('tfidf_lr')
        model.fit(sample_dataset['train'])
        
        probabilities = model.predict_proba("Critical security vulnerability")
        assert probabilities.shape[0] == 1  # Single sample
        assert np.allclose(np.sum(probabilities), 1.0)  # Probabilities sum to 1
    
    @pytest.mark.slow
    def test_bert_model_training(self, sample_dataset):
        """Test BERT model training (slow test)."""
        config = get_default_config()
        config.model.num_epochs = 1  # Quick training for test
        config.model.batch_size = 4
        
        model = BugPrioritizer(config.model)
        metrics = model.fit(sample_dataset['train'], sample_dataset['val'])
        
        assert model.is_fitted
        assert 'final_train_loss' in metrics
    
    @pytest.mark.slow
    def test_bert_model_prediction(self, sample_dataset):
        """Test BERT model prediction (slow test)."""
        config = get_default_config()
        config.model.num_epochs = 1
        config.model.batch_size = 4
        
        model = BugPrioritizer(config.model)
        model.fit(sample_dataset['train'], sample_dataset['val'])
        
        # Test single prediction
        prediction = model.predict("Critical security vulnerability")
        assert prediction in ['critical', 'high', 'medium', 'low']
        
        # Test prediction with explanation
        explanation = model.predict_with_explanation("Critical security vulnerability")
        assert 'predicted_priority' in explanation
        assert 'confidence' in explanation
        assert 'matched_keywords' in explanation
        assert 'cost_weight' in explanation


class TestEvaluation:
    """Test evaluation metrics."""
    
    @pytest.fixture
    def sample_dataset(self):
        """Create sample dataset for testing."""
        return generate_synthetic_bug_dataset(n_samples=100, random_seed=42)
    
    def test_evaluator_initialization(self):
        """Test evaluator initialization."""
        evaluator = BugPrioritizationEvaluator()
        assert evaluator.cost_weights['critical'] == 10.0
        assert evaluator.business_impact['critical'] == 100.0
    
    def test_baseline_model_evaluation(self, sample_dataset):
        """Test baseline model evaluation."""
        model = BaselineBugPrioritizer('tfidf_lr')
        model.fit(sample_dataset['train'])
        
        evaluator = BugPrioritizationEvaluator()
        metrics = evaluator.evaluate_model(model, sample_dataset['test'], "Test Model")
        
        assert metrics.accuracy >= 0.0
        assert metrics.accuracy <= 1.0
        assert metrics.auc_pr >= 0.0
        assert metrics.auc_pr <= 1.0
        assert metrics.cost_savings >= 0.0
    
    def test_model_comparison(self, sample_dataset):
        """Test model comparison."""
        models = {
            'TF-IDF + LR': BaselineBugPrioritizer('tfidf_lr'),
            'TF-IDF + RF': BaselineBugPrioritizer('tfidf_rf')
        }
        
        # Train models
        for model in models.values():
            model.fit(sample_dataset['train'])
        
        evaluator = BugPrioritizationEvaluator()
        leaderboard = evaluator.compare_models(models, sample_dataset['test'])
        
        assert len(leaderboard) == 2
        assert 'Model' in leaderboard.columns
        assert 'AUCPR' in leaderboard.columns
        assert 'Accuracy' in leaderboard.columns
    
    def test_confusion_matrix(self, sample_dataset):
        """Test confusion matrix creation."""
        model = BaselineBugPrioritizer('tfidf_lr')
        model.fit(sample_dataset['train'])
        
        descriptions = [r.description for r in sample_dataset['test']]
        true_labels = [r.priority for r in sample_dataset['test']]
        pred_labels = model.predict(descriptions)
        
        evaluator = BugPrioritizationEvaluator()
        cm = evaluator.create_confusion_matrix(true_labels, pred_labels)
        
        assert cm.shape[0] == cm.shape[1]  # Square matrix
        assert cm.sum() == len(true_labels)  # All predictions accounted for


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_baseline(self):
        """Test end-to-end baseline workflow."""
        # Generate data
        dataset = generate_synthetic_bug_dataset(n_samples=200, random_seed=42)
        
        # Train model
        model = BaselineBugPrioritizer('tfidf_lr')
        model.fit(dataset['train'])
        
        # Evaluate model
        evaluator = BugPrioritizationEvaluator()
        metrics = evaluator.evaluate_model(model, dataset['test'], "E2E Test")
        
        # Basic sanity checks
        assert metrics.accuracy > 0.0
        assert metrics.auc_pr > 0.0
        
        # Test prediction
        prediction = model.predict("Critical security vulnerability in login system")
        assert prediction in ['critical', 'high', 'medium', 'low']
    
    def test_data_persistence(self):
        """Test data saving and loading."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Generate and save data
            dataset = generate_synthetic_bug_dataset(n_samples=100, random_seed=42)
            save_dataset_to_parquet(dataset, temp_dir)
            
            # Check files exist
            data_path = Path(temp_dir)
            assert (data_path / 'train.parquet').exists()
            assert (data_path / 'val.parquet').exists()
            assert (data_path / 'test.parquet').exists()
            
            # Load data
            from src.data.synthetic_data import load_dataset_from_parquet
            loaded_dataset = load_dataset_from_parquet(temp_dir)
            
            # Verify data integrity
            assert len(loaded_dataset['train']) == len(dataset['train'])
            assert len(loaded_dataset['val']) == len(dataset['val'])
            assert len(loaded_dataset['test']) == len(dataset['test'])


if __name__ == '__main__':
    pytest.main([__file__])
