"""Bug Prioritization System - Evaluation Metrics and Analysis."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_recall_curve,
    roc_auc_score, average_precision_score, precision_score, recall_score,
    f1_score, accuracy_score
)
from sklearn.metrics import precision_recall_fscore_support
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
import logging
from pathlib import Path

from ..data.synthetic_data import BugReport
from ..models.bug_classifier import BugPrioritizer, BaselineBugPrioritizer

logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    accuracy: float
    precision: Dict[str, float]
    recall: Dict[str, float]
    f1_score: Dict[str, float]
    auc_pr: float
    precision_at_k: Dict[int, float]
    cost_savings: float
    false_positive_rate: float
    false_negative_rate: float
    calibration_error: float


class BugPrioritizationEvaluator:
    """Comprehensive evaluator for bug prioritization models."""
    
    def __init__(self, cost_weights: Optional[Dict[str, float]] = None):
        self.cost_weights = cost_weights or {
            'critical': 10.0,
            'high': 5.0,
            'medium': 2.0,
            'low': 1.0
        }
        
        # Business impact weights
        self.business_impact = {
            'critical': 100.0,  # Security breach, system outage
            'high': 50.0,       # Major functionality loss
            'medium': 20.0,     # User experience issues
            'low': 5.0          # Minor cosmetic issues
        }
    
    def evaluate_model(
        self,
        model: Union[BugPrioritizer, BaselineBugPrioritizer],
        test_reports: List[BugReport],
        model_name: str = "Model"
    ) -> EvaluationMetrics:
        """Comprehensive evaluation of a bug prioritization model."""
        
        logger.info(f"Evaluating {model_name} on {len(test_reports)} test samples")
        
        # Get predictions
        descriptions = [r.description for r in test_reports]
        true_priorities = [r.priority for r in test_reports]
        
        if isinstance(model, BugPrioritizer):
            pred_priorities = model.predict(descriptions)
            pred_proba = model.predict(descriptions, return_proba=True)
        else:
            pred_priorities = model.predict(descriptions)
            pred_proba = model.predict_proba(descriptions)
        
        # Basic classification metrics
        accuracy = accuracy_score(true_priorities, pred_priorities)
        
        # Per-class metrics
        precision_dict = precision_score(true_priorities, pred_priorities, average=None, zero_division=0)
        recall_dict = recall_score(true_priorities, pred_priorities, average=None, zero_division=0)
        f1_dict = f1_score(true_priorities, pred_priorities, average=None, zero_division=0)
        
        # Get class labels
        unique_labels = sorted(list(set(true_priorities)))
        precision_per_class = dict(zip(unique_labels, precision_dict))
        recall_per_class = dict(zip(unique_labels, recall_dict))
        f1_per_class = dict(zip(unique_labels, f1_dict))
        
        # AUCPR (Area Under Precision-Recall Curve)
        auc_pr = self._calculate_aucpr(true_priorities, pred_proba, unique_labels)
        
        # Precision@K metrics
        precision_at_k = self._calculate_precision_at_k(
            true_priorities, pred_priorities, unique_labels
        )
        
        # Cost analysis
        cost_savings = self._calculate_cost_savings(true_priorities, pred_priorities)
        
        # Error analysis
        fpr, fnr = self._calculate_error_rates(true_priorities, pred_priorities, unique_labels)
        
        # Calibration error
        calibration_error = self._calculate_calibration_error(true_priorities, pred_proba, unique_labels)
        
        return EvaluationMetrics(
            accuracy=accuracy,
            precision=precision_per_class,
            recall=recall_per_class,
            f1_score=f1_per_class,
            auc_pr=auc_pr,
            precision_at_k=precision_at_k,
            cost_savings=cost_savings,
            false_positive_rate=fpr,
            false_negative_rate=fnr,
            calibration_error=calibration_error
        )
    
    def _calculate_aucpr(
        self,
        true_labels: List[str],
        pred_proba: np.ndarray,
        unique_labels: List[str]
    ) -> float:
        """Calculate Area Under Precision-Recall Curve."""
        
        # Convert to binary for each class
        auc_scores = []
        
        for i, label in enumerate(unique_labels):
            binary_true = [1 if l == label else 0 for l in true_labels]
            binary_proba = pred_proba[:, i] if pred_proba.ndim > 1 else pred_proba
            
            if len(set(binary_true)) > 1:  # Check if class exists in test set
                auc_score = average_precision_score(binary_true, binary_proba)
                auc_scores.append(auc_score)
        
        return np.mean(auc_scores) if auc_scores else 0.0
    
    def _calculate_precision_at_k(
        self,
        true_labels: List[str],
        pred_labels: List[str],
        unique_labels: List[str],
        k_values: List[int] = [1, 3, 5]
    ) -> Dict[int, float]:
        """Calculate Precision@K for different priority levels."""
        
        precision_at_k = {}
        
        for k in k_values:
            # Focus on high-priority predictions
            high_priority_labels = ['critical', 'high']
            
            # Get top-k predictions
            high_priority_preds = [pred for pred in pred_labels if pred in high_priority_labels]
            high_priority_true = [true for true in true_labels if true in high_priority_labels]
            
            if len(high_priority_preds) >= k:
                top_k_preds = high_priority_preds[:k]
                correct_predictions = sum(1 for pred in top_k_preds if pred in high_priority_true)
                precision_at_k[k] = correct_predictions / k
            else:
                precision_at_k[k] = 0.0
        
        return precision_at_k
    
    def _calculate_cost_savings(
        self,
        true_labels: List[str],
        pred_labels: List[str]
    ) -> float:
        """Calculate estimated cost savings from proper prioritization."""
        
        # Calculate cost of misclassification
        total_cost = 0.0
        
        for true_label, pred_label in zip(true_labels, pred_labels):
            true_cost = self.cost_weights.get(true_label, 1.0)
            pred_cost = self.cost_weights.get(pred_label, 1.0)
            
            # Cost penalty for misclassification
            if true_label != pred_label:
                # Higher penalty for missing critical issues
                if true_label == 'critical' and pred_label != 'critical':
                    total_cost += true_cost * 2.0  # Double penalty
                elif true_label == 'high' and pred_label in ['medium', 'low']:
                    total_cost += true_cost * 1.5  # 1.5x penalty
                else:
                    total_cost += abs(true_cost - pred_cost)
        
        # Calculate potential savings (perfect classification cost)
        perfect_cost = sum(self.cost_weights.get(label, 1.0) for label in true_labels)
        
        # Savings as percentage
        if perfect_cost > 0:
            savings = max(0, (perfect_cost - total_cost) / perfect_cost)
        else:
            savings = 0.0
        
        return savings
    
    def _calculate_error_rates(
        self,
        true_labels: List[str],
        pred_labels: List[str],
        unique_labels: List[str]
    ) -> Tuple[float, float]:
        """Calculate false positive and false negative rates."""
        
        # Focus on critical and high priority bugs
        high_priority_labels = ['critical', 'high']
        
        true_high = [1 if label in high_priority_labels else 0 for label in true_labels]
        pred_high = [1 if label in high_priority_labels else 0 for label in pred_labels]
        
        # False Positive Rate: FP / (FP + TN)
        tn = sum(1 for t, p in zip(true_high, pred_high) if t == 0 and p == 0)
        fp = sum(1 for t, p in zip(true_high, pred_high) if t == 0 and p == 1)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        # False Negative Rate: FN / (FN + TP)
        tp = sum(1 for t, p in zip(true_high, pred_high) if t == 1 and p == 1)
        fn = sum(1 for t, p in zip(true_high, pred_high) if t == 1 and p == 0)
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        
        return fpr, fnr
    
    def _calculate_calibration_error(
        self,
        true_labels: List[str],
        pred_proba: np.ndarray,
        unique_labels: List[str]
    ) -> float:
        """Calculate calibration error (ECE - Expected Calibration Error)."""
        
        if pred_proba.ndim == 1:
            return 0.0  # Skip for single class
        
        # Convert to binary for calibration
        calibration_errors = []
        
        for i, label in enumerate(unique_labels):
            binary_true = [1 if l == label else 0 for l in true_labels]
            binary_proba = pred_proba[:, i]
            
            if len(set(binary_true)) > 1:
                # Bin probabilities and calculate calibration error
                n_bins = 10
                bin_boundaries = np.linspace(0, 1, n_bins + 1)
                bin_lowers = bin_boundaries[:-1]
                bin_uppers = bin_boundaries[1:]
                
                ece = 0
                for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
                    in_bin = (binary_proba > bin_lower) & (binary_proba <= bin_upper)
                    prop_in_bin = in_bin.mean()
                    
                    if prop_in_bin > 0:
                        accuracy_in_bin = np.array(binary_true)[in_bin].mean()
                        avg_confidence_in_bin = binary_proba[in_bin].mean()
                        ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
                
                calibration_errors.append(ece)
        
        return np.mean(calibration_errors) if calibration_errors else 0.0
    
    def create_confusion_matrix(
        self,
        true_labels: List[str],
        pred_labels: List[str],
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """Create and optionally save confusion matrix."""
        
        cm = confusion_matrix(true_labels, pred_labels)
        
        if output_path:
            plt.figure(figsize=(8, 6))
            unique_labels = sorted(list(set(true_labels + pred_labels)))
            sns.heatmap(
                cm,
                annot=True,
                fmt='d',
                cmap='Blues',
                xticklabels=unique_labels,
                yticklabels=unique_labels
            )
            plt.title('Bug Priority Confusion Matrix')
            plt.xlabel('Predicted Priority')
            plt.ylabel('True Priority')
            plt.tight_layout()
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
        
        return cm
    
    def create_precision_recall_curve(
        self,
        true_labels: List[str],
        pred_proba: np.ndarray,
        output_path: Optional[str] = None
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
        """Create precision-recall curves for each class."""
        
        unique_labels = sorted(list(set(true_labels)))
        curves = {}
        
        plt.figure(figsize=(12, 8))
        
        for i, label in enumerate(unique_labels):
            binary_true = [1 if l == label else 0 for l in true_labels]
            binary_proba = pred_proba[:, i] if pred_proba.ndim > 1 else pred_proba
            
            if len(set(binary_true)) > 1:
                precision, recall, thresholds = precision_recall_curve(binary_true, binary_proba)
                auc_pr = average_precision_score(binary_true, binary_proba)
                
                curves[label] = (precision, recall, auc_pr)
                
                plt.plot(recall, precision, label=f'{label} (AUC={auc_pr:.3f})')
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves by Priority Level')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
        
        return curves
    
    def generate_evaluation_report(
        self,
        metrics: EvaluationMetrics,
        model_name: str,
        output_path: Optional[str] = None
    ) -> str:
        """Generate comprehensive evaluation report."""
        
        report = f"""
# Bug Prioritization Model Evaluation Report

## Model: {model_name}

### Overall Performance
- **Accuracy**: {metrics.accuracy:.3f}
- **AUCPR**: {metrics.auc_pr:.3f}
- **Cost Savings**: {metrics.cost_savings:.1%}
- **Calibration Error**: {metrics.calibration_error:.3f}

### Error Analysis
- **False Positive Rate**: {metrics.false_positive_rate:.3f}
- **False Negative Rate**: {metrics.false_negative_rate:.3f}

### Per-Class Performance
"""
        
        for priority in ['critical', 'high', 'medium', 'low']:
            if priority in metrics.precision:
                report += f"""
**{priority.title()} Priority:**
- Precision: {metrics.precision[priority]:.3f}
- Recall: {metrics.recall[priority]:.3f}
- F1-Score: {metrics.f1_score[priority]:.3f}
"""
        
        report += f"""
### Precision@K Metrics
"""
        for k, score in metrics.precision_at_k.items():
            report += f"- Precision@{k}: {score:.3f}\n"
        
        report += f"""
### Business Impact Analysis
- **Estimated Cost Savings**: {metrics.cost_savings:.1%} improvement over random prioritization
- **High-Priority Detection**: {1 - metrics.false_negative_rate:.1%} of critical/high bugs correctly identified
- **False Alarm Rate**: {metrics.false_positive_rate:.1%} of low-priority bugs incorrectly flagged as high-priority

### Recommendations
"""
        
        if metrics.false_negative_rate > 0.2:
            report += "- **High False Negative Rate**: Consider lowering threshold for high-priority detection\n"
        
        if metrics.false_positive_rate > 0.3:
            report += "- **High False Positive Rate**: Consider raising threshold to reduce false alarms\n"
        
        if metrics.calibration_error > 0.1:
            report += "- **Poor Calibration**: Model confidence scores may not be reliable\n"
        
        if metrics.cost_savings < 0.1:
            report += "- **Low Cost Savings**: Model may not provide significant business value\n"
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)
        
        return report
    
    def compare_models(
        self,
        models: Dict[str, Union[BugPrioritizer, BaselineBugPrioritizer]],
        test_reports: List[BugReport],
        output_dir: Optional[str] = None
    ) -> pd.DataFrame:
        """Compare multiple models and create leaderboard."""
        
        results = []
        
        for model_name, model in models.items():
            metrics = self.evaluate_model(model, test_reports, model_name)
            
            results.append({
                'Model': model_name,
                'Accuracy': metrics.accuracy,
                'AUCPR': metrics.auc_pr,
                'Cost_Savings': metrics.cost_savings,
                'FPR': metrics.false_positive_rate,
                'FNR': metrics.false_negative_rate,
                'Calibration_Error': metrics.calibration_error,
                'Precision@1': metrics.precision_at_k.get(1, 0.0),
                'Precision@3': metrics.precision_at_k.get(3, 0.0),
                'Precision@5': metrics.precision_at_k.get(5, 0.0)
            })
        
        # Create DataFrame and sort by AUCPR
        df = pd.DataFrame(results)
        df = df.sort_values('AUCPR', ascending=False).reset_index(drop=True)
        
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            # Save leaderboard
            df.to_csv(output_path / "model_leaderboard.csv", index=False)
            
            # Create visualization
            self._create_leaderboard_plot(df, output_path / "leaderboard.png")
        
        return df
    
    def _create_leaderboard_plot(self, df: pd.DataFrame, output_path: Path) -> None:
        """Create leaderboard visualization."""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # AUCPR comparison
        axes[0, 0].bar(df['Model'], df['AUCPR'])
        axes[0, 0].set_title('AUCPR Comparison')
        axes[0, 0].set_ylabel('AUCPR')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Cost Savings comparison
        axes[0, 1].bar(df['Model'], df['Cost_Savings'])
        axes[0, 1].set_title('Cost Savings Comparison')
        axes[0, 1].set_ylabel('Cost Savings (%)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Error rates
        x = np.arange(len(df))
        width = 0.35
        
        axes[1, 0].bar(x - width/2, df['FPR'], width, label='False Positive Rate')
        axes[1, 0].bar(x + width/2, df['FNR'], width, label='False Negative Rate')
        axes[1, 0].set_title('Error Rates')
        axes[1, 0].set_ylabel('Rate')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(df['Model'], rotation=45)
        axes[1, 0].legend()
        
        # Precision@K
        axes[1, 1].plot(df['Model'], df['Precision@1'], 'o-', label='Precision@1')
        axes[1, 1].plot(df['Model'], df['Precision@3'], 's-', label='Precision@3')
        axes[1, 1].plot(df['Model'], df['Precision@5'], '^-', label='Precision@5')
        axes[1, 1].set_title('Precision@K Comparison')
        axes[1, 1].set_ylabel('Precision')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
