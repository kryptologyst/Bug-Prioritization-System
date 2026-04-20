"""Bug Prioritization System - Command Line Interface."""

import click
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from typing import Optional

from src.config import Config, get_default_config
from src.data.synthetic_data import generate_synthetic_bug_dataset, save_dataset_to_parquet
from src.models.bug_classifier import BugPrioritizer, BaselineBugPrioritizer
from src.eval.metrics import BugPrioritizationEvaluator


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@click.group()
@click.option('--config', '-c', type=click.Path(exists=True), help='Configuration file path')
@click.option('--output-dir', '-o', type=click.Path(), default='outputs', help='Output directory')
@click.option('--verbose', '-v', is_flag=True, help='Verbose logging')
@click.pass_context
def cli(ctx, config, output_dir, verbose):
    """Bug Prioritization System CLI."""
    
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Load configuration
    if config:
        ctx.obj['config'] = Config.from_yaml(config)
    else:
        ctx.obj['config'] = get_default_config()
    
    ctx.obj['output_dir'] = Path(output_dir)
    ctx.obj['output_dir'].mkdir(parents=True, exist_ok=True)
    
    # Set random seeds for reproducibility
    torch.manual_seed(ctx.obj['config'].data.random_seed)
    np.random.seed(ctx.obj['config'].data.random_seed)


@cli.command()
@click.option('--n-samples', '-n', type=int, default=1000, help='Number of samples to generate')
@click.option('--save-parquet', is_flag=True, help='Save dataset to Parquet files')
@click.pass_context
def generate_data(ctx, n_samples, save_parquet):
    """Generate synthetic bug dataset."""
    
    logger.info(f"Generating {n_samples} synthetic bug reports")
    
    dataset = generate_synthetic_bug_dataset(
        n_samples=n_samples,
        random_seed=ctx.obj['config'].data.random_seed
    )
    
    logger.info(f"Generated dataset: {len(dataset['train'])} train, "
                f"{len(dataset['val'])} val, {len(dataset['test'])} test")
    
    if save_parquet:
        save_dataset_to_parquet(dataset, str(ctx.obj['output_dir'] / 'data'))
        logger.info(f"Dataset saved to {ctx.obj['output_dir'] / 'data'}")
    
    # Show dataset statistics
    priority_counts = {}
    for report in dataset['all']:
        priority_counts[report.priority] = priority_counts.get(report.priority, 0) + 1
    
    logger.info("Priority distribution:")
    for priority, count in sorted(priority_counts.items()):
        percentage = count / len(dataset['all']) * 100
        logger.info(f"  {priority}: {count} ({percentage:.1f}%)")


@cli.command()
@click.option('--model-type', type=click.Choice(['bert', 'tfidf_lr', 'tfidf_rf']), 
              default='bert', help='Model type to train')
@click.option('--data-path', type=click.Path(exists=True), help='Path to dataset directory')
@click.option('--save-model', is_flag=True, help='Save trained model')
@click.pass_context
def train(ctx, model_type, data_path, save_model):
    """Train bug prioritization model."""
    
    logger.info(f"Training {model_type} model")
    
    # Load dataset
    if data_path:
        from src.data.synthetic_data import load_dataset_from_parquet
        dataset = load_dataset_from_parquet(data_path)
    else:
        dataset = generate_synthetic_bug_dataset(
            n_samples=ctx.obj['config'].data.max_samples or 1000,
            random_seed=ctx.obj['config'].data.random_seed
        )
    
    # Initialize model
    if model_type == 'bert':
        model = BugPrioritizer(ctx.obj['config'].model)
    else:
        model = BaselineBugPrioritizer(model_type)
    
    # Train model
    logger.info("Starting training...")
    training_metrics = model.fit(dataset['train'], dataset['val'])
    
    logger.info(f"Training completed. Metrics: {training_metrics}")
    
    # Evaluate model
    evaluator = BugPrioritizationEvaluator()
    test_metrics = evaluator.evaluate_model(model, dataset['test'], f"{model_type}_model")
    
    logger.info(f"Test metrics: Accuracy={test_metrics.accuracy:.3f}, "
                f"AUCPR={test_metrics.auc_pr:.3f}, "
                f"Cost Savings={test_metrics.cost_savings:.1%}")
    
    # Save model
    if save_model:
        model_output_dir = ctx.obj['output_dir'] / 'models' / model_type
        model_output_dir.mkdir(parents=True, exist_ok=True)
        
        if isinstance(model, BugPrioritizer):
            model.save_model(str(model_output_dir))
        else:
            # Save baseline model (simplified)
            import pickle
            with open(model_output_dir / 'model.pkl', 'wb') as f:
                pickle.dump(model, f)
        
        logger.info(f"Model saved to {model_output_dir}")


@cli.command()
@click.option('--model-path', type=click.Path(exists=True), required=True, 
              help='Path to trained model')
@click.option('--description', '-d', type=str, help='Bug description to analyze')
@click.option('--input-file', '-f', type=click.Path(exists=True), 
              help='File containing bug descriptions (one per line)')
@click.pass_context
def predict(ctx, model_path, description, input_file):
    """Predict bug priority using trained model."""
    
    logger.info(f"Loading model from {model_path}")
    
    # Load model (simplified - in practice you'd need proper model loading)
    model_path = Path(model_path)
    
    if (model_path / 'model.pt').exists():
        # BERT model
        model = BugPrioritizer(ctx.obj['config'].model)
        model.load_model(str(model_path))
    else:
        # Baseline model
        import pickle
        with open(model_path / 'model.pkl', 'rb') as f:
            model = pickle.load(f)
    
    # Get descriptions
    descriptions = []
    
    if description:
        descriptions.append(description)
    
    if input_file:
        with open(input_file, 'r') as f:
            descriptions.extend([line.strip() for line in f if line.strip()])
    
    if not descriptions:
        logger.error("No descriptions provided. Use --description or --input-file")
        return
    
    # Make predictions
    logger.info(f"Predicting priority for {len(descriptions)} descriptions")
    
    predictions = model.predict(descriptions)
    
    # Display results
    for i, (desc, pred) in enumerate(zip(descriptions, predictions)):
        logger.info(f"Description {i+1}: {desc[:100]}...")
        logger.info(f"Predicted Priority: {pred}")
        
        if isinstance(model, BugPrioritizer):
            explanation = model.predict_with_explanation(desc)
            logger.info(f"Confidence: {explanation['confidence']:.3f}")
            logger.info(f"Matched Keywords: {explanation['matched_keywords']}")


@cli.command()
@click.option('--data-path', type=click.Path(exists=True), help='Path to dataset directory')
@click.option('--model-dir', type=click.Path(exists=True), help='Directory containing trained models')
@click.option('--output-format', type=click.Choice(['json', 'csv', 'html']), 
              default='json', help='Output format for evaluation report')
@click.pass_context
def evaluate(ctx, data_path, model_dir, output_format):
    """Evaluate models and generate comparison report."""
    
    logger.info("Starting model evaluation")
    
    # Load dataset
    if data_path:
        from src.data.synthetic_data import load_dataset_from_parquet
        dataset = load_dataset_from_parquet(data_path)
    else:
        dataset = generate_synthetic_bug_dataset(
            n_samples=ctx.obj['config'].data.max_samples or 1000,
            random_seed=ctx.obj['config'].data.random_seed
        )
    
    # Load models
    models = {}
    
    if model_dir:
        model_dir = Path(model_dir)
        
        # Load BERT model
        bert_path = model_dir / 'bert'
        if bert_path.exists():
            model = BugPrioritizer(ctx.obj['config'].model)
            model.load_model(str(bert_path))
            models['BERT Classifier'] = model
        
        # Load baseline models
        for baseline_type in ['tfidf_lr', 'tfidf_rf']:
            baseline_path = model_dir / baseline_type
            if baseline_path.exists():
                import pickle
                with open(baseline_path / 'model.pkl', 'rb') as f:
                    model = pickle.load(f)
                models[f'TF-IDF + {baseline_type.split("_")[1].upper()}'] = model
    else:
        # Train models for evaluation
        logger.info("Training models for evaluation...")
        
        models['BERT Classifier'] = BugPrioritizer(ctx.obj['config'].model)
        models['TF-IDF + LR'] = BaselineBugPrioritizer('tfidf_lr')
        models['TF-IDF + RF'] = BaselineBugPrioritizer('tfidf_rf')
        
        for name, model in models.items():
            logger.info(f"Training {name}...")
            model.fit(dataset['train'], dataset['val'])
    
    # Evaluate models
    evaluator = BugPrioritizationEvaluator()
    leaderboard = evaluator.compare_models(models, dataset['test'], str(ctx.obj['output_dir']))
    
    logger.info("Evaluation completed. Results:")
    logger.info(f"\n{leaderboard.to_string()}")
    
    # Save results
    if output_format == 'json':
        leaderboard.to_json(ctx.obj['output_dir'] / 'evaluation_results.json', indent=2)
    elif output_format == 'csv':
        leaderboard.to_csv(ctx.obj['output_dir'] / 'evaluation_results.csv', index=False)
    elif output_format == 'html':
        leaderboard.to_html(ctx.obj['output_dir'] / 'evaluation_results.html')
    
    logger.info(f"Results saved to {ctx.obj['output_dir']}")


@cli.command()
@click.pass_context
def demo(ctx):
    """Launch interactive Streamlit demo."""
    
    import subprocess
    import sys
    
    demo_path = Path(__file__).parent.parent / 'demo' / 'app.py'
    
    if not demo_path.exists():
        logger.error(f"Demo app not found at {demo_path}")
        return
    
    logger.info("Launching Streamlit demo...")
    
    try:
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', str(demo_path),
            '--server.port', '8501',
            '--server.address', 'localhost'
        ])
    except KeyboardInterrupt:
        logger.info("Demo stopped by user")
    except Exception as e:
        logger.error(f"Error launching demo: {e}")


def main():
    """Main CLI entry point."""
    cli(obj={})


if __name__ == '__main__':
    main()
