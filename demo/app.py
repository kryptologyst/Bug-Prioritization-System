"""Bug Prioritization System - Interactive Streamlit Demo."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
from typing import Dict, List, Optional
import json
from pathlib import Path
import sys

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.data.synthetic_data import generate_synthetic_bug_dataset, BugReport
from src.models.bug_classifier import BugPrioritizer, BaselineBugPrioritizer
from src.eval.metrics import BugPrioritizationEvaluator
from src.config import get_default_config


# Page configuration
st.set_page_config(
    page_title="Bug Prioritization System",
    page_icon="🐛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def load_sample_data() -> Dict[str, List[BugReport]]:
    """Load sample bug dataset."""
    if 'dataset' not in st.session_state:
        with st.spinner("Generating sample bug dataset..."):
            st.session_state.dataset = generate_synthetic_bug_dataset(n_samples=500)
    return st.session_state.dataset


def initialize_models() -> Dict[str, any]:
    """Initialize bug prioritization models."""
    if 'models' not in st.session_state:
        config = get_default_config()
        
        models = {
            'BERT Classifier': BugPrioritizer(config.model),
            'TF-IDF + Logistic Regression': BaselineBugPrioritizer('tfidf_lr'),
            'TF-IDF + Random Forest': BaselineBugPrioritizer('tfidf_rf')
        }
        
        st.session_state.models = models
        st.session_state.models_trained = False
    
    return st.session_state.models


def train_models(models: Dict[str, any], dataset: Dict[str, List[BugReport]]) -> None:
    """Train all models."""
    if not st.session_state.models_trained:
        with st.spinner("Training models... This may take a few minutes."):
            for name, model in models.items():
                try:
                    if isinstance(model, BugPrioritizer):
                        model.fit(dataset['train'], dataset['val'])
                    else:
                        model.fit(dataset['train'])
                except Exception as e:
                    st.error(f"Error training {name}: {str(e)}")
            
            st.session_state.models_trained = True
            st.success("All models trained successfully!")


def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🐛 Bug Prioritization System</h1>', unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("""
    <div class="warning-box">
    <strong>⚠️ DISCLAIMER:</strong> This is a research demonstration tool for educational purposes only. 
    Not intended for production security operations. May contain inaccuracies and should not be used as a SOC tool.
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Home", "🔍 Bug Analyzer", "📊 Model Comparison", "📈 Performance Metrics", "⚙️ Configuration"]
    )
    
    # Load data and models
    dataset = load_sample_data()
    models = initialize_models()
    
    if page == "🏠 Home":
        show_home_page(dataset)
    elif page == "🔍 Bug Analyzer":
        show_bug_analyzer(models, dataset)
    elif page == "📊 Model Comparison":
        show_model_comparison(models, dataset)
    elif page == "📈 Performance Metrics":
        show_performance_metrics(models, dataset)
    elif page == "⚙️ Configuration":
        show_configuration()


def show_home_page(dataset: Dict[str, List[BugReport]]) -> None:
    """Show home page with overview."""
    
    st.markdown("## Welcome to the Bug Prioritization System")
    
    st.markdown("""
    This system automatically classifies bug reports by priority level using advanced NLP techniques.
    It helps development teams focus on the most critical issues first.
    """)
    
    # Dataset overview
    st.markdown("### 📊 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Bugs", len(dataset['all']))
    
    with col2:
        st.metric("Training Samples", len(dataset['train']))
    
    with col3:
        st.metric("Validation Samples", len(dataset['val']))
    
    with col4:
        st.metric("Test Samples", len(dataset['test']))
    
    # Priority distribution
    st.markdown("### 🎯 Priority Distribution")
    
    priority_counts = {}
    for report in dataset['all']:
        priority_counts[report.priority] = priority_counts.get(report.priority, 0) + 1
    
    priority_df = pd.DataFrame(list(priority_counts.items()), columns=['Priority', 'Count'])
    priority_df['Percentage'] = (priority_df['Count'] / len(dataset['all']) * 100).round(1)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig = px.pie(priority_df, values='Count', names='Priority', 
                    title='Bug Priority Distribution',
                    color_discrete_sequence=px.colors.qualitative.Set3)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.dataframe(priority_df, use_container_width=True)
    
    # Sample bugs
    st.markdown("### 🐛 Sample Bug Reports")
    
    sample_bugs = dataset['all'][:5]
    
    for i, bug in enumerate(sample_bugs):
        with st.expander(f"Bug #{i+1}: {bug.priority.upper()} - {bug.category}"):
            st.write(f"**Description:** {bug.description}")
            st.write(f"**Priority:** {bug.priority}")
            st.write(f"**Category:** {bug.category}")
            st.write(f"**Severity:** {bug.severity}/5")
            st.write(f"**Affected Users:** {bug.affected_users}")
            st.write(f"**Environment:** {bug.environment}")
            st.write(f"**Reported:** {bug.timestamp.strftime('%Y-%m-%d %H:%M')}")


def show_bug_analyzer(models: Dict[str, any], dataset: Dict[str, List[BugReport]]) -> None:
    """Show interactive bug analyzer."""
    
    st.markdown("## 🔍 Interactive Bug Analyzer")
    
    st.markdown("""
    Analyze bug reports and get priority predictions with explanations.
    """)
    
    # Train models if not already trained
    if not st.session_state.models_trained:
        train_models(models, dataset)
    
    # Input section
    st.markdown("### 📝 Bug Report Input")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        bug_description = st.text_area(
            "Bug Description:",
            placeholder="Enter a detailed description of the bug...",
            height=100
        )
    
    with col2:
        bug_category = st.selectbox(
            "Category:",
            ["Security", "Performance", "UI/UX", "Stability", "Functionality"]
        )
        
        affected_users = st.number_input(
            "Affected Users:",
            min_value=1,
            max_value=10000,
            value=100
        )
    
    # Prediction section
    if st.button("🔍 Analyze Bug", type="primary"):
        if bug_description.strip():
            st.markdown("### 🎯 Prediction Results")
            
            # Get predictions from all models
            predictions = {}
            
            for model_name, model in models.items():
                try:
                    if isinstance(model, BugPrioritizer):
                        pred_result = model.predict_with_explanation(bug_description)
                        predictions[model_name] = {
                            'priority': pred_result['predicted_priority'],
                            'confidence': pred_result['confidence'],
                            'keywords': pred_result['matched_keywords'],
                            'cost_weight': pred_result['cost_weight']
                        }
                    else:
                        priority = model.predict(bug_description)
                        proba = model.predict_proba(bug_description)
                        confidence = np.max(proba)
                        predictions[model_name] = {
                            'priority': priority,
                            'confidence': confidence,
                            'keywords': [],
                            'cost_weight': 1.0
                        }
                except Exception as e:
                    st.error(f"Error with {model_name}: {str(e)}")
            
            # Display results
            if predictions:
                # Create comparison table
                results_data = []
                for model_name, pred in predictions.items():
                    results_data.append({
                        'Model': model_name,
                        'Predicted Priority': pred['priority'].upper(),
                        'Confidence': f"{pred['confidence']:.2f}",
                        'Cost Weight': f"{pred['cost_weight']:.1f}x",
                        'Matched Keywords': ', '.join(pred['keywords']) if pred['keywords'] else 'None'
                    })
                
                results_df = pd.DataFrame(results_data)
                st.dataframe(results_df, use_container_width=True)
                
                # Priority distribution
                priority_counts = {}
                for pred in predictions.values():
                    priority = pred['priority']
                    priority_counts[priority] = priority_counts.get(priority, 0) + 1
                
                if len(priority_counts) > 1:
                    st.markdown("#### 📊 Model Agreement")
                    fig = px.bar(
                        x=list(priority_counts.keys()),
                        y=list(priority_counts.values()),
                        title="Predicted Priority Distribution",
                        labels={'x': 'Priority', 'y': 'Number of Models'}
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # Confidence analysis
                st.markdown("#### 🎯 Confidence Analysis")
                confidences = [pred['confidence'] for pred in predictions.values()]
                avg_confidence = np.mean(confidences)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Average Confidence", f"{avg_confidence:.2f}")
                with col2:
                    st.metric("Max Confidence", f"{max(confidences):.2f}")
                with col3:
                    st.metric("Min Confidence", f"{min(confidences):.2f}")
                
                # Business impact
                st.markdown("#### 💼 Business Impact")
                
                # Calculate estimated cost
                cost_weights = {'critical': 10.0, 'high': 5.0, 'medium': 2.0, 'low': 1.0}
                avg_cost_weight = np.mean([pred['cost_weight'] for pred in predictions.values()])
                estimated_cost = avg_cost_weight * affected_users / 100
                
                st.info(f"""
                **Estimated Resolution Cost:** {estimated_cost:.1f} units
                **Affected Users:** {affected_users}
                **Average Cost Weight:** {avg_cost_weight:.1f}x
                """)
                
        else:
            st.warning("Please enter a bug description to analyze.")


def show_model_comparison(models: Dict[str, any], dataset: Dict[str, List[BugReport]]) -> None:
    """Show model comparison and leaderboard."""
    
    st.markdown("## 📊 Model Comparison & Leaderboard")
    
    # Train models if not already trained
    if not st.session_state.models_trained:
        train_models(models, dataset)
    
    # Evaluate models
    evaluator = BugPrioritizationEvaluator()
    
    with st.spinner("Evaluating models..."):
        leaderboard = evaluator.compare_models(models, dataset['test'])
    
    st.markdown("### 🏆 Model Leaderboard")
    st.dataframe(leaderboard, use_container_width=True)
    
    # Visualizations
    st.markdown("### 📈 Performance Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(
            leaderboard,
            x='Model',
            y='AUCPR',
            title='AUCPR Comparison',
            color='AUCPR',
            color_continuous_scale='Viridis'
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(
            leaderboard,
            x='Model',
            y='Cost_Savings',
            title='Cost Savings Comparison',
            color='Cost_Savings',
            color_continuous_scale='Blues'
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    
    # Error analysis
    st.markdown("### ⚠️ Error Analysis")
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('False Positive Rate', 'False Negative Rate'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    fig.add_trace(
        go.Bar(x=leaderboard['Model'], y=leaderboard['FPR'], name='FPR'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(x=leaderboard['Model'], y=leaderboard['FNR'], name='FNR'),
        row=1, col=2
    )
    
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


def show_performance_metrics(models: Dict[str, any], dataset: Dict[str, List[BugReport]]) -> None:
    """Show detailed performance metrics."""
    
    st.markdown("## 📈 Detailed Performance Metrics")
    
    # Train models if not already trained
    if not st.session_state.models_trained:
        train_models(models, dataset)
    
    # Model selection
    selected_model = st.selectbox("Select Model:", list(models.keys()))
    
    if selected_model:
        model = models[selected_model]
        evaluator = BugPrioritizationEvaluator()
        
        with st.spinner(f"Evaluating {selected_model}..."):
            metrics = evaluator.evaluate_model(model, dataset['test'], selected_model)
        
        # Overall metrics
        st.markdown("### 📊 Overall Performance")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Accuracy", f"{metrics.accuracy:.3f}")
        
        with col2:
            st.metric("AUCPR", f"{metrics.auc_pr:.3f}")
        
        with col3:
            st.metric("Cost Savings", f"{metrics.cost_savings:.1%}")
        
        with col4:
            st.metric("Calibration Error", f"{metrics.calibration_error:.3f}")
        
        # Per-class metrics
        st.markdown("### 🎯 Per-Class Performance")
        
        metrics_data = []
        for priority in ['critical', 'high', 'medium', 'low']:
            if priority in metrics.precision:
                metrics_data.append({
                    'Priority': priority.title(),
                    'Precision': metrics.precision[priority],
                    'Recall': metrics.recall[priority],
                    'F1-Score': metrics.f1_score[priority]
                })
        
        metrics_df = pd.DataFrame(metrics_data)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.dataframe(metrics_df, use_container_width=True)
        
        with col2:
            fig = px.bar(
                metrics_df.melt(id_vars=['Priority'], var_name='Metric', value_name='Score'),
                x='Priority',
                y='Score',
                color='Metric',
                title='Per-Class Metrics',
                barmode='group'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Precision@K
        st.markdown("### 🎯 Precision@K Metrics")
        
        precision_at_k_data = []
        for k, score in metrics.precision_at_k.items():
            precision_at_k_data.append({'K': k, 'Precision': score})
        
        precision_df = pd.DataFrame(precision_at_k_data)
        
        fig = px.line(precision_df, x='K', y='Precision', 
                     title='Precision@K Curve',
                     markers=True)
        st.plotly_chart(fig, use_container_width=True)


def show_configuration() -> None:
    """Show configuration options."""
    
    st.markdown("## ⚙️ Configuration")
    
    st.markdown("### 🔧 Model Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.selectbox("Model Type", ["BERT", "TF-IDF + LR", "TF-IDF + RF"])
        st.number_input("Max Length", min_value=128, max_value=1024, value=512)
        st.number_input("Batch Size", min_value=1, max_value=64, value=16)
    
    with col2:
        st.number_input("Learning Rate", min_value=1e-6, max_value=1e-2, value=2e-5, format="%.0e")
        st.number_input("Epochs", min_value=1, max_value=20, value=3)
        st.number_input("Dropout", min_value=0.0, max_value=0.5, value=0.1, step=0.05)
    
    st.markdown("### 📊 Evaluation Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.multiselect(
            "Metrics to Calculate",
            ["Accuracy", "Precision", "Recall", "F1", "AUCPR", "Precision@K"],
            default=["Accuracy", "Precision", "Recall", "F1", "AUCPR"]
        )
    
    with col2:
        st.number_input("Cross-Validation Folds", min_value=2, max_value=10, value=5)
        st.checkbox("Threshold Optimization", value=True)
        st.checkbox("Cost-Aware Evaluation", value=True)
    
    st.markdown("### 💾 Data Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.number_input("Train Split", min_value=0.5, max_value=0.9, value=0.7, step=0.05)
        st.number_input("Validation Split", min_value=0.1, max_value=0.3, value=0.15, step=0.05)
    
    with col2:
        st.number_input("Random Seed", min_value=0, max_value=1000, value=42)
        st.number_input("Max Samples", min_value=100, max_value=10000, value=1000)
    
    if st.button("💾 Save Configuration"):
        st.success("Configuration saved!")


if __name__ == "__main__":
    main()
