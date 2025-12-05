"""
Evaluation Module for Urdu Poetry Generation
Handles model comparison, metrics, and visualizations
"""
import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from config import (
    MODEL_TYPES, OPTIMIZER_TYPES, RESULTS_DIR,
    VISUALIZATIONS_DIR, MODELS_DIR
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_all_results():
    """
    Load all training results from saved models
    
    Returns:
        DataFrame with all results
    """
    results = []
    
    for model_dir in MODELS_DIR.iterdir():
        if model_dir.is_dir():
            results_file = model_dir / 'training_results.json'
            if results_file.exists():
                with open(results_file, 'r') as f:
                    result = json.load(f)
                    results.append(result)
    
    if not results:
        logger.warning("No training results found")
        return pd.DataFrame()
    
    return pd.DataFrame(results)


def create_comparison_plots(results_df, save=True):
    """
    Create all comparison visualizations
    
    Args:
        results_df: DataFrame with training results
        save: Whether to save plots
    """
    if results_df.empty:
        logger.warning("No results to plot")
        return
    
    # 1. Perplexity Comparison Bar Chart
    create_perplexity_comparison(results_df, save)
    
    # 2. Training Time Comparison
    create_training_time_comparison(results_df, save)
    
    # 3. Perplexity Heatmap
    create_perplexity_heatmap(results_df, save)
    
    # 4. Accuracy Comparison
    create_accuracy_comparison(results_df, save)
    
    # 5. Combined Metrics Plot
    create_combined_metrics_plot(results_df, save)
    
    logger.info("All comparison plots created")


def create_perplexity_comparison(results_df, save=True):
    """Create perplexity comparison bar chart"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Create labels
    results_df['label'] = results_df['model_name'] + '\n' + results_df['optimizer']
    
    # Sort by perplexity
    df_sorted = results_df.sort_values('perplexity')
    
    # Create colors based on model type
    colors = {'rnn': '#3498db', 'lstm': '#2ecc71', 'transformer': '#e74c3c'}
    bar_colors = [colors.get(m.lower(), '#95a5a6') for m in df_sorted['model_name']]
    
    bars = ax.bar(range(len(df_sorted)), df_sorted['perplexity'], color=bar_colors)
    
    ax.set_xticks(range(len(df_sorted)))
    ax.set_xticklabels(df_sorted['label'], rotation=45, ha='right')
    ax.set_xlabel('Model + Optimizer', fontsize=12)
    ax.set_ylabel('Perplexity (lower is better)', fontsize=12)
    ax.set_title('Perplexity Comparison Across All Model-Optimizer Combinations', fontsize=14)
    
    # Add value labels on bars
    for bar, val in zip(bars, df_sorted['perplexity']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
               f'{val:.1f}', ha='center', va='bottom', fontsize=9)
    
    # Add legend
    legend_handles = [plt.Rectangle((0,0),1,1, color=c) for c in colors.values()]
    ax.legend(legend_handles, [k.upper() for k in colors.keys()], loc='upper right')
    
    plt.tight_layout()
    
    if save:
        plt.savefig(VISUALIZATIONS_DIR / 'perplexity_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def create_training_time_comparison(results_df, save=True):
    """Create training time comparison"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    results_df['label'] = results_df['model_name'] + '\n' + results_df['optimizer']
    df_sorted = results_df.sort_values('training_time_minutes')
    
    colors = {'rnn': '#3498db', 'lstm': '#2ecc71', 'transformer': '#e74c3c'}
    bar_colors = [colors.get(m.lower(), '#95a5a6') for m in df_sorted['model_name']]
    
    bars = ax.barh(range(len(df_sorted)), df_sorted['training_time_minutes'], color=bar_colors)
    
    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(df_sorted['label'])
    ax.set_xlabel('Training Time (minutes)', fontsize=12)
    ax.set_title('Training Time Comparison', fontsize=14)
    
    for bar, val in zip(bars, df_sorted['training_time_minutes']):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
               f'{val:.1f}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save:
        plt.savefig(VISUALIZATIONS_DIR / 'training_time_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def create_perplexity_heatmap(results_df, save=True):
    """Create perplexity heatmap (models vs optimizers)"""
    # Pivot data for heatmap
    pivot_data = results_df.pivot(
        index='model_name',
        columns='optimizer',
        values='perplexity'
    )
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sns.heatmap(
        pivot_data,
        annot=True,
        fmt='.1f',
        cmap='RdYlGn_r',  # Reversed: lower (green) is better
        ax=ax,
        cbar_kws={'label': 'Perplexity'}
    )
    
    ax.set_xlabel('Optimizer', fontsize=12)
    ax.set_ylabel('Model', fontsize=12)
    ax.set_title('Perplexity Heatmap: Models vs Optimizers', fontsize=14)
    
    plt.tight_layout()
    
    if save:
        plt.savefig(VISUALIZATIONS_DIR / 'perplexity_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()


def create_accuracy_comparison(results_df, save=True):
    """Create accuracy comparison"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    results_df['label'] = results_df['model_name'] + '\n' + results_df['optimizer']
    df_sorted = results_df.sort_values('best_val_accuracy', ascending=False)
    
    colors = {'rnn': '#3498db', 'lstm': '#2ecc71', 'transformer': '#e74c3c'}
    bar_colors = [colors.get(m.lower(), '#95a5a6') for m in df_sorted['model_name']]
    
    bars = ax.bar(range(len(df_sorted)), df_sorted['best_val_accuracy'] * 100, color=bar_colors)
    
    ax.set_xticks(range(len(df_sorted)))
    ax.set_xticklabels(df_sorted['label'], rotation=45, ha='right')
    ax.set_xlabel('Model + Optimizer', fontsize=12)
    ax.set_ylabel('Validation Accuracy (%)', fontsize=12)
    ax.set_title('Validation Accuracy Comparison', fontsize=14)
    
    for bar, val in zip(bars, df_sorted['best_val_accuracy']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
               f'{val*100:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save:
        plt.savefig(VISUALIZATIONS_DIR / 'accuracy_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def create_combined_metrics_plot(results_df, save=True):
    """Create combined metrics comparison"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    results_df['label'] = results_df['model_name'] + '\n' + results_df['optimizer']
    
    colors = {'rnn': '#3498db', 'lstm': '#2ecc71', 'transformer': '#e74c3c'}
    
    # Plot 1: Perplexity by model type
    ax = axes[0, 0]
    for model_type in MODEL_TYPES:
        subset = results_df[results_df['model_name'].str.lower() == model_type]
        if not subset.empty:
            ax.bar(subset['optimizer'], subset['perplexity'], 
                  label=model_type.upper(), alpha=0.8, color=colors.get(model_type))
    ax.set_xlabel('Optimizer')
    ax.set_ylabel('Perplexity')
    ax.set_title('Perplexity by Model Type')
    ax.legend()
    
    # Plot 2: Accuracy by model type
    ax = axes[0, 1]
    for model_type in MODEL_TYPES:
        subset = results_df[results_df['model_name'].str.lower() == model_type]
        if not subset.empty:
            ax.bar(subset['optimizer'], subset['best_val_accuracy'] * 100,
                  label=model_type.upper(), alpha=0.8, color=colors.get(model_type))
    ax.set_xlabel('Optimizer')
    ax.set_ylabel('Validation Accuracy (%)')
    ax.set_title('Accuracy by Model Type')
    ax.legend()
    
    # Plot 3: Training time by model
    ax = axes[1, 0]
    model_times = results_df.groupby('model_name')['training_time_minutes'].mean()
    model_colors = [colors.get(m.lower(), '#95a5a6') for m in model_times.index]
    ax.bar(model_times.index, model_times.values, color=model_colors)
    ax.set_xlabel('Model')
    ax.set_ylabel('Avg Training Time (min)')
    ax.set_title('Average Training Time by Model')
    
    # Plot 4: Perplexity vs Accuracy scatter
    ax = axes[1, 1]
    for model_type in MODEL_TYPES:
        subset = results_df[results_df['model_name'].str.lower() == model_type]
        if not subset.empty:
            ax.scatter(subset['perplexity'], subset['best_val_accuracy'] * 100,
                      label=model_type.upper(), s=100, alpha=0.7, color=colors.get(model_type))
    ax.set_xlabel('Perplexity')
    ax.set_ylabel('Validation Accuracy (%)')
    ax.set_title('Perplexity vs Accuracy')
    ax.legend()
    
    plt.tight_layout()
    
    if save:
        plt.savefig(VISUALIZATIONS_DIR / 'combined_metrics.png', dpi=150, bbox_inches='tight')
    plt.close()


def compare_architectures(results_df):
    """
    Statistical comparison between architectures
    
    Args:
        results_df: DataFrame with results
        
    Returns:
        dict: Comparison summary
    """
    comparison = {}
    
    for model_type in MODEL_TYPES:
        subset = results_df[results_df['model_name'].str.lower() == model_type]
        if not subset.empty:
            comparison[model_type] = {
                'avg_perplexity': subset['perplexity'].mean(),
                'min_perplexity': subset['perplexity'].min(),
                'max_perplexity': subset['perplexity'].max(),
                'avg_accuracy': subset['best_val_accuracy'].mean(),
                'avg_training_time': subset['training_time_minutes'].mean(),
                'best_optimizer': subset.loc[subset['perplexity'].idxmin(), 'optimizer']
            }
    
    return comparison


def get_best_model(results_df):
    """Get best performing model configuration"""
    if results_df.empty:
        return None
    
    best_idx = results_df['perplexity'].idxmin()
    best = results_df.loc[best_idx]
    
    return {
        'model': best['model_name'],
        'optimizer': best['optimizer'],
        'perplexity': best['perplexity'],
        'accuracy': best['best_val_accuracy'],
        'training_time': best['training_time_minutes'],
        'model_dir': best.get('model_dir', '')
    }


def generate_results_table(results_df, format='markdown'):
    """
    Generate formatted results table
    
    Args:
        results_df: DataFrame with results
        format: 'markdown' or 'latex'
        
    Returns:
        Formatted table string
    """
    if results_df.empty:
        return "No results available"
    
    # Select and format columns
    table_df = results_df[[
        'model_name', 'optimizer', 'perplexity', 
        'best_val_accuracy', 'training_time_minutes'
    ]].copy()
    
    table_df.columns = ['Model', 'Optimizer', 'Perplexity', 'Val Acc', 'Time (min)']
    table_df['Perplexity'] = table_df['Perplexity'].round(2)
    table_df['Val Acc'] = (table_df['Val Acc'] * 100).round(2).astype(str) + '%'
    table_df['Time (min)'] = table_df['Time (min)'].round(2)
    
    table_df = table_df.sort_values('Perplexity')
    
    if format == 'markdown':
        return table_df.to_markdown(index=False)
    elif format == 'latex':
        return table_df.to_latex(index=False)
    else:
        return table_df.to_string(index=False)


def print_evaluation_summary(results_df):
    """Print comprehensive evaluation summary"""
    print("\n" + "=" * 70)
    print("MODEL EVALUATION SUMMARY")
    print("=" * 70)
    
    # Overall statistics
    print("\n📊 OVERALL STATISTICS:")
    print(f"  Total experiments: {len(results_df)}")
    print(f"  Models tested: {results_df['model_name'].nunique()}")
    print(f"  Optimizers tested: {results_df['optimizer'].nunique()}")
    
    # Best model
    best = get_best_model(results_df)
    if best:
        print(f"\n🏆 BEST MODEL:")
        print(f"  Model: {best['model'].upper()}")
        print(f"  Optimizer: {best['optimizer'].upper()}")
        print(f"  Perplexity: {best['perplexity']:.2f}")
        print(f"  Accuracy: {best['accuracy']*100:.2f}%")
        print(f"  Training Time: {best['training_time']:.2f} min")
    
    # Architecture comparison
    comparison = compare_architectures(results_df)
    print("\n📈 ARCHITECTURE COMPARISON:")
    for model, stats in comparison.items():
        print(f"\n  {model.upper()}:")
        print(f"    Avg Perplexity: {stats['avg_perplexity']:.2f}")
        print(f"    Best Perplexity: {stats['min_perplexity']:.2f}")
        print(f"    Avg Accuracy: {stats['avg_accuracy']*100:.2f}%")
        print(f"    Best Optimizer: {stats['best_optimizer'].upper()}")
    
    # Results table
    print("\n📋 FULL RESULTS TABLE:")
    print(generate_results_table(results_df))
    
    print("\n" + "=" * 70)


def save_evaluation_report(results_df, filename='evaluation_report.txt'):
    """Save evaluation report to file"""
    filepath = RESULTS_DIR / filename
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("URDU POETRY GENERATION - EVALUATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        
        # Overall statistics
        f.write("OVERALL STATISTICS\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total experiments: {len(results_df)}\n")
        f.write(f"Models tested: {', '.join(results_df['model_name'].unique())}\n")
        f.write(f"Optimizers tested: {', '.join(results_df['optimizer'].unique())}\n\n")
        
        # Best model
        best = get_best_model(results_df)
        if best:
            f.write("BEST MODEL\n")
            f.write("-" * 40 + "\n")
            f.write(f"Model: {best['model'].upper()}\n")
            f.write(f"Optimizer: {best['optimizer'].upper()}\n")
            f.write(f"Perplexity: {best['perplexity']:.2f}\n")
            f.write(f"Accuracy: {best['accuracy']*100:.2f}%\n\n")
        
        # Results table
        f.write("FULL RESULTS\n")
        f.write("-" * 40 + "\n")
        f.write(generate_results_table(results_df, format='text'))
        f.write("\n\n")
    
    logger.info(f"Evaluation report saved to {filepath}")
    return filepath


if __name__ == "__main__":
    # Test with dummy results
    dummy_results = pd.DataFrame([
        {'model_name': 'rnn', 'optimizer': 'adam', 'perplexity': 120.5, 
         'best_val_accuracy': 0.25, 'training_time_minutes': 15.5},
        {'model_name': 'rnn', 'optimizer': 'rmsprop', 'perplexity': 135.2,
         'best_val_accuracy': 0.22, 'training_time_minutes': 14.8},
        {'model_name': 'lstm', 'optimizer': 'adam', 'perplexity': 95.3,
         'best_val_accuracy': 0.32, 'training_time_minutes': 25.2},
        {'model_name': 'transformer', 'optimizer': 'adam', 'perplexity': 88.1,
         'best_val_accuracy': 0.35, 'training_time_minutes': 45.0},
    ])
    
    print_evaluation_summary(dummy_results)

