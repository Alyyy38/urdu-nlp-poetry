"""
Data Loader Module for Urdu Poetry Dataset
Handles loading, exploration, and analysis of the dataset
"""
import os
import sys
import logging
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from config import DATASET_NAME, VISUALIZATIONS_DIR

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_dataset():
    """
    Load the Urdu Poetry Dataset from Hugging Face
    
    Returns:
        pd.DataFrame: DataFrame with 'title' and 'content' columns
    """
    try:
        from datasets import load_dataset
        
        logger.info(f"Loading dataset: {DATASET_NAME}")
        ds = load_dataset(DATASET_NAME)
        
        # Convert to DataFrame
        if 'train' in ds:
            df = pd.DataFrame(ds['train'])
        else:
            # Handle different dataset structures
            df = pd.DataFrame(ds)
        
        logger.info(f"Dataset loaded successfully with {len(df)} entries")
        
        # Standardize column names
        df = standardize_columns(df)
        
        return df
        
    except Exception as e:
        logger.error(f"Error loading dataset: {e}")
        raise


def standardize_columns(df):
    """
    Standardize DataFrame columns to 'title' and 'content'
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with standardized columns
    """
    # Common column name variations
    title_cols = ['title', 'Title', 'name', 'Name', 'poem_title']
    content_cols = ['content', 'Content', 'text', 'Text', 'poem', 'Poem', 'poetry', 'Poetry']
    
    result_df = pd.DataFrame()
    
    # Find title column
    for col in title_cols:
        if col in df.columns:
            result_df['title'] = df[col]
            break
    
    # Find content column
    for col in content_cols:
        if col in df.columns:
            result_df['content'] = df[col]
            break
    
    # If we couldn't find standard columns, use first two
    if 'title' not in result_df.columns and len(df.columns) >= 1:
        result_df['title'] = df.iloc[:, 0]
    if 'content' not in result_df.columns and len(df.columns) >= 2:
        result_df['content'] = df.iloc[:, 1]
    elif 'content' not in result_df.columns:
        result_df['content'] = df.iloc[:, 0]
    
    return result_df


def get_dataset_statistics(df):
    """
    Calculate comprehensive dataset statistics
    
    Args:
        df: DataFrame with poetry data
        
    Returns:
        dict: Statistics dictionary
    """
    stats = {}
    
    # Basic counts
    stats['total_poems'] = len(df)
    stats['total_characters'] = df['content'].str.len().sum()
    stats['total_words'] = df['content'].apply(lambda x: len(str(x).split())).sum()
    
    # Length statistics
    poem_lengths = df['content'].str.len()
    word_counts = df['content'].apply(lambda x: len(str(x).split()))
    
    stats['avg_poem_length_chars'] = poem_lengths.mean()
    stats['min_poem_length_chars'] = poem_lengths.min()
    stats['max_poem_length_chars'] = poem_lengths.max()
    stats['std_poem_length_chars'] = poem_lengths.std()
    
    stats['avg_poem_length_words'] = word_counts.mean()
    stats['min_poem_length_words'] = word_counts.min()
    stats['max_poem_length_words'] = word_counts.max()
    stats['std_poem_length_words'] = word_counts.std()
    
    # Missing/empty entries
    stats['missing_titles'] = df['title'].isna().sum()
    stats['missing_content'] = df['content'].isna().sum()
    stats['empty_content'] = (df['content'].str.strip() == '').sum()
    
    # Vocabulary
    all_words = ' '.join(df['content'].dropna().astype(str)).split()
    stats['vocabulary_size'] = len(set(all_words))
    stats['total_tokens'] = len(all_words)
    
    return stats


def get_word_frequency(df, top_n=50):
    """
    Calculate word frequency distribution
    
    Args:
        df: DataFrame with poetry data
        top_n: Number of top words to return
        
    Returns:
        dict: Word frequency dictionary
    """
    all_words = ' '.join(df['content'].dropna().astype(str)).split()
    word_freq = Counter(all_words)
    
    return dict(word_freq.most_common(top_n))


def get_sample_poems(df, n=5, random_state=42):
    """
    Get sample poems for display
    
    Args:
        df: DataFrame with poetry data
        n: Number of samples
        random_state: Random seed
        
    Returns:
        DataFrame: Sample poems
    """
    return df.sample(n=min(n, len(df)), random_state=random_state)


def analyze_vocabulary_richness(df):
    """
    Analyze vocabulary richness metrics
    
    Args:
        df: DataFrame with poetry data
        
    Returns:
        dict: Vocabulary richness metrics
    """
    all_words = ' '.join(df['content'].dropna().astype(str)).split()
    
    total_words = len(all_words)
    unique_words = len(set(all_words))
    
    metrics = {
        'type_token_ratio': unique_words / total_words if total_words > 0 else 0,
        'unique_words': unique_words,
        'total_words': total_words,
        'hapax_legomena': sum(1 for w, c in Counter(all_words).items() if c == 1),
        'dis_legomena': sum(1 for w, c in Counter(all_words).items() if c == 2),
    }
    
    # Hapax ratio (words appearing only once)
    metrics['hapax_ratio'] = metrics['hapax_legomena'] / unique_words if unique_words > 0 else 0
    
    return metrics


def plot_poem_length_distribution(df, save=True):
    """
    Visualize poem length distribution
    
    Args:
        df: DataFrame with poetry data
        save: Whether to save the plot
        
    Returns:
        matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Character length distribution
    char_lengths = df['content'].str.len()
    axes[0].hist(char_lengths, bins=50, edgecolor='black', alpha=0.7, color='#3498db')
    axes[0].axvline(char_lengths.mean(), color='red', linestyle='--', label=f'Mean: {char_lengths.mean():.0f}')
    axes[0].set_xlabel('Poem Length (Characters)', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Distribution of Poem Lengths (Characters)', fontsize=14)
    axes[0].legend()
    
    # Word count distribution
    word_counts = df['content'].apply(lambda x: len(str(x).split()))
    axes[1].hist(word_counts, bins=50, edgecolor='black', alpha=0.7, color='#2ecc71')
    axes[1].axvline(word_counts.mean(), color='red', linestyle='--', label=f'Mean: {word_counts.mean():.0f}')
    axes[1].set_xlabel('Poem Length (Words)', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Distribution of Poem Lengths (Words)', fontsize=14)
    axes[1].legend()
    
    plt.tight_layout()
    
    if save:
        save_path = VISUALIZATIONS_DIR / 'poem_length_distribution.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved plot to {save_path}")
    
    return fig


def plot_word_frequency(df, top_n=30, save=True):
    """
    Visualize word frequency distribution
    
    Args:
        df: DataFrame with poetry data
        top_n: Number of top words to show
        save: Whether to save the plot
        
    Returns:
        matplotlib figure
    """
    word_freq = get_word_frequency(df, top_n)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    words = list(word_freq.keys())
    counts = list(word_freq.values())
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(words)))
    bars = ax.barh(range(len(words)), counts, color=colors)
    
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel('Frequency', fontsize=12)
    ax.set_title(f'Top {top_n} Most Common Words in Urdu Poetry', fontsize=14)
    
    # Add count labels
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
               f'{count}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save:
        save_path = VISUALIZATIONS_DIR / 'word_frequency.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved plot to {save_path}")
    
    return fig


def print_dataset_summary(df):
    """
    Print comprehensive dataset summary
    
    Args:
        df: DataFrame with poetry data
    """
    stats = get_dataset_statistics(df)
    vocab_metrics = analyze_vocabulary_richness(df)
    
    print("\n" + "=" * 60)
    print("URDU POETRY DATASET SUMMARY")
    print("=" * 60)
    
    print("\n📊 BASIC STATISTICS:")
    print(f"  Total Poems: {stats['total_poems']:,}")
    print(f"  Total Words: {stats['total_words']:,}")
    print(f"  Total Characters: {stats['total_characters']:,}")
    
    print("\n📏 POEM LENGTH (Characters):")
    print(f"  Average: {stats['avg_poem_length_chars']:.1f}")
    print(f"  Min: {stats['min_poem_length_chars']}")
    print(f"  Max: {stats['max_poem_length_chars']}")
    print(f"  Std Dev: {stats['std_poem_length_chars']:.1f}")
    
    print("\n📝 POEM LENGTH (Words):")
    print(f"  Average: {stats['avg_poem_length_words']:.1f}")
    print(f"  Min: {stats['min_poem_length_words']}")
    print(f"  Max: {stats['max_poem_length_words']}")
    print(f"  Std Dev: {stats['std_poem_length_words']:.1f}")
    
    print("\n📚 VOCABULARY:")
    print(f"  Vocabulary Size: {stats['vocabulary_size']:,}")
    print(f"  Type-Token Ratio: {vocab_metrics['type_token_ratio']:.4f}")
    print(f"  Hapax Legomena: {vocab_metrics['hapax_legomena']:,} ({vocab_metrics['hapax_ratio']:.2%})")
    
    print("\n⚠️ DATA QUALITY:")
    print(f"  Missing Titles: {stats['missing_titles']}")
    print(f"  Missing Content: {stats['missing_content']}")
    print(f"  Empty Content: {stats['empty_content']}")
    
    print("\n" + "=" * 60)


def clean_dataset(df):
    """
    Clean the dataset by removing invalid entries
    
    Args:
        df: DataFrame with poetry data
        
    Returns:
        Cleaned DataFrame
    """
    original_len = len(df)
    
    # Remove rows with missing content
    df = df.dropna(subset=['content'])
    
    # Remove rows with empty content
    df = df[df['content'].str.strip() != '']
    
    # Remove very short poems (less than 10 characters)
    df = df[df['content'].str.len() >= 10]
    
    cleaned_len = len(df)
    logger.info(f"Cleaned dataset: {original_len} → {cleaned_len} entries ({original_len - cleaned_len} removed)")
    
    return df.reset_index(drop=True)


def explore_dataset(save_visualizations=True):
    """
    Complete dataset exploration pipeline
    
    Args:
        save_visualizations: Whether to save plots
        
    Returns:
        tuple: (DataFrame, statistics dict)
    """
    print("\n" + "=" * 60)
    print("URDU POETRY DATASET EXPLORATION")
    print("=" * 60)
    
    # Load dataset
    print("\n[1/5] Loading dataset...")
    df = load_dataset()
    
    # Clean dataset
    print("\n[2/5] Cleaning dataset...")
    df = clean_dataset(df)
    
    # Print summary
    print("\n[3/5] Calculating statistics...")
    print_dataset_summary(df)
    
    # Create visualizations
    if save_visualizations:
        print("\n[4/5] Creating visualizations...")
        plot_poem_length_distribution(df, save=True)
        plt.close()
        plot_word_frequency(df, save=True)
        plt.close()
    
    # Get sample poems
    print("\n[5/5] Sample poems:")
    samples = get_sample_poems(df, n=3)
    for idx, row in samples.iterrows():
        print(f"\n--- Poem {idx + 1} ---")
        print(f"Title: {row.get('title', 'N/A')}")
        print(f"Content: {row['content'][:200]}...")
    
    print("\n" + "=" * 60)
    print("Exploration complete!")
    print("=" * 60)
    
    stats = get_dataset_statistics(df)
    return df, stats


if __name__ == "__main__":
    # Run exploration
    df, stats = explore_dataset(save_visualizations=True)

