"""
Data Exploration Script for Urdu Poetry Dataset
Run this script to explore and visualize the dataset
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from src.data_loader import (
    load_dataset, get_dataset_statistics, get_word_frequency,
    analyze_vocabulary_richness, plot_poem_length_distribution,
    plot_word_frequency, print_dataset_summary, clean_dataset,
    get_sample_poems
)
from config import VISUALIZATIONS_DIR
import matplotlib.pyplot as plt


def main():
    """Run full data exploration"""
    print("\n" + "=" * 70)
    print("URDU POETRY DATASET EXPLORATION")
    print("=" * 70)
    
    # 1. Load Dataset
    print("\n[1/6] Loading dataset...")
    df = load_dataset()
    df = clean_dataset(df)
    print(f"✓ Loaded {len(df)} poems")
    
    # 2. Print Statistics
    print("\n[2/6] Dataset Statistics...")
    print_dataset_summary(df)
    
    # 3. Vocabulary Analysis
    print("\n[3/6] Vocabulary Analysis...")
    vocab_metrics = analyze_vocabulary_richness(df)
    print("Vocabulary Richness Metrics:")
    for key, value in vocab_metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value:,}")
    
    # 4. Word Frequency
    print("\n[4/6] Top 20 Most Common Words...")
    word_freq = get_word_frequency(df, top_n=20)
    for i, (word, count) in enumerate(word_freq.items(), 1):
        print(f"  {i:2}. {word}: {count:,}")
    
    # 5. Create Visualizations
    print("\n[5/6] Creating visualizations...")
    
    # Poem length distribution
    fig = plot_poem_length_distribution(df, save=True)
    plt.close()
    print(f"  ✓ Saved: {VISUALIZATIONS_DIR / 'poem_length_distribution.png'}")
    
    # Word frequency plot
    fig = plot_word_frequency(df, top_n=30, save=True)
    plt.close()
    print(f"  ✓ Saved: {VISUALIZATIONS_DIR / 'word_frequency.png'}")
    
    # 6. Sample Poems
    print("\n[6/6] Sample Poems...")
    samples = get_sample_poems(df, n=3)
    for idx, row in samples.iterrows():
        print(f"\n{'─' * 50}")
        print(f"Title: {row.get('title', 'N/A')}")
        print(f"{'─' * 50}")
        content = row['content']
        if len(content) > 300:
            print(content[:300] + "...")
        else:
            print(content)
    
    # Summary
    print("\n" + "=" * 70)
    print("EXPLORATION COMPLETE!")
    print("=" * 70)
    print(f"\nKey Findings:")
    stats = get_dataset_statistics(df)
    print(f"  • Total Poems: {stats['total_poems']:,}")
    print(f"  • Average Words per Poem: {stats['avg_poem_length_words']:.1f}")
    print(f"  • Vocabulary Size: {stats['vocabulary_size']:,}")
    print(f"  • Type-Token Ratio: {vocab_metrics['type_token_ratio']:.4f}")
    print(f"\nVisualizations saved to: {VISUALIZATIONS_DIR}")
    print("=" * 70)
    
    return df, stats


if __name__ == "__main__":
    df, stats = main()

