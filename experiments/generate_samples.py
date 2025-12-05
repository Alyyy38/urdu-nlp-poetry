"""
Generate Poetry Samples from Trained Models
Loads all trained models and generates sample poems
"""
import sys
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from config import (
    SEED_WORDS, TEMPERATURES, GENERATION_LENGTH,
    NUM_SAMPLES_PER_CONFIG, MODELS_DIR, GENERATIONS_DIR, RESULTS_DIR
)
from src.preprocessing import load_tokenizer, load_and_preprocess
from src.training import load_trained_model
from src.generation import (
    generate_text, generate_multiple_samples,
    save_generated_samples, evaluate_samples, print_sample_poems
)


def get_trained_models():
    """
    Find all trained models in the models directory
    
    Returns:
        list: List of (model_dir, model_name, optimizer) tuples
    """
    models = []
    
    for model_dir in MODELS_DIR.iterdir():
        if model_dir.is_dir():
            # Check for model file
            model_file = model_dir / 'best_model.keras'
            if model_file.exists():
                # Parse model name and optimizer from directory name
                dir_name = model_dir.name
                parts = dir_name.split('_')
                if len(parts) >= 2:
                    model_name = parts[0]
                    optimizer = parts[1]
                    models.append((model_dir, model_name, optimizer))
    
    return models


def generate_from_all_models(
    seed_words=SEED_WORDS,
    temperatures=TEMPERATURES,
    num_samples=NUM_SAMPLES_PER_CONFIG,
    max_length=GENERATION_LENGTH
):
    """
    Generate samples from all trained models
    
    Args:
        seed_words: List of seed words
        temperatures: List of temperatures
        num_samples: Samples per configuration
        max_length: Maximum generation length
        
    Returns:
        DataFrame with all generated samples
    """
    print("\n" + "=" * 70)
    print("GENERATING POETRY SAMPLES FROM ALL MODELS")
    print("=" * 70)
    
    # Load tokenizer
    try:
        tokenizer = load_tokenizer()
    except:
        print("Tokenizer not found. Loading from preprocessing...")
        data = load_and_preprocess()
        tokenizer = data['tokenizer']
    
    # Find trained models
    trained_models = get_trained_models()
    
    if not trained_models:
        print("No trained models found!")
        return pd.DataFrame()
    
    print(f"\nFound {len(trained_models)} trained models")
    
    all_samples = []
    
    for model_dir, model_name, optimizer in trained_models:
        print(f"\n{'='*50}")
        print(f"Generating from: {model_name.upper()} + {optimizer.upper()}")
        print(f"{'='*50}")
        
        try:
            # Load model
            model = load_trained_model(model_dir)
            
            # Determine sequence length from model
            try:
                sequence_length = model.input_shape[1]
            except:
                sequence_length = 19  # Default
            
            # Generate samples
            samples_df = generate_multiple_samples(
                model=model,
                tokenizer=tokenizer,
                seed_words=seed_words,
                temperatures=temperatures,
                num_samples=num_samples,
                max_length=max_length,
                sequence_length=sequence_length
            )
            
            # Add model info
            samples_df['model'] = model_name
            samples_df['optimizer'] = optimizer
            
            # Save individual model samples
            save_generated_samples(samples_df, model_name, optimizer)
            
            # Print some samples
            print_sample_poems(samples_df, n=3)
            
            all_samples.append(samples_df)
            
        except Exception as e:
            print(f"Error generating from {model_name}_{optimizer}: {e}")
            continue
    
    if not all_samples:
        print("No samples generated!")
        return pd.DataFrame()
    
    # Combine all samples
    combined_df = pd.concat(all_samples, ignore_index=True)
    
    # Save combined samples
    combined_path = GENERATIONS_DIR / 'all_generated_samples.csv'
    combined_df.to_csv(combined_path, index=False, encoding='utf-8')
    print(f"\nAll samples saved to: {combined_path}")
    
    # Evaluate samples
    print("\n" + "=" * 70)
    print("SAMPLE EVALUATION")
    print("=" * 70)
    
    evaluation = evaluate_samples(combined_df)
    print(f"\nTotal samples: {evaluation['total_samples']}")
    print(f"Avg vocabulary diversity: {evaluation['avg_vocab_diversity']:.4f}")
    print(f"Avg repetition rate: {evaluation['avg_repetition_rate']:.4f}")
    print(f"Avg bigram diversity: {evaluation['avg_bigram_diversity']:.4f}")
    
    # Save best samples
    save_best_samples(combined_df)
    
    return combined_df


def save_best_samples(samples_df, top_n=3):
    """Save best samples from each model-optimizer combination"""
    best_path = GENERATIONS_DIR / 'best_samples.txt'
    
    with open(best_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("BEST GENERATED URDU POETRY SAMPLES\n")
        f.write("=" * 70 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Group by model and optimizer
        for (model, optimizer), group in samples_df.groupby(['model', 'optimizer']):
            f.write(f"\n{'='*50}\n")
            f.write(f"{model.upper()} + {optimizer.upper()}\n")
            f.write(f"{'='*50}\n\n")
            
            # Sort by vocab_diversity (higher is better)
            best = group.nlargest(top_n, 'vocab_diversity')
            
            for idx, row in best.iterrows():
                f.write(f"Seed: {row['seed_word']} | Temp: {row['temperature']}\n")
                f.write(f"Diversity: {row['vocab_diversity']:.4f}\n")
                f.write("-" * 40 + "\n")
                f.write(f"{row['generated_text']}\n\n")
    
    print(f"Best samples saved to: {best_path}")


def compare_generation_quality(samples_df):
    """Compare generation quality across models"""
    print("\n" + "=" * 70)
    print("GENERATION QUALITY COMPARISON")
    print("=" * 70)
    
    # Group by model
    model_comparison = samples_df.groupby('model').agg({
        'vocab_diversity': 'mean',
        'repetition_rate': 'mean',
        'bigram_diversity': 'mean',
        'num_words': 'mean'
    }).round(4)
    
    print("\nBy Model:")
    print(model_comparison)
    
    # Group by temperature
    temp_comparison = samples_df.groupby('temperature').agg({
        'vocab_diversity': 'mean',
        'repetition_rate': 'mean',
        'bigram_diversity': 'mean'
    }).round(4)
    
    print("\nBy Temperature:")
    print(temp_comparison)
    
    # Group by model and optimizer
    full_comparison = samples_df.groupby(['model', 'optimizer']).agg({
        'vocab_diversity': 'mean',
        'repetition_rate': 'mean',
        'num_words': 'mean'
    }).round(4)
    
    print("\nBy Model + Optimizer:")
    print(full_comparison)
    
    return {
        'by_model': model_comparison.to_dict(),
        'by_temperature': temp_comparison.to_dict(),
        'by_model_optimizer': full_comparison.to_dict()
    }


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate poetry samples')
    parser.add_argument('--num-samples', type=int, default=NUM_SAMPLES_PER_CONFIG,
                       help=f'Samples per configuration (default: {NUM_SAMPLES_PER_CONFIG})')
    parser.add_argument('--max-length', type=int, default=GENERATION_LENGTH,
                       help=f'Max generation length (default: {GENERATION_LENGTH})')
    
    args = parser.parse_args()
    
    samples_df = generate_from_all_models(
        num_samples=args.num_samples,
        max_length=args.max_length
    )
    
    if not samples_df.empty:
        comparison = compare_generation_quality(samples_df)
        
        # Save comparison
        comparison_path = RESULTS_DIR / 'generation_quality_comparison.json'
        with open(comparison_path, 'w') as f:
            json.dump(comparison, f, indent=2)
        print(f"\nComparison saved to: {comparison_path}")
    
    return samples_df


if __name__ == "__main__":
    main()

