"""
Train All Model-Optimizer Combinations
Trains all 9 combinations (3 models × 3 optimizers)
"""
import sys
import time
import json
from pathlib import Path
from datetime import datetime
import pandas as pd

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from config import (
    MODEL_TYPES, OPTIMIZER_TYPES, EXPERIMENT_COMBINATIONS,
    EPOCHS, BATCH_SIZE, EARLY_STOPPING_PATIENCE, RANDOM_SEED,
    RESULTS_DIR, MODELS_DIR
)
from src.preprocessing import load_and_preprocess, get_preprocessing_stats
from src.models import build_rnn_model, build_lstm_model, build_transformer_model
from src.training import train_model, calculate_perplexity
from src.generation import generate_multiple_samples, save_generated_samples, print_sample_poems
from src.evaluation import (
    create_comparison_plots, print_evaluation_summary,
    save_evaluation_report
)

# Set random seed
import tensorflow as tf
import numpy as np
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


def get_model_builder(model_type):
    """Get model builder function by type"""
    builders = {
        'rnn': build_rnn_model,
        'lstm': build_lstm_model,
        'transformer': build_transformer_model
    }
    return builders[model_type]


def train_all_combinations(
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    patience=EARLY_STOPPING_PATIENCE,
    quick_test=False
):
    """
    Train all model-optimizer combinations
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size
        patience: Early stopping patience
        quick_test: If True, use minimal epochs for testing
        
    Returns:
        DataFrame with all results
    """
    print("\n" + "=" * 70)
    print("URDU POETRY GENERATION - TRAIN ALL COMBINATIONS")
    print("=" * 70)
    print(f"\nModels: {MODEL_TYPES}")
    print(f"Optimizers: {OPTIMIZER_TYPES}")
    print(f"Total combinations: {len(EXPERIMENT_COMBINATIONS)}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    
    if quick_test:
        epochs = 3
        patience = 2
        print("\n⚠️ QUICK TEST MODE: Using only 3 epochs")
    
    # Step 1: Load and preprocess data
    print("\n" + "-" * 70)
    print("STEP 1: Loading and preprocessing data...")
    print("-" * 70)
    
    data = load_and_preprocess()
    get_preprocessing_stats(data)
    
    vocab_size = data['vocab_size']
    sequence_length = data['max_sequence_length']
    
    X_train = data['X_train']
    y_train = data['y_train']
    X_val = data['X_val']
    y_val = data['y_val']
    X_test = data['X_test']
    y_test = data['y_test']
    tokenizer = data['tokenizer']
    
    # Step 2: Train all combinations
    print("\n" + "-" * 70)
    print("STEP 2: Training all model-optimizer combinations...")
    print("-" * 70)
    
    all_results = []
    start_time = time.time()
    
    for idx, (model_type, optimizer) in enumerate(EXPERIMENT_COMBINATIONS, 1):
        print(f"\n[{idx}/{len(EXPERIMENT_COMBINATIONS)}] Training {model_type.upper()} + {optimizer.upper()}")
        print("=" * 50)
        
        try:
            # Build model
            model_builder = get_model_builder(model_type)
            model = model_builder(
                vocab_size=vocab_size,
                sequence_length=sequence_length,
                optimizer_name=optimizer
            )
            
            # Train model
            training_result = train_model(
                model=model,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                model_name=model_type,
                optimizer_name=optimizer,
                epochs=epochs,
                batch_size=batch_size,
                patience=patience
            )
            
            # Calculate test perplexity
            test_perplexity = calculate_perplexity(
                training_result['model'],
                X_test, y_test,
                batch_size=batch_size
            )
            
            result = training_result['results']
            result['test_perplexity'] = test_perplexity
            
            # Generate sample poems
            print("\nGenerating sample poems...")
            samples_df = generate_multiple_samples(
                training_result['model'],
                tokenizer,
                num_samples=1,  # Just 1 per config for speed
                max_length=30,
                sequence_length=sequence_length
            )
            
            if not samples_df.empty:
                save_generated_samples(samples_df, model_type, optimizer)
                print_sample_poems(samples_df, n=2)
            
            all_results.append(result)
            print(f"\n✓ {model_type.upper()} + {optimizer.upper()} completed!")
            
        except Exception as e:
            print(f"\n✗ Error training {model_type} + {optimizer}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    total_time = time.time() - start_time
    
    # Step 3: Save and analyze results
    print("\n" + "-" * 70)
    print("STEP 3: Analyzing results...")
    print("-" * 70)
    
    results_df = pd.DataFrame(all_results)
    
    # Save results CSV
    results_path = RESULTS_DIR / 'all_results.csv'
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to: {results_path}")
    
    # Create comparison plots
    print("\nCreating comparison plots...")
    create_comparison_plots(results_df)
    
    # Print evaluation summary
    print_evaluation_summary(results_df)
    
    # Save evaluation report
    save_evaluation_report(results_df)
    
    # Final summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"Total training time: {total_time/60:.2f} minutes")
    print(f"Successful experiments: {len(results_df)}/{len(EXPERIMENT_COMBINATIONS)}")
    print(f"Results saved to: {RESULTS_DIR}")
    print("=" * 70)
    
    return results_df


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train all model-optimizer combinations')
    parser.add_argument('--epochs', type=int, default=EPOCHS,
                       help=f'Number of epochs (default: {EPOCHS})')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE,
                       help=f'Batch size (default: {BATCH_SIZE})')
    parser.add_argument('--patience', type=int, default=EARLY_STOPPING_PATIENCE,
                       help=f'Early stopping patience (default: {EARLY_STOPPING_PATIENCE})')
    parser.add_argument('--quick-test', action='store_true',
                       help='Run quick test with minimal epochs')
    
    args = parser.parse_args()
    
    results_df = train_all_combinations(
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        quick_test=args.quick_test
    )
    
    return results_df


if __name__ == "__main__":
    main()

