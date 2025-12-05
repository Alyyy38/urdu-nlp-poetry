"""
Quick Start Script for Urdu Poetry Generation (PyTorch)
Runs the complete pipeline: explore → preprocess → train → generate
"""
import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from config import RANDOM_SEED, print_config, BATCH_SIZE
import numpy as np
import torch

# Set seeds for reproducibility
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


def run_exploration():
    """Run data exploration"""
    print("\n" + "=" * 70)
    print("STEP 1: DATA EXPLORATION")
    print("=" * 70)
    
    from explore_data import main as explore_main
    df, stats = explore_main()
    return df, stats


def run_preprocessing():
    """Run preprocessing pipeline"""
    print("\n" + "=" * 70)
    print("STEP 2: PREPROCESSING")
    print("=" * 70)
    
    from src.preprocessing import load_and_preprocess, get_preprocessing_stats, create_dataloaders
    data = load_and_preprocess()
    get_preprocessing_stats(data)
    return data


def run_training(data, model_type='lstm', optimizer='adam', epochs=10, batch_size=64):
    """Train a single model"""
    print("\n" + "=" * 70)
    print(f"STEP 3: TRAINING ({model_type.upper()} + {optimizer.upper()})")
    print("=" * 70)
    
    from src.preprocessing import create_dataloaders
    from src.training import train_model, get_model_builder
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_dataloaders(data, batch_size=batch_size)
    
    # Build model
    model_builder = get_model_builder(model_type)
    model = model_builder(
        vocab_size=data['vocab_size'],
        sequence_length=data['max_sequence_length']
    )
    
    print(f"\nModel: {model_type.upper()}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        model_name=model_type,
        optimizer_name=optimizer,
        epochs=epochs,
        patience=3
    )
    
    return result, test_loader


def run_generation(model, tokenizer, sequence_length):
    """Generate sample poems"""
    print("\n" + "=" * 70)
    print("STEP 4: GENERATING POETRY")
    print("=" * 70)
    
    from src.generation import generate_multiple_samples, print_sample_poems
    from config import SEED_WORDS
    
    device = next(model.parameters()).device
    
    # Generate samples
    samples_df = generate_multiple_samples(
        model=model,
        tokenizer=tokenizer,
        seed_words=SEED_WORDS[:5],
        temperatures=[0.7, 1.0],
        num_samples=1,
        max_length=30,
        sequence_length=sequence_length,
        device=device
    )
    
    print_sample_poems(samples_df, n=5)
    
    return samples_df


def main():
    """Main quick start entry point"""
    parser = argparse.ArgumentParser(
        description='Quick Start - Urdu Poetry Generation (PyTorch)',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--model', type=str, default='lstm',
                       choices=['rnn', 'lstm', 'transformer'],
                       help='Model type (default: lstm)')
    parser.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'rmsprop', 'sgd'],
                       help='Optimizer (default: adam)')
    parser.add_argument('--epochs', type=int, default=5,
                       help='Number of epochs (default: 5)')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Batch size (default: 64)')
    parser.add_argument('--skip-explore', action='store_true',
                       help='Skip data exploration')
    
    args = parser.parse_args()
    
    # Print configuration
    print_config()
    
    print("\n" + "=" * 70)
    print("URDU POETRY GENERATION - QUICK START (PyTorch)")
    print("=" * 70)
    print(f"Model: {args.model.upper()}")
    print(f"Optimizer: {args.optimizer.upper()}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 70)
    
    # Step 1: Exploration (optional)
    if not args.skip_explore:
        run_exploration()
    
    # Step 2: Preprocessing
    data = run_preprocessing()
    
    # Step 3: Training
    result, test_loader = run_training(
        data,
        model_type=args.model,
        optimizer=args.optimizer,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    
    # Step 4: Generation
    samples = run_generation(
        model=result['model'],
        tokenizer=data['tokenizer'],
        sequence_length=data['max_sequence_length']
    )
    
    # Final Summary
    print("\n" + "=" * 70)
    print("QUICK START COMPLETE!")
    print("=" * 70)
    print(f"\nResults:")
    print(f"  • Model: {args.model.upper()} + {args.optimizer.upper()}")
    print(f"  • Best Validation Loss: {result['results']['best_val_loss']:.4f}")
    print(f"  • Perplexity: {result['results']['perplexity']:.2f}")
    print(f"  • Training Time: {result['results']['training_time_minutes']:.2f} min")
    print(f"  • Model saved to: {result['model_dir']}")
    print(f"\nGenerated {len(samples)} poetry samples!")
    print("=" * 70)


if __name__ == "__main__":
    main()
