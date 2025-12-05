"""
Urdu Poetry Generation - Main Entry Point
Neural network-based Urdu poetry generation system
"""
import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from config import print_config, RANDOM_SEED

import numpy as np
import tensorflow as tf

# Set seeds
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


def explore_data():
    """Explore and visualize the dataset"""
    from src.data_loader import explore_dataset
    return explore_dataset(save_visualizations=True)


def preprocess_data():
    """Run preprocessing pipeline"""
    from src.preprocessing import load_and_preprocess, get_preprocessing_stats
    data = load_and_preprocess()
    get_preprocessing_stats(data)
    return data


def train_single(model_type, optimizer_name, epochs=30, batch_size=128):
    """Train a single model"""
    from src.preprocessing import load_and_preprocess
    from src.training import train_model, get_model_builder
    
    print(f"\nTraining {model_type.upper()} with {optimizer_name.upper()}")
    
    data = load_and_preprocess()
    
    model_builder = get_model_builder(model_type)
    model = model_builder(
        vocab_size=data['vocab_size'],
        sequence_length=data['max_sequence_length'],
        optimizer_name=optimizer_name
    )
    
    result = train_model(
        model=model,
        X_train=data['X_train'],
        y_train=data['y_train'],
        X_val=data['X_val'],
        y_val=data['y_val'],
        model_name=model_type,
        optimizer_name=optimizer_name,
        epochs=epochs,
        batch_size=batch_size
    )
    
    return result


def train_all(quick_test=False):
    """Train all model-optimizer combinations"""
    from experiments.train_all import train_all_combinations
    return train_all_combinations(quick_test=quick_test)


def generate_samples():
    """Generate poetry samples from trained models"""
    from experiments.generate_samples import generate_from_all_models
    return generate_from_all_models()


def tune_hyperparameters(model_type='lstm'):
    """Run hyperparameter tuning"""
    from experiments.hyperparameter_tuning import main as tune_main
    return tune_main()


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Urdu Poetry Generation System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --explore           # Explore dataset
  python main.py --preprocess        # Run preprocessing
  python main.py --train-all         # Train all 9 combinations
  python main.py --train-all --quick # Quick test (3 epochs)
  python main.py --train lstm adam   # Train single model
  python main.py --generate          # Generate poetry samples
  python main.py --tune lstm         # Hyperparameter tuning
        """
    )
    
    # Mode arguments
    parser.add_argument('--explore', action='store_true',
                       help='Explore and visualize the dataset')
    parser.add_argument('--preprocess', action='store_true',
                       help='Run preprocessing pipeline')
    parser.add_argument('--train-all', action='store_true',
                       help='Train all model-optimizer combinations')
    parser.add_argument('--train', nargs=2, metavar=('MODEL', 'OPTIMIZER'),
                       help='Train a single model (rnn/lstm/transformer) with optimizer (adam/rmsprop/sgd)')
    parser.add_argument('--generate', action='store_true',
                       help='Generate poetry samples from trained models')
    parser.add_argument('--tune', type=str, metavar='MODEL',
                       help='Run hyperparameter tuning for specified model')
    
    # Optional arguments
    parser.add_argument('--quick', action='store_true',
                       help='Quick test mode (3 epochs)')
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of training epochs (default: 30)')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size (default: 128)')
    
    args = parser.parse_args()
    
    # Print configuration
    print_config()
    
    # Execute requested action
    if args.explore:
        explore_data()
    
    elif args.preprocess:
        preprocess_data()
    
    elif args.train_all:
        train_all(quick_test=args.quick)
    
    elif args.train:
        model_type, optimizer = args.train
        epochs = 3 if args.quick else args.epochs
        train_single(model_type, optimizer, epochs=epochs, batch_size=args.batch_size)
    
    elif args.generate:
        generate_samples()
    
    elif args.tune:
        tune_hyperparameters(args.tune)
    
    else:
        # Default: show help
        parser.print_help()
        print("\n" + "=" * 60)
        print("Recommended workflow:")
        print("1. python main.py --explore")
        print("2. python main.py --preprocess")
        print("3. python main.py --train-all --quick  # Quick test")
        print("4. python main.py --train-all          # Full training")
        print("5. python main.py --generate")
        print("=" * 60)


if __name__ == "__main__":
    main()

