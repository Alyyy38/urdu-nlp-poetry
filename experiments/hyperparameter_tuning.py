"""
Hyperparameter Tuning Experiments
Systematic experimentation with different hyperparameters
"""
import sys
import time
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
import tensorflow as tf

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from config import (
    HYPERPARAM_RANGES, EPOCHS, BATCH_SIZE,
    EMBEDDING_DIM, RNN_UNITS, LSTM_UNITS, DROPOUT_RATE,
    NUM_HEADS, FF_DIM, NUM_TRANSFORMER_BLOCKS,
    RANDOM_SEED, RESULTS_DIR, MODELS_DIR
)
from src.preprocessing import load_and_preprocess
from src.models import build_rnn_model, build_lstm_model, build_transformer_model
from src.training import train_model, calculate_perplexity

# Set random seed
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


class HyperparameterTuner:
    """Hyperparameter tuning class"""
    
    def __init__(self, data, base_model='lstm', base_optimizer='adam'):
        """
        Initialize tuner
        
        Args:
            data: Preprocessed data dictionary
            base_model: Base model type to tune
            base_optimizer: Base optimizer to use
        """
        self.data = data
        self.base_model = base_model
        self.base_optimizer = base_optimizer
        self.results = []
        
        # Extract data
        self.X_train = data['X_train']
        self.y_train = data['y_train']
        self.X_val = data['X_val']
        self.y_val = data['y_val']
        self.X_test = data['X_test']
        self.y_test = data['y_test']
        self.vocab_size = data['vocab_size']
        self.sequence_length = data['max_sequence_length']
    
    def get_baseline_config(self):
        """Get baseline configuration"""
        return {
            'embedding_dim': EMBEDDING_DIM,
            'rnn_units': RNN_UNITS,
            'lstm_units': LSTM_UNITS,
            'dropout_rate': DROPOUT_RATE,
            'num_heads': NUM_HEADS,
            'ff_dim': FF_DIM,
            'num_blocks': NUM_TRANSFORMER_BLOCKS,
            'batch_size': BATCH_SIZE,
            'epochs': 10  # Reduced for tuning
        }
    
    def run_experiment(self, param_name, param_value, config):
        """
        Run single experiment with given parameter
        
        Args:
            param_name: Name of parameter being tuned
            param_value: Value of parameter
            config: Full configuration dictionary
            
        Returns:
            dict: Experiment results
        """
        print(f"\n  Testing {param_name}={param_value}...")
        
        try:
            # Build model based on type
            if self.base_model == 'rnn':
                model = build_rnn_model(
                    vocab_size=self.vocab_size,
                    embedding_dim=config.get('embedding_dim', EMBEDDING_DIM),
                    rnn_units=config.get('rnn_units', RNN_UNITS),
                    dropout_rate=config.get('dropout_rate', DROPOUT_RATE),
                    sequence_length=self.sequence_length,
                    optimizer_name=self.base_optimizer
                )
            elif self.base_model == 'lstm':
                model = build_lstm_model(
                    vocab_size=self.vocab_size,
                    embedding_dim=config.get('embedding_dim', EMBEDDING_DIM),
                    lstm_units=config.get('lstm_units', LSTM_UNITS),
                    dropout_rate=config.get('dropout_rate', DROPOUT_RATE),
                    sequence_length=self.sequence_length,
                    optimizer_name=self.base_optimizer
                )
            else:  # transformer
                model = build_transformer_model(
                    vocab_size=self.vocab_size,
                    embedding_dim=config.get('embedding_dim', EMBEDDING_DIM),
                    num_heads=config.get('num_heads', NUM_HEADS),
                    ff_dim=config.get('ff_dim', FF_DIM),
                    num_blocks=config.get('num_blocks', NUM_TRANSFORMER_BLOCKS),
                    dropout_rate=config.get('dropout_rate', DROPOUT_RATE),
                    sequence_length=self.sequence_length,
                    optimizer_name=self.base_optimizer
                )
            
            # Train model
            start_time = time.time()
            
            history = model.fit(
                self.X_train, self.y_train,
                validation_data=(self.X_val, self.y_val),
                epochs=config.get('epochs', 10),
                batch_size=config.get('batch_size', BATCH_SIZE),
                verbose=0
            )
            
            training_time = time.time() - start_time
            
            # Get metrics
            best_val_loss = min(history.history['val_loss'])
            best_val_acc = max(history.history['val_accuracy'])
            perplexity = np.exp(best_val_loss)
            
            result = {
                'experiment_id': f"{param_name}_{param_value}",
                'parameter': param_name,
                'value': param_value,
                'model': self.base_model,
                'optimizer': self.base_optimizer,
                'perplexity': perplexity,
                'best_val_loss': best_val_loss,
                'best_val_accuracy': best_val_acc,
                'training_time_seconds': training_time,
                'num_epochs': len(history.history['loss'])
            }
            
            print(f"    Perplexity: {perplexity:.2f}, Acc: {best_val_acc:.4f}")
            
            return result
            
        except Exception as e:
            print(f"    Error: {e}")
            return None
    
    def tune_parameter(self, param_name, values):
        """
        Tune a single parameter
        
        Args:
            param_name: Name of parameter to tune
            values: List of values to try
            
        Returns:
            DataFrame with results
        """
        print(f"\n{'='*50}")
        print(f"Tuning {param_name}: {values}")
        print(f"{'='*50}")
        
        baseline = self.get_baseline_config()
        param_results = []
        
        for value in values:
            config = baseline.copy()
            config[param_name] = value
            
            result = self.run_experiment(param_name, value, config)
            if result:
                param_results.append(result)
                self.results.append(result)
        
        # Find best value
        if param_results:
            results_df = pd.DataFrame(param_results)
            best_idx = results_df['perplexity'].idxmin()
            best = results_df.loc[best_idx]
            print(f"\n  Best {param_name}: {best['value']} (Perplexity: {best['perplexity']:.2f})")
        
        return pd.DataFrame(param_results)
    
    def run_all_tuning(self, save_results=True):
        """
        Run tuning for all parameters in HYPERPARAM_RANGES
        
        Args:
            save_results: Whether to save results to file
            
        Returns:
            DataFrame with all results
        """
        print("\n" + "=" * 70)
        print("HYPERPARAMETER TUNING")
        print("=" * 70)
        print(f"Base Model: {self.base_model.upper()}")
        print(f"Base Optimizer: {self.base_optimizer.upper()}")
        print(f"Parameters to tune: {list(HYPERPARAM_RANGES.keys())}")
        
        start_time = time.time()
        
        # Tune each parameter
        for param_name, values in HYPERPARAM_RANGES.items():
            # Skip parameters not relevant to current model
            if self.base_model == 'rnn' and param_name in ['lstm_units', 'num_heads', 'ff_dim', 'num_transformer_blocks']:
                continue
            if self.base_model == 'lstm' and param_name in ['rnn_units', 'num_heads', 'ff_dim', 'num_transformer_blocks']:
                continue
            if self.base_model == 'transformer' and param_name in ['rnn_units', 'lstm_units']:
                continue
            
            self.tune_parameter(param_name, values)
        
        total_time = time.time() - start_time
        
        # Compile results
        results_df = pd.DataFrame(self.results)
        
        if save_results and not results_df.empty:
            # Save to CSV
            output_path = RESULTS_DIR / f'hyperparameter_tuning_{self.base_model}.csv'
            results_df.to_csv(output_path, index=False)
            print(f"\nResults saved to: {output_path}")
            
            # Save summary
            self._save_summary(results_df, total_time)
        
        print(f"\nTotal tuning time: {total_time/60:.2f} minutes")
        
        return results_df
    
    def _save_summary(self, results_df, total_time):
        """Save tuning summary"""
        summary_path = RESULTS_DIR / f'hyperparameter_summary_{self.base_model}.txt'
        
        with open(summary_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("HYPERPARAMETER TUNING SUMMARY\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"Model: {self.base_model.upper()}\n")
            f.write(f"Optimizer: {self.base_optimizer.upper()}\n")
            f.write(f"Total experiments: {len(results_df)}\n")
            f.write(f"Total time: {total_time/60:.2f} minutes\n\n")
            
            # Best value per parameter
            f.write("BEST VALUES PER PARAMETER\n")
            f.write("-" * 40 + "\n")
            
            for param in results_df['parameter'].unique():
                subset = results_df[results_df['parameter'] == param]
                best_idx = subset['perplexity'].idxmin()
                best = subset.loc[best_idx]
                f.write(f"{param}: {best['value']} (Perplexity: {best['perplexity']:.2f})\n")
        
        print(f"Summary saved to: {summary_path}")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Hyperparameter tuning')
    parser.add_argument('--model', type=str, default='lstm',
                       choices=['rnn', 'lstm', 'transformer'],
                       help='Model type to tune')
    parser.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'rmsprop', 'sgd'],
                       help='Optimizer to use')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("LOADING DATA...")
    print("=" * 70)
    
    data = load_and_preprocess()
    
    tuner = HyperparameterTuner(
        data,
        base_model=args.model,
        base_optimizer=args.optimizer
    )
    
    results_df = tuner.run_all_tuning()
    
    return results_df


if __name__ == "__main__":
    main()

