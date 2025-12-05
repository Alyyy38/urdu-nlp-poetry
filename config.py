"""
Configuration file for Urdu Poetry Generation Project
Contains all hyperparameters and settings
"""
import os
from pathlib import Path

# =============================================================================
# Project Paths
# =============================================================================
PROJECT_ROOT = Path(__file__).parent
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
LOGS_DIR = RESULTS_DIR / "logs"
GENERATIONS_DIR = RESULTS_DIR / "generations"
VISUALIZATIONS_DIR = RESULTS_DIR / "visualizations"

# Create directories
for dir_path in [RESULTS_DIR, MODELS_DIR, LOGS_DIR, GENERATIONS_DIR, VISUALIZATIONS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Dataset Configuration
# =============================================================================
DATASET_NAME = "ReySajju742/Urdu-Poetry-Dataset"

# Data Split Ratios
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1

# Sequence Parameters
MAX_SEQUENCE_LENGTH = 20
VOCAB_SIZE = None  # Will be set after tokenization
MIN_WORD_FREQUENCY = 2  # Minimum frequency to include word in vocab

# =============================================================================
# Training Parameters
# =============================================================================
EPOCHS = 30
BATCH_SIZE = 128
EARLY_STOPPING_PATIENCE = 5
RANDOM_SEED = 42

# =============================================================================
# Model Parameters - Shared
# =============================================================================
EMBEDDING_DIM = 256
DROPOUT_RATE = 0.2

# RNN Parameters
RNN_UNITS = 128
RNN_LAYERS = 2

# LSTM Parameters
LSTM_UNITS = 128
LSTM_LAYERS = 2

# Transformer Parameters
NUM_HEADS = 4
FF_DIM = 512
NUM_TRANSFORMER_BLOCKS = 2

# =============================================================================
# Optimizer Parameters
# =============================================================================
OPTIMIZERS = {
    'adam': {
        'learning_rate': 0.001,
        'beta_1': 0.9,
        'beta_2': 0.999
    },
    'rmsprop': {
        'learning_rate': 0.001,
        'rho': 0.9
    },
    'sgd': {
        'learning_rate': 0.01,
        'momentum': 0.9
    }
}

# =============================================================================
# Generation Parameters
# =============================================================================
# Urdu seed words for poetry generation
SEED_WORDS = [
    "محبت",      # Love
    "دل",        # Heart
    "شام",       # Evening
    "یاد",       # Memory
    "خوشی",      # Happiness
    "چاند",      # Moon
    "پھول",      # Flower
    "آنکھ",      # Eye
    "زندگی",    # Life
    "خواب"       # Dream
]

TEMPERATURES = [0.5, 0.7, 1.0, 1.3]
GENERATION_LENGTH = 50
NUM_SAMPLES_PER_CONFIG = 3

# =============================================================================
# Model Configurations for Experiments
# =============================================================================
MODEL_TYPES = ['rnn', 'lstm', 'transformer']
OPTIMIZER_TYPES = ['adam', 'rmsprop', 'sgd']

# All 9 combinations
EXPERIMENT_COMBINATIONS = [
    (model, opt) for model in MODEL_TYPES for opt in OPTIMIZER_TYPES
]

# =============================================================================
# Hyperparameter Tuning Ranges
# =============================================================================
HYPERPARAM_RANGES = {
    'embedding_dim': [128, 256, 512],
    'rnn_units': [64, 128, 256],
    'lstm_units': [64, 128, 256],
    'dropout_rate': [0.1, 0.2, 0.3, 0.4],
    'learning_rate': [0.0001, 0.001, 0.01],
    'batch_size': [64, 128, 256],
    'sequence_length': [10, 20, 30, 40],
    'num_heads': [2, 4, 8],
    'ff_dim': [256, 512, 1024],
    'num_transformer_blocks': [1, 2, 3]
}

# =============================================================================
# Utility Functions
# =============================================================================
def print_config():
    """Print current configuration"""
    print("=" * 60)
    print("Urdu Poetry Generation - Configuration")
    print("=" * 60)
    print(f"Dataset: {DATASET_NAME}")
    print(f"Max Sequence Length: {MAX_SEQUENCE_LENGTH}")
    print(f"Embedding Dimension: {EMBEDDING_DIM}")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"\nModels: {MODEL_TYPES}")
    print(f"Optimizers: {OPTIMIZER_TYPES}")
    print(f"Total Combinations: {len(EXPERIMENT_COMBINATIONS)}")
    print("=" * 60)


if __name__ == "__main__":
    print_config()

