"""
Text Preprocessing Module for Urdu Poetry Generation (PyTorch)
Handles text cleaning, tokenization, and sequence generation
"""
import os
import sys
import re
import pickle
import logging
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from config import (
    MAX_SEQUENCE_LENGTH, TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT,
    MIN_WORD_FREQUENCY, RANDOM_SEED, RESULTS_DIR
)
from src.data_loader import load_dataset, clean_dataset

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Path to save tokenizer
TOKENIZER_PATH = RESULTS_DIR / "tokenizer.pkl"


class SimpleTokenizer:
    """Simple tokenizer for Urdu text"""
    
    def __init__(self, oov_token='<OOV>', pad_token='<PAD>'):
        self.word_index = {pad_token: 0, oov_token: 1}
        self.index_word = {0: pad_token, 1: oov_token}
        self.oov_token = oov_token
        self.pad_token = pad_token
        self.word_counts = Counter()
    
    def fit_on_texts(self, texts):
        """Build vocabulary from texts"""
        for text in texts:
            words = text.split()
            self.word_counts.update(words)
        
        # Add words to vocabulary (sorted by frequency)
        idx = len(self.word_index)
        for word, count in self.word_counts.most_common():
            if word not in self.word_index:
                self.word_index[word] = idx
                self.index_word[idx] = word
                idx += 1
    
    def texts_to_sequences(self, texts):
        """Convert texts to sequences of integers"""
        sequences = []
        for text in texts:
            seq = []
            for word in text.split():
                if word in self.word_index:
                    seq.append(self.word_index[word])
                else:
                    seq.append(self.word_index[self.oov_token])
            sequences.append(seq)
        return sequences
    
    def sequences_to_texts(self, sequences):
        """Convert sequences back to texts"""
        texts = []
        for seq in sequences:
            words = []
            for idx in seq:
                if idx in self.index_word:
                    words.append(self.index_word[idx])
            texts.append(' '.join(words))
        return texts


class PoetryDataset(Dataset):
    """PyTorch Dataset for poetry sequences"""
    
    def __init__(self, X, y):
        self.X = torch.LongTensor(X)
        self.y = torch.LongTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def clean_urdu_text(text):
    """Clean Urdu text while preserving Urdu characters"""
    if not isinstance(text, str):
        text = str(text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Keep Urdu characters, Arabic characters, numbers, and basic punctuation
    text = re.sub(r'[^\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\s\d۰-۹،۔؟!]', '', text)
    
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()


def normalize_urdu_text(text):
    """Normalize Urdu text"""
    if not isinstance(text, str):
        text = str(text)
    
    normalizations = {
        'ك': 'ک', 'ي': 'ی', 'ه': 'ہ', 'ۃ': 'ہ',
        'ؤ': 'و', 'إ': 'ا', 'أ': 'ا'
    }
    
    for old, new in normalizations.items():
        text = text.replace(old, new)
    
    return text


def preprocess_text(text):
    """Full preprocessing pipeline for a single text"""
    text = clean_urdu_text(text)
    text = normalize_urdu_text(text)
    return text


def preprocess_dataframe(df):
    """Preprocess all poems in DataFrame"""
    logger.info("Preprocessing text...")
    
    df = df.copy()
    df['content_clean'] = df['content'].apply(preprocess_text)
    
    # Remove empty entries after cleaning
    df = df[df['content_clean'].str.strip() != '']
    df = df[df['content_clean'].str.len() >= 10]
    
    logger.info(f"Preprocessed {len(df)} poems")
    return df.reset_index(drop=True)


def pad_sequences(sequences, maxlen, padding='pre', value=0):
    """Pad sequences to same length"""
    padded = np.full((len(sequences), maxlen), value, dtype=np.int64)
    
    for i, seq in enumerate(sequences):
        if len(seq) > maxlen:
            if padding == 'pre':
                padded[i] = seq[-maxlen:]
            else:
                padded[i] = seq[:maxlen]
        else:
            if padding == 'pre':
                padded[i, -len(seq):] = seq
            else:
                padded[i, :len(seq)] = seq
    
    return padded


def create_sequences(texts, tokenizer, max_length=MAX_SEQUENCE_LENGTH):
    """Create n-gram sequences for next-word prediction"""
    input_sequences = []
    
    logger.info("Creating sequences...")
    
    for text in tqdm(texts, desc="Creating sequences"):
        token_list = tokenizer.texts_to_sequences([text])[0]
        
        # Create n-gram sequences
        for i in range(1, len(token_list)):
            n_gram_sequence = token_list[:i + 1]
            input_sequences.append(n_gram_sequence)
    
    logger.info(f"Created {len(input_sequences)} sequences")
    
    # Pad sequences
    input_sequences = pad_sequences(input_sequences, maxlen=max_length, padding='pre')
    
    # Split into X (input) and y (target)
    X = input_sequences[:, :-1]
    y = input_sequences[:, -1]
    
    return X, y


def split_data(X, y, train_ratio=TRAIN_SPLIT, val_ratio=VAL_SPLIT, random_state=RANDOM_SEED):
    """Split data into train, validation, and test sets"""
    test_val_ratio = 1 - train_ratio
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_val_ratio, random_state=random_state
    )
    
    val_ratio_adjusted = val_ratio / (val_ratio + (1 - train_ratio - val_ratio))
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1-val_ratio_adjusted, random_state=random_state
    )
    
    logger.info(f"Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def save_tokenizer(tokenizer, path=TOKENIZER_PATH):
    """Save tokenizer to file"""
    with open(path, 'wb') as f:
        pickle.dump(tokenizer, f)
    logger.info(f"Tokenizer saved to {path}")


def load_tokenizer(path=TOKENIZER_PATH):
    """Load tokenizer from file"""
    with open(path, 'rb') as f:
        tokenizer = pickle.load(f)
    logger.info(f"Tokenizer loaded from {path}")
    return tokenizer


def get_vocab_size(tokenizer):
    """Get vocabulary size from tokenizer"""
    return len(tokenizer.word_index)


def load_and_preprocess(max_sequence_length=MAX_SEQUENCE_LENGTH, save_tokenizer_flag=True):
    """Complete data loading and preprocessing pipeline"""
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING PIPELINE")
    print("=" * 60)
    
    # Step 1: Load dataset
    print("\n[1/6] Loading dataset...")
    df = load_dataset()
    df = clean_dataset(df)
    
    # Step 2: Preprocess text
    print("\n[2/6] Preprocessing text...")
    df = preprocess_dataframe(df)
    texts = df['content_clean'].tolist()
    
    # Step 3: Build tokenizer
    print("\n[3/6] Building tokenizer...")
    tokenizer = SimpleTokenizer()
    tokenizer.fit_on_texts(texts)
    vocab_size = get_vocab_size(tokenizer)
    
    # Step 4: Create sequences
    print("\n[4/6] Creating sequences...")
    X, y = create_sequences(texts, tokenizer, max_sequence_length)
    
    # Step 5: Split data
    print("\n[5/6] Splitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    
    # Step 6: Save tokenizer
    if save_tokenizer_flag:
        print("\n[6/6] Saving tokenizer...")
        save_tokenizer(tokenizer)
    
    # Print summary
    print("\n" + "=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)
    print(f"Vocabulary Size: {vocab_size:,}")
    print(f"Max Sequence Length: {max_sequence_length}")
    print(f"Total Sequences: {len(X):,}")
    print(f"Training Sequences: {len(X_train):,}")
    print(f"Validation Sequences: {len(X_val):,}")
    print(f"Test Sequences: {len(X_test):,}")
    print(f"Input Shape: {X_train.shape}")
    print("=" * 60)
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'tokenizer': tokenizer,
        'vocab_size': vocab_size,
        'max_sequence_length': max_sequence_length - 1,
        'num_train': len(X_train),
        'num_val': len(X_val),
        'num_test': len(X_test)
    }


def get_preprocessing_stats(data_dict):
    """Print preprocessing statistics"""
    print("\n" + "=" * 60)
    print("PREPROCESSING STATISTICS")
    print("=" * 60)
    print(f"Vocabulary Size: {data_dict['vocab_size']:,}")
    print(f"Max Sequence Length: {data_dict['max_sequence_length']}")
    print(f"Training Sequences: {data_dict['num_train']:,}")
    print(f"Validation Sequences: {data_dict['num_val']:,}")
    print(f"Test Sequences: {data_dict['num_test']:,}")
    print("=" * 60)


def create_dataloaders(data, batch_size=64):
    """Create PyTorch DataLoaders"""
    train_dataset = PoetryDataset(data['X_train'], data['y_train'])
    val_dataset = PoetryDataset(data['X_val'], data['y_val'])
    test_dataset = PoetryDataset(data['X_test'], data['y_test'])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    data = load_and_preprocess()
    get_preprocessing_stats(data)
