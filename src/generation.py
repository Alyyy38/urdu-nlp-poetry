"""
Text Generation Module for Urdu Poetry (PyTorch)
Handles text generation with various sampling strategies
"""
import sys
import logging
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from config import (
    SEED_WORDS, TEMPERATURES, GENERATION_LENGTH,
    NUM_SAMPLES_PER_CONFIG, MAX_SEQUENCE_LENGTH, GENERATIONS_DIR
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def sample_with_temperature(logits, temperature=1.0):
    """
    Sample from logits distribution with temperature
    
    Args:
        logits: Model output logits (before softmax)
        temperature: Sampling temperature
        
    Returns:
        Sampled token index
    """
    if temperature <= 0:
        return logits.argmax().item()
    
    # Apply temperature
    probs = F.softmax(logits / temperature, dim=-1)
    
    # Sample from distribution
    sampled = torch.multinomial(probs, 1)
    return sampled.item()


def generate_text(
    model,
    tokenizer,
    seed_text,
    max_length=GENERATION_LENGTH,
    temperature=1.0,
    sequence_length=MAX_SEQUENCE_LENGTH - 1,
    device=None
):
    """
    Generate text from a seed
    
    Args:
        model: Trained PyTorch model
        tokenizer: Fitted tokenizer
        seed_text: Initial text to start generation
        max_length: Number of words to generate
        temperature: Sampling temperature
        sequence_length: Model input sequence length
        device: Torch device
        
    Returns:
        Generated text string
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    generated_text = seed_text
    
    with torch.no_grad():
        for _ in range(max_length):
            # Tokenize current text
            token_list = tokenizer.texts_to_sequences([generated_text])[0]
            
            # Pad sequence
            if len(token_list) < sequence_length:
                padded = [0] * (sequence_length - len(token_list)) + token_list
            else:
                padded = token_list[-sequence_length:]
            
            # Convert to tensor
            input_tensor = torch.LongTensor([padded]).to(device)
            
            # Get predictions
            if hasattr(model, 'lstm') or hasattr(model, 'rnn'):
                logits, _ = model(input_tensor)
            else:
                logits = model(input_tensor)
            
            # Sample next word
            predicted_idx = sample_with_temperature(logits[0], temperature)
            
            # Convert index to word
            if predicted_idx in tokenizer.index_word:
                predicted_word = tokenizer.index_word[predicted_idx]
                generated_text += ' ' + predicted_word
            else:
                continue
    
    return generated_text


def generate_text_greedy(
    model,
    tokenizer,
    seed_text,
    max_length=GENERATION_LENGTH,
    sequence_length=MAX_SEQUENCE_LENGTH - 1,
    device=None
):
    """Generate text using greedy decoding"""
    return generate_text(model, tokenizer, seed_text, max_length, 
                        temperature=0.0, sequence_length=sequence_length, device=device)


def generate_multiple_samples(
    model,
    tokenizer,
    seed_words=SEED_WORDS,
    temperatures=TEMPERATURES,
    num_samples=NUM_SAMPLES_PER_CONFIG,
    max_length=GENERATION_LENGTH,
    sequence_length=MAX_SEQUENCE_LENGTH - 1,
    device=None
):
    """Generate multiple samples with different seeds and temperatures"""
    if device is None:
        device = next(model.parameters()).device
    
    results = []
    
    total = len(seed_words) * len(temperatures) * num_samples
    pbar = tqdm(total=total, desc="Generating samples")
    
    for seed in seed_words:
        for temp in temperatures:
            for sample_num in range(num_samples):
                try:
                    generated = generate_text(
                        model, tokenizer, seed,
                        max_length=max_length,
                        temperature=temp,
                        sequence_length=sequence_length,
                        device=device
                    )
                    
                    metrics = calculate_generation_metrics(generated)
                    
                    results.append({
                        'seed_word': seed,
                        'temperature': temp,
                        'sample_num': sample_num + 1,
                        'generated_text': generated,
                        **metrics
                    })
                    
                except Exception as e:
                    logger.warning(f"Generation failed for seed='{seed}', temp={temp}: {e}")
                
                pbar.update(1)
    
    pbar.close()
    
    return pd.DataFrame(results)


def calculate_generation_metrics(generated_text):
    """Calculate quality metrics for generated text"""
    words = generated_text.split()
    
    num_words = len(words)
    unique_words = len(set(words))
    
    # Vocabulary diversity
    vocab_diversity = unique_words / num_words if num_words > 0 else 0
    
    # Repetition metrics
    word_counts = Counter(words)
    repeated_words = sum(1 for w, c in word_counts.items() if c > 1)
    repetition_rate = repeated_words / unique_words if unique_words > 0 else 0
    
    # Average word length
    avg_word_length = np.mean([len(w) for w in words]) if words else 0
    
    # Bigram diversity
    bigrams = list(zip(words[:-1], words[1:])) if len(words) > 1 else []
    unique_bigrams = len(set(bigrams))
    bigram_diversity = unique_bigrams / len(bigrams) if bigrams else 0
    
    return {
        'num_words': num_words,
        'unique_words': unique_words,
        'vocab_diversity': vocab_diversity,
        'repetition_rate': repetition_rate,
        'avg_word_length': avg_word_length,
        'bigram_diversity': bigram_diversity
    }


def save_generated_samples(samples_df, model_name, optimizer_name):
    """Save generated samples to file"""
    filename = f"{model_name}_{optimizer_name}_samples.csv"
    filepath = GENERATIONS_DIR / filename
    
    samples_df.to_csv(filepath, index=False, encoding='utf-8')
    logger.info(f"Samples saved to {filepath}")
    
    # Also save a text file
    text_file = GENERATIONS_DIR / f"{model_name}_{optimizer_name}_poems.txt"
    with open(text_file, 'w', encoding='utf-8') as f:
        f.write(f"Generated Urdu Poetry - {model_name.upper()} + {optimizer_name.upper()}\n")
        f.write("=" * 60 + "\n\n")
        
        for idx, row in samples_df.iterrows():
            f.write(f"Seed: {row['seed_word']} | Temperature: {row['temperature']}\n")
            f.write("-" * 40 + "\n")
            f.write(f"{row['generated_text']}\n\n")
    
    logger.info(f"Poems saved to {text_file}")
    
    return filepath


def print_sample_poems(samples_df, n=5):
    """Print sample generated poems"""
    print("\n" + "=" * 60)
    print("SAMPLE GENERATED POEMS")
    print("=" * 60)
    
    for idx, row in samples_df.head(n).iterrows():
        print(f"\nSeed: {row['seed_word']} | Temp: {row['temperature']}")
        print("-" * 40)
        print(row['generated_text'])
        print(f"[Diversity: {row['vocab_diversity']:.3f}, Repetition: {row['repetition_rate']:.3f}]")
    
    print("\n" + "=" * 60)


def evaluate_samples(samples_df):
    """Evaluate quality of generated samples"""
    evaluation = {
        'total_samples': len(samples_df),
        'avg_vocab_diversity': samples_df['vocab_diversity'].mean(),
        'avg_repetition_rate': samples_df['repetition_rate'].mean(),
        'avg_bigram_diversity': samples_df['bigram_diversity'].mean(),
        'avg_words_generated': samples_df['num_words'].mean()
    }
    
    return evaluation


if __name__ == "__main__":
    print("Generation module loaded successfully.")
    print(f"Default seed words: {SEED_WORDS}")
    print(f"Default temperatures: {TEMPERATURES}")
