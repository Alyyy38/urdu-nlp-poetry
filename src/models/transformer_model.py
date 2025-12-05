"""
Transformer Model for Urdu Poetry Generation (PyTorch)
"""
import sys
import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import (
    EMBEDDING_DIM, NUM_HEADS, FF_DIM, NUM_TRANSFORMER_BLOCKS,
    DROPOUT_RATE, MAX_SEQUENCE_LENGTH
)


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """Single transformer block"""
    
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1):
        super(TransformerBlock, self).__init__()
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model)
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_output, _ = self.attention(x, x, x, attn_mask=mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward with residual connection
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        
        return x


class TransformerModel(nn.Module):
    """Transformer model for text generation"""
    
    def __init__(
        self,
        vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        num_blocks=NUM_TRANSFORMER_BLOCKS,
        max_seq_len=MAX_SEQUENCE_LENGTH,
        dropout=DROPOUT_RATE
    ):
        super(TransformerModel, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        
        # Token embedding
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(embedding_dim, max_seq_len, dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads, ff_dim, dropout)
            for _ in range(num_blocks)
        ])
        
        # Global average pooling will be done in forward
        
        # Output layers
        self.fc1 = nn.Linear(embedding_dim, ff_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(ff_dim, vocab_size)
    
    def forward(self, x):
        # x: (batch_size, seq_len)
        
        # Embedding + positional encoding
        x = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        x = self.pos_encoding(x)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Global average pooling
        x = x.mean(dim=1)  # (batch_size, embedding_dim)
        
        # Output layers
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        logits = self.fc2(x)  # (batch_size, vocab_size)
        
        return logits


def build_transformer_model(vocab_size, embedding_dim=EMBEDDING_DIM, num_heads=NUM_HEADS,
                           ff_dim=FF_DIM, num_blocks=NUM_TRANSFORMER_BLOCKS,
                           dropout_rate=DROPOUT_RATE, sequence_length=MAX_SEQUENCE_LENGTH, **kwargs):
    """Build Transformer model"""
    return TransformerModel(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        ff_dim=ff_dim,
        num_blocks=num_blocks,
        max_seq_len=sequence_length,
        dropout=dropout_rate
    )


def print_model_summary(model):
    """Print model summary"""
    print("\n" + "=" * 60)
    print("TRANSFORMER MODEL SUMMARY")
    print("=" * 60)
    print(model)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nTotal Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print("=" * 60)


if __name__ == "__main__":
    # Test model
    vocab_size = 10000
    model = build_transformer_model(vocab_size, sequence_length=19)
    print_model_summary(model)
    
    # Test forward pass
    x = torch.randint(0, vocab_size, (32, 19))
    logits = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {logits.shape}")
