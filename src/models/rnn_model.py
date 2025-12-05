"""
Simple RNN Model for Urdu Poetry Generation (PyTorch)
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import EMBEDDING_DIM, RNN_UNITS, RNN_LAYERS, DROPOUT_RATE


class RNNModel(nn.Module):
    """Simple RNN model for text generation"""
    
    def __init__(
        self,
        vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_size=RNN_UNITS,
        num_layers=RNN_LAYERS,
        dropout=DROPOUT_RATE
    ):
        super(RNNModel, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # RNN layers
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Output layer
        self.fc = nn.Linear(hidden_size, vocab_size)
    
    def forward(self, x, hidden=None):
        # x: (batch_size, seq_len)
        batch_size = x.size(0)
        
        # Embedding
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        embedded = self.dropout(embedded)
        
        # RNN
        if hidden is None:
            hidden = self.init_hidden(batch_size, x.device)
        
        output, hidden = self.rnn(embedded, hidden)  # output: (batch_size, seq_len, hidden_size)
        
        # Use last output for prediction
        output = output[:, -1, :]  # (batch_size, hidden_size)
        output = self.dropout(output)
        
        # Output layer
        logits = self.fc(output)  # (batch_size, vocab_size)
        
        return logits, hidden
    
    def init_hidden(self, batch_size, device):
        return torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)


def build_rnn_model(vocab_size, embedding_dim=EMBEDDING_DIM, rnn_units=RNN_UNITS,
                   num_layers=RNN_LAYERS, dropout_rate=DROPOUT_RATE, **kwargs):
    """Build RNN model"""
    return RNNModel(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_size=rnn_units,
        num_layers=num_layers,
        dropout=dropout_rate
    )


def print_model_summary(model):
    """Print model summary"""
    print("\n" + "=" * 60)
    print("RNN MODEL SUMMARY")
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
    model = build_rnn_model(vocab_size)
    print_model_summary(model)
    
    # Test forward pass
    x = torch.randint(0, vocab_size, (32, 19))
    logits, hidden = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {logits.shape}")
