"""
Training Module for Urdu Poetry Generation (PyTorch)
Handles model training, validation, and logging
"""
import os
import sys
import time
import json
import logging
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from config import (
    EPOCHS, BATCH_SIZE, EARLY_STOPPING_PATIENCE,
    MODELS_DIR, LOGS_DIR, VISUALIZATIONS_DIR, OPTIMIZERS
)
from src.preprocessing import PoetryDataset

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_optimizer(model, optimizer_name):
    """Get optimizer by name"""
    params = OPTIMIZERS.get(optimizer_name.lower(), OPTIMIZERS['adam'])
    
    if optimizer_name.lower() == 'adam':
        return optim.Adam(model.parameters(), lr=params['learning_rate'],
                         betas=(params['beta_1'], params['beta_2']))
    elif optimizer_name.lower() == 'rmsprop':
        return optim.RMSprop(model.parameters(), lr=params['learning_rate'],
                            alpha=params['rho'])
    elif optimizer_name.lower() == 'sgd':
        return optim.SGD(model.parameters(), lr=params['learning_rate'],
                        momentum=params['momentum'])
    else:
        return optim.Adam(model.parameters(), lr=0.001)


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for batch_x, batch_y in pbar:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        if hasattr(model, 'lstm') or hasattr(model, 'rnn'):
            outputs, _ = model(batch_x)
        else:
            outputs = model(batch_x)
        
        loss = criterion(outputs, batch_y)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += batch_y.size(0)
        correct += predicted.eq(batch_y).sum().item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%'
        })
    
    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total
    
    return avg_loss, accuracy


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            if hasattr(model, 'lstm') or hasattr(model, 'rnn'):
                outputs, _ = model(batch_x)
            else:
                outputs = model(batch_x)
            
            loss = criterion(outputs, batch_y)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()
    
    avg_loss = total_loss / len(val_loader)
    accuracy = correct / total
    
    return avg_loss, accuracy


def train_model(
    model,
    train_loader,
    val_loader,
    model_name,
    optimizer_name,
    epochs=EPOCHS,
    patience=EARLY_STOPPING_PATIENCE,
    device=None
):
    """Train the model with early stopping"""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    
    print("\n" + "=" * 60)
    print(f"TRAINING {model_name.upper()} + {optimizer_name.upper()}")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print(f"Early Stopping Patience: {patience}")
    
    # Setup
    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer(model, optimizer_name)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=patience//2)
    
    # Create save directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = MODELS_DIR / f"{model_name}_{optimizer_name}_{timestamp}"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'lr': []
    }
    
    best_val_loss = float('inf')
    best_epoch = 0
    no_improve = 0
    start_time = time.time()
    
    print("\n" + "-" * 60)
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        
        # Train
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Learning rate scheduler
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)
        
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        print(f"  Learning Rate: {current_lr:.6f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, save_dir / 'best_model.pt')
            print("  ✓ New best model saved!")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"\n  Early stopping triggered at epoch {epoch+1}")
                break
    
    training_time = time.time() - start_time
    
    # Calculate perplexity
    perplexity = np.exp(best_val_loss)
    
    # Save results
    results = {
        'model_name': model_name,
        'optimizer': optimizer_name,
        'best_epoch': best_epoch,
        'total_epochs': len(history['train_loss']),
        'best_val_loss': best_val_loss,
        'best_val_accuracy': history['val_acc'][best_epoch-1],
        'final_train_loss': history['train_loss'][-1],
        'final_train_accuracy': history['train_acc'][-1],
        'perplexity': perplexity,
        'training_time_seconds': training_time,
        'training_time_minutes': training_time / 60,
        'model_dir': str(save_dir)
    }
    
    # Save results JSON
    with open(save_dir / 'training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save history
    with open(save_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    # Plot training curves
    plot_training_history(history, model_name, optimizer_name, save_dir)
    
    # Print summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best Epoch: {best_epoch}")
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Best Val Accuracy: {results['best_val_accuracy']:.4f}")
    print(f"Perplexity: {perplexity:.2f}")
    print(f"Training Time: {training_time/60:.2f} minutes")
    print(f"Model saved to: {save_dir}")
    print("=" * 60)
    
    # Load best model
    checkpoint = torch.load(save_dir / 'best_model.pt')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return {
        'results': results,
        'history': history,
        'model': model,
        'model_dir': save_dir
    }


def plot_training_history(history, model_name, optimizer_name, save_dir):
    """Plot training curves"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title(f'{model_name.upper()} + {optimizer_name.upper()} - Loss', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 'r-', label='Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title(f'{model_name.upper()} + {optimizer_name.upper()} - Accuracy', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Training curves saved to {save_dir / 'training_curves.png'}")


def calculate_perplexity(model, test_loader, device=None):
    """Calculate perplexity on test set"""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    model.eval()
    
    criterion = nn.CrossEntropyLoss()
    total_loss = 0
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            if hasattr(model, 'lstm') or hasattr(model, 'rnn'):
                outputs, _ = model(batch_x)
            else:
                outputs = model(batch_x)
            
            loss = criterion(outputs, batch_y)
            total_loss += loss.item()
    
    avg_loss = total_loss / len(test_loader)
    perplexity = np.exp(avg_loss)
    
    return perplexity


def get_model_builder(model_type):
    """Get model builder function by type"""
    from src.models import build_rnn_model, build_lstm_model, build_transformer_model
    
    builders = {
        'rnn': build_rnn_model,
        'lstm': build_lstm_model,
        'transformer': build_transformer_model
    }
    
    if model_type not in builders:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return builders[model_type]


def load_trained_model(model_dir, model_type, vocab_size, sequence_length):
    """Load a trained model from directory"""
    from src.models import build_rnn_model, build_lstm_model, build_transformer_model
    
    model_path = Path(model_dir) / 'best_model.pt'
    
    # Build model architecture
    builder = get_model_builder(model_type)
    model = builder(vocab_size=vocab_size, sequence_length=sequence_length)
    
    # Load weights
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    logger.info(f"Model loaded from {model_path}")
    return model


if __name__ == "__main__":
    print("Training module loaded successfully.")
