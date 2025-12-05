# Urdu Poetry Generation using Deep Learning

Neural network-based Urdu poetry generation system comparing 3 architectures (RNN, LSTM, Transformer) with 3 optimizers (Adam, RMSprop, SGD).

## 📋 Project Overview

This project implements and compares different deep learning architectures for generating Urdu poetry. The system trains on the TACO Urdu Poetry Dataset and generates new poems using various sampling strategies.

### Key Features

- **3 Model Architectures**: Simple RNN, LSTM, Transformer
- **3 Optimizers**: Adam, RMSprop, SGD
- **9 Total Combinations**: Comprehensive comparison of all model-optimizer pairs
- **Automatic Dataset Loading**: Uses Hugging Face datasets library
- **Multiple Generation Strategies**: Temperature sampling, greedy decoding, beam search
- **Comprehensive Evaluation**: Perplexity, accuracy, vocabulary diversity metrics
- **Visualization Suite**: Training curves, comparison charts, heatmaps

## 🗂️ Project Structure

```
Urdu_Poetry_Generation/
├── README.md                     # This file
├── requirements.txt              # Python dependencies
├── config.py                     # Configuration and hyperparameters
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # Dataset loading & exploration
│   ├── preprocessing.py         # Text preprocessing pipeline
│   ├── training.py              # Training loops and callbacks
│   ├── generation.py            # Text generation functions
│   ├── evaluation.py            # Metrics and evaluation
│   └── models/
│       ├── __init__.py
│       ├── rnn_model.py         # Simple RNN implementation
│       ├── lstm_model.py        # LSTM implementation
│       └── transformer_model.py # Transformer implementation
├── experiments/
│   ├── train_all.py             # Train all 9 combinations
│   ├── hyperparameter_tuning.py # Hyperparameter experiments
│   └── generate_samples.py      # Generate poetry samples
├── notebooks/                    # Jupyter notebooks
├── results/
│   ├── models/                  # Saved model weights
│   ├── logs/                    # Training logs
│   ├── generations/             # Generated poetry samples
│   └── visualizations/          # Plots and charts
└── report/                      # Technical report
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd Urdu_Poetry_Generation
pip install -r requirements.txt
```

### 2. Explore the Dataset

```bash
python -c "from src.data_loader import explore_dataset; explore_dataset()"
```

### 3. Preprocess Data

```bash
python -c "from src.preprocessing import load_and_preprocess; load_and_preprocess()"
```

### 4. Train All Models (Full Training)

```bash
python experiments/train_all.py
```

For a quick test (3 epochs only):
```bash
python experiments/train_all.py --quick-test
```

### 5. Generate Poetry Samples

```bash
python experiments/generate_samples.py
```

### 6. Run Hyperparameter Tuning (Optional)

```bash
python experiments/hyperparameter_tuning.py --model lstm
```

## 📊 Expected Results

After training, you should see:
- Model weights in `results/models/`
- Training curves in `results/visualizations/`
- Generated poems in `results/generations/`
- Results summary in `results/all_results.csv`

### Sample Output Metrics

| Model | Optimizer | Perplexity | Accuracy | Time (min) |
|-------|-----------|------------|----------|------------|
| LSTM  | Adam      | ~80-150    | 25-35%   | 15-30      |
| Transformer | Adam | ~70-120   | 30-40%   | 30-60      |
| RNN   | Adam      | ~100-200   | 20-30%   | 10-20      |

*Note: Actual results depend on training duration and hardware.*

## 🧠 Model Architectures

### Simple RNN
- 2 SimpleRNN layers with dropout
- Good for baseline comparison
- Fastest training time

### LSTM
- 2 LSTM layers with recurrent dropout
- Better at capturing long-term dependencies
- Best balance of quality and speed

### Transformer
- Custom implementation with multi-head attention
- Position embeddings + transformer blocks
- Best for complex patterns, slowest to train

## ⚙️ Configuration

Edit `config.py` to modify:

```python
# Training Parameters
EPOCHS = 30
BATCH_SIZE = 128
EARLY_STOPPING_PATIENCE = 5

# Model Parameters
EMBEDDING_DIM = 256
RNN_UNITS = 128
LSTM_UNITS = 128

# Transformer Parameters
NUM_HEADS = 4
FF_DIM = 512
NUM_TRANSFORMER_BLOCKS = 2

# Generation Parameters
SEED_WORDS = ["محبت", "دل", "شام", "یاد", "خوشی"]
TEMPERATURES = [0.5, 0.7, 1.0, 1.3]
GENERATION_LENGTH = 50
```

## 📈 Visualization Examples

The project generates:
1. **Perplexity Comparison** - Bar chart of all 9 combinations
2. **Training Curves** - Loss and accuracy per epoch
3. **Perplexity Heatmap** - Models vs Optimizers
4. **Combined Metrics** - Multi-panel comparison

## 🎯 Evaluation Metrics

- **Perplexity**: Lower is better (measure of prediction confidence)
- **Accuracy**: Word prediction accuracy
- **Vocabulary Diversity**: Unique words / Total words
- **Repetition Rate**: How often words are repeated
- **Bigram Diversity**: Uniqueness of word pairs

## 📝 Generated Poetry Example

```urdu
Seed: محبت | Temperature: 0.7
-----------------------------------------
محبت کے سفر میں جو ملے تھے وہ لمحے
دل کی گہرائیوں میں بسے ہیں آج بھی
...
```

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| Dataset not loading | Run `huggingface-cli login` |
| Out of memory | Reduce BATCH_SIZE or MAX_SEQUENCE_LENGTH |
| Slow training | Use GPU if available |
| Poor generation | Train for more epochs, tune temperature |
| Urdu not displaying | Install Urdu fonts, use UTF-8 |

## 📚 Dependencies

- TensorFlow >= 2.15.0
- Keras >= 2.15.0
- Hugging Face datasets >= 2.14.0
- NumPy, Pandas, Matplotlib, Seaborn

## 🔧 Hardware Requirements

- **Minimum**: 8GB RAM, CPU
- **Recommended**: 16GB RAM, GPU (NVIDIA)
- **Training Time**: 2-4 hours (CPU), 30-60 minutes (GPU)

## 📖 References

- [Urdu Poetry Dataset](https://huggingface.co/datasets/ReySajju742/Urdu-Poetry-Dataset)
- [TensorFlow Text Generation](https://www.tensorflow.org/text/tutorials/text_generation)
- [Attention Is All You Need (Transformer)](https://arxiv.org/abs/1706.03762)

## 📄 License

This project is for educational purposes.

---

**Happy Poetry Generation! 🎭**

