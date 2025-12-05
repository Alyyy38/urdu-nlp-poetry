# Technical Report: Urdu Poetry Generation using Deep Learning

## 1. Title Page

**Project Title:** Neural Network-Based Urdu Poetry Generation

**Course:** Deep Learning

**Date:** December 2024

---

## 2. Abstract

This project implements and compares three neural network architectures (Simple RNN, LSTM, Transformer) for generating Urdu poetry. Using the Urdu Poetry Dataset from Hugging Face, we train 9 model-optimizer combinations and evaluate them based on perplexity, accuracy, and generation quality.

---

## 3. Problem Statement

### 3.1 Objective
Develop a neural network-based system capable of generating coherent Urdu poetry given a seed word or phrase.

### 3.2 Challenges
- **Urdu Script Handling:** Right-to-left text, complex character combinations
- **Sequence Modeling:** Capturing long-range dependencies in poetry
- **Vocabulary Size:** Large vocabulary with infrequent words
- **Quality Evaluation:** Subjective nature of poetry quality

### 3.3 Research Questions
1. Which architecture performs best for Urdu poetry generation?
2. How does optimizer choice affect training and generation?
3. What is the optimal temperature for sampling?

---

## 4. Methodology

### 4.1 Dataset
- **Source:** ReySajju742/Urdu-Poetry-Dataset (Hugging Face)
- **Size:** ~1,323 poems
- **Format:** Title and content pairs

### 4.2 Preprocessing Pipeline
1. Text cleaning (remove special characters, normalize whitespace)
2. Urdu text normalization (character variants)
3. Tokenization using Keras Tokenizer
4. N-gram sequence generation
5. Train/Val/Test split (80/10/10)

### 4.3 Model Architectures

#### Simple RNN
- Embedding (256 dim)
- 2 SimpleRNN layers (128 units)
- Dropout (0.2)
- Dense output (softmax)

#### LSTM
- Embedding (256 dim)
- 2 LSTM layers (128 units)
- Dropout (0.2)
- Dense output (softmax)

#### Transformer
- Positional Embedding
- 2 Transformer Blocks
- Multi-head Attention (4 heads)
- Feed-forward Network (512 dim)
- Global Average Pooling
- Dense output (softmax)

### 4.4 Optimizers
- **Adam:** lr=0.001, β1=0.9, β2=0.999
- **RMSprop:** lr=0.001, ρ=0.9
- **SGD:** lr=0.01, momentum=0.9

### 4.5 Training Configuration
- Epochs: 30
- Batch Size: 128
- Early Stopping: patience=5
- Loss: Categorical Cross-Entropy

---

## 5. Experiments and Results

### 5.1 Experiment Setup
Total combinations: 3 models × 3 optimizers = 9 experiments

### 5.2 Results Table

| Model | Optimizer | Perplexity | Val Accuracy | Training Time |
|-------|-----------|------------|--------------|---------------|
| RNN | Adam | [VALUE] | [VALUE]% | [VALUE] min |
| RNN | RMSprop | [VALUE] | [VALUE]% | [VALUE] min |
| RNN | SGD | [VALUE] | [VALUE]% | [VALUE] min |
| LSTM | Adam | [VALUE] | [VALUE]% | [VALUE] min |
| LSTM | RMSprop | [VALUE] | [VALUE]% | [VALUE] min |
| LSTM | SGD | [VALUE] | [VALUE]% | [VALUE] min |
| Transformer | Adam | [VALUE] | [VALUE]% | [VALUE] min |
| Transformer | RMSprop | [VALUE] | [VALUE]% | [VALUE] min |
| Transformer | SGD | [VALUE] | [VALUE]% | [VALUE] min |

*Note: Fill in values after running experiments*

### 5.3 Perplexity Comparison
[Insert perplexity_comparison.png]

### 5.4 Training Curves
[Insert training_curves.png]

### 5.5 Perplexity Heatmap
[Insert perplexity_heatmap.png]

---

## 6. Generation Examples

### 6.1 Sample Outputs

**Best Model + Optimizer:**
```
Seed: محبت
Temperature: 0.7
Generated: [INSERT GENERATED TEXT]
```

**Temperature Comparison:**
- T=0.5: More conservative, repetitive
- T=1.0: Balanced diversity
- T=1.3: More creative, sometimes incoherent

### 6.2 Generation Quality Metrics

| Metric | Best Model | Average |
|--------|------------|---------|
| Vocab Diversity | [VALUE] | [VALUE] |
| Repetition Rate | [VALUE] | [VALUE] |
| Bigram Diversity | [VALUE] | [VALUE] |

---

## 7. Hyperparameter Tuning

### 7.1 Parameters Tested
- Embedding dimension: [128, 256, 512]
- Hidden units: [64, 128, 256]
- Dropout rate: [0.1, 0.2, 0.3, 0.4]
- Learning rate: [0.0001, 0.001, 0.01]
- Batch size: [64, 128, 256]

### 7.2 Best Configuration
- Embedding dim: [VALUE]
- Hidden units: [VALUE]
- Dropout: [VALUE]
- Learning rate: [VALUE]

---

## 8. Discussion

### 8.1 Architecture Comparison
- **RNN:** Fastest but struggles with long sequences
- **LSTM:** Good balance of quality and speed
- **Transformer:** Best for capturing patterns, slowest

### 8.2 Optimizer Impact
- **Adam:** Most stable, fastest convergence
- **RMSprop:** Similar to Adam, slightly slower
- **SGD:** Requires careful tuning, can achieve good results

### 8.3 Limitations
1. Limited dataset size
2. No pre-training on larger corpora
3. Difficulty evaluating poetry quality objectively

### 8.4 Future Improvements
1. Use pre-trained language models (GPT-2, BERT)
2. Implement attention visualization
3. Add rhyme and meter constraints
4. Collect human evaluation data

---

## 9. Conclusion

This project successfully implemented and compared neural network architectures for Urdu poetry generation. The [BEST MODEL] with [BEST OPTIMIZER] achieved the lowest perplexity of [VALUE], producing coherent Urdu poetry samples.

Key findings:
1. [Finding 1]
2. [Finding 2]
3. [Finding 3]

---

## 10. References

1. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation.
2. Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS.
3. Urdu Poetry Dataset - Hugging Face

---

## Appendix A: Full Results

[Include all_results.csv content]

## Appendix B: Code Structure

See README.md for project structure and usage instructions.

## Appendix C: Sample Generated Poems

[Include best_samples.txt content]

