# Arabic Dialect Identification using AraBERT

A deep learning model for classifying Arabic text into 6 major dialects using fine-tuned AraBERT.

## Supported Dialects

| Code | Dialect | Region |
|------|---------|--------|
| **MSA** | Modern Standard Arabic | Formal/Written |
| **BEI** | Beirut | Lebanese |
| **CAI** | Cairo | Egyptian |
| **DOH** | Doha | Gulf |
| **RAB** | Rabat | Moroccan |
| **TUN** | Tunis | Tunisian |

## Model Performance

| Metric | Score |
|--------|-------|
| **Best Val F1** | **88.16%** |
| **Val Accuracy** | 87.98% |
| **Training Epochs** | 4 |
| **Batch Size** | 128 |

### Per-Class Performance

| Dialect | Precision | Recall | F1-Score |
|---------|-----------|--------|----------|
| MSA | 91.34% | 94.89% | **93.08%** |
| RAB | 91.14% | 90.33% | 90.74% |
| TUN | 91.86% | 86.56% | 89.13% |
| BEI | 87.76% | 83.67% | 85.67% |
| CAI | 87.01% | 84.11% | 85.54% |
| DOH | 79.74% | 88.33% | 83.82% |

## Installation

```bash
pip install transformers torch pandas numpy
```

## Usage

### 1. Interactive Mode (Default)

```bash
python inference.py --interactive
```

Or simply:

```bash
python inference.py
```

This lets you type Arabic text and get predictions with confidence scores.

**Example output:**
```
Enter text: شنو هاد الشي

========================================
Predicted Dialect: RAB (Rabat (Moroccan))
========================================

Confidence scores:
  RAB (Rabat (Moroccan)         ):  85.23% █████████████████████████
  TUN (Tunis (Tunisian)         ):   8.12% ██
  DOH (Doha (Gulf)              ):   3.45% █
  ...
```

### 2. Single Text Prediction

```bash
python inference.py --text "كيف حالك اليوم"
```

### 3. Predict from CSV File

```bash
python inference.py --input test.csv --output predictions.csv
```

The input CSV should have columns: `id`, `text`

### 4. Use in Python Code

```python
from inference import ArabicDialectClassifier

# Load the model
classifier = ArabicDialectClassifier('arabic_dialect_model')

# Single prediction
dialect = classifier.predict_single("مرحبا كيفك")
print(f"Dialect: {dialect}")

# With confidence scores
dialect, probs = classifier.predict_single("شنو هاد", return_probs=True)
print(f"Dialect: {dialect}")
print(f"Probabilities: {probs}")

# Batch prediction
texts = ["كيف حالك", "شلونك", "واش راك"]
predictions = classifier.predict_batch(texts)
print(predictions)
```

## Test Examples

Try these sentences to test different dialects:

| Dialect | Example Sentence | Meaning |
|---------|------------------|---------|
| **MSA** | `هذا كتاب جميل جدا` | This is a very beautiful book |
| **BEI** | `كيفك انت منيح اليوم` | How are you doing today |
| **CAI** | `ازيك عامل ايه النهاردة` | How are you doing today |
| **DOH** | `شلونك شخبارك اليوم` | How are you today |
| **RAB** | `كيداير لاباس عليك` | How are you doing |
| **TUN** | `شنية احوالك اليوم` | How are you today |

## Project Structure

```
KaggleCompetition/
├── arabic_dialect_model/    # Pretrained model files
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   ├── vocab.txt
│   └── ...
├── model.ipynb              # Training notebook
├── inference.py             # Inference script
├── train.csv                # Training data
├── test.csv                 # Test data
├── submission.csv           # Kaggle submission
└── README.md
```

## Model Architecture

- **Base Model**: `aubmindlab/bert-base-arabertv2`
- **Parameters**: 135M
- **Max Sequence Length**: 128 tokens
- **Classification Head**: Linear layer (768 -> 6)

## Notes

- The model performs best on **MSA** (Modern Standard Arabic) with 93% F1
- Some confusion exists between **BEI-DOH** and **CAI-DOH** dialects due to linguistic similarities
- GPU is recommended for faster inference but CPU works fine

## Competition

This model was developed for the **Arabic Text-based Dialect Identification Challenge** at Faculty of Science, Chouaib Doukkali University, supervised by Professor El Faik Hanane.
