# Multi-Label Toxic Comment Classification with Hybrid BiGRU-CNN

**Task:** Multi-Label Natural Language Processing (NLP)

---

## Project Overview & Objective

The rapid growth of online discussion forums and social media platforms has created an urgent need for scalable, automated content moderation. Unlike standard binary sentiment analysis, toxic comment detection is formulated as a **multi-label classification task**, where a single user comment can simultaneously belong to multiple overlapping categories of abuse (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, and `identity_hate`).

The primary objective of this project is to design, implement, and systematically evaluate deep learning architectures capable of overcoming key challenges in user-generated text, specifically **class imbalance**, **noisy language**, and **context-dependent toxicity**. Under a controlled pipeline, this repository compares a unidirectional **LSTM-CNN baseline** against an enhanced hybrid **BiGRU-CNN** architecture.

---


## Key Findings

Both models were evaluated on the Jigsaw Toxic Comment Classification test set (excluding missing ground-truth labels marked as `-1`).

### 1. Overall Performance & Inference Efficiency

| Metric | Baseline| Proposed | Improvement |
| :--- | :---: | :---: | :---: |
| **Mean ROC-AUC** | 0.9544 | **0.9827** | **+0.0283** |
| **Macro F1-Score** | 0.3934 | **0.6065** | **+0.2131** |
| **Inference Time (s)** | 147.07 s | **30.04 s** | **~4.9x Speedup (-79.6%)** |

* **Superior Threshold-Independent Discrimination:** The proposed model improved Mean ROC-AUC from `0.9544` to `0.9827`, demonstrating stronger separation between toxic and benign comments across all probability thresholds.
* **4.9x Faster Inference:** Despite expanding the vocabulary 5x (`20k` $\rightarrow$ `100k`) and tripling sequence length (`50` $\rightarrow$ `150`), replacing the Flatten/Dense bottleneck with Dual Global Pooling reduced inference runtime by **79.6%**.

### 2. Per-Label Breakdown (Minority Class Breakthroughs)

Severe class imbalance often causes standard models to fail on rare labels such as `threat` and `identity_hate`. The proposed architecture achieved substantial gains across every category, particularly on minority classes:

| Toxicity Category | Baseline ROC-AUC | Proposed ROC-AUC | Baseline F1 | Proposed F1 | F1 Gain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Toxic** | 0.9522 | **0.9712** | 0.6055 | **0.7172** | `+0.1117` |
| **Severe Toxic** | 0.9809 | **0.9889** | 0.3710 | **0.4312** | `+0.0602` |
| **Obscene** | 0.9669 | **0.9791** | 0.6187 | **0.7023** | `+0.0836` |
| **Threat** | 0.9378 | **0.9933** | 0.0627 | **0.5010** | **`+0.4383`** |
| **Insult** | 0.9574 | **0.9762** | 0.5325 | **0.6774** | `+0.1449` |
| **Identity Hate** | 0.9313 | **0.9875** | 0.1703 | **0.6102** | **`+0.4399`** |

**Result Storage**
Both models were evaluated on the Jigsaw Toxic Comment Classification test set, with both the proposed experiment results and baseline results stored in `output` folder.

---

## Getting Started
### 1. Clone the Repository & Install Dependencies

```bash
git clone https://github.com/<your-username>/toxic-comment-classification.git
cd toxic-comment-classification

pip install -r requirements.txt
```

### 2. Download Dataset & Pretrained GloVe Embeddings

Download [Stanford NLP GloVe](https://www.kaggle.com/datasets/takuok/glove840b300dtxt) from Kaggle or simply run:

```Bash
kaggle datasets download -d takuok/glove840b300dtxt -p ./glove840b300dtxt --unzip
```
### 3. Configure File Paths & Run

1. Open `script.ipynb` and update the four path variables to match your local directory paths:

```python
EMBEDDING_FILE = "./glove840b300dtxt/glove.840B.300d.txt"
TRAIN_PATH = "./data/train.csv"
TEST_PATH = "./data/test.csv"
TEST_LABEL_PATH = "./data/test_labels.csv"
```

2. Run all cells (`Run All`) to execute.

