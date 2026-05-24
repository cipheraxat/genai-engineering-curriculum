# Chapter 6: ML & Deep Learning — PyTorch & GenAI Fine-Tuning

> **Your tutor's note:** Not every AI engineer trains models daily — but you must understand fine-tuning, LoRA, and PyTorch basics to make build-vs-buy decisions and debug ML pipelines.

---

## What you'll learn in this chapter

| Section | Topic | Why it matters |
|---------|-------|----------------|
| §6.1 | Core ML Concepts (Interview Essentials) | Interview essentials: supervised vs unsupervised, overfitting, train/val/test splits — the vocabulary ML engineers expect you to know. |
| §6.2 | PyTorch — The GenAI Standard | PyTorch tensors, autograd, and GPU training — the foundation for fine-tuning and custom model work in GenAI. |
| §6.3 | Fine-Tuning Pretrained Models (HuggingFace + PyTorch) | HuggingFace + PyTorch fine-tuning lets you adapt pretrained models to domain tasks without training from scratch. |
| §6.4 | LoRA Fine-Tuning (For LLMs — Memory Efficient) | LoRA fine-tunes LLMs with a fraction of the GPU memory — the practical way to specialize open-source models in 2026. |
| §6.5 | Hyperparameter Tuning | Hyperparameter tuning (Optuna) systematically finds better learning rates and batch sizes — don't guess, optimize. |
| §6.6 | Understanding Transformers (Conceptual) | Transformers (attention, encoder-decoder) explain *why* LLMs work — essential for architecture discussions and debugging. |

**Prerequisites:** Chapter 1 (Python). Useful before Chapters 19 (vLLM) and any fine-tuning work.




**In production today:** Open-source models (Llama, Mistral, DeepSeek) plus LoRA fine-tuning let teams specialize models cheaply. **PyTorch + HuggingFace** is the GenAI standard for fine-tuning and inference tooling (vLLM, etc.).

**Checkpoint:** Load a HuggingFace model, run inference, and explain when you'd choose LoRA fine-tuning over RAG or prompt engineering.

---

## 6.1 Core ML Concepts (Interview Essentials)

**Tutor's framing:** Interview essentials: supervised vs unsupervised, overfitting, train/val/test splits — the vocabulary ML engineers expect you to know.

| Concept | Description | Example |
|---|---|---|
| **Supervised Learning** | Learn from labeled data | Spam detection (email → spam/not) |
| **Unsupervised Learning** | Find patterns in unlabeled data | Customer clustering with K-Means |
| **Self-Supervised** | Labels derived from data itself | GPT: predict next token |
| **Training** | Adjusting weights to minimize loss | Forward pass → loss → backprop → update |
| **Overfitting** | Memorizes training data, fails on new | Train acc 99%, test acc 60% |
| **Underfitting** | Model too simple to learn patterns | Train acc 60%, test acc 58% |
| **Hyperparameters** | Set before training, not learned | Learning rate, batch size, epochs |
| **Loss Function** | Measures how wrong the model is | Cross-entropy (classification), MSE (regression) |
| **Optimizer** | Algorithm that updates weights | Adam, AdamW, SGD with momentum |

### Gradient descent — how learning actually works

```
1. Forward pass: run input through model → get prediction
2. Compute loss: how different is prediction from ground truth?
3. Backward pass (backprop): compute gradient of loss w.r.t. each weight
4. Update weights: weight = weight - learning_rate × gradient
5. Repeat for all batches × epochs
```

```python
# Manual gradient descent — to understand what PyTorch does automatically under the hood
import torch

# requires_grad=True: PyTorch will track operations on this tensor to compute gradients
# This is what enables "automatic differentiation" (autograd)
w = torch.tensor(0.5, requires_grad=True)   # Learnable parameter — starts at 0.5
x = torch.tensor(2.0)                        # Fixed input (not a parameter)
y_true = torch.tensor(4.0)                   # Ground truth: y = 2*x = 4 (so optimal w = 2.0)

for step in range(100):
    # ── Forward pass: compute prediction ──────────────────────────────
    y_pred = w * x                            # w*2 = 1.0 at start

    # ── Compute loss (how wrong are we?) ──────────────────────────────
    loss = (y_pred - y_true) ** 2             # MSE: (1.0 - 4.0)^2 = 9.0

    # ── Backward pass: compute gradients ──────────────────────────────
    # loss.backward() computes dL/dw using the chain rule automatically
    # PyTorch builds a computation graph and traverses it backwards
    # After this: w.grad contains dL/dw = 2*(y_pred - y_true)*x
    loss.backward()

    # ── Update weights ────────────────────────────────────────────────
    with torch.no_grad():
        # torch.no_grad(): don't track this operation (it's not part of the model computation)
        # Without this, the update step itself would be tracked, causing incorrect gradients
        # w -= learning_rate * gradient (gradient descent step)
        w -= 0.01 * w.grad                    # 0.01 = learning rate

        # MUST clear gradients after each update!
        # Otherwise gradients ACCUMULATE across steps (next loss.backward() adds to existing)
        # _ suffix on zero_() means: in-place operation (modifies tensor directly)
        w.grad.zero_()

    if step % 20 == 0:
        print(f"Step {step}: w={w:.4f}, loss={loss:.4f}")
# w converges from 0.5 → 2.0 (the correct answer for y = 2x)
# loss converges from 9.0 → 0.0 (perfect prediction)

```

---

## 6.2 PyTorch — The GenAI Standard

**Tutor's framing:** PyTorch tensors, autograd, and GPU training — the foundation for fine-tuning and custom model work in GenAI.

PyTorch is the dominant framework for research and GenAI (used by Meta, OpenAI, HuggingFace).

### Building a Sentiment Classifier from scratch

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# ── Custom Dataset: wraps your data so DataLoader can batch/shuffle it ──────
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        # tokenizer() converts raw text strings → input_ids + attention_mask tensors
        # truncation=True: cut text longer than max_len tokens
        # padding=True: pad shorter sequences to the same length (required for batching)
        # return_tensors="pt": return PyTorch tensors (not lists)
        self.encodings = tokenizer(
            texts, truncation=True, padding=True,
            max_length=max_len, return_tensors="pt"
        )
        # dtype=torch.long: class labels must be 64-bit integers for CrossEntropyLoss
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        # Required by DataLoader — tells it how many samples exist
        return len(self.labels)

    def __getitem__(self, idx):
        # DataLoader calls this with different indices to build each batch
        # Must return a dict/tuple that DataLoader can collate into a batch tensor
        return {
            "input_ids":      self.encodings["input_ids"][idx],       # (seq_len,) tensor
            "attention_mask": self.encodings["attention_mask"][idx],   # 1=real token, 0=padding
            "label":          self.labels[idx]                         # scalar integer
        }

# ── Neural Network: inherits from nn.Module ──────────────────────────────────
class SentimentClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, num_classes: int):
        # super().__init__() initializes the nn.Module base class — REQUIRED
        super().__init__()

        # nn.Embedding: lookup table — converts token IDs to dense vectors
        # vocab_size=30000: one row per unique token in vocabulary
        # embed_dim=128: each token is represented as a 128-dimensional vector
        # padding_idx=0: token ID 0 (padding) gets a zero vector (not learned)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # nn.LSTM: Long Short-Term Memory — processes sequences, captures dependencies
        # 256 = hidden size per direction
        # batch_first=True: input shape is (batch, seq_len, features) — not (seq_len, batch, features)
        # bidirectional=True: runs LSTM both forward and backward → doubles output size (256×2=512)
        self.lstm = nn.LSTM(embed_dim, 256, batch_first=True, bidirectional=True)

        # Dropout: randomly zeros out neurons during TRAINING only (disabled in .eval() mode)
        # 0.3 = 30% of neurons zeroed per forward pass → forces other neurons to compensate
        # This prevents over-reliance on specific neurons → reduces overfitting
        self.dropout = nn.Dropout(0.3)

        # Linear layer: fully-connected projection from 512 → num_classes logits
        # 256 * 2 because bidirectional LSTM gives 256 forward + 256 backward = 512
        self.fc = nn.Linear(256 * 2, num_classes)

    def forward(self, input_ids, attention_mask=None):
        # forward() defines the computation graph — called automatically when you do model(inputs)
        x = self.embedding(input_ids)    # (batch, seq_len) → (batch, seq_len, 128)
        x, _ = self.lstm(x)              # → (batch, seq_len, 512); _ = (hidden_state, cell_state)
        x = x[:, -1, :]                  # Take LAST time step: (batch, 512) — final summary
        x = self.dropout(x)              # Randomly zero neurons during training
        return self.fc(x)                # → (batch, num_classes) — raw logits (before softmax)

model = SentimentClassifier(vocab_size=30_000, embed_dim=128, num_classes=3)
# p.numel() = number of elements in parameter tensor; sum over all layers
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
# → Parameters: 5,251,843

```

### Training loop — the full recipe

```python
def train_model(model, train_loader, val_loader, epochs=10, lr=1e-3):
    """Complete training loop with evaluation and early stopping."""

    # AdamW: Adam optimizer with weight decay (regularization)
    # weight_decay=0.01: L2 penalty on large weights → prevents overfitting
    # model.parameters(): all trainable weight tensors in the model
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # CrossEntropyLoss: standard loss for multi-class classification
    # Combines softmax + negative log-likelihood in one stable operation
    # Expects raw logits (not softmax probabilities) as input
    criterion = nn.CrossEntropyLoss()

    # OneCycleLR: warmup for first ~30% of training, then annealing (reduces LR to near 0)
    # This often achieves better accuracy than a constant learning rate
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr,
        steps_per_epoch=len(train_loader),  # How many batches per epoch
        epochs=epochs
    )

    best_val_acc = 0     # Track best performance to save the best model
    patience_counter = 0
    PATIENCE = 3          # Stop if validation accuracy doesn't improve for 3 epochs in a row

    for epoch in range(epochs):
        # ══ TRAINING PHASE ══════════════════════════════════════════════════
        # model.train() enables behaviors only active during training:
        #   - Dropout: randomly zeroes neurons (disabled during eval)
        #   - BatchNorm: uses batch statistics (uses running stats during eval)
        model.train()
        train_loss = 0

        for batch in train_loader:
            # Step 1: Clear accumulated gradients from the previous batch
            # (without this, gradients ADD UP across batches — incorrect!)
            optimizer.zero_grad()

            # Step 2: Forward pass — compute predictions
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]
            )   # Shape: (batch_size, num_classes) — raw logit scores

            # Compute how wrong the predictions are (scalar loss value)
            loss = criterion(outputs, batch["label"])

            # Step 3: Backward pass — compute gradients via backpropagation
            # PyTorch traverses the computation graph backwards, computing dL/dw for each weight
            loss.backward()

            # Step 4: Gradient clipping — prevents "exploding gradients"
            # If any gradient has magnitude > 1.0, scale all gradients down proportionally
            # Critical for RNNs/Transformers which can have unstable gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Step 5: Update weights using the computed gradients
            # w = w - lr * gradient (Adam variant with adaptive learning rates per parameter)
            optimizer.step()
            scheduler.step()   # Update learning rate according to OneCycleLR schedule

            train_loss += loss.item()   # .item() converts 1-element tensor → Python float

        # ══ VALIDATION PHASE ════════════════════════════════════════════════
        # model.eval() disables dropout and uses running batch norm stats
        # Ensures consistent, reproducible predictions (not affected by random dropout)
        model.eval()
        correct = total = 0

        # torch.no_grad(): don't build the computation graph during evaluation
        # This saves memory and is ~2x faster (no gradient tracking overhead)
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(batch["input_ids"], batch["attention_mask"])
                # argmax(dim=1): for each sample, pick the class with highest logit
                # outputs shape: (batch, 3) → predictions shape: (batch,)
                predictions = outputs.argmax(dim=1)
                # (predictions == batch["label"]).sum(): count correct predictions
                # .item(): convert tensor → Python int
                correct += (predictions == batch["label"]).sum().item()
                total += len(batch["label"])

        val_acc = correct / total
        avg_loss = train_loss / len(train_loader)
        print(f"Epoch {epoch+1}: loss={avg_loss:.4f}, val_acc={val_acc:.2%}")

        # Early stopping: checkpoint the best model, stop if no improvement
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # state_dict(): all model weights as a dict of {layer_name: tensor}
            torch.save(model.state_dict(), "best_model.pt")  # Save to disk
            patience_counter = 0   # Reset patience
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break  # Stop training — more epochs won't help (overfitting risk)

    # Load the best checkpoint (not necessarily the last epoch)
    model.load_state_dict(torch.load("best_model.pt"))
    return model

```

### Moving to GPU

```python
# Auto-detect the best available hardware:
# "cuda" = NVIDIA GPU (fastest for large models)
# "mps"  = Apple Silicon GPU (M1/M2/M3 — faster than CPU)
# "cpu"  = Fallback when no GPU is available
device = torch.device(
    "cuda" if torch.cuda.is_available() else    # NVIDIA GPU available?
    "mps"  if torch.backends.mps.is_available() # Apple Silicon GPU available?
    else "cpu"                                    # Default: CPU
)
print(f"Using: {device}")

# Move the entire model (all weight tensors) to the target device
# All computation must happen on the SAME device — model and data must match
model = model.to(device)

for batch in train_loader:
    # Tensors must be moved to the same device as the model before passing in
    # By default, DataLoader returns CPU tensors even if model is on GPU
    inputs = batch["input_ids"].to(device)   # Move input tensor to GPU
    labels = batch["label"].to(device)        # Move labels to GPU

    outputs = model(inputs)                   # Both model and inputs are on GPU → works
    loss = criterion(outputs, labels)         # outputs and labels must be on same device
    loss.backward()                           # Backward pass on GPU (fast)

```

---

## 6.3 Fine-Tuning Pretrained Models (HuggingFace + PyTorch)

**Tutor's framing:** HuggingFace + PyTorch fine-tuning lets you adapt pretrained models to domain tasks without training from scratch.

Fine-tuning adapts a pretrained model to your specific task using your labeled data. Much more efficient than training from scratch.

```python
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, EarlyStoppingCallback
)
from datasets import Dataset
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

# ── Step 1: Load pretrained model ─────────────────────────────────────────────
# "Auto" classes auto-detect the right model architecture from the model name
# from_pretrained downloads weights from HuggingFace Hub (cached after first download)
model_name = "distilbert-base-uncased"   # Smaller, faster than BERT — 66M params vs 110M
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=3,   # Adds a new classification head: hidden_size → 3 logits
    id2label={0: "negative", 1: "neutral", 2: "positive"},   # For human-readable output
    label2id={"negative": 0, "neutral": 1, "positive": 2}    # For converting labels → IDs
)

# Freeze early layers — don't update their weights during training
# We only want to ADAPT the model, not retrain it from scratch
# DistilBERT has 6 transformer layers (0-5); we freeze 0-3, train 4-5 + classifier
for name, param in model.named_parameters():
    # named_parameters() yields (name, tensor) pairs for all weights
    # name looks like: "distilbert.transformer.layer.2.attention.q_lin.weight"
    if any(f"layer.{i}" in name for i in range(4)):   # Freeze layers 0, 1, 2, 3
        param.requires_grad = False   # Frozen: no gradient computed, no weight update

# Verify what percentage is actually trainable
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable:,} / {total:,} ({trainable/total:.1%})")

# ── Step 2: Prepare dataset ───────────────────────────────────────────────────
def tokenize_batch(batch):
    # HuggingFace Datasets calls this function on batches (not individual examples)
    # truncation=True: truncate sequences longer than max_length
    # padding="max_length": pad ALL sequences to exactly 128 tokens (creates uniform tensors)
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

# Dataset.from_dict: create HuggingFace Dataset from a Python dict
train_ds = Dataset.from_dict({"text": train_texts, "label": train_labels})
val_ds   = Dataset.from_dict({"text": val_texts,   "label": val_labels})

# .map() applies tokenize_batch to the dataset — batched=True processes multiple at once (faster)
# remove_columns=["text"] drops the raw text column (we only need token IDs now)
train_ds = train_ds.map(tokenize_batch, batched=True, remove_columns=["text"])
val_ds   = val_ds.map(tokenize_batch,   batched=True, remove_columns=["text"])

# ── Step 3: Define evaluation metrics ────────────────────────────────────────
def compute_metrics(eval_pred):
    # Trainer passes (logits, labels) — we need to convert logits → predictions
    logits, labels = eval_pred
    # np.argmax(..., axis=-1): for each sample, pick the class with max logit score
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        # F1 weighted: accounts for class imbalance (important for skewed datasets)
        "f1": f1_score(labels, predictions, average="weighted")
    }

# ── Step 4: Training configuration ──────────────────────────────────────────
training_args = TrainingArguments(
    output_dir="./checkpoints",
    num_train_epochs=5,
    per_device_train_batch_size=32,    # Samples per GPU per step
    per_device_eval_batch_size=64,     # Eval can use larger batch (no gradients stored)
    learning_rate=2e-5,                # Small LR for fine-tuning (2×10⁻⁵)
                                       # Too large → overwrites pretrained knowledge
    warmup_ratio=0.1,                  # Gradually increase LR for first 10% of steps
                                       # Prevents early instability with small initial LR
    weight_decay=0.01,                 # L2 regularization to prevent overfitting
    evaluation_strategy="epoch",       # Evaluate after every epoch
    save_strategy="epoch",             # Save checkpoint after every epoch
    load_best_model_at_end=True,       # After training, load the best checkpoint (not last)
    metric_for_best_model="f1",        # Criterion for "best": use F1, not loss
    fp16=True,                         # 16-bit mixed precision: 2× faster, 2× less GPU memory
    logging_steps=100,                 # Log training loss every 100 steps
    report_to="none"                   # Disable wandb tracking (use "wandb" to enable)
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
    # EarlyStoppingCallback: stop if eval metric doesn't improve for 2 epochs
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

trainer.train()
results = trainer.evaluate()
print(f"Best model F1: {results['eval_f1']:.4f}")

```

---

## 6.4 LoRA Fine-Tuning (For LLMs — Memory Efficient)

**Tutor's framing:** LoRA fine-tunes LLMs with a fraction of the GPU memory — the practical way to specialize open-source models in 2026.

LoRA (Low-Rank Adaptation) trains tiny adapter matrices instead of the full model. 

```
Normal fine-tuning: update all 70B parameters → needs 280GB GPU RAM
LoRA: update 0.1% of parameters → needs ~16GB GPU RAM
```

```python
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

# ── Step 1: 4-bit Quantization (QLoRA) — reduces 8B model from 32GB → 8GB GPU RAM ──
# Quantization = store weights as 4-bit integers instead of 32-bit floats
# NF4 (Normal Float 4) = quantization format optimized for normally-distributed weights
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                          # Use 4-bit for weights in memory
    bnb_4bit_quant_type="nf4",                  # NF4 format — best quality for LLM weights
    bnb_4bit_compute_dtype=torch.float16        # Use FP16 for actual computation (not FP4)
    # So: weights STORED in 4-bit, but MULTIPLIED in 16-bit (fast GPU math)
)

# ── Step 2: Load the LLM with quantization ────────────────────────────────────
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=bnb_config,   # Apply 4-bit quantization on load
    device_map="auto"                  # Automatically distribute across available GPUs
)

# prepare_model_for_kbit_training: makes quantized model trainable
# Enables gradient checkpointing: trades compute for memory (slower but uses less RAM)
# Also casts layer norms to FP32 for training stability
base_model = prepare_model_for_kbit_training(base_model)

# ── Step 3: Configure LoRA ────────────────────────────────────────────────────
# LoRA adds small "adapter" matrices to specific layers
# Instead of updating W (a large matrix), we learn ΔW = A × B (two small matrices)
# A is (hidden_size × r), B is (r × hidden_size) — r is the "rank"
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,   # Task type: causal language modeling (text generation)
    r=16,          # Rank of adapter matrices — lower=fewer params, less expressive, faster
                   # r=4 → very compact; r=64 → close to full fine-tuning but still efficient
    lora_alpha=32, # Scaling factor: effective LR = lora_alpha/r * actual_lr
                   # Conventionally set to 2×r (here: 2×16=32)
    lora_dropout=0.1,   # Dropout applied to LoRA layers to prevent overfitting
    target_modules=[    # Which layers to add adapters to
        # Attention projections: q=query, k=key, v=value, o=output
        "q_proj", "k_proj", "v_proj", "o_proj",
        # MLP (feed-forward) projections — adding these improves task performance
        "gate_proj", "up_proj", "down_proj"
    ],
    bias="none"     # Don't adapt bias terms (rarely helps, adds params)
)

# ── Step 4: Wrap model with LoRA adapters ────────────────────────────────────
model = get_peft_model(base_model, lora_config)
# print_trainable_parameters shows the dramatic reduction in what we need to train
model.print_trainable_parameters()
# → "trainable params: 20,185,088 || all params: 8,030,000,000 || trainable%: 0.25%"
# The 8B base model weights are FROZEN — we only train the tiny adapter matrices
# Result: GPU RAM needed drops from ~120GB (full FT) to ~8GB (QLoRA)

# ── After training: merge adapters back into the model ───────────────────────
# merge_and_unload() folds the LoRA adapter weights INTO the base model weights
# Result: a standard model (no PEFT overhead) that runs at full speed
merged_model = model.merge_and_unload()
merged_model.save_pretrained("my-fine-tuned-llama")   # Save to disk for deployment

```

### When to fine-tune vs. RAG vs. prompting

| Approach | Use When | Cost | When to Avoid |
|---|---|---|---|
| **Prompting** | Changing style/format/persona | Free | New knowledge needed |
| **RAG** | Adding company/domain knowledge | Low infra cost | Real-time data changes too fast |
| **Fine-tuning** | Changing model behavior, consistent format, speed | High GPU cost | Small dataset (<1000 examples) |
| **LoRA** | Fine-tuning a large LLM | Medium (1-2 GPUs) | Base model already handles the task |

---

## 6.5 Hyperparameter Tuning

**Tutor's framing:** Hyperparameter tuning (Optuna) systematically finds better learning rates and batch sizes — don't guess, optimize.

Hyperparameters are settings you configure **before** training, not learned during training.

| Hyperparameter | Effect | Typical Range |
|---|---|---|
| **Learning Rate** | How big update steps are | 1e-5 to 1e-2 (use log scale) |
| **Batch Size** | Samples per gradient update | 8, 16, 32, 64, 128 |
| **Epochs** | Full passes through data | 3–50 |
| **Dropout Rate** | Regularization strength | 0.1–0.5 |
| **Weight Decay** | L2 regularization | 0.001–0.1 |
| **Warmup Steps** | Gradual LR increase at start | 100–1000 |
| **LoRA Rank (r)** | Adapter expressiveness | 4, 8, 16, 32, 64 |

### Automated Tuning with Optuna

```python
import optuna
from transformers import Trainer, TrainingArguments

def objective(trial):
    """Optuna trial function: train with suggested hyperparameters, return the metric."""

    # trial.suggest_*() methods sample from the search space:
    # suggest_float(..., log=True): samples on log scale (good for learning rate)
    #   → samples more values near 1e-5 than near 5e-4 (small LRs are more common)
    lr = trial.suggest_float("lr", 1e-5, 5e-4, log=True)

    # suggest_categorical: picks one value from the list
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])

    # suggest_float without log: uniform sampling
    warmup_ratio = trial.suggest_float("warmup_ratio", 0.0, 0.2)

    # suggest_int: samples integers in the range [low, high]
    num_epochs = trial.suggest_int("num_epochs", 2, 5)

    # trial.number: unique trial ID — used here to avoid overwriting checkpoints
    training_args = TrainingArguments(
        output_dir=f"./trial_{trial.number}",
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        num_train_epochs=num_epochs,
        warmup_ratio=warmup_ratio,
        evaluation_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none"
    )

    # Important: create a FRESH model for each trial (don't reuse weights from previous trial)
    trainer = Trainer(
        model=AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3),
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics
    )
    trainer.train()
    metrics = trainer.evaluate()
    return metrics["eval_f1"]   # Optuna maximizes this return value

# Create a study: a collection of trials all optimizing the same objective
# direction="maximize": Optuna looks for hyperparams that INCREASE F1
study = optuna.create_study(
    direction="maximize",
    # TPESampler: Bayesian optimization — learns from previous trials
    # It's like a smart grid search: tries promising regions more than bad ones
    # Much better than grid search (exhaustive) or random search (no learning)
    sampler=optuna.samplers.TPESampler()
)
# n_trials=50: run 50 experiments; timeout=3600: stop after 1 hour even if not done
study.optimize(objective, n_trials=50, timeout=3600)

print(f"Best F1: {study.best_value:.4f}")
print(f"Best params: {study.best_params}")
# The best params combine to minimize validation loss based on what worked in previous trials
# → Best F1: 0.9143
# → Best params: {'lr': 2.3e-5, 'batch_size': 32, 'warmup_ratio': 0.06, 'num_epochs': 4}

```

---

## 6.6 Understanding Transformers (Conceptual)

**Tutor's framing:** Transformers (attention, encoder-decoder) explain *why* LLMs work — essential for architecture discussions and debugging.

```
Input: "The cat sat on the mat"

1. TOKENIZATION: split into tokens
   → ["The", "cat", "sat", "on", "the", "mat"]

2. EMBEDDING: each token → dense vector (768 dims for BERT-base)
   → [[0.1, 0.5, ...], [0.3, 0.2, ...], ...]

3. POSITIONAL ENCODING: add position info (order matters!)
   → embedding + position_vector

4. SELF-ATTENTION: each token "attends" to all others
   → "sat" attends heavily to "cat" (subject) and "mat" (object)
   
   Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V
   
   Q = query: "what am I looking for?"
   K = key: "what do I contain?"
   V = value: "what information do I carry?"

5. FEED-FORWARD: per-token transformation
6. LAYER NORM + RESIDUAL CONNECTIONS: stability

7. OUTPUT: contextual representations
   → "bank" in "river bank" vs "bank account" → different vectors ✓
```

---

## Interview Questions & Answers

**Tutor's framing:** Connect these answers to 2026 production reality — compound AI systems, eval gates, and observability — not just textbook definitions.

**Q: Explain backpropagation in simple terms.**
> During training, we measure how wrong the model is (forward pass → loss). Backpropagation then calculates how much each weight contributed to the error, working backwards from output to input using the chain rule of calculus. The gradient tells us in which direction to nudge each weight to reduce the error. The optimizer (e.g., Adam) uses these gradients to update all weights simultaneously.

**Q: What is overfitting and how do you prevent it?**
> Overfitting occurs when the model memorizes training data instead of learning generalizable patterns (high train accuracy, low validation accuracy). Prevention strategies: (1) **Dropout**: randomly zero out neurons during training, forcing redundancy. (2) **Early stopping**: stop training when validation loss stops improving. (3) **Weight decay (L2)**: penalize large weights in the loss function. (4) **Data augmentation**: artificially increase training set size. (5) **Reduce model complexity**: fewer layers or parameters.

**Q: Why use LoRA instead of full fine-tuning for LLMs?**
> A 7B parameter LLM needs ~28GB GPU RAM for full fine-tuning (4 bytes/parameter). Most teams don't have this hardware. LoRA trains only tiny "adapter" matrices (rank 16 ≈ 0.1% of parameters), reducing GPU RAM to ~8GB while achieving similar task performance. The original weights are frozen (don't change), so you can easily switch between LoRA adapters for different tasks on the same base model.

**Q: What's the difference between cross-entropy loss and MSE loss?**
> MSE (Mean Squared Error) measures squared difference between prediction and target — used for regression (predicting a number). Cross-entropy measures the difference between two probability distributions — used for classification (predicting a class). For sentiment analysis, cross-entropy is correct: it penalizes confidently wrong predictions much more than uncertain ones.

**Q: How would you fine-tune a model for a domain-specific task with only 500 labeled examples?**
> With only 500 examples, full fine-tuning risks overfitting. Strategy: (1) Use a smaller pretrained model (DistilBERT, not BERT-large). (2) Freeze most layers — only train the last 2 transformer blocks + classifier head. (3) Use aggressive regularization: dropout 0.4, weight decay 0.1. (4) Data augmentation: paraphrase with back-translation, synonym replacement. (5) Consider few-shot prompting with GPT-4o — might outperform fine-tuning on 500 examples with zero GPU cost.

**See also:** Ch. 5 "RAG vs Fine-tuning vs Prompt Engineering decision framework" — use that table before deciding to fine-tune.

---


<!-- gap-section-2026 -->

## 6.7 GenAI build-vs-buy & alignment (2026 supplement)

**Tutor's framing:** Most AI engineers orchestrate API models — fine-tuning is for specific niches.

| Approach | When in 2026 |
|----------|--------------|
| **RAG + prompt** | Company knowledge, policies, docs — default |
| **API model (GPT-4o, Claude)** | General reasoning, fast iteration |
| **LoRA/QLoRA fine-tune** | Domain tone, classification, specialized jargon — when you have 1k+ quality examples |
| **DPO / preference tuning** | Align model to human feedback at scale — usually ML team territory |

**Evaluate fine-tune vs RAG baseline:** Before shipping a fine-tuned model, run the same golden eval set against RAG + base model. Fine-tuning must beat the baseline on your metrics to justify maintenance cost.

**Next:** [Chapter 7 — Model Evaluation Frameworks & LLM Metrics →](07_model_evaluation.md)