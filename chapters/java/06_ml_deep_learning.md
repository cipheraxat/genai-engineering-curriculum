# Chapter 6: ML & Deep Learning — DJL & Java ML Ecosystem

> **Why ML/DL for a GenAI role?** You need to understand model training, fine-tuning, hyperparameter tuning, and how neural networks work under the hood — not just call APIs.

---

## 6.1 Core ML Concepts (Quick Review)

| Concept | Description | Example |
|---|---|---|
| **Supervised Learning** | Learn from labeled data | Spam detection (email → spam/not) |
| **Unsupervised Learning** | Find patterns in unlabeled data | Customer clustering |
| **Training** | Adjusting model weights to minimize loss | Gradient descent |
| **Overfitting** | Model memorizes training data, fails on new data | Train acc 99%, test acc 60% |
| **Hyperparameters** | Settings you choose before training | Learning rate, batch size, epochs |
| **Loss Function** | Measures how wrong the model is | Cross-entropy, MSE |
| **Optimizer** | Algorithm that updates weights | Adam, SGD |

---

## 6.2 DJL (Deep Java Library) — Java's Deep Learning Framework

DJL is AWS's engine-agnostic deep learning library for Java. Supports PyTorch, TensorFlow, MXNet backends.

### Basic Neural Network

```java
// ML Model Training: Initialize model, train on dataset, evaluate
// DJL (Deep Java Library): AWS's framework for deep learning in Java
// IMPORTS EXPLANATION: ai.djl core = models/datasets, ndarray = tensor operations, nn = neural net layers, training = optimizer/loss
import ai.djl.*;  // DJL core classes (Engine, Model, etc)
import ai.djl.ndarray.*;  // Numerical array operations (tensors, NDArray)
import ai.djl.nn.*;  // Neural network layer abstractions
import ai.djl.nn.core.*;  // Core layer implementations (Linear, Activation, etc.)
import ai.djl.training.*;  // Training infrastructure (Trainer, Dataset iteration)
import ai.djl.training.loss.*;  // Loss functions (CrossEntropy, MSE, etc.)
import ai.djl.training.optimizer.*;  // Optimizers (Adam, SGD, etc.)

// Step 1: Define model architecture as sequential block (layers stacked vertically)
// This is a sentiment classification model (3 output classes: positive/neutral/negative)
// ARCHITECTURE: [Flatten] → [Dense 128] → [ReLU] → [Dropout 30%] → [Dense 3 (softmax)]
// GOTCHA: Output shape depends on input shape; must call trainer.initialize() before training
Block sentimentModel = new SequentialBlock()
    .add(Blocks.batchFlattenBlock(100 * 256))  // Flatten: [batch, 100, 256] → [batch, 25600] input tensors
    .add(Linear.builder().setUnits(128).build())  // Dense layer: 25600 → 128 neurons (learnable weights/bias)
    .add(Activation::relu)  // Activation: ReLU (max(0, x)) adds non-linearity; enables learning non-linear patterns
    .add(Dropout.builder().optRate(0.3f).build())  // Dropout: randomly disable 30% neurons during training to prevent overfitting
    .add(Linear.builder().setUnits(3).build());  // Output: 128 → 3 classes (probabilities will be normalized to sum to 1 via softmax)

// Step 2: Configure trainer: define loss function, optimizer, and evaluation metrics
// Loss function measures how wrong predictions are; optimizer adjusts weights to minimize loss
DefaultTrainingConfig config = new DefaultTrainingConfig(Loss.softmaxCrossEntropyLoss())
    // Loss function: softmaxCrossEntropyLoss is standard for multi-class classification (3+ classes)
    // Formula: -sum(true_label * log(predicted_probability)) averaged over batch
    .optOptimizer(Optimizer.adam()  // Adam optimizer: adaptive moment estimation (better than basic SGD)
        .optLearningRateTracker(Tracker.fixed(1e-3f))  // Learning rate: 0.001 (step size for weight updates)
        .build())  // GOTCHA: Learning rate too high = unstable training; too low = slow convergence
    .addEvaluator(new Accuracy())  // Metric: track accuracy during training (percentage of correct predictions)
    .addTrainingListeners(TrainingListener.Defaults.logging());  // Log progress to console for monitoring
```

### Training Loop

```java
// ML Model Training: Initialize model, train on dataset, evaluate
// Training loop: load data, forward pass, backpropagation, weight updates
// GOTCHA: Model updates only happen inside epoch loop with trainer.step(); forget this = no learning
import ai.djl.training.*;  // Trainer class for model training
import ai.djl.training.dataset.*;  // Dataset iterators

try (Model model = Model.newInstance("sentiment")) {  // Create model container; try-with-resources ensures cleanup
    model.setBlock(sentimentModel);  // Add architecture to model

    try (Trainer trainer = model.newTrainer(config)) {  // Create trainer with config; manages optimizer state
        // Initialize trainer: sets up optimizer state based on model architecture
        // Shape: batch_size=32 (samples per gradient update), sequence_length=100 (input feature dim)
        // GOTCHA: Shape must match actual batch during training; mismatch causes runtime error
        trainer.initialize(new Shape(32, 100));

        // EPOCH LOOP: full pass through training data 10 times
        // Each epoch exposes model to all training data once; multiple epochs help convergence
        for (int epoch = 0; epoch < 10; epoch++) {
            
            // TRAINING: forward pass → compute loss → backprop → update weights
            for (Batch batch : trainer.iterateDataset(trainDataset)) {
                EasyTrain.trainBatch(trainer, batch);  // One training step: forward + backward pass
                trainer.step();  // Update model weights based on computed gradients (critical!)
                batch.close();  // Release GPU/CPU memory immediately; prevents OOM on large datasets
            }

            // VALIDATION: evaluate on validation set (no weight updates)
            // Validation set used to detect overfitting; if val loss >> train loss = overfitting
            for (Batch batch : trainer.iterateDataset(valDataset)) {
                EasyTrain.validateBatch(trainer, batch);  // Compute loss/accuracy (forward pass only)
                batch.close();  // Release memory
            }

            // Print metrics: loss decreases, accuracy increases as training progresses
            // MONITORING: If metrics don't improve after 2-3 epochs, training may have diverged (check learning rate)
            var metrics = trainer.getTrainingResult();
            System.out.printf("Epoch %d: Loss=%.3f, Val Acc=%.2f%%%n",
                epoch, metrics.getTrainLoss(), metrics.getValidateAccuracy() * 100);
        }

        // Save trained model: can load later for inference
        // BEST PRACTICE: Save checkpoint at each epoch and restore best (lowest val loss)
        model.save(Path.of("./sentiment_model"), "best");  // Save checkpoint with metadata
    }
}
```

### Loading a Pretrained Model (HuggingFace via DJL)

```java
// ML Model Training: Initialize model, train on dataset, evaluate
// Load pretrained DistilBERT model from HuggingFace hub for sentiment classification
// ADVANTAGE: Transfer learning - use pre-trained model on massive corpus, fine-tune on domain data
import ai.djl.huggingface.tokenizers.HuggingFaceTokenizer;  // Tokenizer for text → tokens (vocabulary-aware)
import ai.djl.repository.zoo.*;  // Model zoo for downloading pretrained models

// Define model loading criteria: model type, source, engine (backend)
// PARAMETERS: Criteria builder returns a fluent API for configuration; all methods optional except build()
Criteria<String, Classifications> criteria = Criteria.builder()
    .setTypes(String.class, Classifications.class)  // Input: String (text), Output: Classifications (probabilities)
    .optModelUrls("djl://ai.djl.huggingface.pytorch/distilbert-base-uncased")  // HuggingFace model identifier
    .optEngine("PyTorch")  // Backend engine: PyTorch (DJL downloads pre-compiled version); alternatives: TensorFlow, etc
    .optProgress(new ProgressBar())  // Show download progress (helpful for large models 100MB+)
    .build();  // Finalize configuration

// Load model: downloads if not cached, builds inference predictor
// CACHING: Models cached locally in ~/.djl; second run uses cache (no download)
// GOTCHA: First run may take minutes for large models (1GB+); implement timeout handling for production
try (ZooModel<String, Classifications> model = criteria.loadModel();  // Load from zoo; try-with-resources ensures cleanup
     Predictor<String, Classifications> predictor = model.newPredictor()) {  // Create predictor for inference

    // Run inference: send text → get class probabilities
    // PARAMETERS: Input string tokenized automatically using model-specific tokenizer
    Classifications result = predictor.predict("This movie was amazing!");
    System.out.println(result);
    // Output: [positive: 0.95, neutral: 0.03, negative: 0.02]
    // INTERPRETATION: Probabilities sum to 1.0, highest = predicted class
}
```

---

## 6.3 Tribuo — Oracle's Java ML Library

Tribuo is Oracle's ML library for classical ML (equivalent to scikit-learn).

```java
// ML Model Training: Initialize model, train on dataset, evaluate
// Tribuo: Oracle's machine learning library (Java equivalent of scikit-learn)
// Focuses on classical ML (not deep learning): classification, regression, clustering
// WHEN TO USE: Structured data, interpretable models, fast training; not for images/NLP
import org.tribuo.*;  // Core Tribuo classes (Model, Trainer, Dataset, etc)
import org.tribuo.classification.*;  // Classification tasks (binary, multi-class)
import org.tribuo.classification.sgd.linear.*;  // SGD linear classifier (Stochastic Gradient Descent)
import org.tribuo.evaluation.*;  // Evaluation utilities (train/test split, metrics)

// Load training data from LIBSVM format (sparse feature representation)
// LIBSVM format: label feature1:value1 feature2:value2 ... (only non-zero features stored; efficient)
// PARAMETER: Path points to file with LIBSVM data; LabelFactory creates labels from first token
var trainSource = new LibSVMDataSource<>(Path.of("train.libsvm"),
    new LabelFactory());  // Factory creates classification labels from data
var trainData = new MutableDataset<>(trainSource);  // Load into memory as MutableDataset

// Create and train linear classifier: SGD = Stochastic Gradient Descent
// Linear classifier: no hidden layers, suitable for linearly separable data
// WHEN TO USE: Baseline model, sparse/text data, interpretability important; fast training
// GOTCHA: Poor performance on non-linear patterns; use ensemble or SVM for better accuracy
var trainer = new LinearSGDTrainer();  // Default hyperparameters; can customize learning rate, regularization
var model = trainer.train(trainData);  // Train on training data; returns trained Model object

// Create evaluator for classification metrics
// METRICS CALCULATED: Precision, Recall, F1, Accuracy, Confusion Matrix
var evaluator = new LabelEvaluator();
// Load test data from LIBSVM format
// CRITICAL: Use separate test set; training set leak = overly optimistic metrics
var testData = new MutableDataset<>(
    new LibSVMDataSource<>(Path.of("test.libsvm"), new LabelFactory()));

// Evaluate model on test set: measures generalization performance
// IMPORTANT: Test set should be representative of real data; biased test set = unreliable metrics
var evaluation = evaluator.evaluate(model, testData);

System.out.println(evaluation.toString());
// Output example: Precision: 0.92, Recall: 0.90, F1: 0.91
// INTERPRETATION: Precision = correct among positive predictions; Recall = positives found; F1 = harmonic mean
```

---

## 6.4 Hyperparameter Tuning

Hyperparameters are settings you configure **before** training, not learned during training.

| Hyperparameter | Effect | Typical Range |
|---|---|---|
| **Learning Rate** | How big update steps are | 1e-5 to 1e-2 |
| **Batch Size** | Samples per gradient update | 8, 16, 32, 64 |
| **Epochs** | Full passes through data | 3–50 |
| **Dropout Rate** | Regularization strength | 0.1–0.5 |
| **Weight Decay** | L2 regularization | 0.001–0.1 |
| **Warmup Steps** | Gradual LR increase at start | 100–1000 |

### Automated Tuning (Grid Search)

```java
// ML Model Training: Initialize model, train on dataset, evaluate
// Grid search: automated hyperparameter tuning by exhaustive search
// Tests all combinations and returns best settings; simple but can be slow for many hyperparameters
// COMPLEXITY: n_values^n_params combinations; 4×3×3 = 36 models to train (manageable)
import java.util.*;

// Record: immutable data class for hyperparameters (Java 16+ feature)
// BENEFIT: Clean, concise way to bundle related values with automatic equals/hashCode/toString
record HyperParams(double lr, int batchSize, double dropout) {}

// Build grid: all combinations of hyperparameter values
// STRATEGY: Choose ranges based on prior knowledge or research; wider ranges take longer
List<HyperParams> grid = new ArrayList<>();
// Generate grid: 4 learning rates × 3 batch sizes × 3 dropout rates = 36 combinations
// GOTCHA: Exponential growth; 10 params with 10 values each = 10 billion combinations (infeasible)
for (double lr : List.of(1e-5, 1e-4, 1e-3, 1e-2))  // Learning rate candidates (small = conservative)
    for (int bs : List.of(8, 16, 32))  // Batch size candidates (smaller = more frequent updates)
        for (double dropout : List.of(0.1, 0.3, 0.5))  // Dropout rate candidates (higher = stronger regularization)
            grid.add(new HyperParams(lr, bs, dropout));

// Record: store hyperparameters and achieved accuracy (immutable result)
record TrialResult(HyperParams params, double accuracy) {}

// Execute grid search in parallel: test each combination using all CPU cores
// PARALLELIZATION: parallelStream() distributes work across available processors
// GOTCHA: Ensure models don't share state (threadlocal embedders, etc); race conditions cause wrong results
List<TrialResult> results = grid.parallelStream()
    .map(p -> {
        // Train and evaluate model with this hyperparameter combination
        // trainAndEvaluate() must be side-effect free for parallel execution
        double acc = trainAndEvaluate(p);  // Returns validation accuracy (0-1 range)
        return new TrialResult(p, acc);  // Store params and result
    })
    .sorted(Comparator.comparingDouble(TrialResult::accuracy).reversed())  // Sort by accuracy (best first)
    .toList();

// Print best hyperparameters and their accuracy
// INTERPRETATION: First result = best hyperparams; check top 3 for similar accuracy (may indicate plateau)
System.out.printf("Best params: %s%n", results.getFirst().params());
System.out.printf("Best accuracy: %.4f%n", results.getFirst().accuracy());
```

### LoRA Fine-Tuning Concepts

LoRA (Low-Rank Adaptation) trains only a small fraction of parameters. In Java, use DJL with ONNX Runtime or call a Python fine-tuning service:

```java
// ML Model Training: Initialize model, train on dataset, evaluate
// LoRA (Low-Rank Adaptation): efficient fine-tuning that trains only small adapter modules
// Reduces parameters from billions to millions, enabling efficient task-specific adaptation
// BENEFIT: 10-100x fewer parameters to train; 10x faster; fits in consumer GPUs

// Option 1: Load a pretrained ONNX model with LoRA adaptation already applied
// DJL can load models in ONNX format (cross-platform, open standard)
// ONNX = Open Neural Network Exchange; lets you deploy PyTorch/TF models in Java/C++
// GOTCHA: LoRA adapters must be merged into weights before saving as ONNX; load as regular model
Criteria<String, String> criteria = Criteria.builder()
    .setTypes(String.class, String.class)  // Input: String, Output: String
    .optModelPath(Path.of("./lora-finetuned-model"))  // Path to saved LoRA-adapted model
    .optEngine("OnnxRuntime")  // Use ONNX Runtime for inference (cross-platform execution)
    .build();

// Option 2: REST call to a Python fine-tuning service
// In practice: fine-tuning typically done in Python (more libraries, better tooling)
// Java serves inference: after Python completes LoRA training, Java loads and uses the model
// WORKFLOW: HTTP POST request → send training data → Python service → returns fine-tuned model ID
// Load in Java: fetch model from service, use for predictions

// Common workflow:
// 1. Python service: trains LoRA adapters on custom data (weeks to months for large models)
// 2. Java application: loads model + LoRA weights, runs inference (milliseconds per query)
// DEPLOYMENT: Python service runs on GPU machine; Java runs on inference cluster (lighter compute)
```

---

## 6.5 Java ML Ecosystem Comparison

| Library | Focus | Equivalent To |
|---|---|---|
| **DJL** | Deep learning (PyTorch/TF backend) | PyTorch / TensorFlow |
| **Tribuo** | Classical ML (classification, regression) | scikit-learn |
| **Smile** | Statistical ML, math | scipy + sklearn |
| **DL4J** | Deep learning (native Java) | Keras (higher-level) |
| **Weka** | Academic ML toolkit | sklearn (older) |
| **Apache Spark MLlib** | Distributed ML | PySpark ML |

**Rule of thumb:** Use **DJL** for deep learning / LLM inference. Use **Tribuo** for classical ML. Use **Spark MLlib** for massive-scale distributed training.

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


**Next:** [Chapter 7 — Model Evaluation Frameworks & LLM Metrics →](07_model_evaluation.md)
