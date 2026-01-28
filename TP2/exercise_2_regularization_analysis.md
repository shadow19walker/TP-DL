# Exercise 2: Applying Regularization - Analysis & Comparison

## Overview

This document compares the baseline model (without regularization) with the regularized model (L2 + Dropout) to evaluate the impact of regularization techniques.

---

## Training Results Comparison

### Baseline Model (No Regularization)

```
Epoch 1: train_acc=0.9107, val_acc=0.9648, train_loss=0.3068, val_loss=0.1233
Epoch 2: train_acc=0.9615, val_acc=0.9755, train_loss=0.1307, val_loss=0.0890
Epoch 3: train_acc=0.9733, val_acc=0.9797, train_loss=0.0900, val_loss=0.0696
Epoch 4: train_acc=0.9787, val_acc=0.9797, train_loss=0.0696, val_loss=0.0697
Epoch 5: train_acc=0.9830, val_acc=0.9818, train_loss=0.0547, val_loss=0.0685
Test Accuracy: 0.9782
```

### Regularized Model (L2=0.001 + Dropout=0.2)

```
Epoch 1: train_acc=0.9069, val_acc=0.9632, train_loss=0.5914, val_loss=0.3240
Epoch 2: train_acc=0.9506, val_acc=0.9660, train_loss=0.3334, val_loss=0.2741
Epoch 3: train_acc=0.9579, val_acc=0.9700, train_loss=0.2935, val_loss=0.2584
Epoch 4: train_acc=0.9600, val_acc=0.9682, train_loss=0.2832, val_loss=0.2557
Epoch 5: train_acc=0.9622, val_acc=0.9688, train_loss=0.2791, val_loss=0.2582
Test Accuracy: 0.9638
```

---

## Detailed Comparison Analysis

### 1. **Validation Accuracy Comparison**

| Epoch | Baseline | Regularized | Difference |
|-------|----------|-------------|-----------|
| 1 | 96.48% | 96.32% | -0.16% |
| 2 | 97.55% | 96.60% | -0.95% |
| 3 | 97.97% | 97.00% | -0.97% |
| 4 | 97.97% | 96.82% | -1.15% |
| 5 | 98.18% | 96.88% | -1.30% |
| **Test** | **97.82%** | **96.38%** | **-1.44%** |

**Observation:** The regularized model shows **lower validation accuracy** across all epochs and on the test set.

### 2. **Validation Loss Comparison**

| Epoch | Baseline | Regularized | Difference |
|-------|----------|-------------|-----------|
| 1 | 0.1233 | 0.3240 | +0.2007 |
| 2 | 0.0890 | 0.2741 | +0.1851 |
| 3 | 0.0696 | 0.2584 | +0.1888 |
| 4 | 0.0697 | 0.2557 | +0.1860 |
| 5 | 0.0685 | 0.2582 | +0.1897 |

**Observation:** Regularized model has **significantly higher validation loss** (approximately 2.5x higher).

### 3. **Training-Validation Gap Analysis**

#### Baseline Model (Train-Val Gap)
| Epoch | Gap | Status |
|-------|-----|--------|
| 1 | -5.41% (Val > Train) | Good |
| 2 | -1.40% (Val > Train) | Good |
| 3 | +0.64% (Train > Val) | Slight overfitting |
| 4 | +0.10% | Minimal overfitting |
| 5 | -0.12% | Balanced |

#### Regularized Model (Train-Val Gap)
| Epoch | Gap | Status |
|-------|-----|--------|
| 1 | +3.37% (Train < Val) | Large gap |
| 2 | -0.54% (Val > Train) | Better |
| 3 | +1.21% (Train > Val) | Overfitting |
| 4 | +0.82% (Train > Val) | Overfitting |
| 5 | +0.66% (Train > Val) | Overfitting |

**Observation:** Regularized model shows **larger train-validation gaps**, indicating potential underfitting.

### 4. **Training Loss Comparison**

| Epoch | Baseline | Regularized | Difference |
|-------|----------|-------------|-----------|
| 1 | 0.3068 | 0.5914 | +0.2846 |
| 2 | 0.1307 | 0.3334 | +0.2027 |
| 3 | 0.0900 | 0.2935 | +0.1935 |
| 4 | 0.0696 | 0.2832 | +0.2136 |
| 5 | 0.0547 | 0.2791 | +0.2244 |

**Observation:** Regularized model has **consistently higher training loss** (approximately 3-5x higher).

---

## Question: Did Regularization Improve Performance?

### **Answer: NO ❌**

The regularization techniques **DID NOT improve** the model's performance on the validation set. In fact, they **degraded** performance.

### **Why Did Regularization Not Help?**

#### 1. **The Baseline Model Was Not Overfitting**

From Exercise 1 analysis, we determined:
- ✓ Low bias (high accuracy)
- ✓ Low variance (small train-val gap)
- ✓ No signs of overfitting

**The baseline model was already well-balanced.** When you add regularization to an already well-performing model, you typically **reduce capacity unnecessarily**, leading to underfitting.

#### 2. **Regularization Effects Observed**

**L2 Regularization Impact:**
- Penalizes large weights, forcing the model to learn simpler patterns
- Works well when overfitting is present
- **Harmful when the model is already constrained**

**Dropout Impact:**
- Randomly deactivates 20% of neurons during training
- Acts as a form of ensemble learning
- **Increases variance during training** but reduces capacity

#### 3. **Evidence of Underfitting in Regularized Model**

```
Training Loss:    0.2791 (Epoch 5) — Still relatively high
Validation Loss:  0.2582 (Epoch 5) — Much higher than baseline
Validation Accuracy: 96.88% — Down from 98.18%
```

The model is now **underfitting**: it's too constrained to learn the task effectively.

---

## Visual Comparison

### Loss Curves Pattern

```
BASELINE MODEL:
Train Loss:  0.307 → 0.055 (sharp decrease, stable)
Val Loss:    0.123 → 0.069 (sharp decrease, stable)
→ Both converge to low values (HEALTHY)

REGULARIZED MODEL:
Train Loss:  0.591 → 0.279 (decreases but stays high)
Val Loss:    0.324 → 0.258 (decreases but stays high)
→ Both remain high (UNDERFITTING)
```

### Accuracy Pattern

```
BASELINE MODEL:
Train Acc:   91.07% → 98.30% (steady improvement)
Val Acc:     96.48% → 98.18% (steady improvement)
→ Both improve significantly (HEALTHY LEARNING)

REGULARIZED MODEL:
Train Acc:   90.69% → 96.22% (slower improvement)
Val Acc:     96.32% → 96.88% (plateaus early)
→ Limited improvement (UNDERFITTING)
```

---

## Key Findings Summary

| Metric | Baseline | Regularized | Winner |
|--------|----------|-------------|--------|
| Final Val Accuracy | 98.18% | 96.88% | Baseline ✓ |
| Test Accuracy | 97.82% | 96.38% | Baseline ✓ |
| Final Val Loss | 0.0685 | 0.2582 | Baseline ✓ |
| Final Train Loss | 0.0547 | 0.2791 | Baseline ✓ |
| Generalization | Excellent | Good | Baseline ✓ |
| Model Complexity | Appropriate | Too Constrained | Baseline ✓ |

---

## Explanation: Why Regularization Failed Here

### Bias-Variance Trade-off

```
                    BIAS/VARIANCE TRADE-OFF

Without Regularization:        With Regularization:
(Baseline)                     
├─ Bias: LOW ✓                ├─ Bias: MEDIUM ⚠
├─ Variance: LOW ✓            ├─ Variance: LOWER but...
└─ Total Error: MINIMAL       └─ Total Error: HIGHER (underfitting)
   → OPTIMAL POINT               → MOVED LEFT (too much constraint)
```

### The Problem

The **baseline model was already at the optimal bias-variance point**. Adding regularization:
- Reduced variance slightly (not needed)
- **Increased bias significantly** (introduced underfitting)
- Net result: **Worse overall performance**

### When Would Regularization Have Helped?

Regularization would have been beneficial if the baseline model showed:
- ✗ Large training-validation gap (5%+ difference) → **We had < 1% gap**
- ✗ High training accuracy but low validation accuracy → **Both were high and similar**
- ✗ Training loss continuing to decrease while validation loss increases → **Both moved together**

---

## Conclusions & Recommendations

### Conclusion

**Regularization techniques (L2 + Dropout) did NOT improve the model's performance.** Instead, they degraded it by approximately **1.3% on validation accuracy** and **1.4% on test accuracy**.

### Why?

The baseline model was already **well-regularized by nature**:
- Small MNIST dataset (60K samples)
- Simple architecture (1 hidden layer)
- No signs of overfitting detected

Adding extra constraints pushed the model into the **underfitting regime**.

### Recommendations

1. **Keep the baseline model** — It already achieves 98%+ accuracy with good generalization
2. **When to use regularization:**
   - If you see train-val gap > 3-5%
   - If validation loss increases while training loss decreases
   - If you're using very large/complex models

3. **For this dataset:**
   - The simple architecture is appropriate
   - No regularization is needed
   - Focus on other improvements (more epochs, data augmentation if available, or model ensemble)

4. **If overfitting were present, you would:**
   - Start with small L2 value (0.0001-0.0005)
   - Add light dropout (0.1-0.2)
   - Gradually increase until validation stabilizes

---

## Lesson Learned

**Not all problems require solutions.** The baseline model had already solved the overfitting problem through its architectural design. Adding regularization to an already well-balanced model can paradoxically make it worse by introducing underfitting.

This demonstrates the importance of **diagnosis before treatment** — Always analyze the bias-variance trade-off before applying regularization!
