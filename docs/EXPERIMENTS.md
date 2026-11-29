
Log of experiments for the flower classifier. 
Raw metrics and training curves are in the MLflow experiment flower-classifier-exp. 
This file records the reasoning behind each experiment: hypotheses, observations and decisions.

# Environment

## Hardware

**Machine:** MacBook Air, Apple M4 (CPU cores: TODO, GPU cores: TODO), 16 GB RAM

**Passive cooling (no fan)** makes long runs thermally throttled, so training times can vary slightly between runs

## Software

Python 3.12
TensorFlow 2.18
tensorflow-metal 1.2.0 (from EXP-002 onwards)

## Data & fixed settings

**Dataset:** flower photos, 5 classes

**Train/validation split:** 80/20, seed 123

**Image size:** (HEIGHT × WIDTH), batch size: 

**Epochs:** 10

## Current best configuration

**Backbone:** MobileNetV2, frozen, ImageNet weights, global average pooling

**Input preprocessing:** Rescaling to [-1, 1] inside the model

**Head:** Dense(512, ReLU) + Dense(5, softmax)

**Optimizer:** Adam, learning rate 0.0005

**Epochs:** 10

# Experiment log

## EXP-001 (Initial baseline on CPU)

- **Date:** 24 Oct 2026
- **Setup:** 
  - MobileNetV2 (frozen) + Dense(512) + Dense(5)
  - Adam lr 0.0005
  - standard TensorFlow running on CPU
  - no input preprocessing.
- **MLflow run:** `Initial run`

**Results**
 
| Metric | Value |
|---|---|
| train accuracy | 0.876 |
| train loss | 0.351 |
| val accuracy | 0.776 |
| val loss | 0.635 |
| training time | ~35 min |

**Observations:** training on CPU is slow for iterative experimentation.

**Conclusion:** move training to the Apple GPU via tensorflow-metal to shorten the experiment cycle.

### EXP-002 (GPU training with tensorflow-metal)
 
- **Date:** TODO
- **MLflow run:** `Run (tensorflow-metal)`

**Results**
 
| Metric | Value |
|---|---|
| train accuracy | 0.712 |
| train loss | 0.778 |
| val accuracy | 0.658 |
| val loss | 0.965 |
| training time | ~22.9 min |
 
**Observations:**
- Training time dropped from ~35 min to ~22.9 min (about 35% faster).
- Accuracy is considerably lower than in EXP-001 (val accuracy 0.658 vs 0.776), although the model was not supposed to change. **The cause is not yet confirmed**.
- Both runs score far below what a frozen MobileNetV2 normally reaches on a 5-class flower dataset (around 0.85–0.90), which suggested a problem in the pipeline rather than in the hyperparameters.

**Conclusion / decision:** keep tensorflow-metal for speed. Investigate why the baseline is so weak.

### EXP-003 (Fix input scaling for MobileNetV2)
 
- **Date:** 2026-11-29
- **MLflow run:** `youthful-wren-855`
**Results** (compared with EXP-002, same hardware)
 
| Metric | EXP-002 | EXP-003 |
|---|---|---|
| train accuracy | 0.712 | 0.965 |
| train loss | 0.778 | 0.099 |
| val accuracy | 0.658 | 0.939 |
| val loss | 0.965 | 0.225 |
 
**Observations:**
- Validation accuracy increased from 0.658 to 0.939 and validation loss dropped from 0.965 to 0.225
- Train loss decreases steadily over all 10 epochs, but val_loss reaches its minimum (~0.18) at epoch 3 and then rises again, while val_accuracy plateaus around 0.93–0.94. This indicates the model starts to overfit after epoch 3.
- Small jumps in the validation curves are partly noise: with ~730 validation images, 1% accuracy corresponds to about 7 images.

**Conclusion / decision:** the input to the backbone is now correct, so this run is the baseline for hyperparameter tuning.

### EXP-004 (Dropout sweep)

- **Date:** 2026-11-29
- **MLflow runs:** dropout 0: TODO, dropout 0.3: TODO, dropout 0.5: `welcoming-fly-403`

**Results**

| dropout | train acc | val acc | train loss | val loss |
|---|---|---|---|---|
| 0 | 0.972 | 0.938 | 0.077 | 0.239 |
| 0.3 | 0.958 | 0.941 | 0.123 | 0.207 |
| 0.5 | 0.942 | 0.945 | 0.166 | 0.165 |

**Observations:**
- Val accuracy barely changes (difference ≈ 5 images).
- Val loss improves with more dropout, and the train/val gap disappears at 0.5.
- With dropout 0.5, val_loss keeps decreasing until the last epoch instead of rising after epoch 3.

**Conclusion:** dropout 0.5 looked best, but see EXP-005: one run per value turned out not to be enough
to confirm this.

### EXP-005 (Run-to-run variance / global seed)

- **Date:** 2026-11-29
- **MLflow runs:** `welcoming-fly-403` (no seed), `adaptable-sponge-677` (seed 123)

**Results**

| run | train acc | val acc | val loss |
|---|---|---|---|
| no seed | 0.942 | 0.945 | 0.165 |
| seed 123 | 0.943 | 0.930 | 0.230 |

**Observations:**
- A seed does not make a model better or worse; these are simply two different random starts
  with an identical configuration.
- The difference in val loss (0.165 vs 0.230) is almost as large as the whole effect of dropout in EXP-004.

**Conclusion:** single runs are not reliable enough to compare close configurations.
From now on: early stopping with `restore_best_weights` (metrics from the best epoch instead of the noisy
last one) and several seeds per configuration, comparing the mean.

