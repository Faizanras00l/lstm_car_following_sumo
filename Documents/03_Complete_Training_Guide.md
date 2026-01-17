# Complete LSTM Training Guide for Google Colab

## 🎯 Overview

This guide covers the **complete end-to-end process** of training an LSTM car-following model on Google Colab, from uploading data to downloading the trained model for SUMO deployment.

**Training Time**: ~1 hour with free GPU  
**Required Upload**: 88 MB CSV file only  
**Output**: Trained ONNX model ready for SUMO

---

## 📋 Table of Contents

1. [Prerequisites](#prerequisites)
2. [Setup & Upload](#setup--upload)
3. [Data Preprocessing](#data-preprocessing)
4. [Model Architecture](#model-architecture)
5. [Training Process](#training-process)
6. [Evaluation](#evaluation)
7. [Model Export](#model-export)
8. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### What You Need
- ✅ Google account (for Colab access)
- ✅ The CSV file (88 MB): `all_segment_paired_car_following_trajectory(position-based, speed-based, processed).csv`
- ✅ Stable internet connection
- ✅ ~1-2 hours of time

### What You Get
- ✅ Trained LSTM model (ONNX format)
- ✅ Normalization scalers (for SUMO deployment)
- ✅ Model configuration file
- ✅ Training visualizations
- ✅ Performance metrics

---

## 🚀 Step-by-Step Training Process

### Step 1: Upload Notebook to Colab

1. **Go to Google Colab**:
   - Open: https://colab.research.google.com/

2. **Upload the notebook**:
   - Click: **File** → **Upload notebook**
   - Select: `LSTM_Car_Following_Training.ipynb` from your `LSTM_Training_Guide` folder
   - Wait for upload to complete

3. **Enable GPU (FREE!)**:
   - Click: **Runtime** → **Change runtime type**
   - Under **Hardware accelerator**, select: **T4 GPU** (or any available GPU)
   - Click: **Save**

4. **Verify GPU is active**:
   - Run Cell 2 in the notebook
   - Should see: "Using device: cuda" and GPU name (e.g., "Tesla T4")
   - If "Using device: cpu", recheck runtime settings

---

### Step 2: Install Packages (~2 minutes)

**Cell 1** installs all required packages:
```python
!pip install -q torch torchvision torchaudio
!pip install -q onnx onnxruntime
!pip install -q matplotlib seaborn scikit-learn pandas numpy tqdm
```

**What's being installed**:
- **PyTorch**: Deep learning framework for LSTM
- **ONNX**: Model export format for SUMO
- **scikit-learn**: Data preprocessing and normalization
- **Visualization**: matplotlib, seaborn for plotting
- **Utilities**: pandas (data loading), numpy (arrays), tqdm (progress bars)

**Expected output**: ✅ Packages installed successfully!

---

### Step 3: Upload Your CSV File (~1-2 minutes)

**Cell 3** prompts for file upload:
```python
from google.colab import files
uploaded = files.upload()
```

**What to do**:
1. Click "Choose Files" button
2. Navigate to your dataset folder
3. Select: `all_segment_paired_car_following_trajectory(position-based, speed-based, processed).csv`
4. Click "Open"
5. Wait for upload bar to complete (~1-2 minutes for 88 MB)

**Expected output**: 
```
✅ Uploaded: all_segment_paired_car_following_trajectory(...).csv (88.2 MB)
```

---

### Step 4: Load and Explore Data (~1 minute)

**Cell 4** loads the CSV:
```python
import pandas as pd
df = pd.read_csv(csv_filename)
```

**What you'll see**:
- Total rows: 584,709
- Total columns: 18
- Column names listed
- First 5 rows displayed

**Cell 5** shows statistics:
- Min/max/mean/std for each feature
- Missing values check (should be 0)

**Cell 6** analyzes sequences:
- Number of car-following pairs: 1,502
- Sequence length distribution (min: 156, max: 398, mean: 389)
- Histogram plot of sequence lengths

---

### Step 5: Data Preprocessing (~5-10 minutes)

#### A. Feature Selection (Cell 7)

**Input features** (6 total):
```python
feature_cols = [
    'processed_position',  # Vehicle position
    'processed_speed',     # Vehicle speed
    'processed_accer',     # Acceleration
    'processed_jerk',      # Jerk (rate of acceleration change)
    'length',              # Vehicle length
    'local_time'           # Timestamp
]
```

**Target outputs** (4 total):
```python
target_cols = [
    'processed_position',  # Predict future position
    'processed_speed',     # Predict future speed
    'processed_accer',     # Predict future acceleration
    'processed_jerk'       # Predict future jerk
]
```

#### B. Outlier Handling (Cell 8)

Clips extreme values at 0.1% and 99.9% quantiles:
```python
lower = df[col].quantile(0.001)
upper = df[col].quantile(0.999)
df[col] = df[col].clip(lower, upper)
```

**Why**: Removes unrealistic sensor errors without affecting 99.8% of data

#### C. Train/Val/Test Split (Cell 10)

**CRITICAL**: Splits by car-following pairs (not randomly!):
```python
train: 70% of pairs (1,051 pairs, ~409,000 samples)
val:   15% of pairs (225 pairs, ~88,000 samples)
test:  15% of pairs (226 pairs, ~88,000 samples)
```

**Why split by pairs**: Prevents data leakage - model never sees test pairs during training

#### D. Create Sequences (Cell 11, ~5 minutes)

Converts timeseries into LSTM sequences:
```python
SEQ_LENGTH = 50      # Use past 50 timesteps (5 seconds)
PRED_HORIZON = 10    # Predict next 10 timesteps (1 second)
```

**Example**:
- Input: timesteps [0-49] → Features at these 50 timesteps
- Output: timesteps [50-59] → Targets for these 10 timesteps

**Result**:
- X_train shape: (num_sequences, 50, 6) - 50 timesteps, 6 features
- y_train shape: (num_sequences, 10, 4) - 10 predictions, 4 targets

#### E. Normalization (Cell 12)

Applies Z-score normalization:
```python
scaled = (value - mean) / std
```

**Why**: LSTM performs better when features are on similar scales

**Important**: Scalers fitted on training data only, then applied to val/test

**Saved files**: `scaler_X.pkl`, `scaler_y.pkl` (needed for SUMO!)

---

### Step 6: Model Architecture (Cell 14)

```python
LSTM Car-Following Model:
├── Input: (batch, 50 timesteps, 6 features)
├── Bidirectional LSTM Layer 1: 128 units
│   └── Dropout: 0.3
├── Bidirectional LSTM Layer 2: 64 units
│   └── Dropout: 0.3
├── Fully Connected Layer: 64 units (ReLU)
│   └── Dropout: 0.2
└── Output Layer: 10×4 = 40 units
    └── Reshape: (batch, 10 timesteps, 4 targets)
```

**Model Parameters**: ~150,000 trainable parameters

**Key Features**:
- **Bidirectional**: Processes sequences forward AND backward
- **Dropout**: Prevents overfitting (randomly drops 30% of connections)
- **Multi-step prediction**: Predicts 10 future timesteps simultaneously

---

### Step 7: Training Configuration (Cell 15)

```python
optimizer = Adam(lr=0.001)           # Adaptive learning rate
loss = MSE (Mean Squared Error)       # Standard for regression
scheduler = ReduceLROnPlateau         # Reduce LR when loss plateaus
early_stopping = 15 epochs patience   # Stop if no improvement
```

**Hyperparameters**:
- Batch size: 64 sequences per update
- Max epochs: 50
- Initial learning rate: 0.001
- LR reduction factor: 0.5 (halves LR when validation loss plateaus)

---

### Step 8: Training Loop (Cell 16, ~30-60 minutes)

**Training process**:
```
For each epoch (1-50):
  1. Training phase:
     - Process all training batches
     - Compute predictions
     - Calculate MSE loss
     - Backpropagate gradients
     - Update model weights
  
  2. Validation phase:
     - Process all validation batches
     - Compute predictions (no gradient updates)
     - Calculate validation loss
  
  3. Learning rate adjustment:
     - If val loss doesn't improve for 5 epochs → reduce LR by 50%
  
  4. Model checkpointing:
     - If val loss is best so far → save model
  
  5. Early stopping check:
     - If no improvement for 15 epochs → stop training
```

**What you'll see**:
```
Epoch 1/50
Training: 100%|██████████| 640/640 [02:15<00:00]
Results:
   Train Loss: 0.245678
   Val Loss:   0.234567
   LR:         0.001000
   ✅ New best model saved!

Epoch 2/50
...
```

**Expected behavior**:
- Training loss should decrease steadily
- Validation loss should decrease (but may fluctuate)
- Best model typically achieved around epoch 20-35

**GPU vs. CPU timing**:
- GPU (T4): ~1-2 minutes per epoch → ~30-60 minutes total
- CPU: ~8-12 minutes per epoch → ~3-4 hours total

---

### Step 9: Training Visualization (Cell 17)

Creates two plots:

1. **Loss Curves**:
   - Train loss (blue line)
   - Validation loss (orange line)
   - Both should trend downward

2. **Learning Rate Schedule**:
   - Shows when LR was reduced
   - Typically decreases in steps as training plateaus

**Saved**: `training_curves.png`

---

### Step 10: Model Evaluation (Cells 18-20)

#### A. Test Set Performance (Cell 18)

```
Test Loss (MSE): 0.012345
Test RMSE: 0.111088
```

#### B. Detailed Metrics (Cell 19)

For each target variable, at each prediction horizon:

**Example output**:
```
processed_position:
   Horizon    MAE          RMSE         R²        
   ------------------------------------------------
   t+1        0.4523       0.6234       0.9845
   t+2        0.8912       1.2345       0.9712
   t+3        1.3456       1.8901       0.9523
   ...
   t+10       3.4567       4.5678       0.8234
   ------------------------------------------------
   Average    1.8234       2.4567       0.9123
```

**What good results look like**:
- Position MAE < 2.0 m (average)
- Speed MAE < 0.5 m/s (average)
- Acceleration MAE < 0.3 m/s²
- R² > 0.85 (85% variance explained)

#### C. Visual Predictions (Cell 20)

Shows 3 random samples with:
- Ground truth (actual trajectory)
- Predicted trajectory
- Plot for each target variable

**What to check**:
- ✅ Predictions closely follow ground truth
- ✅ Smooth curves (no erratic jumps)
- ✅ Degradation is gradual with horizon (t+1 better than t+10)

**Saved**: `prediction_samples.png`

---

### Step 11: Export to ONNX (Cells 21-22, ~1 minute)

#### Why ONNX?
- Framework-independent (works without PyTorch)
- Fast inference (optimized for deployment)
- Compatible with SUMO (via ONNX Runtime)

#### Export Process (Cell 21)

```python
torch.onnx.export(
    model,
    dummy_input,
    'lstm_car_following_model.onnx',
    opset_version=11,
    dynamic_axes={'input': {0: 'batch_size'}}
)
```

**Creates**: `lstm_car_following_model.onnx` (~5-10 MB)

#### Verification (Cell 22)

Tests that ONNX model produces same outputs as PyTorch:
```python
ort_session = ort.InferenceSession('lstm_car_following_model.onnx')
ort_outputs = ort_session.run(None, ort_inputs)

# Should match PyTorch outputs within numerical precision
```

**Expected**: ✅ ONNX Runtime inference matches PyTorch output!

---

### Step 12: Save Configuration (Cell 23)

Creates `model_config.json` with all important parameters:

```json
{
  "model_type": "LSTM",
  "architecture": {
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.3,
    "bidirectional": true
  },
  "data": {
    "seq_length": 50,
    "pred_horizon": 10,
    "n_features": 6,
    "n_targets": 4,
    "feature_cols": [...],
    "target_cols": [...]
  },
  "normalization": {
    "scaler_X_mean": [...],
    "scaler_X_std": [...],
    "scaler_y_mean": [...],
    "scaler_y_std": [...]
  },
  "performance": {
    "best_val_loss": 0.012345,
    "test_loss": 0.012678
  }
}
```

**Why**: Allows you to reproduce exact model architecture and preprocessing in SUMO

---

### Step 13: Download Results (Cell 24, ~30 seconds)

Creates ZIP file with all outputs:

```
lstm_car_following_model.zip (10-15 MB total):
├── lstm_car_following_model.onnx     # Trained model for SUMO
├── best_lstm_model.pth                # PyTorch weights (backup)
├── model_config.json                  # Configuration
├── scaler_X.pkl                       # Input normalization
├── scaler_y.pkl                       # Output denormalization  
├── training_curves.png                # Training visualization
└── prediction_samples.png             # Sample predictions
```

**Downloads automatically via browser**

**Important files for SUMO**:
1. `lstm_car_following_model.onnx` ← Load this in TraCI
2. `scaler_X.pkl` ← Normalize inputs before prediction
3. `scaler_y.pkl` ← Denormalize outputs after prediction
4. `model_config.json` ← Reference for parameters

---

## 📊 Understanding the Results

### What Does the Model Learn?

The LSTM learns to predict **how a following vehicle will move** based on:
- Its own past position, speed, acceleration
- Time-series patterns in car-following behavior
- Typical reaction times and following distances

**Input Example** (5 seconds of history):
```
t=-5.0s: pos=10m,  speed=15m/s, accel=0.2m/s²
t=-4.9s: pos=11.5m, speed=15.2m/s, accel=0.2m/s²
...
t=0.0s:  pos=85m, speed=18m/s, accel=0.0m/s²
```

**Output Prediction** (1 second into future):
```
t=+0.1s: pos=86.8m, speed=18.0m/s, accel=-0.1m/s²
t=+0.2s: pos=88.6m, speed=17.9m/s, accel=-0.1m/s²
...
t=+1.0s: pos=103m, speed=17.1m/s, accel=-0.1m/s²
```

### Interpreting Metrics

**MAE (Mean Absolute Error)**:
- Average prediction error in original units
- Position MAE = 1.5m means predictions off by 1.5 meters on average
- Lower is better

**RMSE (Root Mean Squared Error)**:
- Penalizes large errors more than MAE
- Similar to MAE but higher (due to squaring)
- Lower is better

**R² (Coefficient of Determination)**:
- How much variance the model explains
- R² = 0.90 means model explains 90% of variation
- Range: 0 to 1, higher is better
- > 0.85 is excellent for this problem

---

## ⚙️ Hyperparameter Tuning (Optional)

If initial results aren't satisfactory, try adjusting:

### Sequence Length
```python
SEQ_LENGTH = 30  # Shorter (3s) - faster, less context
SEQ_LENGTH = 50  # Default (5s) - balanced
SEQ_LENGTH = 70  # Longer (7s) - more context, slower
```

### Prediction Horizon
```python
PRED_HORIZON = 5   # 0.5s ahead - easier
PRED_HORIZON = 10  # 1.0s ahead - default
PRED_HORIZON = 20  # 2.0s ahead - harder
```

### Model Size
```python
hidden_size = 64   # Smaller - faster, less capacity
hidden_size = 128  # Default - balanced
hidden_size = 256  # Larger - more capacity, slower
```

### Regularization
```python
dropout = 0.2  # Less regularization
dropout = 0.3  # Default
dropout = 0.5  # More regularization (if overfitting)
```

**When to tune**:
- Train loss << Val loss → Increase dropout (overfitting)
- Both losses high → Increase model size or sequence length
- Training unstable → Decrease learning rate

---

## 🐛 Troubleshooting

### Issue 1: "No GPU available"

**Solution**:
1. Runtime → Change runtime type → Select GPU
2. If no GPU shown, Colab may be at capacity (try later)
3. Can train on CPU (just slower: ~3-4 hours)

### Issue 2: "Upload failed" or "Connection timeout"

**Solution**:
1. Check internet connection
2. Try uploading again
3. Alternative: Upload to Google Drive, mount in Colab:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   df = pd.read_csv('/content/drive/MyDrive/path/to/file.csv')
   ```

### Issue 3: "Out of memory" during training

**Solution**:
1. Reduce batch size: Change `BATCH_SIZE = 64` to `BATCH_SIZE = 32`
2. Reduce sequence length: `SEQ_LENGTH = 30` instead of `50`
3. Clear output cells: Edit → Clear all outputs

### Issue 4: "Session timeout" (Colab disconnects)

**Prevention**:
- Don't leave idle for > 90 minutes
- Keep browser tab active
- Use Auto-click extension to prevent timeout

**If it happens**:
- Training progress is lost
- Must restart from beginning
- Download model immediately after training completes!

### Issue 5: Loss not decreasing

**Possible causes & solutions**:
1. **Learning rate too high**: Reduce to 0.0001
2. **Bad initialization**: Re-run from beginning
3. **Data issues**: Check for NaN values in CSV
4. **Model too simple**: Increase hidden_size to 256

### Issue 6: Overfitting (Train loss << Val loss)

**Solutions**:
1. Increase dropout: 0.3 → 0.5
2. More training data: Use more CF pairs (if available)
3. Simpler model: Reduce hidden_size to 64
4. Early stopping already helps (patience=15)

---

## ⏱️ Expected Timeline

| Step | Time (GPU) | Time (CPU) |
|------|------------|------------|
| Upload notebook | 1 min | 1 min |
| Install packages | 2 min | 2 min |
| Upload CSV | 1-2 min | 1-2 min |
| Load & explore data | 1 min | 1 min |
| Create sequences | 5-10 min | 5-10 min |
| **Training** | **30-60 min** | **3-4 hours** |
| Evaluation | 2-3 min | 5-10 min |
| Export & download | 2 min | 2 min |
| **TOTAL** | **~45-80 min** | **~220-270 min** |

---

## ✅ Success Checklist

After training completes, verify:

- [ ] Training loss decreased over epochs
- [ ] Validation loss decreased (with some fluctuation)
- [ ] Best val loss < 0.02 (normalized scale)
- [ ] Test MAE for position < 2.5m
- [ ] Test MAE for speed < 0.8 m/s
- [ ] Test R² > 0.80 for all targets
- [ ] Prediction plots look smooth and reasonable
- [ ] ONNX model exported successfully
- [ ] ZIP file downloaded with all outputs

If all checked → Training successful! ✅

---

## 🎉 You're Done!

After successfully downloading the ZIP file, you have:

1. ✅ A trained LSTM model (`lstm_car_following_model.onnx`)
2. ✅ Scalers for normalization (`scaler_X.pkl`, `scaler_y.pkl`)
3. ✅ Model configuration (`model_config.json`)
4. ✅ Training visualizations (proof of successful training)

## 🚀 Next Step

Proceed to **`04_Implementation_And_SUMO.md`** to learn how to:
- Integrate the trained model with SUMO simulator
- Create TraCI controller
- Test car-following behavior in simulation
- Deploy for traffic simulation studies

**Congratulations on training your first LSTM car-following model!** 🎊
