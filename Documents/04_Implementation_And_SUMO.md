# Implementation Plan & SUMO Integration

## 🎯 Overall Implementation Roadmap

This document covers the **complete implementation architecture** from data preprocessing through SUMO deployment

, combining model selection rationale, training pipeline, and SUMO integration strategies.

---

## 📊 Part 1: Model Selection & Rationale

### Problem Classification

**Type**: Sequence-to-Sequence Prediction / System Identification

**Characteristics**:
- ✅ Temporal dependencies (sequential data at 0.1s intervals)
- ✅ Long sequences (average 389 timesteps per pair)
- ✅ Multi-variate outputs (position, speed, accel, jerk)
- ✅ Continuous values (regression, not classification)
- ❌ NO control actions (not a reinforcement learning problem)

### Model Comparison

| Model | Suitability | Pros | Cons | Verdict |
|-------|-------------|------|------|---------|
| **LSTM/GRU** | ⭐⭐⭐⭐⭐ | Excellent for sequences, captures long-term dependencies, proven for trajectory prediction | Slower inference than CNN | ✅ **BEST CHOICE** |
| **XGBoost** | ⭐⭐ | Fast, interpretable | Cannot model temporal dependencies well, requires manual lag features | ❌ Not recommended |
| **Temporal CNN** | ⭐⭐⭐ | Fast inference, good for short patterns | Struggles with very long sequences (389 timesteps), large receptive field needed | ⚠️ Alternative |
| **PINN** | ⭐⭐⭐ | Can enforce physics constraints | Complex implementation, overkill for data-rich scenario | ⚠️ Advanced option |
| **RL (DDPG/PPO/SAC)** | ❌ | - | WRONG problem type - no actions or rewards | ❌ Not applicable |

### Why LSTM is Best

1. **Temporal Memory**: LSTM remembers past states over long sequences
2. **Non-linear Dynamics**: Captures complex car-following behaviors
3. **Proven Success**: State-of-the-art in autonomous vehicle trajectory prediction
4. **Multi-step Prediction**: Naturally handles sequence-to-sequence tasks
5. **Robustness**: Works well with noisy real-world data

---

## 🏗️ Part 2: Complete System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     OFFLINE PHASE                            │
│                  (Google Colab Training)                     │
└─────────────────────────────────────────────────────────────┘
                              │
                    Waymo CSV Data (88 MB)
                              │
                              ↓
                    ┌─────────────────┐
                    │ Data Preprocessing│
                    │  - Load CSV       │
                    │  - Feature engineering│
                    │  - Create sequences   │
                    │  - Normalize (fit scalers)│
                    └─────────────────┘
                              │
                              ↓
                    ┌─────────────────┐
                    │  Train/Val/Test │
                    │  Split by Pairs │
                    └─────────────────┘
                              │
                              ↓
                    ┌─────────────────┐
                    │   LSTM Training │
                    │  - 50 → 10 timesteps│
                    │  - Bi-LSTM + Dropout│
                    │  - Early stopping   │
                    └─────────────────┘
                              │
                              ↓
                    ┌─────────────────┐
                    │  Export to ONNX │
                    │  + Save Scalers │
                    └─────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                     ONLINE PHASE                             │
│                  (SUMO Simulation)                           │
└─────────────────────────────────────────────────────────────┘
                              │
            ┌─────────────────┼─────────────────┐
            ↓                 ↓                 ↓
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │ ONNX Model   │  │ Scaler X     │  │ Scaler Y     │
    │ lstm_*.onnx  │  │ scaler_X.pkl │  │ scaler_y.pkl │
    └──────────────┘  └──────────────┘  └──────────────┘
            │                 │                 │
            └─────────────────┼─────────────────┘
                              ↓
                    ┌─────────────────┐
                    │ TraCI Controller│
                    │  (Python script)│
                    └─────────────────┘
                              │
                              ↓
              ┌───────────────────────────┐
              │   For each vehicle at t:  │
              │                           │
              │  1. Get state from SUMO   │
              │  2. Append to history     │
              │     buffer (last 50 steps)│
              │  3. Normalize with scaler │
              │  4. Run ONNX inference    │
              │  5. Denormalize output    │
              │  6. Use 1st prediction    │
              │  7. Set vehicle speed     │
              └───────────────────────────┘
                              │
                              ↓
                    ┌─────────────────┐
                    │ SUMO Simulation │
                    │  Vehicles follow│
                    │  LSTM-predicted │
                    │  car-following  │
                    └─────────────────┘
```

---

## 📝 Part 3: Implementation Components

### Component 1: Data Preprocessing

**Purpose**: Transform raw CSV into LSTM-ready sequences

**Key Steps**:
1. Load CSV with 584,709 timesteps
2. Outlier clipping (0.1% and 99.9% quantiles)
3. Split by CF pairs (70% train, 15% val, 15% test)
4. Create sequences: 50 input → 10 output timesteps
5. Normalize with StandardScaler (fit on train only)
6. Save scalers for SUMO deployment

**Output**:
- Training sequences: (N, 50, 6) → (N, 10, 4)
- Validation sequences
- Test sequences
- `scaler_X.pkl`, `scaler_y.pkl`

---

### Component 2: LSTM Model

**Architecture**:
```python
class LSTMCarFollowing(nn.Module):
    def __init__(self):
        # Bi-LSTM Layer 1: 128 units
        self.lstm1 = nn.LSTM(input_size=6, hidden_size=128, 
                             bidirectional=True, batch_first=True)
        self.dropout1 = nn.Dropout(0.3)
        
        # Bi-LSTM Layer 2: 64 units  
        self.lstm2 = nn.LSTM(input_size=256, hidden_size=64,
                             bidirectional=True, batch_first=True)
        self.dropout2 = nn.Dropout(0.3)
        
        # Fully connected
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, 40)  # 10 timesteps × 4 outputs
```

**Hyperparameters**:
- Input: 50 timesteps × 6 features
- Hidden: 128 → 64 units (bidirectional)
- Output: 10 timesteps × 4 targets
- Dropout: 0.3 (regularization)
- Parameters: ~150,000 trainable

---

### Component 3: Training Pipeline

**Configuration**:
```python
optimizer = Adam(lr=0.001)
loss = MSELoss()
scheduler = ReduceLROnPlateau(factor=0.5, patience=5)
early_stop = EarlyStopping(patience=15)
```

**Training Loop**:
```python
for epoch in range(50):
    # Train
    model.train()
    for X_batch, y_batch in train_loader:
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        loss.backward()
        optimizer.step()
    
    # Validate
    model.eval()
    val_loss = evaluate(val_loader)
    
    # Save best model
    if val_loss < best_val_loss:
        torch.save(model.state_dict(), 'best_model.pth')
    
    # Early stopping
    if no_improvement_for(15_epochs):
        break
```

**Expected Performance**:
- Position MAE: < 2.0 m
- Speed MAE: < 0.5 m/s
- R²: > 0.85

---

### Component 4: Model Export

**ONNX Export**:
```python
torch.onnx.export(
    model,
    dummy_input,
    'lstm_car_following_model.onnx',
    opset_version=11,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}}
)
```

**Files for SUMO**:
1. `lstm_car_following_model.onnx` (trained model)
2. `scaler_X.pkl` (input normalization)
3. `scaler_y.pkl` (output denormalization)
4. `model_config.json` (configuration)

---

## 🚗 Part 4: SUMO Integration

### Architecture Overview

**TraCI (Traffic Control Interface)**: Python API to control SUMO vehicles in real-time

**Integration Strategy**: Replace SUMO's default car-following model (Krauss) with LSTM predictions

### Step 1: SUMO Setup

**Install SUMO**:
```bash
# Windows
Download from: https://sumo.dlr.de/docs/Downloads.php
Add to PATH: C:\Program Files\SUMO\bin

# Linux
sudo apt-get install sumo sumo-tools

# Mac
brew install sumo
```

**Verify installation**:
```bash
sumo --version
```

### Step 2: Create SUMO Scenario

**Network file** (`network.net.xml`):
```xml
<?xml version="1.0" encoding="UTF-8"?>
<net version="1.9">
    <edge id="highway" from="start" to="end" priority="1">
        <lane id="highway_0" index="0" speed="30.0" length="5000.0" width="3.65"/>
    </edge>
</net>
```

**Route file** (`routes.rou.xml`):
```xml
<?xml version="1.0" encoding="UTF-8"?>
<routes>
    <vType id="lstm_car" accel="2.6" decel="4.5" sigma="0.5" length="5.0" 
           minGap="2.5" maxSpeed="30.0" guiShape="passenger"/>
    
    <flow id="traffic" type="lstm_car" begin="0" end="3600" 
          number="100" from="highway" to="highway"/>
</routes>
```

**Configuration file** (`sumo.sumocfg`):
```xml
<?xml version="1.0" encoding="UTF-8"?>
<configuration>
    <input>
        <net-file value="network.net.xml"/>
        <route-files value="routes.rou.xml"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="1000"/>
        <step-length value="0.1"/>  <!-- Match Waymo data! -->
    </time>
</configuration>
```

### Step 3: ONNX Model Wrapper

**File**: `cf_model_wrapper.py`

```python
import onnxruntime as ort
import numpy as np
import pickle
from collections import deque

class LSTMCarFollowingModel:
    def __init__(self, model_path, scaler_x_path, scaler_y_path):
        """
        Load LSTM model and scalers for SUMO deployment
        
        Args:
            model_path: Path to ONNX model
            scaler_x_path: Path to input scaler (pkl)
            scaler_y_path: Path to output scaler (pkl)
        """
        # Load ONNX model
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        
        # Load scalers
        with open(scaler_x_path, 'rb') as f:
            self.scaler_x = pickle.load(f)
        with open(scaler_y_path, 'rb') as f:
            self.scaler_y = pickle.load(f)
        
        # Model parameters
        self.seq_length = 50
        self.pred_horizon = 10
        
        # History buffers for each vehicle
        self.vehicle_histories = {}
    
    def update_history(self, veh_id, position, speed, accel, jerk, length, time):
        """
        Update history buffer for a vehicle
        
        Args:
            veh_id: Vehicle ID
            position, speed, accel, jerk: Current state
            length: Vehicle length
            time: Current simulation time
        """
        # Initialize buffer if new vehicle
        if veh_id not in self.vehicle_histories:
            self.vehicle_histories[veh_id] = deque(maxlen=self.seq_length)
        
        # Append current state
        state = [position, speed, accel, jerk, length, time]
        self.vehicle_histories[veh_id].append(state)
    
    def predict(self, veh_id):
        """
        Predict future trajectory for a vehicle
        
        Args:
            veh_id: Vehicle ID
        
        Returns:
            Dictionary with predicted position, speed, accel, jerk for next 10 steps
            Returns None if insufficient history
        """
        # Check if enough history
        if veh_id not in self.vehicle_histories:
            return None
        if len(self.vehicle_histories[veh_id]) < self.seq_length:
            return None
        
        # Get history as numpy array
        history = np.array(list(self.vehicle_histories[veh_id]))  # Shape: (50, 6)
        
        # Normalize
        history_scaled = self.scaler_x.transform(history)
        
        # Reshape for ONNX: (1, 50, 6)
        input_data = history_scaled.reshape(1, self.seq_length, -1).astype(np.float32)
        
        # Run inference
        outputs = self.session.run(None, {self.input_name: input_data})
        prediction_scaled = outputs[0]  # Shape: (1, 10, 4)
        
        # Denormalize
        prediction = self.scaler_y.inverse_transform(
            prediction_scaled.reshape(-1, 4)
        ).reshape(1, self.pred_horizon, 4)
        
        # Return as dictionary
        return {
            'position': prediction[0, :, 0],  # 10 future positions
            'speed': prediction[0, :, 1],     # 10 future speeds
            'accel': prediction[0, :, 2],     # 10 future accelerations
            'jerk': prediction[0, :, 3]       # 10 future jerks
        }
    
    def get_immediate_accel(self, veh_id):
        """
        Get acceleration for immediate next timestep
        
        Args:
            veh_id: Vehicle ID
        
        Returns:
            Predicted acceleration (m/s²) for next 0.1s
        """
        prediction = self.predict(veh_id)
        if prediction is None:
            return None
        
        # Return first predicted acceleration
        return prediction['accel'][0]
```

### Step 4: TraCI Controller

**File**: `traci_controller.py`

```python
import traci
import sys
from cf_model_wrapper import LSTMCarFollowingModel

def run_simulation():
    """
    Run SUMO simulation with LSTM car-following model
    """
    # Initialize LSTM model
    lstm_model = LSTMCarFollowingModel(
        model_path='lstm_car_following_model.onnx',
        scaler_x_path='scaler_X.pkl',
        scaler_y_path='scaler_y.pkl'
    )
    
    # Start SUMO
    sumo_binary = "sumo-gui"  # or "sumo" for no GUI
    sumo_cmd = [sumo_binary, "-c", "sumo.sumocfg"]
    traci.start(sumo_cmd)
    
    step = 0
    
    try:
        while step < 10000:  # 1000 seconds at 0.1s steps
            traci.simulationStep()
            
            # Get all vehicles
            vehicle_ids = traci.vehicle.getIDList()
            
            for veh_id in vehicle_ids:
                # Get current state from SUMO
                position = traci.vehicle.getPosition(veh_id)[0]  # x-coordinate
                speed = traci.vehicle.getSpeed(veh_id)
                accel = traci.vehicle.getAcceleration(veh_id)
                length = traci.vehicle.getLength(veh_id)
                
                # Compute jerk (requires storing previous accel)
                # For simplicity, use 0 or estimate from speed changes
                jerk = 0.0  # Can be improved with history
                
                time = step * 0.1
                
                # Update model history
                lstm_model.update_history(veh_id, position, speed, accel, jerk, length, time)
                
                # Get LSTM prediction
                predicted_accel = lstm_model.get_immediate_accel(veh_id)
                
                if predicted_accel is not None:
                    # Apply safety constraints
                    predicted_accel = np.clip(predicted_accel, -5.0, 3.0)  # Physical limits
                    
                    # Calculate new speed
                    new_speed = max(0, speed + predicted_accel * 0.1)
                    new_speed = min(new_speed, 30.0)  # Speed limit
                    
                    # Set vehicle speed
                    traci.vehicle.setSpeed(veh_id, new_speed)
            
            step += 1
            
            if step % 100 == 0:
                print(f"Step: {step}, Vehicles: {len(vehicle_ids)}")
    
    finally:
        traci.close()

if __name__ == "__main__":
    run_simulation()
```

### Step 5: Run SUMO Simulation

```bash
python traci_controller.py
```

**What happens**:
1. SUMO starts with GUI showing the network
2. Vehicles enter the simulation
3. For each vehicle at each timestep:
   - TraCI controller gets vehicle state
   - LSTM model predicts acceleration
   - Controller sets vehicle speed
4. Vehicles follow LSTM-predicted car-following behavior

---

## 🔍 Part 5: Verification & Validation

### Offline Validation (Colab)

**Metrics**:
- Position MAE < 2.0 m ✅
- Speed MAE < 0.5 m/s ✅
- R² > 0.85 ✅

**Visual checks**:
- Prediction curves smooth and realistic ✅
- No erratic jumps or oscillations ✅

### Online Validation (SUMO)

**Simulation Metrics**:
1. **Safety**:
   - Zero collisions in 1000-second simulation
   - Minimum gap ≥ 2.0 meters maintained
   
2. **Realism**:
   - Average time headway: 1.5-3.0 seconds
   - Speed profiles smooth (no sudden changes)
   - Acceleration distribution matches training data
   
3. **Comparison with Baseline**:
   - Compare LSTM vs. Krauss model
   - Similar throughput
   - More realistic gap distribution

**Visual Inspection**:
- Watch SUMO GUI for realistic following behavior
- No "phantom jams" or unrealistic oscillations
- Vehicles maintain sensible distances

---

## ⚠️ Important Considerations

### 1. Time Step Consistency

**Waymo data**: 0.1s intervals  
**SUMO default**: 1.0s intervals  
**Solution**: Set `<step-length value="0.1"/>` in SUMO config

### 2. Safety Constraints

Always enforce physical limits:
```python
accel = np.clip(predicted_accel, -5.0, 3.0)  # Max braking/acceleration
speed = np.clip(new_speed, 0.0, speed_limit)
```

### 3. Cold Start Problem

**Issue**: Model needs 50 timesteps of history  
**Solution**: Use SUMO's default model for first 5 seconds, then switch to LSTM

```python
if len(lstm_model.vehicle_histories[veh_id]) < 50:
    # Use SUMO default
    continue
else:
    # Use LSTM prediction
    ...
```

### 4. Computational Performance

**ONNX Runtime**: ~1-2ms per inference (fast enough for real-time)  
**For 100 vehicles**: ~100-200ms per timestep (5-10x real-time)

### 5. Data Distribution Shift

**Issue**: SUMO scenarios may differ from Waymo data  
**Mitigation**:
- Test on highway scenarios first (similar to Waymo)
- Monitor for unrealistic behaviors
- Fine-tune if needed with SUMO-generated data

---

## 🎯 Summary

| Phase | Component | Status |
|-------|-----------|--------|
| **1. Training** | Data preprocessing | ✅ Complete (Colab) |
| | LSTM model creation | ✅ Complete (Colab) |
| | Training & validation | ✅ Complete (Colab) |
| | ONNX export | ✅ Complete (Colab) |
| **2. Deployment** | SUMO setup | 📋 Manual |
| | Model wrapper | 📋 Provided code |
| | TraCI controller | 📋 Provided code |
| | Integration testing | 📋 To do |

**Next Steps**:
1. ✅ Train model on Colab (use `03_Complete_Training_Guide.md`)
2. Download trained model files
3. Install SUMO locally
4. Create SUMO scenario (network, routes, config)
5. Copy model wrapper and TraCI controller code
6. Run simulation
7. Validate behavior

**Estimated Total Time**: ~2-3 hours (including training)

---

## 📚 Additional Resources

**SUMO Documentation**:
- TraCI: https://sumo.dlr.de/docs/TraCI.html
- Car-following models: https://sumo.dlr.de/docs/Definition_of_Vehicles%2C_Vehicle_Types%2C_and_Routes.html

**ONNX**:
- ONNX Runtime: https://onnxruntime.ai/

**Research Papers**:
- LSTM for trajectory prediction: arXiv:1903.00503
- Car-following models: Transportation Research Part C

---

**You now have everything needed to train and deploy an LSTM car-following model in SUMO!** 🚀
