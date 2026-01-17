# Dataset Overview: Waymo Car-Following Trajectories

## 📊 Dataset Summary

**Source**: Waymo Open Dataset - Vehicle Trajectory Data  
**Total Size**: ~5 GB (full dataset with videos/images)  
**Training Data Size**: 88 MB (CSV only)  
**Samples**: 584,709 timesteps  
**Car-Following Pairs**: 1,502 unique pairs  
**Time Resolution**: 0.1 seconds (10 Hz)

---

## 📁 Complete Dataset Structure

```
Vehicle trajectory data processed from the Waymo Open Dataset/
├── Extracted object information from the original dataset/
│   ├── segment_0_100_all_frame_all_object_info.csv
│   ├── segment_100_200_all_frame_all_object_info.csv
│   └── ... (10 more CSVs, ~2 GB total)
│
├── Selected Car Following (CF) pairs and their trajectories/
│   ├── all_segment_paired_car_following_trajectory(...).csv  ← PRIMARY DATA
│   └── trajectory_plots/
│       └── ... (1,522 PNG images, ~50 MB)
│
├── Trajectory view videos (visualization of object information)/
│   └── ... (1,000 AVI videos, ~6 GB)
│
└── Version 2/
    ├── all_seg_paired_cf_trj_final_with_large_vehicle.csv
    ├── AV_HV_and_HV_AV_CF_pair_record_with_large_vehicle.csv
    ├── HV_HV_pair_record_with_large_vehicle.csv
    └── ... (5 CSVs total, ~200 MB)
```

---

## 📄 Main Training Data (CSV)

### File Details
- **Filename**: `all_segment_paired_car_following_trajectory(position-based, speed-based, processed).csv`
- **Size**: 88.18 MB
- **Rows**: 584,709 timesteps
- **Columns**: 18 features

### Column Breakdown

| # | Column Name | Type | Description |
|---|-------------|------|-------------|
| 1 | segment_id | int | Waymo segment identifier (3-1000) |
| 2 | local_veh_id | int | Local vehicle ID within segment |
| 3 | length | float | Vehicle length (meters) |
| 4 | local_time | float | Timestamp within segment (0.0-19.85s) |
| 5 | follower_id | int | Following vehicle ID |
| 6 | leader_id | int | Leading vehicle ID |
| 7-9 | position_based_position<br>speed_based_position<br>processed_position | float | Vehicle position (meters)<br>3 calculation methods |
| 10-12 | position_based_speed<br>speed_based_speed<br>processed_speed | float | Vehicle speed (m/s)<br>3 calculation methods |
| 13-15 | position_based_accer<br>speed_based_accer<br>processed_accer | float | Acceleration (m/s²)<br>3 calculation methods |
| 16-18 | position_based_jerk<br>speed_based_jerk<br>processed_jerk | float | Jerk (m/s³)<br>3 calculation methods |

### Three Calculation Methods Explained

1. **Position-based**: Derived from position data (via differentiation)
2. **Speed-based**: Derived from speed data (different sensor/estimation)
3. **Processed**: Cleaned/combined version (recommended for use)

---

## 📈 Dataset Statistics

### Overall Statistics
- **Unique segments**: 439
- **Unique followers**: 73
- **Unique leaders**: 74
- **Unique vehicles**: 79
- **Missing values**: 0 (complete dataset!)

### Sequence Characteristics
- **Min sequence length**: 156 timesteps (15.6 seconds)
- **Max sequence length**: 398 timesteps (39.8 seconds)
- **Mean sequence length**: 389 timesteps (38.9 seconds)
- **Median sequence length**: 396 timesteps (39.6 seconds)

### Feature Ranges

| Feature | Min | 25% | Median | 75% | Max |
|---------|-----|-----|--------|-----|-----|
| **Position (m)** | 0.0 | 14.9 | 42.5 | 92.7 | 655.8 |
| **Speed (m/s)** | 0.0 | 0.35 | 4.51 | 9.93 | 33.77 |
| **Acceleration (m/s²)** | -5.94 | -0.22 | 0.0 | 0.31 | 4.82 |
| **Jerk (m/s³)** | -9.94 | -0.19 | 0.0 | 0.19 | 9.32 |

---

## 🎥 Visualization Files (Not for Training)

### Videos (1,000 AVI files, ~6 GB)
- **Purpose**: Animated top-down view of all vehicles in each segment
- **Format**: AVI video files (~6 MB each)
- **Naming**: `animation_top_view_segment_XXX.avi`
- **Use case**: 
  - Visual inspection of vehicle behaviors
  - Quality control for data extraction
  - Research presentations
  - Understanding traffic scenarios
- **NOT used for**: Machine learning model training

### Images (1,522 PNG files, ~50 MB)
- **Purpose**: Position-time plots for individual car-following pairs
- **Format**: PNG images
- **Naming**: `Segment_XXX_FollowerID-LeaderID_position_time_plot.png`
- **Use case**:
  - Quick visual check of specific pairs
  - Identify outliers or anomalies
  - Validate extracted data
- **NOT used for**: Machine learning model training

### Raw CSVs (12 files, ~2 GB)
- **Purpose**: Raw extracted data from Waymo .tfrecord files
- **Content**: All vehicles (not just car-following pairs)
- **Processing**: Already processed into main CF trajectory CSV
- **Use case**: Original data before car-following pair extraction
- **NOT used for**: Training (data already in main CSV)

---

## 🔍 What Makes This a Good Car-Following Dataset?

### 1. **Real-World Data**
- Collected from actual Waymo autonomous vehicles
- Diverse traffic scenarios (highway, urban, various speeds)
- Natural driver behaviors (not simulated)

### 2. **High Quality**
- No missing values
- Multiple calculation methods for validation
- Long sequences (avg 39 seconds per pair)
- High temporal resolution (0.1s)

### 3. **Rich Features**
- Position, speed, acceleration, jerk
- Vehicle characteristics (length)
- Leader-follower relationships clearly identified

### 4. **Sufficient Volume**
- 1,502 unique car-following pairs
- 584,709 timesteps
- Variety of driving conditions

---

## 🎯 Data Characteristics for LSTM Training

### Why LSTM is Ideal for This Data

1. **Temporal Dependencies**: Sequential data with clear time ordering
2. **Long Sequences**: Average 389 timesteps requires memory of past states
3. **Multi-variate**: Position, speed, acceleration, jerk all interrelated
4. **Non-linear Dynamics**: Complex car-following behaviors
5. **Continuous Values**: Regression problem (not classification)

### Problem Type Classification

- ✅ **Sequence-to-Sequence Prediction**: Past 50 timesteps → Future 10 timesteps
- ✅ **System Identification**: Model the car-following dynamics
- ✅ **Time Series Forecasting**: Continuous trajectory prediction
- ❌ **NOT Control/RL**: No actions or rewards to optimize
- ❌ **NOT Classification**: Predicting continuous values, not categories

---

## 📊 Sample Data Inspection

### First 3 Rows of Main CSV:

```
segment_id  local_veh_id  length  local_time  follower_id  leader_id  processed_position  processed_speed  processed_accer  processed_jerk
    3            5         4.31      0.0           0            5         32.771199          17.156036        0.097278        0.010500
    3            5         4.31      0.1           0            5         34.487287          17.165727        0.097278        0.010500
    3            5         4.31      0.2           0            5         36.204348          17.175492        0.099377        0.029416
```

**Interpretation**:
- Segment 3, vehicle pair (follower 0, leader 5)
- Vehicle length: 4.31 meters
- At t=0.0s: position=32.77m, speed=17.16m/s, accel=0.097m/s²
- At t=0.1s: position=34.49m, speed=17.17m/s (slight speed increase)
- At t=0.2s: position=36.20m, speed=17.18m/s (continuing to accelerate)

---

## 🔧 Data Quality Checks Performed

1. ✅ **No missing values**: All 584,709 rows complete
2. ✅ **Sequence continuity**: Time increases monotonically within pairs
3. ✅ **Physical constraints**: Speeds/accelerations within realistic bounds
4. ✅ **Outliers handled**: Extreme values clipped at 0.1% and 99.9% quantiles
5. ✅ **Consistent IDs**: Follower-leader pairs remain constant within sequences

---

## 📝 Key Takeaways

1. **For Training**: Only need the 88 MB CSV file
2. **Videos/Images**: Visualization only, NOT for ML
3. **Raw CSVs**: Already processed, NOT needed
4. **Data Quality**: Excellent - complete, clean, real-world
5. **Problem Type**: Sequence prediction with LSTM (perfect fit!)

---

## 🚀 Next Steps

1. Upload the 88 MB CSV to Google Colab
2. Use `processed_*` columns for features/targets
3. Create sequences (50 input → 10 output timesteps)
4. Train LSTM model
5. Export to ONNX for SUMO deployment

**See `02_Files_For_Colab.md` for upload instructions!**
