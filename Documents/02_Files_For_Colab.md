# Which Files to Upload to Google Colab

## ✅ THE ANSWER: Upload ONLY ONE File (88 MB)

```
all_segment_paired_car_following_trajectory(position-based, speed-based, processed).csv
```

**Location**:
```
Vehicle trajectory data processed from the Waymo Open Dataset/
└── Selected Car Following (CF) pairs and their trajectories/
    └── all_segment_paired_car_following_trajectory(position-based, speed-based, processed).csv
```

---

## 📊 Complete File Breakdown

### ✅ REQUIRED (Upload to Colab)

| File | Size | Purpose | Upload? |
|------|------|---------|---------|
| `all_segment_paired_car_following_trajectory(...)`.csv | 88 MB | **PRIMARY TRAINING DATA**<br>All car-following trajectories | ✅ **YES** |

---

### ❌ NOT NEEDED (Skip These)

#### 1. Raw Object Information (12 CSV files, ~2 GB)

| File | Size | Why NOT Needed |
|------|------|----------------|
| `segment_0_100_all_frame_all_object_info.csv` | ~200 MB | Already processed into main CSV |
| `segment_100_200_all_frame_all_object_info.csv` | ~200 MB | Already processed into main CSV |
| `segment_200_300_all_frame_all_object_info.csv` | ~200 MB | Already processed into main CSV |
| ... (9 more files) | ~1.5 GB | Already processed into main CSV |

**Reason**: These are RAW extractions from Waymo .tfrecord files containing ALL vehicles (not just car-following pairs). They've already been processed and filtered into the main CSV.

#### 2. Trajectory Videos (1,000 AVI files, ~6 GB)

| Files | Total Size | Why NOT Needed |
|-------|------------|----------------|
| `animation_top_view_segment_*.avi` (1-1000) | ~6 GB | Visualization for humans, NOT for ML training |

**What they contain**: Animated top-down view showing all vehicles moving over time in each segment.

**Purpose**: 
- Researchers visually inspect vehicle behaviors
- Quality control (verify tracking accuracy)
- Create visualizations for papers/presentations
- Understand traffic scenarios

**Why not for training**: Machine learning models learn from numerical data (CSV), not videos. Videos are for human eyes!

#### 3. Trajectory Plots (1,522 PNG images, ~50 MB)

| Files | Total Size | Why NOT Needed |
|-------|------------|----------------|
| `Segment_*_*-*_position_time_plot.png` | ~50 MB | Static plots for visual analysis |

**What they contain**: Position vs. time graphs for each individual car-following pair.

**Purpose**:
- Quick visual check of specific pairs
- Identify anomalies or outliers
- Validate that CSV data looks reasonable

**Why not for training**: These are plots OF the data, not the data itself. All information is already in the CSV.

#### 4. Version 2 Files (5 CSV files, ~200 MB)

| File | Size | Purpose | Upload? |
|------|------|---------|---------|
| `all_seg_paired_cf_trj_final_with_large_vehicle.csv` | ~100 MB | Same data + vehicle type labels | ⚠️ Optional |
| `AV_HV_and_HV_AV_CF_pair_record_with_large_vehicle.csv` | ~30 MB | Pair records with vehicle types | ❌ No |
| `HV_HV_pair_record_with_large_vehicle.csv` | ~30 MB | Human vehicle pairs only | ❌ No |
| `all_segment_all_vehicle_object_id_and_local_id_match.csv` | ~20 MB | ID mapping | ❌ No |

**Difference from main CSV**: Includes vehicle type classification (car/truck/bus)

**When to use**: Only if you want to train separate models for different vehicle types

**For basic training**: Use the main CSV (simpler, sufficient)

---

## 🤔 Common Questions

### Q1: "Do I need to upload videos for the model to see vehicle movements?"

**A**: ❌ **NO!** 
- The CSV already contains position data at 0.1-second intervals
- Position changes over time = movement
- LSTM learns temporal patterns from the numerical sequences
- Videos are just a visual representation of what's already in the CSV

**Analogy**: If you're studying earthquake data, you don't need to show the model videos of buildings shaking. The seismograph readings (numbers) are enough!

### Q2: "Are the images used as input features?"

**A**: ❌ **NO!**
- The images are plots MADE FROM the CSV data
- They show position vs. time graphs
- They contain no new information
- LSTM takes numerical sequences, not images

**Analogy**: If you have a table of temperatures, plotting them doesn't create new data - it's just a visualization.

### Q3: "Why do these other files exist if they're not needed?"

**A**: They serve research and validation purposes:

1. **Videos**: 
   - Researchers watch to understand what's happening in the scene
   - Verify that data extraction was correct
   - Create visualizations for publications

2. **Images**:
   - Quick visual sanity checks
   - Spot outliers or errors
   - Show examples in presentations

3. **Raw CSVs**:
   - Archive of original extractions
   - If someone wants to re-process differently
   - Transparency in data pipeline

**Think of it like**: Having both a movie (videos) AND a transcript (CSV). For analysis, you only need the transcript!

### Q4: "What if I want to filter by vehicle type (cars vs. trucks)?"

**A**: Then use Version 2 files:
- Upload `all_seg_paired_cf_trj_final_with_large_vehicle.csv` instead
- This includes vehicle type labels
- Otherwise, the main CSV is sufficient

---

## 📤 How to Upload to Colab

### Option 1: Direct Upload (Recommended)

1. Run this cell in your Colab notebook:
   ```python
   from google.colab import files
   uploaded = files.upload()
   ```

2. Click "Choose Files"

3. Navigate to:
   ```
   C:\Users\Admin\Documents\dataset\
   Vehicle trajectory data processed from the Waymo Open Dataset\
   Selected Car Following (CF) pairs and their trajectories\
   ```

4. Select:
   ```
   all_segment_paired_car_following_trajectory(position-based, speed-based, processed).csv
   ```

5. Wait ~1-2 minutes for 88 MB upload

### Option 2: Google Drive (If slow internet)

1. Upload CSV to your Google Drive

2. In Colab:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   
   import pandas as pd
   df = pd.read_csv('/content/drive/MyDrive/path/to/your/file.csv')
   ```

3. Change `path/to/your/file.csv` to actual path

---

## 📊 File Size Summary

| Category | File Count | Total Size | Upload to Colab? |
|----------|------------|------------|------------------|
| **Main CSV** | 1 | 88 MB | ✅ **YES** |
| Raw CSVs | 12 | ~2 GB | ❌ No |
| Videos | 1,000 | ~6 GB | ❌ No |
| Images | 1,522 | ~50 MB | ❌ No |
| Version 2 | 5 | ~200 MB | ⚠️ Optional |
| **TOTAL** | **1,540** | **~8.3 GB** | **Upload 0.088 GB only!** |

---

## ✅ Verification Checklist

Before uploading to Colab, verify you have the correct file:

- [ ] Filename contains: `all_segment_paired_car_following_trajectory`
- [ ] Filename contains: `(position-based, speed-based, processed).csv`
- [ ] File size is approximately 88-90 MB
- [ ] File location includes: `Selected Car Following (CF) pairs and their trajectories`
- [ ] File is CSV format (not .avi or .png)

If all checked, you have the right file! ✅

---

## 🎯 Bottom Line

**Upload 88 MB, NOT 5 GB!**

| What | Size | Needed? |
|------|------|---------|
| CSV with trajectory data | 88 MB | ✅ Upload this! |
| Everything else (videos, images, raw CSVs) | ~8 GB | ❌ Skip |

**Total bandwidth saved**: 8 GB  
**Total time saved**: ~1-2 hours of uploading!

---

## 🚀 Next Step

After uploading the CSV to Colab, proceed to:
**`03_Complete_Training_Guide.md`** for step-by-step training instructions!
