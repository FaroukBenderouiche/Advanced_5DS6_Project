# 📂 Results Folder Structure - Complete Guide

**Last Updated:** October 22, 2026

---

## 🎯 What is the Results Folder?

The `results/` folder is where ALL analysis outputs are automatically saved:
- ✅ Annotated videos (`*_coach.mp4`)
- ✅ Analysis reports (`*_coach.json`)
- ✅ Cached keypoints (`*.kp_yolo11m-pose.npz`)

This keeps your project clean and organized!

---

## 📁 File Types Explained

### 1. **Annotated Videos** (`*_coach.mp4`)

**What it is:**
- Your original video with AI analysis overlays
- Shows skeleton tracking in real-time
- Displays form score, rep counter, and live metrics
- Has feedback messages at the bottom

**Size:** Large (10-70 MB depending on video length)

**Example:** `squat_1human_coach.mp4`

**Use it to:**
- Watch yourself with AI feedback
- Share with coaches or trainers
- Create presentation materials
- Post on social media (with AI insights!)

---

### 2. **Analysis Reports** (`*_coach.json`)

**What it is:**
- Detailed numerical results in JSON format
- Contains all metrics, scores, and feedback

**Size:** Small (1-3 KB)

**Example:** `squat_1human_coach.json`

**Contains:**
```json
{
  "exercise": "squat",
  "view": "side",
  "score": 78.5,
  "p_good": 0.842,
  "rom_score": 0.906,
  "n_reps": 8,
  "feedback": [
    "Range of motion shorter than good reps",
    "Control the tempo"
  ],
  "reps": [
    {"rep": 1, "rom_deg": 112.3, "seconds": 1.8},
    {"rep": 2, "rom_deg": 108.5, "seconds": 1.9},
    ...
  ],
  "pose_quality": {
    "near_side": "R",
    "near_side_confidence": 0.94,
    "both_sides_visible": true
  }
}
```

**Use it to:**
- Track progress over time
- Compare multiple sessions
- Feed into data analysis tools
- Generate reports or charts

---

### 3. **Cached Keypoints** (`*.kp_yolo11m-pose.npz`)

**What it is:**
- Raw pose detection data
- Contains 17 body keypoints per frame (x, y, confidence)
- Binary compressed format (.npz)

**Size:** Medium (40-75 KB)

**Example:** `squat_1human.kp_yolo11m-pose.npz`

**Purpose:**
- **Speed up re-analysis** - No need to run YOLO again!
- First run: 30s-2min (slow - running AI pose detection)
- Subsequent runs: Instant! (loads cached data)

**Can I delete it?**
- ✅ Yes! Safe to delete to save space
- ⚠️ Next run will be slower (regenerates cache)

---

## 🚀 How to Run the Project

### **Method 1: Complete Pipeline (Auto-detect Exercise)**

```powershell
python main.py videos/squat_1human.mp4 --view side
```

**Output:**
```
results/
├── squat_1human_coach.mp4       # Annotated video
├── squat_1human_coach.json      # Analysis report
└── squat_1human.kp_yolo11m-pose.npz  # Cache
```

---

### **Method 2: Direct Analysis (Specify Exercise)**

```powershell
python coach.py videos/squat_1human.mp4 --exercise squat --view side
```

**Output:** Same files in `results/` folder

---

### **Method 3: Live Dashboard (Watch with Real-time Graphs)**

```powershell
python live_dashboard.py videos/squat_1human.mp4 --exercise squat --view side
```

**What happens:**
1. Analyzes the video (if not cached)
2. Opens interactive window with:
   - Left: Video playback with skeleton
   - Right: Live metrics, graphs, feedback
3. Click Play button to watch!

**Output:** Cache saved in `results/`, but no video/JSON (dashboard is for viewing only)

---

## 📊 Folder Structure

### Before (Messy):
```
D:\Datascience_Project_Esprit\
├── squat_1human.mp4
├── squat_1human_coach.mp4         ❌ Cluttered
├── squat_1human_coach.json        ❌ Mixed with code
├── squat_1human.kp_yolo11m-pose.npz  ❌ Hard to find
├── pushup_side.mp4
├── pushup_side_coach.mp4          ❌ Everywhere!
└── ... (50+ files mixed together)
```

### After (Clean):
```
D:\Datascience_Project_Esprit\
├── videos/                     # ✅ Input videos here
│   ├── squat_1human.mp4
│   └── pushup_side.mp4
├── results/                    # ✅ All outputs here
│   ├── squat_1human_coach.mp4
│   ├── squat_1human_coach.json
│   ├── squat_1human.kp_yolo11m-pose.npz
│   ├── pushup_side_coach.mp4
│   ├── pushup_side_coach.json
│   └── pushup_side.kp_yolo11m-pose.npz
├── main.py                     # ✅ Code files clean
├── coach.py
└── live_dashboard.py
```

---

## 🎬 Complete Workflow Example

### Step 1: Organize Videos (Optional but Recommended)
```powershell
# Create videos folder
New-Item -ItemType Directory -Path "D:\Datascience_Project_Esprit\videos" -Force

# Move videos there
Move-Item *.mp4 videos/
```

### Step 2: Run Analysis
```powershell
# Analyze squat
python main.py videos/squat_1human.mp4 --view side

# Analyze push-up
python coach.py videos/pushup_side.mp4 --exercise push_up --view side

# Analyze bicep curl
python coach.py videos/bicepcurl_front.mp4 --exercise bicep_curl --view front
```

### Step 3: Check Results
```powershell
# List all results
Get-ChildItem results/

# Open annotated video
start results/squat_1human_coach.mp4

# View JSON report
notepad results/squat_1human_coach.json
```

### Step 4: Watch with Dashboard (Optional)
```powershell
python live_dashboard.py videos/squat_1human.mp4 --exercise squat --view side
```

---

## 📈 Tracking Progress Over Time

### Rename Results by Date
```powershell
# First session (baseline)
Rename-Item results/squat_1human_coach.json squat_baseline_2026-10-22.json
Rename-Item results/squat_1human_coach.mp4 squat_baseline_2026-10-22.mp4

# After 1 week of practice
python coach.py videos/squat_1human.mp4 --exercise squat --view side
Rename-Item results/squat_1human_coach.json squat_week1_2026-10-29.json
```

### Compare Scores
```powershell
# View baseline score
Get-Content results/squat_baseline_2026-10-22.json | Select-String "score"

# View current score
Get-Content results/squat_week1_2026-10-29.json | Select-String "score"
```

---

## 🧹 Cleaning Up

### Delete Cache Files (Save Space)
```powershell
# Delete all cache files
Remove-Item results/*.npz

# Next run will regenerate them (slower first time)
```

### Delete Old Videos (Keep JSON)
```powershell
# Keep JSON reports, delete videos
Remove-Item results/*_coach.mp4

# JSON files are small and useful for tracking!
```

### Start Fresh
```powershell
# Delete everything in results
Remove-Item results/* -Force
```

---

## 🔍 Understanding the JSON Report

### Key Metrics:

| Field | Meaning | Good Value |
|-------|---------|------------|
| `score` | Overall form quality (0-100) | 70+ |
| `p_good` | Probability of good form (0-1) | 0.7+ |
| `rom_score` | Range of motion quality (0-1) | 0.8+ |
| `n_reps` | Number of reps detected | Actual reps done |
| `feedback` | Top 3-5 form issues | Fewer = better |

### Per-Rep Metrics:

| Field | Meaning |
|-------|---------|
| `rep` | Rep number |
| `rom_deg` | Range of motion in degrees |
| `min_deg` | Minimum angle (deepest point) |
| `max_deg` | Maximum angle (starting position) |
| `seconds` | Rep duration |

**Good reps:**
- Consistent ROM (±10°)
- Consistent duration (±0.5s)
- Hit target angles

---

## 💡 Pro Tips

### Tip 1: Use Descriptive Filenames
```powershell
# Bad
squat.mp4

# Good
squat_week1_heavy.mp4
squat_week2_form_focus.mp4
bicep_curl_left_arm_injury.mp4
```

### Tip 2: Keep JSON, Delete Videos
- JSON files: 1 KB (tiny!)
- Videos: 10-70 MB (huge!)
- Keep JSON for historical tracking

### Tip 3: Cache is Your Friend
- First analysis: Slow (30s-2min)
- Cached analysis: Instant!
- Only delete cache when changing YOLO models

### Tip 4: Multiple Views
```powershell
# Record same exercise from different angles
python coach.py squat_front.mp4 --exercise squat --view front
python coach.py squat_side.mp4 --exercise squat --view side

# Compare feedback from both views!
```

---

## 🎯 Quick Reference Commands

### Analyze Video
```powershell
python main.py VIDEO.mp4 --view side
```

### Watch with Dashboard
```powershell
python live_dashboard.py VIDEO.mp4 --exercise EXERCISE --view VIEW
```

### List Results
```powershell
Get-ChildItem results/
```

### Check Score
```powershell
Get-Content results/video_coach.json | Select-String "score"
```

### Delete Cache
```powershell
Remove-Item results/*.npz
```

---

## 📞 Need Help?

### File not found?
- Check if file is in `results/` folder
- Use full path: `python main.py D:\path\to\video.mp4`

### Cache using old analysis?
```powershell
# Delete cache and re-run
Remove-Item results/VIDEO.kp_*.npz
python coach.py VIDEO.mp4 --exercise EXERCISE --view VIEW
```

### Want to see all metrics?
```powershell
# Pretty-print JSON
Get-Content results/video_coach.json | ConvertFrom-Json | ConvertTo-Json -Depth 10
```

---

## 🎉 Summary

**From now on:**
1. ✅ All outputs go to `results/` automatically
2. ✅ Project folder stays clean
3. ✅ Easy to find analysis results
4. ✅ Cache speeds up re-analysis
5. ✅ Simple to track progress over time

**Just run:**
```powershell
python main.py videos/your_video.mp4 --view side
```

**Check results:**
```powershell
start results/your_video_coach.mp4
```

**Done!** 🎊

---

**Happy Training!** 💪📊
