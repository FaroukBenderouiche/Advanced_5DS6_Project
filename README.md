# Gym Form Analysis AI

An AI-powered gym form analyzer that uses YOLO pose estimation to detect exercises and provide real-time feedback on form quality.

## Features

- **Exercise Classification**: Automatically detects which exercise is being performed (squat, push-up, bicep curl, etc.)
- **Form Analysis**: Evaluates form quality and provides detailed feedback
- **Rep Counting**: Automatically counts repetitions
- **Video Annotation**: Generates annotated videos with skeleton overlay and live feedback
- **Detailed Reports**: Exports JSON reports with metrics and suggestions

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this repository

2. Install required packages:

```bash
pip install -r requirements.txt
```

The following packages will be installed:
- ultralytics (YOLO pose estimation)
- opencv-python (video processing)
- numpy (numerical computations)
- scipy (signal processing)
- pandas (data handling)
- joblib (model loading)
- scikit-learn (machine learning)

## Usage

### Option 1: Complete Pipeline (Automatic Exercise Detection)

Use `main.py` to automatically detect the exercise and analyze form:

```bash
python main.py <video_file> --view <front|side|diagonal>
```

**Examples:**

```bash
# Analyze a squat video from side view
python main.py squat_1human.mp4 --view side

# Analyze a push-up video from side view
python main.py pushup_side.mp4 --view side

# Analyze with live preview window
python main.py bicep_curl_diagonal.mp4 --view diagonal --show
```

**Optional Arguments:**
- `--show`: Display the annotated video in real-time
- `--model`: Path to exercise classifier model (default: `models/exercise_classifier.joblib`)
- `--coach-artifacts`: Path to form model (default: `artifacts/form_model.joblib`)
- `--yolo-weights`: YOLO weights file (default: `yolo11m-pose.pt`)
- `--min-conf`: Minimum confidence for classification (default: 0.5)

### Option 2: Direct Form Analysis (Manual Exercise Specification)

Use `coach.py` when you know the exercise being performed:

```bash
python coach.py <video_file> --exercise <exercise_name> --view <front|side|diagonal>
```

**Examples:**

```bash
# Analyze a squat video
python coach.py squat_1human.mp4 --exercise squat --view side

# Analyze a bicep curl with live preview
python coach.py bicepcurl_front.mp4 --exercise bicep_curl --view front --show

# Analyze a push-up
python coach.py pushup_side.mp4 --exercise push_up --view side
```

**Supported Exercises:**
- abs
- back
- bicep_curl
- push_up
- shoulder
- squat
- tricep

**Optional Arguments:**
- `--show`: Display the annotated video in real-time
- `--artifacts`: Path to form model (default: `artifacts/form_model.joblib`)
- `--weights`: YOLO weights file (default: `yolo11m-pose.pt`)
- `--out`: Custom output video path (default: `<video>_coach.mp4`)
- `--no-cache`: Recompute keypoints even if cache exists

## Output Files

Both scripts generate:

1. **Annotated Video** (`<video>_coach.mp4`):
   - Skeleton overlay showing pose
   - Live rep counter
   - Form score (0-100)
   - Real-time feedback messages

2. **JSON Report** (`<video>_coach.json`):
   - Overall form score
   - Rep-by-rep analysis (ROM, duration)
   - Detailed feedback messages
   - Pose quality metrics

## Example Workflow

```bash
# Quick analysis with automatic exercise detection
python main.py my_workout.mp4 --view side

# Or specify the exercise directly for faster processing
python coach.py my_workout.mp4 --exercise squat --view side --show
```

## Camera Views

- **side**: Camera positioned perpendicular to the body (best for squats, push-ups)
- **front**: Camera facing the person directly (good for bicep curls, shoulder press)
- **diagonal**: Camera at an angle (alternative view)
- **unknown**: Use when view is unclear

## Troubleshooting

### "Too few frames with a detected person"
- Ensure the person is clearly visible in the video
- Check that lighting is adequate
- Try using a different YOLO model (e.g., `yolo11s-pose.pt`)

### "Unknown exercise"
- Verify the exercise name matches the supported list
- Use `main.py` for automatic detection instead

### scikit-learn version mismatch
- Install the specific version mentioned in the error message:
  ```bash
  pip install scikit-learn==1.7.2
  ```

## Requirements

- Python 3.8+
- CUDA-capable GPU (optional, for faster processing)
- YOLO pose weights file (`yolo11m-pose.pt` or similar)
- Trained model files in `artifacts/` and `models/` directories

## Project Structure

```
├── main.py                  # Complete pipeline with auto-detection
├── coach.py                 # Direct form analysis
├── exercise_classifier.py   # Exercise classification module
├── requirements.txt         # Python dependencies
├── artifacts/              # Trained form models
├── models/                 # Exercise classifier models
└── *.mp4                   # Video files
```

## License

This project is for educational and research purposes.
