# Acting AI Face Expression Detector

A real-time facial expression recognition system designed for analyzing acting performances and facial emotions.

## Features

✅ **Real-time Face Detection** - Detects faces using MediaPipe  
✅ **Expression Recognition** - Identifies 7 different facial expressions  
✅ **Webcam Support** - Live detection from webcam feed  
✅ **Video Processing** - Process video files and save annotated output  
✅ **Image Processing** - Analyze single images  
✅ **Performance Analytics** - Track and visualize expression data over time  
✅ **Model Training** - Train custom emotion recognition models  

## Supported Expressions

- 😠 **Angry** - Red
- 🤢 **Disgusted** - Green
- 😨 **Fearful** - Magenta
- 😊 **Happy** - Yellow
- 😐 **Neutral** - Gray
- 😢 **Sad** - Blue
- 😲 **Surprised** - Orange

## Installation

### Prerequisites
- Python 3.8 or higher
- Webcam (for real-time detection)
- 2GB RAM minimum

### Setup

1. **Clone or download the project**
```bash
cd Acting
```

2. **Create a virtual environment (recommended)**
```bash
python -m venv venv
source venv/Scripts/activate  # On Windows
# or
source venv/bin/activate  # On macOS/Linux
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Interactive Mode (Recommended for beginners)
```bash
python main.py
```
Then select from the menu:
1. Real-time webcam detection
2. Process image file
3. Process video file
4. Create emotion model

### Option 2: Command Line Mode

**Real-time webcam detection:**
```bash
python main.py --mode webcam
```

**Process video file:**
```bash
python main.py --mode video --input path/to/video.mp4 --output output.mp4
```

**Process image:**
```bash
python main.py --mode image --input path/to/image.jpg --output output.jpg
```

**With pre-trained model:**
```bash
python main.py --mode webcam --model emotion_model.h5
```

**Disable display (headless mode):**
```bash
python main.py --mode video --input video.mp4 --no-display --output output.mp4
```

### Option 3: Python Script

```python
from face_expression_detector import FaceExpressionDetector

# Initialize detector
detector = FaceExpressionDetector()

# Real-time webcam
detector.process_video(video_path=0)

# Or process image
results = detector.process_image('photo.jpg', output_path='output.jpg')
```

## Code Examples

### Example 1: Simple Webcam Detection
```python
from face_expression_detector import FaceExpressionDetector

detector = FaceExpressionDetector()
detector.process_video(video_path=0, show_display=True)
```

### Example 2: Process Image with Custom Model
```python
from face_expression_detector import FaceExpressionDetector

detector = FaceExpressionDetector(model_path='my_emotion_model.h5')
results = detector.process_image('acting_scene.jpg')

# Access results
for i, (expr, conf) in enumerate(zip(results['expressions'], results['confidence'])):
    print(f"Face {i}: {expr} ({conf:.2f})")
```

### Example 3: Video Processing with Analytics
```python
from face_expression_detector import FaceExpressionDetector
from expression_analyzer import ExpressionAnalyzer

detector = FaceExpressionDetector()
analyzer = ExpressionAnalyzer()

# Process video
cap = cv2.VideoCapture('acting_performance.mp4')
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    results, _ = detector.detect_expressions(frame)
    analyzer.record_frame(results['expressions'], results['confidence'])
    frame_count += 1

cap.release()

# Generate report
analyzer.save_report('performance_report.json')
analyzer.plot_expression_timeline('timeline.png')
```

### Example 4: Train Custom Model
```python
from emotion_model_builder import train_emotion_model

# Requires directory structure:
# data/
#   train/
#     angry/
#     happy/
#     sad/
#     ...
#   val/
#     angry/
#     ...

model, history = train_emotion_model(
    train_dir='data/train',
    val_dir='data/val',
    epochs=50,
    model_path='custom_emotion_model.h5'
)
```

## Project Structure

```
Acting/
├── main.py                          # Main entry point
├── face_expression_detector.py      # Core detection module
├── emotion_model_builder.py         # Model training utilities
├── expression_analyzer.py           # Analytics and visualization
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

## API Reference

### FaceExpressionDetector

**Constructor:**
```python
detector = FaceExpressionDetector(model_path=None)
```

**Methods:**

#### `detect_expressions(image)`
Detect faces and expressions in a single image.
- **Args:** `image` (BGR format image)
- **Returns:** `(results_dict, annotated_image)`

#### `process_video(video_path, output_path, show_display)`
Process video file or webcam stream.
- **Args:**
  - `video_path`: File path or 0 for webcam
  - `output_path`: Optional output video file path
  - `show_display`: Whether to show live display
  
#### `process_image(image_path, output_path, show_display)`
Process a single image file.
- **Args:**
  - `image_path`: Path to image file
  - `output_path`: Optional output image path
  - `show_display`: Whether to display result

### ExpressionAnalyzer

**Methods:**

#### `record_frame(expressions, confidences, timestamp)`
Record expression data for analysis.

#### `get_statistics()`
Get expression statistics.

#### `get_dominant_expression()`
Get most frequently detected expression.

#### `save_report(output_path)`
Export analysis report as JSON.

#### `plot_expression_timeline(output_path)`
Visualize expressions over time.

## Performance Optimization

**For better real-time performance:**
1. Use lower resolution video
2. Reduce processing frame rate
3. Run on GPU (if available)
4. Use a lightweight model

**Example:**
```python
# Process every 2nd frame for speed
if frame_count % 2 == 0:
    results, annotated = detector.detect_expressions(frame)
```

## Training Your Own Model

### Requirements:
- Dataset of labeled facial expression images
- Recommended: 1000+ images per expression
- Image size: 48x48 pixels (grayscale)

### Dataset Structure:
```
data/
├── train/
│   ├── angry/
│   ├── happy/
│   ├── sad/
│   ├── neutral/
│   ├── surprised/
│   ├── fearful/
│   └── disgusted/
└── val/
    ├── angry/
    └── ...
```

### Training:
```python
from emotion_model_builder import train_emotion_model

model, history = train_emotion_model(
    train_dir='data/train',
    val_dir='data/val',
    epochs=50,
    model_path='emotion_model.h5'
)
```

## Troubleshooting

### "Cannot open video source"
- Check if webcam is connected
- Verify video file path exists
- Try closing other applications using the webcam

### "ModuleNotFoundError"
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version (3.8+)

### "No faces detected"
- Ensure good lighting
- Face should be clearly visible
- Try different distance from camera

### Low confidence scores
- Train a custom model with your dataset
- Improve lighting conditions
- Ensure face is frontal

## Performance Tips

1. **Lighting:** Good, even lighting improves accuracy
2. **Distance:** Keep face 30-60cm from camera
3. **Angle:** Face should be relatively frontal
4. **Background:** Simple background works better
5. **Resolution:** Higher resolution = better accuracy but slower

## Keyboard Controls

When running in display mode:
- **Q** - Quit application
- **S** - Save current frame
- **P** - Pause/Resume

## Output Format

### Detection Results
```python
{
    'faces': [face_roi_1, face_roi_2, ...],
    'expressions': ['Happy', 'Sad', ...],
    'confidence': [0.95, 0.87, ...],
    'face_locations': [(x1, y1, x2, y2), ...]
}
```

### Statistics Report
```json
{
    "timestamp": "2024-04-29T10:30:00",
    "statistics": {
        "total_frames": 150,
        "duration_seconds": 5.0,
        "expression_counts": {
            "happy": 45,
            "neutral": 60,
            "sad": 30,
            ...
        }
    },
    "dominant_expression": ["Happy", 45]
}
```

## License

This project is open source and available for educational and commercial use.

## Contributing

Feel free to submit issues, fork the repository, and create pull requests.

## Support

For issues or questions:
1. Check the Troubleshooting section
2. Review code comments and docstrings
3. Experiment with different parameters

## Version History

- **v1.0** (April 2024) - Initial release
  - Real-time face detection
  - Expression recognition
  - Video/image processing
  - Analytics and visualization

## References

- [MediaPipe Face Detection](https://google.github.io/mediapipe/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [TensorFlow/Keras](https://www.tensorflow.org/)

---

**Ready to analyze acting performances!** 🎬🎭

For detailed usage, run: `python main.py` and select from the menu.
