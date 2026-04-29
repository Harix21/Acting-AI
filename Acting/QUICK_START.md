# Quick Start Guide

## 5-Minute Setup

### Step 1: Install Python (if not already installed)
- Download from [python.org](https://www.python.org/)
- Ensure Python 3.8+ is installed
- Add Python to PATH

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```
This installs:
- OpenCV (computer vision)
- MediaPipe (face detection)
- TensorFlow (deep learning)
- NumPy, SciPy (scientific computing)

### Step 3: Run the Application
```bash
python main.py
```

### Step 4: Select Mode
Choose from the interactive menu:
1. **Real-time Webcam** - Detect expressions from your webcam
2. **Image Processing** - Analyze a photo
3. **Video Processing** - Analyze a video file
4. **Model Creation** - Train a custom model

---

## First Run Examples

### Example 1: Test with Webcam (Recommended)
```bash
python main.py
# Select option 1: Real-time webcam detection
# Press 'q' to exit
```

### Example 2: Analyze an Image
```bash
python main.py --mode image --input my_photo.jpg --output result.jpg
```

### Example 3: Process Video
```bash
python main.py --mode video --input video.mp4 --output result.mp4
```

---

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 2GB | 8GB |
| GPU | Not required | NVIDIA (CUDA) |
| Webcam | Optional | Recommended |
| Python | 3.8 | 3.9+ |
| OS | Windows/Mac/Linux | Windows 10+ |

---

## Typical Workflow for Actors

### Recording Acting Performance
1. **Setup:**
   - Position camera at face level
   - Ensure good lighting
   - Keep background simple

2. **Recording:**
   ```bash
   python main.py --mode webcam
   ```

3. **Analysis:**
   - View real-time expression detection
   - Check confidence scores
   - Identify emotional peaks

4. **Export:**
   - Save output video with annotations
   - Generate performance report
   - Analyze trends

### Analyzing Recorded Video
```bash
python main.py --mode video --input performance.mp4 --output analyzed.mp4
```

---

## Command Quick Reference

| Task | Command |
|------|---------|
| Webcam test | `python main.py` |
| Live webcam | `python main.py --mode webcam` |
| Analyze photo | `python main.py --mode image --input photo.jpg` |
| Analyze video | `python main.py --mode video --input video.mp4` |
| Save results | `--output result.mp4` |
| Use custom model | `--model model.h5` |
| Headless mode | `--no-display` |

---

## Understanding the Output

### Color Codes
The bounding boxes are color-coded by emotion:
- 🔴 **Red** = Angry
- 🟢 **Green** = Disgusted
- 🟣 **Magenta** = Fearful
- 🟡 **Yellow** = Happy
- ⚫ **Gray** = Neutral
- 🔵 **Blue** = Sad
- 🟠 **Orange** = Surprised

### Confidence Scores
Displayed as `Expression (0.00-1.00)`
- 0.90+ = Very confident
- 0.70-0.89 = Confident
- 0.50-0.69 = Moderate confidence
- Below 0.50 = Low confidence

---

## Optimization Tips

### For Speed (Real-time):
```bash
python main.py --mode webcam --no-display
```

### For Accuracy (Batch Analysis):
```bash
python main.py --mode video --input video.mp4 --output result.mp4
```

### GPU Support (if available):
TensorFlow will automatically use GPU if:
- NVIDIA GPU is present
- CUDA toolkit is installed
- cuDNN is installed

---

## Troubleshooting

### Issue: "Webcam not found"
**Solution:** 
- Check device manager for camera
- Try `python -m pip install opencv-python-headless --upgrade`

### Issue: "Module not found"
**Solution:**
```bash
pip install --upgrade -r requirements.txt
```

### Issue: "Low detection accuracy"
**Solution:**
- Improve lighting
- Keep face 30-60cm from camera
- Train custom model with your dataset

### Issue: "Slow performance"
**Solution:**
- Use `--no-display` flag
- Reduce frame rate (frame_skip in config.json)
- Use smaller video resolution

---

## Advanced Features

### 1. Analytics
```python
from expression_analyzer import ExpressionAnalyzer

analyzer = ExpressionAnalyzer()
# ... process frames ...
analyzer.save_report('report.json')
analyzer.plot_expression_timeline('chart.png')
```

### 2. Custom Model Training
```python
from emotion_model_builder import train_emotion_model

train_emotion_model(
    train_dir='data/train',
    val_dir='data/val',
    epochs=50,
    model_path='custom_model.h5'
)
```

### 3. Batch Processing
```python
from face_expression_detector import FaceExpressionDetector
import os

detector = FaceExpressionDetector()

for video in os.listdir('videos/'):
    detector.process_video(
        video_path=f'videos/{video}',
        output_path=f'results/{video}'
    )
```

---

## Common Use Cases

### 🎭 **Acting Performance Analysis**
```bash
python main.py --mode video --input scene.mp4 --output analyzed_scene.mp4
```

### 📸 **Photo Review**
```bash
python main.py --mode image --input headshot.jpg --output feedback.jpg
```

### 🎥 **Real-time Feedback**
```bash
python main.py --mode webcam
```

### 📊 **Performance Reports**
Export statistics and generate visualizations for review.

---

## Next Steps

1. ✅ Run the application successfully
2. ✅ Test with webcam
3. ✅ Process a video or image
4. ✅ Export results
5. ✅ Train custom model (optional)
6. ✅ Integrate into your workflow

---

## Support Resources

- **README.md** - Comprehensive documentation
- **config.json** - Configuration settings
- **Code comments** - Detailed function documentation
- **Example scripts** - Usage examples in docstrings

---

## Tips for Best Results

1. **Lighting:** Natural lighting is best
2. **Distance:** 30-60cm from camera
3. **Angle:** Face as frontal as possible
4. **Background:** Plain, non-distracting background
5. **Camera:** Higher resolution = better accuracy

---

**Ready to go!** 🚀

Start with: `python main.py`
