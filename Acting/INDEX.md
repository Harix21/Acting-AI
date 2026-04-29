# Project Index & Overview

## 🎭 Acting AI Face Expression Detector

A complete, production-ready facial expression recognition system for analyzing acting performances and emotions.

---

## 📁 Project Structure

```
Acting/
├── main.py                          # Main entry point (interactive + CLI)
├── setup.py                         # Automated setup script
├── face_expression_detector.py      # Core detection engine
├── emotion_model_builder.py         # Model training utilities
├── expression_analyzer.py           # Analytics and visualization
├── config_manager.py                # Configuration management
├── advanced_examples.py             # Advanced usage examples
├── config.json                      # Configuration settings
├── requirements.txt                 # Python dependencies
├── README.md                        # Comprehensive documentation
├── QUICK_START.md                   # Quick start guide
└── INDEX.md                         # This file
```

---

## 🚀 Quick Start

### Option 1: Automated Setup (Recommended)
```bash
python setup.py
```
This will:
- Check Python version
- Verify project structure
- Install dependencies
- Test webcam access

### Option 2: Manual Setup
```bash
pip install -r requirements.txt
python main.py
```

### Option 3: Direct Usage
```bash
python main.py --mode webcam
```

---

## 📚 File Descriptions

### Core Files

#### **main.py** - Entry Point
- Interactive menu system
- Command-line argument parsing
- Demo modes for beginners
- Direct integration with detector

**Usage:**
```bash
python main.py                    # Interactive mode
python main.py --mode webcam      # Webcam detection
python main.py --mode video --input video.mp4 --output result.mp4
```

#### **face_expression_detector.py** - Detection Engine
Main class: `FaceExpressionDetector`

**Key Features:**
- Real-time face detection (MediaPipe)
- Expression classification (7 emotions)
- Video/image processing
- Color-coded visualization

**Key Methods:**
- `detect_expressions(image)` - Detect faces and expressions
- `process_video(video_path, output_path, show_display)` - Process video
- `process_image(image_path, output_path, show_display)` - Process image
- `predict_expression(face_roi)` - Classify single face

**Example:**
```python
from face_expression_detector import FaceExpressionDetector

detector = FaceExpressionDetector()
results, annotated = detector.detect_expressions(frame)
```

#### **emotion_model_builder.py** - Model Training
Main function: `train_emotion_model()`

**Features:**
- CNN architecture for emotion recognition
- Data augmentation support
- Model serialization (H5 + JSON)
- Training utilities

**Example:**
```python
from emotion_model_builder import train_emotion_model

model, history = train_emotion_model(
    train_dir='data/train',
    val_dir='data/val',
    epochs=50
)
```

#### **expression_analyzer.py** - Analytics
Main class: `ExpressionAnalyzer`

**Features:**
- Expression tracking over time
- Statistics generation
- Timeline visualization
- Performance metrics
- Data export (JSON, CSV)

**Key Methods:**
- `record_frame(expressions, confidences)` - Record frame data
- `get_statistics()` - Get aggregate statistics
- `save_report(output_path)` - Export JSON report
- `plot_expression_timeline()` - Generate visualization

**Example:**
```python
from expression_analyzer import ExpressionAnalyzer

analyzer = ExpressionAnalyzer()
analyzer.record_frame(['Happy'], [0.95])
analyzer.save_report('report.json')
analyzer.plot_expression_timeline('chart.png')
```

#### **config_manager.py** - Configuration
Classes: `ConfigManager`, `PerformanceMonitor`

**Features:**
- JSON-based configuration
- Performance monitoring
- Real-time metrics
- Configuration backup

**Example:**
```python
from config_manager import ConfigManager, PerformanceMonitor

config = ConfigManager()
config.set('detector_settings.min_detection_confidence', 0.7)
config.save()

monitor = PerformanceMonitor()
monitor.add_frame_time(processing_time, detection_time, face_count)
monitor.print_report()
```

#### **advanced_examples.py** - Advanced Workflows
7 complete examples:

1. **Performance Monitoring** - Real-time FPS and metrics
2. **Expression Tracking** - Track emotions over time
3. **Multi-face Comparison** - Compare multiple faces
4. **Expression Transitions** - Detect emotion changes
5. **Emotion Intensity** - Analyze emotion strength
6. **Custom Configuration** - Use custom settings
7. **Batch Processing** - Process multiple videos

**Usage:**
```bash
python advanced_examples.py
```

#### **setup.py** - Automated Setup
Class: `SetupManager`

**Verification Steps:**
- Python version check
- Project structure validation
- Dependency installation
- Module verification
- Webcam access test

**Usage:**
```bash
python setup.py
```

### Configuration Files

#### **config.json** - Settings
Configuration categories:
- `detector_settings` - Face detection parameters
- `processing_settings` - Video processing options
- `display_settings` - Visualization options
- `output_settings` - Output file formats

#### **requirements.txt** - Dependencies
Essential packages:
- opencv-python (computer vision)
- mediapipe (face detection)
- tensorflow/keras (deep learning)
- numpy/scipy (numerical computing)

### Documentation

#### **README.md** - Complete Guide
- Installation instructions
- API reference
- Code examples
- Troubleshooting guide
- Performance optimization tips

#### **QUICK_START.md** - 5-Minute Setup
- Quick installation
- Basic usage
- Command reference
- Common use cases
- Optimization tips

---

## 🎯 Expression Labels & Colors

| Expression | Color | RGB |
|-----------|-------|-----|
| Angry | Red | (0, 0, 255) |
| Disgusted | Green | (0, 255, 0) |
| Fearful | Magenta | (255, 0, 255) |
| Happy | Yellow | (0, 255, 255) |
| Neutral | Gray | (128, 128, 128) |
| Sad | Blue | (255, 0, 0) |
| Surprised | Orange | (0, 128, 255) |

---

## 💻 Command Reference

### Interactive Mode
```bash
python main.py
# Select from menu:
# 1. Real-time webcam
# 2. Process image
# 3. Process video
# 4. Create model
```

### Webcam Detection
```bash
python main.py --mode webcam
python main.py --mode webcam --no-display        # Headless
python main.py --mode webcam --model custom.h5   # Custom model
```

### Video Processing
```bash
python main.py --mode video --input video.mp4 --output result.mp4
python main.py --mode video --input video.mp4 --no-display
```

### Image Processing
```bash
python main.py --mode image --input photo.jpg --output result.jpg
```

### Setup
```bash
python setup.py                  # Full setup
python setup.py --skip-deps      # Skip dependency installation
```

### Advanced Examples
```bash
python advanced_examples.py      # Interactive menu
```

---

## 🔧 Common Tasks

### Task 1: Test Your Installation
```bash
python setup.py
```

### Task 2: Try with Webcam
```bash
python main.py --mode webcam
```

### Task 3: Analyze a Video
```bash
python main.py --mode video --input recording.mp4 --output analyzed.mp4
```

### Task 4: Train Custom Model
```python
from emotion_model_builder import train_emotion_model

train_emotion_model(
    train_dir='data/train',
    val_dir='data/val',
    epochs=50,
    model_path='my_model.h5'
)
```

### Task 5: Generate Performance Report
```python
from face_expression_detector import FaceExpressionDetector
from expression_analyzer import ExpressionAnalyzer

detector = FaceExpressionDetector()
analyzer = ExpressionAnalyzer()

# ... process video/images ...

analyzer.save_report('report.json')
analyzer.plot_expression_timeline('timeline.png')
```

---

## 🐛 Troubleshooting Quick Links

| Issue | Solution |
|-------|----------|
| Webcam not found | Check device manager, try restarting |
| Module not found | Run `pip install -r requirements.txt` |
| Low accuracy | Improve lighting, use custom model |
| Slow performance | Use frame skipping, reduce resolution |
| Model errors | Ensure 48x48 grayscale input images |

See **README.md** for detailed troubleshooting.

---

## 📊 Performance Metrics

The detector tracks:
- **FPS** - Frames per second
- **Detection Time** - Time to detect faces
- **Processing Time** - Total frame processing time
- **Confidence Scores** - Expression prediction confidence
- **Face Count** - Faces detected per frame

---

## 🎓 Learning Resources

### Beginner Path
1. Run setup.py
2. Read QUICK_START.md
3. Try webcam detection
4. Process a video

### Intermediate Path
1. Read advanced_examples.py
2. Use config_manager.py
3. Generate analytics reports
4. Customize configuration

### Advanced Path
1. Study face_expression_detector.py
2. Train custom emotion model
3. Implement custom workflows
4. Contribute improvements

---

## 📋 Supported Formats

### Input
- **Video:** MP4, AVI, MOV, MKV
- **Image:** JPG, PNG, BMP, GIF
- **Webcam:** Default device (index 0)

### Output
- **Video:** MP4 (H.264/H.265)
- **Image:** JPG, PNG
- **Reports:** JSON, CSV
- **Visualizations:** PNG

---

## 🚨 Known Limitations

1. **Face Detection:**
   - Works best with frontal faces
   - Requires minimum 20x20 pixel face
   - May struggle with extreme angles

2. **Expression Recognition:**
   - 7-emotion classification only
   - Depends on training data quality
   - Confidence varies by lighting

3. **Performance:**
   - CPU processing is slower than GPU
   - Large videos require more RAM
   - Real-time requires good hardware

---

## ✨ Features Overview

### Detection
- ✅ Real-time face detection
- ✅ Multiple face support
- ✅ Bounding box visualization
- ✅ Confidence scores

### Analysis
- ✅ Expression classification
- ✅ Emotion tracking
- ✅ Statistics generation
- ✅ Timeline visualization

### Processing
- ✅ Webcam streaming
- ✅ Video file processing
- ✅ Image analysis
- ✅ Batch processing

### Customization
- ✅ Custom models
- ✅ Configuration management
- ✅ Performance monitoring
- ✅ Advanced analytics

---

## 📞 Support

For issues or questions:

1. **Check Documentation:**
   - README.md - Comprehensive guide
   - QUICK_START.md - Quick setup
   - Code comments - Implementation details

2. **Review Examples:**
   - main.py - Basic usage
   - advanced_examples.py - Complex scenarios

3. **Troubleshooting:**
   - See README.md Troubleshooting section
   - Check GitHub issues
   - Review configuration

---

## 📄 License

Open source - Available for educational and commercial use.

---

## 🎬 Getting Started

**Recommended first steps:**

```bash
# 1. Run automated setup
python setup.py

# 2. Test with webcam
python main.py --mode webcam

# 3. Process a video
python main.py --mode video --input your_video.mp4 --output result.mp4

# 4. Explore advanced features
python advanced_examples.py
```

---

**Version:** 1.0  
**Last Updated:** April 2024  
**Status:** Production Ready ✓

---

For detailed information, see:
- [README.md](README.md) - Full documentation
- [QUICK_START.md](QUICK_START.md) - 5-minute guide
- [Advanced Examples](advanced_examples.py) - Complex use cases
