# 🎭 Acting AI - Face Expression Detector

**Super Simple Edition - One Click to Run!**

A lightweight, web-based facial expression detector. No complex setup needed!

## 🚀 Quick Start

### Windows
1. Double-click **`RUN.bat`**
2. Browser opens automatically → **Done!**

### Mac/Linux
```bash
python -m pip install flask opencv-python numpy pillow
python app.py
# Then open: http://localhost:5000
```

---

## ✨ Features

- 📸 **Upload Images** - Analyze photos
- 📹 **Webcam Support** - Real-time detection
- 😊 **5 Emotions** - Happy, Sad, Angry, Surprised, Neutral
- ⚡ **Instant Results** - Fast processing
- 🎨 **Beautiful UI** - Modern, clean interface

---

## 🎯 Detected Emotions

| Emotion | Icon | Color |
|---------|------|-------|
| Happy | 😊 | Yellow |
| Sad | 😢 | Blue |
| Angry | 😠 | Red |
| Surprised | 😲 | Orange |
| Neutral | 😐 | Gray |

---

## 📋 System Requirements

- Python 3.8+ ([Download](https://www.python.org/))
- Webcam (optional, for live detection)
- 2GB RAM
- Modern browser (Chrome, Firefox, Safari, Edge)

---

## 🎬 How to Use

### 1. **Upload Image**
   - Click "Upload Image" tab
   - Drag & drop or click to select a photo
   - Click "Analyze Image"
   - View results instantly!

### 2. **Use Webcam**
   - Click "Webcam" tab
   - Click "Capture & Analyze"
   - See live detection

### 3. **View Results**
   - Annotated image with boxes around faces
   - Emotion detected for each face
   - Confidence percentage

---

## 🔧 Troubleshooting

### "Python not found"
→ Install Python from [python.org](https://www.python.org)

### "Webcam not found"
→ Check if camera permission is enabled in Windows Settings

### "Server won't start"
→ Port 5000 might be in use. Try: `python app.py --port 5001`

### "No faces detected"
→ Ensure good lighting and face is clearly visible

---

## 📁 File Structure

```
Acting/
├── RUN.bat                 ← Click to start!
├── app.py                  ← Backend server
├── templates/
│   └── index.html          ← Web interface
├── requirements_simple.txt ← Dependencies
└── README.md              ← This file
```

---

## 💡 Tips for Best Results

1. **Lighting** - Use good, even lighting
2. **Distance** - Keep face 30-60cm from camera
3. **Angle** - Face should be relatively frontal
4. **Background** - Simple background works better
5. **Resolution** - Higher resolution = better accuracy

---

## 🔒 Privacy

- All processing happens **locally**
- No data sent to cloud
- No tracking or analytics
- Images processed in real-time only

---

## 🚀 Performance

- **Fast** - Instant results
- **Lightweight** - Minimal dependencies
- **No GPU needed** - Runs on CPU
- **Cross-platform** - Windows, Mac, Linux

---

## ❓ FAQ

**Q: Can I use it without internet?**  
A: Yes! Everything runs locally.

**Q: Does it work on multiple faces?**  
A: Yes! Detects all faces in frame.

**Q: Can I save results?**  
A: Yes! Right-click image → Save As

**Q: What's the accuracy?**  
A: ~70-85% depending on lighting and angle.

---

## 🎓 Learning Outcomes

Great for:
- 🎭 Acting students - Analyze expressions
- 📊 Projects - Computer vision learning
- 🔬 Research - Emotion detection studies
- 🎮 Games - Real-time face input

---

## 📞 Support

1. Check the "About" tab in the app
2. Review troubleshooting above
3. Ensure Python is properly installed

---

## 📄 License

Open source - Free to use and modify

---

## 🎉 Ready?

**Just double-click `RUN.bat` and start detecting!**

Enjoy! 🎭✨
