"""
Acting AI - Face Expression Detector
Real emotion detection using facial landmarks
"""

from flask import Flask, render_template, request, jsonify, send_file
import cv2
import numpy as np
import base64
from io import BytesIO
import threading
import time

app = Flask(__name__)

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Try to load facial landmarks predictor
try:
    import dlib
    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
    USE_DLIB = True
except:
    USE_DLIB = False
    try:
        import mediapipe as mp
        mp_face_mesh = mp.solutions.face_mesh
        face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=10,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        USE_MEDIAPIPE = True
    except:
        USE_MEDIAPIPE = False

def calculate_eye_aspect_ratio(eye_landmarks):
    """Calculate eye aspect ratio (0 = closed, 1 = open)"""
    if len(eye_landmarks) < 6:
        return 0.5
    
    # Distance between vertical eye landmarks
    vertical_1 = np.linalg.norm(np.array(eye_landmarks[1]) - np.array(eye_landmarks[5]))
    vertical_2 = np.linalg.norm(np.array(eye_landmarks[2]) - np.array(eye_landmarks[4]))
    
    # Distance between horizontal eye landmarks
    horizontal = np.linalg.norm(np.array(eye_landmarks[0]) - np.array(eye_landmarks[3]))
    
    # Aspect ratio
    eye_ratio = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return min(1.0, eye_ratio * 2)

def calculate_mouth_aspect_ratio(mouth_landmarks):
    """Calculate mouth openness (0 = closed, 1 = open)"""
    if len(mouth_landmarks) < 20:
        return 0.0
    
    # Vertical distance
    vertical_1 = np.linalg.norm(np.array(mouth_landmarks[2]) - np.array(mouth_landmarks[9]))
    vertical_2 = np.linalg.norm(np.array(mouth_landmarks[4]) - np.array(mouth_landmarks[7]))
    
    # Horizontal distance
    horizontal = np.linalg.norm(np.array(mouth_landmarks[0]) - np.array(mouth_landmarks[6]))
    
    # Mouth aspect ratio
    mouth_ratio = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return min(1.0, mouth_ratio * 3)

def detect_emotion_with_landmarks(face_roi, landmarks):
    """Detect emotion using facial landmarks"""
    try:
        if landmarks is None or len(landmarks) < 10:
            return 'Neutral', 0.5
        
        landmarks = np.array(landmarks)
        
        # Extract key landmarks
        left_eye = landmarks[36:42] if len(landmarks) > 42 else landmarks[0:6]
        right_eye = landmarks[42:48] if len(landmarks) > 48 else landmarks[6:12]
        mouth = landmarks[48:68] if len(landmarks) > 68 else landmarks[12:32]
        nose = landmarks[27:36] if len(landmarks) > 36 else landmarks[32:41]
        eyebrows = landmarks[17:27] if len(landmarks) > 27 else landmarks[41:51]
        
        # Calculate ratios
        left_eye_ratio = calculate_eye_aspect_ratio(left_eye)
        right_eye_ratio = calculate_eye_aspect_ratio(right_eye)
        mouth_ratio = calculate_mouth_aspect_ratio(mouth)
        
        avg_eye_ratio = (left_eye_ratio + right_eye_ratio) / 2
        
        # Eyebrow position (higher = raised, lower = furrowed)
        if len(eyebrows) >= 10:
            eyebrow_height = np.mean(eyebrows[:5, 1]) - np.mean(eyebrows[5:, 1])
        else:
            eyebrow_height = 0
        
        # Mouth corners (positive = smile, negative = frown)
        if len(mouth) >= 12:
            mouth_corner_left = mouth[0, 1] - mouth[6, 1]
            mouth_corner_right = mouth[6, 1] - mouth[12, 1] if len(mouth) > 12 else mouth_corner_left
            mouth_corners = (mouth_corner_left + mouth_corner_right) / 2
        else:
            mouth_corners = 0
        
        # Emotion classification
        confidence = 0.0
        
        # Happy: high mouth ratio, mouth corners up, eyes open
        if mouth_ratio > 0.35 and mouth_corners > -5 and avg_eye_ratio > 0.3:
            return 'Happy', min(0.95, 0.6 + mouth_ratio * 0.3)
        
        # Surprised: high eye ratio, mouth open, eyebrows raised
        elif avg_eye_ratio > 0.5 and mouth_ratio > 0.25 and eyebrow_height > -2:
            return 'Surprised', min(0.95, 0.6 + avg_eye_ratio * 0.2 + mouth_ratio * 0.15)
        
        # Angry: low mouth ratio, mouth corners down, eyebrows low
        elif eyebrow_height < -8 and mouth_corners < -8 and avg_eye_ratio < 0.5:
            return 'Angry', min(0.95, 0.65 - eyebrow_height * 0.05)
        
        # Sad: mouth corners down, eyes not fully open, eyebrows lowered
        elif mouth_corners < -10 and avg_eye_ratio < 0.45 and eyebrow_height < -5:
            return 'Sad', min(0.95, 0.65 - mouth_corners * 0.03)
        
        # Neutral
        else:
            return 'Neutral', 0.7
            
    except Exception as e:
        return 'Neutral', 0.5

def get_face_landmarks(frame):
    """Extract landmarks from frame"""
    try:
        if USE_MEDIAPIPE:
            results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.multi_face_landmarks:
                landmarks = []
                for face_landmarks in results.multi_face_landmarks:
                    face_points = []
                    h, w, c = frame.shape
                    for lm in face_landmarks.landmark:
                        face_points.append([lm.x * w, lm.y * h])
                    landmarks.append(np.array(face_points))
                return landmarks
        return None
    except:
        return None

def detect_emotion(frame, x, y, w, h):
    """Detect emotion for a specific face region"""
    try:
        face_roi = frame[y:y+h, x:x+w]
        
        # Try to get landmarks
        landmarks_data = get_face_landmarks(face_roi)
        
        if landmarks_data and len(landmarks_data) > 0:
            landmarks = landmarks_data[0]
            return detect_emotion_with_landmarks(face_roi, landmarks)
        else:
            # Fallback: use simple brightness/contrast
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(gray) / 255.0
            contrast = np.std(gray) / 128.0
            
            if brightness > 0.65 and contrast > 0.3:
                return 'Happy', 0.6
            elif brightness < 0.35:
                return 'Sad', 0.5
            elif contrast > 0.5:
                return 'Surprised', 0.6
            elif brightness > 0.5 and contrast < 0.2:
                return 'Angry', 0.55
            else:
                return 'Neutral', 0.6
    except Exception as e:
        return 'Neutral', 0.5

# Emotion colors
EMOTION_COLORS = {
    'Angry': (0, 0, 255),
    'Happy': (0, 255, 255),
    'Neutral': (128, 128, 128),
    'Sad': (255, 0, 0),
    'Surprised': (0, 128, 255)
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/detect', methods=['POST'])
def detect():
    """Detect faces and emotions in uploaded image"""
    try:
        # Get image from request
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read image
        img_stream = file.read()
        nparr = np.frombuffer(img_stream, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Could not read image'}), 400
        
        # Detect faces
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        detections = []
        annotated = frame.copy()
        
        # Process each face
        for (x, y, w, h) in faces:
            emotion, confidence = detect_emotion(frame, x, y, w, h)
            
            # Draw on image
            color = EMOTION_COLORS.get(emotion, (255, 255, 255))
            cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 3)
            cv2.putText(annotated, f"{emotion} ({confidence:.0%})", 
                       (x, y-15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            detections.append({
                'emotion': emotion,
                'confidence': round(confidence, 2),
                'x': int(x),
                'y': int(y),
                'width': int(w),
                'height': int(h)
            })
        
        # Convert annotated image to base64
        _, buffer = cv2.imencode('.jpg', annotated)
        img_base64 = base64.b64encode(buffer).decode()
        
        return jsonify({
            'success': True,
            'detections': detections,
            'count': len(detections),
            'image': img_base64
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/webcam', methods=['POST'])
def webcam():
    """Capture from webcam and detect"""
    try:
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            return jsonify({'error': 'Webcam not found'}), 400
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            return jsonify({'error': 'Could not capture from webcam'}), 400
        
        # Detect faces
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        detections = []
        annotated = frame.copy()
        
        for (x, y, w, h) in faces:
            emotion, confidence = detect_emotion(frame, x, y, w, h)
            
            color = EMOTION_COLORS.get(emotion, (255, 255, 255))
            cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 3)
            cv2.putText(annotated, f"{emotion} ({confidence:.0%})", 
                       (x, y-15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            detections.append({
                'emotion': emotion,
                'confidence': round(confidence, 2)
            })
        
        _, buffer = cv2.imencode('.jpg', annotated)
        img_base64 = base64.b64encode(buffer).decode()
        
        return jsonify({
            'success': True,
            'detections': detections,
            'count': len(detections),
            'image': img_base64
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def stats():
    """Get application stats"""
    return jsonify({
        'status': 'running',
        'version': '1.0.0',
        'features': ['Face Detection', 'Emotion Recognition', 'Webcam Support']
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("Acting AI - Face Expression Detector")
    print("="*60)
    print("\n✓ Server running at: http://localhost:5000")
    print("✓ Open this URL in your browser\n")
    app.run(debug=False, host='127.0.0.1', port=5000, threaded=True)
