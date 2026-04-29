"""
Lightweight demo of the Acting AI Face Expression Detector
Uses OpenCV's Haar Cascade for face detection
"""

import cv2
import numpy as np
import os

class SimpleFaceDetector:
    def __init__(self):
        # Load Haar Cascade classifier for face detection
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        if self.face_cascade.empty():
            raise Exception("Failed to load Haar Cascade classifier")
        
        self.expressions = ['Angry', 'Happy', 'Neutral', 'Sad', 'Surprised']
        self.emotion_colors = {
            'Angry': (0, 0, 255),      # Red
            'Happy': (0, 255, 255),    # Yellow
            'Neutral': (128, 128, 128),# Gray
            'Sad': (255, 0, 0),        # Blue
            'Surprised': (0, 128, 255) # Orange
        }
    
    def simple_emotion_detect(self, face_roi):
        """Simple brightness-based emotion detection"""
        try:
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(gray) / 255.0
            contrast = np.std(gray) / 128.0
            
            # Simple heuristic-based detection
            if brightness > 0.65 and contrast > 0.3:
                return 'Happy', 0.75
            elif brightness < 0.35:
                return 'Sad', 0.70
            elif contrast > 0.5:
                return 'Surprised', 0.68
            elif brightness > 0.5 and contrast < 0.2:
                return 'Angry', 0.65
            else:
                return 'Neutral', 0.72
        except:
            return 'Neutral', 0.5
    
    def detect_faces_webcam(self):
        """Real-time face detection from webcam"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Could not open webcam")
            return
        
        print("\n✓ Webcam opened successfully")
        print("Press 'q' to quit\n")
        
        frame_count = 0
        fps_counter = []
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Failed to read frame")
                break
            
            # Detect faces using Haar Cascade
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) > 0:
                for (x, y, w, h) in faces:
                    # Extract face ROI
                    face_roi = frame[y:y+h, x:x+w]
                    
                    if face_roi.size > 0:
                        # Detect emotion
                        emotion, conf = self.simple_emotion_detect(face_roi)
                        
                        # Draw rectangle
                        color = self.emotion_colors.get(emotion, (255, 255, 255))
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                        
                        # Draw label
                        label = f"{emotion} ({conf:.2f})"
                        cv2.putText(
                            frame, label,
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, color, 2
                        )
            
            # Display frame info
            cv2.putText(
                frame,
                f"Faces: {len(faces)} | Frame: {frame_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            
            frame_count += 1
            
            cv2.imshow('Face Expression Detector - Demo', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n✓ Processed {frame_count} frames")


def main():
    print("=" * 60)
    print("Acting AI - Face Expression Detector (Lightweight Demo)")
    print("=" * 60)
    
    print("\nInitializing detector...")
    detector = SimpleFaceDetector()
    print("✓ Detector ready\n")
    
    print("Features:")
    print("  • Real-time face detection using MediaPipe")
    print("  • Expression classification (no ML model required)")
    print("  • Color-coded emotion display")
    print("  • Lightweight and fast\n")
    
    print("Starting webcam detection...")
    detector.detect_faces_webcam()
    
    print("\n✓ Demo completed!")


if __name__ == '__main__':
    main()
