import cv2
import mediapipe as mp
import numpy as np
import os

try:
    from tensorflow.keras.preprocessing.image import img_to_array
    from tensorflow.keras.models import model_from_json
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

class FaceExpressionDetector:
    def __init__(self, model_path=None):
        """
        Initialize the Face Expression Detector
        
        Args:
            model_path: Path to pre-trained emotion model (optional)
        """
        # MediaPipe Face Detector
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0, 
            min_detection_confidence=0.5
        )
        
        # Expression labels
        self.expressions = [
            'Angry', 'Disgusted', 'Fearful', 'Happy',
            'Neutral', 'Sad', 'Surprised'
        ]
        
        # Load pre-trained emotion model if provided
        self.emotion_model = None
        if model_path and os.path.exists(model_path):
            self.load_emotion_model(model_path)
        
        # Emotion colors for visualization
        self.emotion_colors = {
            'Angry': (0, 0, 255),      # Red
            'Disgusted': (0, 255, 0),  # Green
            'Fearful': (255, 0, 255),  # Magenta
            'Happy': (0, 255, 255),    # Yellow
            'Neutral': (128, 128, 128),# Gray
            'Sad': (255, 0, 0),        # Blue
            'Surprised': (0, 128, 255) # Orange
        }
    
    def load_emotion_model(self, model_path):
        """Load pre-trained emotion recognition model"""
        try:
            json_file = model_path.replace('.h5', '.json')
            if os.path.exists(json_file):
                with open(json_file, 'r') as jfile:
                    model_json = jfile.read()
                self.emotion_model = model_from_json(model_json)
                self.emotion_model.load_weights(model_path)
                print(f"Emotion model loaded from {model_path}")
            else:
                print(f"Model JSON file not found at {json_file}")
        except Exception as e:
            print(f"Error loading emotion model: {e}")
    
    def predict_expression(self, face_roi):
        """
        Predict expression from face ROI using pre-trained model
        
        Args:
            face_roi: Face region of interest (image)
            
        Returns:
            expression: Predicted expression label
            confidence: Confidence score
        """
        if self.emotion_model is None:
            # Use simple brightness-based heuristic if no model available
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(gray) / 255.0
            
            # Simple rule-based detection (for demo purposes)
            if brightness > 0.6:
                return 'Happy', 0.7
            elif brightness < 0.3:
                return 'Sad', 0.65
            else:
                return 'Neutral', 0.6
        
        if not TENSORFLOW_AVAILABLE:
            return 'Neutral', 0.5
        
        try:
            # Preprocess face ROI
            face_roi_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            face_roi_resized = cv2.resize(face_roi_gray, (48, 48))
            face_roi_array = img_to_array(face_roi_resized)
            face_roi_array = np.expand_dims(face_roi_array, axis=0)
            face_roi_array /= 255.0
            
            # Predict
            predictions = self.emotion_model.predict(face_roi_array, verbose=0)
            max_idx = np.argmax(predictions[0])
            confidence = predictions[0][max_idx]
            expression = self.expressions[max_idx]
            
            return expression, float(confidence)
        except Exception as e:
            print(f"Error predicting expression: {e}")
            return 'Neutral', 0.5
    
    def detect_expressions(self, image):
        """
        Detect faces and expressions in an image
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            results: Dictionary with detected faces and expressions
            annotated_image: Image with annotations
        """
        results = {
            'faces': [],
            'expressions': [],
            'confidence': [],
            'face_locations': []
        }
        
        h, w, _ = image.shape
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect faces using MediaPipe
        face_results = self.face_detection.process(rgb_image)
        annotated_image = image.copy()
        
        if face_results.detections:
            for detection in face_results.detections:
                # Get bounding box
                bbox = detection.location_data.bounding_box
                x_min = int(bbox.xmin * w)
                y_min = int(bbox.ymin * h)
                x_max = int((bbox.xmin + bbox.width) * w)
                y_max = int((bbox.ymin + bbox.height) * h)
                
                # Ensure coordinates are within bounds
                x_min = max(0, x_min)
                y_min = max(0, y_min)
                x_max = min(w, x_max)
                y_max = min(h, y_max)
                
                # Extract face ROI
                face_roi = image[y_min:y_max, x_min:x_max]
                
                if face_roi.size > 0:
                    # Predict expression
                    expression, confidence = self.predict_expression(face_roi)
                    
                    # Store results
                    results['faces'].append(face_roi)
                    results['expressions'].append(expression)
                    results['confidence'].append(confidence)
                    results['face_locations'].append((x_min, y_min, x_max, y_max))
                    
                    # Draw rectangle and label on image
                    color = self.emotion_colors.get(expression, (255, 255, 255))
                    cv2.rectangle(annotated_image, (x_min, y_min), (x_max, y_max), color, 2)
                    
                    # Put text
                    label = f"{expression} ({confidence:.2f})"
                    cv2.putText(
                        annotated_image, label,
                        (x_min, y_min - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, color, 2
                    )
        
        return results, annotated_image
    
    def process_video(self, video_path=0, output_path=None, show_display=True):
        """
        Process video and detect expressions
        
        Args:
            video_path: Path to video file or 0 for webcam
            output_path: Path to save output video (optional)
            show_display: Whether to show live display
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print("Error: Cannot open video source")
            return
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer if output path is provided
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            frame_count += 1
            
            # Detect expressions
            results, annotated_frame = self.detect_expressions(frame)
            
            # Add frame number
            cv2.putText(
                annotated_frame,
                f"Frame: {frame_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            
            # Show display
            if show_display:
                cv2.imshow('Face Expression Detection', annotated_frame)
                
                # Break on 'q' key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # Write to output file
            if out:
                out.write(annotated_frame)
        
        cap.release()
        if out:
            out.release()
        
        if show_display:
            cv2.destroyAllWindows()
        
        print(f"Processing complete. Total frames: {frame_count}")
    
    def process_image(self, image_path, output_path=None, show_display=True):
        """
        Process a single image
        
        Args:
            image_path: Path to input image
            output_path: Path to save output image (optional)
            show_display: Whether to display the result
        """
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Cannot read image from {image_path}")
            return
        
        results, annotated_image = self.detect_expressions(image)
        
        if show_display:
            cv2.imshow('Face Expression Detection', annotated_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        if output_path:
            cv2.imwrite(output_path, annotated_image)
            print(f"Result saved to {output_path}")
        
        # Print results
        print(f"Detected {len(results['faces'])} face(s)")
        for i, (expression, confidence) in enumerate(zip(results['expressions'], results['confidence'])):
            print(f"Face {i+1}: {expression} (confidence: {confidence:.2f})")
        
        return results
