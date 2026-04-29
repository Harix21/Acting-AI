"""
Advanced Examples - Complex usage scenarios for the Face Expression Detector

These examples demonstrate more advanced features and workflows
"""

import cv2
import numpy as np
from face_expression_detector import FaceExpressionDetector
from expression_analyzer import ExpressionAnalyzer, performance_metrics, create_expression_heatmap
from config_manager import ConfigManager, PerformanceMonitor
import time
from collections import deque

# =============================================================================
# Example 1: Real-time Performance Monitoring
# =============================================================================

def example_1_performance_monitoring():
    """
    Monitor performance metrics during real-time processing
    """
    print("Example 1: Real-time Performance Monitoring")
    print("-" * 50)
    
    detector = FaceExpressionDetector()
    monitor = PerformanceMonitor()
    
    cap = cv2.VideoCapture(0)
    
    while True:
        start_time = time.time()
        ret, frame = cap.read()
        
        if not ret:
            break
        
        detection_start = time.time()
        results, annotated_frame = detector.detect_expressions(frame)
        detection_time = time.time() - detection_start
        
        # Add FPS counter to frame
        fps = monitor.get_average_fps()
        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )
        
        processing_time = time.time() - start_time
        monitor.add_frame_time(processing_time, detection_time, len(results['faces']))
        
        cv2.imshow('Performance Monitor', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        # Print stats every 30 frames
        if monitor.frame_count % 30 == 0:
            monitor.print_report()
    
    cap.release()
    cv2.destroyAllWindows()
    monitor.print_report()


# =============================================================================
# Example 2: Expression Tracking Over Time
# =============================================================================

def example_2_expression_tracking(video_path):
    """
    Track expression changes over time and create analytics
    """
    print("Example 2: Expression Tracking Over Time")
    print("-" * 50)
    
    detector = FaceExpressionDetector()
    analyzer = ExpressionAnalyzer()
    results_list = []
    
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        results, _ = detector.detect_expressions(frame)
        results_list.append(results)
        
        if results['expressions']:
            analyzer.record_frame(results['expressions'], results['confidence'])
        
        frame_count += 1
        if frame_count % 30 == 0:
            print(f"Processed {frame_count} frames...")
    
    cap.release()
    
    # Generate analytics
    print("\nGenerating analytics...")
    stats = analyzer.get_statistics()
    print(f"Total frames: {stats['total_frames']}")
    print(f"Expression counts: {stats['expression_counts']}")
    print(f"Average confidences: {stats['average_confidence']}")
    
    # Save results
    analyzer.save_report('tracking_report.json')
    analyzer.plot_expression_timeline('tracking_timeline.png')
    
    # Calculate performance metrics
    metrics = performance_metrics(results_list)
    print(f"\nPerformance Metrics:")
    print(f"  Total faces: {metrics['total_faces_detected']}")
    print(f"  Avg faces/frame: {metrics['average_faces_per_frame']:.2f}")
    print(f"  Avg confidence: {metrics['average_confidence']:.2f}")


# =============================================================================
# Example 3: Multi-face Comparison
# =============================================================================

def example_3_multi_face_comparison():
    """
    Compare expressions of multiple faces in the scene
    """
    print("Example 3: Multi-face Comparison")
    print("-" * 50)
    
    detector = FaceExpressionDetector()
    cap = cv2.VideoCapture(0)
    
    face_histories = {}  # Track faces over time
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        results, annotated_frame = detector.detect_expressions(frame)
        
        # Track each detected face
        for i, (expr, conf, loc) in enumerate(zip(
            results['expressions'],
            results['confidence'],
            results['face_locations']
        )):
            if i not in face_histories:
                face_histories[i] = deque(maxlen=30)
            
            face_histories[i].append((expr, conf))
            
            # Add face ID to display
            x1, y1, x2, y2 = loc
            cv2.putText(
                annotated_frame,
                f"Face {i}",
                (x1, y1 - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
        
        cv2.imshow('Multi-face Comparison', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        # Print comparison stats
        if len(face_histories) > 1:
            print(f"\nDetected {len(face_histories)} faces:")
            for face_id, history in face_histories.items():
                if history:
                    avg_expr = max(set(h[0] for h in history), 
                                 key=lambda x: sum(1 for h in history if h[0] == x))
                    avg_conf = np.mean([h[1] for h in history])
                    print(f"  Face {face_id}: {avg_expr} (avg conf: {avg_conf:.2f})")
    
    cap.release()
    cv2.destroyAllWindows()


# =============================================================================
# Example 4: Expression Transitions
# =============================================================================

def example_4_expression_transitions(video_path):
    """
    Detect and track expression transitions (changes)
    """
    print("Example 4: Expression Transitions")
    print("-" * 50)
    
    detector = FaceExpressionDetector()
    cap = cv2.VideoCapture(video_path)
    
    previous_expressions = {}
    transitions = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        results, _ = detector.detect_expressions(frame)
        
        # Detect transitions
        for face_id, expr in enumerate(results['expressions']):
            if face_id in previous_expressions:
                prev_expr = previous_expressions[face_id]
                if prev_expr != expr:
                    transitions.append({
                        'frame': frame_count,
                        'face_id': face_id,
                        'from': prev_expr,
                        'to': expr
                    })
                    print(f"Frame {frame_count}: Face {face_id} changed "
                          f"from {prev_expr} to {expr}")
            
            previous_expressions[face_id] = expr
        
        frame_count += 1
    
    cap.release()
    
    print(f"\nTotal transitions detected: {len(transitions)}")
    print("\nTransition Summary:")
    
    # Count transition types
    transition_counts = {}
    for t in transitions:
        key = f"{t['from']} → {t['to']}"
        transition_counts[key] = transition_counts.get(key, 0) + 1
    
    for transition, count in sorted(transition_counts.items(), 
                                    key=lambda x: x[1], reverse=True):
        print(f"  {transition}: {count}")


# =============================================================================
# Example 5: Emotion Intensity Analysis
# =============================================================================

def example_5_emotion_intensity(video_path):
    """
    Analyze the intensity of emotions based on confidence scores
    """
    print("Example 5: Emotion Intensity Analysis")
    print("-" * 50)
    
    detector = FaceExpressionDetector()
    cap = cv2.VideoCapture(video_path)
    
    emotion_intensity = {}
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        results, _ = detector.detect_expressions(frame)
        
        # Track confidence per emotion
        for expr, conf in zip(results['expressions'], results['confidence']):
            if expr not in emotion_intensity:
                emotion_intensity[expr] = []
            
            # Categorize intensity
            if conf >= 0.9:
                intensity = 'Very Strong'
            elif conf >= 0.8:
                intensity = 'Strong'
            elif conf >= 0.7:
                intensity = 'Moderate'
            elif conf >= 0.6:
                intensity = 'Weak'
            else:
                intensity = 'Very Weak'
            
            emotion_intensity[expr].append((conf, intensity))
        
        frame_count += 1
    
    cap.release()
    
    print("\nEmotion Intensity Report:")
    for emotion, intensities in emotion_intensity.items():
        avg_conf = np.mean([i[0] for i in intensities])
        count = len(intensities)
        print(f"\n{emotion}:")
        print(f"  Occurrences: {count}")
        print(f"  Average confidence: {avg_conf:.2f}")
        
        # Intensity distribution
        intensity_dist = {}
        for _, intensity in intensities:
            intensity_dist[intensity] = intensity_dist.get(intensity, 0) + 1
        
        print(f"  Intensity distribution:")
        for intensity in ['Very Strong', 'Strong', 'Moderate', 'Weak', 'Very Weak']:
            count = intensity_dist.get(intensity, 0)
            if count > 0:
                pct = (count / len(intensities)) * 100
                print(f"    {intensity}: {count} ({pct:.1f}%)")


# =============================================================================
# Example 6: Custom Configuration
# =============================================================================

def example_6_custom_configuration():
    """
    Use custom configuration for specific requirements
    """
    print("Example 6: Custom Configuration")
    print("-" * 50)
    
    # Load and modify configuration
    config = ConfigManager()
    
    # Update settings
    config.set('detector_settings.min_detection_confidence', 0.7)
    config.set('display_settings.box_thickness', 3)
    config.set('processing_settings.frame_skip', 2)
    
    print("Updated configuration:")
    print(f"  Min confidence: {config.get('detector_settings.min_detection_confidence')}")
    print(f"  Box thickness: {config.get('display_settings.box_thickness')}")
    print(f"  Frame skip: {config.get('processing_settings.frame_skip')}")
    
    # Save configuration
    config.save()
    
    # Use with detector
    detector = FaceExpressionDetector()
    cap = cv2.VideoCapture(0)
    
    frame_count = 0
    frame_skip = config.get('processing_settings.frame_skip', 1)
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Apply frame skipping
        if frame_count % frame_skip == 0:
            results, annotated_frame = detector.detect_expressions(frame)
        else:
            annotated_frame = frame
        
        cv2.imshow('Custom Configuration', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()


# =============================================================================
# Example 7: Batch Video Processing
# =============================================================================

def example_7_batch_processing(video_folder, output_folder):
    """
    Process multiple videos and generate reports for each
    """
    print("Example 7: Batch Video Processing")
    print("-" * 50)
    
    import os
    from pathlib import Path
    
    detector = FaceExpressionDetector()
    
    video_files = [f for f in os.listdir(video_folder) 
                   if f.endswith(('.mp4', '.avi', '.mov', '.mkv'))]
    
    print(f"Found {len(video_files)} videos to process")
    
    for i, video_file in enumerate(video_files, 1):
        print(f"\nProcessing {i}/{len(video_files)}: {video_file}")
        
        video_path = os.path.join(video_folder, video_file)
        output_path = os.path.join(output_folder, 
                                   f"processed_{Path(video_file).stem}.mp4")
        
        analyzer = ExpressionAnalyzer()
        cap = cv2.VideoCapture(video_path)
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            results, _ = detector.detect_expressions(frame)
            if results['expressions']:
                analyzer.record_frame(results['expressions'], 
                                     results['confidence'])
            frame_count += 1
        
        cap.release()
        
        # Save report
        report_path = os.path.join(output_folder, 
                                   f"report_{Path(video_file).stem}.json")
        analyzer.save_report(report_path)
        
        print(f"  ✓ Processed {frame_count} frames")
        print(f"  ✓ Report saved to {report_path}")


# =============================================================================
# Running Examples
# =============================================================================

if __name__ == '__main__':
    print("Advanced Face Expression Detector Examples")
    print("=" * 50)
    print("\nSelect an example:")
    print("1. Real-time Performance Monitoring")
    print("2. Expression Tracking Over Time (requires video file)")
    print("3. Multi-face Comparison (webcam)")
    print("4. Expression Transitions (requires video file)")
    print("5. Emotion Intensity Analysis (requires video file)")
    print("6. Custom Configuration")
    print("7. Batch Video Processing (requires video folder)")
    
    choice = input("\nEnter example number (1-7): ").strip()
    
    if choice == '1':
        example_1_performance_monitoring()
    elif choice == '2':
        video_path = input("Enter video file path: ").strip()
        example_2_expression_tracking(video_path)
    elif choice == '3':
        example_3_multi_face_comparison()
    elif choice == '4':
        video_path = input("Enter video file path: ").strip()
        example_4_expression_transitions(video_path)
    elif choice == '5':
        video_path = input("Enter video file path: ").strip()
        example_5_emotion_intensity(video_path)
    elif choice == '6':
        example_6_custom_configuration()
    elif choice == '7':
        video_folder = input("Enter video folder path: ").strip()
        output_folder = input("Enter output folder path: ").strip()
        example_7_batch_processing(video_folder, output_folder)
    else:
        print("Invalid choice!")
