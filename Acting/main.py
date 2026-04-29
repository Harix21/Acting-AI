"""
Acting AI Face Expression Detector - Main Demo Script
Real-time facial expression recognition for acting performances
"""

import cv2
import argparse
import sys
from face_expression_detector import FaceExpressionDetector
from emotion_model_builder import create_emotion_model, save_model
import os

def main():
    parser = argparse.ArgumentParser(description='Face Expression Detector for Acting')
    parser.add_argument('--mode', type=str, default='webcam', 
                        choices=['webcam', 'video', 'image'],
                        help='Mode: webcam, video, or image')
    parser.add_argument('--input', type=str, 
                        help='Input file path (for video or image mode)')
    parser.add_argument('--output', type=str,
                        help='Output file path to save results')
    parser.add_argument('--model', type=str,
                        help='Path to pre-trained emotion model')
    parser.add_argument('--no-display', action='store_true',
                        help='Run without displaying output')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Acting AI Face Expression Detector")
    print("=" * 60)
    
    # Initialize detector
    print("\nInitializing Face Expression Detector...")
    detector = FaceExpressionDetector(model_path=args.model)
    print("✓ Detector initialized successfully")
    
    # Process based on mode
    if args.mode == 'webcam':
        print("\nStarting webcam... (Press 'q' to quit)")
        print("Note: For better results, ensure good lighting and face is clearly visible")
        detector.process_video(
            video_path=0,
            output_path=args.output,
            show_display=not args.no_display
        )
    
    elif args.mode == 'video':
        if not args.input:
            print("Error: --input required for video mode")
            sys.exit(1)
        
        if not os.path.exists(args.input):
            print(f"Error: Video file not found: {args.input}")
            sys.exit(1)
        
        print(f"\nProcessing video: {args.input}")
        detector.process_video(
            video_path=args.input,
            output_path=args.output,
            show_display=not args.no_display
        )
    
    elif args.mode == 'image':
        if not args.input:
            print("Error: --input required for image mode")
            sys.exit(1)
        
        if not os.path.exists(args.input):
            print(f"Error: Image file not found: {args.input}")
            sys.exit(1)
        
        print(f"\nProcessing image: {args.input}")
        detector.process_image(
            image_path=args.input,
            output_path=args.output,
            show_display=not args.no_display
        )
    
    print("\n✓ Processing complete!")

def demo_real_time_webcam():
    """
    Simple demo: Real-time webcam face expression detection
    """
    print("Starting real-time face expression detection...")
    print("Press 'q' to quit\n")
    
    detector = FaceExpressionDetector()
    
    try:
        detector.process_video(video_path=0, output_path=None, show_display=True)
    except KeyboardInterrupt:
        print("\nStopped by user")

def demo_image_processing():
    """
    Demo: Process a single image
    """
    # You can modify this path to test with your own images
    test_image_path = 'test_image.jpg'
    
    if not os.path.exists(test_image_path):
        print(f"Test image not found: {test_image_path}")
        print("Please provide a test image or run demo_real_time_webcam()")
        return
    
    detector = FaceExpressionDetector()
    results = detector.process_image(
        image_path=test_image_path,
        output_path='output_image.jpg',
        show_display=True
    )
    
    return results

def download_pretrained_model():
    """
    Download a pre-trained emotion recognition model
    Note: You would need to implement actual download logic or
    train your own model using emotion_model_builder.py
    """
    print("Downloading pre-trained emotion model...")
    print("This is a placeholder - you can train your own model using emotion_model_builder.py")
    
    # Create a simple untrained model for demonstration
    print("Creating a new model...")
    model = create_emotion_model(input_shape=(48, 48, 1), num_classes=7)
    
    model_path = 'emotion_model.h5'
    save_model(model, model_path)
    
    print(f"Model saved to {model_path}")
    return model_path

if __name__ == '__main__':
    # Check if running with command-line arguments
    if len(sys.argv) > 1:
        main()
    else:
        # Run interactive demo
        print("=" * 60)
        print("Acting AI Face Expression Detector - Interactive Demo")
        print("=" * 60)
        print("\nSelect a demo mode:")
        print("1. Real-time webcam detection")
        print("2. Process image file")
        print("3. Process video file")
        print("4. Create emotion model")
        print("0. Exit")
        
        choice = input("\nEnter your choice (0-4): ").strip()
        
        if choice == '1':
            demo_real_time_webcam()
        elif choice == '2':
            demo_image_processing()
        elif choice == '3':
            video_path = input("Enter video file path: ").strip()
            if os.path.exists(video_path):
                detector = FaceExpressionDetector()
                detector.process_video(video_path=video_path, show_display=True)
            else:
                print(f"Video file not found: {video_path}")
        elif choice == '4':
            download_pretrained_model()
        elif choice == '0':
            print("Exiting...")
            sys.exit(0)
        else:
            print("Invalid choice!")
