"""
Utility functions for Face Expression Detection
Includes metrics, visualization, and analysis tools
"""

import cv2
import numpy as np
import json
from datetime import datetime
from collections import defaultdict
import matplotlib.pyplot as plt

class ExpressionAnalyzer:
    """Analyze and track expressions over time"""
    
    def __init__(self):
        self.expression_history = defaultdict(list)
        self.timestamps = []
        self.confidence_history = defaultdict(list)
        self.start_time = datetime.now()
    
    def record_frame(self, expressions, confidences, timestamp=None):
        """
        Record expression data for a frame
        
        Args:
            expressions: List of detected expressions
            confidences: List of confidence scores
            timestamp: Optional timestamp (uses current time if None)
        """
        if timestamp is None:
            timestamp = (datetime.now() - self.start_time).total_seconds()
        
        self.timestamps.append(timestamp)
        
        for expr, conf in zip(expressions, confidences):
            self.expression_history[expr].append(expr)
            self.confidence_history[expr].append(conf)
    
    def get_statistics(self):
        """Get expression statistics"""
        total_frames = len(self.timestamps)
        
        stats = {
            'total_frames': total_frames,
            'duration_seconds': self.timestamps[-1] if self.timestamps else 0,
            'expression_counts': {},
            'average_confidence': {}
        }
        
        # Count expressions
        expr_counts = defaultdict(int)
        for expressions in self.expression_history.values():
            for expr in expressions:
                expr_counts[expr] += 1
        
        stats['expression_counts'] = dict(expr_counts)
        
        # Calculate average confidence
        for expr, confidences in self.confidence_history.items():
            if confidences:
                stats['average_confidence'][expr] = np.mean(confidences)
        
        return stats
    
    def get_dominant_expression(self):
        """Get the most frequently detected expression"""
        if not self.expression_history:
            return None, 0
        
        expr_counts = defaultdict(int)
        for expressions in self.expression_history.values():
            for expr in expressions:
                expr_counts[expr] += 1
        
        if expr_counts:
            dominant = max(expr_counts.items(), key=lambda x: x[1])
            return dominant[0], dominant[1]
        
        return None, 0
    
    def save_report(self, output_path):
        """Save analysis report as JSON"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'statistics': self.get_statistics(),
            'dominant_expression': self.get_dominant_expression()
        }
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"Report saved to {output_path}")
    
    def plot_expression_timeline(self, output_path=None):
        """Plot expression changes over time"""
        if not self.timestamps or not self.expression_history:
            print("No data to plot")
            return
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot 1: Expression count over time
        expressions = list(set(expr for exprs in self.expression_history.values() for expr in exprs))
        colors = plt.cm.tab10(np.linspace(0, 1, len(expressions)))
        
        for expr, color in zip(expressions, colors):
            counts = self.expression_history.get(expr, [])
            if counts:
                ax1.plot(self.timestamps[:len(counts)], counts, label=expr, color=color, marker='o')
        
        ax1.set_xlabel('Time (seconds)')
        ax1.set_ylabel('Expression Occurrences')
        ax1.set_title('Expression Timeline')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Confidence scores over time
        for expr, color in zip(expressions, colors):
            confidences = self.confidence_history.get(expr, [])
            if confidences:
                ax2.plot(self.timestamps[:len(confidences)], confidences, label=expr, color=color, marker='o')
        
        ax2.set_xlabel('Time (seconds)')
        ax2.set_ylabel('Confidence Score')
        ax2.set_title('Confidence Timeline')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 1])
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150)
            print(f"Plot saved to {output_path}")
        
        plt.show()

def draw_expression_gauge(image, expression, confidence, position=(50, 50), size=100):
    """
    Draw a gauge showing confidence level on the image
    
    Args:
        image: Input image
        expression: Expression label
        confidence: Confidence score (0-1)
        position: (x, y) position on image
        size: Gauge size in pixels
    """
    x, y = position
    radius = size // 2
    
    # Draw background circle
    cv2.circle(image, (x + radius, y + radius), radius, (200, 200, 200), -1)
    
    # Draw confidence arc
    angle = int(180 * confidence)
    cv2.ellipse(image, (x + radius, y + radius), (radius, radius), 0, 180, 180 + angle, (0, 255, 0), 3)
    
    # Draw text
    cv2.putText(image, expression, (x + 10, y + radius + 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(image, f"{confidence:.1%}", (x + 10, y + radius + 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def create_expression_heatmap(expression_counts, expressions):
    """
    Create a heatmap visualization of expression distribution
    
    Args:
        expression_counts: Dictionary of expression counts
        expressions: List of all possible expressions
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    counts = [expression_counts.get(expr, 0) for expr in expressions]
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(expressions)))
    
    bars = ax.barh(expressions, counts, color=colors)
    ax.set_xlabel('Frequency')
    ax.set_title('Expression Distribution')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add value labels on bars
    for i, (bar, count) in enumerate(zip(bars, counts)):
        ax.text(count, i, f' {count}', va='center')
    
    plt.tight_layout()
    plt.show()

def performance_metrics(results_list):
    """
    Calculate performance metrics from detection results
    
    Args:
        results_list: List of detection result dictionaries
        
    Returns:
        metrics: Dictionary of performance metrics
    """
    total_faces = sum(len(r.get('faces', [])) for r in results_list)
    total_frames = len(results_list)
    
    expression_counts = defaultdict(int)
    confidence_scores = []
    
    for result in results_list:
        for expr, conf in zip(result.get('expressions', []), result.get('confidence', [])):
            expression_counts[expr] += 1
            confidence_scores.append(conf)
    
    metrics = {
        'total_frames': total_frames,
        'total_faces_detected': total_faces,
        'average_faces_per_frame': total_faces / total_frames if total_frames > 0 else 0,
        'average_confidence': np.mean(confidence_scores) if confidence_scores else 0,
        'min_confidence': np.min(confidence_scores) if confidence_scores else 0,
        'max_confidence': np.max(confidence_scores) if confidence_scores else 1,
        'expression_distribution': dict(expression_counts)
    }
    
    return metrics

def export_frame_data(results, output_path):
    """
    Export detection results for each frame to CSV
    
    Args:
        results: Detection results
        output_path: Path to save CSV file
    """
    import csv
    
    with open(output_path, 'w', newline='') as csvfile:
        fieldnames = ['frame_number', 'face_count', 'expressions', 'confidences']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for i, (expressions, confidences) in enumerate(
            zip(results.get('expressions', []), results.get('confidence', []))
        ):
            writer.writerow({
                'frame_number': i,
                'face_count': len(expressions),
                'expressions': ','.join(expressions),
                'confidences': ','.join(str(c) for c in confidences)
            })
    
    print(f"Frame data exported to {output_path}")
