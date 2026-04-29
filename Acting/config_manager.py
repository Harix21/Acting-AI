"""
Configuration loader and utilities
Handles loading and managing application settings
"""

import json
import os
from typing import Any, Dict

class ConfigManager:
    """Manage application configuration"""
    
    def __init__(self, config_path='config.json'):
        self.config_path = config_path
        self.config = self.load_config()
    
    def load_config(self) -> Dict[str, Any]:
        """Load configuration from JSON file"""
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r') as f:
                    return json.load(f)
            else:
                return self.get_default_config()
        except Exception as e:
            print(f"Error loading config: {e}")
            return self.get_default_config()
    
    @staticmethod
    def get_default_config() -> Dict[str, Any]:
        """Get default configuration"""
        return {
            "detector_settings": {
                "model_selection": 0,
                "min_detection_confidence": 0.5,
                "face_size_threshold": 10
            },
            "processing_settings": {
                "frame_skip": 1,
                "max_frame_size": 640,
                "auto_resize": True
            },
            "display_settings": {
                "show_fps": True,
                "show_confidence": True,
                "box_thickness": 2,
                "text_size": 0.8
            },
            "analytics_settings": {
                "track_history": True,
                "save_statistics": True,
                "enable_timeline": True
            },
            "output_settings": {
                "video_codec": "mp4v",
                "video_quality": 50,
                "image_format": "jpg"
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value with dot notation"""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
        
        return value if value is not None else default
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value with dot notation"""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self) -> None:
        """Save configuration to file"""
        try:
            with open(self.config_path, 'w') as f:
                json.dump(self.config, f, indent=2)
            print(f"Configuration saved to {self.config_path}")
        except Exception as e:
            print(f"Error saving config: {e}")
    
    def get_detector_config(self) -> Dict[str, Any]:
        """Get detector-specific configuration"""
        return self.config.get('detector_settings', {})
    
    def get_processing_config(self) -> Dict[str, Any]:
        """Get processing-specific configuration"""
        return self.config.get('processing_settings', {})
    
    def get_display_config(self) -> Dict[str, Any]:
        """Get display-specific configuration"""
        return self.config.get('display_settings', {})
    
    def get_output_config(self) -> Dict[str, Any]:
        """Get output-specific configuration"""
        return self.config.get('output_settings', {})


class PerformanceMonitor:
    """Monitor and report performance metrics"""
    
    def __init__(self):
        self.start_time = None
        self.frame_count = 0
        self.total_faces = 0
        self.processing_times = []
        self.detection_times = []
    
    def reset(self):
        """Reset all metrics"""
        self.start_time = None
        self.frame_count = 0
        self.total_faces = 0
        self.processing_times = []
        self.detection_times = []
    
    def add_frame_time(self, processing_time: float, detection_time: float, face_count: int = 0):
        """Add frame timing data"""
        self.frame_count += 1
        self.total_faces += face_count
        self.processing_times.append(processing_time)
        self.detection_times.append(detection_time)
    
    def get_average_fps(self) -> float:
        """Get average frames per second"""
        if not self.processing_times:
            return 0
        avg_time = sum(self.processing_times) / len(self.processing_times)
        return 1.0 / avg_time if avg_time > 0 else 0
    
    def get_average_detection_time(self) -> float:
        """Get average detection time in ms"""
        if not self.detection_times:
            return 0
        return (sum(self.detection_times) / len(self.detection_times)) * 1000
    
    def get_average_processing_time(self) -> float:
        """Get average processing time in ms"""
        if not self.processing_times:
            return 0
        return (sum(self.processing_times) / len(self.processing_times)) * 1000
    
    def get_report(self) -> Dict[str, Any]:
        """Get comprehensive performance report"""
        return {
            'total_frames': self.frame_count,
            'total_faces': self.total_faces,
            'average_fps': round(self.get_average_fps(), 2),
            'average_processing_time_ms': round(self.get_average_processing_time(), 2),
            'average_detection_time_ms': round(self.get_average_detection_time(), 2),
            'average_faces_per_frame': round(self.total_faces / self.frame_count if self.frame_count > 0 else 0, 2)
        }
    
    def print_report(self):
        """Print performance report"""
        report = self.get_report()
        print("\n" + "="*50)
        print("Performance Report")
        print("="*50)
        for key, value in report.items():
            print(f"{key:.<40} {value}")
        print("="*50 + "\n")


def validate_config(config: Dict[str, Any]) -> bool:
    """Validate configuration structure"""
    required_keys = [
        'detector_settings',
        'processing_settings',
        'display_settings',
        'output_settings'
    ]
    
    for key in required_keys:
        if key not in config:
            print(f"Missing required config key: {key}")
            return False
    
    return True


def create_config_backup(config_path='config.json', backup_suffix='_backup'):
    """Create a backup of the configuration file"""
    if os.path.exists(config_path):
        backup_path = config_path.replace('.json', f'{backup_suffix}.json')
        try:
            with open(config_path, 'r') as src:
                config = json.load(src)
            with open(backup_path, 'w') as dst:
                json.dump(config, dst, indent=2)
            print(f"Configuration backed up to {backup_path}")
            return backup_path
        except Exception as e:
            print(f"Error creating backup: {e}")
            return None
    return None
