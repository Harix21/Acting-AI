"""
Setup and Installation Script
Automates environment setup and verification
"""

import subprocess
import sys
import os
from pathlib import Path

class SetupManager:
    """Manage project setup and verification"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    
    def check_python_version(self):
        """Check if Python version is compatible"""
        print("=" * 60)
        print("Checking Python Version")
        print("=" * 60)
        
        major, minor = sys.version_info[:2]
        required_major, required_minor = 3, 8
        
        print(f"Python version: {major}.{minor}.{sys.version_info.micro}")
        print(f"Required: {required_major}.{required_minor}+")
        
        if major > required_major or (major == required_major and minor >= required_minor):
            print("✓ Python version is compatible\n")
            return True
        else:
            print("✗ Python version is too old!")
            print(f"Please install Python {required_major}.{required_minor} or higher\n")
            return False
    
    def install_dependencies(self, requirements_file='requirements.txt'):
        """Install project dependencies"""
        print("=" * 60)
        print("Installing Dependencies")
        print("=" * 60)
        
        if not os.path.exists(requirements_file):
            print(f"✗ Requirements file not found: {requirements_file}\n")
            return False
        
        print(f"Installing packages from {requirements_file}...\n")
        
        try:
            # Upgrade pip
            print("Upgrading pip...")
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "--upgrade", "pip"
            ])
            
            # Install requirements
            print("\nInstalling project dependencies...")
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "-r", requirements_file
            ])
            
            print("\n✓ All dependencies installed successfully\n")
            return True
        
        except subprocess.CalledProcessError as e:
            print(f"\n✗ Error installing dependencies: {e}\n")
            return False
    
    def verify_installation(self):
        """Verify that all required modules can be imported"""
        print("=" * 60)
        print("Verifying Installation")
        print("=" * 60)
        
        required_modules = [
            'cv2',
            'mediapipe',
            'numpy',
            'tensorflow',
            'keras'
        ]
        
        all_imported = True
        
        for module in required_modules:
            try:
                __import__(module)
                print(f"✓ {module} is available")
            except ImportError:
                print(f"✗ {module} is NOT available")
                all_imported = False
        
        print()
        
        if all_imported:
            print("✓ All required modules are installed\n")
            return True
        else:
            print("✗ Some modules are missing\n")
            return False
    
    def check_project_structure(self):
        """Check if all required project files exist"""
        print("=" * 60)
        print("Checking Project Structure")
        print("=" * 60)
        
        required_files = [
            'main.py',
            'face_expression_detector.py',
            'emotion_model_builder.py',
            'expression_analyzer.py',
            'config_manager.py',
            'config.json',
            'requirements.txt',
            'README.md',
            'QUICK_START.md'
        ]
        
        all_exist = True
        
        for file in required_files:
            file_path = self.project_root / file
            if file_path.exists():
                print(f"✓ {file}")
            else:
                print(f"✗ {file} (MISSING)")
                all_exist = False
        
        print()
        
        if all_exist:
            print("✓ All project files are present\n")
            return True
        else:
            print("✗ Some project files are missing\n")
            return False
    
    def test_webcam_access(self):
        """Test if webcam is accessible"""
        print("=" * 60)
        print("Testing Webcam Access")
        print("=" * 60)
        
        try:
            import cv2
            cap = cv2.VideoCapture(0)
            
            if cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                
                if ret:
                    print("✓ Webcam is accessible and working\n")
                    return True
                else:
                    print("✗ Webcam is detected but not responding\n")
                    return False
            else:
                print("✗ Webcam not found or not accessible\n")
                return False
        
        except Exception as e:
            print(f"✗ Error accessing webcam: {e}\n")
            return False
    
    def create_directories(self):
        """Create necessary directories"""
        print("=" * 60)
        print("Creating Directories")
        print("=" * 60)
        
        directories = [
            'models',
            'output',
            'data',
            'data/train',
            'data/val'
        ]
        
        for directory in directories:
            dir_path = self.project_root / directory
            try:
                dir_path.mkdir(parents=True, exist_ok=True)
                print(f"✓ {directory}/")
            except Exception as e:
                print(f"✗ Error creating {directory}/: {e}")
        
        print()
    
    def run_full_setup(self):
        """Run complete setup process"""
        print("\n")
        print("╔" + "=" * 58 + "╗")
        print("║" + " Acting AI Face Expression Detector - Setup ".center(58) + "║")
        print("╚" + "=" * 58 + "╝")
        print()
        
        steps = [
            ("Python Version Check", self.check_python_version),
            ("Create Directories", self.create_directories),
            ("Project Structure Check", self.check_project_structure),
            ("Install Dependencies", self.install_dependencies),
            ("Verify Installation", self.verify_installation),
            ("Webcam Test", self.test_webcam_access)
        ]
        
        results = {}
        
        for step_name, step_func in steps:
            results[step_name] = step_func()
            
            if step_name == "Python Version Check" and not results[step_name]:
                print("Setup cannot continue without compatible Python version")
                return False
            
            if step_name == "Project Structure Check" and not results[step_name]:
                print("Warning: Some project files are missing")
        
        # Summary
        print("=" * 60)
        print("Setup Summary")
        print("=" * 60)
        
        for step_name, result in results.items():
            status = "✓ PASS" if result else "✗ FAIL"
            print(f"{step_name:.<40} {status}")
        
        print()
        
        critical_steps = [
            "Python Version Check",
            "Project Structure Check",
            "Install Dependencies",
            "Verify Installation"
        ]
        
        critical_pass = all(results.get(step, False) for step in critical_steps)
        
        if critical_pass:
            print("✓ Setup completed successfully!\n")
            print("Next steps:")
            print("  1. Run: python main.py")
            print("  2. Select a demo option")
            print("  3. For webcam test: python main.py --mode webcam\n")
            return True
        else:
            print("✗ Setup encountered errors\n")
            print("Troubleshooting:")
            print("  1. Check Python version: python --version")
            print("  2. Try reinstalling dependencies:")
            print("     pip install --upgrade -r requirements.txt")
            print("  3. See README.md for more help\n")
            return False


def main():
    """Main entry point"""
    manager = SetupManager()
    
    print("Welcome to Acting AI Face Expression Detector Setup!\n")
    print("This script will:")
    print("  • Check your Python version")
    print("  • Verify project structure")
    print("  • Install dependencies")
    print("  • Test your setup")
    print("  • Check webcam access\n")
    
    response = input("Do you want to continue? (yes/no): ").strip().lower()
    
    if response not in ['yes', 'y']:
        print("Setup cancelled")
        sys.exit(0)
    
    print()
    success = manager.run_full_setup()
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
