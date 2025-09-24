#!/usr/bin/env python3
"""
Setup script for Beach Mapping System
"""

import os
import subprocess
import sys

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def create_directories():
    """Create necessary directories"""
    directories = [
        'data/sample_images',
        'data/results',
        'data/test_images',
        'models'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 Created directory: {directory}")

def run_tests():
    """Run system tests"""
    print("\nRunning system tests...")
    try:
        subprocess.check_call([sys.executable, "test_system.py"])
        return True
    except subprocess.CalledProcessError:
        return False

def main():
    """Main setup function"""
    print("🏖️  Beach Mapping System Setup")
    print("=" * 40)
    
    # Create directories
    create_directories()
    
    # Install requirements
    if not install_requirements():
        print("Setup failed. Please install requirements manually.")
        return False
    
    # Run tests
    if run_tests():
        print("\n✅ Setup completed successfully!")
        print("\nNext steps:")
        print("1. Place your beach images in data/sample_images/")
        print("2. Run: python src/main.py")
        print("3. Or use the Jupyter notebook: notebooks/beach_analysis_demo.ipynb")
    else:
        print("\n⚠️  Setup completed with test failures.")
        print("The system may still work, but please check the error messages.")
    
    return True

if __name__ == "__main__":
    main()