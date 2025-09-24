#!/usr/bin/env python3
"""
Launch the Beach Sediment Analyzer Web App
"""

import subprocess
import sys
import os

def main():
    print("🏖️  Launching Beach Sediment Analyzer Web App...")
    print("=" * 50)
    
    # Check if we're in the virtual environment
    if not hasattr(sys, 'real_prefix') and not (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("⚠️  Warning: Not in virtual environment")
        print("Run: source beach_env/bin/activate")
        print("Then: python launch_app.py")
        return
    
    # Launch Streamlit app
    try:
        print("🚀 Starting web server...")
        print("📱 The app will open in your browser automatically")
        print("🔗 Or visit: http://localhost:8501")
        print("\n💡 To stop the app, press Ctrl+C")
        print("=" * 50)
        
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "beach_analyzer_app.py",
            "--server.port", "8501",
            "--server.address", "localhost"
        ])
        
    except KeyboardInterrupt:
        print("\n👋 App stopped by user")
    except Exception as e:
        print(f"❌ Error launching app: {e}")

if __name__ == "__main__":
    main()