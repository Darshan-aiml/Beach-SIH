# 🏖️ Beach Sediment Analyzer

An automated, low-cost system for analyzing beach sediment grain size distribution and classifying beach types using computer vision and machine learning.

## 🌟 Features

- **Automated Grain Size Analysis**: Uses watershed segmentation to detect and measure individual sand grains
- **Beach Classification**: ML-powered classification into 5 beach types (Fine Sand, Medium Sand, Coarse Sand, Pebble, Mixed Sediment)
- **Web Interface**: User-friendly Streamlit app for uploading images and viewing results
- **GPS Integration**: Optional GPS logging for field mapping
- **Comprehensive Visualizations**: Processing pipeline, statistical analysis, and geological interpretation
- **Export Capabilities**: JSON and CSV export for further analysis

## 🎯 Accuracy

- **Training Accuracy**: 100.00%
- **Cross-Validation**: 96.00% ± 1.79%
- **Real-world Performance**: 70-85% (field conditions)

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Clone the repository
git clone https://github.com/Darshan-aiml/Beach-SIH.git
cd Beach-SIH

# Create virtual environment
python3 -m venv beach_env
source beach_env/bin/activate  # On macOS/Linux
# or
beach_env\Scripts\activate     # On Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Web Application
```bash
# Launch the web interface
python launch_app.py
# or
streamlit run beach_analyzer_app.py
```

### 3. Test the System
```bash
# Run system tests
python test_system.py

# Run demo with synthetic data
python run_demo.py

# Evaluate model accuracy
python evaluate_accuracy.py
```

## 📱 Web Interface

The Streamlit web app provides:

1. **Image Upload**: Drag and drop beach images
2. **Real-time Analysis**: Automated grain detection and measurement
3. **Interactive Results**: Multiple visualization tabs
4. **Export Options**: Download results as JSON/CSV
5. **Calibration Settings**: Adjust pixel-to-mm ratio

### Screenshots

Upload your beach images and get instant analysis:
- Processing pipeline visualization
- Grain size distribution charts
- Beach type classification with confidence scores
- Geological interpretation

## 🔬 Technical Details

### Machine Learning Model
- **Algorithm**: Random Forest Classifier (100 trees)
- **Features**: 6 statistical measures from grain size distribution
- **Training**: Synthetic data based on Wentworth grain size scale
- **Classes**: 5 beach types with probability estimates

### Image Processing Pipeline
1. **Preprocessing**: CLAHE enhancement, denoising
2. **Segmentation**: Watershed algorithm for grain detection
3. **Measurement**: Equivalent diameter calculation
4. **Classification**: Wentworth scale grain size classification

### Feature Importance
1. **Median Size** (22.7%): Most reliable grain size measure
2. **Max Size** (20.4%): Captures largest grains
3. **Mean Size** (17.1%): Primary classification criterion
4. **Std Size** (15.3%): Measures variability
5. **Min Size** (13.6%): Captures smallest grains
6. **Sorting** (10.9%): Geological sorting coefficient

## 📊 Usage Examples

### Command Line Analysis
```python
from src.main import BeachMappingSystem

# Initialize system
system = BeachMappingSystem()
system.initialize()

# Analyze image
result = system.capture_and_analyze("path/to/beach_image.jpg")
```

### Batch Processing
```python
# Analyze multiple images
system.batch_analyze("path/to/image_directory/")
```

## 🗂️ Project Structure

```
Beach-SIH/
├── src/
│   ├── image_processing/     # Grain analysis algorithms
│   ├── classification/       # ML beach classification
│   ├── gps_handler/         # GPS integration
│   └── utils/               # Mapping and utilities
├── notebooks/               # Jupyter analysis notebooks
├── data/                   # Sample data and results
├── beach_analyzer_app.py   # Streamlit web interface
├── run_demo.py            # Command line demo
├── test_system.py         # System tests
└── requirements.txt       # Dependencies
```

## 🛠️ Hardware Requirements

### Minimum Setup
- Camera: Smartphone camera, USB webcam, or Raspberry Pi camera
- Processing: Laptop or Raspberry Pi 4+
- Optional: USB GPS receiver for field mapping

### Recommended Setup
- High-resolution camera (>5MP)
- Consistent lighting or LED ring light
- Tripod or stable mounting
- GPS receiver for accurate positioning

## 📈 Performance Expectations

| Condition | Expected Accuracy |
|-----------|------------------|
| Laboratory (controlled lighting) | 80-90% |
| Field (good conditions) | 70-80% |
| Field (variable conditions) | 60-75% |
| Complex mixed sediments | 50-70% |

## 🔧 Calibration

The system requires calibration of the pixel-to-mm ratio based on:
- Camera resolution
- Distance to sediment surface
- Lens characteristics

Use a ruler or coin in the image for reference scaling.

## 📚 Scientific Background

Based on the **Wentworth grain size scale**:
- **Silt/Clay**: <0.063 mm
- **Very Fine Sand**: 0.063-0.125 mm
- **Fine Sand**: 0.125-0.25 mm
- **Medium Sand**: 0.25-0.5 mm
- **Coarse Sand**: 0.5-1.0 mm
- **Very Coarse Sand**: 1.0-2.0 mm
- **Granule**: 2.0-4.0 mm
- **Pebble**: 4.0-64 mm

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Wentworth grain size classification system
- OpenCV and scikit-image communities
- Streamlit for the web framework
- scikit-learn for machine learning tools

## 📞 Contact

For questions or support, please open an issue on GitHub or contact the development team.

---

**Built for Smart India Hackathon (SIH) - Automated Beach Sediment Analysis**