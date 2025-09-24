#!/usr/bin/env python3
"""
Test script for the Beach Mapping System
"""

import os
import sys
import cv2
import numpy as np

# Add src to path
sys.path.append('src')

from image_processing.grain_analyzer import GrainAnalyzer
from classification.beach_classifier import BeachClassifier
from gps_handler.gps_logger import MockGPSLogger

def test_grain_analyzer():
    """Test the grain analyzer with a synthetic image"""
    print("Testing Grain Analyzer...")
    
    # Create a synthetic test image with circles (grains)
    img = np.zeros((400, 400), dtype=np.uint8)
    
    # Add some "grains" as circles
    cv2.circle(img, (100, 100), 20, 255, -1)  # Large grain
    cv2.circle(img, (200, 150), 15, 255, -1)  # Medium grain
    cv2.circle(img, (300, 200), 10, 255, -1)  # Small grain
    cv2.circle(img, (150, 300), 25, 255, -1)  # Large grain
    cv2.circle(img, (250, 350), 12, 255, -1)  # Medium grain
    
    # Add some noise
    noise = np.random.randint(0, 50, (400, 400), dtype=np.uint8)
    img = cv2.add(img, noise)
    
    # Test analyzer
    analyzer = GrainAnalyzer(pixel_to_mm_ratio=0.1)
    
    processed = analyzer.preprocess_image(img)
    markers = analyzer.segment_grains(processed)
    grain_sizes = analyzer.measure_grains(markers)
    stats = analyzer.analyze_distribution(grain_sizes)
    
    print(f"Found {len(grain_sizes)} grains")
    print(f"Mean size: {stats.get('mean_size', 0):.3f} mm")
    print(f"Dominant class: {stats.get('dominant_class', 'Unknown')}")
    
    return stats

def test_beach_classifier():
    """Test the beach classifier"""
    print("\nTesting Beach Classifier...")
    
    classifier = BeachClassifier()
    accuracy = classifier.train()
    print(f"Training accuracy: {accuracy:.2%}")
    
    # Test with different grain size scenarios
    test_cases = [
        {'mean_size': 0.18, 'median_size': 0.17, 'std_size': 0.03, 'sorting': 1.5, 'min_size': 0.1, 'max_size': 0.25},  # Fine sand
        {'mean_size': 1.2, 'median_size': 1.1, 'std_size': 0.4, 'sorting': 2.1, 'min_size': 0.5, 'max_size': 2.0},   # Coarse sand
        {'mean_size': 8.5, 'median_size': 7.8, 'std_size': 3.2, 'sorting': 3.2, 'min_size': 2.0, 'max_size': 20.0}   # Pebble
    ]
    
    for i, test_stats in enumerate(test_cases):
        result = classifier.classify(test_stats)
        print(f"Test case {i+1}: {result['beach_type']} (confidence: {result['confidence']:.2%})")
    
    return classifier

def test_gps_logger():
    """Test the GPS logger"""
    print("\nTesting GPS Logger...")
    
    gps = MockGPSLogger()
    gps.connect()
    
    for i in range(3):
        position = gps.get_position()
        if position:
            print(f"Position {i+1}: {position['latitude']:.6f}, {position['longitude']:.6f}")
    
    return gps

def test_full_system():
    """Test the complete system integration"""
    print("\nTesting Full System Integration...")
    
    # Import main system
    from main import BeachMappingSystem
    
    # Create system
    system = BeachMappingSystem(use_mock_gps=True)
    system.initialize()
    
    # Test with synthetic image
    test_image = np.zeros((300, 300, 3), dtype=np.uint8)
    
    # Add some colored "sand grains"
    for _ in range(20):
        x, y = np.random.randint(50, 250, 2)
        radius = np.random.randint(5, 15)
        color = np.random.randint(100, 255, 3).tolist()
        cv2.circle(test_image, (x, y), radius, color, -1)
    
    # Save test image
    os.makedirs('data/test_images', exist_ok=True)
    test_image_path = 'data/test_images/synthetic_beach.jpg'
    cv2.imwrite(test_image_path, test_image)
    
    # Analyze the test image
    result = system.capture_and_analyze(test_image_path)
    
    if result:
        print("System test completed successfully!")
        return True
    else:
        print("System test failed!")
        return False

def main():
    """Run all tests"""
    print("="*60)
    print("BEACH MAPPING SYSTEM - TEST SUITE")
    print("="*60)
    
    try:
        # Test individual components
        grain_stats = test_grain_analyzer()
        classifier = test_beach_classifier()
        gps = test_gps_logger()
        
        # Test full system
        success = test_full_system()
        
        print("\n" + "="*60)
        if success:
            print("ALL TESTS PASSED! ✅")
            print("The Beach Mapping System is ready to use.")
        else:
            print("SOME TESTS FAILED! ❌")
            print("Please check the error messages above.")
        print("="*60)
        
    except Exception as e:
        print(f"\nTest failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()