#!/usr/bin/env python3
"""
Test the beach analyzer with real beach images
"""

import sys
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

sys.path.append('src')

from image_processing.grain_analyzer import GrainAnalyzer
from classification.beach_classifier import BeachClassifier

def test_image(image_path, pixel_to_mm_ratio=0.05):
    """Test a single beach image"""
    print(f"\n🔬 Analyzing: {os.path.basename(image_path)}")
    print("=" * 50)
    
    # Initialize system
    analyzer = GrainAnalyzer(pixel_to_mm_ratio=pixel_to_mm_ratio)
    classifier = BeachClassifier()
    classifier.train()
    
    # Load and process image
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Could not load image: {image_path}")
        return None
    
    # Process image
    processed = analyzer.preprocess_image(image)
    markers = analyzer.segment_grains(processed)
    grain_sizes = analyzer.measure_grains(markers)
    
    # Calculate statistics
    stats = analyzer.analyze_distribution(grain_sizes)
    classification = classifier.classify(stats)
    
    # Display results
    print(f"📊 Grains detected: {len(grain_sizes)}")
    
    if stats:
        print(f"📏 Mean grain size: {stats['mean_size']:.3f} mm")
        print(f"📏 Median grain size: {stats['median_size']:.3f} mm")
        print(f"📏 Size range: {stats['min_size']:.3f} - {stats['max_size']:.3f} mm")
        print(f"📏 Sorting coefficient: {stats['sorting']:.2f}")
        print(f"🏖️  Dominant class: {stats['dominant_class']}")
    
    print(f"🎯 Beach type: {classification['beach_type']}")
    print(f"🎯 Confidence: {classification['confidence']:.1%}")
    
    # Visual assessment
    print(f"\n🔍 Visual Assessment:")
    if stats['mean_size'] < 0.25:
        print("   Expected: Fine to Medium Sand")
    elif stats['mean_size'] < 1.0:
        print("   Expected: Medium to Coarse Sand")
    elif stats['mean_size'] < 4.0:
        print("   Expected: Very Coarse Sand to Granule")
    else:
        print("   Expected: Pebble")
    
    return {
        'image_path': image_path,
        'grain_count': len(grain_sizes),
        'stats': stats,
        'classification': classification
    }

def main():
    """Test with different calibration settings"""
    print("🏖️  Beach Image Analysis Test")
    print("=" * 60)
    
    # Test images directory
    test_dir = "data/test_images"
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
        print(f"📁 Created {test_dir} directory")
        print("   Place your beach images here and run again")
        return
    
    # Find image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    
    for file in os.listdir(test_dir):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(os.path.join(test_dir, file))
    
    if not image_files:
        print(f"❌ No images found in {test_dir}")
        print("   Supported formats: JPG, PNG, BMP")
        return
    
    print(f"📸 Found {len(image_files)} images to analyze")
    
    # Test with different calibration ratios
    calibration_ratios = [0.02, 0.05, 0.1, 0.2]  # Different mm/pixel ratios
    
    results = []
    
    for image_path in image_files:
        print(f"\n{'='*60}")
        print(f"📸 Testing: {os.path.basename(image_path)}")
        print(f"{'='*60}")
        
        for i, ratio in enumerate(calibration_ratios):
            print(f"\n🔧 Calibration {i+1}: {ratio} mm/pixel ({1/ratio:.0f} pixels/mm)")
            result = test_image(image_path, ratio)
            if result:
                result['calibration'] = ratio
                results.append(result)
    
    # Summary
    print(f"\n{'='*60}")
    print("📋 ANALYSIS SUMMARY")
    print(f"{'='*60}")
    
    for result in results:
        print(f"\n📸 {os.path.basename(result['image_path'])}")
        print(f"   Calibration: {result['calibration']} mm/pixel")
        print(f"   Grains: {result['grain_count']}")
        print(f"   Beach Type: {result['classification']['beach_type']}")
        print(f"   Confidence: {result['classification']['confidence']:.1%}")
        if result['stats']:
            print(f"   Mean Size: {result['stats']['mean_size']:.3f} mm")

if __name__ == "__main__":
    main()