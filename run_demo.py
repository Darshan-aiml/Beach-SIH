#!/usr/bin/env python3
"""
Run the beach analysis demo without Jupyter notebook
"""

import sys
import os
sys.path.append('src')

import cv2
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from collections import Counter

from image_processing.grain_analyzer import GrainAnalyzer
from classification.beach_classifier import BeachClassifier
from gps_handler.gps_logger import MockGPSLogger

def main():
    print("🏖️  Beach Sediment Analysis Demo")
    print("=" * 50)
    
    # Initialize Components
    print("Initializing system...")
    analyzer = GrainAnalyzer(pixel_to_mm_ratio=0.1)
    classifier = BeachClassifier()
    classifier.train()
    print("✅ System initialized successfully!")
    
    # Create synthetic beach image for demo
    print("\nCreating synthetic beach image for demo...")
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    
    # Add sand grains of various sizes
    for _ in range(50):
        x, y = np.random.randint(50, 350, 2)
        radius = np.random.randint(3, 12)
        color = np.random.randint(150, 255, 3).tolist()
        cv2.circle(img, (x, y), radius, color, -1)
    
    # Add some noise for realism
    noise = np.random.randint(0, 30, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    
    # Save the synthetic image
    os.makedirs('data/demo_output', exist_ok=True)
    cv2.imwrite('data/demo_output/synthetic_beach.jpg', img)
    print("✅ Synthetic beach image created")
    
    # Image Processing Pipeline
    print("\nProcessing image...")
    
    # Step 1: Preprocess image
    processed = analyzer.preprocess_image(img)
    
    # Step 2: Segment grains
    markers = analyzer.segment_grains(processed)
    
    # Step 3: Measure grain sizes
    grain_sizes = analyzer.measure_grains(markers)
    
    print(f"✅ Detected {len(grain_sizes)} grains")
    
    # Statistical Analysis
    stats = analyzer.analyze_distribution(grain_sizes)
    
    # Beach Classification
    classification = classifier.classify(stats)
    
    # Create visualization plots
    print("\nGenerating visualization plots...")
    
    # Create processing pipeline visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Row 1: Processing steps
    axes[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Original Beach Image')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(processed, cmap='gray')
    axes[0, 1].set_title('Preprocessed Image')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(markers, cmap='nipy_spectral')
    axes[0, 2].set_title('Segmented Grains')
    axes[0, 2].axis('off')
    
    # Row 2: Analysis results
    if len(grain_sizes) > 0:
        # Grain size histogram
        axes[1, 0].hist(grain_sizes, bins=15, alpha=0.7, edgecolor='black', color='skyblue')
        axes[1, 0].set_xlabel('Grain Size (mm)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Grain Size Distribution')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Grain size classes pie chart
        grain_classes = [analyzer.classify_grain_size(size) for size in grain_sizes]
        class_counts = Counter(grain_classes)
        
        colors = ['gold', 'lightcoral', 'lightskyblue', 'lightgreen', 'plum']
        axes[1, 1].pie(class_counts.values(), labels=class_counts.keys(), 
                       autopct='%1.1f%%', colors=colors[:len(class_counts)])
        axes[1, 1].set_title('Grain Size Classes')
        
        # Beach classification probabilities
        beach_types = list(classification['all_probabilities'].keys())
        probabilities = list(classification['all_probabilities'].values())
        
        bars = axes[1, 2].bar(range(len(beach_types)), probabilities, 
                             color=['yellow', 'orange', 'red', 'purple', 'blue'])
        axes[1, 2].set_xlabel('Beach Type')
        axes[1, 2].set_ylabel('Probability')
        axes[1, 2].set_title('Beach Classification Probabilities')
        axes[1, 2].set_xticks(range(len(beach_types)))
        axes[1, 2].set_xticklabels([bt.replace(' Beach', '') for bt in beach_types], rotation=45)
        axes[1, 2].grid(True, alpha=0.3)
        
        # Highlight the predicted class
        max_idx = probabilities.index(max(probabilities))
        bars[max_idx].set_color('darkgreen')
        bars[max_idx].set_alpha(0.8)
    else:
        for i in range(3):
            axes[1, i].text(0.5, 0.5, 'No grains detected', ha='center', va='center')
            axes[1, i].set_title(f'Analysis {i+1}')
    
    plt.tight_layout()
    plt.savefig('data/demo_output/analysis_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n" + "=" * 40)
    print("GRAIN SIZE STATISTICS")
    print("=" * 40)
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"{key.replace('_', ' ').title()}: {value:.3f}")
        else:
            print(f"{key.replace('_', ' ').title()}: {value}")
    
    print("\n" + "=" * 40)
    print("BEACH CLASSIFICATION RESULTS")
    print("=" * 40)
    print(f"Beach Type: {classification['beach_type']}")
    print(f"Confidence: {classification['confidence']:.1%}")
    
    print("\nAll Probabilities:")
    for beach_type, prob in classification['all_probabilities'].items():
        print(f"  {beach_type}: {prob:.1%}")
    
    # Grain Size Classification
    if len(grain_sizes) > 0:
        grain_classes = [analyzer.classify_grain_size(size) for size in grain_sizes]
        class_counts = Counter(grain_classes)
        
        print("\n" + "=" * 40)
        print("GRAIN SIZE CLASS DISTRIBUTION")
        print("=" * 40)
        for grain_class, count in class_counts.items():
            percentage = (count / len(grain_sizes)) * 100
            print(f"{grain_class}: {count} grains ({percentage:.1f}%)")
    
    # Summary Report
    print("\n" + "=" * 50)
    print("BEACH SEDIMENT ANALYSIS REPORT")
    print("=" * 50)
    print(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total Grains Analyzed: {len(grain_sizes)}")
    
    if stats:
        print(f"\nGrain Size Statistics:")
        print(f"  Mean Size: {stats['mean_size']:.3f} mm")
        print(f"  Median Size: {stats['median_size']:.3f} mm")
        print(f"  Standard Deviation: {stats['std_size']:.3f} mm")
        print(f"  Size Range: {stats['min_size']:.3f} - {stats['max_size']:.3f} mm")
        print(f"  Sorting Coefficient: {stats['sorting']:.2f}")
        print(f"  Dominant Grain Class: {stats['dominant_class']}")
    
    print(f"\nBeach Classification:")
    print(f"  Beach Type: {classification['beach_type']}")
    print(f"  Classification Confidence: {classification['confidence']:.1%}")
    
    # Interpretation
    print(f"\nInterpretation:")
    if stats['sorting'] < 2.0:
        print("  - Well to moderately sorted sediment")
        print("  - Indicates consistent wave energy environment")
    elif stats['sorting'] < 3.0:
        print("  - Poorly sorted sediment")
        print("  - Indicates variable energy environment")
    else:
        print("  - Very poorly sorted sediment")
        print("  - Indicates mixed sources or low energy environment")
    
    # Create a summary visualization
    print("\nCreating summary visualization...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    
    # Grain size statistics
    stat_names = ['Mean', 'Median', 'Std Dev', 'Min', 'Max']
    stat_values = [stats['mean_size'], stats['median_size'], stats['std_size'], 
                   stats['min_size'], stats['max_size']]
    
    bars1 = ax1.bar(stat_names, stat_values, color='lightblue', edgecolor='navy')
    ax1.set_title('Grain Size Statistics (mm)')
    ax1.set_ylabel('Size (mm)')
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars1, stat_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.2f}', ha='center', va='bottom')
    
    # Wentworth scale comparison
    wentworth_boundaries = [0.063, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
    wentworth_labels = ['Very Fine\nSand', 'Fine\nSand', 'Medium\nSand', 
                       'Coarse\nSand', 'Very Coarse\nSand', 'Granule', 'Pebble']
    
    ax2.barh(range(len(wentworth_labels)), wentworth_boundaries, 
             color='lightgreen', alpha=0.7, edgecolor='darkgreen')
    ax2.axvline(stats['median_size'], color='red', linestyle='--', linewidth=2, 
                label=f'Sample Median: {stats["median_size"]:.2f} mm')
    ax2.set_yticks(range(len(wentworth_labels)))
    ax2.set_yticklabels(wentworth_labels)
    ax2.set_xlabel('Grain Size (mm)')
    ax2.set_title('Wentworth Scale Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Beach type confidence
    beach_types_short = [bt.replace(' Beach', '') for bt in classification['all_probabilities'].keys()]
    confidences = list(classification['all_probabilities'].values())
    
    colors = ['gold', 'orange', 'red', 'purple', 'blue']
    bars3 = ax3.bar(beach_types_short, confidences, color=colors)
    ax3.set_title('Beach Classification Confidence')
    ax3.set_ylabel('Probability')
    ax3.set_xticklabels(beach_types_short, rotation=45)
    ax3.grid(True, alpha=0.3)
    
    # Highlight predicted class
    max_idx = confidences.index(max(confidences))
    bars3[max_idx].set_color('darkgreen')
    bars3[max_idx].set_alpha(0.8)
    
    # Sorting interpretation
    sorting_categories = ['Well Sorted\n(<1.5)', 'Moderately\nSorted\n(1.5-2.0)', 
                         'Poorly\nSorted\n(2.0-4.0)', 'Very Poorly\nSorted\n(>4.0)']
    sorting_ranges = [1.5, 2.0, 4.0, 6.0]
    current_sorting = stats['sorting']
    
    # Color bars based on current sorting
    bar_colors = ['lightblue'] * 4
    if current_sorting < 1.5:
        bar_colors[0] = 'darkgreen'
    elif current_sorting < 2.0:
        bar_colors[1] = 'darkgreen'
    elif current_sorting < 4.0:
        bar_colors[2] = 'darkgreen'
    else:
        bar_colors[3] = 'darkgreen'
    
    ax4.bar(sorting_categories, sorting_ranges, color=bar_colors, alpha=0.7, edgecolor='black')
    ax4.axhline(current_sorting, color='red', linestyle='--', linewidth=2,
                label=f'Sample Sorting: {current_sorting:.2f}')
    ax4.set_title('Sediment Sorting Classification')
    ax4.set_ylabel('Sorting Coefficient')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/demo_output/summary_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n" + "=" * 50)
    print("✅ Demo completed successfully!")
    print("📊 Plots displayed and saved to 'data/demo_output/'")
    print("📁 Generated files:")
    print("   - synthetic_beach.jpg (original image)")
    print("   - analysis_results.png (processing pipeline)")
    print("   - summary_analysis.png (statistical summary)")

if __name__ == "__main__":
    main()