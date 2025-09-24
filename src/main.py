import cv2
import numpy as np
import json
import os
from datetime import datetime
import matplotlib.pyplot as plt

from image_processing.grain_analyzer import GrainAnalyzer
from gps_handler.gps_logger import GPSLogger, MockGPSLogger
from classification.beach_classifier import BeachClassifier

class BeachMappingSystem:
    """Main system for automated beach sediment mapping"""
    
    def __init__(self, use_mock_gps=True):
        self.grain_analyzer = GrainAnalyzer()
        self.gps_logger = MockGPSLogger() if use_mock_gps else GPSLogger()
        self.beach_classifier = BeachClassifier()
        
        # Create data directories
        os.makedirs('data/results', exist_ok=True)
        os.makedirs('data/images', exist_ok=True)
        
        self.results = []
    
    def initialize(self):
        """Initialize the system"""
        print("Initializing Beach Mapping System...")
        
        # Connect GPS
        if not self.gps_logger.connect():
            print("Warning: GPS connection failed, using mock data")
            self.gps_logger = MockGPSLogger()
            self.gps_logger.connect()
        
        # Train classifier
        accuracy = self.beach_classifier.train()
        print(f"Beach classifier trained with {accuracy:.2%} accuracy")
        
        print("System ready!")
    
    def capture_and_analyze(self, image_path=None, camera_id=0):
        """Capture image and perform analysis"""
        if image_path:
            # Load existing image
            image = cv2.imread(image_path)
            if image is None:
                print(f"Could not load image: {image_path}")
                return None
        else:
            # Capture from camera
            cap = cv2.VideoCapture(camera_id)
            ret, image = cap.read()
            cap.release()
            
            if not ret:
                print("Failed to capture image from camera")
                return None
        
        # Get GPS position
        gps_data = self.gps_logger.get_position()
        
        # Analyze image
        print("Processing image...")
        processed = self.grain_analyzer.preprocess_image(image)
        markers = self.grain_analyzer.segment_grains(processed)
        grain_sizes = self.grain_analyzer.measure_grains(markers)
        
        # Calculate statistics
        stats = self.grain_analyzer.analyze_distribution(grain_sizes)
        
        # Classify beach type
        classification = self.beach_classifier.classify(stats)
        
        # Compile results
        result = {
            'timestamp': datetime.now().isoformat(),
            'gps': gps_data,
            'grain_stats': stats,
            'classification': classification,
            'grain_count': len(grain_sizes),
            'image_path': image_path
        }
        
        self.results.append(result)
        
        # Display results
        self.display_results(result, image, markers)
        
        return result
    
    def display_results(self, result, original_image, segmented_markers):
        """Display analysis results"""
        print("\n" + "="*50)
        print("BEACH ANALYSIS RESULTS")
        print("="*50)
        
        if result['gps']:
            print(f"Location: {result['gps']['latitude']:.6f}, {result['gps']['longitude']:.6f}")
        
        stats = result['grain_stats']
        if stats:
            print(f"Grain Count: {result['grain_count']}")
            print(f"Mean Size: {stats['mean_size']:.3f} mm")
            print(f"Median Size: {stats['median_size']:.3f} mm")
            print(f"Dominant Class: {stats['dominant_class']}")
            print(f"Sorting: {stats['sorting']:.2f}")
        
        classification = result['classification']
        print(f"Beach Type: {classification['beach_type']}")
        print(f"Confidence: {classification['confidence']:.2%}")
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Segmented grains
        axes[1].imshow(segmented_markers, cmap='nipy_spectral')
        axes[1].set_title('Segmented Grains')
        axes[1].axis('off')
        
        # Grain size histogram
        if len(result['grain_stats']) > 0 and 'grain_sizes' in locals():
            axes[2].hist(grain_sizes, bins=20, alpha=0.7, edgecolor='black')
            axes[2].set_xlabel('Grain Size (mm)')
            axes[2].set_ylabel('Frequency')
            axes[2].set_title('Grain Size Distribution')
        
        plt.tight_layout()
        plt.show()
    
    def save_results(self, filename=None):
        """Save analysis results to JSON"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"data/results/beach_analysis_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        print(f"Results saved to {filename}")
    
    def batch_analyze(self, image_directory):
        """Analyze multiple images in a directory"""
        image_files = [f for f in os.listdir(image_directory) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        print(f"Found {len(image_files)} images to analyze")
        
        for i, image_file in enumerate(image_files):
            print(f"\nAnalyzing image {i+1}/{len(image_files)}: {image_file}")
            image_path = os.path.join(image_directory, image_file)
            self.capture_and_analyze(image_path)
        
        self.save_results()

def main():
    """Main function to run the beach mapping system"""
    system = BeachMappingSystem(use_mock_gps=True)
    system.initialize()
    
    print("\nBeach Mapping System Menu:")
    print("1. Analyze single image")
    print("2. Capture from camera")
    print("3. Batch analyze directory")
    print("4. Save results")
    print("5. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == '1':
            image_path = input("Enter image path: ").strip()
            if os.path.exists(image_path):
                system.capture_and_analyze(image_path)
            else:
                print("Image file not found!")
        
        elif choice == '2':
            system.capture_and_analyze()
        
        elif choice == '3':
            directory = input("Enter directory path: ").strip()
            if os.path.exists(directory):
                system.batch_analyze(directory)
            else:
                print("Directory not found!")
        
        elif choice == '4':
            system.save_results()
        
        elif choice == '5':
            print("Goodbye!")
            break
        
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()