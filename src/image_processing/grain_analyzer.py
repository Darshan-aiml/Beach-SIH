import cv2
import numpy as np
from skimage import measure, segmentation, filters
from scipy import ndimage
import matplotlib.pyplot as plt

class GrainAnalyzer:
    """Analyzes sediment grain size from beach images"""
    
    def __init__(self, pixel_to_mm_ratio=None):
        self.pixel_to_mm_ratio = pixel_to_mm_ratio or 0.1  # Default: 10 pixels = 1mm
        
    def preprocess_image(self, image):
        """Preprocess image for grain analysis"""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # Enhance contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        
        # Denoise
        denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        return denoised
    
    def segment_grains(self, image):
        """Segment individual grains using improved watershed algorithm"""
        # Apply adaptive Gaussian blur based on image size
        blur_size = max(3, min(9, int(image.shape[0] / 100)))
        if blur_size % 2 == 0:
            blur_size += 1
        blurred = cv2.GaussianBlur(image, (blur_size, blur_size), 0)
        
        # Use adaptive thresholding for better results with varying lighting
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, 2)
        
        # Invert if needed (grains should be white)
        if np.mean(binary) > 127:
            binary = cv2.bitwise_not(binary)
        
        # Remove noise with adaptive kernel size
        kernel_size = max(2, int(image.shape[0] / 200))
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Find sure background area
        sure_bg = cv2.dilate(opening, kernel, iterations=2)
        
        # Find sure foreground area with adaptive threshold
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        # Use lower threshold for fine sand detection
        threshold_factor = 0.4 if np.mean(dist_transform) < 10 else 0.6
        _, sure_fg = cv2.threshold(dist_transform, threshold_factor*dist_transform.max(), 255, 0)
        
        # Find unknown region
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        
        # Marker labelling
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        # Apply watershed
        img_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(img_color, markers)
        
        return markers
    
    def measure_grains(self, markers):
        """Measure grain sizes from segmented image with improved accuracy"""
        grain_sizes = []
        
        # Get unique labels (excluding background)
        labels = np.unique(markers)
        labels = labels[labels > 1]  # Remove background (0) and boundary (-1)
        
        # Adaptive minimum area based on image size
        min_area = max(5, int(markers.shape[0] * markers.shape[1] / 50000))
        
        for label in labels:
            # Create mask for current grain
            mask = (markers == label).astype(np.uint8)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Get the largest contour (main grain)
                contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(contour)
                
                if area > min_area:  # Adaptive noise filtering
                    # Use multiple size measurements for better accuracy
                    
                    # Method 1: Equivalent diameter (area-based)
                    diameter_area = 2 * np.sqrt(area / np.pi)
                    
                    # Method 2: Average of major and minor axis
                    if len(contour) >= 5:
                        ellipse = cv2.fitEllipse(contour)
                        major_axis = max(ellipse[1])
                        minor_axis = min(ellipse[1])
                        diameter_ellipse = (major_axis + minor_axis) / 2
                    else:
                        diameter_ellipse = diameter_area
                    
                    # Method 3: Minimum enclosing circle
                    (x, y), radius = cv2.minEnclosingCircle(contour)
                    diameter_circle = 2 * radius
                    
                    # Weighted average of methods (area-based is most reliable)
                    diameter_pixels = (0.5 * diameter_area + 0.3 * diameter_ellipse + 0.2 * diameter_circle)
                    
                    # Convert to mm
                    diameter_mm = diameter_pixels * self.pixel_to_mm_ratio
                    
                    # Sanity check - reject unrealistic sizes
                    if 0.01 <= diameter_mm <= 100:  # 0.01mm to 100mm range
                        grain_sizes.append(diameter_mm)
        
        return np.array(grain_sizes)
    
    def classify_grain_size(self, diameter_mm):
        """Classify grain size according to Wentworth scale"""
        if diameter_mm >= 64:
            return "Cobble"
        elif diameter_mm >= 4:
            return "Pebble"
        elif diameter_mm >= 2:
            return "Granule"
        elif diameter_mm >= 1:
            return "Very Coarse Sand"
        elif diameter_mm >= 0.5:
            return "Coarse Sand"
        elif diameter_mm >= 0.25:
            return "Medium Sand"
        elif diameter_mm >= 0.125:
            return "Fine Sand"
        elif diameter_mm >= 0.063:
            return "Very Fine Sand"
        else:
            return "Silt/Clay"
    
    def analyze_distribution(self, grain_sizes):
        """Analyze grain size distribution statistics"""
        if len(grain_sizes) == 0:
            return {}
            
        stats = {
            'mean_size': np.mean(grain_sizes),
            'median_size': np.median(grain_sizes),
            'std_size': np.std(grain_sizes),
            'min_size': np.min(grain_sizes),
            'max_size': np.max(grain_sizes),
            'count': len(grain_sizes)
        }
        
        # Classify dominant grain type
        stats['dominant_class'] = self.classify_grain_size(stats['median_size'])
        
        # Calculate sorting (Folk & Ward method approximation)
        p16 = np.percentile(grain_sizes, 16)
        p84 = np.percentile(grain_sizes, 84)
        stats['sorting'] = np.sqrt(p84 / p16)
        
        return stats