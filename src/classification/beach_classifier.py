import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

class BeachClassifier:
    """Classify beach type based on grain size statistics"""
    
    def __init__(self):
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        
        # Beach type definitions based on grain size
        self.beach_types = {
            0: "Fine Sand Beach",
            1: "Medium Sand Beach", 
            2: "Coarse Sand Beach",
            3: "Pebble Beach",
            4: "Mixed Sediment Beach"
        }
    
    def extract_features(self, grain_stats):
        """Extract features for classification"""
        if not grain_stats:
            return np.array([0, 0, 0, 0, 0, 0]).reshape(1, -1)
            
        features = [
            grain_stats.get('mean_size', 0),
            grain_stats.get('median_size', 0),
            grain_stats.get('std_size', 0),
            grain_stats.get('sorting', 1),
            grain_stats.get('min_size', 0),
            grain_stats.get('max_size', 0)
        ]
        
        return np.array(features).reshape(1, -1)
    
    def create_training_data(self):
        """Create synthetic training data based on known beach characteristics"""
        np.random.seed(42)  # For reproducible results
        
        # Fine sand beaches (0.063-0.25mm) - Wentworth scale
        fine_sand_mean = np.random.normal(0.15, 0.02, 100)  # More samples
        fine_sand_median = fine_sand_mean * np.random.normal(1.0, 0.1, 100)
        fine_sand_std = fine_sand_mean * np.random.uniform(0.2, 0.4, 100)
        fine_sand_sorting = np.random.uniform(1.0, 1.8, 100)  # Well to moderately sorted
        fine_sand_min = fine_sand_mean * np.random.uniform(0.4, 0.7, 100)
        fine_sand_max = fine_sand_mean * np.random.uniform(1.5, 2.5, 100)
        fine_sand = np.column_stack([fine_sand_mean, fine_sand_median, fine_sand_std, 
                                   fine_sand_sorting, fine_sand_min, fine_sand_max])
        
        # Medium sand beaches (0.25-0.5mm)
        medium_sand_mean = np.random.normal(0.35, 0.05, 100)
        medium_sand_median = medium_sand_mean * np.random.normal(1.0, 0.1, 100)
        medium_sand_std = medium_sand_mean * np.random.uniform(0.25, 0.5, 100)
        medium_sand_sorting = np.random.uniform(1.3, 2.2, 100)  # Moderately sorted
        medium_sand_min = medium_sand_mean * np.random.uniform(0.5, 0.8, 100)
        medium_sand_max = medium_sand_mean * np.random.uniform(1.8, 3.0, 100)
        medium_sand = np.column_stack([medium_sand_mean, medium_sand_median, medium_sand_std,
                                     medium_sand_sorting, medium_sand_min, medium_sand_max])
        
        # Coarse sand beaches (0.5-2mm)
        coarse_sand_mean = np.random.normal(1.0, 0.3, 100)
        coarse_sand_median = coarse_sand_mean * np.random.normal(1.0, 0.15, 100)
        coarse_sand_std = coarse_sand_mean * np.random.uniform(0.3, 0.6, 100)
        coarse_sand_sorting = np.random.uniform(1.8, 3.0, 100)  # Poorly sorted
        coarse_sand_min = coarse_sand_mean * np.random.uniform(0.3, 0.6, 100)
        coarse_sand_max = coarse_sand_mean * np.random.uniform(2.0, 4.0, 100)
        coarse_sand = np.column_stack([coarse_sand_mean, coarse_sand_median, coarse_sand_std,
                                     coarse_sand_sorting, coarse_sand_min, coarse_sand_max])
        
        # Pebble beaches (2-64mm)
        pebble_mean = np.random.normal(10.0, 5.0, 100)
        pebble_median = pebble_mean * np.random.normal(1.0, 0.2, 100)
        pebble_std = pebble_mean * np.random.uniform(0.4, 0.8, 100)
        pebble_sorting = np.random.uniform(2.5, 4.5, 100)  # Very poorly sorted
        pebble_min = pebble_mean * np.random.uniform(0.2, 0.5, 100)
        pebble_max = pebble_mean * np.random.uniform(2.0, 5.0, 100)
        pebble = np.column_stack([pebble_mean, pebble_median, pebble_std,
                                pebble_sorting, pebble_min, pebble_max])
        
        # Mixed sediment beaches (wide range)
        mixed_mean = np.random.uniform(0.5, 5.0, 100)
        mixed_median = mixed_mean * np.random.normal(1.0, 0.3, 100)
        mixed_std = mixed_mean * np.random.uniform(0.6, 1.2, 100)
        mixed_sorting = np.random.uniform(3.5, 6.0, 100)  # Extremely poorly sorted
        mixed_min = mixed_mean * np.random.uniform(0.1, 0.4, 100)
        mixed_max = mixed_mean * np.random.uniform(3.0, 8.0, 100)
        mixed = np.column_stack([mixed_mean, mixed_median, mixed_std,
                               mixed_sorting, mixed_min, mixed_max])
        
        # Combine data
        X = np.vstack([fine_sand, medium_sand, coarse_sand, pebble, mixed])
        y = np.hstack([
            np.zeros(100),      # Fine sand
            np.ones(100),       # Medium sand  
            np.full(100, 2),    # Coarse sand
            np.full(100, 3),    # Pebble
            np.full(100, 4)     # Mixed
        ])
        
        return X, y
    
    def train(self, X=None, y=None):
        """Train the beach classifier"""
        if X is None or y is None:
            X, y = self.create_training_data()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train classifier
        self.classifier.fit(X_scaled, y)
        self.is_trained = True
        
        print("Beach classifier trained successfully")
        return self.classifier.score(X_scaled, y)
    
    def classify(self, grain_stats):
        """Classify beach type from grain statistics"""
        if not self.is_trained:
            print("Training classifier with default data...")
            self.train()
        
        features = self.extract_features(grain_stats)
        features_scaled = self.scaler.transform(features)
        
        prediction = self.classifier.predict(features_scaled)[0]
        probabilities = self.classifier.predict_proba(features_scaled)[0]
        
        return {
            'beach_type': self.beach_types[prediction],
            'confidence': max(probabilities),
            'all_probabilities': {
                self.beach_types[i]: prob 
                for i, prob in enumerate(probabilities)
            }
        }
    
    def save_model(self, filepath):
        """Save trained model"""
        if self.is_trained:
            joblib.dump({
                'classifier': self.classifier,
                'scaler': self.scaler,
                'beach_types': self.beach_types
            }, filepath)
    
    def load_model(self, filepath):
        """Load trained model"""
        model_data = joblib.load(filepath)
        self.classifier = model_data['classifier']
        self.scaler = model_data['scaler']
        self.beach_types = model_data['beach_types']
        self.is_trained = True