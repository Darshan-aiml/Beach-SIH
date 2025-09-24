#!/usr/bin/env python3
"""
Evaluate the accuracy of the Beach Classification model
"""

import numpy as np
import sys
import os

# Add src to path
sys.path.append('src')

def evaluate_classifier_accuracy():
    """Evaluate the Random Forest classifier accuracy"""
    
    # Import the classifier
    try:
        from classification.beach_classifier import BeachClassifier
    except ImportError as e:
        print(f"Import error: {e}")
        print("Installing required packages...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn", "numpy", "joblib"])
        from classification.beach_classifier import BeachClassifier
    
    # Initialize classifier
    classifier = BeachClassifier()
    
    # Generate training data and train
    print("Generating synthetic training data...")
    X, y = classifier.create_training_data()
    
    print(f"Training data shape: {X.shape}")
    print(f"Classes: {np.unique(y)}")
    print(f"Class distribution: {np.bincount(y.astype(int))}")
    
    # Train the model
    print("\nTraining Random Forest classifier...")
    training_accuracy = classifier.train(X, y)
    
    print(f"Training Accuracy: {training_accuracy:.4f} ({training_accuracy*100:.2f}%)")
    
    # Cross-validation for more realistic accuracy
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    
    print("\nPerforming 5-fold cross-validation...")
    cv_scores = cross_val_score(
        classifier.classifier, 
        classifier.scaler.transform(X), 
        y, 
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring='accuracy'
    )
    
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"Mean CV Accuracy: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    
    # Test with specific scenarios
    print("\n" + "="*60)
    print("TESTING WITH REALISTIC SCENARIOS")
    print("="*60)
    
    test_scenarios = [
        {
            'name': 'Fine Sand Beach (typical)',
            'stats': {'mean_size': 0.18, 'median_size': 0.17, 'std_size': 0.03, 'sorting': 1.5, 'min_size': 0.12, 'max_size': 0.25},
            'expected': 'Fine Sand Beach'
        },
        {
            'name': 'Medium Sand Beach (typical)',
            'stats': {'mean_size': 0.35, 'median_size': 0.33, 'std_size': 0.08, 'sorting': 1.8, 'min_size': 0.25, 'max_size': 0.50},
            'expected': 'Medium Sand Beach'
        },
        {
            'name': 'Coarse Sand Beach (typical)',
            'stats': {'mean_size': 1.2, 'median_size': 1.1, 'std_size': 0.4, 'sorting': 2.1, 'min_size': 0.5, 'max_size': 2.0},
            'expected': 'Coarse Sand Beach'
        },
        {
            'name': 'Pebble Beach (typical)',
            'stats': {'mean_size': 8.5, 'median_size': 7.8, 'std_size': 3.2, 'sorting': 3.2, 'min_size': 2.0, 'max_size': 20.0},
            'expected': 'Pebble Beach'
        },
        {
            'name': 'Mixed Sediment (poorly sorted)',
            'stats': {'mean_size': 2.5, 'median_size': 1.8, 'std_size': 2.1, 'sorting': 4.5, 'min_size': 0.1, 'max_size': 15.0},
            'expected': 'Mixed Sediment Beach'
        }
    ]
    
    correct_predictions = 0
    total_predictions = len(test_scenarios)
    
    for scenario in test_scenarios:
        result = classifier.classify(scenario['stats'])
        predicted = result['beach_type']
        confidence = result['confidence']
        
        is_correct = predicted == scenario['expected']
        if is_correct:
            correct_predictions += 1
            status = "✅ CORRECT"
        else:
            status = "❌ INCORRECT"
        
        print(f"\n{scenario['name']}:")
        print(f"  Expected: {scenario['expected']}")
        print(f"  Predicted: {predicted} (confidence: {confidence:.1%})")
        print(f"  Status: {status}")
    
    scenario_accuracy = correct_predictions / total_predictions
    print(f"\nScenario Test Accuracy: {scenario_accuracy:.4f} ({scenario_accuracy*100:.2f}%)")
    
    # Feature importance
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE")
    print("="*60)
    
    feature_names = ['mean_size', 'median_size', 'std_size', 'sorting', 'min_size', 'max_size']
    importances = classifier.classifier.feature_importances_
    
    # Sort by importance
    indices = np.argsort(importances)[::-1]
    
    print("Feature ranking:")
    for i, idx in enumerate(indices):
        print(f"{i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
    
    return {
        'training_accuracy': training_accuracy,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'scenario_accuracy': scenario_accuracy,
        'feature_importance': dict(zip(feature_names, importances))
    }

def analyze_model_limitations():
    """Analyze potential limitations and accuracy factors"""
    
    print("\n" + "="*60)
    print("MODEL ACCURACY ANALYSIS")
    print("="*60)
    
    print("""
ACCURACY FACTORS:

1. TRAINING DATA QUALITY:
   - Uses synthetic data based on geological knowledge
   - Real-world beaches may have more complex distributions
   - Limited to 5 predefined beach types

2. FEATURE ENGINEERING:
   - Relies on 6 statistical features from grain size distribution
   - May miss important textural or compositional information
   - Assumes circular grain approximation

3. IMAGE PROCESSING ACCURACY:
   - Grain segmentation quality affects measurements
   - Lighting conditions impact detection
   - Camera resolution limits minimum detectable grain size
   - Overlapping grains may be counted as single grains

4. CLASSIFICATION BOUNDARIES:
   - Beach types exist on a continuum
   - Sharp boundaries between classes are artificial
   - Mixed beaches are common in nature

EXPECTED REAL-WORLD ACCURACY:
   - Controlled conditions (good lighting, clear images): 80-90%
   - Field conditions (variable lighting, wet sand): 60-80%
   - Complex mixed sediments: 50-70%

VALIDATION RECOMMENDATIONS:
   - Compare with manual sieve analysis
   - Test on known reference samples
   - Validate GPS accuracy with surveyed points
   - Cross-check with geological beach surveys
    """)

def main():
    """Main evaluation function"""
    print("🏖️  BEACH CLASSIFICATION MODEL ACCURACY EVALUATION")
    print("="*70)
    
    try:
        results = evaluate_classifier_accuracy()
        analyze_model_limitations()
        
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        print(f"Training Accuracy: {results['training_accuracy']*100:.2f}%")
        print(f"Cross-Validation: {results['cv_mean']*100:.2f}% ± {results['cv_std']*100:.2f}%")
        print(f"Scenario Testing: {results['scenario_accuracy']*100:.2f}%")
        print(f"Most Important Feature: {max(results['feature_importance'], key=results['feature_importance'].get)}")
        
        # Overall assessment
        if results['cv_mean'] > 0.9:
            assessment = "EXCELLENT - Ready for deployment"
        elif results['cv_mean'] > 0.8:
            assessment = "GOOD - Suitable for most applications"
        elif results['cv_mean'] > 0.7:
            assessment = "FAIR - May need improvement for critical applications"
        else:
            assessment = "POOR - Requires significant improvement"
        
        print(f"Overall Assessment: {assessment}")
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()