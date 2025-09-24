#!/usr/bin/env python3
"""
Beach Sediment Analyzer - Web Frontend
Upload beach images and get automated grain size analysis and classification
"""

import streamlit as st
import sys
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from collections import Counter
import io
import base64
from PIL import Image

# Add src to path
sys.path.append('src')

from image_processing.grain_analyzer import GrainAnalyzer
from classification.beach_classifier import BeachClassifier
from gps_handler.gps_logger import MockGPSLogger

# Configure Streamlit page
st.set_page_config(
    page_title="Beach Sediment Analyzer",
    page_icon="🏖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .classification-result {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 2px solid #1f77b4;
        margin: 1rem 0;
    }
    .interpretation-box {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def initialize_system():
    """Initialize the beach analysis system"""
    analyzer = GrainAnalyzer(pixel_to_mm_ratio=0.1)
    classifier = BeachClassifier()
    classifier.train()
    return analyzer, classifier

def process_image(image, analyzer, classifier):
    """Process uploaded image and return analysis results"""
    # Convert PIL image to OpenCV format
    image_array = np.array(image)
    if len(image_array.shape) == 3:
        image_cv = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    else:
        image_cv = image_array
    
    # Process image
    processed = analyzer.preprocess_image(image_cv)
    markers = analyzer.segment_grains(processed)
    grain_sizes = analyzer.measure_grains(markers)
    
    # Calculate statistics
    stats = analyzer.analyze_distribution(grain_sizes)
    
    # Classify beach type
    classification = classifier.classify(stats)
    
    return {
        'original': image_array,
        'processed': processed,
        'markers': markers,
        'grain_sizes': grain_sizes,
        'stats': stats,
        'classification': classification,
        'grain_count': len(grain_sizes)
    }

def create_analysis_plots(results, analyzer):
    """Create comprehensive analysis plots"""
    # Main processing pipeline plot
    fig1, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Row 1: Processing steps
    axes[0, 0].imshow(results['original'])
    axes[0, 0].set_title('Original Beach Image', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(results['processed'], cmap='gray')
    axes[0, 1].set_title('Preprocessed Image', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(results['markers'], cmap='nipy_spectral')
    axes[0, 2].set_title('Segmented Grains', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    # Row 2: Analysis results
    if len(results['grain_sizes']) > 0:
        # Grain size histogram
        axes[1, 0].hist(results['grain_sizes'], bins=15, alpha=0.7, 
                       edgecolor='black', color='skyblue')
        axes[1, 0].set_xlabel('Grain Size (mm)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Grain Size Distribution', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Grain size classes pie chart
        grain_classes = [analyzer.classify_grain_size(size) for size in results['grain_sizes']]
        class_counts = Counter(grain_classes)
        
        colors = ['gold', 'lightcoral', 'lightskyblue', 'lightgreen', 'plum']
        axes[1, 1].pie(class_counts.values(), labels=class_counts.keys(), 
                       autopct='%1.1f%%', colors=colors[:len(class_counts)])
        axes[1, 1].set_title('Grain Size Classes', fontsize=12, fontweight='bold')
        
        # Beach classification probabilities
        classification = results['classification']
        beach_types = list(classification['all_probabilities'].keys())
        probabilities = list(classification['all_probabilities'].values())
        
        bars = axes[1, 2].bar(range(len(beach_types)), probabilities, 
                             color=['yellow', 'orange', 'red', 'purple', 'blue'])
        axes[1, 2].set_xlabel('Beach Type')
        axes[1, 2].set_ylabel('Probability')
        axes[1, 2].set_title('Beach Classification Probabilities', fontsize=12, fontweight='bold')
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
    
    # Summary statistics plot
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    
    if results['stats']:
        stats = results['stats']
        
        # Grain size statistics
        stat_names = ['Mean', 'Median', 'Std Dev', 'Min', 'Max']
        stat_values = [stats['mean_size'], stats['median_size'], stats['std_size'], 
                       stats['min_size'], stats['max_size']]
        
        bars1 = ax1.bar(stat_names, stat_values, color='lightblue', edgecolor='navy')
        ax1.set_title('Grain Size Statistics (mm)', fontsize=12, fontweight='bold')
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
        ax2.set_title('Wentworth Scale Comparison', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Beach type confidence
        beach_types_short = [bt.replace(' Beach', '') for bt in classification['all_probabilities'].keys()]
        confidences = list(classification['all_probabilities'].values())
        
        colors = ['gold', 'orange', 'red', 'purple', 'blue']
        bars3 = ax3.bar(beach_types_short, confidences, color=colors)
        ax3.set_title('Beach Classification Confidence', fontsize=12, fontweight='bold')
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
        ax4.set_title('Sediment Sorting Classification', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Sorting Coefficient')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    return fig1, fig2

def main():
    # Header
    st.markdown('<h1 class="main-header">🏖️ Beach Sediment Analyzer</h1>', unsafe_allow_html=True)
    st.markdown("### Upload a beach image to analyze grain size distribution and classify beach type")
    
    # Initialize system
    with st.spinner("Initializing analysis system..."):
        analyzer, classifier = initialize_system()
    
    # Sidebar
    st.sidebar.header("📋 Analysis Settings")
    st.sidebar.markdown("**Calibration Settings:**")
    
    # More intuitive calibration options
    calibration_method = st.sidebar.selectbox(
        "Calibration Method",
        ["Auto (Default)", "Manual Scale", "Reference Object"],
        help="Choose how to calibrate the pixel-to-mm conversion"
    )
    
    if calibration_method == "Manual Scale":
        pixel_ratio = st.sidebar.slider("Pixels per mm", 1, 50, 20, 
                                       help="Adjust based on your camera setup and distance")
        analyzer.pixel_to_mm_ratio = 1.0 / pixel_ratio  # Convert to mm per pixel
    elif calibration_method == "Reference Object":
        ref_size_mm = st.sidebar.number_input("Reference object size (mm)", 1.0, 100.0, 10.0)
        ref_size_pixels = st.sidebar.number_input("Reference object size (pixels)", 10, 1000, 100)
        analyzer.pixel_to_mm_ratio = ref_size_mm / ref_size_pixels
    else:
        # Auto calibration - more conservative default
        analyzer.pixel_to_mm_ratio = 0.05  # 20 pixels per mm (better for typical phone cameras)
    
    st.sidebar.markdown(f"**Current ratio:** {analyzer.pixel_to_mm_ratio:.4f} mm/pixel")
    
    st.sidebar.markdown("**Analysis Information:**")
    st.sidebar.info("""
    This system uses:
    - **Improved watershed segmentation** for grain detection
    - **Random Forest classifier** for beach type prediction
    - **Wentworth grain size scale** for classification
    """)
    
    st.sidebar.markdown("**Calibration Tips:**")
    st.sidebar.warning("""
    For accurate results:
    - Take photos from 20-30cm distance
    - Use good lighting (avoid shadows)
    - Include a reference object (coin, ruler) if possible
    - Ensure grains are clearly visible
    """)
    
    # Main content
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.header("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose a beach image...",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Upload a clear image of beach sediment"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Beach Image", use_column_width=True)
            
            # Analysis button
            if st.button("🔬 Analyze Beach Sediment", type="primary"):
                with st.spinner("Analyzing image... This may take a few moments."):
                    # Process the image
                    results = process_image(image, analyzer, classifier)
                    
                    # Store results in session state
                    st.session_state.results = results
                    st.session_state.analysis_complete = True
    
    with col2:
        if hasattr(st.session_state, 'analysis_complete') and st.session_state.analysis_complete:
            results = st.session_state.results
            
            st.header("📊 Analysis Results")
            
            # Key metrics
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Grains Detected", results['grain_count'])
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col_b:
                if results['stats']:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Mean Size", f"{results['stats']['mean_size']:.2f} mm")
                    st.markdown('</div>', unsafe_allow_html=True)
            
            with col_c:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Confidence", f"{results['classification']['confidence']:.1%}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Beach classification result
            st.markdown('<div class="classification-result">', unsafe_allow_html=True)
            st.markdown(f"### 🏖️ **Beach Type: {results['classification']['beach_type']}**")
            st.markdown(f"**Confidence:** {results['classification']['confidence']:.1%}")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.header("📊 Analysis Results")
            st.info("👆 Upload an image and click 'Analyze' to see results here")
    
    # Display detailed analysis if available
    if hasattr(st.session_state, 'analysis_complete') and st.session_state.analysis_complete:
        results = st.session_state.results
        
        # Create tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs(["📈 Processing Pipeline", "📊 Statistical Summary", "📋 Detailed Report", "💾 Export"])
        
        with tab1:
            st.header("Image Processing Pipeline")
            fig1, fig2 = create_analysis_plots(results, analyzer)
            st.pyplot(fig1)
        
        with tab2:
            st.header("Statistical Analysis")
            st.pyplot(fig2)
        
        with tab3:
            st.header("Detailed Analysis Report")
            
            # Grain size statistics
            if results['stats']:
                stats = results['stats']
                
                st.subheader("📏 Grain Size Statistics")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**Mean Size:** {stats['mean_size']:.3f} mm")
                    st.write(f"**Median Size:** {stats['median_size']:.3f} mm")
                    st.write(f"**Standard Deviation:** {stats['std_size']:.3f} mm")
                
                with col2:
                    st.write(f"**Size Range:** {stats['min_size']:.3f} - {stats['max_size']:.3f} mm")
                    st.write(f"**Sorting Coefficient:** {stats['sorting']:.2f}")
                    st.write(f"**Dominant Class:** {stats['dominant_class']}")
                
                # Classification probabilities
                st.subheader("🎯 Classification Probabilities")
                for beach_type, prob in results['classification']['all_probabilities'].items():
                    st.write(f"**{beach_type}:** {prob:.1%}")
                
                # Grain size class distribution
                if len(results['grain_sizes']) > 0:
                    st.subheader("🔍 Grain Size Class Distribution")
                    grain_classes = [analyzer.classify_grain_size(size) for size in results['grain_sizes']]
                    class_counts = Counter(grain_classes)
                    
                    for grain_class, count in class_counts.items():
                        percentage = (count / len(results['grain_sizes'])) * 100
                        st.write(f"**{grain_class}:** {count} grains ({percentage:.1f}%)")
                
                # Interpretation
                st.subheader("🌊 Geological Interpretation")
                st.markdown('<div class="interpretation-box">', unsafe_allow_html=True)
                
                if stats['sorting'] < 2.0:
                    st.write("✅ **Well to moderately sorted sediment**")
                    st.write("🌊 Indicates consistent wave energy environment")
                elif stats['sorting'] < 3.0:
                    st.write("⚠️ **Poorly sorted sediment**")
                    st.write("🌊 Indicates variable energy environment")
                else:
                    st.write("❌ **Very poorly sorted sediment**")
                    st.write("🌊 Indicates mixed sources or low energy environment")
                
                st.markdown('</div>', unsafe_allow_html=True)
        
        with tab4:
            st.header("Export Results")
            
            # Generate report
            report_data = {
                'timestamp': datetime.now().isoformat(),
                'grain_count': results['grain_count'],
                'beach_type': results['classification']['beach_type'],
                'confidence': results['classification']['confidence'],
                'statistics': results['stats']
            }
            
            # JSON download
            st.download_button(
                label="📄 Download JSON Report",
                data=str(report_data),
                file_name=f"beach_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
            
            # CSV download
            if results['grain_sizes'] is not None and len(results['grain_sizes']) > 0:
                csv_data = "grain_size_mm\n" + "\n".join([str(size) for size in results['grain_sizes']])
                st.download_button(
                    label="📊 Download Grain Sizes CSV",
                    data=csv_data,
                    file_name=f"grain_sizes_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )

if __name__ == "__main__":
    main()