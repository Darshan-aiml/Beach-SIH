import folium
import json
import pandas as pd
from datetime import datetime

class BeachMapper:
    """Create interactive maps of beach analysis results"""
    
    def __init__(self):
        self.map = None
        
    def create_map(self, results_file, center_lat=None, center_lon=None):
        """Create interactive map from analysis results"""
        # Load results
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        # Filter results with valid GPS data
        valid_results = [r for r in results if r.get('gps') and r['gps'].get('latitude')]
        
        if not valid_results:
            print("No valid GPS data found in results")
            return None
        
        # Calculate center if not provided
        if center_lat is None or center_lon is None:
            lats = [r['gps']['latitude'] for r in valid_results]
            lons = [r['gps']['longitude'] for r in valid_results]
            center_lat = sum(lats) / len(lats)
            center_lon = sum(lons) / len(lons)
        
        # Create map
        self.map = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=15,
            tiles='OpenStreetMap'
        )
        
        # Color mapping for beach types
        colors = {
            'Fine Sand Beach': 'yellow',
            'Medium Sand Beach': 'orange', 
            'Coarse Sand Beach': 'red',
            'Pebble Beach': 'purple',
            'Mixed Sediment Beach': 'blue'
        }
        
        # Add markers for each analysis point
        for i, result in enumerate(valid_results):
            gps = result['gps']
            classification = result['classification']
            stats = result['grain_stats']
            
            # Create popup content
            popup_content = f"""
            <b>Sample Point {i+1}</b><br>
            <b>Beach Type:</b> {classification['beach_type']}<br>
            <b>Confidence:</b> {classification['confidence']:.1%}<br>
            <b>Mean Grain Size:</b> {stats.get('mean_size', 0):.3f} mm<br>
            <b>Dominant Class:</b> {stats.get('dominant_class', 'Unknown')}<br>
            <b>Grain Count:</b> {result['grain_count']}<br>
            <b>Timestamp:</b> {result['timestamp'][:19]}
            """
            
            # Get color for beach type
            color = colors.get(classification['beach_type'], 'gray')
            
            # Add marker
            folium.CircleMarker(
                location=[gps['latitude'], gps['longitude']],
                radius=8,
                popup=folium.Popup(popup_content, max_width=300),
                color='black',
                fillColor=color,
                fillOpacity=0.8,
                weight=2
            ).add_to(self.map)
        
        # Add legend
        legend_html = '''
        <div style="position: fixed; 
                    bottom: 50px; left: 50px; width: 200px; height: 120px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px">
        <p><b>Beach Types</b></p>
        <p><i class="fa fa-circle" style="color:yellow"></i> Fine Sand</p>
        <p><i class="fa fa-circle" style="color:orange"></i> Medium Sand</p>
        <p><i class="fa fa-circle" style="color:red"></i> Coarse Sand</p>
        <p><i class="fa fa-circle" style="color:purple"></i> Pebble</p>
        <p><i class="fa fa-circle" style="color:blue"></i> Mixed Sediment</p>
        </div>
        '''
        self.map.get_root().html.add_child(folium.Element(legend_html))
        
        return self.map
    
    def save_map(self, filename):
        """Save map to HTML file"""
        if self.map:
            self.map.save(filename)
            print(f"Map saved to {filename}")
        else:
            print("No map to save. Create a map first.")
    
    def export_to_csv(self, results_file, csv_filename):
        """Export results to CSV for further analysis"""
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        # Flatten data for CSV
        rows = []
        for result in results:
            row = {
                'timestamp': result['timestamp'],
                'latitude': result['gps']['latitude'] if result.get('gps') else None,
                'longitude': result['gps']['longitude'] if result.get('gps') else None,
                'altitude': result['gps']['altitude'] if result.get('gps') else None,
                'beach_type': result['classification']['beach_type'],
                'confidence': result['classification']['confidence'],
                'grain_count': result['grain_count'],
                'mean_size_mm': result['grain_stats'].get('mean_size', 0),
                'median_size_mm': result['grain_stats'].get('median_size', 0),
                'std_size_mm': result['grain_stats'].get('std_size', 0),
                'dominant_class': result['grain_stats'].get('dominant_class', ''),
                'sorting': result['grain_stats'].get('sorting', 0)
            }
            rows.append(row)
        
        # Save to CSV
        df = pd.DataFrame(rows)
        df.to_csv(csv_filename, index=False)
        print(f"Data exported to {csv_filename}")
        
        return df