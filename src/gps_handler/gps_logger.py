import time
import json
from datetime import datetime
import threading

try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("Warning: pyserial not installed. GPS hardware functionality disabled.")

class GPSLogger:
    """Handle GPS data collection and logging"""
    
    def __init__(self, port='/dev/ttyUSB0', baudrate=9600):
        self.port = port
        self.baudrate = baudrate
        self.serial_conn = None
        self.current_position = None
        self.is_logging = False
        
    def connect(self):
        """Connect to GPS device"""
        if not SERIAL_AVAILABLE:
            print("Serial library not available. Cannot connect to GPS hardware.")
            return False
        try:
            self.serial_conn = serial.Serial(self.port, self.baudrate, timeout=1)
            print(f"Connected to GPS on {self.port}")
            return True
        except Exception as e:
            print(f"Failed to connect to GPS: {e}")
            return False
    
    def parse_nmea(self, sentence):
        """Parse NMEA sentence for GPS coordinates"""
        if sentence.startswith('$GPGGA') or sentence.startswith('$GNGGA'):
            parts = sentence.split(',')
            if len(parts) >= 15 and parts[2] and parts[4]:
                try:
                    # Parse latitude
                    lat_raw = float(parts[2])
                    lat_deg = int(lat_raw / 100)
                    lat_min = lat_raw - (lat_deg * 100)
                    latitude = lat_deg + (lat_min / 60)
                    if parts[3] == 'S':
                        latitude = -latitude
                    
                    # Parse longitude
                    lon_raw = float(parts[4])
                    lon_deg = int(lon_raw / 100)
                    lon_min = lon_raw - (lon_deg * 100)
                    longitude = lon_deg + (lon_min / 60)
                    if parts[5] == 'W':
                        longitude = -longitude
                    
                    # Parse altitude
                    altitude = float(parts[9]) if parts[9] else 0.0
                    
                    return {
                        'latitude': latitude,
                        'longitude': longitude,
                        'altitude': altitude,
                        'timestamp': datetime.now().isoformat(),
                        'quality': int(parts[6]) if parts[6] else 0,
                        'satellites': int(parts[7]) if parts[7] else 0
                    }
                except (ValueError, IndexError):
                    pass
        return None
    
    def get_position(self):
        """Get current GPS position"""
        if not self.serial_conn:
            return None
            
        try:
            line = self.serial_conn.readline().decode('ascii', errors='ignore').strip()
            position = self.parse_nmea(line)
            if position:
                self.current_position = position
            return self.current_position
        except Exception as e:
            print(f"Error reading GPS: {e}")
            return None
    
    def start_logging(self, log_file='gps_log.json'):
        """Start continuous GPS logging"""
        self.is_logging = True
        self.log_file = log_file
        
        def log_loop():
            with open(log_file, 'w') as f:
                f.write('[\n')
                first_entry = True
                
                while self.is_logging:
                    position = self.get_position()
                    if position:
                        if not first_entry:
                            f.write(',\n')
                        json.dump(position, f, indent=2)
                        f.flush()
                        first_entry = False
                    time.sleep(1)
                
                f.write('\n]')
        
        self.log_thread = threading.Thread(target=log_loop)
        self.log_thread.start()
    
    def stop_logging(self):
        """Stop GPS logging"""
        self.is_logging = False
        if hasattr(self, 'log_thread'):
            self.log_thread.join()
    
    def disconnect(self):
        """Disconnect from GPS device"""
        if self.serial_conn:
            self.serial_conn.close()
            self.serial_conn = None

class MockGPSLogger(GPSLogger):
    """Mock GPS logger for testing without hardware"""
    
    def __init__(self):
        super().__init__()
        self.mock_lat = 40.7128  # NYC coordinates for testing
        self.mock_lon = -74.0060
        
    def connect(self):
        print("Mock GPS connected")
        return True
    
    def get_position(self):
        # Simulate slight GPS drift
        import random
        self.current_position = {
            'latitude': self.mock_lat + random.uniform(-0.001, 0.001),
            'longitude': self.mock_lon + random.uniform(-0.001, 0.001),
            'altitude': random.uniform(0, 10),
            'timestamp': datetime.now().isoformat(),
            'quality': 1,
            'satellites': 8
        }
        return self.current_position