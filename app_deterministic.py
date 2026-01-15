from flask import Flask, render_template, request, jsonify, send_file, session
from werkzeug.utils import secure_filename
import os
import cv2
import numpy as np
import ezdxf
from ezdxf import colors
import tempfile
import io
import base64
from PIL import Image
import json
import pickle
import time
from datetime import datetime
from dataclasses import dataclass
from typing import Dict, List, Tuple

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = '/tmp'
app.secret_key = 'dxf_generator_secret_key_2024'

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

@dataclass
class DetectionParams:
    """Parameters for road detection pipeline"""
    hsv_lower: List[int]
    hsv_upper: List[int]
    edge_threshold_low: int
    edge_threshold_high: int
    edge_density_threshold: int
    morph_kernel_size: int
    min_area: int
    min_aspect_ratio: float
    erosion_kernel_size: int
    min_contour_length: int

@dataclass
class ProcessingResult:
    """Results from processing an image"""
    success: bool
    lines_detected: int
    processing_time: float
    road_pixels_found: int
    image_size: Tuple[int, int]
    confidence_score: float

class ParameterOptimizer:
    """Learns optimal parameters for different image types"""
    
    def __init__(self):
        self.db_file = os.path.join(app.config['UPLOAD_FOLDER'], 'parameter_db.pkl')
        self.load_database()
    
    def load_database(self):
        """Load parameter database from disk"""
        try:
            with open(self.db_file, 'rb') as f:
                self.parameter_db = pickle.load(f)
            print(f"📊 Loaded parameter database with {len(self.parameter_db)} image types")
        except FileNotFoundError:
            # Initialize with baseline parameters for different image types
            self.parameter_db = {
                'residential': {
                    'params': DetectionParams(
                        hsv_lower=[0, 0, 40],
                        hsv_upper=[180, 80, 200],
                        edge_threshold_low=30,
                        edge_threshold_high=100,
                        edge_density_threshold=30,
                        morph_kernel_size=5,
                        min_area=500,
                        min_aspect_ratio=1.2,
                        erosion_kernel_size=5,
                        min_contour_length=30
                    ),
                    'performance_history': [],
                    'success_rate': 0.0,
                    'avg_lines_detected': 0,
                    'total_processed': 0
                },
                'commercial': {
                    'params': DetectionParams(
                        hsv_lower=[0, 0, 30],
                        hsv_upper=[180, 90, 220],
                        edge_threshold_low=25,
                        edge_threshold_high=90,
                        edge_density_threshold=25,
                        morph_kernel_size=7,
                        min_area=800,
                        min_aspect_ratio=1.1,
                        erosion_kernel_size=6,
                        min_contour_length=40
                    ),
                    'performance_history': [],
                    'success_rate': 0.0,
                    'avg_lines_detected': 0,
                    'total_processed': 0
                },
                'highway': {
                    'params': DetectionParams(
                        hsv_lower=[0, 0, 50],
                        hsv_upper=[180, 70, 180],
                        edge_threshold_low=35,
                        edge_threshold_high=110,
                        edge_density_threshold=35,
                        morph_kernel_size=3,
                        min_area=1200,
                        min_aspect_ratio=1.5,
                        erosion_kernel_size=4,
                        min_contour_length=50
                    ),
                    'performance_history': [],
                    'success_rate': 0.0,
                    'avg_lines_detected': 0,
                    'total_processed': 0
                }
            }
            print("🆕 Initialized new parameter database")
    
    def save_database(self):
        """Save parameter database to disk"""
        try:
            with open(self.db_file, 'wb') as f:
                pickle.dump(self.parameter_db, f)
        except Exception as e:
            print(f"❌ Failed to save parameter database: {e}")
    
    def classify_image(self, image: np.ndarray) -> str:
        """Classify image type based on visual characteristics"""
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Calculate image characteristics
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.count_nonzero(edges) / (h * w)
        
        # Color analysis
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        brightness = np.mean(hsv[:,:,2])
        saturation = np.mean(hsv[:,:,1])
        
        # Classification logic
        if edge_density > 0.15 and saturation > 40:
            return 'residential'  # High detail, colorful (houses, trees)
        elif brightness < 80 or edge_density > 0.20:
            return 'commercial'   # Dark buildings or very high detail
        else:
            return 'highway'      # Smoother, less detailed
    
    def get_best_params(self, image_type: str) -> DetectionParams:
        """Get best known parameters for image type"""
        return self.parameter_db[image_type]['params']
    
    def update_performance(self, image_type: str, result: ProcessingResult):
        """Update performance metrics for image type"""
        db_entry = self.parameter_db[image_type]
        
        # Add to performance history
        db_entry['performance_history'].append({
            'timestamp': datetime.now().isoformat(),
            'lines_detected': result.lines_detected,
            'processing_time': result.processing_time,
            'confidence_score': result.confidence_score,
            'success': result.success
        })
        
        # Keep only last 50 results
        if len(db_entry['performance_history']) > 50:
            db_entry['performance_history'] = db_entry['performance_history'][-50:]
        
        # Update aggregated metrics
        recent_results = db_entry['performance_history'][-10:]  # Last 10 results
        db_entry['success_rate'] = sum(1 for r in recent_results if r['success']) / len(recent_results)
        db_entry['avg_lines_detected'] = sum(r['lines_detected'] for r in recent_results) / len(recent_results)
        db_entry['total_processed'] += 1
        
        print(f"📈 Updated {image_type} performance: {db_entry['success_rate']:.1%} success rate, avg {db_entry['avg_lines_detected']:.1f} lines")
        
        # Auto-tune parameters if performance is declining
        if len(recent_results) >= 5 and db_entry['success_rate'] < 0.6:
            self.auto_tune_parameters(image_type)
        
        self.save_database()
    
    def auto_tune_parameters(self, image_type: str):
        """Automatically adjust parameters when performance declines"""
        print(f"🔧 Auto-tuning parameters for {image_type}...")
        
        params = self.parameter_db[image_type]['params']
        
        # Make conservative adjustments
        if image_type == 'residential':
            # More permissive for detailed residential areas
            params.hsv_lower[2] = max(30, params.hsv_lower[2] - 5)  # Lower brightness threshold
            params.edge_density_threshold = max(20, params.edge_density_threshold - 3)
            params.min_area = max(300, params.min_area - 50)
        
        elif image_type == 'commercial':
            # Adjust for building complexity
            params.hsv_upper[1] = min(100, params.hsv_upper[1] + 10)  # Higher saturation
            params.morph_kernel_size = min(9, params.morph_kernel_size + 1)
        
        elif image_type == 'highway':
            # More sensitive for highways
            params.edge_threshold_low = max(25, params.edge_threshold_low - 5)
            params.min_aspect_ratio = max(1.2, params.min_aspect_ratio - 0.1)
        
        print(f"   ✅ Parameters adjusted for {image_type}")
    
    def get_stats(self) -> Dict:
        """Get performance statistics for all image types"""
        stats = {}
        for image_type, data in self.parameter_db.items():
            stats[image_type] = {
                'total_processed': data['total_processed'],
                'success_rate': data['success_rate'],
                'avg_lines_detected': data['avg_lines_detected']
            }
        return stats

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Global parameter optimizer
optimizer = ParameterOptimizer()

@app.route('/')
def index():
    try:
        return send_file('index.html')
    except FileNotFoundError:
        return jsonify({'error': 'index.html not found'}), 404

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        # Save original image
        file.save(filepath)
        
        # Read and analyze image
        original_image = cv2.imread(filepath)
        if original_image is None:
            return jsonify({'error': 'Could not read image file'}), 400
            
        original_height, original_width = original_image.shape[:2]
        
        # Classify image type
        image_type = optimizer.classify_image(original_image)
        
        # Store in session
        session['last_filename'] = filename
        session['image_type'] = image_type
        
        print(f"📸 Image uploaded: {original_width}×{original_height}, classified as: {image_type}")
        
        return jsonify({
            'success': True,
            'filename': filename,
            'width': original_width,
            'height': original_height,
            'image_type': image_type
        })
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.route('/process', methods=['POST'])
def process_image():
    try:
        data = request.get_json()
        filename = data.get('filename')
        
        if not filename:
            return jsonify({'error': 'Missing filename'}), 400
        
        # Load original image
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        original_image = cv2.imread(filepath)
        
        if original_image is None:
            return jsonify({'error': 'Could not load original image'}), 400
        
        # Get image type and optimized parameters
        image_type = session.get('image_type', 'residential')
        params = optimizer.get_best_params(image_type)
        
        print(f"🔍 Processing {image_type} image with optimized parameters")
        
        # Run optimized computer vision pipeline
        start_time = time.time()
        success, lines_detected, road_pixels = run_optimized_cv_pipeline(filepath, params)
        processing_time = time.time() - start_time
        
        # Calculate confidence score
        confidence = calculate_confidence_score(lines_detected, road_pixels, original_image.shape)
        
        # Create processing result
        result = ProcessingResult(
            success=success,
            lines_detected=lines_detected,
            processing_time=processing_time,
            road_pixels_found=road_pixels,
            image_size=(original_image.shape[1], original_image.shape[0]),
            confidence_score=confidence
        )
        
        # Update parameter performance
        optimizer.update_performance(image_type, result)
        
        if not success:
            return jsonify({'error': 'Pipeline processing failed'}), 500
        
        # Handle DXF file
        dxf_path = os.path.join(app.config['UPLOAD_FOLDER'], 'curbs.dxf')
        if os.path.exists(dxf_path):
            base_name = filename.rsplit(".", 1)[0] if "." in filename else filename
            final_dxf_name = f'SafeRoute_AI_{base_name}.dxf'
            final_dxf_path = os.path.join(app.config['UPLOAD_FOLDER'], final_dxf_name)
            
            import shutil
            shutil.copy2(dxf_path, final_dxf_path)
            session['last_dxf_file'] = final_dxf_path
        
        return jsonify({
            'success': True,
            'lines_detected': lines_detected,
            'download_ready': True,
            'detection_method': f"AI-Optimized ({image_type})",
            'processing_time': f"{processing_time:.1f}s",
            'confidence_score': f"{confidence:.1%}",
            'image_type': image_type
        })
        
    except Exception as e:
        print(f"Error in process_image: {e}")
        return jsonify({'error': str(e)}), 500

def run_optimized_cv_pipeline(image_path, params: DetectionParams):
    """Run computer vision pipeline with optimized parameters"""
    try:
        # Stage 1: Optimized Road Detection
        road_pixels = run_optimized_road_detection(image_path, params)
        if road_pixels == 0:
            return False, 0, 0
        
        # Stage 2: Optimized Curb Extraction
        contour_count = run_optimized_curb_extraction(params)
        
        # Stage 3: DXF Export
        run_dxf_export()
        
        return True, contour_count, road_pixels
        
    except Exception as e:
        print(f"❌ Optimized pipeline error: {e}")
        return False, 0, 0

def run_optimized_road_detection(image_path, params: DetectionParams):
    """Stage 1 with optimized parameters"""
    try:
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], 'input.png')
        import shutil
        shutil.copy2(image_path, input_path)
        
        # Change to upload folder
        original_cwd = os.getcwd()
        os.chdir(app.config['UPLOAD_FOLDER'])
        
        try:
            img = cv2.imread("input.png")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize with optimized max size
            h, w = img.shape[:2]
            scale = 2048 / max(h, w)
            if scale < 1:
                img = cv2.resize(img, (int(w * scale), int(h * scale)))
            
            # HSV conversion with optimized ranges
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            lower = np.array(params.hsv_lower)
            upper = np.array(params.hsv_upper)
            mask = cv2.inRange(hsv, lower, upper)
            
            # Edge suppression with optimized thresholds
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, params.edge_threshold_low, params.edge_threshold_high)
            edge_density = cv2.blur(edges, (15, 15))
            mask[edge_density > params.edge_density_threshold] = 0
            
            # Morphological operations with optimized kernel
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (params.morph_kernel_size, params.morph_kernel_size))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            # Component filtering with optimized area threshold
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            clean = np.zeros_like(mask)
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] > params.min_area:
                    clean[labels == i] = 255
            
            # Aspect ratio filtering
            contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filtered = np.zeros_like(mask)
            
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                area = cv2.contourArea(cnt)
                
                if area < params.min_area:
                    continue
                    
                aspect = max(w, h) / (min(w, h) + 1e-5)
                if aspect > params.min_aspect_ratio:
                    cv2.drawContours(filtered, [cnt], -1, 255, -1)
            
            cv2.imwrite("road_mask.png", filtered)
            road_pixels = np.count_nonzero(filtered)
            
            print(f"     ✅ Optimized road detection: {road_pixels} pixels")
            return road_pixels
            
        finally:
            os.chdir(original_cwd)
            
    except Exception as e:
        print(f"     ❌ Optimized road detection failed: {e}")
        return 0

def run_optimized_curb_extraction(params: DetectionParams):
    """Stage 2 with optimized parameters"""
    try:
        original_cwd = os.getcwd()
        os.chdir(app.config['UPLOAD_FOLDER'])
        
        try:
            mask = cv2.imread("road_mask.png", cv2.IMREAD_GRAYSCALE)
            if mask is None:
                return 0
                
            _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            
            # Erosion with optimized kernel size
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (params.erosion_kernel_size, params.erosion_kernel_size))
            inner = cv2.erode(mask, kernel, iterations=1)
            curb_edge = cv2.subtract(mask, inner)
            
            # Contour detection with optimized filtering
            contours, _ = cv2.findContours(curb_edge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            
            filtered = []
            for cnt in contours:
                length = cv2.arcLength(cnt, False)
                if length > params.min_contour_length:
                    filtered.append(cnt)
            
            # Store globally for DXF export
            global extracted_contours
            extracted_contours = filtered
            
            print(f"     ✅ Optimized curb extraction: {len(filtered)} contours")
            return len(filtered)
            
        finally:
            os.chdir(original_cwd)
            
    except Exception as e:
        print(f"     ❌ Optimized curb extraction failed: {e}")
        return 0

def run_dxf_export():
    """Stage 3: DXF Export (unchanged)"""
    try:
        global extracted_contours
        
        original_cwd = os.getcwd()
        os.chdir(app.config['UPLOAD_FOLDER'])
        
        try:
            doc = ezdxf.new(setup=True)
            msp = doc.modelspace()
            doc.layers.new(name="CURB", dxfattribs={"color": 7})
            
            if extracted_contours:
                PIXEL_TO_FEET = 0.5
                FLIP_Y = True
                
                img = cv2.imread("input.png", cv2.IMREAD_GRAYSCALE)
                h = img.shape[0] if img is not None else 1000
                
                for cnt in extracted_contours:
                    if len(cnt) < 3:
                        continue
                        
                    points = []
                    for p in cnt:
                        x, y = p[0]
                        if FLIP_Y:
                            y = h - y
                        x *= PIXEL_TO_FEET
                        y *= PIXEL_TO_FEET
                        points.append((x, y))
                    
                    if len(points) >= 2:
                        msp.add_lwpolyline(points, dxfattribs={"layer": "CURB", "lineweight": 25})
            
            doc.saveas("curbs.dxf")
            return True
            
        finally:
            os.chdir(original_cwd)
            
    except Exception as e:
        print(f"     ❌ DXF export failed: {e}")
        return False

def calculate_confidence_score(lines_detected, road_pixels, image_shape):
    """Calculate confidence score based on results"""
    if lines_detected == 0:
        return 0.0
    
    # Factor in number of lines detected
    line_score = min(1.0, lines_detected / 20)  # Normalize to 20 lines max
    
    # Factor in road pixel density
    total_pixels = image_shape[0] * image_shape[1]
    pixel_density = road_pixels / total_pixels
    pixel_score = min(1.0, pixel_density * 10)  # Normalize
    
    # Combined confidence
    confidence = (line_score * 0.7) + (pixel_score * 0.3)
    return confidence

extracted_contours = []

@app.route('/download')
def download_dxf():
    """Download the AI-optimized DXF file"""
    try:
        dxf_file_path = session.get('last_dxf_file')
        original_filename = session.get('last_filename', 'unknown')
        
        if not dxf_file_path or not os.path.exists(dxf_file_path):
            return "No DXF file ready for download", 400
        
        base_name = original_filename.rsplit(".", 1)[0] if "." in original_filename else original_filename
        download_filename = f'SafeRoute_AI_{base_name}.dxf'
        
        return send_file(
            dxf_file_path,
            as_attachment=True,
            download_name=download_filename,
            mimetype='application/dxf'
        )
        
    except Exception as e:
        return f"Error downloading DXF: {str(e)}", 500

@app.route('/stats')
def get_stats():
    """API endpoint for performance statistics"""
    return jsonify(optimizer.get_stats())

if __name__ == '__main__':
    print("🧠 SafeRoute AI Curb Detector - Parameter Auto-Tuning")
    print("=" * 60)
    print("✅ Features:")
    print("   • Automatic image type classification")
    print("   • Parameter optimization per image type")
    print("   • Performance tracking and learning")
    print("   • Real-time parameter adjustment")
    print("🌐 Starting server on http://localhost:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)