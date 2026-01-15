# SpeedRoute - Curb Detection Tool

A computer vision-powered tool that assists traffic control engineers with curb line detection from aerial imagery, generating preliminary DXF files for CAD workflows.


## 🎯 Project Overview

SpeedRoute streamlines the initial curb detection process for traffic control plan development by automatically identifying road boundaries from aerial imagery. The system uses adaptive computer vision algorithms that learn and optimize parameters based on different image types (residential, commercial, highway).

**Note:** This tool provides preliminary results that require professional review and refinement for MUTCD-compliant traffic control plans.

## 🚀 Key Features

### Computer Vision Pipeline
- **3-Stage Detection Process**: HSV-based road detection → morphological curb extraction → DXF export
- **Adaptive Parameter Optimization**: System learns optimal settings for different image types
- **Professional CAD Output**: Generates DXF files compatible with AutoCAD and other CAD software

### AI Learning System
- **Automatic Image Classification**: Distinguishes between residential, commercial, and highway imagery
- **Performance Tracking**: Monitors success rates and detection accuracy over time
- **Real-time Parameter Tuning**: Adjusts detection sensitivity based on historical performance

### Modern Web Interface
- **Drag & Drop Upload**: Intuitive file handling with progress tracking
- **Real-time Statistics**: Performance dashboard showing system learning progress
- **Responsive Design**: Works across desktop and mobile devices

## 🛠️ Tech Stack

- **Backend**: Python, Flask, OpenCV, NumPy
- **Computer Vision**: HSV color filtering, Canny edge detection, morphological operations
- **File Processing**: ezdxf for CAD file generation
- **Frontend**: HTML5, CSS3 (CSS Grid/Flexbox), Vanilla JavaScript
- **Data Persistence**: Pickle for parameter optimization storage

## 📋 Prerequisites

```bash
Python 3.8+
pip (Python package manager)
```

## ⚡ Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/saferoute-ai
   cd saferoute-ai
   ```

2. **Install dependencies**
   ```bash
   pip install flask opencv-python numpy ezdxf pillow werkzeug
   ```

3. **Run the application**
   ```bash
   python app.py
   ```

4. **Open your browser**
   ```
   Navigate to http://localhost:5000
   ```

## 📖 How to Use

### Basic Workflow
1. **Upload Image**: Drag and drop or select an aerial image (PNG, JPG, JPEG, GIF, BMP)
2. **Automatic Processing**: System classifies image type and applies optimized parameters
3. **Download Results**: Receive DXF file with detected curb lines

### Image Requirements
- **Format**: PNG, JPG, JPEG, GIF, BMP
- **Content**: Aerial or satellite imagery showing roads and curbs
- **Quality**: Higher resolution images generally produce better results
- **Coverage**: Works best with clear road/curb boundaries

## 🧠 AI Learning System

### Image Classification
The system automatically categorizes images into three types:
- **Residential**: High detail imagery with houses, trees, driveways
- **Commercial**: Complex structures, parking lots, commercial buildings
- **Highway**: Open areas, smoother surfaces, less visual complexity

### Parameter Optimization
Each image type maintains its own optimized parameter set:
- HSV color range thresholds
- Edge detection sensitivity
- Morphological kernel sizes
- Area and contour filtering criteria

### Performance Tracking
- Success rate monitoring per image type
- Historical performance analysis
- Automatic parameter adjustment when accuracy declines

## 📁 Project Structure

```
saferoute-ai/
├── app.py                 # Main Flask application
├── index.html            # Frontend interface
├── README.md             # This file
├── requirements.txt      # Python dependencies
└── /tmp/                # Temporary processing files
    ├── parameter_db.pkl  # AI learning parameters
    ├── input.png         # Processing input
    ├── road_mask.png     # Road detection output
    └── curbs.dxf        # Generated DXF file
```

## 🔧 Configuration

### Detection Parameters
Key parameters that can be adjusted in the `DetectionParams` class:

```python
@dataclass
class DetectionParams:
    hsv_lower: List[int]           # HSV lower bounds for road detection
    hsv_upper: List[int]           # HSV upper bounds for road detection
    edge_threshold_low: int        # Canny edge detection low threshold
    edge_threshold_high: int       # Canny edge detection high threshold
    morph_kernel_size: int         # Morphological operation kernel size
    min_area: int                  # Minimum road area to consider
    min_contour_length: int        # Minimum curb contour length
```

### DXF Export Settings
```python
PIXEL_TO_FEET = 0.5    # Scaling factor for coordinate conversion
FLIP_Y = True          # Flip Y-axis for CAD coordinate system
```

## 🎯 API Endpoints

- `GET /` - Serve main interface
- `POST /upload` - Handle image upload and classification
- `POST /process` - Process image and generate DXF
- `GET /download` - Download generated DXF file
- `GET /stats` - Get performance statistics

## 📊 Performance Metrics

The system tracks several key metrics:
- **Success Rate**: Percentage of images producing usable results
- **Average Lines Detected**: Typical number of curb lines found
- **Processing Time**: Speed of detection pipeline
- **Confidence Score**: Algorithm confidence in results

## ⚠️ Important Notes

### Professional Use Guidelines
- **Review Required**: All outputs require professional engineering review
- **MUTCD Compliance**: Results are preliminary and must be verified for regulatory compliance
- **Accuracy Limitations**: System accuracy depends on image quality and conditions
- **Tool Purpose**: Designed to assist, not replace, professional engineering judgment

### Data Privacy
- Images are processed temporarily and automatically deleted
- Only performance metrics are stored, not image content
- No personal information is collected or retained

## 🐛 Troubleshooting

### Common Issues

**Low Detection Accuracy**
- Ensure aerial imagery has clear road/curb boundaries
- Try different image types to help system learning
- Check image resolution and quality

**Processing Errors**
- Verify image file format is supported
- Check available disk space in `/tmp`
- Ensure all Python dependencies are installed

**DXF Import Issues**
- Verify PIXEL_TO_FEET scaling factor is appropriate
- Check coordinate system orientation in your CAD software
- Ensure DXF file completed generation before download

## 🤝 Contributing

This is a professional portfolio project. For suggestions or issues:

1. Create detailed issue descriptions
2. Include sample imagery (if possible)
3. Specify expected vs actual behavior
4. Include system information

## 📄 License

This project is developed for SafeRoute Traffic Control Design LLC. Contact for licensing information.

## 👨‍💻 Developer

**Davide Quex**
- Email: davidequexcruz@gmail.com
- LinkedIn: [linkedin.com/in/davide-quex](https://linkedin.com/in/davide-quex)
- GitHub: [github.com/davidequex](https://github.com/davidequex)

## 🏢 About SafeRoute

SafeRoute Traffic Control Design LLC specializes in MUTCD-compliant traffic control plans and base plans for construction projects throughout the San Diego area. This tool was developed to enhance our engineering workflow while maintaining the highest professional standards.

---

**Note**: This tool is designed to assist professional traffic control engineers and requires domain expertise for proper implementation in safety-critical applications.