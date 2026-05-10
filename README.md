# 🦷 DentalVision - Radiographic Analysis System

Professional AI-powered dental cavity detection system with advanced image enhancement and real-time analysis using deep learning.

## ✨ Features

- **Real-Time Cavity Detection** using SSD MobileNet V2 Object Detection API
- **Advanced Image Enhancement** with Gamma Correction (γ=1.5) and CLAHE for improved diagnostics
- **Professional Medical GUI** with 4-stage processing pipeline visualization
- **Multi-Stage Analysis**:
  - Stage 1: Original X-Ray (Source radiograph)
  - Stage 2: Grayscale (Luminance extraction)
  - Stage 3: Gamma Corrected (Exposure enhancement)
  - Stage 4: Cavity Detection (AI analysis result)
- **Demo Mode** - Run and test GUI without trained model files
- **Cross-Platform Support** - Windows, Linux, macOS
- **Resizable Window** with responsive design
- **Professional Color Palette** optimized for medical imaging

## 🚀 Quick Start

### Prerequisites
- **Python 3.11+** (tested on 3.11.9)
- **pip** or **conda** package manager
- **4GB+ RAM** recommended
- **Windows, Linux, or macOS**

### Installation

**Step 1: Clone/Download Project**
```bash
cd dental-cavity-detection
```

**Step 2: Create Virtual Environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

**Step 3: Install Dependencies**
```bash
pip install -r requirements.txt
```

### Running the Application

```bash
python testing.py
```

The GUI will launch showing the DentalVision interface. If model files are missing, it automatically runs in **demo mode** with placeholder images.

## 📋 System Architecture

### Processing Pipeline

```
Input X-Ray Image
    ↓
[1] VALIDATION
    └─ Check format, dimensions, readability
    ↓
[2] PREPROCESSING
    ├─ Grayscale conversion (luminance extraction)
    └─ Color channel isolation
    ↓
[3] IMAGE ENHANCEMENT
    ├─ Gamma Correction (γ = 1.5)
    │  └─ Adjusts brightness and contrast
    └─ CLAHE (8×8 tiles, clip limit 2.0)
       └─ Local contrast enhancement
    ↓
[4] MODEL INFERENCE
    ├─ SSD MobileNet V2 detection
    └─ Cavity location & confidence scores
    ↓
[5] VISUALIZATION
    ├─ Draw bounding boxes
    └─ Display results on original image
    ↓
Output: Cavity Detections with Confidence Scores
```

### GUI Components

```
┌────────────────────────────────────────────────┐
│  DentalVision — Radiographic Analysis System  │
├───────────┬──────────────────────────────────┤
│  SIDEBAR  │         MAIN VIEWPORT             │
│  (228px)  │  - Original X-Ray                 │
│           │  - Grayscale View                 │
│ • Orig.   │  - Gamma Corrected                │
│ • Gray.   │  - Cavity Detection               │
│ • Gamma   │                                   │
│ • Detec   │                                   │
│           ├──────────────────────────────────┤
│           │  Status: Ready                    │
└───────────┴──────────────────────────────────┘

Window Size: 1400 × 900 (Resizable)
```

## 🔧 Configuration

Edit `config.py` to customize settings:

```python
# Image Processing
GAMMA_CORRECTION_FACTOR = 1.5
CLAHE_CLIP_LIMIT = 2.0

# Window Size
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 900

# Model Settings
NUM_CLASSES = 1
DEFAULT_IMAGE_DIR = r'/home/pi/Desktop/...'
```

## 📂 Project Structure

```
dental-cavity-detection/
├── testing.py                    # Main application (GUI)
├── training.ipynb               # Model training notebook
├── CNN_Cavity_Detection_Final.ipynb
├── config.py                    # Configuration & constants
├── requirements.txt             # Python dependencies
├── setup.py                     # Package installation
├── README.md                    # This file
│
├── utils/                       # Utility modules
│   ├── __init__.py
│   ├── label_map_util.py       # TensorFlow label utilities
│   └── visualization_utils.py  # Detection visualization
│
├── inference_graph/            # (Optional) Model files
│   └── frozen_inference_graph.pb
│
└── training/                   # (Optional) Labels
    └── labelmap.pbtxt
```

## 🧠 Technical Stack

| Component | Version | Purpose |
|-----------|---------|---------|
| **TensorFlow** | 2.21.0 | Deep learning inference |
| **OpenCV** | 4.13.0.92 | Image processing |
| **Pillow (PIL)** | 12.2.0 | Image manipulation |
| **NumPy** | 2.4.4 | Numerical computing |
| **Tkinter** | Built-in | GUI framework |

## 🎓 Model Information

**Detection Model**: SSD MobileNet V2 (Object Detection API)

- **Input**: Dental X-ray images (any size, auto-resized)
- **Output**: Bounding boxes with confidence scores
- **Classes**: 1 (Cavity detection)
- **Performance**: Real-time inference (<100ms per image)
- **Optimization**: MobileNet for edge deployment

### Using Your Own Model

1. Train your model and export as TensorFlow frozen graph
2. Place `frozen_inference_graph.pb` in `inference_graph/` folder
3. Place `labelmap.pbtxt` in `training/` folder
4. Restart the application

**If files are missing**: App automatically runs in **demo mode** with test images.

## 📊 Image Processing Details

### Grayscale Conversion
- Converts BGR X-ray image to grayscale (L channel)
- Extracts luminance information for analysis

### Gamma Correction
- Formula: `Output = Input^(1/gamma)`
- Default gamma = 1.5 for brightness enhancement
- Improves visibility of subtle cavity indicators

### CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Tile grid: 8×8
- Clip limit: 2.0
- Enhances local contrast for better feature detection
- Prevents noise amplification in uniform regions

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| **"Model not found" message** | Place `frozen_inference_graph.pb` in `inference_graph/` |
| **"Label map not found"** | Ensure `labelmap.pbtxt` exists in `training/` folder |
| **GUI not launching** | Check Python version: `python --version` (needs 3.11+) |
| **TensorFlow errors** | Reinstall: `pip install --upgrade tensorflow` |
| **OpenCV not found** | Run: `pip install opencv-python` |
| **Out of memory** | Close other applications or use smaller images |
| **App runs in demo mode** | This is normal - model files are optional for testing |

## 📝 Development

### Setup Development Environment
```bash
pip install -r requirements.txt
```

### View Logs
```bash
# Logs are saved to debug.log
tail -f debug.log
```

## 🤝 Contributing

Contributions are welcome! Please:
1. Test your changes with the app
2. Ensure it runs in both demo and production modes
3. Add comments for complex logic
4. Update README if adding features

## 📄 License

See `setup.py` for package metadata.

## 📞 Support

- **Model Files**: Place in `inference_graph/` and `training/` folders
- **Image Paths**: Configure in `config.py`
- **Issues**: Check troubleshooting section above

---

**Status**: Production Ready (v1.0.0)  
**Last Updated**: May 2026  
**Python**: 3.11.9+ 
