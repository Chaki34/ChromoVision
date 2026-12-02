# ChromoVision — Intelligent Color Detection & Recognition System

ChromoVision is a complete Computer Vision and Web Application system built with **OpenCV, NumPy, Scikit-image, Google Colab (`ipywidgets`), and Flask** to detect physical rectangular color cards in real time, correct perspective distortion, reject shadows/specular glare, and recognize named colors using perceptual colorimetry.

---

## Key Features
- **Physical Card Detection:** Multi-channel adaptive Canny edges, rectangularity/solidity filtering, IoU deduplication, and 4-point perspective unwarping for tilted cards.
- **Shadow & Highlight Resistance:** Central ROI boundary removal (20% inset) plus adaptive CIELAB $L^*$ and specular glare masking.
- **4 Recognition Engines:**
  - `rgb`: Euclidean distance in RGB space
  - `hsv`: Saturation-weighted circular Hue + S/V matching
  - `lab`: Perceptual **CIELAB $\Delta E_{2000}$** distance
  - `combined`: Weighted fusion (`55% ΔE2000 + 25% HSV + 20% RGB`)
- **68-Color Curated Database** with an explicit **`Unknown / Uncertain`** safeguard for ambiguous/out-of-range inputs.
- **Interactive Colab Studio (`ipywidgets`)** + **6-Page Responsive Dark-Theme Flask Web App**.

---

## System Architecture 
+-------------------------+ +---------------------------+ +--------------------------+
| Image Acquisition | ---> | Preprocessing Engine | ---> | Physical Card Detector |
| - Browser WebRTC Webcam | | - Aspect-Safe Resize | | - Gray + Chroma Edges |
| - File Upload / Samples | | - Bilateral Denoising | | - Rect/Solidity Filter |
+-------------------------+ | - RGB / HSV / CIELAB | | - Perspective Unwarping |
+---------------------------+ +--------------------------+
|
v
+-------------------------+ +---------------------------+ +--------------------------+
| UI & Web Dashboard | <--- | Color Recognition Engine | <--- | Color Extraction |
| - Colab ipywidgets UI | | - 68-Color Reference DB | | - 20% Border Inset |
| - Flask REST API | | - RGB / HSV / ΔE2000 | | - Shadow & Glare Masking |
| - 6-Page Dark Dashboard | | - Uncertainty Gate | | - Robust Median / KMeans |
+-------------------------+ +---------------------------+ +--------------------------+
Code
---

## Project Structure
ChromoVision/
├── src/
│ ├── preprocessing.py
│ ├── card_detection.py
│ ├── color_extraction.py
│ ├── color_recognition.py
│ └── evaluation.py
├── web_app/
│ ├── app.py
│ ├── templates/
│ │ ├── base.html
│ │ ├── index.html
│ │ ├── detection.html
│ │ ├── upload.html
│ │ ├── explorer.html
│ │ ├── history.html
│ │ └── about.html
│ └── static/
│ ├── css/style.css
│ └── js/app.js
├── data/sample_images/
├── outputs/
│ ├── detected_images/
│ ├── reports/
│ └── history/
├── requirements.txt
└── README.md
Code
---

## Running the Standalone Flask Web App

```bash
cd ChromoVision
pip install -r requirements.txt
python web_app/app.py
Open http://127.0.0.1:5000 in your browser.
