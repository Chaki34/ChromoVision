# 🎨 ChromoVision — Intelligent Color Detection & Recognition System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white" />
  <img src="https://img.shields.io/badge/Computer_Vision-FF6F00?style=for-the-badge" />
</p>

<p align="center">
  <b>From Pixels to Perception — Building an Intelligent System That Understands Color.</b>
</p>

---

## 🌈 Overview

**ChromoVision** is a Computer Vision-based color detection and recognition system that I developed using Python, OpenCV, NumPy, Scikit-image, and Flask.

The idea behind this project was to go beyond simply reading RGB values from an image. I wanted to build a system capable of identifying a physical rectangular color card, extracting its actual color, reducing the influence of shadows and reflections, and recognizing the closest named color using different color models.

The system supports webcam-based detection, image uploads, and sample-image analysis through an interactive Google Colab environment and a standalone Flask web application.

Instead of relying on a single color-matching technique, I implemented four recognition engines and explored how different color spaces perform when identifying visually similar shades.

## ✨ Key Features

| Feature | Description |
|---|---|
| 📷 Physical Card Detection | Detects rectangular color cards using edge detection and geometric filtering. |
| 🔄 Perspective Correction | Corrects tilted cards using four-point perspective transformation. |
| 🌤️ Shadow & Glare Handling | Uses CIELAB lightness analysis and specular highlight masking to reduce lighting interference. |
| 🎯 Dominant Color Extraction | Extracts representative colors using robust median estimation and K-Means clustering. |
| 🧠 Four Recognition Engines | Supports RGB, HSV, CIELAB, and combined color recognition. |
| 🎨 68-Color Database | Compares detected colors against a curated database of 68 named colors. |
| ❓ Uncertainty Detection | Includes an Unknown / Uncertain safeguard for ambiguous or distant color matches. |
| 🖥️ Interactive Colab Studio | Provides an interactive interface using Google Colab and `ipywidgets`. |
| 🌐 Flask Web Application | Provides a responsive six-page dark-themed dashboard. |
| 📊 Detection History | Stores detection results and provides access to previous analyses. |

---

## 🏗️ System Architecture

The overall architecture follows a modular pipeline. Each stage handles a specific responsibility, from acquiring an image to displaying the recognized color.

```mermaid
flowchart TD
    A["📷 Image Acquisition"] --> B["⚙️ Image Preprocessing"]
    B --> C["🔍 Physical Card Detection"]
    C --> D["📐 Perspective Correction"]
    D --> E["🎨 Color Extraction"]
    E --> F["🧠 Color Recognition"]
    F --> G["📊 Result & Confidence Evaluation"]
    G --> H["🖥️ User Interface"]

    A1["Webcam / WebRTC"] --> A
    A2["Image Upload"] --> A
    A3["Sample Images"] --> A

    H --> I["Google Colab Studio"]
    H --> J["Flask Web Dashboard"]

    style A fill:#1d4ed8,color:#fff
    style C fill:#7c3aed,color:#fff
    style E fill:#0891b2,color:#fff
    style F fill:#be185d,color:#fff
    style H fill:#15803d,color:#fff
```

### 🔬 Internal Processing Pipeline

```mermaid
flowchart LR
    A["Input Image"] --> B["Resize & Denoise"]
    B --> C["Edge Detection"]
    C --> D["Rectangle Filtering"]
    D --> E["Card Perspective Unwarping"]
    E --> F["Central ROI Extraction"]
    F --> G["Shadow & Glare Masking"]
    G --> H["Dominant Color Estimation"]
    H --> I["RGB / HSV / LAB Matching"]
    I --> J["Delta E 2000"]
    J --> K["Final Color Recognition"]

    style A fill:#2563eb,color:#fff
    style E fill:#7c3aed,color:#fff
    style H fill:#0891b2,color:#fff
    style K fill:#16a34a,color:#fff
```

---

## 🧪 My Development Approach

I approached ChromoVision as a complete Computer Vision problem rather than just a color-picker application. I divided the development process into smaller stages so that each component could be implemented, tested, and improved independently.

### 1. Image Acquisition & Preprocessing

I started by designing the input pipeline to accept images from different sources, including browser-based webcam access, uploaded images, and sample images.

Before performing detection, I applied:

- Aspect-ratio-preserving image resizing.
- Grayscale and color-channel processing.
- Bilateral filtering to reduce noise while preserving important edges.
- RGB, HSV, and CIELAB color-space representations.

The purpose was to prepare consistent input for the subsequent detection stages.

### 2. Physical Color Card Detection

One of the main challenges was detecting a rectangular color card even when it appeared tilted or surrounded by other objects.

To address this, I implemented:

- Multi-channel adaptive Canny edge detection.
- Contour extraction and polygon approximation.
- Rectangularity and solidity-based filtering.
- Intersection over Union (IoU) based duplicate removal.
- Four-point perspective transformation.

After detecting the card, I corrected its perspective to obtain a more consistent rectangular view before extracting its color.

### 3. Robust Color Extraction

Simply averaging every pixel can produce inaccurate results when an image contains shadows, reflections, or unwanted background pixels.

To improve extraction, I used a central Region of Interest (ROI) with a 20% boundary inset.

I also incorporated:

- CIELAB lightness analysis.
- Adaptive shadow masking.
- Specular glare masking.
- Median-based color estimation.
- K-Means clustering for dominant-color estimation.

This approach focuses on the more representative interior region of the card instead of allowing its edges and surrounding environment to dominate the result.

### 4. Color Recognition Using Four Engines

This was one of the most interesting parts of the project. I wanted to compare different approaches to color similarity rather than depend entirely on RGB distance.

I implemented four recognition engines:

| Engine | Approach | Purpose |
|---|---|---|
| RGB | Euclidean RGB distance | Basic numerical color similarity. |
| HSV | Saturation-weighted circular Hue with S/V matching | Better handling of hue-based color differences. |
| LAB | CIELAB ΔE 2000 | Perceptually informed color comparison. |
| Combined | Weighted fusion of RGB, HSV, and LAB | Combines multiple matching approaches. |

**Combined recognition weights:**

- 55% — CIELAB ΔE 2000
- 25% — HSV similarity
- 20% — RGB similarity

The recognition engine compares the extracted color against a curated database of 68 named colors.

I also implemented an `Unknown / Uncertain` safeguard so that the system does not blindly assign a color name when the input is too different or ambiguous.

### 5. Interactive Interface & Web Application

After developing the core Computer Vision pipeline, I worked on making the system accessible through interactive interfaces.

**Google Colab Studio**
- Interactive controls using `ipywidgets`.
- Image upload and sample-image analysis.
- Visual inspection of detection and recognition results.

**Flask Web Application**

The standalone Flask application contains six main pages:

| Page | Purpose |
|---|---|
| Home | Project introduction and overview. |
| Detection | Webcam-based color card detection. |
| Upload | Analyze uploaded images. |
| Explorer | Explore the supported color database. |
| History | Review previous detection results. |
| About | Technical information about ChromoVision. |

The web application also includes REST API endpoints for color data, analysis, lookup, history, statistics, and export.

---

## 🎨 Color Recognition Mathematics

### RGB Euclidean Distance

The RGB engine calculates the Euclidean distance between two colors:

\[
d = \sqrt{(R_1-R_2)^2+(G_1-G_2)^2+(B_1-B_2)^2}
\]

### HSV Matching

The HSV engine compares Hue, Saturation, and Value. Hue is treated as a circular quantity, so colors near the beginning and end of the hue scale are not incorrectly treated as far apart.

### CIELAB & Delta E 2000

For perceptual color comparison, I used the CIELAB color space and the CIEDE2000 color-difference formula.

\[
\Delta E_{00} = \operatorname{CIEDE2000}(L_1^*,a_1^*,b_1^*,L_2^*,a_2^*,b_2^*)
\]

Unlike straightforward RGB distance, Delta E 2000 accounts for perceptual differences in lightness, chroma, and hue.

### Combined Recognition

The combined engine fuses the normalized matching scores from the three color spaces:

\[
S_{\text{combined}} =
0.55S_{\text{LAB}}+
0.25S_{\text{HSV}}+
0.20S_{\text{RGB}}
\]

The combined engine uses these weighted scores to determine the final match.

---

## 📁 Project Structure

```text
ChromoVision/
│
├── notebooks/
│   └── ChromoVision_Colab.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── card_detection.py
│   ├── color_extraction.py
│   ├── color_recognition.py
│   └── evaluation.py
│
├── web_app/
│   ├── app.py
│   ├── templates/
│   │   ├── base.html
│   │   ├── index.html
│   │   ├── detection.html
│   │   ├── upload.html
│   │   ├── explorer.html
│   │   ├── history.html
│   │   └── about.html
│   │
│   └── static/
│       ├── css/
│       │   └── style.css
│       ├── js/
│       │   └── app.js
│       └── images/
│
├── data/
│   └── sample_images/
│
├── outputs/
│   ├── detected_images/
│   ├── reports/
│   └── history/
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🛠️ Technology Stack

| Technology | Role |
|---|---|
| Python | Core programming language |
| OpenCV | Image processing, contour detection, perspective correction |
| NumPy | Numerical operations and array processing |
| Scikit-image | Perceptual color difference calculations |
| Scikit-learn | K-Means clustering |
| Google Colab | Development, experimentation, and interactive notebook |
| ipywidgets | Interactive Colab interface |
| Flask | Backend and REST API |
| HTML5 & CSS3 | Web interface |
| JavaScript | Client-side interaction and webcam integration |
| Bootstrap 5.3 | Responsive UI components |

---

## 🚀 Installation & Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Chaki34/ChromoVision.git
cd ChromoVision
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Flask Application

```bash
python web_app/app.py
```

### 5. Open in Your Browser

```text
http://127.0.0.1:5000
```

**Note:** Webcam access through a browser generally requires HTTPS or localhost permission. For deployment, configure a secure HTTPS origin.

---

## 🔌 REST API

The Flask backend provides endpoints for interacting with the system.

| Endpoint | Purpose |
|---|---|
| `/api/colors` | Retrieve supported color data. |
| `/api/analyze` | Analyze an image and recognize its color. |
| `/api/lookup` | Look up a color using the recognition engine. |
| `/api/history` | Retrieve detection history. |
| `/api/stats` | Retrieve system statistics. |
| `/api/export` | Export detection results. |

Refer to the Flask application source for the exact HTTP methods and request formats.

---

## 💡 Challenges & What I Learned

Working on ChromoVision helped me understand that real-world Computer Vision is not just about applying an algorithm to an image. Input quality, lighting conditions, object geometry, and the choice of color representation all influence the final result.

Some of the key concepts I explored were:

- Contour detection and geometric filtering.
- Perspective transformation and image normalization.
- Color-space conversion and perceptual color difference.
- Shadow and highlight handling.
- Robust statistical color extraction.
- Combining multiple recognition techniques.
- Building REST APIs with Flask.
- Connecting a Computer Vision pipeline to a responsive web interface.

Most importantly, this project helped me connect theoretical image-processing concepts with a practical, end-to-end application.

---

## 🔮 Future Improvements

- Improve card detection under complex backgrounds and challenging lighting.
- Expand the reference color database.
- Add more advanced color calibration techniques.
- Introduce quantitative evaluation across different lighting conditions.
- Improve recognition performance for very similar shades.
- Explore mobile-friendly camera integration.

---

## 👨‍💻 About the Developer

I built **ChromoVision** as part of my journey into Computer Vision, Machine Learning, and practical Python development.

As a B.Tech Computer Science and Engineering student, I enjoy exploring how programming and intelligent algorithms can solve real-world problems.

This project represents my approach to learning: understand the problem, break it into smaller components, experiment with different techniques, evaluate the results, and bring everything together into a usable application.

**Developed by: Debmalya Chaki**

- GitHub: [@Chaki34](https://github.com/Chaki34)
- LinkedIn: [Debmalya Chaki](https://www.linkedin.com/in/debmalya-chaki-12m2005/)

---

<p align="center">
  <b>🎨 ChromoVision — Every Color Has a Story. Let's Teach Computers to See It.</b>
</p>

<p align="center">
  ⭐ If you find this project interesting, consider giving the repository a star!
</p>
