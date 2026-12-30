# 🏍️ Helmet Violation Detection System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![YOLOv11](https://img.shields.io/badge/YOLO-11n-00FFFF?logo=yolo&logoColor=black)
![PaddleOCR](https://img.shields.io/badge/OCR-PaddleOCR-2932E1)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
[![Dataset](https://img.shields.io/badge/Dataset-Roboflow-6706CE)](https://universe.roboflow.com/hiro-desai/helmet-and-number-plate-detection-for-motorbike-safety-iityz-izswr/dataset)

A Computer Vision web application built with **YOLO11n, BoT-SORT tracking, PaddleOCR, OpenCV, and Streamlit** to detect motorbike helmet violations, read vehicle number plates, and log violations live to a CSV report.

## 📸 Screenshots

### Live No-Helmet Violations Dashboard
![Live No-Helmet Violations Dashboard](screenshots/live-violations-dashboard.jpg)

### Image Helmet Detection Result
![Helmet Detection Demo](screenshots/helmet-detection-demo.jpg)

## ✨ Features

- **4-Class Object Detection:** Detects `bike`, `helmet`, `no-helmet`, and `number-plate` using a custom-trained YOLO11n model (`yolo26/best.pt`).
- **Image & Video Support:** Upload images (`jpg`, `jpeg`, `png`, `bmp`, `webp`) or videos (`mp4`, `avi`, `mov`, `mkv`) through the Streamlit web interface.
- **Multi-Object Tracking (Video Mode):** Uses **BoT-SORT** (`botsort.yaml`) to track each motorcycle across frames and associate helmet, no-helmet, and plate detections with the same bike ID.
- **Evidence Buffering & OCR Voting:** Retains recent no-helmet and plate evidence for up to 20 frames, runs **PaddleOCR** every 3rd frame on 4× upscaled CLAHE-enhanced plate crops, and confirms a violation only after repeated matching reads.
- **Plate Format Validation:** Filters noisy OCR fragments using an Indian vehicle registration regex (`[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}`).
- **Live CSV Logging & Deduplication:** Automatically saves unique violations with date, time, plate number, and source frame/image name to `helmet_violations.csv` and updates the live dashboard table.

## 📂 Dataset

> **Note:** The dataset (~14,387 images) is **not included in this repository** due to GitHub file size limits. Download it directly from Roboflow Universe:

🔗 **Roboflow Dataset:** [Helmet and Number Plate Detection for Motorbike Safety](https://universe.roboflow.com/hiro-desai/helmet-and-number-plate-detection-for-motorbike-safety-iityz-izswr/dataset)

| Split | Images |
|---|---:|
| Train | 11,842 |
| Valid | 1,690 |
| Test | 855 |
| **Total** | **14,387** |

**Classes:** `bike`, `helmet`, `no-helmet`, `number-plate`  
**License:** CC BY 4.0 (refer to the Roboflow dataset page for attribution details).

## 📊 Model Performance

Evaluated on 1,683 validation images (8,925 instances) with the included weights (`yolo26/best.pt`, fused YOLO11n — 2.6M parameters, 6.4 GFLOPs):

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| **All** | **0.910** | **0.892** | **0.943** | **0.690** |
| `bike` | 0.892 | 0.911 | 0.964 | 0.807 |
| `helmet` | 0.915 | 0.868 | 0.922 | 0.644 |
| `no-helmet` | 0.890 | 0.837 | 0.914 | 0.619 |
| `number-plate` | 0.944 | 0.951 | 0.973 | 0.689 |

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.10+ | Core programming language |
| Ultralytics (YOLO11n + BoT-SORT) | Object detection and multi-object tracking |
| PaddleOCR | Number plate text recognition (CPU) |
| OpenCV | Image/video processing, resizing, CLAHE contrast enhancement |
| Streamlit | Interactive web UI and live violation table |
| Pandas / NumPy / Pillow | Data handling, CSV logging, and image conversion |
| Roboflow | Dataset hosting and annotation management |

## 📁 Project Structure

```text
Helmet-Violation-Detection-System/
├── app.py               # Main Streamlit app (detection, tracking, OCR, CSV logging)
├── yolo26/
│   └── best.pt          # Trained YOLO11n model weights (4 classes)
├── screenshots/
│   ├── live-violations-dashboard.jpg
│   └── helmet-detection-demo.jpg
├── requirements.txt     # Python dependencies
├── .gitignore           # Excludes datasets, archives, generated CSV, and caches
├── LICENSE              # MIT License
└── README.md
```

## ⚙️ Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/hirodesai1428/Helmet-Violation-Detection-System.git
cd Helmet-Violation-Detection-System
```

### 2. Create & Activate a Virtual Environment

```bash
python -m venv venv
```

- **Windows:**
  ```bash
  venv\Scripts\activate
  ```
- **Linux / macOS:**
  ```bash
  source venv/bin/activate
  ```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit App

```bash
streamlit run app.py
```

The app will open in your browser. Upload an image or video and click **Detect Image** or **Detect Video**. Detected no-helmet violations with validated number plates are displayed in the live table and saved to `helmet_violations.csv`.

## ⚙️ Configurable Parameters

You can tune detection and OCR thresholds at the top of `app.py`:

| Constant | Default | Description |
|---|---|---|
| `MODEL_PATH` | `"yolo26/best.pt"` | Path to YOLO weights |
| `YOLO_CONFIDENCE` | `0.20` | Minimum detection confidence during video tracking |
| `NO_HELMET_CONFIDENCE` | `0.25` | Minimum confidence to record no-helmet evidence |
| `OCR_EVERY_N_FRAMES` | `3` | Run PaddleOCR every Nth video frame |
| `REQUIRED_PLATE_READS` | `3` | Matching reads required before logging a violation |
| `EVIDENCE_TTL_FRAMES` | `20` | Frames to retain recent no-helmet and plate evidence |

## 🧠 Retraining (Optional)

1. Download the dataset in YOLOv11 format from [Roboflow Universe](https://universe.roboflow.com/hiro-desai/helmet-and-number-plate-detection-for-motorbike-safety-iityz-izswr/dataset).
2. Train a fresh model using Ultralytics:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(
    data="path/to/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
)
```

3. Replace `yolo26/best.pt` with the newly trained `runs/detect/train/weights/best.pt`.

## ⚠️ Limitations

- OCR and detection accuracy depend on lighting, camera angle, motion blur, resolution, and plate visibility.
- The plate validation regex targets standard Indian private vehicle registration formats and may reject non-standard or partially occluded plates.
- OCR runs on CPU by default, so long high-resolution videos may take time to process.
- Always verify logged violations before using them for enforcement.

## 👨‍💻 Author

**Hiro Desai**  
M.Sc.IT | Python | Machine Learning | Computer Vision

## 📄 License

- **Source Code:** Licensed under the [MIT License](LICENSE).
- **Dataset:** Available on [Roboflow Universe](https://universe.roboflow.com/hiro-desai/helmet-and-number-plate-detection-for-motorbike-safety-iityz-izswr/dataset) under CC BY 4.0.
