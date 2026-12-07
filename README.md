
<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1a1b27,50:414868,100:bb9af7&height=260&section=header&text=Emotion%20Detection%20AI&fontSize=55&fontColor=ffffff&animation=fadeIn&fontAlignY=35&desc=CNN%20%2B%20FastAPI%20%7C%20Real-Time%20Facial%20Emotion%20Recognition&descAlignY=55&descSize=18" width="100%"/>

<a href="https://github.com/Suman18-bit/emotion-detection-app" target="_blank">
  <img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&size=20&pause=1000&color=BB9AF7&center=true&vCenter=true&width=680&lines=Real-Time+Facial+Emotion+Recognition;CNN+Trained+on+the+FER+Dataset;Built+on+Ubuntu+Linux+%E2%80%A2+FastAPI+%2B+Keras;Live+Webcam+%2B+Image+Upload+Inference" alt="Typing SVG"/>
</a>

<br/>

[![Ubuntu](https://img.shields.io/badge/Built%20On-Ubuntu%20Linux-E95420?style=for-the-badge&logo=ubuntu&logoColor=white)](https://ubuntu.com/)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer)

![Stars](https://img.shields.io/github/stars/Suman18-bit/emotion-detection-app?style=for-the-badge&color=BB9AF7&labelColor=1a1b27)
![Forks](https://img.shields.io/github/forks/Suman18-bit/emotion-detection-app?style=for-the-badge&color=7AA2F7&labelColor=1a1b27)
![Last Commit](https://img.shields.io/github/last-commit/Suman18-bit/emotion-detection-app?style=for-the-badge&color=9ECE6A&labelColor=1a1b27)
![Repo Size](https://img.shields.io/github/repo-size/Suman18-bit/emotion-detection-app?style=for-the-badge&color=E0AF68&labelColor=1a1b27)

</div>

<br/>

> [!CAUTION]
> **🐧 Platform Notice — Built & Tested on Ubuntu Linux**  
> This project was developed, configured, and tested exclusively on **Ubuntu Linux**. File paths (`/`), shell commands (`bash`), virtual environment scripts (`source .venv/bin/activate`), and system dependencies follow Linux conventions. If you run this project on Windows or macOS, you may need to adjust shell commands, path separators, and TensorFlow/camera dependencies accordingly.

<br/>

## 📑 Table of Contents

- [📖 Overview](#-overview)
- [✨ Key Features](#-key-features)
- [🎥 Demo](#-demo)
- [🧰 Tech Stack](#-tech-stack)
- [📊 Dataset](#-dataset)
- [🧠 Model Architecture](#-model-architecture)
- [📈 Training Results](#-training-results)
- [🔍 How It Works](#-how-it-works)
- [🚀 Getting Started on Ubuntu](#-getting-started-on-ubuntu)
- [⚙️ Configuration & Troubleshooting](#️-configuration--troubleshooting)
- [📁 Project Structure](#-project-structure)
- [🧭 Roadmap](#-roadmap)
- [🤝 Contributing](#-contributing)
- [📜 License](#-license)
- [📫 Connect with Me](#-connect-with-me)

<br/>

## 📖 Overview

**Emotion Detection AI** is a deep learning web application built on **Ubuntu Linux** that classifies human facial expressions into **7 emotions** — Angry, Disgusted, Fearful, Happy, Neutral, Sad, and Surprised — using a custom **Convolutional Neural Network (CNN)** trained on the FER (Facial Emotion Recognition) dataset.

The trained Keras model (`emotion_detection_model.keras`) is served through a **FastAPI** backend paired with a **minimal black-and-white web interface** supporting both **photo uploads** and **live webcam captures** in real time.

<br/>

## ✨ Key Features

- 🐧 **Native Ubuntu Linux workflow** — tested end-to-end on Ubuntu with `bash`, `python3-venv`, and Uvicorn
- 🎭 **7-class emotion classification** — Angry, Disgusted, Fearful, Happy, Neutral, Sad, Surprised
- 📸 **Dual input modes** — upload an image *or* capture directly from your webcam
- 🎨 **Minimal monochrome UI** — clean, distraction-free black-and-white web interface
- 🧠 **Custom CNN** built with TensorFlow / Keras (3 conv blocks + dense classification head)
- 🔄 **Auto-adaptive preprocessing** — input dimensions and color channels (grayscale or RGB) are read directly from the loaded `.keras` model

<br/>

## 🎥 Demo

<div align="center">

<!-- Replace the comment below with a screenshot or GIF of your running app -->
<!-- <img src="assets/demo.gif" width="80%" alt="Emotion Detection Web App Demo"/> -->

*Add a screenshot or short GIF of the minimal black-and-white web app running on Ubuntu at `http://127.0.0.1:8000`.*

</div>

<br/>

## 🧰 Tech Stack

<div align="center">

<img src="https://skillicons.dev/icons?i=ubuntu,linux,python,tensorflow,fastapi,html,css,js,git,github,vscode&theme=dark"/>

<br/><br/>

![Ubuntu](https://img.shields.io/badge/Ubuntu-E95420?style=flat-square&logo=ubuntu&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![Uvicorn](https://img.shields.io/badge/Uvicorn-499848?style=flat-square&logo=gunicorn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

<br/>

## 📊 Dataset

| Property | Details |
| :--- | :--- |
| **Source** | [FER — Facial Emotion Recognition](https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer) (Kaggle) |
| **Total images** | 28,709 |
| **Split** | 22,968 train / 5,741 validation (80 / 20) |
| **Image size** | 48 × 48 px |
| **Classes (7)** | `angry`, `disgusted`, `fearful`, `happy`, `neutral`, `sad`, `surprised` |

Images are loaded via `tf.keras.preprocessing.image_dataset_from_directory`, normalized to `[0, 1]`, and pipelined with `.cache()` and `.prefetch()` during training.

<br/>

## 🧠 Model Architecture

A compact custom CNN — three convolutional blocks followed by a dense classification head:

```text
Input (48×48×3)
   │
   ├─ Conv2D(32, 3×3, ReLU)  →  MaxPooling2D(2×2)
   ├─ Conv2D(64, 3×3, ReLU)  →  MaxPooling2D(2×2)
   ├─ Conv2D(128, 3×3, ReLU) →  MaxPooling2D(2×2)
   │
   ├─ Flatten
   ├─ Dense(128, ReLU)
   ├─ Dropout(0.5)
   └─ Dense(7, Softmax)  →  emotion probabilities

```

| Detail | Value |
| --- | --- |
| **Total parameters** | 356,423 (1.36 MB) |
| **Optimizer** | Adam |
| **Loss function** | Sparse Categorical Crossentropy |
| **Epochs** | 20 |
| **Batch size** | 32 |

## 📈 Training Results

| Metric | Training | Validation |
| --- | --- | --- |
| **Accuracy** | 80.28% | 52.97% |
| **Loss** | 0.4975 | 2.1968 |

> [!NOTE]
> The gap between training and validation accuracy indicates overfitting — expected from a from-scratch CNN trained without data augmentation on 48×48 images. See the [Roadmap](https://www.google.com/search?q=%23-roadmap) for planned improvements.

## 🔍 How It Works

1. The user uploads a photo or captures a webcam frame in the browser.
2. The frontend sends the image to the FastAPI inference endpoint.
3. `app/predictor.py` automatically inspects the model's expected input shape and channels, resizes the image, and applies optional `[0, 1]` pixel normalization.
4. `emotion_detection_model.keras` outputs class probabilities, which are mapped against `model/class_names.json` and returned to the UI.

## 🚀 Getting Started on Ubuntu

### 1. Prerequisites

* **Ubuntu Linux** (22.04 LTS / 24.04 LTS)
* **Python 3.10 or 3.11** (recommended for TensorFlow wheel compatibility)
* Trained model files placed inside `model/`:
* `model/emotion_detection_model.keras`
* `model/class_names.json`



### 2. Install Ubuntu System Packages

Open your terminal (`Ctrl + Alt + T`) and install `git` and `python3-venv`:

```bash
sudo apt update && sudo apt install -y git python3-venv python3-pip

```

### 3. Clone Repository & Create Virtual Environment

```bash
git clone [https://github.com/Suman18-bit/emotion-detection-app.git](https://github.com/Suman18-bit/emotion-detection-app.git)
cd emotion-detection-app

python3 -m venv .venv
source .venv/bin/activate

```

### 4. Install Dependencies & Launch FastAPI Server

```bash
pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload

```

Open **`http://127.0.0.1:8000`** in your browser (or **`http://127.0.0.1:8000/docs`** for the interactive Swagger API docs).

## ⚙️ Configuration & Troubleshooting

> [!WARNING]
> **🐧 Linux OS & Python Version Compatibility**
> * **Built on Linux OS:** All scripts, paths, and instructions are designed for Ubuntu Linux.
> * **Ubuntu 24.04+ Python 3.12+ Notice:** Newer Ubuntu releases ship with Python 3.12+, where older pinned TensorFlow wheels (such as `tensorflow==2.16.2`) may not exist. Either update `tensorflow>=2.16.2` in `requirements.txt` or create your `.venv` using Python 3.10/3.11 (via `uv venv --python 3.11` or `deadsnakes` PPA).
> * **Webcam Permissions:** Browsers on Linux restrict `getUserMedia` webcam capture to **`localhost` (`127.0.0.1`)** or **HTTPS** origins only.
> 
> 

> [!TIP]
> **Automatic Input Shape & Channel Detection**
> Input image dimensions and color channels (grayscale or RGB) are read automatically from `emotion_detection_model.keras` at startup.

> [!IMPORTANT]
> **Fixing Skewed Predictions (`NORMALIZE`)**
> If predictions look inaccurate, open `app/predictor.py` and toggle the `NORMALIZE` flag:
> * `NORMALIZE = True` — divides pixel values by `255.0` (scales to `[0, 1]`)
> * `NORMALIZE = False` — feeds raw `0–255` pixel values to the model
> 
> 

## 📁 Project Structure

```text
emotion-detection-app/
├── app/
│   ├── main.py                         # FastAPI routes & server entry point
│   ├── predictor.py                    # Model loading, preprocessing & inference
│   └── static/                         # Minimal black-and-white HTML/CSS/JS UI
├── model/
│   ├── emotion_detection_model.keras   # Trained Keras CNN model
│   └── class_names.json                # Ordered emotion class labels
├── requirements.txt                    # Python dependencies
└── README.md                           # Project documentation

```

## 🧭 Roadmap

* [x] Export trained Keras model & class mapping (`emotion_detection_model.keras` + `class_names.json`)
* [x] Build minimal black-and-white FastAPI web app on Ubuntu Linux with webcam & file upload support
* [x] Add `requirements.txt` for reproducible environment setup
* [ ] Add data augmentation (rotation, zoom, horizontal flip) to close the train/validation gap
* [ ] Experiment with transfer learning (e.g., MobileNetV2 / EfficientNet)
* [ ] Add face-detection cropping (Haar cascade / MediaPipe) before emotion inference
* [ ] Deploy live demo on Hugging Face Spaces or Render

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

## 📜 License

This project is open source and available under the [MIT License](https://www.google.com/search?q=LICENSE).

## 📫 Connect with Me
