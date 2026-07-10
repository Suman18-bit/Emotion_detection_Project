<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1a1b27,50:414868,100:bb9af7&height=260&section=header&text=Emotion%20Detection%20AI&fontSize=55&fontColor=ffffff&animation=fadeIn&fontAlignY=35&desc=CNN%20%2B%20Gradio%20%7C%20Real-Time%20Facial%20Emotion%20Recognition&descAlignY=55&descSize=18" width="100%"/>

<a href="https://colab.research.google.com/github/Suman18-bit/Emotion_detection_Project/blob/main/Emotion_Detection.ipynb" target="_blank">
  <img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&size=20&pause=1000&color=BB9AF7&center=true&vCenter=true&width=650&lines=Real-Time+Facial+Emotion+Recognition;CNN+Trained+on+the+FER+Dataset;Interactive+Gradio+Web+Application;Webcam+%2B+Image+Upload+Support" alt="Typing SVG"/>
</a>

<br/>

[![Open In Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Suman18-bit/Emotion_detection_Project/blob/main/Emotion_Detection.ipynb)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer)

![Stars](https://img.shields.io/github/stars/Suman18-bit/Emotion_detection_Project?style=for-the-badge&color=BB9AF7&labelColor=1a1b27)
![Forks](https://img.shields.io/github/forks/Suman18-bit/Emotion_detection_Project?style=for-the-badge&color=7AA2F7&labelColor=1a1b27)
![Last Commit](https://img.shields.io/github/last-commit/Suman18-bit/Emotion_detection_Project?style=for-the-badge&color=9ECE6A&labelColor=1a1b27)
![Repo Size](https://img.shields.io/github/repo-size/Suman18-bit/Emotion_detection_Project?style=for-the-badge&color=E0AF68&labelColor=1a1b27)

</div>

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
- [🚀 Getting Started](#-getting-started)
- [🎮 Usage](#-usage)
- [📁 Project Structure](#-project-structure)
- [🧭 Roadmap](#-roadmap)
- [🤝 Contributing](#-contributing)
- [📜 License](#-license)
- [📫 Connect with Me](#-connect-with-me)

<br/>

## 📖 Overview

**Emotion Detection AI** is a deep learning project that classifies human facial expressions into **7 emotions** — Angry, Disgusted, Fearful, Happy, Neutral, Sad, and Surprised — using a custom **Convolutional Neural Network (CNN)** trained on the FER (Facial Emotion Recognition) dataset. The model is wrapped in an interactive **Gradio** web app that accepts a **live webcam feed** or an **uploaded image** and returns a real-time emotion prediction.

The entire pipeline — dataset download, preprocessing, training, evaluation, and the Gradio UI — lives in a single, ready-to-run Colab notebook.

<br/>

## ✨ Key Features

- 🎭 **7-class emotion classification** — Angry, Disgusted, Fearful, Happy, Neutral, Sad, Surprised
- 📸 **Dual input modes** — upload an image *or* capture directly from your webcam
- 🧠 **Custom CNN** built from scratch with TensorFlow / Keras (3 conv blocks + dense head)
- ⚡ **Instant predictions** through a clean, interactive Gradio interface
- 📊 **Training visualizations** — accuracy & loss curves for train and validation sets
- ☁️ **GPU-accelerated training** on Google Colab (T4)
- 🔗 **One-click reproducibility** — open directly in Colab, no local setup required

<br/>

## 🎥 Demo

<div align="center">

<!-- Add a screenshot or short GIF of the running Gradio app here, e.g.: -->
<!-- <img src="assets/demo.gif" width="80%" alt="Emotion Detection Gradio App Demo"/> -->

*Add a screenshot or short GIF of the running Gradio app here — a 10–15s clip of a webcam capture getting classified works great.*

</div>

<br/>

## 🧰 Tech Stack

<div align="center">

<img src="https://skillicons.dev/icons?i=python,tensorflow,git,github,vscode&theme=dark"/>

<br/><br/>

![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square&logo=plotly&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)
![kagglehub](https://img.shields.io/badge/kagglehub-20BEFF?style=flat-square&logo=kaggle&logoColor=white)

</div>

<br/>

## 📊 Dataset

| | |
|---|---|
| **Source** | [FER — Facial Emotion Recognition](https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer) (Kaggle, via `kagglehub`) |
| **Total images** | 28,709 |
| **Split** | 22,968 train / 5,741 validation (80 / 20) |
| **Image size** | 48 × 48 px |
| **Classes (7)** | `angry` `disgusted` `fearful` `happy` `neutral` `sad` `surprised` |

Images are loaded with `tf.keras.preprocessing.image_dataset_from_directory`, normalized to `[0, 1]`, and pipelined with `.cache()` + `.prefetch()` for faster training.

<br/>

## 🧠 Model Architecture

A compact custom CNN — three convolutional blocks followed by a dense classification head:

```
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
|---|---|
| Total parameters | 356,423 (1.36 MB) |
| Optimizer | Adam |
| Loss function | Sparse Categorical Crossentropy |
| Epochs | 20 |
| Batch size | 32 |

<br/>

## 📈 Training Results

| Metric | Training | Validation |
|---|:---:|:---:|
| **Accuracy** | 80.28% | 52.97% |
| **Loss** | 0.4975 | 2.1968 |

> The gap between training and validation accuracy points to some overfitting — expected from a from-scratch CNN with no data augmentation on a fairly small 48×48 dataset. See [Roadmap](#-roadmap) for planned fixes.

<br/>

## 🔍 How It Works

1. An image (webcam capture or upload) comes in through the Gradio interface
2. It's resized to `48×48` and normalized to `[0, 1]`
3. The trained CNN runs a forward pass and outputs class probabilities
4. The highest-probability class is mapped to an emotion label and returned via `gr.Label()`

```python
def predict_emotion(image=None):
    img = tf.image.resize(image, (img_height, img_width))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    predictions = model.predict(img)
    predicted_emotion = class_names[np.argmax(predictions)]
    return predicted_emotion
```

<br/>

## 🚀 Getting Started

### Option A — Run in Google Colab (recommended, zero setup)

Click the badge below — the notebook downloads the dataset, trains the model, and launches the Gradio app automatically.

[![Open In Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Suman18-bit/Emotion_detection_Project/blob/main/Emotion_Detection.ipynb)

### Option B — Run locally

```bash
# Clone the repo
git clone https://github.com/Suman18-bit/Emotion_detection_Project.git
cd Emotion_detection_Project

# Install dependencies
pip install tensorflow gradio kagglehub numpy matplotlib

# Launch Jupyter and run all cells
jupyter notebook Emotion_Detection.ipynb
```

> `kagglehub` needs Kaggle API access to download the dataset — add your token at `~/.kaggle/kaggle.json` (or as a Colab secret) if the download step asks for authentication.

<br/>

## 🎮 Usage

1. Run every cell in the notebook top to bottom
2. Once training finishes, the last cell launches the Gradio app and prints a local URL (plus a temporary public link if you're on Colab)
3. Open the link, then either:
   - 📤 **Upload** a face photo, or
   - 🎥 **Use your webcam** for a live capture
4. The app returns the predicted emotion instantly

<br/>

## 📁 Project Structure

```
Emotion_detection_Project/
├── Emotion_Detection.ipynb   # Data pipeline + CNN training + Gradio app
└── README.md                 # Project documentation
```

<br/>

## 🧭 Roadmap

- [ ] Data augmentation (rotation, zoom, flip) to close the train/val accuracy gap
- [ ] Transfer learning with a pretrained backbone (e.g., MobileNetV2)
- [ ] Early stopping + learning rate scheduling
- [ ] Face detection preprocessing (Haar cascade / MTCNN) before classification
- [ ] Confusion matrix & per-class precision/recall
- [ ] Permanent deployment on Hugging Face Spaces
- [ ] `requirements.txt` for one-command environment setup

<br/>

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!

1. Fork the repo
2. Create a branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

<br/>

## 📜 License

No license file is set on this repo yet, so all rights are reserved by default. Consider adding the [MIT License](https://choosealicense.com/licenses/mit/) if you'd like others to freely use or build on this project.

<br/>

<div align="center">

## 📫 Connect with Me

[![GitHub](https://img.shields.io/badge/GitHub-Suman18--bit-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Suman18-bit)

<br/>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1a1b27,50:414868,100:bb9af7&height=120&section=footer" width="100%"/>

</div>
