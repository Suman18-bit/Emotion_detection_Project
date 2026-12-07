"""Loads the Keras model once and turns an uploaded image into emotion scores."""
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "emotion_detection_model.keras"
CLASSES_PATH = BASE_DIR / "model" / "class_names.json"

# Set to False if your model already contains a Rescaling(1/255) layer
# or was trained on raw 0-255 pixels.
NORMALIZE = True


class EmotionPredictor:
    def __init__(self):
        self.model = keras.models.load_model(MODEL_PATH, compile=False)
        _, self.height, self.width, self.channels = self.model.input_shape
        self.class_names = self._load_class_names()
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    @staticmethod
    def _load_class_names():
        data = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):  # {"0": "angry", ...} or {"angry": 0, ...}
            items = list(data.items())
            if all(str(k).isdigit() for k, _ in items):
                return [v for _, v in sorted(items, key=lambda kv: int(kv[0]))]
            return [k for k, _ in sorted(items, key=lambda kv: kv[1])]
        return list(data)

    def _crop_face(self, image: Image.Image):
        gray = np.array(image.convert("L"))
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
        )
        if len(faces) == 0:
            return image, False
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        pad = int(0.1 * w)
        box = (max(x - pad, 0), max(y - pad, 0),
               min(x + w + pad, image.width), min(y + h + pad, image.height))
        return image.crop(box), True

    def _preprocess(self, image: Image.Image):
        face, found = self._crop_face(image)
        mode = "L" if self.channels == 1 else "RGB"
        face = face.convert(mode).resize((self.width, self.height))
        arr = np.asarray(face, dtype="float32")
        if NORMALIZE:
            arr /= 255.0
        if self.channels == 1:
            arr = arr[..., np.newaxis]
        return arr[np.newaxis, ...], found

    def predict(self, raw: bytes):
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
        batch, face_found = self._preprocess(image)
        probs = self.model.predict(batch, verbose=0)[0].astype("float64")
        if not np.isclose(probs.sum(), 1.0, atol=1e-3):  # logits -> probabilities
            e = np.exp(probs - probs.max())
            probs = e / e.sum()
        scores = sorted(
            ({"label": n, "score": float(p)} for n, p in zip(self.class_names, probs)),
            key=lambda s: s["score"], reverse=True,
        )
        return {"emotion": scores[0]["label"], "scores": scores, "face_detected": face_found}
