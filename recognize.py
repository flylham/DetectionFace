# recognize.py
import os
import json
import cv2
import numpy as np
from time import time

MODEL_FILE = "face_model.xml"
LABELS_FILE = "labels.json"

# cek file model + labels
if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(f"Model '{MODEL_FILE}' tidak ditemukan. Jalankan: python train.py")

if not os.path.exists(LABELS_FILE):
    raise FileNotFoundError(f"Labels '{LABELS_FILE}' tidak ditemukan. Jalankan: python train.py")

# load cascade
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)
if face_cascade.empty():
    raise RuntimeError("Gagal load cascade frontalface_default.xml")

# load model
if not hasattr(cv2, "face"):
    raise RuntimeError("cv2.face tidak tersedia. Install opencv-contrib-python")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_FILE)

# load labels
with open(LABELS_FILE, "r") as f:
    label_map = json.load(f)  # keys are strings of integers

# convert keys to int -> name
label_map = {int(k): v for k, v in label_map.items()}

# threshold confidence: LBPH lower = better, eksperimen di laptopmu
CONF_THRESHOLD = 70.0

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise RuntimeError("Gagal membuka webcam (device 0).")

print("[INFO] Kamera aktif. Tekan Q untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60,60))

    for (x,y,w,h) in rects:
        face = gray[y:y+h, x:x+w]
        face_resized = cv2.resize(face, (200,200))

        label, confidence = recognizer.predict(face_resized)  # confidence: lower better
        name = label_map.get(label, "Unknown")

        # tentukan apakah benar atau unknown berdasarkan threshold
        if confidence > CONF_THRESHOLD:
            display_name = "Unknown"
            color = (0,0,255)
        else:
            display_name = name
            color = (0,255,0)

        text = f"{display_name} ({int(confidence)})"
        cv2.rectangle(frame, (x,y), (x+w, y+h), color, 2)
        cv2.putText(frame, text, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()