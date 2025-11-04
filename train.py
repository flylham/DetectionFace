# train.py
import os
import json
import cv2
import numpy as np
from PIL import Image

DATA_DIR = "known_faces"
MODEL_FILE = "face_model.xml"
LABELS_FILE = "labels.json"

# Pastikan OpenCV contrib tersedia (cv2.face)
if not hasattr(cv2, "face"):
    raise RuntimeError("cv2.face tidak ditemukan. Install opencv-contrib-python: pip install opencv-contrib-python")

# Gunakan haarcascade bawaan OpenCV (pasti ada)
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)
if face_cascade.empty():
    raise RuntimeError("Gagal load cascade dari cv2.data.haarcascades.")

recognizer = cv2.face.LBPHFaceRecognizer_create()

def prepare_image(path):
    """Buka image pakai PIL, convert ke grayscale uint8, kembalikan numpy array."""
    img = Image.open(path).convert("L")  # grayscale
    arr = np.array(img, dtype="uint8")
    return arr

def collect_faces():
    faces = []
    labels = []
    label_map = {}
    current_label = 0

    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(f"Folder '{DATA_DIR}' tidak ditemukan. Buat dan isi dengan subfolder tiap orang.")

    # iterate in sorted order for determinism
    persons = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
    if len(persons) == 0:
        raise RuntimeError(f"Tidak ada subfolder di '{DATA_DIR}'. Tambahkan folder bernama orang, mis: known_faces/rafly/")

    for person in persons:
        person_path = os.path.join(DATA_DIR, person)
        label_map[str(current_label)] = person  # store as string for JSON friendliness
        print(f"[INFO] Memproses label {current_label} => '{person}'")

        for fname in sorted(os.listdir(person_path)):
            fpath = os.path.join(person_path, fname)
            try:
                img_gray = prepare_image(fpath)
            except Exception as e:
                print(f"[WARN] Gagal buka {fpath}: {e}")
                continue

            # deteksi wajah pada foto training; jika tidak ketemu, gunakan seluruh gambar (resized)
            rects = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=4, minSize=(50,50))
            if len(rects) == 0:
                # fallback: gunakan center crop atau resize tampak penuh
                h, w = img_gray.shape
                # ambil square center crop
                side = min(h, w)
                cx = w//2; cy = h//2
                x1 = max(0, cx - side//2); y1 = max(0, cy - side//2)
                crop = img_gray[y1:y1+side, x1:x1+side]
                face_img = cv2.resize(crop, (200,200))
                faces.append(face_img)
                labels.append(current_label)
                print(f"  [FALLBACK] Menambahkan crop sebagai wajah dari {fname}")
            else:
                for (x,y,w,h) in rects:
                    face = img_gray[y:y+h, x:x+w]
                    face_resized = cv2.resize(face, (200,200))
                    faces.append(face_resized)
                    labels.append(current_label)
                    print(f"  [OK] Detected face in {fname}")

        current_label += 1

    return faces, labels, label_map

def main():
    faces, labels, label_map = collect_faces()
    print(f"[INFO] Total samples wajah: {len(faces)}")

    if len(faces) < 2:
        raise RuntimeError("Data training kurang (kurang dari 2 samples). Tambah foto tiap orang (minimal 2 orang atau lebih banyak foto).")

    recognizer.train(faces, np.array(labels))
    recognizer.write(MODEL_FILE)
    print(f"[SUCCESS] Model tersimpan ke '{MODEL_FILE}'")

    with open(LABELS_FILE, "w") as f:
        json.dump(label_map, f, indent=2)
    print(f"[SUCCESS] Label map tersimpan ke '{LABELS_FILE}': {label_map}")

if __name__ == "__main__":
    main()
