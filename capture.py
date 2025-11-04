# capture.py
import os
import cv2
import uuid

BASE_DIR = "known_faces"
os.makedirs(BASE_DIR, exist_ok=True)
name = input("Masukkan nama folder/person (mis: rafly): ").strip()
person_dir = os.path.join(BASE_DIR, name)
os.makedirs(person_dir, exist_ok=True)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Gagal buka webcam.")
    exit()

print("Tekan SPACE untuk ambil foto, ESC untuk keluar.")
count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    cv2.imshow("Capture - Tekan SPACE untuk simpan", frame)
    k = cv2.waitKey(1) & 0xFF

    if k == 27:  # ESC
        break
    elif k == 32:  # SPACE
        fname = f"{uuid.uuid4().hex[:8]}.jpg"
        fpath = os.path.join(person_dir, fname)
        cv2.imwrite(fpath, frame)
        count += 1
        print(f"[SAVE] {fpath} (total {count})")

cap.release()
cv2.destroyAllWindows()
print("Selesai. Foto tersimpan di:", person_dir)