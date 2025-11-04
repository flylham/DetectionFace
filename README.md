# 🎭 Face Recognition System (Python + OpenCV)

Program ini adalah sistem **pengenalan wajah** berbasis Python menggunakan:

- OpenCV
- LBPH Face Recognizer
- Haar Cascade Face Detection

Program mampu:
✅ Melatih wajah berdasarkan foto di folder `known_faces/`  
✅ Menyimpan model wajah (`face_model.xml` + `labels.json`)  
✅ Mendeteksi wajah real-time via webcam  
✅ Menampilkan nama orang yang dikenali  
✅ Menampilkan "Unknown" jika wajah tidak dikenali  

---

## 📂 Struktur Folder

project/ │── train.py │── recognize.py │── README.md │── face_model.xml        ← otomatis setelah training │── labels.json           ← otomatis setelah training └── known_faces/ ├── rafly/ │   ├── 1.jpg │   └── 2.jpg └── alfa/ ├── 1.jpg └── 2.jpg

> Setiap folder dalam `known_faces` = satu orang  
> Minimal 2 foto per orang (lebih banyak = lebih akurat)

---

## ⚙️ Instalasi & Persiapan

### 1️⃣ Install Python package
```bash
pip install opencv-contrib-python numpy

> Gunakan opencv-contrib-python agar modul cv2.face tersedia




---

2️⃣ Siapkan Dataset Wajah

Buat folder wajah:

known_faces/NAMA_ORANG/Foto1.jpg
known_faces/NAMA_ORANG/Foto2.jpg
...

Contoh:

known_faces/rafly/1.jpg
known_faces/rafly/2.jpg

Foto harus:

Format JPG/PNG

Wajah terlihat jelas

Satu wajah per foto



---

🧠 Train Model

Jalankan:

python train.py

Jika berhasil, muncul file:

face_model.xml

labels.json



---

🎥 Run Real-Time Webcam Recognition

python recognize.py

Tekan Q untuk keluar.


---

📝 Catatan Penting

Masalah	Penyebab	Solusi

Model tidak ditemukan	face_model.xml hilang	Jalankan python train.py
Wajah tidak dikenali	Dataset kurang	Tambah foto, minimal 5 per orang
Error cv2.face tidak ada	OpenCV salah versi	Install opencv-contrib-python
Foto tidak terbaca	Format foto salah	Gunakan .jpg / .png



---

📌 Tips Akurasi

Gunakan 10-20 foto per orang

Variasi ekspresi & pencahayaan

Kamera jelas, jangan blur



---

👤 Author

Moch Rafly Ilhamsyah
Project: Face Recognition Python (Realtime)


---

⭐ Future Enhancement (Optional)

Support multiple cameras

Face dataset auto-capture from webcam

GUI Interface (Tkinter / PyQt / Streamlit)

Attendance system
