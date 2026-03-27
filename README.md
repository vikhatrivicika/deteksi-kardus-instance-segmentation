# 📦 Deteksi Kardus - Instance Segmentation

> Aplikasi web deteksi kardus menggunakan Instance Segmentation dengan perbandingan dua model: **ResNet50 (Default)** vs **MobileNetV3 Small (Custom)**. Dibangun dengan Detectron2 dan Streamlit.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?style=flat-square&logo=streamlit)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?style=flat-square&logo=pytorch)
![Detectron2](https://img.shields.io/badge/Detectron2-Facebook%20AI-blue?style=flat-square)
![Status](https://img.shields.io/badge/Status-Production-green?style=flat-square)

---

## 📄 Publikasi

Project ini merupakan implementasi dari penelitian yang telah dipublikasikan:

> **Improvement of FPS and Efficiency of Parameters Mask R-CNN with MobileNetV3 Small for Cardboard Detection**
>
> Vikha Tri Vicika, Jamaludin Indra, Sutan Faisal, Hanny Hikmayanti
>
> 📰 *Digital Zone: Jurnal Teknologi Informasi & Komunikasi*, Volume 16, Issue 1, May 2025, pp. 26-36
>
> 🔗 DOI: [10.31849/digitalzone.v16i1.19680](https://doi.org/10.31849/digitalzone.v16i1.19680) | e-ISSN: 2477-3255 | ISSN: 2086-4884

---

## 📸 Screenshot

### 🖼️ Upload Gambar
![Upload](screenshots/upload.png)

### 🔬 Hasil Deteksi
![Result](screenshots/result.png)

---

## ✨ Fitur Utama

- **Upload Gambar** — Support format `.jpg` dan `.png`
- **Deteksi Otomatis** — Instance segmentation dengan bounding box dan mask
- **Perbandingan 2 Model** — ResNet50 vs MobileNetV3 ditampilkan berdampingan
- **Pengukuran Waktu** — Menampilkan waktu inferensi masing-masing model dalam milidetik
- **Jumlah Objek** — Menampilkan total objek yang terdeteksi per model
- **4 Kelas Deteksi** — Sky, Fatqua, Levios, Elvios

---

## 📊 Hasil Penelitian

### Perbandingan Parameter & Ukuran Model

| Model | Parameters | Ukuran |
|-------|-----------|--------|
| Mask R-CNN Default (ResNet50) | 43,934,184 | 334.9 MB |
| Mask R-CNN Custom (MobileNetV3 Small) | 20,857,704 | 159.3 MB |

✅ Model custom **52.5% lebih ringan** dari model default!

### Perbandingan FPS

| Model | Rata-rata FPS |
|-------|--------------|
| Default (ResNet50) | 7.92 FPS |
| Custom (MobileNetV3 Small) | **10.92 FPS** |

✅ Model custom **38% lebih cepat** dalam inferensi!

### Perbandingan Akurasi (mAP @ IoU 0.50-0.95)

| Model | Precision | Recall |
|-------|-----------|--------|
| Default (ResNet50) | 95.5% | 96.8% |
| Custom (MobileNetV3 Small) | 84.6% | 88.0% |

---

## 🤖 Model

| Model | Backbone | Ukuran | Keterangan |
|-------|----------|--------|------------|
| Default | ResNet50 + FPN | 335MB | Model standar Mask R-CNN |
| Custom | MobileNetV3 Small + FPN | 160MB | Model ringan hasil training sendiri |

### 📥 Download Model

Karena ukuran model terlalu besar untuk GitHub, model disimpan di Google Drive:

👉 **[Download Models (Google Drive)](https://drive.google.com/drive/folders/1Qiujtx-wByCHzluzcITIF8kEKKmTqKkd?usp=sharing)**

Setelah download, letakkan file di folder `models/`:
```
models/
├── custom_model.pth
└── default_model.pth
```

---

## 🛠️ Tech Stack

| Komponen | Teknologi |
|----------|-----------|
| Web App | Streamlit |
| Deep Learning | PyTorch + Detectron2 |
| Computer Vision | OpenCV |
| Backbone Custom | MobileNetV3 Small |
| Backbone Default | ResNet50 |
| Training Platform | Google Colab (T4 GPU) |
| Anotasi Dataset | Roboflow |

---

## ⚙️ Instalasi & Menjalankan Project

### Prasyarat
- Python 3.10+
- pip

### 1. Clone Repository
```bash
git clone https://github.com/vikhatrivicika/deteksi-kardus-instance-segmentation.git
cd deteksi-kardus-instance-segmentation
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Install Detectron2
```bash
pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

### 4. Download Model
Download model dari Google Drive di link atas, lalu letakkan di folder `models/`.

### 5. Jalankan Aplikasi
```bash
streamlit run app.py
```

Buka di browser: `http://localhost:8501`

---

## 📁 Struktur Folder

```
deteksi-kardus-instance-segmentation/
├── app.py                      # Main Streamlit application
├── build_mobilenetv3.py        # Custom MobileNetV3 backbone
├── requirements.txt
├── .gitignore
├── models/                     # File model (download dari Google Drive)
│   ├── custom_model.pth
│   └── default_model.pth
└── screenshots/                # Screenshot aplikasi
    ├── upload.png
    └── result.png
```

---

## 🧬 Cara Kerja

1. **Upload** — Pengguna upload gambar kardus
2. **Inferensi** — Kedua model memproses gambar secara paralel
3. **Visualisasi** — Hasil segmentasi ditampilkan berdampingan
4. **Perbandingan** — Waktu inferensi dan jumlah objek masing-masing model ditampilkan

---

## 📂 Dataset

- **Total data:** 639 foto per produk (Sky, Fatqua, Levios, Elvios)
- **Training : Validation** = 88% : 12%
- **Total instances training:** 2,792 | **Validasi:** 236
- **Anotasi:** Polygon segmentation via Roboflow
- **Augmentasi:** Rotation, Brightness, Blur

---

## 👨‍💻 Developer

**Vikha Tri Vicika** — Universitas Buana Perjuangan Karawang

> Dibuat dengan ❤️ menggunakan PyTorch, Detectron2 & Streamlit

---

## 📄 License

Project ini bersifat open source untuk keperluan akademik.

---

## 🔗 Citation

Jika kamu menggunakan project atau model ini, silakan sitasi jurnal berikut:

```
Vicika, V. T., Indra, J., Faisal, S., & Hikmayanti, H. (2025). 
Improvement of FPS and Efficiency of Parameters Mask R-CNN with MobileNetV3 Small 
for Cardboard Detection. Digital Zone: Jurnal Teknologi Informasi & Komunikasi, 16(1), 26-36. 
https://doi.org/10.31849/digitalzone.v16i1.19680
```
