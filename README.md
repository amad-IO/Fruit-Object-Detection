# Fruit Object Detection dengan Faster R-CNN

Sistem deteksi objek buah menggunakan arsitektur **Faster R-CNN ResNet50-FPN** berbasis *deep learning*. Model mampu mendeteksi dan melokalisasi buah di dalam gambar secara otomatis dengan menggambar *bounding box* beserta label dan tingkat keyakinan (*confidence score*).

---

## Buah yang Dapat Dideteksi

Model ini **hanya** dapat mendeteksi **3 jenis buah**:

| # | Label | Nama |
|---|-------|------|
| 1 | `apple` | Apel |
| 2 | `banana` | Pisang |
| 3 | `orange` | Jeruk |

> **Catatan:** Buah lain di luar ketiga jenis ini (mangga, anggur, pir, dll.) **tidak akan terdeteksi** karena model tidak dilatih untuk mengenalinya.

---

## Teknologi yang Digunakan

- **Model:** Faster R-CNN dengan backbone ResNet50-FPN
- **Framework:** PyTorch & Torchvision
- **Metrik:** mAP@50 (Mean Average Precision @ IoU 0.50)
- **Environment:** Jupyter Notebook (Python 3.12.6)

---

## Struktur Project

```
├── fruit/                         # Dataset (tidak disertakan di repo)
│   ├── *.jpg                      # Gambar buah
│   └── *.xml                      # Anotasi Pascal VOC
├── outputs/                       # Hasil training
│   └── best_fruit_detector.pth    # Model terbaik (tidak disertakan di repo)
├── fruit_object_detection_notebook.ipynb  # Notebook utama
├── requirements.txt               # Daftar library
├── catatan.txt                    # Panduan menjalankan program
└── README.md
```

---

## Cara Menjalankan

### 1. Install Library
```bash
pip install -r requirements.txt
```

### 2. Siapkan Dataset
Letakkan file gambar (`.jpg`) dan anotasi (`.xml`) ke dalam folder `fruit/`.
Format anotasi menggunakan standar **Pascal VOC XML**.

### 3. Jalankan Notebook
Buka `fruit_object_detection_notebook.ipynb` di Jupyter Notebook, lalu jalankan semua cell secara urut dari atas ke bawah.

### 4. Deteksi Gambar Sendiri
Jalankan cell terakhir — akan muncul jendela dialog untuk memilih gambar dari laptop Anda.

---

## Hasil Pelatihan

| Epoch | Train Loss | Val Loss | mAP@50 |
|-------|------------|----------|--------|
| 1 | 0.4990 | 0.3568 | 49.43% |
| 2 | 0.3298 | 0.2676 | 61.76% |
| **3** | **0.2300** | **0.2389** | **84.62% (Terbaik)** |

> Model terbaik disimpan di `outputs/best_fruit_detector.pth` pada Epoch 3 dengan mAP@50 = **84.62%**.

---

## Requirements

```
torch
torchvision
torchmetrics
Pillow
numpy
matplotlib
tqdm
```

Install semua sekaligus:
```bash
pip install -r requirements.txt
```

---

## Lisensi

Project ini dibuat untuk keperluan akademik.
