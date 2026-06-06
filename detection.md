# Fruit Object Detection dengan Faster R-CNN ResNet50

## Deskripsi Project

Project ini adalah sistem deteksi objek buah menggunakan deep learning.
Model mampu mendeteksi dan melokalisasi buah di dalam gambar secara otomatis,
dengan cara menggambar kotak (bounding box) di sekitar buah yang ditemukan
beserta nama dan tingkat keyakinan model.

Project ini dibangun menggunakan arsitektur **Faster R-CNN** dengan backbone
**ResNet50-FPN** yang sudah terbukti unggul dalam tugas object detection.

---

## Kemampuan Model

Model ini **hanya** dapat mendeteksi 3 jenis buah:

| No | Nama (Inggris) | Nama (Indonesia) |
|----|----------------|------------------|
| 1  | Apple          | Apel             |
| 2  | Banana         | Pisang           |
| 3  | Orange         | Jeruk            |

> **Penting:** Buah selain ketiga jenis di atas (contoh: mangga, pir, anggur, alpukat)
> tidak akan terdeteksi oleh model ini karena model tidak dilatih untuk mengenalinya.

---

## Performa Model

| Metrik       | Nilai    |
|--------------|----------|
| Akurasi      | ~84% mAP@50 |
| Epoch Terbaik| Epoch 2  |
| Total Epoch  | 3        |

**mAP@50** (Mean Average Precision at IoU 0.5) adalah standar pengukuran
akurasi dalam object detection. Nilai 84% berarti model berhasil mendeteksi
dengan benar sekitar 84 dari 100 buah yang ada di gambar.

---

## Struktur Project

```
week 10/
│
├── fruit/                          <- Folder dataset
│   ├── apple_01.jpg                <- Gambar buah
│   ├── apple_01.xml                <- Anotasi posisi buah (Pascal VOC)
│   ├── banana_01.jpg
│   ├── banana_01.xml
│   ├── orange_01.jpg
│   ├── orange_01.xml
│   └── ... (60 pasang file total)
│
├── outputs/                        <- Folder hasil training (dibuat otomatis)
│   ├── best_fruit_detector.pth     <- Model terbaik (mAP tertinggi)
│   ├── fruit_detector_latest.pth   <- Model dari epoch terakhir
│   ├── fruit_detector_epoch1.pth   <- Snapshot epoch 1
│   ├── fruit_detector_epoch2.pth   <- Snapshot epoch 2
│   └── fruit_detector_epoch3.pth   <- Snapshot epoch 3
│
├── fruit_object_detection_notebook.ipynb  <- Notebook utama
├── requirements.txt                <- Daftar library yang dibutuhkan
├── catatan.txt                     <- Panduan menjalankan program
└── detection.md                    <- Dokumentasi project (file ini)
```

---

## Struktur Notebook

Notebook terdiri dari 8 bagian utama:

### Import Library dan Konfigurasi
Mengimpor seluruh library yang dibutuhkan dan menetapkan konfigurasi awal
seperti device (CPU/GPU), path dataset, dan hyperparameter training.

**Konfigurasi utama:**
- `BATCH_SIZE = 1`
- `LR = 0.005` (Learning Rate)
- `EPOCHS = 3`
- `VAL_RATIO = 0.2` (20% data untuk validasi)
- `IMAGE_SIZE = 512`
- `CLASS_NAMES = ["apple", "banana", "orange"]`

---

### 1. Cek Struktur Dataset
Memeriksa kelengkapan dataset:
- Jumlah file gambar (JPG): 60 file
- Jumlah file anotasi (XML): 60 file
- Distribusi label: apple (35), banana (40), orange (42)
- Rata-rata objek per gambar: 1.95 objek

---

### 2. Transforms dan Dataset Object Detection
Mendefinisikan cara membaca dan memproses gambar beserta anotasinya:

- **`FruitDetectionDataset`**: Class custom untuk membaca gambar dan file XML
- **`ResizeDetection`**: Mengubah ukuran gambar menjadi 512x512 piksel
- **`RandomHorizontalFlipDetection`**: Membalik gambar secara acak (augmentasi)
- **`ToTensorDetection`**: Mengubah gambar menjadi format tensor PyTorch
- **`collate_fn`**: Fungsi untuk menggabungkan data dalam satu batch

---

### 3. Visualisasi Sampel dan DataLoader
Dua fungsi utama di bagian ini:

**Visualisasi Sampel:**
- Menampilkan gambar acak dari dataset beserta kotak anotasi
- Berguna untuk memverifikasi dataset sudah terbaca dengan benar
- Kotak merah berasal dari file XML (bukan hasil deteksi model)

**DataLoader:**
- Membagi 60 gambar menjadi: 48 gambar training (80%) dan 12 gambar validasi (20%)
- Pembagian menggunakan seed=42 agar konsisten

---

### 4. Model ResNet50, Loss, dan Optimizer
Mendefinisikan arsitektur model:

- **Model**: Faster R-CNN dengan backbone ResNet50-FPN
- **Pretrained**: Menggunakan bobot pretrained dari COCO dataset
- **Output head**: Diganti untuk mendeteksi 4 kelas (background + 3 buah)
- **Optimizer**: SGD dengan learning rate 0.005 dan momentum 0.9
- **Scheduler**: StepLR untuk menurunkan learning rate setiap beberapa epoch

---

### 5. Training Loop dan Validasi
Tiga fungsi inti proses training:

- **`train_one_epoch`**: Menjalankan training satu putaran penuh pada data training
  - Forward pass: gambar dimasukkan ke model, dihitung loss
  - Backward pass: bobot model diperbarui berdasarkan loss
  
- **`evaluate_loss`**: Menghitung loss pada data validasi (tanpa update bobot)

- **`evaluate_map`**: Menghitung akurasi mAP menggunakan library torchmetrics

---

### 6. Save, Load, dan Inferensi
Fungsi untuk menyimpan, memuat, dan menggunakan model:

- **`save_checkpoint`**: Menyimpan model ke file .pth
- **`load_checkpoint`**: Memuat model dari file .pth
- **`predict_image`**: Mendeteksi buah dari satu gambar
  - Score threshold: 0.5 (hanya tampilkan deteksi dengan keyakinan > 50%)
  - Top-K: 5 (maksimal 5 deteksi per gambar)
- **`plot_predictions`**: Menampilkan hasil deteksi dengan kotak merah

---

### 7. Training End-to-End
Menjalankan proses training lengkap selama 3 epoch:

Setiap epoch:
1. Jalankan `train_one_epoch` pada data training
2. Evaluasi loss pada data validasi
3. Hitung mAP pada data validasi
4. Simpan model ke `fruit_detector_epochN.pth`
5. Simpan model ke `fruit_detector_latest.pth`
6. Jika mAP terbaik, simpan ke `best_fruit_detector.pth`

---

### 8. Deteksi Gambar Buah Pilihan
Fitur tambahan untuk mendeteksi gambar dari luar dataset:
- Membuka jendela dialog untuk memilih file gambar
- Mendukung format: JPG, JPEG, PNG, BMP
- Memuat model terbaik dan menjalankan deteksi
- Menampilkan nama buah dan tingkat keyakinan (confidence)

---

## Sistem Penyimpanan Model

| File | Isi | Diperbarui |
|------|-----|------------|
| `best_fruit_detector.pth` | Model dengan mAP tertinggi | Hanya jika mAP meningkat |
| `fruit_detector_latest.pth` | Model dari epoch terakhir | Setiap akhir epoch |
| `fruit_detector_epochN.pth` | Snapshot per epoch | Setiap akhir epoch |

---

## Dataset

Dataset terdiri dari **60 gambar** buah dengan format anotasi **Pascal VOC XML**.

Setiap gambar memiliki pasangan file XML yang berisi:
- Nama buah (`<name>`)
- Koordinat kotak deteksi (`<xmin>`, `<ymin>`, `<xmax>`, `<ymax>`)

Satu gambar dapat berisi lebih dari satu buah, bahkan buah yang berbeda jenis.

---

## Library yang Digunakan

| Library | Kegunaan |
|---------|----------|
| `torch` | Framework deep learning utama |
| `torchvision` | Model Faster R-CNN dan transforms |
| `torchmetrics` | Menghitung mAP |
| `Pillow (PIL)` | Membaca dan memanipulasi gambar |
| `numpy` | Operasi numerik |
| `matplotlib` | Visualisasi hasil deteksi |
| `tqdm` | Progress bar training |
| `tkinter` | Dialog pemilihan file gambar |
| `xml.etree.ElementTree` | Membaca file anotasi XML |

---

## Spesifikasi Perangkat

### Perangkat Keras

#### Laptop 1 

| No | Komponen     | Spesifikasi                                      |
|----|--------------|--------------------------------------------------|
| 1  | Prosesor     | 12th Gen Intel Core i5-12450H (8 Core, 12 Thread)|
| 2  | RAM          | 32 GB DDR4 @ 3200MHz (2x 16GB)                  |
| 3  | GPU          | NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM)   |
| 4  | Penyimpanan  | 1TB NVMe SSD (XPG GAMMIX S70) + 512GB SSD       |
| 5  | Sistem Operasi | Windows 11 Home                                |

#### Laptop 2 

| No | Komponen     | Spesifikasi                                      |
|----|--------------|--------------------------------------------------|
| 1  | Prosesor     | Intel Core i5-11260H @ 2.60GHz (12 CPUs)        |
| 2  | RAM          | 8192 MB (8 GB) DDR4                              |
| 3  | GPU          | NVIDIA GeForce RTX 2050                          |
| 4  | Penyimpanan  | 512GB                                            |
| 5  | Sistem Operasi | Windows 11                                     |

> **Catatan:** Training dilakukan menggunakan **CPU** agar hasil konsisten
> di semua perangkat anggota kelompok. GPU tersedia namun tidak digunakan
> untuk menjaga kompatibilitas antar laptop.

---

### Perangkat Lunak

| No | Komponen           | Detail               |
|----|--------------------|----------------------|
| 1  | Sistem Operasi     | Windows 11           |
| 2  | Bahasa Pemrograman | Python 3.12.6        |
| 3  | Environment        | Jupyter Notebook     |
| 4  | Library Utama      | Torch                |
|    |                    | Torchvision          |
|    |                    | Torchmetrics         |

---

## Cara Menggunakan

Untuk panduan lengkap menjalankan program, lihat file **catatan.txt**.

Secara singkat:
1. Install library: `pip install -r requirements.txt`
2. Buka Jupyter Notebook dan jalankan semua cell secara urut
3. Tunggu proses training selesai (sekitar 15-20 menit)
4. Jalankan cell terakhir untuk mendeteksi gambar pilihan sendiri

---

## Catatan Penting

- Model hanya mendeteksi **apple, banana, dan orange**
- Gambar yang jelas dan terang menghasilkan deteksi yang lebih akurat
- Gunakan `best_fruit_detector.pth` untuk inferensi (bukan yang lain)
- Jangan jalankan training ulang jika model sudah ada di folder `outputs/`
  kecuali memang ingin melatih ulang dari awal
