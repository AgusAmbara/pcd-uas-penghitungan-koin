# UAS Pengolahan Citra Digital (Opsi 3)

Sistem penghitungan objek koin otomatis berbasis segmentasi thresholding (Global, Otsu, Adaptive) dan operasi morfologi (Closing, Opening, Erosion, Dilation) menggunakan Python dan OpenCV.

**Identitas Mahasiswa**
- Nama: Agus Ambara Aditya Jaya
- NIM: 2615444001
- Kelas: RPL / TRPL
- Mata Kuliah: Pengolahan Citra Digital (Praktik) — MKB2658302411

## Struktur Folder
- `main.py` — skrip utama pipeline segmentasi, morfologi, penghitungan objek, dan evaluasi.
- `dataset/` — 8 citra koin uji beserta `labels.csv`.
- `output/` — hasil grafik evaluasi, gambar tahapan, dan rekap CSV.
- `PCD_RPL_UAS_2615444001.pdf` — laporan proyek UAS.

## Cara Menjalankan
```bash
pip install opencv-python numpy matplotlib
python main.py
```
