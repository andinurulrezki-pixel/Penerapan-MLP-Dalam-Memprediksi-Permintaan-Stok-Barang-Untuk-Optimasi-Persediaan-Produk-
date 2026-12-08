# Penerapan MLP dalam Memprediksi Permintaan Stok Barang untuk Optimasi Persediaan Produk

Proyek ini menerapkan **Multilayer Perceptron (MLP)** untuk memprediksi permintaan harian (`sales`) suatu produk, lalu hasil prediksinya dipakai untuk menghitung **Safety Stock** dan **Reorder Point (ROP)** agar persediaan lebih optimal. Performa MLP dibandingkan dengan **LSTM** sebagai model pembanding (baseline).

Seluruh sistem berupa satu Jupyter Notebook (`KodeProgram.ipynb`), bukan aplikasi web atau desktop.

## Isi Repositori

| File | Keterangan |
|------|------------|
| `KodeProgram.ipynb` | Kode utama: preprocessing, pelatihan model, evaluasi, dan perhitungan stok |
| `Gambar_3_Kurva_Loss_MLP_vs_LSTM.png` | Kurva loss latih dan validasi MLP vs LSTM (Gambar 3) |
| `Gambar_4_Kurva_Prediksi_MLP_vs_LSTM.png` | Prediksi vs data aktual pada data uji (Gambar 4) |
| `kurva_loss_mlp_vs_lstm.png`, `grafik_perbandingan_mlp_vs_lstm.png` | Versi lain dari grafik di atas |
| `dataset_persediaan_mlp_merged.csv` | Dataset yang dibaca notebook (**lihat catatan di bagian Dataset**) |

## Dataset

Notebook membaca file `dataset_persediaan_mlp_merged.csv` dengan lima kolom inti:

| Kolom | Keterangan |
|-------|------------|
| `date` | Tanggal transaksi (mulai 2025-01-01) |
| `store_nbr` | Nomor toko |
| `family` | Kategori produk: AUTOMOTIVE, BEVERAGES, CLEANING, GROCERIES |
| `sales` | Jumlah permintaan (target prediksi) |
| `onpromotion` | Jumlah item yang sedang promo |

Total data: **720 baris**.

> **Catatan:** file CSV ini harus berada di folder yang sama dengan notebook. Jika belum ada di repositori, tambahkan terlebih dahulu, kalau tidak notebook akan error `FileNotFoundError` pada sel kedua.

## Alur Sistem

1. **Preprocessing**
   - Mengambil fitur hari dalam seminggu (`day_of_week`) dari `date`.
   - Label Encoding pada `family`.
   - Normalisasi Z-Score (`StandardScaler`) pada fitur dan target.
2. **Model**
   - MLP (4-5-1): 1 hidden layer, 5 neuron, aktivasi sigmoid (logistic), optimizer Adam.
   - MLP (4-10-1): 1 hidden layer, 10 neuron, aktivasi sigmoid, optimizer Adam.
   - LSTM (baseline): 1 layer LSTM 32 unit + Dense(1), 100 epoch, batch size 16.
   - Fitur input: `store_nbr`, `family_encoded`, `onpromotion`, `day_of_week`.
3. **Evaluasi**: data dibagi berurutan (tanpa diacak) dengan tiga skenario rasio latih:uji, yaitu 70:30, 80:20, dan 90:10. Metriknya adalah WMAE (bobot 5x untuk data saat promo), MAE, RMSE, dan waktu komputasi. Hasil disimpan ke `hasil_perbandingan_mlp_vs_lstm.csv`.
4. **Optimasi persediaan**: dihitung dari prediksi skenario 80:20 dengan service factor Z = 1,65 (service level 95%) dan lead time L = 3 hari.
   - Safety Stock = Z × σ × √L
   - ROP = (rata-rata prediksi × L) + Safety Stock

## Hasil

Rata-rata dari tiga skenario split:

| Model | WMAE | MAE | RMSE | Waktu (detik) |
|-------|------|-----|------|---------------|
| MLP (4-5-1) | 109,22 | 108,44 | **126,67** | 0,17 |
| MLP (4-10-1) | 109,08 | **108,37** | 126,77 | **0,10** |
| LSTM (baseline) | **108,71** | 108,90 | 128,63 | 11,01 |

Perhitungan persediaan (skenario 80:20):

| Model | Rata-rata Prediksi (unit/hari) | Safety Stock | ROP |
|-------|-------------------------------|--------------|-----|
| MLP (4-5-1) | 290,22 | 44,95 | 915,62 |
| MLP (4-10-1) | 290,15 | 58,99 | 929,44 |
| LSTM | 290,13 | 87,88 | 958,25 |

**Kesimpulan:**
- Selisih akurasi ketiga model sangat kecil (MAE hanya berbeda sekitar 0,5 unit; pada WMAE LSTM sedikit lebih baik).
- Keunggulan utama MLP adalah **komputasi jauh lebih cepat** (sekitar 0,1 detik vs sekitar 11 detik untuk LSTM).
- Safety Stock dan ROP dari MLP lebih kecil dibanding LSTM, sehingga kebutuhan stok penyangga lebih rendah.
- Dataset hanya 720 baris, jadi hasil ini belum bisa digeneralisasi ke data yang lebih besar.

## Cara Menjalankan

### Opsi 1: Google Colab (tanpa instalasi)
1. Buka https://colab.research.google.com
2. Pilih **File → Open notebook → GitHub**, tempel URL repositori ini, lalu pilih `KodeProgram.ipynb`.
3. Unggah `dataset_persediaan_mlp_merged.csv` ke panel **Files** di Colab.
4. Klik **Runtime → Run all**.

### Opsi 2: Komputer lokal
1. Unduh repositori (**Code → Download ZIP**) atau jalankan:
   ```bash
   git clone https://github.com/andinurulrezki-pixel/Penerapan-MLP-Dalam-Memprediksi-Permintaan-Stok-Barang-Untuk-Optimasi-Persediaan-Produk-.git
   ```
2. Pastikan Python 3.9+ terpasang, lalu instal library:
   ```bash
   pip install jupyter numpy pandas matplotlib scikit-learn tensorflow
   ```
3. Letakkan `dataset_persediaan_mlp_merged.csv` di folder yang sama dengan notebook.
4. Jalankan `jupyter notebook`, buka `KodeProgram.ipynb`, lalu jalankan semua sel dari atas ke bawah (**Run All**).

Keluaran yang dihasilkan: `hasil_perbandingan_mlp_vs_lstm.csv`, `Gambar_3_Kurva_Loss_MLP_vs_LSTM.png`, dan `Gambar_4_Kurva_Prediksi_MLP_vs_LSTM.png`.

## Catatan

- Notebook memakai random seed 42, sehingga hasil MLP relatif konsisten. Hasil LSTM bisa sedikit berbeda antar mesin.
- Peringatan `tf.function retracing` dari TensorFlow saat menjalankan sel 4 aman diabaikan.

## Penulis

andinurulrezki-pixel
