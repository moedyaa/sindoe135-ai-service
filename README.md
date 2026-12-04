# AI Service — Digitalisasi Pengelolaan Stok UMKM Frozen Food (Sindoe135 Frozen Food Ponorogo)
**ID Tim Capstone Project:** A26-CS220  
**Program:** Asah 2026 led by Dicoding supported by GoTo  
**Divisi AI Engineer (AE):**
* **Pramudya Tien Meylandri (AE015B6X1429):** Logika Klasifikasi Produk (*Fast/Slow Moving*) & Perbandingan Konfigurasi Model (*Threshold Rule* vs *K-Means Clustering*)
* **Aditya Danu Marizta (AE015B6Y0050):** Sistem Rekomendasi Restock & Ringkasan Berbasis *Generative AI* (REST API)

---

## 1. Latar Belakang dan Masalah
Sindoe135 Frozen Food Ponorogo adalah usaha makanan beku (*frozen food*) yang mengelola sekitar 100 variasi produk dengan dua pegawai yang bekerja dalam dua shift. Saat ini, pencatatan barang masuk dan penjualan masih ditulis manual di buku, terpisah dari aplikasi kasir di iPad. Cara ini sering menyebabkan salah catat, barang masuk terlewat saat pergantian shift, dan jumlah stok di catatan tidak cocok dengan isi *freezer*. Selain itu, pemesanan barang ke distributor hanya mengandalkan perkiraan pemilik usaha. Akibatnya, toko berisiko mengalami kehabisan produk yang laris atau penumpukan produk yang kurang laku hingga kedaluwarsa.

---

## 2. Tujuan Bagian AI
Komponen AI pada proyek ini dirancang untuk membantu pemilik usaha mengambil keputusan stok secara lebih tepat melalui tiga fungsi utama:
* **Menghitung Rekomendasi Restock:** Menghitung jumlah pesanan mingguan yang disarankan untuk setiap produk berdasarkan data penjualan dan sisa stok terkini.
* **Mengklasifikasikan Pergerakan Produk (*Fast/Slow Moving*):** Mengelompokkan produk ke dalam kategori cepat laku (*Fast Moving*) dan kurang laku (*Slow Moving*) agar pemilik tahu produk mana yang harus diprioritaskan atau dikurangi pesanannya.
* **Menyusun Ringkasan Saran (*Generative AI*):** Menerjemahkan angka rekomendasi restock dan status stok menjadi kalimat saran berbahasa Indonesia yang singkat dan mudah dipahami oleh pemilik usaha di halaman *dashboard*.

---

## 3. Skema Data & Ekstraksi Fitur (Selaras dengan Tim Data Science)

Berdasarkan dokumen skema data bersama tim Data Science (`refrensi.docx`) dan kesepakatan simulasi (**30 produk selama 8 minggu / 56 hari**), sistem memproses 4 tabel CSV utama dengan aturan **FEFO (*First Expired First Out*)**, batas peringatan kedaluwarsa **14 hari**, dan batas minimum sisa stok **5 unit**:

1. **`Produk.csv`**: `id_produk`, `nama_produk`, `brand`, `kategori`, `satuan_stok`, `harga_jual`
2. **`Penjualan.csv`**: `id_detail_penjualan`, `id_transaksi`, `tanggal_transaksi`, `id_produk`, `id_barang_masuk` *(FK batch FEFO)*, `jumlah_terjual`, `satuan_terjual`, `harga_jual_satuan`
3. **`Barang_masuk.csv`**: `id_barang_masuk`, `id_pembelian`, `tanggal_masuk`, `id_produk`, `jenis_penerimaan`, `jumlah_masuk`, `satuan_stok`, `harga_beli_satuan`, `tanggal_kedaluwarsa`
4. **`Penyesuaian_stok.csv`**: `id_pergerakan_stok`, `tanggal`, `id_produk`, `id_barang_masuk`, `jenis_pergerakan`, `jumlah`, `satuan_stok`, `keterangan`

Dari keempat tabel tersebut, modul `model/classifier.py` mengekstraksi fitur berikut untuk setiap produk (periode 8 minggu / 56 hari):
* **`rata_rata_mingguan`**: $\frac{\text{Total Pack Terjual Selama Periode}}{\text{Jumlah Minggu Simulasi (8 minggu)}}$ *(rumus utama yang disepakati bersama tim DS)*
* **`rata_rata_harian`**: $\frac{\text{Total Pack Terjual Selama Periode}}{\text{Jumlah Hari Simulasi (56 hari)}}$
* **`jumlah_hari_terjual`**: Jumlah hari unik produk tersebut mengalami transaksi pembelian (mengukur konsistensi permintaan).
* **`stok_akhir`**: $\max(0, \sum \text{jumlah\_masuk} - \sum \text{jumlah\_terjual} - \sum \text{jumlah\_penyesuaian})$
* **`perputaran_stok`**: $\frac{\text{Total Terjual}}{\max(\text{Stok Akhir}, 1)}$
* **`sisa_hari_kedaluwarsa`**: Selisih hari dari tanggal saat ini menuju `tanggal_kedaluwarsa` terdekat pada batch (`id_barang_masuk`) yang masih memiliki sisa stok di *freezer*.

---

## 4. Perbandingan 2 Konfigurasi Model Klasifikasi (*Fast/Slow Moving*)

Untuk menentukan metode klasifikasi terbaik, tim membandingkan dua konfigurasi model pada dataset simulasi (**30 produk *frozen food*, 934 detail transaksi selama 8 minggu / 56 hari**) menggunakan tiga metrik evaluasi yang sama:

1. **Konfigurasi 1 — Aturan Ambang Batas (*Threshold Rule* — Rumus Mean Mingguan DS):**
   * Menghitung `rata_rata_mingguan` per produk, kemudian menghitung nilai **Mean** (rata-rata seluruh produk di toko, yaitu sekitar `20.88`–`21.85` pack/minggu).
   * Produk dengan `rata_rata_mingguan > Mean` dikategorikan sebagai **Fast Moving**, dan sisanya sebagai **Slow Moving**.
2. **Konfigurasi 2 — *K-Means Clustering* ($K=2$):**
   * Mengelompokkan produk secara *multi-fitur* (`rata_rata_mingguan`, `jumlah_hari_terjual`, dan `perputaran_stok`) setelah dinormalisasi dengan *Z-Score StandardScaler*.

### Tabel Hasil Perbandingan Evaluasi Model (Simulasi 30 Produk, 8 Minggu)

| Metrik Evaluasi | Konfigurasi 1: Aturan Ambang Batas (*Threshold Mean Mingguan*) | Konfigurasi 2: *K-Means Clustering* ($K=2$) | Keterangan / Interpretasi |
| :--- | :---: | :---: | :--- |
| **1. Silhouette Score** *(semakin mendekati 1 semakin baik)* | `0.5962` | **`0.6902`** | *K-Means* menghasilkan pemisahan kelompok yang jauh lebih rapi di ruang multi-fitur. |
| **2. Davies-Bouldin Index (DBI)** *(semakin kecil semakin baik)* | `0.5865` | **`0.4632`** | *K-Means* memiliki sebaran dalam kelompok yang lebih rapat dan jarak antar cluster lebih tegas. |
| **3. Kesesuaian Kondisi Bisnis UMKM (%)** | `93.33%` (28/30 produk) | **`100.00%`** (30/30 produk) | *Threshold* yang hanya melihat rata-rata mingguan tertipu oleh produk yang jarang laku tapi sekali dibeli dalam jumlah borongan (P012: hanya laku di 8 hari dari 56 hari), serta melewatkan produk yang laku rutin setiap hari (P019: laku di 44 hari namun rata-rata mingguannya sedikit di bawah *mean*). *K-Means* berhasil mengelompokkan keduanya dengan benar karena memperhitungkan frekuensi hari terjual. |
| **4. Jumlah Produk *Fast Moving*** | 13 produk | 13 produk | *K-Means* menangkap seluruh produk yang laku konsisten setiap minggu. |
| **5. Jumlah Produk *Slow Moving*** | 17 produk | 17 produk | Termasuk produk dengan penjualan 0 (P030) yang otomatis masuk *Slow Moving*. |

> **Keputusan Implementasi Model:** Berdasarkan hasil evaluasi di atas, **Konfigurasi 2 (*K-Means Clustering* $K=2$)** dipilih sebagai model default pada fungsi REST API (`classify_products_for_api(method="kmeans")`), sementara metode *Threshold Mean Mingguan* tetap disediakan sebagai opsi pembanding (`method="threshold"`).

---

## 5. Format Input dan Output REST API (Integrasi dengan Full Stack)

### A. Format Input (`POST /api/v1/analyze-stock`)
```json
{
  "periode_hari": 56,
  "jumlah_minggu": 8,
  "produk_list": [
    {
      "id_produk": "P001",
      "nama_produk": "Dumpling Keju (Cedea)",
      "kategori": "Dumpling",
      "satuan_stok": "Pack",
      "stok_akhir": 4,
      "total_terjual": 287,
      "jumlah_hari_terjual": 43,
      "tanggal_kedaluwarsa_terdekat": "2026-12-20",
      "sisa_hari_kedaluwarsa": 26
    },
    {
      "id_produk": "P002",
      "nama_produk": "Dumpling Keju (Jafpa)",
      "kategori": "Dumpling",
      "satuan_stok": "Pack",
      "stok_akhir": 10,
      "total_terjual": 54,
      "jumlah_hari_terjual": 14,
      "tanggal_kedaluwarsa_terdekat": "2026-12-03",
      "sisa_hari_kedaluwarsa": 9
    }
  ]
}
```

### B. Format Output Response JSON
```json
{
  "status": "success",
  "metode_klasifikasi": "kmeans",
  "hasil_produk": [
    {
      "id_produk": "P001",
      "nama_produk": "Dumpling Keju (Cedea)",
      "rata_rata_mingguan": 35.875,
      "rata_rata_harian": 5.125,
      "perputaran_stok": 71.75,
      "kategori_pergerakan": "Fast Moving",
      "kebutuhan_7_hari": 36,
      "rekomendasi_restock": 32,
      "status_peringatan": "Stok Hampir Habis"
    },
    {
      "id_produk": "P002",
      "nama_produk": "Dumpling Keju (Jafpa)",
      "rata_rata_mingguan": 6.75,
      "rata_rata_harian": 0.9643,
      "perputaran_stok": 5.4,
      "kategori_pergerakan": "Slow Moving",
      "kebutuhan_7_hari": 7,
      "rekomendasi_restock": 0,
      "status_peringatan": "Mendekati Kedaluwarsa"
    }
  ],
  "ringkasan_ai": "Minggu ini, segera pesan Dumpling Keju (Cedea) sebanyak 32 Pack karena produk ini cepat laku (Fast Moving, rata-rata 36 pack/minggu) dan sisa stok tinggal 4 Pack (di bawah batas minimum 5 unit). Sementara itu, tahan pemesanan Dumpling Keju (Jafpa) karena pergerakannya lambat (Slow Moving) dan terdapat stok yang mendekati kedaluwarsa dalam 9 hari."
}
```

---

## 6. Struktur Folder & Cara Menjalankan Evaluasi / Pengujian

```text
sindoe135-ai-service/
├── README.md                  # Dokumentasi AI, Endpoint REST API & Tabel Perbandingan Model
├── requirements.txt           # Daftar pustaka Python (runtime)
├── requirements-dev.txt       # Daftar pustaka pengembangan & pengujian (pytest, httpx)
├── pytest.ini                 # Konfigurasi pytest
├── .env.example               # Contoh konfigurasi environment variable
├── generate_dummy_data.py     # Script pembuat 4 file CSV dummy (30 produk, 8 minggu)
├── data/                      # Data contoh request API (sample_products.json)
├── data_dummy/                # Dataset dummy (Produk, Penjualan, Barang_masuk, Penyesuaian_stok)
├── api/
│   ├── __init__.py
│   ├── main.py                # Aplikasi FastAPI, route, penanganan error
│   ├── schemas.py             # Skema request/response (Pydantic)
│   ├── llm.py                 # Klien API generatif berformat OpenAI
│   ├── errors.py              # Pemetaan error validasi ke 400/422
│   ├── cache.py               # Cache memori dengan masa berlaku (TTL)
│   └── config.py              # Pembacaan konfigurasi .env
├── model/
│   ├── __init__.py
│   ├── classifier.py          # Preprocessing FEFO (id_barang_masuk) + Model Threshold & K-Means
│   ├── evaluate_models.py     # Script evaluasi perbandingan Threshold vs K-Means
│   ├── restock.py             # Logika rekomendasi restock & risiko kedaluwarsa
│   └── genai_summary.py       # Ringkasan Generative AI: prompt, templat cadangan, cache
└── tests/
    ├── conftest.py            # Fixture & mock server HTTP lokal untuk tes AI
    ├── test_classifier.py     # Unit test evaluasi model & skenario data kosong/ekstrem
    ├── test_api.py            # Integration test endpoint FastAPI
    ├── test_restock.py        # Unit test logika restock
    ├── test_summary.py        # Unit test ringkasan AI & fallback templat
    ├── test_cache.py          # Unit test TTL cache
    ├── test_llm_client.py     # Unit test klien LLM
    ├── test_sample_data.py    # Tes validasi data contoh
    └── test_schemas_errors.py # Tes validasi skema & pemetaan error
```

### Perintah Menjalankan Script:
1. **Membuat ulang 4 file CSV Data Dummy (8 Minggu / 56 Hari):**
   ```bash
   python ai-service/generate_dummy_data.py
   ```
2. **Menjalankan Evaluasi & Tabel Perbandingan Model (*Threshold* vs *K-Means*):**
   ```bash
   python ai-service/model/evaluate_models.py
   ```
3. **Menjalankan Pengujian Otomatis (*Unit Tests*):**
   ```bash
   python ai-service/tests/test_classifier.py
   ```
   Atau jalankan seluruh suite pengujian (klasifikasi, restock, ringkasan AI, dan endpoint API) dengan `pytest`:
   ```bash
   pytest
   ```

---

## 7. Layanan REST API (FastAPI)

### Menjalankan Server Lokal
```bash
uvicorn api.main:app --reload
```
Buka dokumentasi interaktif di <http://127.0.0.1:8000/docs>.

### Konfigurasi `.env`
Salin `.env.example` menjadi `.env` (file `.env` tidak ikut di-commit):

| Variabel | Bawaan | Fungsi |
|---|---|---|
| `LLM_API_KEY` | kosong | Kunci API generatif. Kosong = `/summary` memakai templat |
| `LLM_BASE_URL` | endpoint OpenAI-compatible Gemini | Alamat penyedia |
| `LLM_MODEL` | `gemini-3.8-flash` | Nama model |
| `LLM_TIMEOUT_SECONDS` | `20` | Batas waktu panggilan AI |
| `SUMMARY_CACHE_TTL_SECONDS` | `86400` | Lama hasil ringkasan disimpan di memori (`0` = mati) |
| `SERVICE_API_KEY` | kosong | Jika diisi, backend wajib mengirim header `X-API-Key` |
| `RESTOCK_CRITICAL_DAYS` | `3` | Sisa hari $\le$ ini = kritis |
| `RESTOCK_WARNING_DAYS` | `7` | Sisa hari $\le$ ini = waspada |
| `RESTOCK_ORDER_COVER_DAYS` | `7` | Pesanan mingguan menutup kebutuhan sekian hari |
| `RESTOCK_SAFETY_DAYS` | `2` | Cadangan (hari penjualan) |

### Daftar Endpoint API

| Method | Path | Fungsi |
|---|---|---|
| `GET` | `/health` | Cek layanan dan apakah AI sudah dikonfigurasi |
| `POST` | `/recommend-restock` | Status stok dan jumlah pesan yang disarankan per produk |
| `POST` | `/summary` | Ringkasan saran restock dalam bahasa sederhana |

Kode HTTP: `400` (nilai/format tidak valid), `401` (`X-API-Key` salah/kosong), `422` (field wajib tidak dikirim), `503` (AI gagal dan `allow_fallback` = `false`).

---

## 8. Batasan Sistem
* **Berupa Prototype (Bukan Sistem Operasional Resmi):** Aplikasi ini dibuat untuk demonstrasi dan validasi solusi kepada UMKM, belum ditujukan untuk pemakaian operasional penuh sehari-hari.
* **Sebagian Data Uji:** Sistem menggunakan sampel 30 variasi produk selama 8 minggu sebagai data uji yang sudah distandardisasi.
* **Fitur di Luar Cakupan:** Sistem tidak mencakup prediksi permintaan musiman yang kompleks, asisten tanya jawab (*chatbot*), pemindaian *barcode*, integrasi langsung dengan aplikasi kasir iPad lama, mesin pembayaran, pencetak struk, maupun pencatatan laporan keuangan toko.
