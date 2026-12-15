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

Berdasarkan dokumen skema data bersama tim Data Science (`refrensi.docx`) dan dataset final tim DS (**55 produk *frozen food*, 487 detail penjualan dari 305 transaksi, 175 catatan barang masuk, dan 5 penyesuaian stok pada periode 1 Oktober – 24 November 2026 / 55 hari**), sistem memproses 4 tabel CSV utama dengan aturan **FEFO (*First Expired First Out*)**, batas peringatan kedaluwarsa **14 hari**, dan batas minimum sisa stok **5 pack**:

1. **`produk.csv`**: `id_produk`, `nama_produk`, `brand`, `kategori`, `satuan_stok`, `harga_jual`
2. **`penjualan.csv`**: `id_detail_penjualan`, `id_transaksi`, `tanggal_transaksi`, `id_produk`, `id_barang_masuk` *(FK batch FEFO)*, `jumlah_terjual`, `satuan_terjual`, `harga_jual_satuan`
3. **`barang_masuk.csv`**: `id_barang_masuk`, `id_pembelian`, `tanggal_masuk`, `id_produk`, `jenis_penerimaan`, `jumlah_masuk`, `satuan_stok`, `harga_beli_satuan`, `tanggal_kedaluwarsa`
4. **`penyesuaian_stok.csv`**: `id_pergerakan_stok`, `tanggal`, `id_produk`, `id_barang_masuk`, `jenis_pergerakan`, `jumlah`, `satuan_stok`, `keterangan`

Dari keempat tabel tersebut, modul `model/classifier.py` merekonstruksi buku besar stok harian untuk **menangani hari/minggu *stock-out*** (sesuai masukan Advisor Bagian 2.2d: hari/minggu kehabisan stok tidak dihitung sebagai permintaan nol), lalu mengekstraksi **4 fitur multi-dimensi** yang distandardisasi (*Z-Score StandardScaler*) sebelum masuk ke K-Means:
* **`log_avg_weekly_sales`**: $\ln(1 + \text{rata\_rata\_mingguan\_berstok})$ — transformasi `log1p` untuk meredam sebaran penjualan miring (ala Pareto).
* **`sales_day_ratio`**: $\frac{\text{Jumlah Hari Terjual}}{\text{Hari Berstok Aktif}}$ — mengukur konsistensi permintaan harian saat barang tersedia (rentang `0.0`–`1.0`).
* **`sales_cv`**: Koefisien variasi laju penjualan mingguan ($\frac{\sigma}{\mu}$) pada minggu berstok aktif — membedakan produk laku rutin dari produk yang hanya diborong sesekali.
* **`stock_to_sales_ratio`**: $\ln\left(1 + \frac{\text{Stok Akhir}}{\max(\text{Rata-rata Mingguan}, 0.1)}\right)$ — rasio persediaan terhadap kecepatan jual.

Selain 3 kelas utama (**Fast Moving**, **Medium Moving**, **Slow Moving**), diterapkan **2 status aturan khusus** sebelum proses klastering:
* **`Data belum cukup`**: produk baru dengan jendela observasi $< 7$ hari agar tidak dipaksa masuk *Slow Moving*.
* **`Tidak bergerak`**: produk tanpa penjualan (`0`) selama periode observasi yang masih memiliki stok $> 0$ (prioritas tinggi pencegahan kedaluwarsa).

Setiap produk juga dilengkapi teks **`reason`** untuk ditampilkan di *dashboard* (misalnya: *"Rata-rata 9.42 pack/minggu, laku di 12 dari 55 hari (peringkat 1 dari 55)"*).

---

## 4. Perbandingan 2 Konfigurasi Model Klasifikasi (3 Kelas + 2 Status Aturan)

Untuk menentukan metode klasifikasi terbaik secara lebih sah (tidak hanya bergantung pada metrik internal klaster), tim membandingkan dua konfigurasi model pada **dataset final tim Data Science** (**55 produk *frozen food*, 487 detail penjualan / 305 transaksi selama 1 Oktober – 24 November 2026 / 55 hari**) menggunakan evaluasi berlapis:

1. **Konfigurasi 1 — Aturan Ambang Batas 3 Kelas (*Threshold* Persentil P33/P67):**
   * Memisahkan produk aktif menggunakan persentil ke-33 (`4.1995 pack/minggu`) dan ke-67 (`9.6938 pack/minggu`) pada rata-rata penjualan mingguan berstok (selaras dengan `analisistreshold.py` tim DS).
2. **Konfigurasi 2 — *K-Means Clustering* ($K=3$, Reproducible):**
   * Menggunakan 4 fitur multi-dimensi terstandarisasi (*Z-Score*, sudah menangani hari/minggu *stock-out*), `random_state=42`, `n_init=10` (K-Means++), lalu mengurutkan klaster menurut pusat kecepatan jual (`log_avg_weekly_sales`) agar label **Fast**, **Medium**, dan **Slow** konsisten.

### Tabel Hasil Perbandingan Evaluasi Model (Dataset Final Tim DS: 55 Produk, 55 Hari, *Stock-out Aware*)

| Metrik Evaluasi | Konfigurasi 1: *Threshold* Persentil (P33/P67) | Konfigurasi 2: *K-Means* ($K=3$, 4 Fitur) | Keterangan / Interpretasi |
| :--- | :---: | :---: | :--- |
| **1. Stabilitas Antarblok Okt vs Nov (ARI)** *(n=43 berstok ≥7h)* | `0.1829` (`48.84%`) | **`0.1875`** (**`55.81%`**) | Setelah penanganan *stock-out*, stabilitas naik tajam dari `0.0125` ke `0.1875`; *K-Means* lebih stabil daripada *Threshold*. |
| **2. Sensitivitas Ambang Threshold ($\pm 15\%$)** | `7` / `3` produk pindah | *N/A (non-threshold)* | Pergeseran ambang $\pm 15\%$ memindahkan hingga 7 produk di wilayah perbatasan (*Medium*). |
| **3. Kesesuaian Tindakan: Deteksi Risiko Expired $\le 14$h** | `100.0%` (1/1) | `100.0%` (1/1) | Produk berisiko kedaluwarsa (`P018`, stok 91 pack, sisa 10 hari) tepat masuk *Slow Moving* untuk ditahan restock. |
| **   Kesesuaian Tindakan: Fast Stok $\le 5$ (Prioritas)** | `18` produk | `16` produk | Seluruh produk *Fast Moving* dengan stok menipis (`<= 5 pack`) teridentifikasi sebagai prioritas pemesanan. |
| **4. [Pendukung] Silhouette Score** *(↑ lebih baik)* | `0.3582` | **`0.4105`** | Dilaporkan sebagai pendukung geometri klaster; *K-Means* lebih terpisah di ruang 4 fitur. |
| **   [Pendukung] Davies-Bouldin Index** *(↓ baik)* | `0.8101` | **`0.7628`** | Klaster *K-Means* lebih rapat dan memiliki tumpukan antar-klaster lebih kecil. |
| **Kesepakatan Antar-Model (*Threshold* vs *K-Means*)** | **`52/55` (`94.55%`)** | **Kappa = `0.9180` / ARI = `0.8341`** | Setelah *stock-out* ditangani, kedua metode sangat konsisten (hanya berbeda pada 3 produk perbatasan). |
| **Distribusi Kelas (55 Produk)** | 18 Fast, 19 Med, 18 Slow | 16 Fast, 22 Med, 17 Slow | Distribusi kedua model seimbang; produk cepat habis karena *stock-out* (mis. `P048`: 49 pack dalam 6 hari berstok) tepat masuk *Fast Moving*. |

> **Catatan Kejujuran & Keputusan Implementasi:**  
> Pada dataset final DS, **32 dari 55 produk pernah mengalami *stock-out*** (`29` bersisa 0 pack di akhir periode). Sesuai saran Advisor Bagian 2.2d, hari/minggu ketika stok 0 tidak lagi dihitung sebagai permintaan nol sehingga kesepakatan antar-model meningkat dari `58.18%` menjadi **`94.55%`** dan distribusi K-Means menjadi seimbang (`16 Fast, 22 Med, 17 Slow`). Pada jendela penuh 55 hari, semua produk terjual minimal 3 pack sehingga status `Tidak bergerak` & `Data belum cukup` tidak terpicu; namun pada jendela 14 hari (`POST /classify`), **9 produk berstok tanpa penjualan 14 hari terakhir** (termasuk `P018`) otomatis terdeteksi sebagai **`Tidak bergerak`**.  
> Untuk tahap validasi akhir di Minggu 4, kami merencanakan sesi singkat (20–30 menit) meminta pemilik/pegawai UMKM melabeli 30–40 produk sebagai *Fast/Medium/Slow* (`ground_truth_map` pada `model/evaluate_models.py`) guna menghitung akurasi, *macro-F1*, dan *Cohen's Kappa* terhadap *ground truth* toko.  
> Untuk saat ini, **K-Means ($K=3$, 4 fitur)** dipasang sebagai model *default* pada `POST /classify` (dengan opsi `method="threshold"` tetap tersedia apabila hasil validasi owner nanti menunjukkan metode lebih sederhana lebih disukai).

### Pemeriksaan Keseimbangan Kelas & Penanganannya
Karena data penjualan *frozen food* cenderung miring (*skewed* / hukum Pareto) dan 32 dari 55 produk sempat mengalami *stock-out*, kami memeriksa keseimbangan distribusi kelas pada `model/evaluate_models.py` (`compute_class_balance`) serta menerapkan tiga penanganan di tahap preprocessing:
1. **Transformasi `log1p`** pada laju penjualan mingguan dan rasio stok agar produk sangat laris (*outlier*) tidak menarik pusat klaster dan membuat satu kelas menumpuk.
2. **Penanganan hari/minggu *stock-out*** sehingga produk laris yang sempat habis stok tidak keliru menumpuk di kelas *Slow Moving*.
3. **Standardisasi *Z-Score*** pada keempat fitur sebelum K-Means dijalankan.

| Model | Fast Moving | Medium Moving | Slow Moving | Rasio Max/Min | Status Keseimbangan |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Threshold (P33/P67)** | `18` (`32.7%`) | `19` (`34.5%`) | `18` (`32.7%`) | `1.06x` | **Seimbang** ($\le 1.5\times$) |
| **K-Means ($K=3$, 4 Fitur)** | `16` (`29.1%`) | `22` (`40.0%`) | `17` (`30.9%`) | `1.38x` | **Seimbang** ($\le 1.5\times$) |

Hasil pemeriksaan menunjukkan kedua model menghasilkan distribusi 3 kelas yang **seimbang** (rasio kelas terbesar terhadap terkecil $\le 1.5\times$) tanpa perlu *oversampling* buatan.

---

## 5. Kontrak API Final (Dibekukan untuk Integrasi Full Stack)

Seluruh endpoint berada di `api/main.py` dengan validasi Pydantic di `api/schemas.py`. Backend Full Stack mengirimkan data JSON ke layanan AI (layanan AI tidak mengakses database secara langsung). Jika `SERVICE_API_KEY` diisi di `.env`, backend wajib menyertakan header `X-API-Key`.

### A. Cek Kesehatan Layanan — `GET /health`
**Response (`200 OK`):**
```json
{
  "status": "ok",
  "version": "0.1.0",
  "llm_configured": false
}
```

### B. Klasifikasi Produk (3 Kelas + 2 Status Aturan) — `POST /classify`
Format `products` sama persis dengan `/recommend-restock` (`ProductIn`). Field `method` bersifat opsional: `"kmeans"` *(default)* atau `"threshold"`.

**Request Body:**
```json
{
  "method": "kmeans",
  "products": [
    {
      "id": 1,
      "name": "Sosis Sapi 1kg",
      "stock": 30,
      "daily_sales": [3, 5, 6, 4, 5, 7, 5, 4, 6, 5, 5, 4, 6, 5]
    },
    {
      "id": 5,
      "name": "Kentang Goreng 1kg",
      "stock": 20,
      "daily_sales": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    },
    {
      "id": 9,
      "name": "Patty Burger Baru",
      "stock": 10,
      "daily_sales": [2, 1, 2]
    }
  ]
}
```

**Response Body (`200 OK`):**
```json
{
  "method": "kmeans",
  "counts": {
    "fast_moving": 1,
    "medium_moving": 0,
    "slow_moving": 0,
    "non_moving": 1,
    "insufficient_data": 1
  },
  "items": [
    {
      "id": 1,
      "name": "Sosis Sapi 1kg",
      "stock": 30,
      "total_sold": 70,
      "avg_daily_sales": 5,
      "avg_weekly_sales": 35,
      "active_sales_days": 14,
      "sales_day_ratio": 1,
      "sales_cv": 0.21,
      "stock_turnover": 2.33,
      "category": "Fast Moving",
      "reason": "Rata-rata 35 pack/minggu, laku di 14 dari 14 hari (peringkat 1 dari 3)."
    },
    {
      "id": 5,
      "name": "Kentang Goreng 1kg",
      "stock": 20,
      "total_sold": 0,
      "avg_daily_sales": 0,
      "avg_weekly_sales": 0,
      "active_sales_days": 0,
      "sales_day_ratio": 0,
      "sales_cv": 0,
      "stock_turnover": 0,
      "category": "Tidak bergerak",
      "reason": "Tidak ada penjualan selama 14 hari dengan sisa stok 20 pack; berisiko kedaluwarsa."
    },
    {
      "id": 9,
      "name": "Patty Burger Baru",
      "stock": 10,
      "total_sold": 5,
      "avg_daily_sales": 1.67,
      "avg_weekly_sales": 11.67,
      "active_sales_days": 3,
      "sales_day_ratio": 1,
      "sales_cv": 0.28,
      "stock_turnover": 0.5,
      "category": "Data belum cukup",
      "reason": "Data observasi baru 3 hari (minimal 7 hari), belum cukup untuk diklasifikasi."
    }
  ]
}
```

### C. Rekomendasi Restock & Risiko Kedaluwarsa — `POST /recommend-restock`
**Request Body:**
```json
{
  "as_of_date": "2026-11-23",
  "products": [
    {
      "id": 1,
      "name": "Nugget Ayam 500g",
      "stock": 12,
      "daily_sales": [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
    },
    {
      "id": 8,
      "name": "Cireng Isi",
      "stock": 60,
      "daily_sales": [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
      "expiry_date": "2026-11-28",
      "expiring_qty": 25
    }
  ]
}
```

**Response Body (`200 OK`):**
```json
{
  "as_of_date": "2026-11-23",
  "counts": { "kritis": 1, "waspada": 0, "aman": 1 },
  "rules": { "critical_days": 3, "warning_days": 7, "order_cover_days": 7, "safety_days": 2 },
  "items": [
    {
      "id": 1,
      "name": "Nugget Ayam 500g",
      "stock": 12,
      "avg_daily_sales": 4,
      "days_left": 3,
      "status": "kritis",
      "recommended_order": 24,
      "days_to_expiry": null,
      "at_risk_qty": 0,
      "expiry_risk": false,
      "note": null
    },
    {
      "id": 8,
      "name": "Cireng Isi",
      "stock": 60,
      "avg_daily_sales": 3,
      "days_left": 20,
      "status": "aman",
      "recommended_order": 0,
      "days_to_expiry": 5,
      "at_risk_qty": 10,
      "expiry_risk": true,
      "note": "10 pack diperkirakan tidak terjual sebelum kedaluwarsa (5 hari lagi)."
    }
  ]
}
```

### D. Ringkasan Saran Berbasis Generative AI — `POST /summary`
Menerima `items` langsung dari hasil `/recommend-restock`. Prompt pada `model/genai_summary.py` disusun secara terstruktur menggunakan **aturan eksplisit + 2 contoh *few-shot*** (format `<data>` → ringkasan maksimal 3 kalimat berbahasa Indonesia sederhana untuk pemilik toko) serta dilengkapi **validasi angka otomatis (`validate_ai_numbers`)** agar angka hasil AI selalu cocok dengan data input. Jika `allow_fallback: true` *(default)* dan API generatif tidak aktif/gagal/mengarang angka, sistem otomatis mengembalikan ringkasan templat (`source: "template"`) sehingga MVP tetap berjalan akurat.

**Request Body:**
```json
{
  "allow_fallback": true,
  "items": [
    {
      "id": 1,
      "name": "Nugget Ayam 500g",
      "status": "kritis",
      "stock": 12,
      "days_left": 3,
      "recommended_order": 24,
      "expiry_risk": false,
      "at_risk_qty": 0,
      "days_to_expiry": null
    }
  ]
}
```

**Response Body (`200 OK`):**
```json
{
  "summary": "Prioritas pesanan minggu ini: segera pesan Nugget Ayam 500g sebanyak 24 pack karena stok tersisa 12 pack (diperkirakan habis dalam 3 hari).",
  "source": "template",
  "cached": false,
  "fallback_reason": "llm_not_configured"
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
├── render.yaml                # Blueprint deploy otomatis ke Render (Free web service)
├── .github/workflows/ci.yml   # GitHub Actions CI: otomatis jalankan pytest & evaluasi di Linux
├── docs/                      # Dokumen tanggapan advisor & lembar_validasi_owner.csv (36 produk)
├── data/                      # Dataset final tim DS (produk, penjualan, barang_masuk, penyesuaian_stok) & sample_products.json (fixture uji API)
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
1. **Menjalankan Evaluasi & Tabel Perbandingan Model (*Threshold* vs *K-Means*) pada Dataset Final DS:**
   ```bash
   python model/evaluate_models.py
   ```
   Setelah sesi pelabelan pemilik/pegawai UMKM selesai pada `docs/lembar_validasi_owner.csv`, jalankan dengan flag `--ground-truth` untuk menghitung Akurasi, *Macro-F1*, dan *Cohen's Kappa* terhadap label asli toko:
   ```bash
   python model/evaluate_models.py --ground-truth docs/lembar_validasi_owner.csv
   ```
2. **Menjalankan Pengujian Otomatis (*Unit Tests*):**
   ```bash
   python tests/test_classifier.py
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

### Deployment Online (Render Blueprint)
Repositori sudah dilengkapi [render.yaml](render.yaml) untuk deploy langsung ke **Render Free Web Service** (`healthCheckPath: /health`, region `singapore`). Di dashboard Render cukup hubungkan repo ini (Blueprint) lalu isi 2 secret environment variable: `SERVICE_API_KEY` (kunci internal untuk backend FS) dan `LLM_API_KEY` (API Key Gemini dari Google AI Studio).

### Konfigurasi `.env`
Salin `.env.example` menjadi `.env` (file `.env` tidak ikut di-commit):

| Variabel | Bawaan | Fungsi |
|---|---|---|
| `LLM_API_KEY` | kosong | Kunci API generatif. Kosong = `/summary` memakai templat |
| `LLM_BASE_URL` | endpoint OpenAI-compatible Gemini | Alamat penyedia |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Nama model |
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
| `POST` | `/classify` | Klasifikasi produk (`Fast Moving`, `Medium Moving`, `Slow Moving`, `Tidak bergerak`, `Data belum cukup`) beserta alasan singkat (`reason`) |
| `POST` | `/recommend-restock` | Status stok dan jumlah pesan yang disarankan per produk |
| `POST` | `/summary` | Ringkasan saran restock dalam bahasa sederhana |

Kode HTTP: `400` (nilai/format tidak valid), `401` (`X-API-Key` salah/kosong), `422` (field wajib tidak dikirim), `503` (AI gagal dan `allow_fallback` = `false`).

---

## 8. Sumber Data, API, dan Library yang Digunakan
* **Dataset & Skema Data:** Dataset final tim Data Science berisi 55 produk *frozen food* selama periode 1 Oktober – 24 November 2026 (`data/produk.csv`, `data/penjualan.csv`, `data/barang_masuk.csv`, `data/penyesuaian_stok.csv`) serta `data/sample_products.json` sebagai fixture uji endpoint REST API untuk UMKM Sindoe135 Frozen Food Ponorogo.
* **API Generative AI:** Google Gemini API (endpoint *OpenAI-compatible*) / OpenAI Chat Completions API untuk ringkasan saran mingguan di `POST /summary`.
* **Library Python Utama:** `fastapi` (framework REST API), `uvicorn` (ASGI server), `pydantic` (validasi skema JSON), `requests` (HTTP client LLM), `python-dotenv` (konfigurasi `.env`), `pytest` & `httpx` (pengujian otomatis). Modul klasifikasi dan evaluasi (`model/classifier.py`, `model/evaluate_models.py`) dibangun menggunakan pustaka standar Python 3.12 agar ringan dan mudah di-deploy.

---

## 9. Batasan Sistem
* **Berupa Prototype (Bukan Sistem Operasional Resmi):** Aplikasi ini dibuat untuk demonstrasi dan validasi solusi kepada UMKM, belum ditujukan untuk pemakaian operasional penuh sehari-hari.
* **Sebagian Data Uji:** Sistem dievaluasi menggunakan dataset final tim DS berisi 55 variasi produk selama periode 55 hari (1 Oktober – 24 November 2026) yang sudah distandardisasi.
* **Fitur di Luar Cakupan:** Sistem tidak mencakup prediksi permintaan musiman yang kompleks, asisten tanya jawab (*chatbot*), pemindaian *barcode*, integrasi langsung dengan aplikasi kasir iPad lama, mesin pembayaran, pencetak struk, maupun pencatatan laporan keuangan toko.
