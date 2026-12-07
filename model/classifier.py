"""
Modul Preprocessing & Klasifikasi Produk (Fast Moving vs Slow Moving)
Penanggung Jawab: Pramudya Tien Meylandri (AE - A26-CS220)

Selaras dengan kesepakatan Tim Data Science (refrensi.docx & Konfirmasi DS):
1. Simulasi default: 30 produk selama 8 minggu (56 hari / ~2 bulan).
2. Penjualan.csv memiliki kolom id_barang_masuk (FK ke Barang_masuk.csv berdasarkan FEFO).
3. Rumus Rata-rata Mingguan per Produk:
   rata_rata_mingguan = total_terjual / jumlah_minggu
4. Konfigurasi Model 1 (Threshold Rule dari DS):
   Produk dengan rata_rata_mingguan > Mean (rata-rata mingguan seluruh produk) -> Fast Moving,
   sisanya -> Slow Moving.
5. Konfigurasi Model 2 (K-Means Clustering K=2):
   Mengelompokkan produk berdasarkan fitur multi-dimensi yang dinormalisasi (StandardScaler):
   (rata_rata_mingguan, jumlah_hari_terjual, perputaran_stok).
"""

import csv
import math
import os
from datetime import datetime
from typing import Dict, List, Tuple


EXPIRY_WARNING_DAYS = 14
LOW_STOCK_THRESHOLD = 5
DEFAULT_PERIOD_DAYS = 56
DEFAULT_PERIOD_WEEKS = 8.0


def load_and_extract_features(
    data_dir: str,
    reference_date: str = "2026-11-24",
    period_days: int = DEFAULT_PERIOD_DAYS,
    period_weeks: float = DEFAULT_PERIOD_WEEKS,
) -> List[Dict]:
    """
    Membaca 4 file CSV skema DS (Produk, Penjualan, Barang_masuk, Penyesuaian_stok),
    melacak sisa stok per batch (id_barang_masuk), serta menghitung fitur AI:
    - total_terjual
    - rata_rata_mingguan (total_terjual / jumlah_minggu)
    - rata_rata_harian (total_terjual / jumlah_hari)
    - jumlah_hari_terjual (frekuensi hari produk terjual)
    - stok_akhir
    - perputaran_stok
    - tanggal_kedaluwarsa_terdekat & sisa_hari_kedaluwarsa (dari batch yang masih tersisa)
    """
    ref_dt = datetime.strptime(reference_date, "%Y-%m-%d")

    produk_map: Dict[str, Dict] = {}
    with open(os.path.join(data_dir, "Produk.csv"), "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row["id_produk"].strip()
            produk_map[pid] = {
                "id_produk": pid,
                "nama_produk": row["nama_produk"].strip(),
                "brand": row["brand"].strip(),
                "kategori": row["kategori"].strip(),
                "satuan_stok": row["satuan_stok"].strip(),
                "harga_jual": float(row["harga_jual"]),
                "total_masuk": 0,
                "total_terjual": 0,
                "total_penyesuaian": 0,
                "hari_terjual_set": set(),
                "batches": {},
            }

    # Barang_masuk.csv
    with open(os.path.join(data_dir, "Barang_masuk.csv"), "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row["id_produk"].strip()
            if pid in produk_map:
                bm_id = row["id_barang_masuk"].strip()
                qty_in = int(row["jumlah_masuk"])
                exp_str = row["tanggal_kedaluwarsa"].strip()
                produk_map[pid]["total_masuk"] += qty_in
                produk_map[pid]["batches"][bm_id] = {
                    "id_barang_masuk": bm_id,
                    "jumlah_masuk": qty_in,
                    "sisa_batch": qty_in,
                    "tanggal_kedaluwarsa": exp_str,
                }

    # Penjualan.csv (mendukung pelacakan id_barang_masuk langsung maupun fallback FEFO)
    with open(os.path.join(data_dir, "Penjualan.csv"), "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row["id_produk"].strip()
            if pid in produk_map:
                qty_sold = int(row["jumlah_terjual"])
                tgl_str = row["tanggal_transaksi"].strip().split(" ")[0]
                produk_map[pid]["total_terjual"] += qty_sold
                produk_map[pid]["hari_terjual_set"].add(tgl_str)

                bm_id = row.get("id_barang_masuk", "").strip()
                if bm_id and bm_id in produk_map[pid]["batches"]:
                    produk_map[pid]["batches"][bm_id]["sisa_batch"] -= qty_sold

    # Baca Penyesuaian_stok.csv
    ps_path = os.path.join(data_dir, "Penyesuaian_stok.csv")
    if os.path.exists(ps_path):
        with open(ps_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pid = row["id_produk"].strip()
                if pid in produk_map:
                    qty_adj = int(row["jumlah"])
                    produk_map[pid]["total_penyesuaian"] += qty_adj
                    bm_id = row.get("id_barang_masuk", "").strip()
                    if bm_id and bm_id in produk_map[pid]["batches"]:
                        produk_map[pid]["batches"][bm_id]["sisa_batch"] -= qty_adj

    features_list: List[Dict] = []
    for pid, p in sorted(produk_map.items()):
        stok_akhir = max(0, p["total_masuk"] - p["total_terjual"] - p["total_penyesuaian"])
        total_terjual = p["total_terjual"]
        jumlah_hari_terjual = len(p["hari_terjual_set"])
        rata_rata_mingguan = round(total_terjual / max(period_weeks, 1.0), 4)
        rata_rata_harian = round(total_terjual / max(period_days, 1), 4)
        perputaran_stok = round(total_terjual / max(stok_akhir, 1), 4)

        # Cari batch yang masih memiliki sisa_batch > 0 dengan tanggal_kedaluwarsa paling dekat
        active_batches = [
            b for b in p["batches"].values() if b["sisa_batch"] > 0
        ]
        active_batches.sort(key=lambda b: b["tanggal_kedaluwarsa"])

        if active_batches:
            nearest_exp_str = active_batches[0]["tanggal_kedaluwarsa"]
        elif p["batches"]:
            all_b = sorted(p["batches"].values(), key=lambda b: b["tanggal_kedaluwarsa"])
            nearest_exp_str = all_b[-1]["tanggal_kedaluwarsa"]
        else:
            nearest_exp_str = None

        if nearest_exp_str:
            exp_dt = datetime.strptime(nearest_exp_str, "%Y-%m-%d")
            sisa_hari_exp = (exp_dt - ref_dt).days
        else:
            nearest_exp_str = "-"
            sisa_hari_exp = 999

        peringatan = []
        if stok_akhir <= LOW_STOCK_THRESHOLD:
            peringatan.append("Stok Hampir Habis")
        if 0 < stok_akhir and sisa_hari_exp <= EXPIRY_WARNING_DAYS:
            peringatan.append("Mendekati Kedaluwarsa")
        status_peringatan = " & ".join(peringatan) if peringatan else "Aman"

        features_list.append({
            "id_produk": pid,
            "nama_produk": f"{p['nama_produk']} ({p['brand']})",
            "brand": p["brand"],
            "kategori": p["kategori"],
            "satuan_stok": p["satuan_stok"],
            "harga_jual": p["harga_jual"],
            "stok_akhir": stok_akhir,
            "total_terjual": total_terjual,
            "jumlah_hari_terjual": jumlah_hari_terjual,
            "rata_rata_mingguan": rata_rata_mingguan,
            "rata_rata_harian": rata_rata_harian,
            "perputaran_stok": perputaran_stok,
            "tanggal_kedaluwarsa_terdekat": nearest_exp_str,
            "sisa_hari_kedaluwarsa": sisa_hari_exp,
            "status_peringatan": status_peringatan,
        })

    return features_list


class ThresholdClassifier:
    """
    Konfigurasi Model 1: Aturan Ambang Batas (Threshold Rule sesuai Rumus Tim DS)
    - Menghitung rata_rata_mingguan = total_terjual / jumlah_minggu
    - Menghitung nilai Mean (rata-rata keseluruhan produk) dari rata_rata_mingguan
    - Produk dengan rata_rata_mingguan > Mean diklasifikasikan sebagai 'Fast Moving',
      sedangkan sisanya (<= Mean) sebagai 'Slow Moving'.
    """

    def __init__(self, custom_mean_threshold: float = None):
        self.custom_mean_threshold = custom_mean_threshold
        self.threshold_value: float = 0.0

    def fit_predict(self, items: List[Dict]) -> List[str]:
        if not items:
            return []
        weekly_rates = [float(x.get("rata_rata_mingguan", 0.0)) for x in items]
        if self.custom_mean_threshold is not None:
            self.threshold_value = round(float(self.custom_mean_threshold), 4)
        else:
            self.threshold_value = round(sum(weekly_rates) / len(weekly_rates), 4)

        labels = []
        for rate in weekly_rates:
            if rate > self.threshold_value and rate > 0:
                labels.append("Fast Moving")
            else:
                labels.append("Slow Moving")
        return labels


class KMeansClassifier:
    """
    Konfigurasi Model 2: K-Means Clustering (K=2) dengan StandardScaler (Z-Score Normalization).
    Menggunakan fitur multi-dimensi:
    1. rata_rata_mingguan (volume penjualan mingguan)
    2. jumlah_hari_terjual (konsistensi/frekuensi hari transaksi)
    3. perputaran_stok (rasio perputaran barang terhadap sisa stok)
    """

    def __init__(
        self,
        feature_keys: Tuple[str, ...] = ("rata_rata_mingguan", "jumlah_hari_terjual", "perputaran_stok"),
        max_iter: int = 100,
    ):
        self.feature_keys = feature_keys
        self.max_iter = max_iter
        self.means_: List[float] = []
        self.stds_: List[float] = []
        self.centroids_: List[List[float]] = []
        self.fast_cluster_idx_: int = 1

    def _standardize(self, matrix: List[List[float]]) -> List[List[float]]:
        n = len(matrix)
        d = len(self.feature_keys)
        self.means_ = [sum(row[j] for row in matrix) / n for j in range(d)]
        self.stds_ = []
        for j in range(d):
            var = sum((row[j] - self.means_[j]) ** 2 for row in matrix) / max(n, 1)
            std = math.sqrt(var)
            self.stds_.append(std if std > 1e-9 else 1.0)

        scaled = []
        for row in matrix:
            scaled.append([(row[j] - self.means_[j]) / self.stds_[j] for j in range(d)])
        return scaled

    @staticmethod
    def _euclidean(a: List[float], b: List[float]) -> float:
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def fit_predict(self, items: List[Dict]) -> Tuple[List[str], List[List[float]]]:
        if not items:
            return [], []
        if len(items) == 1:
            label = "Fast Moving" if float(items[0].get("rata_rata_mingguan", 0)) > 10.0 else "Slow Moving"
            return [label], [[0.0] * len(self.feature_keys)]

        raw_matrix = [
            [float(item.get(k, 0.0)) for k in self.feature_keys]
            for item in items
        ]
        scaled_matrix = self._standardize(raw_matrix)

        combined_scores = [sum(row) for row in scaled_matrix]
        min_idx = combined_scores.index(min(combined_scores))
        max_idx = combined_scores.index(max(combined_scores))
        centroids = [list(scaled_matrix[min_idx]), list(scaled_matrix[max_idx])]

        assignments = [0] * len(scaled_matrix)
        for step in range(self.max_iter):
            new_assignments = []
            for point in scaled_matrix:
                d0 = self._euclidean(point, centroids[0])
                d1 = self._euclidean(point, centroids[1])
                new_assignments.append(0 if d0 <= d1 else 1)

            if new_assignments == assignments and step > 0:
                break
            assignments = new_assignments

            for cluster_id in (0, 1):
                cluster_points = [scaled_matrix[i] for i, a in enumerate(assignments) if a == cluster_id]
                if cluster_points:
                    d = len(self.feature_keys)
                    centroids[cluster_id] = [
                        sum(p[j] for p in cluster_points) / len(cluster_points)
                        for j in range(d)
                    ]

        self.centroids_ = centroids
        self.fast_cluster_idx_ = 1 if sum(centroids[1]) >= sum(centroids[0]) else 0

        labels = [
            "Fast Moving" if a == self.fast_cluster_idx_ else "Slow Moving"
            for a in assignments
        ]
        return labels, scaled_matrix


def classify_products_for_api(
    produk_list: List[Dict],
    periode_hari: int = DEFAULT_PERIOD_DAYS,
    jumlah_minggu: float = DEFAULT_PERIOD_WEEKS,
    method: str = "kmeans",
) -> List[Dict]:
    """
    Fungsi siap-pakai untuk Endpoint REST API.
    Menghitung rata_rata_mingguan, rata_rata_harian, perputaran_stok, kategori_pergerakan,
    dan status_peringatan untuk setiap produk.
    """
    if not produk_list:
        return []

    if jumlah_minggu <= 0:
        jumlah_minggu = max(1.0, periode_hari / 7.0)

    enriched = []
    for item in produk_list:
        total_terjual = int(item.get("total_terjual", 0))
        stok_akhir = max(0, int(item.get("stok_akhir", 0)))
        hari_terjual = int(item.get("jumlah_hari_terjual", 0))
        rata_mingguan = round(total_terjual / max(jumlah_minggu, 1.0), 4)
        rata_harian = round(total_terjual / max(periode_hari, 1), 4)
        perputaran = round(total_terjual / max(stok_akhir, 1), 4)

        sisa_hari_exp = int(item.get("sisa_hari_kedaluwarsa", 999))
        peringatan = []
        if stok_akhir <= LOW_STOCK_THRESHOLD:
            peringatan.append("Stok Hampir Habis")
        if 0 < stok_akhir and sisa_hari_exp <= EXPIRY_WARNING_DAYS:
            peringatan.append("Mendekati Kedaluwarsa")
        status_peringatan = item.get("status_peringatan") or (" & ".join(peringatan) if peringatan else "Aman")

        row_copy = dict(item)
        row_copy.update({
            "stok_akhir": stok_akhir,
            "total_terjual": total_terjual,
            "jumlah_hari_terjual": hari_terjual,
            "rata_rata_mingguan": rata_mingguan,
            "rata_rata_harian": rata_harian,
            "perputaran_stok": perputaran,
            "status_peringatan": status_peringatan,
        })
        enriched.append(row_copy)

    if method.lower() == "threshold":
        clf = ThresholdClassifier()
        labels = clf.fit_predict(enriched)
    else:
        clf = KMeansClassifier()
        labels, _ = clf.fit_predict(enriched)

    for row, lbl in zip(enriched, labels):
        row["kategori_pergerakan"] = lbl

    return enriched


def _tidy_number(value: float) -> int | float:
    rounded = round(value, 2)
    return int(rounded) if float(rounded).is_integer() else rounded


def classify_daily_sales_products(
    products: List[Dict],
    method: str = "kmeans",
) -> Dict:
    """
    Adapter murni (tanpa dependensi FastAPI/Pydantic) untuk endpoint POST /classify.
    Menerima daftar produk berformat sama dengan /recommend-restock:
      {"id": ..., "name": ..., "stock": ..., "daily_sales": [4, 4, ...]}
    Menghitung fitur (total terjual, rata-rata harian/mingguan, hari aktif terjual,
    perputaran stok) lalu mengelompokkan produk dengan model terpilih ('kmeans' atau 'threshold').
    """
    if not products:
        return {
            "method": method.lower(),
            "counts": {"fast_moving": 0, "slow_moving": 0},
            "items": [],
        }

    feature_rows = []
    for prod in products:
        sales = [float(x) for x in prod.get("daily_sales", [])]
        stock = max(0.0, float(prod.get("stock", 0.0)))
        num_days = len(sales)
        total_sold = sum(sales)
        avg_daily = (total_sold / num_days) if num_days > 0 else 0.0
        avg_weekly = avg_daily * 7.0
        active_days = sum(1 for x in sales if x > 0)
        turnover = total_sold / max(stock, 1.0)

        feature_rows.append({
            "id": prod["id"],
            "name": prod["name"],
            "stock": stock,
            "total_terjual": total_sold,
            "rata_rata_harian": avg_daily,
            "rata_rata_mingguan": avg_weekly,
            "jumlah_hari_terjual": active_days,
            "perputaran_stok": turnover,
        })

    chosen = method.lower()
    if chosen == "threshold":
        clf = ThresholdClassifier()
        labels = clf.fit_predict(feature_rows)
    else:
        chosen = "kmeans"
        clf = KMeansClassifier()
        labels, _ = clf.fit_predict(feature_rows)

    items = []
    fast_count = 0
    slow_count = 0
    for row, lbl in zip(feature_rows, labels):
        # Produk dengan total penjualan 0 selalu dikategorikan Slow Moving
        category = "Slow Moving" if row["total_terjual"] <= 0 else lbl
        if category == "Fast Moving":
            fast_count += 1
        else:
            slow_count += 1

        items.append({
            "id": row["id"],
            "name": row["name"],
            "stock": _tidy_number(row["stock"]),
            "total_sold": _tidy_number(row["total_terjual"]),
            "avg_daily_sales": _tidy_number(row["rata_rata_harian"]),
            "avg_weekly_sales": _tidy_number(row["rata_rata_mingguan"]),
            "active_sales_days": row["jumlah_hari_terjual"],
            "stock_turnover": _tidy_number(row["perputaran_stok"]),
            "category": category,
        })

    return {
        "method": chosen,
        "counts": {"fast_moving": fast_count, "slow_moving": slow_count},
        "items": items,
    }
