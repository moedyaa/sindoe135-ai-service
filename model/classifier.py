"""
Modul Preprocessing & Klasifikasi Produk (Fast / Medium / Slow Moving)
Penanggung Jawab: Pramudya Tien Meylandri (AE - A26-CS220)

Perbaikan sesuai masukan Advisor (Bagian 2.2):
1. Tiga kelas utama: 'Fast Moving', 'Medium Moving', 'Slow Moving'.
2. Dua status aturan khusus (dipisahkan sebelum klastering):
   - 'Data belum cukup': produk baru dengan hari observasi < 7 hari.
   - 'Tidak bergerak': produk tanpa penjualan (0) selama periode observasi yang masih memiliki stok > 0.
3. Empat fitur multi-dimensi (standarisasi Z-Score sebelum K-Means):
   - log_avg_weekly_sales : log1p(rata-rata penjualan mingguan) untuk meredam sebaran miring (Pareto)
   - sales_day_ratio      : rasio hari yang ada penjualan terhadap hari observasi
   - sales_cv             : koefisien variasi penjualan mingguan (std / mean)
   - stock_to_sales_ratio : log1p(stok_akhir / max(rata_rata_mingguan, 0.1))
4. Dua konfigurasi model yang adil dan reproducible:
   - Konfigurasi 1 (ThresholdClassifier): persentil 3 kelas (P33 & P67) pada rata-rata mingguan.
   - Konfigurasi 2 (KMeansClassifier): K=3 dengan random_state=42, n_init=10 (K-Means++),
     dan pengurutan klaster berdasarkan pusat kecepatan jual.
5. Penjelasan singkat (reason) per produk untuk ditampilkan pada dashboard pemilik.
"""

import csv
import math
import os
import random
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple


EXPIRY_WARNING_DAYS = 14
LOW_STOCK_THRESHOLD = 5
MIN_OBSERVATION_DAYS = 7
DEFAULT_PERIOD_DAYS = 56
DEFAULT_PERIOD_WEEKS = 8.0


def _percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (q / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[int(f)] * (c - k) + sorted_vals[int(c)] * (k - f)


def _compute_cv(values: List[float]) -> float:
    if not values:
        return 0.0
    mean_v = sum(values) / len(values)
    if mean_v <= 1e-9:
        return 0.0
    var_v = sum((v - mean_v) ** 2 for v in values) / len(values)
    return round(math.sqrt(var_v) / mean_v, 4)


def _tidy_number(value: float) -> int | float:
    rounded = round(value, 2)
    return int(rounded) if float(rounded).is_integer() else rounded


def _resolve_csv_path(data_dir: str, *candidates: str) -> str:
    """Mencari file CSV secara aman di OS case-sensitive (Linux) maupun Windows."""
    for name in candidates:
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            return path
    return os.path.join(data_dir, candidates[0])


def load_and_extract_features(
    data_dir: str,
    reference_date: str = "2026-11-24",
    start_date: Optional[str] = "2026-10-01",
    period_days: int = DEFAULT_PERIOD_DAYS,
) -> List[Dict]:
    """
    Membaca 4 file CSV skema DS (produk, penjualan, barang_masuk, penyesuaian_stok)
    pada rentang [start_date, reference_date], melacak sisa stok per batch (FEFO)
    dan buku besar harian (menangani hari/minggu stock-out sesuai Advisor 2.2d agar
    hari kehabisan stok tidak dihitung sebagai permintaan nol), serta mengekstrak
    4 fitur multi-dimensi dan hari observasi per produk.
    """
    ref_dt = datetime.strptime(reference_date, "%Y-%m-%d")
    start_dt = datetime.strptime(start_date, "%Y-%m-%d") if start_date else None

    if start_dt is not None:
        window_days = max(1, (ref_dt - start_dt).days + 1)
    else:
        window_days = max(1, period_days)
    num_weeks_window = max(1, math.ceil(window_days / 7))

    produk_map: Dict[str, Dict] = {}
    produk_path = _resolve_csv_path(data_dir, "produk.csv", "Produk.csv")
    with open(produk_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pid = row["id_produk"].strip()
            produk_map[pid] = {
                "id_produk": pid,
                "nama_produk": row["nama_produk"].strip(),
                "brand": row["brand"].strip(),
                "kategori": row["kategori"].strip(),
                "satuan_stok": row["satuan_stok"].strip(),
                "harga_jual": float(row["harga_jual"]),
                "total_masuk": 0,
                "total_terjual_all": 0,
                "total_penyesuaian": 0,
                "in_by_day": defaultdict(int),
                "out_by_day": defaultdict(int),
                "adj_by_day": defaultdict(int),
                "earliest_in_dt": None,
                "batches": {},
            }

    # Baca barang_masuk.csv (hingga reference_date)
    bm_path = _resolve_csv_path(data_dir, "barang_masuk.csv", "Barang_masuk.csv")
    with open(bm_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pid = row["id_produk"].strip()
            if pid not in produk_map:
                continue
            tgl_str = row["tanggal_masuk"].strip()
            in_dt = datetime.strptime(tgl_str, "%Y-%m-%d")
            if in_dt > ref_dt:
                continue
            bm_id = row["id_barang_masuk"].strip()
            qty_in = int(row["jumlah_masuk"])
            exp_str = row["tanggal_kedaluwarsa"].strip()
            produk_map[pid]["total_masuk"] += qty_in
            produk_map[pid]["in_by_day"][tgl_str] += qty_in
            if produk_map[pid]["earliest_in_dt"] is None or in_dt < produk_map[pid]["earliest_in_dt"]:
                produk_map[pid]["earliest_in_dt"] = in_dt
            produk_map[pid]["batches"][bm_id] = {
                "id_barang_masuk": bm_id,
                "jumlah_masuk": qty_in,
                "sisa_batch": qty_in,
                "tanggal_kedaluwarsa": exp_str,
            }

    # Baca penjualan.csv
    pj_path = _resolve_csv_path(data_dir, "penjualan.csv", "Penjualan.csv")
    with open(pj_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pid = row["id_produk"].strip()
            if pid not in produk_map:
                continue
            tgl_str = row["tanggal_transaksi"].strip().split(" ")[0]
            sale_dt = datetime.strptime(tgl_str, "%Y-%m-%d")
            if sale_dt > ref_dt:
                continue
            qty_sold = int(row["jumlah_terjual"])
            produk_map[pid]["total_terjual_all"] += qty_sold
            produk_map[pid]["out_by_day"][tgl_str] += qty_sold

            bm_id = row.get("id_barang_masuk", "").strip()
            if bm_id and bm_id in produk_map[pid]["batches"]:
                produk_map[pid]["batches"][bm_id]["sisa_batch"] -= qty_sold

    # Baca penyesuaian_stok.csv
    ps_path = _resolve_csv_path(data_dir, "penyesuaian_stok.csv", "Penyesuaian_stok.csv")
    if os.path.exists(ps_path):
        with open(ps_path, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                pid = row["id_produk"].strip()
                if pid not in produk_map:
                    continue
                tgl_str = row["tanggal"].strip().split(" ")[0]
                ps_dt = datetime.strptime(tgl_str, "%Y-%m-%d")
                if ps_dt > ref_dt:
                    continue
                qty_adj = int(row["jumlah"])
                produk_map[pid]["total_penyesuaian"] += qty_adj
                produk_map[pid]["adj_by_day"][tgl_str] += qty_adj
                bm_id = row.get("id_barang_masuk", "").strip()
                if bm_id and bm_id in produk_map[pid]["batches"]:
                    produk_map[pid]["batches"][bm_id]["sisa_batch"] -= qty_adj

    features_list: List[Dict] = []
    for pid, p in sorted(produk_map.items()):
        stok_akhir = max(0, p["total_masuk"] - p["total_terjual_all"] - p["total_penyesuaian"])

        # Rekonstruksi buku besar stok harian untuk memisahkan hari berstok vs hari stock-out
        if p["earliest_in_dt"] is not None:
            eff_start = max(start_dt, p["earliest_in_dt"]) if start_dt else p["earliest_in_dt"]
            observation_days = max(0, (ref_dt - eff_start).days + 1)
            win_origin = start_dt if start_dt is not None else eff_start
            replay_start = min(p["earliest_in_dt"], win_origin)

            running_stock = 0
            in_stock_days = 0
            stockout_days = 0
            total_terjual = 0
            jumlah_hari_terjual = 0
            weekly_sold = [0.0] * num_weeks_window
            weekly_in_stock = [0] * num_weeks_window

            cur = replay_start
            while cur <= ref_dt:
                d_str = cur.strftime("%Y-%m-%d")
                q_in = p["in_by_day"][d_str]
                q_out = p["out_by_day"][d_str]
                q_adj = p["adj_by_day"][d_str]
                avail = running_stock + q_in

                if cur >= eff_start:
                    wk_idx = min((cur - win_origin).days // 7, num_weeks_window - 1)
                    if avail > 0 or q_out > 0:
                        in_stock_days += 1
                        weekly_in_stock[wk_idx] += 1
                    else:
                        stockout_days += 1
                    if q_out > 0:
                        total_terjual += q_out
                        jumlah_hari_terjual += 1
                        weekly_sold[wk_idx] += q_out

                running_stock = max(0, avail - q_out - q_adj)
                cur += timedelta(days=1)

            # Hitung laju mingguan ternormalisasi hanya pada minggu yang memiliki stok tersedia
            active_weekly_rates = [
                (weekly_sold[w] / weekly_in_stock[w]) * 7.0
                for w in range(num_weeks_window)
                if weekly_in_stock[w] > 0
            ]
        else:
            observation_days = 0
            in_stock_days = 0
            stockout_days = 0
            total_terjual = 0
            jumlah_hari_terjual = 0
            active_weekly_rates = []

        # Gunakan hari berstok (in_stock_days) agar hari stock-out tidak dianggap permintaan nol
        eff_days = max(in_stock_days, 1)
        eff_weeks = max(eff_days / 7.0, 1.0 / 7.0)
        rata_rata_harian = round(total_terjual / eff_days, 4)
        rata_rata_mingguan = round(total_terjual / eff_weeks, 4)
        sales_day_ratio = round(jumlah_hari_terjual / eff_days, 4)
        sales_cv = _compute_cv(active_weekly_rates)
        perputaran_stok = round(total_terjual / max(stok_akhir, 1), 4)
        stock_to_sales_ratio = round(math.log1p(stok_akhir / max(rata_rata_mingguan, 0.1)), 4)
        log_avg_weekly = round(math.log1p(rata_rata_mingguan), 4)

        active_batches = [b for b in p["batches"].values() if b["sisa_batch"] > 0]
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
            "observation_days": observation_days,
            "in_stock_days": in_stock_days,
            "stockout_days": stockout_days,
            "total_terjual": total_terjual,
            "jumlah_hari_terjual": jumlah_hari_terjual,
            "rata_rata_mingguan": rata_rata_mingguan,
            "rata_rata_harian": rata_rata_harian,
            "log_avg_weekly_sales": log_avg_weekly,
            "sales_day_ratio": sales_day_ratio,
            "sales_cv": sales_cv,
            "perputaran_stok": perputaran_stok,
            "stock_to_sales_ratio": stock_to_sales_ratio,
            "tanggal_kedaluwarsa_terdekat": nearest_exp_str,
            "sisa_hari_kedaluwarsa": sisa_hari_exp,
            "status_peringatan": status_peringatan,
        })

    return features_list


def build_daily_sales_payload_from_csv(
    data_dir: str,
    reference_date: str = "2026-11-24",
    window_days: int = 14,
) -> List[Dict]:
    """
    Mengonversi 4 CSV dataset DS menjadi payload daftar produk berformat endpoint
    POST /classify (id, name, stock, daily_sales sepanjang `window_days` hari terakhir).
    """
    ref_dt = datetime.strptime(reference_date, "%Y-%m-%d")
    win_start_dt = ref_dt - timedelta(days=max(1, window_days) - 1)

    features = load_and_extract_features(
        data_dir, reference_date=reference_date, start_date="2026-10-01"
    )
    sales_by_pid_day: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    pj_path = _resolve_csv_path(data_dir, "penjualan.csv", "Penjualan.csv")
    with open(pj_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pid = row["id_produk"].strip()
            tgl_str = row["tanggal_transaksi"].strip().split(" ")[0]
            sale_dt = datetime.strptime(tgl_str, "%Y-%m-%d")
            if win_start_dt <= sale_dt <= ref_dt:
                sales_by_pid_day[pid][tgl_str] += int(row["jumlah_terjual"])

    date_strs = [
        (win_start_dt + timedelta(days=offset)).strftime("%Y-%m-%d")
        for offset in range(max(1, window_days))
    ]
    return [
        {
            "id": item["id_produk"],
            "name": item["nama_produk"],
            "stock": item["stok_akhir"],
            "daily_sales": [sales_by_pid_day[item["id_produk"]][d] for d in date_strs],
        }
        for item in features
    ]


def _apply_special_rules(item: Dict) -> Optional[str]:
    """
    Aturan status khusus (bukan klaster) sesuai rekomendasi Advisor 2.2c:
    1. 'Data belum cukup' jika hari observasi < MIN_OBSERVATION_DAYS (7 hari).
    2. 'Tidak bergerak' jika total penjualan == 0 selama periode observasi dan stok > 0.
    """
    obs_days = int(item.get("observation_days", DEFAULT_PERIOD_DAYS))
    total_sold = float(item.get("total_terjual", 0.0))
    stock = float(item.get("stok_akhir", 0.0))

    if obs_days < MIN_OBSERVATION_DAYS:
        return "Data belum cukup"
    if total_sold <= 0 and stock > 0:
        return "Tidak bergerak"
    return None


def _build_reasons(items: List[Dict], labels: List[str]) -> List[str]:
    """Menyusun teks alasan sederhana per produk agar mudah dipahami pemilik di dashboard."""
    n = len(items)
    # Hitung peringkat berdasarkan rata-rata mingguan (1 = tertinggi)
    indexed_rates = sorted(
        [(float(item.get("rata_rata_mingguan", 0.0)), idx) for idx, item in enumerate(items)],
        key=lambda x: x[0],
        reverse=True,
    )
    ranks = {idx: rank for rank, (_, idx) in enumerate(indexed_rates, start=1)}

    reasons = []
    for idx, (item, lbl) in enumerate(zip(items, labels)):
        obs_days = int(item.get("observation_days", DEFAULT_PERIOD_DAYS))
        avg_w = _tidy_number(float(item.get("rata_rata_mingguan", 0.0)))
        active_days = int(item.get("jumlah_hari_terjual", 0))
        stock = _tidy_number(float(item.get("stok_akhir", 0.0)))
        rank = ranks[idx]

        if lbl == "Data belum cukup":
            reasons.append(
                f"Data observasi baru {obs_days} hari (minimal {MIN_OBSERVATION_DAYS} hari), belum cukup untuk diklasifikasi."
            )
        elif lbl == "Tidak bergerak":
            reasons.append(
                f"Tidak ada penjualan selama {obs_days} hari dengan sisa stok {stock} pack; berisiko kedaluwarsa."
            )
        else:
            stockout_days = int(item.get("stockout_days", 0))
            in_stock_days = int(item.get("in_stock_days", obs_days))
            if stockout_days > 0:
                reasons.append(
                    f"Rata-rata {avg_w} pack/minggu, laku di {active_days} dari {in_stock_days} hari berstok "
                    f"({stockout_days} hari kehabisan stok; peringkat {rank} dari {n})."
                )
            else:
                reasons.append(
                    f"Rata-rata {avg_w} pack/minggu, laku di {active_days} dari {obs_days} hari (peringkat {rank} dari {n})."
                )
    return reasons


class ThresholdClassifier:
    """
    Konfigurasi Model 1: Aturan Ambang Batas 3 Kelas Berbasis Persentil (P33 & P67)
    pada rata-rata penjualan mingguan (selaras dengan analisistreshold.py tim DS).
    Produk berstatus 'Data belum cukup' atau 'Tidak bergerak' dipisahkan lewat aturan khusus.
    Mendukung shift_factor (mis. 0.85 atau 1.15) untuk uji sensitivitas ambang +/- 15%.
    """

    def __init__(
        self,
        low_percentile: float = 33.33,
        high_percentile: float = 66.67,
        shift_factor: float = 1.0,
    ):
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile
        self.shift_factor = shift_factor
        self.p_low_: float = 0.0
        self.p_high_: float = 0.0

    def fit_predict(self, items: List[Dict]) -> List[str]:
        if not items:
            return []

        labels: List[Optional[str]] = [_apply_special_rules(x) for x in items]
        active_indices = [i for i, lbl in enumerate(labels) if lbl is None]

        if not active_indices:
            return [lbl or "Slow Moving" for lbl in labels]

        active_rates = sorted(float(items[i].get("rata_rata_mingguan", 0.0)) for i in active_indices)
        self.p_low_ = round(_percentile(active_rates, self.low_percentile) * self.shift_factor, 4)
        self.p_high_ = round(_percentile(active_rates, self.high_percentile) * self.shift_factor, 4)

        for i in active_indices:
            rate = float(items[i].get("rata_rata_mingguan", 0.0))
            if rate <= 0:
                labels[i] = "Slow Moving"
            elif rate >= self.p_high_:
                labels[i] = "Fast Moving"
            elif rate >= self.p_low_:
                labels[i] = "Medium Moving"
            else:
                labels[i] = "Slow Moving"

        return [lbl or "Slow Moving" for lbl in labels]


class KMeansClassifier:
    """
    Konfigurasi Model 2: K-Means Clustering (K=3) yang Reproducible.
    - Fitur multi-dimensi: (log_avg_weekly_sales, sales_day_ratio, sales_cv, stock_to_sales_ratio)
    - Standarisasi Z-Score sebelum clustering
    - K-Means++ seeding dengan n_init=10 dan random_state=42 (memilih inersia SSE terkecil)
    - Pengurutan klaster berdasarkan pusat kecepatan jual (log_avg_weekly_sales) -> Fast, Medium, Slow.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        feature_keys: Tuple[str, ...] = (
            "log_avg_weekly_sales",
            "sales_day_ratio",
            "sales_cv",
            "stock_to_sales_ratio",
        ),
        n_init: int = 10,
        max_iter: int = 100,
        random_state: int = 42,
    ):
        self.n_clusters = n_clusters
        self.feature_keys = feature_keys
        self.n_init = n_init
        self.max_iter = max_iter
        self.random_state = random_state
        self.means_: List[float] = []
        self.stds_: List[float] = []
        self.centroids_: List[List[float]] = []
        self.inertia_: float = 0.0

    def _standardize(self, matrix: List[List[float]]) -> List[List[float]]:
        n = len(matrix)
        d = len(self.feature_keys)
        self.means_ = [sum(row[j] for row in matrix) / max(n, 1) for j in range(d)]
        self.stds_ = []
        for j in range(d):
            var = sum((row[j] - self.means_[j]) ** 2 for row in matrix) / max(n, 1)
            std = math.sqrt(var)
            self.stds_.append(std if std > 1e-9 else 1.0)

        return [
            [(row[j] - self.means_[j]) / self.stds_[j] for j in range(d)]
            for row in matrix
        ]

    @staticmethod
    def _sq_dist(a: List[float], b: List[float]) -> float:
        return sum((x - y) ** 2 for x, y in zip(a, b))

    def _init_kmeans_pp(self, points: List[List[float]], k: int, rng: random.Random) -> List[List[float]]:
        centroids = [list(points[rng.randrange(len(points))])]
        for _ in range(1, k):
            dists = [min(self._sq_dist(p, c) for c in centroids) for p in points]
            total = sum(dists)
            if total <= 1e-12:
                centroids.append(list(points[rng.randrange(len(points))]))
                continue
            r = rng.random() * total
            cum = 0.0
            chosen = points[-1]
            for p, d in zip(points, dists):
                cum += d
                if cum >= r:
                    chosen = p
                    break
            centroids.append(list(chosen))
        return centroids

    def _run_once(self, points: List[List[float]], k: int, rng: random.Random) -> Tuple[List[int], List[List[float]], float]:
        centroids = self._init_kmeans_pp(points, k, rng)
        assignments = [0] * len(points)
        d = len(points[0])

        for step in range(self.max_iter):
            new_assignments = []
            for p in points:
                best_c = min(range(k), key=lambda c: self._sq_dist(p, centroids[c]))
                new_assignments.append(best_c)
            if new_assignments == assignments and step > 0:
                break
            assignments = new_assignments

            for c in range(k):
                members = [points[i] for i, a in enumerate(assignments) if a == c]
                if members:
                    centroids[c] = [sum(m[j] for m in members) / len(members) for j in range(d)]

        inertia = sum(self._sq_dist(points[i], centroids[assignments[i]]) for i in range(len(points)))
        return assignments, centroids, inertia

    def fit_predict(self, items: List[Dict]) -> Tuple[List[str], List[List[float]], List[int]]:
        """
        Mengembalikan:
        - labels: label final semua item ('Fast Moving', 'Medium Moving', 'Slow Moving', 'Tidak bergerak', 'Data belum cukup')
        - scaled_active: matriks fitur terstandarisasi untuk item aktif (dipakai hitung Silhouette/DBI)
        - active_indices: indeks item aktif yang masuk ke klastering
        """
        if not items:
            return [], [], []

        labels: List[Optional[str]] = [_apply_special_rules(x) for x in items]
        active_indices = [i for i, lbl in enumerate(labels) if lbl is None]

        if not active_indices:
            return [lbl or "Slow Moving" for lbl in labels], [], []

        raw_active = [
            [float(items[i].get(k, 0.0)) for k in self.feature_keys]
            for i in active_indices
        ]
        scaled_active = self._standardize(raw_active)

        # Jika produk aktif < K, gunakan fallback berbasis kecepatan jual
        k = min(self.n_clusters, len(active_indices))
        if k < 2:
            idx0 = active_indices[0]
            rate0 = float(items[idx0].get("rata_rata_mingguan", 0.0))
            labels[idx0] = "Fast Moving" if rate0 >= 20.0 else ("Medium Moving" if rate0 >= 7.0 else "Slow Moving")
            return [lbl or "Slow Moving" for lbl in labels], scaled_active, active_indices

        rng = random.Random(self.random_state)
        best_assign = None
        best_centroids = None
        best_inertia = float("inf")

        for _ in range(self.n_init):
            assign, cents, inertia = self._run_once(scaled_active, k, rng)
            if inertia < best_inertia:
                best_inertia = inertia
                best_assign = assign
                best_centroids = cents

        self.centroids_ = best_centroids or []
        self.inertia_ = round(best_inertia, 4)

        # Urutkan klaster berdasarkan pusat kecepatan jual (fitur 0: log_avg_weekly_sales,
        # tie-break dengan fitur 1: sales_day_ratio) dari tertinggi ke terendah
        cluster_order = sorted(
            range(k),
            key=lambda c: (self.centroids_[c][0], self.centroids_[c][1] if len(self.centroids_[c]) > 1 else 0.0),
            reverse=True,
        )

        if k == 3:
            name_map = {
                cluster_order[0]: "Fast Moving",
                cluster_order[1]: "Medium Moving",
                cluster_order[2]: "Slow Moving",
            }
        else:
            name_map = {
                cluster_order[0]: "Fast Moving",
                cluster_order[1]: "Slow Moving",
            }

        for pos, item_idx in enumerate(active_indices):
            if float(items[item_idx].get("total_terjual", 0.0)) <= 0:
                labels[item_idx] = "Slow Moving"
            else:
                labels[item_idx] = name_map[best_assign[pos]]

        return [lbl or "Slow Moving" for lbl in labels], scaled_active, active_indices


def classify_products_for_api(
    produk_list: List[Dict],
    periode_hari: int = DEFAULT_PERIOD_DAYS,
    jumlah_minggu: float = DEFAULT_PERIOD_WEEKS,
    method: str = "kmeans",
) -> List[Dict]:
    """Fungsi helper untuk payload rekap produk."""
    if not produk_list:
        return []

    if jumlah_minggu <= 0:
        jumlah_minggu = max(1.0 / 7.0, periode_hari / 7.0)

    enriched = []
    for item in produk_list:
        total_terjual = float(item.get("total_terjual", 0))
        stok_akhir = max(0.0, float(item.get("stok_akhir", 0)))
        hari_terjual = int(item.get("jumlah_hari_terjual", 0))
        obs_days = int(item.get("observation_days", periode_hari))
        rata_mingguan = round(total_terjual / max(jumlah_minggu, 1.0 / 7.0), 4)
        rata_harian = round(total_terjual / max(obs_days, 1), 4)
        sales_day_ratio = round(hari_terjual / max(obs_days, 1), 4)
        sales_cv = float(item.get("sales_cv", 0.0))
        perputaran = round(total_terjual / max(stok_akhir, 1.0), 4)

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
            "observation_days": obs_days,
            "total_terjual": total_terjual,
            "jumlah_hari_terjual": hari_terjual,
            "rata_rata_mingguan": rata_mingguan,
            "rata_rata_harian": rata_harian,
            "log_avg_weekly_sales": round(math.log1p(rata_mingguan), 4),
            "sales_day_ratio": sales_day_ratio,
            "sales_cv": sales_cv,
            "perputaran_stok": perputaran,
            "stock_to_sales_ratio": round(math.log1p(stok_akhir / max(rata_mingguan, 0.1)), 4),
            "status_peringatan": status_peringatan,
        })
        enriched.append(row_copy)

    if method.lower() == "threshold":
        labels = ThresholdClassifier().fit_predict(enriched)
    else:
        labels, _, _ = KMeansClassifier().fit_predict(enriched)

    reasons = _build_reasons(enriched, labels)
    for row, lbl, rsn in zip(enriched, labels, reasons):
        row["kategori_pergerakan"] = lbl
        row["alasan"] = rsn

    return enriched


def classify_daily_sales_products(
    products: List[Dict],
    method: str = "kmeans",
) -> Dict:
    """
    Adapter murni (tanpa dependensi FastAPI/Pydantic) untuk endpoint POST /classify.
    Menerima daftar produk berformat sama dengan /recommend-restock:
      {"id": ..., "name": ..., "stock": ..., "daily_sales": [4, 4, ...]}
    Mengembalikan klasifikasi 3 kelas (Fast/Medium/Slow) + 2 status khusus
    ('Tidak bergerak' & 'Data belum cukup') beserta alasan singkat untuk dashboard.
    """
    if not products:
        return {
            "method": method.lower(),
            "counts": {
                "fast_moving": 0,
                "medium_moving": 0,
                "slow_moving": 0,
                "non_moving": 0,
                "insufficient_data": 0,
            },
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
        sales_day_ratio = (active_days / num_days) if num_days > 0 else 0.0

        # Hitung CV harian/mingguan dari deret daily_sales
        sales_cv = _compute_cv(sales) if num_days > 0 else 0.0
        turnover = total_sold / max(stock, 1.0)

        feature_rows.append({
            "id": prod["id"],
            "name": prod["name"],
            "stok_akhir": stock,
            "observation_days": num_days,
            "total_terjual": total_sold,
            "rata_rata_harian": avg_daily,
            "rata_rata_mingguan": avg_weekly,
            "log_avg_weekly_sales": math.log1p(avg_weekly),
            "jumlah_hari_terjual": active_days,
            "sales_day_ratio": sales_day_ratio,
            "sales_cv": sales_cv,
            "perputaran_stok": turnover,
            "stock_to_sales_ratio": math.log1p(stock / max(avg_weekly, 0.1)),
        })

    chosen = method.lower()
    if chosen == "threshold":
        labels = ThresholdClassifier().fit_predict(feature_rows)
    else:
        chosen = "kmeans"
        labels, _, _ = KMeansClassifier().fit_predict(feature_rows)

    reasons = _build_reasons(feature_rows, labels)

    counts = {
        "fast_moving": 0,
        "medium_moving": 0,
        "slow_moving": 0,
        "non_moving": 0,
        "insufficient_data": 0,
    }
    count_key_map = {
        "Fast Moving": "fast_moving",
        "Medium Moving": "medium_moving",
        "Slow Moving": "slow_moving",
        "Tidak bergerak": "non_moving",
        "Data belum cukup": "insufficient_data",
    }

    items = []
    for row, lbl, rsn in zip(feature_rows, labels, reasons):
        counts[count_key_map[lbl]] += 1
        items.append({
            "id": row["id"],
            "name": row["name"],
            "stock": _tidy_number(row["stok_akhir"]),
            "total_sold": _tidy_number(row["total_terjual"]),
            "avg_daily_sales": _tidy_number(row["rata_rata_harian"]),
            "avg_weekly_sales": _tidy_number(row["rata_rata_mingguan"]),
            "active_sales_days": row["jumlah_hari_terjual"],
            "sales_day_ratio": _tidy_number(row["sales_day_ratio"]),
            "sales_cv": _tidy_number(row["sales_cv"]),
            "stock_turnover": _tidy_number(row["perputaran_stok"]),
            "category": lbl,
            "reason": rsn,
        })

    return {
        "method": chosen,
        "counts": counts,
        "items": items,
    }
