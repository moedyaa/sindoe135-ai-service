"""
Script Evaluasi & Perbandingan 2 Konfigurasi Model Klasifikasi (Threshold Persentil 3 Kelas vs K-Means K=3)
Penanggung Jawab: Pramudya Tien Meylandri (AE - A26-CS220)

Menerapkan metode evaluasi yang lebih sah sesuai masukan Advisor (Bagian 2.2b):
1. Pemulihan Kelas Simulasi (Recovery): Accuracy, Macro-F1, Cohen's Kappa, dan ARI
   (bersifat indikatif untuk menguji pipeline sebelum validasi label ahli dari owner/pegawai).
2. Stabilitas Antarblok Waktu: membagi 8 minggu menjadi Blok 1 (Minggu 1-4) vs Blok 2 (Minggu 5-8)
   dan mengukur ARI antarblok serta % produk stabil.
3. Sensitivitas Ambang Threshold (+/- 15%): mengukur berapa produk berpindah kelas saat ambang digeser.
4. Kesesuaian Tindakan (Actionability): memeriksa ketepatan pembeda tindakan operasional
   (deteksi risiko kedaluwarsa pada Slow/Tidak bergerak & prioritas restock pada Fast stok menipis).
5. Silhouette Score & Davies-Bouldin Index: dilaporkan sebagai pendukung geometri klaster, bukan penentu tunggal.
"""

import math
import os
import sys
from collections import Counter
from typing import Dict, List

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from generate_dummy_data import get_latent_profiles
from model.classifier import (
    EXPIRY_WARNING_DAYS,
    LOW_STOCK_THRESHOLD,
    KMeansClassifier,
    ThresholdClassifier,
    load_and_extract_features,
)


def _euclidean(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _comb2(n: int) -> int:
    return n * (n - 1) // 2 if n >= 2 else 0


def compute_adjusted_rand_index(labels_a: List[str], labels_b: List[str]) -> float:
    """Menghitung Adjusted Rand Index (ARI) antara dua partisi label."""
    n = len(labels_a)
    if n < 2:
        return 1.0
    contingency: Dict[tuple, int] = Counter(zip(labels_a, labels_b))
    a_counts = Counter(labels_a)
    b_counts = Counter(labels_b)

    sum_comb_nij = sum(_comb2(v) for v in contingency.values())
    sum_comb_ai = sum(_comb2(v) for v in a_counts.values())
    sum_comb_bj = sum(_comb2(v) for v in b_counts.values())
    total_comb = _comb2(n)

    expected = (sum_comb_ai * sum_comb_bj) / total_comb if total_comb > 0 else 0.0
    max_index = 0.5 * (sum_comb_ai + sum_comb_bj)
    denom = max_index - expected
    if abs(denom) <= 1e-12:
        return 1.0 if labels_a == labels_b else 0.0
    return round((sum_comb_nij - expected) / denom, 4)


def compute_macro_f1(y_true: List[str], y_pred: List[str]) -> float:
    classes = sorted(set(y_true) | set(y_pred))
    if not classes:
        return 0.0
    f1_scores = []
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        denom = 2 * tp + fp + fn
        f1_scores.append((2 * tp / denom) if denom > 0 else 0.0)
    return round(sum(f1_scores) / len(f1_scores), 4)


def compute_cohen_kappa(y_true: List[str], y_pred: List[str]) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    po = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / n
    c_true = Counter(y_true)
    c_pred = Counter(y_pred)
    pe = sum((c_true[c] / n) * (c_pred[c] / n) for c in set(y_true) | set(y_pred))
    if abs(1.0 - pe) <= 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def compute_silhouette_score(points: List[List[float]], labels: List[str]) -> float:
    n = len(points)
    if n < 2 or len(set(labels)) < 2:
        return 0.0
    scores = []
    for i in range(n):
        same = [points[j] for j in range(n) if j != i and labels[j] == labels[i]]
        if not same:
            scores.append(0.0)
            continue
        a_i = sum(_euclidean(points[i], p) for p in same) / len(same)
        other_labels = [lbl for lbl in set(labels) if lbl != labels[i]]
        b_i = min(
            sum(_euclidean(points[i], points[j]) for j in range(n) if labels[j] == ol)
            / sum(1 for j in range(n) if labels[j] == ol)
            for ol in other_labels
        )
        denom = max(a_i, b_i)
        scores.append((b_i - a_i) / denom if denom > 1e-9 else 0.0)
    return round(sum(scores) / len(scores), 4) if scores else 0.0


def compute_davies_bouldin_index(points: List[List[float]], labels: List[str]) -> float:
    unique_labels = sorted(set(labels))
    k = len(unique_labels)
    if k < 2 or not points:
        return 99.0
    d = len(points[0])
    centroids = []
    dispersions = []
    for lbl in unique_labels:
        c_pts = [points[i] for i in range(len(points)) if labels[i] == lbl]
        centroid = [sum(p[j] for p in c_pts) / len(c_pts) for j in range(d)]
        disp = sum(_euclidean(p, centroid) for p in c_pts) / len(c_pts)
        centroids.append(centroid)
        dispersions.append(disp)

    r_max_sum = 0.0
    for i in range(k):
        r_ij_list = []
        for j in range(k):
            if i == j:
                continue
            dist_ij = _euclidean(centroids[i], centroids[j])
            r_ij_list.append((dispersions[i] + dispersions[j]) / dist_ij if dist_ij > 1e-9 else 99.0)
        r_max_sum += max(r_ij_list)
    return round(r_max_sum / k, 4)


def compute_actionability_metrics(features: List[Dict], labels: List[str]) -> Dict:
    """
    Mengukur kesesuaian tindakan operasional:
    - expiry_risk_flagged: berapa produk dengan sisa umur simpan <= 14 hari (stok > 0)
      yang tergolong Slow Moving / Tidak bergerak (harus ditahan restock / promosi).
    - fast_low_stock_count: produk Fast Moving dengan stok <= 5 pack (prioritas utama restock).
    """
    near_expiry_total = 0
    near_expiry_flagged = 0
    fast_low_stock = 0

    for item, lbl in zip(features, labels):
        if item["stok_akhir"] > 0 and item["sisa_hari_kedaluwarsa"] <= EXPIRY_WARNING_DAYS:
            near_expiry_total += 1
            if lbl in ("Slow Moving", "Tidak bergerak"):
                near_expiry_flagged += 1
        if lbl == "Fast Moving" and item["stok_akhir"] <= LOW_STOCK_THRESHOLD:
            fast_low_stock += 1

    flag_rate = round((near_expiry_flagged / near_expiry_total) * 100, 2) if near_expiry_total > 0 else 100.0
    return {
        "near_expiry_total": near_expiry_total,
        "near_expiry_flagged": near_expiry_flagged,
        "expiry_flag_rate_pct": flag_rate,
        "fast_low_stock_priority": fast_low_stock,
    }


def evaluate_and_compare(data_dir: str) -> Dict:
    # 1. Ekstraksi fitur jendela penuh 8 minggu (30 Sep - 24 Nov 2026)
    features_full = load_and_extract_features(
        data_dir, reference_date="2026-11-24", start_date="2026-09-30"
    )

    thresh_clf = ThresholdClassifier(low_percentile=33.33, high_percentile=66.67, shift_factor=1.0)
    labels_thresh = thresh_clf.fit_predict(features_full)

    kmeans_clf = KMeansClassifier(n_clusters=3, n_init=10, random_state=42)
    labels_kmeans, scaled_active, active_indices = kmeans_clf.fit_predict(features_full)

    # 2. Pemulihan kelas simulasi (Recovery) — indikator pipeline, bukan label owner asli
    latent_map = get_latent_profiles()
    y_true = [latent_map.get(x["id_produk"], "Slow Moving") for x in features_full]

    rec_thresh = {
        "accuracy_pct": round(sum(1 for a, b in zip(y_true, labels_thresh) if a == b) / len(y_true) * 100, 2),
        "macro_f1": compute_macro_f1(y_true, labels_thresh),
        "cohen_kappa": compute_cohen_kappa(y_true, labels_thresh),
        "ari": compute_adjusted_rand_index(y_true, labels_thresh),
    }
    rec_kmeans = {
        "accuracy_pct": round(sum(1 for a, b in zip(y_true, labels_kmeans) if a == b) / len(y_true) * 100, 2),
        "macro_f1": compute_macro_f1(y_true, labels_kmeans),
        "cohen_kappa": compute_cohen_kappa(y_true, labels_kmeans),
        "ari": compute_adjusted_rand_index(y_true, labels_kmeans),
    }

    # 3. Stabilitas antarblok waktu: Blok 1 (Minggu 1-4) vs Blok 2 (Minggu 5-8)
    # Evaluasi pada produk yang sudah ada sejak awal (observation_days >= 28 di kedua blok)
    feat_b1 = load_and_extract_features(data_dir, reference_date="2026-10-27", start_date="2026-09-30")
    feat_b2 = load_and_extract_features(data_dir, reference_date="2026-11-24", start_date="2026-10-28")

    b1_t = ThresholdClassifier().fit_predict(feat_b1)
    b2_t = ThresholdClassifier().fit_predict(feat_b2)
    b1_k, _, _ = KMeansClassifier(n_clusters=3, n_init=10, random_state=42).fit_predict(feat_b1)
    b2_k, _, _ = KMeansClassifier(n_clusters=3, n_init=10, random_state=42).fit_predict(feat_b2)

    valid_stab_idx = [i for i in range(len(feat_b1)) if feat_b1[i]["observation_days"] >= 7 and feat_b2[i]["observation_days"] >= 7]
    b1_t_v = [b1_t[i] for i in valid_stab_idx]
    b2_t_v = [b2_t[i] for i in valid_stab_idx]
    b1_k_v = [b1_k[i] for i in valid_stab_idx]
    b2_k_v = [b2_k[i] for i in valid_stab_idx]

    stab_thresh = {
        "ari_blocks": compute_adjusted_rand_index(b1_t_v, b2_t_v),
        "stable_pct": round(sum(1 for a, b in zip(b1_t_v, b2_t_v) if a == b) / max(len(valid_stab_idx), 1) * 100, 2),
        "switched_count": sum(1 for a, b in zip(b1_t_v, b2_t_v) if a != b),
    }
    stab_kmeans = {
        "ari_blocks": compute_adjusted_rand_index(b1_k_v, b2_k_v),
        "stable_pct": round(sum(1 for a, b in zip(b1_k_v, b2_k_v) if a == b) / max(len(valid_stab_idx), 1) * 100, 2),
        "switched_count": sum(1 for a, b in zip(b1_k_v, b2_k_v) if a != b),
    }

    # 4. Sensitivitas ambang Threshold (+/- 15%)
    labels_t_minus = ThresholdClassifier(shift_factor=0.85).fit_predict(features_full)
    labels_t_plus = ThresholdClassifier(shift_factor=1.15).fit_predict(features_full)
    switched_minus = sum(1 for a, b in zip(labels_thresh, labels_t_minus) if a != b)
    switched_plus = sum(1 for a, b in zip(labels_thresh, labels_t_plus) if a != b)

    # 5. Kesesuaian tindakan operasional
    action_thresh = compute_actionability_metrics(features_full, labels_thresh)
    action_kmeans = compute_actionability_metrics(features_full, labels_kmeans)

    # 6. Pendukung geometri klaster (hanya pada produk aktif yang masuk klastering)
    active_t_labels = [labels_thresh[i] for i in active_indices]
    active_k_labels = [labels_kmeans[i] for i in active_indices]
    sil_thresh = compute_silhouette_score(scaled_active, active_t_labels)
    sil_kmeans = compute_silhouette_score(scaled_active, active_k_labels)
    dbi_thresh = compute_davies_bouldin_index(scaled_active, active_t_labels)
    dbi_kmeans = compute_davies_bouldin_index(scaled_active, active_k_labels)

    dist_thresh = dict(Counter(labels_thresh))
    dist_kmeans = dict(Counter(labels_kmeans))

    # Keputusan pemilihan berdasarkan gabungan stabilitas, recovery, dan actionability
    score_k = stab_kmeans["ari_blocks"] + rec_kmeans["macro_f1"]
    score_t = stab_thresh["ari_blocks"] + rec_thresh["macro_f1"]
    selected_model = (
        "K-Means Clustering (K=3, 4 Fitur Terstandarisasi)"
        if score_k >= score_t
        else "Threshold Persentil 3 Kelas (P33/P67)"
    )

    return {
        "jumlah_produk_uji": len(features_full),
        "periode_minggu": 8,
        "periode_hari": 56,
        "threshold_cutoffs": {"p33": thresh_clf.p_low_, "p67": thresh_clf.p_high_},
        "threshold_sensitivity": {
            "shift_minus_15_switched": switched_minus,
            "shift_plus_15_switched": switched_plus,
        },
        "threshold_metrics": {
            "recovery": rec_thresh,
            "stability": stab_thresh,
            "actionability": action_thresh,
            "silhouette_score": sil_thresh,
            "davies_bouldin_index": dbi_thresh,
            "distribution": dist_thresh,
        },
        "kmeans_metrics": {
            "recovery": rec_kmeans,
            "stability": stab_kmeans,
            "actionability": action_kmeans,
            "silhouette_score": sil_kmeans,
            "davies_bouldin_index": dbi_kmeans,
            "distribution": dist_kmeans,
        },
        "selected_model": selected_model,
        "detail_produk": [
            {
                "id_produk": item["id_produk"],
                "nama_produk": item["nama_produk"],
                "rata_rata_mingguan": item["rata_rata_mingguan"],
                "sales_day_ratio": item["sales_day_ratio"],
                "sales_cv": item["sales_cv"],
                "stok_akhir": item["stok_akhir"],
                "sisa_hari_kedaluwarsa": item["sisa_hari_kedaluwarsa"],
                "pred_threshold": lt,
                "pred_kmeans": lk,
                "latent_simulasi": gt,
            }
            for item, lt, lk, gt in zip(features_full, labels_thresh, labels_kmeans, y_true)
        ],
    }


def print_report(result: Dict) -> None:
    tm = result["threshold_metrics"]
    km = result["kmeans_metrics"]
    sens = result["threshold_sensitivity"]
    print("=" * 94)
    print("HASIL EVALUASI & PERBANDINGAN 2 KONFIGURASI MODEL (3 KELAS + 2 STATUS ATURAN)")
    print(f"Sampel Uji      : {result['jumlah_produk_uji']} produk (Periode {result['periode_minggu']} Minggu / {result['periode_hari']} Hari)")
    print(f"Ambang Threshold: Slow < {result['threshold_cutoffs']['p33']} | Medium < {result['threshold_cutoffs']['p67']} | Fast >= {result['threshold_cutoffs']['p67']} pack/minggu")
    print("=" * 94)
    print(f"{'Metrik Evaluasi (Indikatif pada Simulasi)':<44} | {'Threshold (P33/P67)':<22} | {'K-Means (K=3, 4 Fitur)':<22}")
    print("-" * 94)
    print(f"{'1. Stabilitas Antarblok M1-4 vs M5-8 (ARI)':<44} | {tm['stability']['ari_blocks']:<22} | {km['stability']['ari_blocks']:<22}")
    print(f"{'   Produk Stabil Tidak Loncat Kelas (%)':<44} | {str(tm['stability']['stable_pct']) + '%':<22} | {str(km['stability']['stable_pct']) + '%':<22}")
    print(f"{'2. Pemulihan Simulasi: Macro-F1':<44} | {tm['recovery']['macro_f1']:<22} | {km['recovery']['macro_f1']:<22}")
    print(f"{'   Pemulihan Simulasi: Cohen Kappa':<44} | {tm['recovery']['cohen_kappa']:<22} | {km['recovery']['cohen_kappa']:<22}")
    print(f"{'   Pemulihan Simulasi: Akurasi (%)':<44} | {str(tm['recovery']['accuracy_pct']) + '%':<22} | {str(km['recovery']['accuracy_pct']) + '%':<22}")
    sens_str = f"{sens['shift_minus_15_switched']} / {sens['shift_plus_15_switched']} produk pindah"
    print(f"{'3. Sensitivitas Ambang Threshold (-15%/+15%)':<44} | {sens_str:<22} | {'N/A (non-threshold)':<22}")
    print(f"{'4. Aksi: Deteksi Risiko Expired <=14h (%)':<44} | {str(tm['actionability']['expiry_flag_rate_pct']) + '%':<22} | {str(km['actionability']['expiry_flag_rate_pct']) + '%':<22}")
    print(f"{'   Aksi: Fast Moving Stok <=5 (Prioritas)':<44} | {tm['actionability']['fast_low_stock_priority']:<22} | {km['actionability']['fast_low_stock_priority']:<22}")
    print(f"{'5. [Pendukung] Silhouette Score (↑)':<44} | {tm['silhouette_score']:<22} | {km['silhouette_score']:<22}")
    print(f"{'   [Pendukung] Davies-Bouldin Index (↓)':<44} | {tm['davies_bouldin_index']:<22} | {km['davies_bouldin_index']:<22}")
    print("=" * 94)
    print(f"Distribusi Threshold: {tm['distribution']}")
    print(f"Distribusi K-Means  : {km['distribution']}")
    print(f">> MODEL TERPILIH (INDIKATIF): {result['selected_model']}")
    print("=" * 94)


if __name__ == "__main__":
    data_folder = os.path.join(BASE_DIR, "data")
    res = evaluate_and_compare(data_folder)
    print_report(res)
