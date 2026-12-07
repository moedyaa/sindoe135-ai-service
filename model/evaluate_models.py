"""
Script Evaluasi & Perbandingan 2 Konfigurasi Model Klasifikasi (Threshold Rule vs K-Means)
Penanggung Jawab: Pramudya Tien Meylandri (AE - A26-CS220)

Sesuai Kesepakatan Tim DS:
- Simulasi: 30 produk selama 8 minggu (56 hari)
- Konfigurasi 1 (Threshold Rule DS):
  rata_rata_mingguan = total_terjual / 8 minggu.
  Jika rata_rata_mingguan > Mean Toko -> Fast Moving, sisanya -> Slow Moving.
- Konfigurasi 2 (K-Means Clustering K=2):
  Multi-fitur (rata_rata_mingguan, jumlah_hari_terjual, perputaran_stok) dengan StandardScaler.
"""

import math
import os
import sys
from typing import Dict, List

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model.classifier import (
    KMeansClassifier,
    ThresholdClassifier,
    load_and_extract_features,
)


def _euclidean(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def compute_silhouette_score(points: List[List[float]], labels: List[str]) -> float:
    n = len(points)
    if n < 2 or len(set(labels)) < 2:
        return 0.0

    scores = []
    for i in range(n):
        same_cluster = [points[j] for j in range(n) if j != i and labels[j] == labels[i]]
        other_cluster = [points[j] for j in range(n) if labels[j] != labels[i]]

        if not same_cluster or not other_cluster:
            continue

        a_i = sum(_euclidean(points[i], p) for p in same_cluster) / len(same_cluster)
        b_i = sum(_euclidean(points[i], p) for p in other_cluster) / len(other_cluster)
        denom = max(a_i, b_i)
        s_i = (b_i - a_i) / denom if denom > 1e-9 else 0.0
        scores.append(s_i)

    return round(sum(scores) / len(scores), 4) if scores else 0.0


def compute_davies_bouldin_index(points: List[List[float]], labels: List[str]) -> float:
    unique_labels = sorted(list(set(labels)))
    if len(unique_labels) != 2:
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

    dist_c = _euclidean(centroids[0], centroids[1])
    if dist_c < 1e-9:
        return 99.0

    dbi = (dispersions[0] + dispersions[1]) / dist_c
    return round(dbi, 4)


def business_ground_truth_label(item: Dict, mean_weekly: float) -> str:
    """
    Validasi Bisnis UMKM Frozen Food (8 Minggu / 56 Hari):
    Produk dikategorikan benar-benar Fast Moving secara operasional toko apabila:
    - Rata-rata penjualan mingguan >= 18 pack/minggu (atau di atas mean toko)
      DAN konsisten laku minimal di 28 hari dari 56 hari operasional (50% hari buka).
    """
    if item["rata_rata_mingguan"] >= 18.0 and item["jumlah_hari_terjual"] >= 28:
        return "Fast Moving"
    return "Slow Moving"


def evaluate_and_compare(data_dir: str) -> Dict:
    features = load_and_extract_features(data_dir, period_days=56, period_weeks=8.0)

    # Jalankan Model 1: Aturan Ambang Batas (Rumus Mean Mingguan dari DS)
    thresh_clf = ThresholdClassifier()
    labels_thresh = thresh_clf.fit_predict(features)

    # Jalankan Model 2: K-Means Clustering (K=2)
    kmeans_clf = KMeansClassifier()
    labels_kmeans, scaled_points = kmeans_clf.fit_predict(features)

    gt_labels = [business_ground_truth_label(x, thresh_clf.threshold_value) for x in features]

    acc_thresh = round(
        sum(1 for a, b in zip(labels_thresh, gt_labels) if a == b) / len(features) * 100,
        2,
    )
    acc_kmeans = round(
        sum(1 for a, b in zip(labels_kmeans, gt_labels) if a == b) / len(features) * 100,
        2,
    )

    sil_thresh = compute_silhouette_score(scaled_points, labels_thresh)
    sil_kmeans = compute_silhouette_score(scaled_points, labels_kmeans)

    dbi_thresh = compute_davies_bouldin_index(scaled_points, labels_thresh)
    dbi_kmeans = compute_davies_bouldin_index(scaled_points, labels_kmeans)

    fast_count_thresh = sum(1 for l in labels_thresh if l == "Fast Moving")
    slow_count_thresh = len(labels_thresh) - fast_count_thresh

    fast_count_kmeans = sum(1 for l in labels_kmeans if l == "Fast Moving")
    slow_count_kmeans = len(labels_kmeans) - fast_count_kmeans

    selected_model = (
        "K-Means Clustering (K=2)"
        if (sil_kmeans >= sil_thresh and dbi_kmeans <= dbi_thresh)
        else "Threshold Rule (Mean Mingguan)"
    )

    return {
        "jumlah_produk_uji": len(features),
        "periode_minggu": 8,
        "periode_hari": 56,
        "threshold_mean_mingguan": thresh_clf.threshold_value,
        "threshold_metrics": {
            "silhouette_score": sil_thresh,
            "davies_bouldin_index": dbi_thresh,
            "business_accuracy_pct": acc_thresh,
            "fast_count": fast_count_thresh,
            "slow_count": slow_count_thresh,
        },
        "kmeans_metrics": {
            "silhouette_score": sil_kmeans,
            "davies_bouldin_index": dbi_kmeans,
            "business_accuracy_pct": acc_kmeans,
            "fast_count": fast_count_kmeans,
            "slow_count": slow_count_kmeans,
        },
        "selected_model": selected_model,
        "detail_produk": [
            {
                "id_produk": item["id_produk"],
                "nama_produk": item["nama_produk"],
                "total_terjual": item["total_terjual"],
                "rata_rata_mingguan": item["rata_rata_mingguan"],
                "rata_rata_harian": item["rata_rata_harian"],
                "jumlah_hari_terjual": item["jumlah_hari_terjual"],
                "stok_akhir": item["stok_akhir"],
                "perputaran_stok": item["perputaran_stok"],
                "sisa_hari_kedaluwarsa": item["sisa_hari_kedaluwarsa"],
                "status_peringatan": item["status_peringatan"],
                "pred_threshold": lt,
                "pred_kmeans": lk,
                "validasi_bisnis": gt,
            }
            for item, lt, lk, gt in zip(features, labels_thresh, labels_kmeans, gt_labels)
        ],
    }


def print_report(result: Dict) -> None:
    tm = result["threshold_metrics"]
    km = result["kmeans_metrics"]
    print("=" * 84)
    print("HASIL EVALUASI & PERBANDINGAN 2 KONFIGURASI MODEL KLASIFIKASI (FAST/SLOW MOVING)")
    print(f"Total Sampel Produk Uji : {result['jumlah_produk_uji']} produk (Periode {result['periode_minggu']} Minggu / {result['periode_hari']} Hari)")
    print(f"Ambang Batas Threshold  : Rata-rata Mingguan > {result['threshold_mean_mingguan']} pack/minggu (Mean Toko)")
    print("=" * 84)
    print(f"{'Metrik Evaluasi':<35} | {'Konfigurasi 1: Threshold':<23} | {'Konfigurasi 2: K-Means':<20}")
    print("-" * 84)
    print(f"{'1. Silhouette Score (↑ lebih baik)':<35} | {tm['silhouette_score']:<23} | {km['silhouette_score']:<20}")
    print(f"{'2. Davies-Bouldin Index (↓ baik)':<35} | {tm['davies_bouldin_index']:<23} | {km['davies_bouldin_index']:<20}")
    print(f"{'3. Kesesuaian Bisnis UMKM (%)':<35} | {str(tm['business_accuracy_pct']) + '%':<23} | {str(km['business_accuracy_pct']) + '%':<20}")
    print(f"{'4. Jumlah Produk Fast Moving':<35} | {tm['fast_count']:<23} | {km['fast_count']:<20}")
    print(f"{'5. Jumlah Produk Slow Moving':<35} | {tm['slow_count']:<23} | {km['slow_count']:<20}")
    print("=" * 84)
    print(f">> MODEL TERPILIH UNTUK REST API: {result['selected_model']}")
    print("=" * 84)
    print("\nSampel 10 Produk Hasil Klasifikasi:")
    print(f"{'ID':<5} | {'Nama Produk':<32} | {'Total':<5} | {'Mingguan':<8} | {'Hari':<4} | {'Threshold':<11} | {'K-Means':<11}")
    print("-" * 92)
    for row in result["detail_produk"][:10]:
        print(
            f"{row['id_produk']:<5} | {row['nama_produk'][:32]:<32} | "
            f"{row['total_terjual']:<5} | {row['rata_rata_mingguan']:<8.2f} | "
            f"{row['jumlah_hari_terjual']:<4} | {row['pred_threshold']:<11} | {row['pred_kmeans']:<11}"
        )


if __name__ == "__main__":
    dummy_dir = os.path.join(BASE_DIR, "data_dummy")
    data_folder = dummy_dir if os.path.exists(os.path.join(dummy_dir, "Produk.csv")) else os.path.join(BASE_DIR, "data")
    res = evaluate_and_compare(data_folder)
    print_report(res)
