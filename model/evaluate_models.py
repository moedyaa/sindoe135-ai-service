"""
Script Evaluasi & Perbandingan 2 Konfigurasi Model Klasifikasi (Threshold Persentil 3 Kelas vs K-Means K=3)
Penanggung Jawab: Pramudya Tien Meylandri (AE - A26-CS220)

Menerapkan evaluasi berlapis pada dataset final tim Data Science (55 produk, 1 Okt - 24 Nov 2026)
sesuai masukan Advisor (Bagian 2.2b):
1. Stabilitas Antarblok Waktu: membagi periode menjadi Blok 1 (1-27 Okt) vs Blok 2 (28 Okt-24 Nov)
   dan mengukur ARI antarblok serta % produk stabil (disertai catatan dampak stock-out).
2. Kesepakatan Antar-Model (Threshold vs K-Means): mengukur % kesamaan, Cohen's Kappa, dan ARI.
3. Sensitivitas Ambang Threshold (+/- 15%): mengukur berapa produk berpindah kelas saat ambang digeser.
4. Kesesuaian Tindakan (Actionability): memeriksa ketepatan pembeda tindakan operasional
   (deteksi risiko kedaluwarsa pada Slow/Tidak bergerak & prioritas restock pada Fast stok menipis).
5. Silhouette Score & Davies-Bouldin Index: dilaporkan sebagai pendukung geometri klaster.
6. Validasi Ground Truth (Opsional): jika label validasi pemilik/pegawai toko tersedia (`ground_truth_map`),
   menghitung Accuracy, Macro-F1, Cohen's Kappa, dan ARI terhadap label asli toko.
"""

import argparse
import csv
import math
import os
import sys
from collections import Counter
from typing import Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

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
    - fast_low_stock_priority: produk Fast Moving dengan stok <= 5 pack (prioritas utama restock).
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


def _evaluate_ground_truth(y_true: List[str], y_pred: List[str]) -> Dict:
    return {
        "accuracy_pct": round(sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(len(y_true), 1) * 100, 2),
        "macro_f1": compute_macro_f1(y_true, y_pred),
        "cohen_kappa": compute_cohen_kappa(y_true, y_pred),
        "ari": compute_adjusted_rand_index(y_true, y_pred),
    }


def evaluate_and_compare(
    data_dir: str,
    ground_truth_map: Optional[Dict[str, str]] = None,
) -> Dict:
    # 1. Ekstraksi fitur jendela penuh dataset final DS (1 Okt - 24 Nov 2026 = 55 hari / ~8 minggu)
    features_full = load_and_extract_features(
        data_dir, reference_date="2026-11-24", start_date="2026-10-01"
    )

    thresh_clf = ThresholdClassifier(low_percentile=33.33, high_percentile=66.67, shift_factor=1.0)
    labels_thresh = thresh_clf.fit_predict(features_full)

    kmeans_clf = KMeansClassifier(n_clusters=3, n_init=10, random_state=42)
    labels_kmeans, scaled_active, active_indices = kmeans_clf.fit_predict(features_full)

    # 2. Validasi opsional terhadap label ground truth pemilik/pegawai UMKM (jika tersedia)
    gt_thresh = None
    gt_kmeans = None
    y_true: Optional[List[str]] = None
    if ground_truth_map:
        paired_idx = [i for i, x in enumerate(features_full) if x["id_produk"] in ground_truth_map]
        if paired_idx:
            y_true = [ground_truth_map[features_full[i]["id_produk"]] for i in paired_idx]
            gt_thresh = _evaluate_ground_truth(y_true, [labels_thresh[i] for i in paired_idx])
            gt_kmeans = _evaluate_ground_truth(y_true, [labels_kmeans[i] for i in paired_idx])

    # 3. Stabilitas antarblok waktu: Blok 1 (1-27 Okt) vs Blok 2 (28 Okt-24 Nov)
    feat_b1 = load_and_extract_features(data_dir, reference_date="2026-10-27", start_date="2026-10-01")
    feat_b2 = load_and_extract_features(data_dir, reference_date="2026-11-24", start_date="2026-10-28")

    b1_t = ThresholdClassifier().fit_predict(feat_b1)
    b2_t = ThresholdClassifier().fit_predict(feat_b2)
    b1_k, _, _ = KMeansClassifier(n_clusters=3, n_init=10, random_state=42).fit_predict(feat_b1)
    b2_k, _, _ = KMeansClassifier(n_clusters=3, n_init=10, random_state=42).fit_predict(feat_b2)

    valid_stab_idx = [
        i for i in range(len(feat_b1))
        if feat_b1[i]["in_stock_days"] >= 7 and feat_b2[i]["in_stock_days"] >= 7
    ]
    b1_t_v = [b1_t[i] for i in valid_stab_idx]
    b2_t_v = [b2_t[i] for i in valid_stab_idx]
    b1_k_v = [b1_k[i] for i in valid_stab_idx]
    b2_k_v = [b2_k[i] for i in valid_stab_idx]

    stockout_count = sum(1 for x in features_full if x["stok_akhir"] == 0)
    stockout_ever_count = sum(1 for x in features_full if x["stockout_days"] > 0)
    stab_thresh = {
        "evaluated_count": len(valid_stab_idx),
        "ari_blocks": compute_adjusted_rand_index(b1_t_v, b2_t_v),
        "stable_pct": round(sum(1 for a, b in zip(b1_t_v, b2_t_v) if a == b) / max(len(valid_stab_idx), 1) * 100, 2),
        "switched_count": sum(1 for a, b in zip(b1_t_v, b2_t_v) if a != b),
    }
    stab_kmeans = {
        "evaluated_count": len(valid_stab_idx),
        "ari_blocks": compute_adjusted_rand_index(b1_k_v, b2_k_v),
        "stable_pct": round(sum(1 for a, b in zip(b1_k_v, b2_k_v) if a == b) / max(len(valid_stab_idx), 1) * 100, 2),
        "switched_count": sum(1 for a, b in zip(b1_k_v, b2_k_v) if a != b),
    }

    # 4. Kesepakatan antar-model (Threshold vs K-Means)
    same_tk = sum(1 for a, b in zip(labels_thresh, labels_kmeans) if a == b)
    cross_agreement = {
        "same_count": same_tk,
        "agreement_pct": round(same_tk / max(len(features_full), 1) * 100, 2),
        "cohen_kappa": compute_cohen_kappa(labels_thresh, labels_kmeans),
        "ari": compute_adjusted_rand_index(labels_thresh, labels_kmeans),
    }

    # 5. Sensitivitas ambang Threshold (+/- 15%)
    labels_t_minus = ThresholdClassifier(shift_factor=0.85).fit_predict(features_full)
    labels_t_plus = ThresholdClassifier(shift_factor=1.15).fit_predict(features_full)
    switched_minus = sum(1 for a, b in zip(labels_thresh, labels_t_minus) if a != b)
    switched_plus = sum(1 for a, b in zip(labels_thresh, labels_t_plus) if a != b)

    # 6. Kesesuaian tindakan operasional
    action_thresh = compute_actionability_metrics(features_full, labels_thresh)
    action_kmeans = compute_actionability_metrics(features_full, labels_kmeans)

    # 7. Pendukung geometri klaster (hanya pada produk aktif yang masuk klastering)
    active_t_labels = [labels_thresh[i] for i in active_indices]
    active_k_labels = [labels_kmeans[i] for i in active_indices]
    sil_thresh = compute_silhouette_score(scaled_active, active_t_labels)
    sil_kmeans = compute_silhouette_score(scaled_active, active_k_labels)
    dbi_thresh = compute_davies_bouldin_index(scaled_active, active_t_labels)
    dbi_kmeans = compute_davies_bouldin_index(scaled_active, active_k_labels)

    dist_thresh = dict(Counter(labels_thresh))
    dist_kmeans = dict(Counter(labels_kmeans))
    balance_thresh = compute_class_balance(labels_thresh)
    balance_kmeans = compute_class_balance(labels_kmeans)

    # Keputusan pemilihan model
    if gt_kmeans and gt_thresh:
        score_k = gt_kmeans["macro_f1"] + stab_kmeans["ari_blocks"]
        score_t = gt_thresh["macro_f1"] + stab_thresh["ari_blocks"]
    else:
        score_k = (action_kmeans["expiry_flag_rate_pct"] / 100.0) + sil_kmeans - 0.5 * dbi_kmeans
        score_t = (action_thresh["expiry_flag_rate_pct"] / 100.0) + sil_thresh - 0.5 * dbi_thresh

    selected_model = (
        "K-Means Clustering (K=3, 4 Fitur Terstandarisasi)"
        if score_k >= score_t
        else "Threshold Persentil 3 Kelas (P33/P67)"
    )

    return {
        "jumlah_produk_uji": len(features_full),
        "periode_minggu": 8,
        "periode_hari": 55,
        "rentang_tanggal": "2026-10-01 s.d. 2026-11-24",
        "stockout_count": stockout_count,
        "stockout_ever_count": stockout_ever_count,
        "threshold_cutoffs": {"p33": thresh_clf.p_low_, "p67": thresh_clf.p_high_},
        "threshold_sensitivity": {
            "shift_minus_15_switched": switched_minus,
            "shift_plus_15_switched": switched_plus,
        },
        "cross_model_agreement": cross_agreement,
        "threshold_metrics": {
            "ground_truth": gt_thresh,
            "stability": stab_thresh,
            "actionability": action_thresh,
            "silhouette_score": sil_thresh,
            "davies_bouldin_index": dbi_thresh,
            "distribution": dist_thresh,
            "class_balance": balance_thresh,
        },
        "kmeans_metrics": {
            "ground_truth": gt_kmeans,
            "stability": stab_kmeans,
            "actionability": action_kmeans,
            "silhouette_score": sil_kmeans,
            "davies_bouldin_index": dbi_kmeans,
            "distribution": dist_kmeans,
            "class_balance": balance_kmeans,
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
                "ground_truth": ground_truth_map.get(item["id_produk"]) if ground_truth_map else None,
            }
            for item, lt, lk in zip(features_full, labels_thresh, labels_kmeans)
        ],
    }


def print_report(result: Dict) -> None:
    tm = result["threshold_metrics"]
    km = result["kmeans_metrics"]
    sens = result["threshold_sensitivity"]
    agr = result["cross_model_agreement"]
    print("=" * 94)
    print("HASIL EVALUASI & PERBANDINGAN 2 KONFIGURASI MODEL (3 KELAS + 2 STATUS ATURAN)")
    print(f"Dataset DS Final: {result['jumlah_produk_uji']} produk ({result['rentang_tanggal']} / {result['periode_hari']} Hari)")
    print(f"Ambang Threshold: Slow < {result['threshold_cutoffs']['p33']} | Medium < {result['threshold_cutoffs']['p67']} | Fast >= {result['threshold_cutoffs']['p67']} pack/minggu")
    print("=" * 94)
    print(f"{'Metrik Evaluasi (Dataset Final Tim DS)':<44} | {'Threshold (P33/P67)':<22} | {'K-Means (K=3, 4 Fitur)':<22}")
    print("-" * 94)
    print(f"{'1. Stabilitas Antarblok Okt vs Nov (ARI)':<44} | {tm['stability']['ari_blocks']:<22} | {km['stability']['ari_blocks']:<22}")
    print(f"{'   Produk Stabil Tidak Loncat Kelas (%)':<44} | {str(tm['stability']['stable_pct']) + '%':<22} | {str(km['stability']['stable_pct']) + '%':<22}")
    sens_str = f"{sens['shift_minus_15_switched']} / {sens['shift_plus_15_switched']} produk pindah"
    print(f"{'2. Sensitivitas Ambang Threshold (-15%/+15%)':<44} | {sens_str:<22} | {'N/A (non-threshold)':<22}")
    print(f"{'3. Aksi: Deteksi Risiko Expired <=14h (%)':<44} | {str(tm['actionability']['expiry_flag_rate_pct']) + '%':<22} | {str(km['actionability']['expiry_flag_rate_pct']) + '%':<22}")
    print(f"{'   Aksi: Fast Moving Stok <=5 (Prioritas)':<44} | {tm['actionability']['fast_low_stock_priority']:<22} | {km['actionability']['fast_low_stock_priority']:<22}")
    print(f"{'4. [Pendukung] Silhouette Score (↑)':<44} | {tm['silhouette_score']:<22} | {km['silhouette_score']:<22}")
    print(f"{'   [Pendukung] Davies-Bouldin Index (↓)':<44} | {tm['davies_bouldin_index']:<22} | {km['davies_bouldin_index']:<22}")
    if tm["ground_truth"] and km["ground_truth"]:
        print(f"{'5. Ground Truth Toko: Macro-F1':<44} | {tm['ground_truth']['macro_f1']:<22} | {km['ground_truth']['macro_f1']:<22}")
        print(f"{'   Ground Truth Toko: Cohen Kappa':<44} | {tm['ground_truth']['cohen_kappa']:<22} | {km['ground_truth']['cohen_kappa']:<22}")
        print(f"{'   Ground Truth Toko: Akurasi (%)':<44} | {str(tm['ground_truth']['accuracy_pct']) + '%':<22} | {str(km['ground_truth']['accuracy_pct']) + '%':<22}")
    print("=" * 94)
    print(f"Kesepakatan Threshold vs K-Means: {agr['same_count']}/{result['jumlah_produk_uji']} ({agr['agreement_pct']}%) | Kappa={agr['cohen_kappa']} | ARI={agr['ari']}")
    print(
        f"Penanganan Stock-out            : {result['stockout_ever_count']} produk pernah stock-out ({result['stockout_count']} bersisa 0); "
        f"stabilitas dievaluasi pada {tm['stability']['evaluated_count']} produk berstok >=7h di kedua blok."
    )
    print(f"Distribusi Threshold            : {tm['distribution']}")
    print(f"Distribusi K-Means              : {km['distribution']}")
    bt = tm["class_balance"]
    bk = km["class_balance"]
    print(
        f"Keseimbangan Kelas Threshold    : Fast {bt['counts']['Fast Moving']} ({bt['pct']['Fast Moving']}%), "
        f"Med {bt['counts']['Medium Moving']} ({bt['pct']['Medium Moving']}%), "
        f"Slow {bt['counts']['Slow Moving']} ({bt['pct']['Slow Moving']}%) | "
        f"Rasio max/min = {bt['imbalance_ratio']}x ({bt['status']})"
    )
    print(
        f"Keseimbangan Kelas K-Means      : Fast {bk['counts']['Fast Moving']} ({bk['pct']['Fast Moving']}%), "
        f"Med {bk['counts']['Medium Moving']} ({bk['pct']['Medium Moving']}%), "
        f"Slow {bk['counts']['Slow Moving']} ({bk['pct']['Slow Moving']}%) | "
        f"Rasio max/min = {bk['imbalance_ratio']}x ({bk['status']})"
    )
    print(f">> MODEL TERPILIH (INDIKATIF)   : {result['selected_model']}")
    print("=" * 94)


def compute_class_balance(labels: List[str]) -> Dict:
    """Memeriksa keseimbangan jumlah produk pada 3 kelas utama (Fast/Medium/Slow)."""
    main_classes = ["Fast Moving", "Medium Moving", "Slow Moving"]
    counts = {cls: sum(1 for lbl in labels if lbl == cls) for cls in main_classes}
    total = sum(counts.values())
    pct = {
        cls: round((counts[cls] / total) * 100.0, 1) if total > 0 else 0.0
        for cls in main_classes
    }
    nonzero = [c for c in counts.values() if c > 0]
    if len(nonzero) == len(main_classes):
        ratio = round(max(nonzero) / min(nonzero), 2)
    else:
        ratio = None
    if ratio is not None and ratio <= 1.5:
        status = "Seimbang"
    elif ratio is not None and ratio <= 2.5:
        status = "Cukup seimbang"
    else:
        status = "Tidak seimbang"
    return {"counts": counts, "pct": pct, "imbalance_ratio": ratio, "status": status}


_LABEL_ALIASES = {
    "fast": "Fast Moving",
    "fast moving": "Fast Moving",
    "cepat": "Fast Moving",
    "medium": "Medium Moving",
    "medium moving": "Medium Moving",
    "sedang": "Medium Moving",
    "slow": "Slow Moving",
    "slow moving": "Slow Moving",
    "lambat": "Slow Moving",
    "tidak bergerak": "Tidak bergerak",
    "non-moving": "Tidak bergerak",
    "non moving": "Tidak bergerak",
    "data belum cukup": "Data belum cukup",
}


def load_ground_truth_csv(csv_path: str) -> Dict[str, str]:
    """
    Membaca lembar validasi owner (mis. docs/lembar_validasi_owner.csv) yang memiliki
    kolom `id_produk` dan `label_owner`, lalu menormalkan label ke format standar.
    Baris dengan `label_owner` kosong otomatis dilewati.
    """
    gt: Dict[str, str] = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            pid = (row.get("id_produk") or "").strip()
            raw_lbl = (row.get("label_owner") or "").strip().lower()
            if not pid or not raw_lbl:
                continue
            normalized = _LABEL_ALIASES.get(raw_lbl)
            if not normalized:
                raise ValueError(
                    f"Label owner tidak dikenal untuk {pid}: '{row.get('label_owner')}'. "
                    "Gunakan: Fast Moving / Medium Moving / Slow Moving (atau Fast/Medium/Slow)."
                )
            gt[pid] = normalized
    return gt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluasi & perbandingan Threshold vs K-Means pada dataset final tim DS."
    )
    parser.add_argument(
        "--data-dir",
        default=os.path.join(BASE_DIR, "data"),
        help="Folder berisi 4 CSV dataset DS (default: data/).",
    )
    parser.add_argument(
        "--ground-truth",
        default=None,
        help="Opsional: path CSV lembar validasi owner (mis. docs/lembar_validasi_owner.csv).",
    )
    args = parser.parse_args()

    gt_map = load_ground_truth_csv(args.ground_truth) if args.ground_truth else None
    res = evaluate_and_compare(args.data_dir, ground_truth_map=gt_map)
    print_report(res)
