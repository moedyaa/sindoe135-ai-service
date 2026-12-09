"""
Unit Testing untuk Modul Klasifikasi Produk (3 Kelas + 2 Status Aturan) & Evaluasi Model
Penanggung Jawab: Pramudya Tien Meylandri (AE - A26-CS220)
"""

import csv
import os
import sys
import tempfile
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model.classifier import (
    build_daily_sales_payload_from_csv,
    classify_daily_sales_products,
    classify_products_for_api,
    load_and_extract_features,
)
from model.evaluate_models import evaluate_and_compare, load_ground_truth_csv


class TestProductClassification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = os.path.join(BASE_DIR, "data")

    def test_01_dataset_loading_and_4_features(self):
        """Memastikan 4 CSV final tim DS (55 produk) terbaca, fitur lengkap, dan stock-out ditangani."""
        features = load_and_extract_features(self.data_dir)
        self.assertEqual(len(features), 55)
        for item in features:
            for key in (
                "id_produk",
                "log_avg_weekly_sales",
                "sales_day_ratio",
                "sales_cv",
                "stock_to_sales_ratio",
                "observation_days",
                "in_stock_days",
                "stockout_days",
            ):
                self.assertIn(key, item)
            self.assertGreaterEqual(item["stok_akhir"], 0)
            self.assertEqual(item["observation_days"], 55)
            self.assertEqual(item["in_stock_days"] + item["stockout_days"], 55)

        # Produk P048 habis terjual 49 pack hanya dalam 6 hari berstok (49 hari stock-out)
        by_id = {x["id_produk"]: x for x in features}
        self.assertEqual(by_id["P048"]["in_stock_days"], 6)
        self.assertEqual(by_id["P048"]["stockout_days"], 49)
        self.assertGreater(by_id["P048"]["rata_rata_mingguan"], 50.0)

    def test_02_compare_threshold_vs_kmeans_advisor_metrics(self):
        """Memastikan evaluasi dataset final DS (stockout-aware) konsisten & sesuai masukan Advisor."""
        result = evaluate_and_compare(self.data_dir)
        tm = result["threshold_metrics"]
        km = result["kmeans_metrics"]
        agr = result["cross_model_agreement"]

        self.assertEqual(result["jumlah_produk_uji"], 55)
        self.assertEqual(result["periode_hari"], 55)
        self.assertEqual(result["stockout_ever_count"], 32)
        self.assertGreaterEqual(agr["agreement_pct"], 90.0)
        self.assertGreaterEqual(agr["cohen_kappa"], 0.85)
        self.assertEqual(tm["actionability"]["expiry_flag_rate_pct"], 100.0)
        self.assertEqual(km["actionability"]["expiry_flag_rate_pct"], 100.0)
        self.assertGreater(km["silhouette_score"], tm["silhouette_score"])
        self.assertLess(km["davies_bouldin_index"], tm["davies_bouldin_index"])
        self.assertLess(km["davies_bouldin_index"], 1.0)
        self.assertGreaterEqual(km["stability"]["ari_blocks"], tm["stability"]["ari_blocks"])

        # Pastikan seluruh 55 produk terklasifikasi dengan distribusi seimbang
        self.assertEqual(sum(tm["distribution"].values()), 55)
        self.assertEqual(sum(km["distribution"].values()), 55)
        self.assertGreaterEqual(km["distribution"].get("Slow Moving", 0), 10)
        self.assertIsNone(tm["ground_truth"])
        self.assertIsNone(km["ground_truth"])

        # Pastikan produk cepat habis karena stock-out (P048) masuk Fast Moving
        detail_by_id = {d["id_produk"]: d for d in result["detail_produk"]}
        self.assertEqual(detail_by_id["P048"]["pred_kmeans"], "Fast Moving")
        self.assertEqual(detail_by_id["P048"]["pred_threshold"], "Fast Moving")

        # Uji dukungan validasi ground truth opsional (untuk tahap validasi pemilik UMKM)
        sample_gt = {"P036": "Fast Moving", "P018": "Slow Moving"}
        res_with_gt = evaluate_and_compare(self.data_dir, ground_truth_map=sample_gt)
        self.assertEqual(res_with_gt["kmeans_metrics"]["ground_truth"]["accuracy_pct"], 100.0)

    def test_03_api_classification_3_classes_and_2_special_rules(self):
        """Menguji 3 kelas (Fast/Medium/Slow) + 'Tidak bergerak' + 'Data belum cukup' + alasan."""
        sample_payload = [
            {"id_produk": "P001", "nama_produk": "Nugget Laris", "stok_akhir": 4, "total_terjual": 300, "jumlah_hari_terjual": 48, "observation_days": 56},
            {"id_produk": "P002", "nama_produk": "Sosis Sedang", "stok_akhir": 12, "total_terjual": 140, "jumlah_hari_terjual": 32, "observation_days": 56},
            {"id_produk": "P003", "nama_produk": "Bakso Lambat", "stok_akhir": 20, "total_terjual": 25, "jumlah_hari_terjual": 10, "observation_days": 56},
            {"id_produk": "P029", "nama_produk": "Produk Baru", "stok_akhir": 10, "total_terjual": 3, "jumlah_hari_terjual": 2, "observation_days": 3},
            {"id_produk": "P030", "nama_produk": "Dead Stock", "stok_akhir": 14, "total_terjual": 0, "jumlah_hari_terjual": 0, "observation_days": 56},
        ]
        output = classify_products_for_api(sample_payload, periode_hari=56, jumlah_minggu=8.0, method="kmeans")
        by_id = {x["id_produk"]: x for x in output}
        self.assertEqual(by_id["P001"]["kategori_pergerakan"], "Fast Moving")
        self.assertEqual(by_id["P002"]["kategori_pergerakan"], "Medium Moving")
        self.assertEqual(by_id["P003"]["kategori_pergerakan"], "Slow Moving")
        self.assertEqual(by_id["P029"]["kategori_pergerakan"], "Data belum cukup")
        self.assertEqual(by_id["P030"]["kategori_pergerakan"], "Tidak bergerak")
        for row in output:
            self.assertTrue(len(row["alasan"]) > 10)

    def test_04_empty_payload_does_not_crash(self):
        output = classify_products_for_api([], periode_hari=56, method="kmeans")
        self.assertEqual(output, [])

    def test_05_classify_daily_sales_products_adapter(self):
        """Menguji adapter POST /classify untuk 3 kelas + Tidak bergerak + Data belum cukup."""
        products = [
            {"id": 1, "name": "Sosis Sapi", "stock": 12, "daily_sales": [6, 5, 7, 6, 5, 6, 7, 5, 6, 6, 5, 7, 6, 6]},
            {"id": 2, "name": "Cireng Isi", "stock": 20, "daily_sales": [3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2]},
            {"id": 3, "name": "Siomay Udang", "stock": 25, "daily_sales": [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]},
            {"id": 4, "name": "Kentang Dead", "stock": 15, "daily_sales": [0] * 14},
            {"id": 5, "name": "Produk Baru", "stock": 10, "daily_sales": [2, 1, 2]},
        ]
        res = classify_daily_sales_products(products, method="kmeans")
        self.assertEqual(res["method"], "kmeans")
        by_id = {item["id"]: item for item in res["items"]}
        self.assertEqual(by_id[1]["category"], "Fast Moving")
        self.assertEqual(by_id[2]["category"], "Medium Moving")
        self.assertEqual(by_id[3]["category"], "Slow Moving")
        self.assertEqual(by_id[4]["category"], "Tidak bergerak")
        self.assertEqual(by_id[5]["category"], "Data belum cukup")
        self.assertIn("reason", by_id[1])

    def test_06_classify_all_zero_and_short_sales(self):
        """Produk tanpa penjualan dengan stok > 0 -> 'Tidak bergerak'; data < 7 hari -> 'Data belum cukup'."""
        products = [
            {"id": 1, "name": "Stok Diam", "stock": 10, "daily_sales": [0] * 14},
            {"id": 2, "name": "Produk Baru B", "stock": 5, "daily_sales": []},
        ]
        res = classify_daily_sales_products(products, method="kmeans")
        self.assertEqual(res["counts"]["non_moving"], 1)
        self.assertEqual(res["counts"]["insufficient_data"], 1)

    def test_07_classify_14_day_payload_from_55_ds_products(self):
        """Memastikan payload 14 hari dari 55 produk CSV final DS berjalan normal untuk POST /classify."""
        payload = build_daily_sales_payload_from_csv(self.data_dir, reference_date="2026-11-24", window_days=14)
        self.assertEqual(len(payload), 55)
        for method in ("kmeans", "threshold"):
            res = classify_daily_sales_products(payload, method=method)
            self.assertEqual(len(res["items"]), 55)
            self.assertEqual(sum(res["counts"].values()), 55)
            # Produk P018 (stok 91, tidak terjual di 14 hari terakhir) terdeteksi 'Tidak bergerak'
            by_id = {item["id"]: item for item in res["items"]}
            self.assertEqual(by_id["P018"]["category"], "Tidak bergerak")
            self.assertTrue(len(by_id["P018"]["reason"]) > 10)

    def test_08_owner_validation_sheet_and_ground_truth_loader(self):
        """Memastikan lembar validasi owner (36 produk bertingkat) valid & loader ground truth bekerja."""
        sheet_path = os.path.join(BASE_DIR, "docs", "lembar_validasi_owner.csv")
        self.assertTrue(os.path.exists(sheet_path))
        with open(sheet_path, "r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 36)
        self.assertEqual(len({r["id_produk"] for r in rows}), 36)
        # Saat masih kosong, loader mengembalikan dict kosong
        self.assertEqual(load_ground_truth_csv(sheet_path), {})

        # Uji normalisasi label singkat/bahasa Indonesia
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="") as tmp:
            w = csv.writer(tmp)
            w.writerow(["id_produk", "label_owner"])
            w.writerow(["P036", "Fast"])
            w.writerow(["P006", "Sedang"])
            w.writerow(["P018", "lambat"])
            w.writerow(["P001", ""])
            tmp_path = tmp.name
        try:
            gt = load_ground_truth_csv(tmp_path)
            self.assertEqual(gt, {"P036": "Fast Moving", "P006": "Medium Moving", "P018": "Slow Moving"})
        finally:
            os.remove(tmp_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
