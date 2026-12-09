"""
Unit Testing untuk Modul Klasifikasi Produk (3 Kelas + 2 Status Aturan) & Evaluasi Model
Penanggung Jawab: Pramudya Tien Meylandri (AE - A26-CS220)
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model.classifier import (
    classify_daily_sales_products,
    classify_products_for_api,
    load_and_extract_features,
)
from model.evaluate_models import evaluate_and_compare


class TestProductClassification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = os.path.join(BASE_DIR, "data")

    def test_01_dataset_loading_and_4_features(self):
        """Memastikan 4 CSV final tim DS (55 produk) terbaca dan menghasilkan 4 fitur multi-dimensi."""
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
            ):
                self.assertIn(key, item)
            self.assertGreaterEqual(item["stok_akhir"], 0)
            self.assertEqual(item["observation_days"], 55)

    def test_02_compare_threshold_vs_kmeans_advisor_metrics(self):
        """Memastikan evaluasi dataset final DS mencakup Stabilitas, Kesepakatan, Sensitivitas, Aksi, serta Silhouette/DBI."""
        result = evaluate_and_compare(self.data_dir)
        tm = result["threshold_metrics"]
        km = result["kmeans_metrics"]

        self.assertEqual(result["jumlah_produk_uji"], 55)
        self.assertEqual(result["periode_hari"], 55)
        self.assertIn("ari_blocks", tm["stability"])
        self.assertIn("ari_blocks", km["stability"])
        self.assertIn("cohen_kappa", result["cross_model_agreement"])
        self.assertEqual(tm["actionability"]["expiry_flag_rate_pct"], 100.0)
        self.assertEqual(km["actionability"]["expiry_flag_rate_pct"], 100.0)
        self.assertGreater(km["silhouette_score"], tm["silhouette_score"])
        self.assertLess(km["davies_bouldin_index"], tm["davies_bouldin_index"])
        self.assertLess(km["davies_bouldin_index"], 2.0)

        # Pastikan seluruh 55 produk terklasifikasi
        self.assertEqual(sum(tm["distribution"].values()), 55)
        self.assertEqual(sum(km["distribution"].values()), 55)
        self.assertIsNone(tm["ground_truth"])
        self.assertIsNone(km["ground_truth"])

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
