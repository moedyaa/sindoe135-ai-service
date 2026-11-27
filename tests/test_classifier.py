"""
Unit Testing untuk Modul Klasifikasi Produk & Perbandingan Konfigurasi Model
Penanggung Jawab: Pramudya Tien Meylandri (AE - A26-CS220)

Skenario sesuai Rencana Pengujian di Project Plan:
1. Menjalankan evaluasi pada dataset menggunakan 2 konfigurasi (Threshold vs K-Means) dengan metrik yang sama.
2. Memastikan pengelompokan produk (Fast Moving vs Slow Moving) akurat untuk mencegah penumpukan barang.
3. Menguji penanganan kasus ekstrem dan data penjualan kosong (0 terjual) pada fungsi API.
"""

import os
import sys
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model.classifier import (
    KMeansClassifier,
    ThresholdClassifier,
    classify_products_for_api,
    load_and_extract_features,
)
from model.evaluate_models import evaluate_and_compare


class TestProductClassification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_dir = os.path.join(BASE_DIR, "data_dummy")

    def test_01_dataset_loading_and_fefo_features(self):
        """Memastikan 4 CSV skema DS terbaca dan menghasilkan fitur lengkap untuk 30 produk."""
        features = load_and_extract_features(self.data_dir)
        self.assertEqual(len(features), 30)
        for item in features:
            self.assertIn("id_produk", item)
            self.assertIn("rata_rata_harian", item)
            self.assertIn("jumlah_hari_terjual", item)
            self.assertIn("perputaran_stok", item)
            self.assertGreaterEqual(item["stok_akhir"], 0)

    def test_02_compare_threshold_vs_kmeans_same_metrics(self):
        """Membandingkan Threshold vs K-Means dengan metrik Silhouette, DBI, dan Akurasi Bisnis."""
        result = evaluate_and_compare(self.data_dir)
        tm = result["threshold_metrics"]
        km = result["kmeans_metrics"]

        self.assertGreater(tm["silhouette_score"], 0.0)
        self.assertGreater(km["silhouette_score"], 0.0)
        self.assertLess(km["davies_bouldin_index"], 2.0)
        self.assertGreaterEqual(km["business_accuracy_pct"], 85.0)
        self.assertIn("K-Means", result["selected_model"])

    def test_03_api_classification_normal_and_zero_sales(self):
        """Menguji fungsi API terhadap produk sangat laris, kurang laku, dan penjualan 0 (kosong)."""
        sample_payload = [
            {
                "id_produk": "P001",
                "nama_produk": "Dumpling Keju (Cedea)",
                "stok_akhir": 4,
                "total_terjual": 90,
                "jumlah_hari_terjual": 25,
                "sisa_hari_kedaluwarsa": 30,
            },
            {
                "id_produk": "P002",
                "nama_produk": "Dumpling Keju (Jafpa)",
                "stok_akhir": 18,
                "total_terjual": 8,
                "jumlah_hari_terjual": 5,
                "sisa_hari_kedaluwarsa": 10,
            },
            {
                "id_produk": "P030",
                "nama_produk": "Fish Roll (Cedea)",
                "stok_akhir": 12,
                "total_terjual": 0,
                "jumlah_hari_terjual": 0,
                "sisa_hari_kedaluwarsa": 7,
            },
        ]
        output = classify_products_for_api(sample_payload, periode_hari=30, method="kmeans")
        self.assertEqual(len(output), 3)
        self.assertEqual(output[0]["kategori_pergerakan"], "Fast Moving")
        self.assertEqual(output[0]["status_peringatan"], "Stok Hampir Habis")
        self.assertEqual(output[1]["kategori_pergerakan"], "Slow Moving")
        self.assertEqual(output[1]["status_peringatan"], "Mendekati Kedaluwarsa")
        self.assertEqual(output[2]["kategori_pergerakan"], "Slow Moving")

    def test_04_empty_payload_does_not_crash(self):
        """Memastikan API tidak error saat menerima list produk kosong."""
        output = classify_products_for_api([], periode_hari=30, method="kmeans")
        self.assertEqual(output, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
