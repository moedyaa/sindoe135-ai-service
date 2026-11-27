"""
Script Pembuat Data Dummy Sesuai Kesepakatan Tim Data Science (refrensi.docx + Konfirmasi DS)
Sindoe135 Frozen Food Ponorogo (Capstone A26-CS220)

Spesifikasi Kesepakatan DS:
- Jumlah produk: 30 produk
- Rentang waktu simulasi: 8 minggu (56 hari / ~2 bulan)
- Penjualan.csv memiliki kolom id_barang_masuk (FK ke Barang_masuk.csv berdasarkan FEFO)
- Rata-rata mingguan keseluruhan produk (Mean) berada di kisaran ~21.85 pack/minggu
"""

import csv
import os
import random
from datetime import datetime, timedelta

random.seed(135)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_dummy")
os.makedirs(DATA_DIR, exist_ok=True)

PRODUCTS_RAW = [
    ("P001", "Dumpling Keju", "Cedea", "Dumpling", "Pack", 25000, 20000, "FAST"),
    ("P002", "Dumpling Keju", "Jafpa", "Dumpling", "Pack", 23000, 18000, "SLOW"),
    ("P003", "Nugget Ayam", "Cedea", "Nugget", "Pack", 30000, 25000, "FAST"),
    ("P004", "Sosis Ayam", "Belfoods", "Sosis", "Pack", 20000, 16000, "FAST"),
    ("P005", "Chicken Nugget Crispy", "Fiesta", "Nugget", "Pack", 42000, 36000, "FAST"),
    ("P006", "Sosis Singles Keju", "Kanzler", "Sosis", "Pack", 38000, 32000, "FAST"),
    ("P007", "Crispy Chicken Nugget", "Kanzler", "Nugget", "Pack", 45000, 39000, "FAST"),
    ("P008", "Bakso Sapi SB", "Sumber Selera", "Bakso", "Pack", 35000, 29000, "FAST"),
    ("P009", "Kentang Goreng Shoestring", "Aviko", "Kentang", "Pack", 32000, 26000, "FAST"),
    ("P010", "Dumpling Ayam", "Cedea", "Dumpling", "Pack", 24000, 19000, "FAST"),
    ("P011", "Chikuwa Mini", "Cedea", "Olahan Ikan", "Pack", 22000, 17500, "FAST"),
    ("P012", "Sosis Sapi Cocktail", "MaxChoice", "Sosis", "Pack", 34000, 28000, "SLOW"),
    ("P013", "Bakso Ikan Spesial", "Sakana", "Bakso", "Pack", 26000, 21000, "SLOW"),
    ("P014", "Siomay Ikan", "Sakana", "Dimsum", "Pack", 27000, 22000, "SLOW"),
    ("P015", "Otak-Otak Ikan", "Minaku", "Olahan Ikan", "Pack", 19000, 15000, "FAST"),
    ("P016", "Kaki Naga Ikan", "Minaku", "Olahan Ikan", "Pack", 20000, 15500, "SLOW"),
    ("P017", "Bola Udang", "Cedea", "Olahan Ikan", "Pack", 26000, 21000, "SLOW"),
    ("P018", "Bola Salmon", "Cedea", "Olahan Ikan", "Pack", 28000, 22500, "SLOW"),
    ("P019", "Crab Stick 250g", "Cedea", "Olahan Ikan", "Pack", 21000, 16500, "FAST"),
    ("P020", "Spicy Wings", "Fiesta", "Ayam Olahan", "Pack", 44000, 38000, "SLOW"),
    ("P021", "Karage Ayam", "Fiesta", "Ayam Olahan", "Pack", 41000, 35000, "SLOW"),
    ("P022", "Kentang Crinkle Cut", "MyDaibel", "Kentang", "Pack", 31000, 25500, "SLOW"),
    ("P023", "Cireng Salju Bumbu Rujak", "Bonju", "Camilan", "Pack", 15000, 11500, "FAST"),
    ("P024", "Donat Kentang Beku", "Donita", "Camilan", "Pack", 24000, 19000, "SLOW"),
    ("P025", "Lumpia Udang Kulit Tahu", "Sakana", "Dimsum", "Pack", 29000, 23500, "SLOW"),
    ("P026", "Ekkado Puyuh", "Sakana", "Olahan Ikan", "Pack", 30000, 24500, "SLOW"),
    ("P027", "Sosis Bakar Jumbo", "Kimbo", "Sosis", "Pack", 36000, 30000, "SLOW"),
    ("P028", "Kornet Sapi Sachet", "Pronas", "Daging Olahan", "Pack", 25000, 20000, "SLOW"),
    ("P029", "Patty Burger Sapi", "Bernardi", "Daging Olahan", "Pack", 37000, 31000, "SLOW"),
    ("P030", "Fish Roll", "Cedea", "Olahan Ikan", "Pack", 23000, 18000, "SLOW"),
]

# Simulasi 8 minggu (56 hari): 30 September 2026 s/d 24 November 2026
NUM_DAYS = 56
NUM_WEEKS = 8
START_DATE = datetime(2026, 9, 30)
REF_DATE = datetime(2026, 11, 24)


def generate_all():
    # 1. Produk.csv
    produk_path = os.path.join(DATA_DIR, "Produk.csv")
    with open(produk_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id_produk", "nama_produk", "brand", "kategori", "satuan_stok", "harga_jual"])
        for p in PRODUCTS_RAW:
            writer.writerow([p[0], p[1], p[2], p[3], p[4], p[5]])

    # Simulasikan kejadian penjualan harian selama 56 hari (8 minggu)
    raw_daily_events = []
    total_sold_per_product = {p[0]: 0 for p in PRODUCTS_RAW}

    for day_offset in range(NUM_DAYS):
        curr_date = START_DATE + timedelta(days=day_offset)
        daily_products = []
        for p in PRODUCTS_RAW:
            pid, _, _, _, satuan, harga_jual, _, profile = p
            if pid == "P030":
                continue  # Skenario uji penjualan 0
            if pid == "P012":
                # Kasus khusus: diborong sesekali dalam jumlah besar (total tinggi, tapi jarang laku / hanya 9 hari)
                if day_offset in (3, 11, 18, 25, 33, 39, 45, 51):
                    daily_products.append((pid, 24, satuan, harga_jual))
                continue
            if pid == "P019":
                # Kasus khusus: laku rutin hampir setiap hari (~42 hari), tapi sekali beli 3-4 pack (rata-rata mingguan ~20.5, sedikit di bawah mean)
                if random.random() < 0.78:
                    daily_products.append((pid, random.randint(3, 4), satuan, harga_jual))
                continue
            if profile == "FAST":
                # Fast moving: ~34-42 pack/minggu (~270-335 pack selama 8 minggu)
                if random.random() < 0.80:
                    qty = random.randint(4, 9)
                    daily_products.append((pid, qty, satuan, harga_jual))
            else:
                # Slow moving: ~8-14 pack/minggu (~65-115 pack selama 8 minggu)
                if random.random() < 0.35:
                    qty = random.randint(2, 5)
                    daily_products.append((pid, qty, satuan, harga_jual))

        random.shuffle(daily_products)
        raw_daily_events.append((curr_date, daily_products))
        for pid, qty, _, _ in daily_products:
            total_sold_per_product[pid] += qty

    # 2. Barang_masuk.csv & 3. Penyesuaian_stok.csv
    # Buat 2 batch per produk (Batch 1: Stok Awal 30 Sep, Batch 2: Pembelian 28 Okt)
    barang_masuk_rows = []
    penyesuaian_rows = []
    product_batches = {}
    bm_idx = 1
    pb_idx = 1
    ps_idx = 1

    for i, p in enumerate(PRODUCTS_RAW):
        pid, _, _, _, satuan, _, harga_beli, profile = p
        sold = total_sold_per_product[pid]

        bm_id_1 = f"BM{bm_idx:03d}"
        bm_idx += 1
        bm_id_2 = f"BM{bm_idx:03d}"
        bm_idx += 1

        adj_qty = 0
        if i % 7 == 0:
            adj_qty = random.randint(1, 2)
            alasan = random.choice([
                ("Barang Rusak", "Kemasan bocor"),
                ("Produk Cacat", "Kondisi produk tidak layak jual"),
                ("Kedaluwarsa", "Melewati tanggal kedaluwarsa"),
            ])
            ps_id = f"PS{ps_idx:03d}"
            ps_idx += 1
            penyesuaian_rows.append([
                ps_id,
                "2026-11-20 14:00:00",
                pid,
                bm_id_1,
                alasan[0],
                adj_qty,
                satuan,
                alasan[1],
            ])

        if profile == "FAST":
            target_ending_stock = random.choice([2, 3, 4, 5, 6, 8, 12])
            exp_days = random.randint(20, 60)
        else:
            target_ending_stock = random.choice([4, 10, 14, 18, 22])
            exp_days = random.choice([6, 9, 12, 25, 45])

        total_in_needed = sold + adj_qty + target_ending_stock
        batch1_qty = (total_in_needed // 2) + adj_qty
        batch2_qty = total_in_needed - batch1_qty

        exp_date_1 = (REF_DATE + timedelta(days=exp_days)).strftime("%Y-%m-%d")
        exp_date_2 = (REF_DATE + timedelta(days=exp_days + 25)).strftime("%Y-%m-%d")

        barang_masuk_rows.append([
            bm_id_1,
            "NULL",
            "2026-09-30",
            pid,
            "Stok Awal",
            batch1_qty,
            satuan,
            harga_beli,
            exp_date_1,
        ])

        pb_id = f"PB{(pb_idx // 3) + 1:03d}"
        pb_idx += 1
        barang_masuk_rows.append([
            bm_id_2,
            pb_id,
            "2026-10-28",
            pid,
            "Pembelian",
            batch2_qty,
            satuan,
            harga_beli,
            exp_date_2,
        ])

        # Simpan sisa kuota batch1 (setelah dikurangi penyesuaian) untuk alokasi FEFO penjualan
        product_batches[pid] = [
            {"id": bm_id_1, "rem": batch1_qty - adj_qty},
            {"id": bm_id_2, "rem": batch2_qty},
        ]

    # 4. Penjualan.csv lengkap dengan kolom id_barang_masuk (alokasi FEFO otomatis)
    penjualan_rows = []
    detail_idx = 1
    trx_idx = 1

    for curr_date, daily_products in raw_daily_events:
        idx = 0
        while idx < len(daily_products):
            chunk_size = random.randint(1, 3)
            chunk = daily_products[idx : idx + chunk_size]
            idx += chunk_size
            trx_id = f"TRX{trx_idx:04d}"
            trx_idx += 1
            hour = random.randint(8, 20)
            minute = random.choice([0, 15, 30, 45])
            dt_str = curr_date.strftime(f"%Y-%m-%d {hour:02d}:{minute:02d}:00")

            for pid, qty, satuan, harga_jual in chunk:
                rem_to_allocate = qty
                for b in product_batches[pid]:
                    if rem_to_allocate <= 0:
                        break
                    if b["rem"] > 0:
                        take = min(rem_to_allocate, b["rem"])
                        b["rem"] -= take
                        rem_to_allocate -= take
                        d_id = f"D{detail_idx:04d}"
                        detail_idx += 1
                        penjualan_rows.append([
                            d_id,
                            trx_id,
                            dt_str,
                            pid,
                            b["id"],
                            take,
                            satuan,
                            harga_jual,
                        ])

    penjualan_path = os.path.join(DATA_DIR, "Penjualan.csv")
    with open(penjualan_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id_detail_penjualan",
            "id_transaksi",
            "tanggal_transaksi",
            "id_produk",
            "id_barang_masuk",
            "jumlah_terjual",
            "satuan_terjual",
            "harga_jual_satuan",
        ])
        writer.writerows(penjualan_rows)

    bm_path = os.path.join(DATA_DIR, "Barang_masuk.csv")
    with open(bm_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id_barang_masuk",
            "id_pembelian",
            "tanggal_masuk",
            "id_produk",
            "jenis_penerimaan",
            "jumlah_masuk",
            "satuan_stok",
            "harga_beli_satuan",
            "tanggal_kedaluwarsa",
        ])
        writer.writerows(barang_masuk_rows)

    ps_path = os.path.join(DATA_DIR, "Penyesuaian_stok.csv")
    with open(ps_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id_pergerakan_stok",
            "tanggal",
            "id_produk",
            "id_barang_masuk",
            "jenis_pergerakan",
            "jumlah",
            "satuan_stok",
            "keterangan",
        ])
        writer.writerows(penyesuaian_rows)

    weekly_avgs = [total_sold_per_product[p[0]] / NUM_WEEKS for p in PRODUCTS_RAW]
    overall_mean = sum(weekly_avgs) / len(weekly_avgs)

    print(f"Berhasil membuat 4 file CSV data dummy (8 Minggu / 56 Hari) di: {DATA_DIR}")
    print(f"- Produk.csv           : {len(PRODUCTS_RAW)} produk")
    print(f"- Barang_masuk.csv     : {len(barang_masuk_rows)} baris batch")
    print(f"- Penjualan.csv        : {len(penjualan_rows)} baris detail alokasi FEFO (dengan id_barang_masuk)")
    print(f"- Penyesuaian_stok.csv : {len(penyesuaian_rows)} baris penyesuaian")
    print(f"- Mean Rata-rata Penjualan Mingguan Toko: {overall_mean:.2f} pack/minggu")


if __name__ == "__main__":
    generate_all()
