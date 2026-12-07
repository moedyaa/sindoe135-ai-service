"""
Script Pembuat Data Dummy Sesuai Skema Tim Data Science (refrensi.docx) & Masukan Advisor 2.2
Sindoe135 Frozen Food Ponorogo (Capstone A26-CS220)

Menghasilkan 4 file CSV di folder ai-service/data/:
- 30 produk frozen food selama 8 minggu (56 hari: 30 Sep - 24 Nov 2026)
- Sebaran realistis 3 kelas laten (FAST, MEDIUM, SLOW) + 2 kasus khusus:
  * P029: Produk baru (baru masuk 3 hari terakhir -> status "Data belum cukup")
  * P030: Produk tanpa penjualan 56 hari dengan sisa stok > 0 -> status "Tidak bergerak"
"""

import csv
import os
import random
from datetime import datetime, timedelta

random.seed(135)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# (id, nama, brand, kategori, satuan, harga_jual, harga_beli, latent_profile)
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
    ("P010", "Dumpling Ayam", "Cedea", "Dumpling", "Pack", 24000, 19000, "MEDIUM"),
    ("P011", "Chikuwa Mini", "Cedea", "Olahan Ikan", "Pack", 22000, 17500, "MEDIUM"),
    ("P012", "Sosis Sapi Cocktail", "MaxChoice", "Sosis", "Pack", 34000, 28000, "SLOW"),
    ("P013", "Bakso Ikan Spesial", "Sakana", "Bakso", "Pack", 26000, 21000, "MEDIUM"),
    ("P014", "Siomay Ikan", "Sakana", "Dimsum", "Pack", 27000, 22000, "MEDIUM"),
    ("P015", "Otak-Otak Ikan", "Minaku", "Olahan Ikan", "Pack", 19000, 15000, "FAST"),
    ("P016", "Kaki Naga Ikan", "Minaku", "Olahan Ikan", "Pack", 20000, 15500, "MEDIUM"),
    ("P017", "Bola Udang", "Cedea", "Olahan Ikan", "Pack", 26000, 21000, "MEDIUM"),
    ("P018", "Bola Salmon", "Cedea", "Olahan Ikan", "Pack", 28000, 22500, "SLOW"),
    ("P019", "Crab Stick 250g", "Cedea", "Olahan Ikan", "Pack", 21000, 16500, "MEDIUM"),
    ("P020", "Spicy Wings", "Fiesta", "Ayam Olahan", "Pack", 44000, 38000, "MEDIUM"),
    ("P021", "Karage Ayam", "Fiesta", "Ayam Olahan", "Pack", 41000, 35000, "MEDIUM"),
    ("P022", "Kentang Crinkle Cut", "MyDaibel", "Kentang", "Pack", 31000, 25500, "SLOW"),
    ("P023", "Cireng Salju Bumbu Rujak", "Bonju", "Camilan", "Pack", 15000, 11500, "MEDIUM"),
    ("P024", "Donat Kentang Beku", "Donita", "Camilan", "Pack", 24000, 19000, "SLOW"),
    ("P025", "Lumpia Udang Kulit Tahu", "Sakana", "Dimsum", "Pack", 29000, 23500, "SLOW"),
    ("P026", "Ekkado Puyuh", "Sakana", "Olahan Ikan", "Pack", 30000, 24500, "SLOW"),
    ("P027", "Sosis Bakar Jumbo", "Kimbo", "Sosis", "Pack", 36000, 30000, "SLOW"),
    ("P028", "Kornet Sapi Sachet", "Pronas", "Daging Olahan", "Pack", 25000, 20000, "MEDIUM"),
    ("P029", "Patty Burger Sapi", "Bernardi", "Daging Olahan", "Pack", 37000, 31000, "NEW"),
    ("P030", "Fish Roll", "Cedea", "Olahan Ikan", "Pack", 23000, 18000, "NON_MOVING"),
]

NUM_DAYS = 56
NUM_WEEKS = 8
START_DATE = datetime(2026, 9, 30)
REF_DATE = datetime(2026, 11, 24)


def get_latent_profiles():
    """Mengembalikan peta id_produk -> label laten simulasi untuk evaluasi pemulihan (recovery)."""
    mapping = {
        "FAST": "Fast Moving",
        "MEDIUM": "Medium Moving",
        "SLOW": "Slow Moving",
        "NEW": "Data belum cukup",
        "NON_MOVING": "Tidak bergerak",
    }
    return {p[0]: mapping[p[7]] for p in PRODUCTS_RAW}


def generate_all():
    # 1. Produk.csv
    produk_path = os.path.join(DATA_DIR, "Produk.csv")
    with open(produk_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id_produk", "nama_produk", "brand", "kategori", "satuan_stok", "harga_jual"])
        for p in PRODUCTS_RAW:
            writer.writerow([p[0], p[1], p[2], p[3], p[4], p[5]])

    raw_daily_events = []
    total_sold_per_product = {p[0]: 0 for p in PRODUCTS_RAW}

    for day_offset in range(NUM_DAYS):
        curr_date = START_DATE + timedelta(days=day_offset)
        daily_products = []
        for p in PRODUCTS_RAW:
            pid, _, _, _, satuan, harga_jual, _, profile = p
            if profile == "NON_MOVING":
                continue  # Tidak ada penjualan sama sekali (0) selama 56 hari
            if profile == "NEW":
                # Produk baru masuk 3 hari terakhir (22-24 Nov)
                if day_offset >= NUM_DAYS - 3 and random.random() < 0.7:
                    daily_products.append((pid, random.randint(1, 2), satuan, harga_jual))
                continue
            if profile == "FAST":
                # Cepat laku: ~32-48 pack/minggu, laku hampir setiap hari (75-90% hari)
                if random.random() < 0.84:
                    qty = random.randint(4, 9)
                    daily_products.append((pid, qty, satuan, harga_jual))
            elif profile == "MEDIUM":
                # Menengah: ~14-24 pack/minggu, laku rutin sekitar 50-65% hari
                if random.random() < 0.58:
                    qty = random.randint(2, 5)
                    daily_products.append((pid, qty, satuan, harga_jual))
            else:
                # Lambat: ~3-8 pack/minggu, jarang laku (15-28% hari)
                if pid == "P012":
                    # Kasus borongan sesekali (variabilitas tinggi, jarang laku)
                    if day_offset in (5, 19, 34, 49):
                        daily_products.append((pid, 12, satuan, harga_jual))
                elif random.random() < 0.22:
                    qty = random.randint(1, 3)
                    daily_products.append((pid, qty, satuan, harga_jual))

        random.shuffle(daily_products)
        raw_daily_events.append((curr_date, daily_products))
        for pid, qty, _, _ in daily_products:
            total_sold_per_product[pid] += qty

    # 2. Barang_masuk.csv & 3. Penyesuaian_stok.csv
    barang_masuk_rows = []
    penyesuaian_rows = []
    product_batches = {}
    bm_idx = 1
    pb_idx = 1
    ps_idx = 1

    for i, p in enumerate(PRODUCTS_RAW):
        pid, _, _, _, satuan, _, harga_beli, profile = p
        sold = total_sold_per_product[pid]

        if profile == "NEW":
            # Produk baru hanya punya 1 batch masuk pada 2026-11-22 (3 hari observasi)
            bm_id = f"BM{bm_idx:03d}"
            bm_idx += 1
            qty_in = sold + 10
            exp_date = (REF_DATE + timedelta(days=45)).strftime("%Y-%m-%d")
            barang_masuk_rows.append([
                bm_id,
                f"PB{(pb_idx // 3) + 1:03d}",
                "2026-11-22",
                pid,
                "Pembelian",
                qty_in,
                satuan,
                harga_beli,
                exp_date,
            ])
            pb_idx += 1
            product_batches[pid] = [{"id": bm_id, "rem": qty_in}]
            continue

        bm_id_1 = f"BM{bm_idx:03d}"
        bm_idx += 1
        bm_id_2 = f"BM{bm_idx:03d}"
        bm_idx += 1

        adj_qty = 0
        if i % 7 == 0 and profile != "NON_MOVING":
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
            target_ending_stock = random.choice([2, 3, 4, 5, 6, 8, 10])
            exp_days = random.randint(25, 60)
        elif profile == "MEDIUM":
            target_ending_stock = random.choice([5, 8, 10, 12, 15])
            exp_days = random.randint(18, 50)
        elif profile == "NON_MOVING":
            target_ending_stock = 14
            exp_days = 7  # Sangat berisiko kedaluwarsa!
        else:
            target_ending_stock = random.choice([10, 14, 18, 22])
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

        product_batches[pid] = [
            {"id": bm_id_1, "rem": batch1_qty - adj_qty},
            {"id": bm_id_2, "rem": batch2_qty},
        ]

    # 4. Penjualan.csv dengan alokasi FEFO (id_barang_masuk)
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

    with open(os.path.join(DATA_DIR, "Penjualan.csv"), "w", newline="", encoding="utf-8") as f:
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

    with open(os.path.join(DATA_DIR, "Barang_masuk.csv"), "w", newline="", encoding="utf-8") as f:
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

    with open(os.path.join(DATA_DIR, "Penyesuaian_stok.csv"), "w", newline="", encoding="utf-8") as f:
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

    print(f"Berhasil membuat 4 file CSV data dummy (8 Minggu / 56 Hari, 3 Kelas + 2 Kasus Khusus) di: {DATA_DIR}")
    print(f"- Produk.csv           : {len(PRODUCTS_RAW)} produk")
    print(f"- Barang_masuk.csv     : {len(barang_masuk_rows)} baris batch")
    print(f"- Penjualan.csv        : {len(penjualan_rows)} baris detail alokasi FEFO")
    print(f"- Penyesuaian_stok.csv : {len(penyesuaian_rows)} baris penyesuaian")


if __name__ == "__main__":
    generate_all()
