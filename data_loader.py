"""
data_loader.py
==============
Modul untuk memuat dan mempersiapkan dataset berita saham Indonesia.

Dataset: Indonesian News Dataset (filtered — topik saham & pasar modal)
Format  : JSON (data.json)
Kolom yang digunakan:
  - id      : ID unik artikel
  - source  : Sumber media (cnbcindonesia, okezone, kumparan, dll)
  - title   : Judul berita
  - content : Isi lengkap berita (digunakan sebagai korpus BM25)
  - date    : Tanggal publikasi
  - url     : URL artikel asli
  - summary : Ringkasan otomatis artikel
  - image   : URL gambar thumbnail
"""

import os
import json
import pickle
import pandas as pd
from bm25 import BM25


# ─────────────────────────────────────────
# Konstanta konfigurasi
# ─────────────────────────────────────────
DATASET_PATH = os.environ.get("DATASET_PATH", "data.json")
INDEX_CACHE  = "bm25_index.pkl"   # File cache indeks BM25
DATA_CACHE   = "articles.pkl"     # File cache data artikel


def load_dataset(path: str = DATASET_PATH) -> pd.DataFrame:
    """
    Muat dataset JSON dan bersihkan data.

    Langkah:
    1. Baca file JSON → list of dict → DataFrame
    2. Hapus baris dengan title atau content kosong
    3. Parse tanggal ke format yang lebih bersih
    """
    print(f"[data_loader] Memuat dataset JSON dari: {path}")

    # Baca JSON — format: list of objects
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    df = pd.DataFrame(records)
    print(f"[data_loader] Dimuat: {len(df)} artikel")

    # Pastikan kolom wajib ada
    for col in ["title", "content"]:
        if col not in df.columns:
            raise ValueError(f"Kolom wajib '{col}' tidak ditemukan di dataset")

    # Hapus baris dengan title atau content kosong/NaN
    before = len(df)
    df = df.dropna(subset=["title", "content"])
    df = df[df["title"].str.strip() != ""]
    df = df[df["content"].str.strip() != ""]
    df = df.reset_index(drop=True)
    print(f"[data_loader] Setelah pembersihan: {len(df)} artikel ({before - len(df)} dihapus)")

    # Parse kolom tanggal ke format yang ramah tampilan
    df["date"] = pd.to_datetime(df.get("date", ""), errors="coerce", utc=True)
    df["date_str"] = df["date"].dt.strftime("%d %B %Y").fillna("Tanggal tidak diketahui")

    # Isi nilai kosong pada kolom opsional
    df["summary"] = df.get("summary", pd.Series([""] * len(df))).fillna("")
    df["image"]   = df.get("image",   pd.Series([""] * len(df))).fillna("")
    df["url"]     = df.get("url",     pd.Series(["#"] * len(df))).fillna("#")
    df["source"]  = df.get("source",  pd.Series(["unknown"] * len(df))).fillna("unknown")

    return df


def build_or_load_index(df: pd.DataFrame) -> tuple[BM25, list[dict]]:
    """
    Bangun indeks BM25 atau muat dari cache jika sudah ada.

    Proses pembangunan indeks:
    1. Gabungkan title (diulang 2x) + content sebagai teks dokumen
       → title mendapat bobot lebih tinggi dalam scoring
    2. Inisialisasi objek BM25 dengan parameter k1=1.5, b=0.75
    3. Panggil fit() untuk membangun inverted index
    4. Simpan ke cache (.pkl) agar startup berikutnya lebih cepat

    Mengembalikan:
      - bm25_index : objek BM25 yang sudah ter-fit
      - articles   : list dict artikel (untuk JSON response)
    """
    # Cek apakah cache sudah ada → langsung load, lebih cepat
    if os.path.exists(INDEX_CACHE) and os.path.exists(DATA_CACHE):
        print("[data_loader] Memuat indeks dari cache...")
        with open(INDEX_CACHE, "rb") as f:
            bm25_index = pickle.load(f)
        with open(DATA_CACHE, "rb") as f:
            articles = pickle.load(f)
        print(f"[data_loader] Cache dimuat: {len(articles)} dokumen")
        return bm25_index, articles

    print("[data_loader] Membangun indeks BM25 baru...")

    # Konversi DataFrame ke list of dict untuk JSON response
    articles = df.to_dict(orient="records")

    # Bangun corpus: title diulang 2x agar kecocokan judul diberi bobot lebih
    corpus = []
    for _, row in df.iterrows():
        doc_text = f"{row['title']} {row['title']} {row['content']}"
        corpus.append(doc_text)

    # Fit BM25 — bangun inverted index dan hitung IDF semua term
    bm25_index = BM25(k1=1.5, b=0.75)
    bm25_index.fit(corpus)

    print(f"[data_loader] Indeks selesai: {len(articles)} dokumen, "
          f"{len(bm25_index.inverted_index)} term unik")

    # Simpan ke cache pickle untuk startup berikutnya
    with open(INDEX_CACHE, "wb") as f:
        pickle.dump(bm25_index, f)
    with open(DATA_CACHE, "wb") as f:
        pickle.dump(articles, f)
    print("[data_loader] Cache disimpan.")

    return bm25_index, articles
