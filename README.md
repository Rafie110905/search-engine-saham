# SahamSearch — Search Engine Berita Saham & Pasar Modal Indonesia (BM25)

Search engine tematik berbasis algoritma **BM25 (Best Match 25)** menggunakan
dataset berita **saham & pasar modal** Indonesia dari media: CNBC Indonesia, Okezone, Kumparan, CNN Indonesia, Tempo, dll.

Dataset difilter dari Indonesian News Dataset dengan keyword: `saham`, `bursa efek`, `IHSG`, `emiten`, `pasar modal`, `dividen`, `portofolio`, `IPO`, `right issue`, `stock split`.

---

## Struktur Proyek

```
search-engine-berita/
├── app.py            # Backend Flask + routing API
├── bm25.py           # Implementasi BM25 dari scratch
├── data_loader.py    # Loader & indexer dataset
├── requirements.txt  # Dependensi Python
├── dataset_link.txt  # Link Google Drive dataset
└── templates/
    └── index.html    # Tampilan UI
```

---

## Instalasi

### 1. Buat Virtual Environment

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 2. Install Dependensi

```bash
pip install -r requirements.txt
```

---

## Persiapan Dataset

1. Download dataset dari link di `dataset_link.txt`
2. Ekstrak file → salin `data.csv` ke folder project ini
3. Struktur kolom yang digunakan: `id`, `source`, `title`, `content`, `date`, `url`, `summary`, `image`

---

## Menjalankan Aplikasi

```bash
# Default: load 5000 artikel
python app.py

# Load lebih banyak artikel (opsional):
MAX_ROWS=10000 python app.py

# Gunakan path dataset berbeda:
DATASET_PATH=/path/to/data.csv python app.py
```

Buka browser: **http://localhost:5000**

---

## Cara Kerja BM25

BM25 adalah algoritma ranking berbasis probabilitas yang menghitung relevansi
dokumen terhadap query dengan mempertimbangkan:

1. **Term Frequency (TF)** — seberapa sering kata muncul di dokumen  
2. **Inverse Document Frequency (IDF)** — seberapa langka kata di seluruh korpus  
3. **Normalisasi Panjang Dokumen** — dokumen pendek dan panjang diperlakukan adil  

**Formula:**

```
Score(D,Q) = Σ IDF(qi) × [tf(qi,D) × (k1+1)] / [tf(qi,D) + k1×(1-b+b×|D|/avgdl)]
```

Parameter default: `k1=1.5`, `b=0.75`

---

## Fitur Aplikasi

- ✅ Pencarian full-text menggunakan BM25
- ✅ Skor relevansi ditampilkan dalam persen (%)
- ✅ Filter berdasarkan sumber media
- ✅ Preview artikel dengan thumbnail gambar
- ✅ Indeks di-cache untuk startup cepat
- ✅ Normalisasi skor 0–100% relatif terhadap hasil terbaik
