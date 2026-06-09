"""
bm25.py
=======
Implementasi algoritma BM25 (Best Match 25) dari scratch
untuk pencarian teks berbahasa Indonesia.

BM25 adalah algoritma ranking probabilistik yang merupakan
penyempurnaan dari TF-IDF dengan mempertimbangkan:
  - k1 : parameter saturasi frekuensi term (default 1.5)
  - b  : parameter normalisasi panjang dokumen (default 0.75)
"""

import math
import re
import string
from collections import defaultdict


# ─────────────────────────────────────────
# Stopwords bahasa Indonesia (daftar minimal)
# ─────────────────────────────────────────
STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk",
    "pada", "adalah", "dalam", "tidak", "juga", "sebagai", "oleh", "atau",
    "ada", "telah", "akan", "sudah", "saat", "serta", "para", "lebih",
    "karena", "agar", "maka", "namun", "bahwa", "sehingga", "tersebut",
    "bisa", "harus", "kami", "kita", "mereka", "ia", "dia", "nya",
    "atas", "bawah", "lain", "hal", "pun", "pula", "hingga", "antara",
    "setelah", "sebelum", "ketika", "melalui", "selain", "masih", "hanya",
    "seperti", "tentang", "terhadap", "secara", "saja", "sangat",
    "apabila", "jika", "meski", "walau", "sedangkan", "demikian",
    "adapun", "yakni", "yaitu", "beberapa", "setiap", "semua", "seluruh",
    "tersebut", "begitu", "kemudian", "lalu", "kembali", "sejak",
    "antara", "menurut", "menjadi", "dapat", "tapi", "tetapi",
}


def tokenize(text: str) -> list[str]:
    """
    Tokenisasi teks: lowercase → hapus tanda baca → split → filter stopwords.
    Kembalikan list token yang sudah dibersihkan.
    """
    if not text or not isinstance(text, str):
        return []
    # Lowercase
    text = text.lower()
    # Hapus karakter non-alfanumerik kecuali spasi
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    # Split dan filter: panjang minimal 2 karakter, bukan stopword
    tokens = [
        t for t in text.split()
        if len(t) >= 2 and t not in STOPWORDS_ID
    ]
    return tokens


class BM25:
    """
    Kelas BM25 untuk mengindeks dan mencari dokumen.

    Parameter
    ---------
    k1 : float
        Mengontrol saturasi frekuensi term. Nilai tinggi = lebih
        sensitif terhadap frekuensi kata. (default: 1.5)
    b : float
        Normalisasi panjang dokumen. b=0 = tidak dinormalisasi,
        b=1 = normalisasi penuh. (default: 0.75)
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

        # Struktur data indeks
        self.corpus_size = 0           # Jumlah total dokumen
        self.avg_dl = 0.0              # Rata-rata panjang dokumen
        self.doc_lengths = []          # Panjang tiap dokumen
        self.inverted_index = defaultdict(dict)  # {term: {doc_id: tf}}
        self.doc_freqs = defaultdict(int)        # {term: jumlah dokumen}
        self.idf_cache = {}            # Cache nilai IDF tiap term

    def fit(self, corpus: list[str]) -> None:
        """
        Bangun indeks BM25 dari corpus (list of text strings).

        Proses:
        1. Tokenisasi setiap dokumen
        2. Hitung term frequency (TF) per dokumen
        3. Hitung document frequency (DF) per term
        4. Hitung IDF menggunakan formula BM25
        5. Simpan panjang dokumen untuk normalisasi
        """
        self.corpus_size = len(corpus)
        total_dl = 0

        for doc_id, doc_text in enumerate(corpus):
            tokens = tokenize(doc_text)
            dl = len(tokens)
            self.doc_lengths.append(dl)
            total_dl += dl

            # Hitung TF per dokumen
            tf_counter = defaultdict(int)
            for token in tokens:
                tf_counter[token] += 1

            # Simpan ke inverted index
            for term, tf in tf_counter.items():
                self.inverted_index[term][doc_id] = tf
                self.doc_freqs[term] += 1

        # Rata-rata panjang dokumen
        self.avg_dl = total_dl / self.corpus_size if self.corpus_size > 0 else 1.0

        # Precompute IDF untuk semua term yang diketahui
        # Formula IDF BM25:
        # IDF(t) = log( (N - df_t + 0.5) / (df_t + 0.5) + 1 )
        for term, df in self.doc_freqs.items():
            N = self.corpus_size
            self.idf_cache[term] = math.log(
                (N - df + 0.5) / (df + 0.5) + 1
            )

    def _score(self, query_terms: list[str], doc_id: int) -> float:
        """
        Hitung skor BM25 satu dokumen terhadap query.

        Formula BM25:
        Score(D,Q) = Σ IDF(qi) × [tf(qi,D) × (k1+1)] / [tf(qi,D) + k1×(1-b+b×|D|/avgdl)]
        """
        score = 0.0
        dl = self.doc_lengths[doc_id]
        # Normalisasi panjang dokumen
        norm = 1 - self.b + self.b * (dl / self.avg_dl)

        for term in query_terms:
            if term not in self.inverted_index:
                continue
            if doc_id not in self.inverted_index[term]:
                continue

            tf = self.inverted_index[term][doc_id]
            idf = self.idf_cache.get(term, 0.0)

            # Formula BM25 untuk satu term
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * norm
            score += idf * (numerator / denominator)

        return score

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """
        Cari dokumen relevan berdasarkan query.

        Langkah:
        1. Tokenisasi query
        2. Kumpulkan kandidat dokumen dari inverted index
        3. Hitung skor BM25 untuk setiap kandidat
        4. Urutkan berdasarkan skor tertinggi
        5. Kembalikan top-k hasil

        Mengembalikan: list of (doc_id, score) diurutkan descending
        """
        query_terms = tokenize(query)
        if not query_terms:
            return []

        # Kumpulkan semua doc_id yang mengandung setidaknya satu term query
        candidate_docs = set()
        for term in query_terms:
            if term in self.inverted_index:
                candidate_docs.update(self.inverted_index[term].keys())

        if not candidate_docs:
            return []

        # Hitung skor untuk setiap kandidat
        scored = []
        for doc_id in candidate_docs:
            score = self._score(query_terms, doc_id)
            if score > 0:
                scored.append((doc_id, score))

        # Urutkan descending berdasarkan skor
        scored.sort(key=lambda x: x[1], reverse=True)

        return scored[:top_k]
