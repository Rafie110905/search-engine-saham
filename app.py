"""
app.py
======
Backend Flask untuk Search Engine Berita Indonesia menggunakan BM25.

Endpoint:
  GET  /              → Halaman utama (UI pencarian)
  GET  /search?q=...  → API pencarian, kembalikan JSON hasil
  GET  /health        → Health check
"""

import os
import time
from flask import Flask, render_template, request, jsonify
from data_loader import load_dataset, build_or_load_index

# ─────────────────────────────────────────
# Inisialisasi Flask
# ─────────────────────────────────────────
app = Flask(__name__)

# ─────────────────────────────────────────
# Muat dataset dan bangun indeks BM25
# saat aplikasi pertama kali dijalankan
# ─────────────────────────────────────────
print("=" * 55)
print("  Search Engine Berita Indonesia — BM25")
print("=" * 55)

df        = load_dataset()
BM25_INDEX, ARTICLES = build_or_load_index(df)

print(f"[app] Siap melayani {len(ARTICLES)} dokumen berita.")
print("=" * 55)


# ─────────────────────────────────────────
# Helper: normalisasi skor ke rentang [0, 1]
# ─────────────────────────────────────────
def normalize_scores(results: list[tuple[int, float]]) -> list[tuple[int, float]]:
    """
    Normalisasi skor BM25 ke rentang 0–1 menggunakan min-max normalization.
    Skor tertinggi akan menjadi 1.0, terendah mendekati 0.

    Ini memudahkan tampilan persentase kesamaan di UI.
    """
    if not results:
        return []
    max_score = results[0][1]  # hasil sudah diurutkan, index 0 = tertinggi
    if max_score == 0:
        return results
    return [(doc_id, score / max_score) for doc_id, score in results]


# ─────────────────────────────────────────
# Route: Halaman Utama
# ─────────────────────────────────────────
@app.route("/")
def index():
    """Sajikan halaman utama HTML."""
    total_docs = len(ARTICLES)
    sources = list(set(a.get("source", "") for a in ARTICLES))
    return render_template("index.html", total_docs=total_docs, sources=sources)


# ─────────────────────────────────────────
# Route: API Pencarian
# ─────────────────────────────────────────
@app.route("/search")
def search():
    """
    Endpoint pencarian BM25.

    Query params:
      q       : kata kunci pencarian (wajib)
      top_k   : jumlah hasil (default 10, maks 20)
      source  : filter sumber media (opsional)

    Proses:
    1. Validasi input query
    2. Jalankan BM25 search
    3. Normalisasi skor ke 0–1
    4. Filter berdasarkan sumber jika diminta
    5. Format hasil dan kembalikan JSON
    """
    query  = request.args.get("q", "").strip()
    top_k  = min(int(request.args.get("top_k", 10)), 20)
    source = request.args.get("source", "").strip().lower()

    # Validasi query
    if not query:
        return jsonify({"error": "Parameter 'q' tidak boleh kosong", "results": []}), 400

    if len(query) < 2:
        return jsonify({"error": "Query terlalu pendek (minimal 2 karakter)", "results": []}), 400

    # ── Jalankan BM25 ──────────────────────────────
    start_time = time.time()

    # Ambil lebih banyak kandidat jika ada filter sumber
    fetch_k = top_k * 5 if source else top_k
    raw_results = BM25_INDEX.search(query, top_k=fetch_k)

    # Normalisasi skor
    normalized = normalize_scores(raw_results)

    elapsed_ms = round((time.time() - start_time) * 1000, 2)

    # ── Susun hasil ────────────────────────────────
    output = []
    for doc_id, score in normalized:
        article = ARTICLES[doc_id]

        # Filter sumber jika diminta
        if source and article.get("source", "").lower() != source:
            continue

        # Potong content untuk preview (maks 300 karakter)
        content_preview = article.get("content", "")
        if len(content_preview) > 300:
            content_preview = content_preview[:300] + "..."

        # Gunakan summary jika tersedia, fallback ke content preview
        snippet = article.get("summary", "") or content_preview
        if len(snippet) > 250:
            snippet = snippet[:250] + "..."

        output.append({
            "doc_id"      : doc_id,
            "score"       : round(score * 100, 2),   # dalam persen
            "title"       : article.get("title", ""),
            "source"      : article.get("source", ""),
            "date"        : article.get("date_str", ""),
            "url"         : article.get("url", "#"),
            "snippet"     : snippet,
            "image"       : article.get("image", ""),
        })

        if len(output) >= top_k:
            break

    return jsonify({
        "query"      : query,
        "total"      : len(output),
        "elapsed_ms" : elapsed_ms,
        "results"    : output,
    })


# ─────────────────────────────────────────
# Route: Health Check
# ─────────────────────────────────────────
@app.route("/health")
def health():
    """Endpoint health check untuk memastikan server berjalan."""
    return jsonify({
        "status"    : "ok",
        "documents" : len(ARTICLES),
        "index_terms": len(BM25_INDEX.inverted_index),
    })


# ─────────────────────────────────────────
# Jalankan server
# ─────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
