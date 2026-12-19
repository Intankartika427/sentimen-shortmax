import io
import os
import re
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from wordcloud import WordCloud

# Pengaturan
# Repo model di Hugging Face (Public).
HUB_REPO = "intan27/sentimen-shortmax-indobert"
# Urutan: variabel MODEL_PATH -> folder lokal "model_sentimen" (kalau ada) -> repo Hugging Face
MODEL_PATH = os.getenv("MODEL_PATH") or ("model_sentimen" if os.path.isdir("model_sentimen") else HUB_REPO)

MAX_LEN = 128          # panjang maksimal token (sama dengan saat training)
BATCH_SIZE = 32        # jumlah ulasan yang diproses sekaligus
MAX_ROWS = 1000        # batas baris untuk batch (server gratis hanya CPU)
PREVIEW_ROWS = 100     # baris yang ditampilkan di tabel pratinjau

WARNA = {"positif": "#2e7d32", "negatif": "#c62828"}
CMAP = {"positif": "Greens", "negatif": "Reds"}
KOLOM_TEKS_UMUM = ["content", "text", "teks", "ulasan", "review", "komentar",
                   "comment", "isi", "kalimat"]

STOPWORDS = set("""
yang dan di ke dari ini itu nya untuk dengan pada adalah juga atau tapi tetapi karena sudah
belum ada tidak tak gak ngga nggak saya aku kita kami anda kamu dia mereka sangat banget bgt
lebih sama saja aja sih deh dong kok lah kan pun akan bisa dapat jadi kalau kalo jika agar
supaya oleh dalam bagi lagi masih mau hanya cuma udah udh yg dgn utk dr pd sy gk tdk jd bs
sdh blm krn tp trs terus sekali semua setiap seperti sebuah para bila saat ketika sedang
aplikasi apk app shortmax short max ya yaa buat bikin lalu tiap
""".split())


# Preprocessing (HARUS sama persis dengan saat training)
def clean_text(t) -> str:
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = t.encode("ascii", "ignore").decode("ascii")
    t = re.sub(r"(.)\1{3,}", r"\1\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


# Model
@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model


def get_labels(model):
    return [model.config.id2label[i] for i in range(model.config.num_labels)]


def urut_labels(labels):
    """Tampilkan 'positif' lebih dulu, lalu kelas lainnya."""
    return sorted(labels, key=lambda l: (l != "positif", l))


def predict_batch(texts, progress=None):
    """texts: list teks yang SUDAH dibersihkan. Mengembalikan (probabilitas [n x kelas], daftar label)."""
    import torch

    tokenizer, model = load_model()
    labels = get_labels(model)
    n = len(texts)
    hasil = []
    for i in range(0, n, BATCH_SIZE):
        chunk = texts[i:i + BATCH_SIZE]
        enc = tokenizer(chunk, return_tensors="pt", truncation=True,
                        max_length=MAX_LEN, padding=True)
        with torch.no_grad():
            logits = model(**enc).logits
        hasil.append(torch.softmax(logits, dim=-1).numpy())
        if progress:
            progress(min(i + BATCH_SIZE, n) / n)
    return np.vstack(hasil), labels


def jalankan_model(texts, progress=None):
    try:
        return predict_batch(texts, progress)
    except Exception as e:  # model tidak ditemukan, memori habis, dll.
        st.error(f"Gagal memuat atau menjalankan model: {e}")
        st.stop()


# Batch: baca file, validasi, susun hasil
def read_upload(uploaded) -> pd.DataFrame:
    nama = uploaded.name.lower()
    data = uploaded.getvalue()
    if not data:
        raise ValueError("File kosong. Silakan unggah file yang berisi data.")

    if nama.endswith(".csv"):
        df = None
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                teks = data.decode(enc)
            except UnicodeDecodeError:
                continue
            baris_judul = teks.splitlines()[0] if teks.strip() else ""
            sep = max(",;\t|", key=baris_judul.count)   # pemisah paling sering di baris judul
            if baris_judul.count(sep) == 0:
                sep = ","
            try:
                df = pd.read_csv(io.StringIO(teks), sep=sep)
            except Exception:
                raise ValueError("File CSV tidak dapat dibaca. Pastikan formatnya benar "
                                 "(pemisah koma atau titik koma).")
            break
        if df is None:
            raise ValueError("Encoding file tidak dikenali. Simpan ulang CSV dengan encoding UTF-8.")
    elif nama.endswith((".xlsx", ".xlsm")):
        try:
            df = pd.read_excel(io.BytesIO(data), engine="openpyxl")
        except Exception:
            raise ValueError("File Excel tidak dapat dibaca. Pastikan file tidak rusak "
                             "dan tidak diberi password.")
    else:
        raise ValueError("Format file tidak didukung. Gunakan file .csv atau .xlsx.")

    if df.shape[1] == 0 or df.dropna(how="all").empty:
        raise ValueError("File tidak berisi data.")
    df.columns = [str(c) for c in df.columns]
    return df


def guess_text_column(df):
    lower = {c.lower().strip(): c for c in df.columns}
    for kandidat in KOLOM_TEKS_UMUM:
        if kandidat in lower:
            return lower[kandidat]
    kolom_teks = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if kolom_teks:
        return max(kolom_teks, key=lambda c: df[c].fillna("").astype(str).str.len().mean())
    return df.columns[0]


def prepare_texts(df, col):
    if pd.api.types.is_numeric_dtype(df[col]):
        raise ValueError(f"Kolom '{col}' berisi angka, bukan teks. Pilih kolom ulasan yang benar.")
    cleaned = df[col].fillna("").astype(str).map(clean_text)
    valid = cleaned != ""
    n_kosong = int((~valid).sum())
    if not valid.any():
        raise ValueError(f"Kolom '{col}' tidak berisi teks yang dapat dianalisis "
                         "(kosong, atau hanya emoji/simbol).")
    df_valid = df[valid].reset_index(drop=True)
    cleaned = cleaned[valid].reset_index(drop=True)
    n_dipotong = 0
    if len(df_valid) > MAX_ROWS:
        n_dipotong = len(df_valid) - MAX_ROWS
        df_valid = df_valid.iloc[:MAX_ROWS].copy()
        cleaned = cleaned.iloc[:MAX_ROWS]
    return df_valid, cleaned.tolist(), n_kosong, n_dipotong


def build_result(df_valid, probs, labels):
    hasil = df_valid.copy()
    idx = probs.argmax(axis=1)
    hasil["prediksi_sentimen"] = [labels[i] for i in idx]
    hasil["keyakinan_persen"] = (probs.max(axis=1) * 100).round(2)
    for j, lab in enumerate(labels):
        hasil[f"prob_{lab}_persen"] = (probs[:, j] * 100).round(2)
    return hasil


def make_csv_bytes(df, sep):
    return df.to_csv(index=False, sep=sep).encode("utf-8-sig")


def make_excel_bytes(df):
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue()


# Visualisasi
def fig_pie(counts):
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    nonzero = counts[counts > 0]
    ax.pie(nonzero.values, labels=[l.capitalize() for l in nonzero.index],
           colors=[WARNA.get(l, "#607d8b") for l in nonzero.index],
           autopct="%1.1f%%", startangle=90, textprops={"fontsize": 10})
    ax.set_title("Proporsi sentimen")
    ax.axis("equal")
    return fig


def fig_bar(counts):
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    bars = ax.bar([l.capitalize() for l in counts.index], counts.values,
                  color=[WARNA.get(l, "#607d8b") for l in counts.index])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), str(int(v)),
                ha="center", va="bottom", fontsize=10)
    ax.set_title("Jumlah ulasan per sentimen")
    ax.set_ylabel("Jumlah")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def hitung_kata(texts):
    c = Counter()
    for t in texts:
        for w in re.findall(r"[a-z]+", t):
            if len(w) >= 3 and w not in STOPWORDS:
                c[w] += 1
    return c


def fig_wordcloud(texts, label):
    freq = hitung_kata(texts)
    if not freq:
        return None
    wc = WordCloud(width=600, height=360, background_color="white",
                   colormap=CMAP.get(label, "viridis"), max_words=80
                   ).generate_from_frequencies(freq)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"WordCloud ulasan {label}")
    return fig


def tampilkan_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def render_dashboard(hasil, cleaned, labels):
    urut = urut_labels(labels)
    counts = hasil["prediksi_sentimen"].value_counts().reindex(urut, fill_value=0)
    total = int(counts.sum())

    kolom = st.columns(len(urut) + 2)
    kolom[0].metric("Total ulasan", total)
    for k, lab in zip(kolom[1:-1], urut):
        k.metric(lab.capitalize(), f"{int(counts[lab])} ({counts[lab] / total:.1%})")
    kolom[-1].metric("Rata-rata keyakinan", f"{hasil['keyakinan_persen'].mean():.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        tampilkan_fig(fig_pie(counts))
    with c2:
        tampilkan_fig(fig_bar(counts))

    st.markdown("**WordCloud kata yang paling sering muncul**")
    prediksi = hasil["prediksi_sentimen"].tolist()
    kolom_wc = st.columns(len(urut))
    for k, lab in zip(kolom_wc, urut):
        with k:
            teks_kelas = [t for t, p in zip(cleaned, prediksi) if p == lab]
            fig = fig_wordcloud(teks_kelas, lab) if teks_kelas else None
            if fig is None:
                st.info(f"Tidak ada kata yang bisa ditampilkan untuk ulasan {lab}.")
            else:
                tampilkan_fig(fig)


# Tampilan
def tab_single():
    teks = st.text_area("Masukkan teks ulasan", height=150, key="teks_tunggal",
                        placeholder="Contoh: aplikasinya bagus, filmnya seru banget")
    if st.button("Prediksi", type="primary", key="btn_tunggal"):
        bersih = clean_text(teks)
        if not bersih:
            st.warning("Silakan masukkan teks ulasan terlebih dahulu "
                       "(teks tidak boleh kosong atau hanya berisi emoji/simbol).")
            return
        with st.spinner("Memprediksi..."):
            probs, labels = jalankan_model([bersih])
        p = probs[0]
        idx = int(p.argmax())
        label = labels[idx]

        if label == "positif":
            st.success("Hasil prediksi: **POSITIF** 😊")
        elif label == "negatif":
            st.error("Hasil prediksi: **NEGATIF** 😠")
        else:
            st.info(f"Hasil prediksi: **{label.upper()}**")
        st.metric("Tingkat keyakinan", f"{p[idx]:.1%}")

        st.markdown("**Probabilitas tiap kelas**")
        for lab in urut_labels(labels):
            pr = float(p[labels.index(lab)])
            st.write(f"{lab.capitalize()}: **{pr:.1%}**")
            st.progress(min(max(pr, 0.0), 1.0))


def tab_batch():
    st.write("Unggah file **CSV** atau **Excel (.xlsx)** berisi kumpulan ulasan untuk dianalisis sekaligus.")
    up = st.file_uploader("Pilih file", type=["csv", "xlsx"], key="uploader")
    if up is None:
        st.info("Belum ada file. Kolom teks biasanya bernama `content`, `ulasan`, atau `review`.")
        return

    try:
        df = read_upload(up)
    except ValueError as e:
        st.error(str(e))
        return

    st.caption(f"File terbaca: {len(df)} baris, {df.shape[1]} kolom.")
    daftar_kolom = list(df.columns)
    tebakan = guess_text_column(df)
    col = st.selectbox("Kolom yang berisi teks ulasan", daftar_kolom,
                       index=daftar_kolom.index(tebakan))
    with st.expander("Pratinjau data yang diunggah"):
        st.dataframe(df.head(10), width="stretch")

    kunci = (up.name, up.size, col)
    if st.button("Jalankan prediksi", type="primary", key="btn_batch"):
        try:
            df_valid, cleaned, n_kosong, n_potong = prepare_texts(df, col)
        except ValueError as e:
            st.session_state.pop("batch", None)
            st.error(str(e))
            return
        bar = st.progress(0.0, text="Memproses ulasan...")
        probs, labels = jalankan_model(
            cleaned, progress=lambda f: bar.progress(f, text=f"Memproses ulasan... {f:.0%}"))
        bar.empty()
        st.session_state["batch"] = {
            "kunci": kunci,
            "hasil": build_result(df_valid, probs, labels),
            "cleaned": cleaned,
            "labels": labels,
            "n_kosong": n_kosong,
            "n_potong": n_potong,
        }

    data = st.session_state.get("batch")
    if not data or data["kunci"] != kunci:
        return

    hasil = data["hasil"]
    if data["n_kosong"]:
        st.warning(f"{data['n_kosong']} baris dilewati karena teksnya kosong atau hanya berisi emoji/simbol.")
    if data["n_potong"]:
        st.warning(f"Hanya {MAX_ROWS} ulasan pertama yang diproses; {data['n_potong']} baris sisanya diabaikan.")

    st.subheader("Hasil prediksi")
    st.dataframe(hasil.head(PREVIEW_ROWS), width="stretch")
    if len(hasil) > PREVIEW_ROWS:
        st.caption(f"Menampilkan {PREVIEW_ROWS} dari {len(hasil)} baris. Unduh file untuk melihat semuanya.")

    pilihan = st.selectbox(
        "Pemisah kolom file CSV",
        ["Titik koma (;)  - langsung rapi di Excel Indonesia", "Koma (,)  - standar"])
    sep = ";" if pilihan.startswith("Titik koma") else ","
    d1, d2 = st.columns(2)
    d1.download_button("Download Hasil (CSV)", make_csv_bytes(hasil, sep),
                       file_name="hasil_sentimen.csv", mime="text/csv", key="dl_csv")
    d2.download_button("Download Hasil (Excel)", make_excel_bytes(hasil),
                       file_name="hasil_sentimen.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key="dl_xlsx")

    st.divider()
    st.subheader("Dashboard Visualisasi")
    render_dashboard(hasil, data["cleaned"], data["labels"])


def main():
    st.set_page_config(page_title="Analisis Sentimen ShortMax", page_icon="🎬", layout="wide")
    st.title("🎬 Analisis Sentimen Review ShortMax")
    st.caption("Model: IndoBERT (fine-tuned) untuk review Google Play. Kelas: positif / negatif.")
    tab1, tab2 = st.tabs(["Prediksi Teks Tunggal", "Prediksi Batch (CSV / Excel)"])
    with tab1:
        tab_single()
    with tab2:
        tab_batch()


if __name__ == "__main__":
    main()
