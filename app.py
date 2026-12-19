import io
import os
import re
import threading
import time
from collections import Counter
from html import escape as esc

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

WARNA = {"positif": "#16a34a", "negatif": "#dc2626"}
CMAP = {"positif": "Greens", "negatif": "Reds"}

CONTOH = [
    ("😊 Contoh positif", "aplikasinya bagus banget, ceritanya seru dan tidak membosankan"),
    ("😠 Contoh negatif", "iklannya kebanyakan, sering error, bikin kesal banget"),
    ("🤔 Contoh campuran", "ceritanya bagus tapi iklannya terlalu banyak"),
]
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
@st.cache_resource
def get_state():
    """Wadah yang bertahan antar-rerun (variabel global biasa akan ter-reset tiap rerun)."""
    return {"lock": threading.Lock(), "flag": threading.Lock(),
            "model": None, "detik": None, "error": None, "thread": None}


def muat_model(state):
    """Memuat tokenizer + model sekali saja. Aman dipanggil dari beberapa thread."""
    with state["lock"]:
        if state["model"] is None:
            t0 = time.time()
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
            model.eval()
            state["model"] = (tokenizer, model)
            state["detik"] = time.time() - t0
            state["error"] = None
        return state["model"]


def _pemanasan(state):
    try:
        muat_model(state)
        predict_batch(["tes pemanasan"], state=state)   # inisialisasi internal torch
    except Exception as e:
        state["error"] = str(e)


def mulai_pemanasan():
    """Mulai memuat model di latar belakang begitu halaman dibuka (sekali per proses)."""
    state = get_state()
    with state["flag"]:
        if state["thread"] is None:
            state["thread"] = threading.Thread(target=_pemanasan, args=(state,), daemon=True)
            state["thread"].start()


def get_labels(model):
    return [model.config.id2label[i] for i in range(model.config.num_labels)]


def urut_labels(labels):
    """Tampilkan 'positif' lebih dulu, lalu kelas lainnya."""
    return sorted(labels, key=lambda l: (l != "positif", l))


def predict_batch(texts, progress=None, state=None):
    """texts: list teks yang SUDAH dibersihkan. Mengembalikan (probabilitas [n x kelas], daftar label)."""
    import torch

    tokenizer, model = muat_model(state or get_state())
    labels = get_labels(model)
    n = len(texts)
    # urutkan menurut panjang teks agar padding per batch minimal (lebih cepat), lalu kembalikan urutannya
    urutan = np.argsort([len(t) for t in texts], kind="stable")
    potongan = []
    for i in range(0, n, BATCH_SIZE):
        idx = urutan[i:i + BATCH_SIZE]
        enc = tokenizer([texts[j] for j in idx], return_tensors="pt", truncation=True,
                        max_length=MAX_LEN, padding=True)
        with torch.inference_mode():
            logits = model(**enc).logits
        potongan.append(torch.softmax(logits, dim=-1).numpy())
        if progress:
            progress(min(i + BATCH_SIZE, n) / n)
    terurut = np.vstack(potongan)
    probs = np.empty_like(terurut)
    probs[urutan] = terurut
    return probs, labels


def jalankan_model(texts, progress=None):
    try:
        return predict_batch(texts, progress)
    except Exception as e:  # model tidak ditemukan, memori habis, dll.
        st.error(f"Gagal memuat atau menjalankan model: {e}")
        st.stop()


@st.cache_data(show_spinner=False, max_entries=256)
def prediksi_tunggal(bersih):
    """Teks yang sama tidak dihitung ulang (demo berulang jadi instan)."""
    probs, labels = predict_batch([bersih])
    return probs[0].tolist(), labels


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


# Gaya tampilan (CSS)
CSS = """
<style>
.block-container {padding-top: 1.4rem; max-width: 1200px;}
#MainMenu, footer {visibility: hidden;}
.hero {background: linear-gradient(135deg,#4f46e5 0%,#7c3aed 55%,#db2777 100%); color:#fff;
  padding:28px 32px; border-radius:20px; margin-bottom:18px; box-shadow:0 10px 30px rgba(79,70,229,.28);}
.hero-title {font-size:2rem; font-weight:800; line-height:1.2; margin-bottom:6px; color:#fff;}
.hero-sub {font-size:1.02rem; margin-bottom:14px; color:rgba(255,255,255,.92);}
.badge {display:inline-block; background:rgba(255,255,255,.18); border:1px solid rgba(255,255,255,.38);
  color:#fff; padding:4px 12px; border-radius:999px; font-size:.8rem; margin:0 6px 4px 0;}
.result {border-radius:18px; padding:22px 24px; color:#fff; margin:6px 0 10px; box-shadow:0 8px 22px rgba(0,0,0,.14);}
.result.pos {background:linear-gradient(135deg,#16a34a,#22c55e);}
.result.neg {background:linear-gradient(135deg,#dc2626,#f97316);}
.result.net {background:linear-gradient(135deg,#475569,#64748b);}
.result .lab {font-size:.8rem; opacity:.92; letter-spacing:.1em; text-transform:uppercase;}
.result .val {font-size:2.3rem; font-weight:800; line-height:1.15; margin:2px 0;}
.result .conf {font-size:1.02rem; opacity:.97;}
.prob-row {margin:8px 0 16px;}
.prob-head {display:flex; justify-content:space-between; font-weight:700; margin-bottom:5px;}
.prob-track {background:rgba(128,128,128,.25); height:16px; border-radius:999px; overflow:hidden;}
.prob-fill {height:100%; border-radius:999px;}
.kpi {background:rgba(128,128,128,.09); border:1px solid rgba(128,128,128,.22); border-radius:14px; padding:14px 16px;}
.kpi .t {font-size:.82rem; opacity:.75;}
.kpi .v {font-size:1.75rem; font-weight:800; line-height:1.25;}
.kpi .s {font-size:.82rem; opacity:.72;}
.stTabs [data-baseweb="tab"] {font-size:1.02rem; font-weight:600; padding:10px 18px;}
button[data-testid="stBaseButton-primary"], .stButton > button[kind="primary"] {
  background:linear-gradient(135deg,#4f46e5,#7c3aed); border:none; color:#fff; font-weight:700;
  border-radius:12px; padding:.55rem 1.4rem;}
button[data-testid="stBaseButton-primary"]:hover {filter:brightness(1.08);}
.stButton > button, .stDownloadButton > button {border-radius:12px;}
</style>
"""


def warna(label):
    return WARNA.get(label, "#64748b")


def kpi(judul, nilai, sub, aksen):
    return (f'<div class="kpi" style="border-left:6px solid {aksen}"><div class="t">{esc(judul)}</div>'
            f'<div class="v">{esc(nilai)}</div><div class="s">{esc(sub)}</div></div>')


def prob_bar(label, p):
    lebar = f"{min(max(p, 0.0), 1.0) * 100:.1f}%"
    return (f'<div class="prob-row"><div class="prob-head"><span>{esc(label.capitalize())}</span>'
            f'<span>{p:.1%}</span></div><div class="prob-track">'
            f'<div class="prob-fill" style="width:{lebar};background:{warna(label)}"></div></div></div>')


def hasil_card(label, conf):
    kelas, ikon = {"positif": ("pos", "😊"), "negatif": ("neg", "😠")}.get(label, ("net", "🙂"))
    return (f'<div class="result {kelas}"><div class="lab">Hasil prediksi</div>'
            f'<div class="val">{ikon} {esc(label.upper())}</div>'
            f'<div class="conf">Tingkat keyakinan model: <b>{conf:.1%}</b></div></div>')


# Visualisasi
def fig_pie(counts):
    fig, ax = plt.subplots(figsize=(4.6, 3.8), facecolor="white")
    nonzero = counts[counts > 0]
    wedges, _, _ = ax.pie(
        nonzero.values, colors=[warna(l) for l in nonzero.index], autopct="%1.1f%%",
        startangle=90, pctdistance=0.78,
        wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
        textprops={"fontsize": 10, "color": "white", "fontweight": "bold"})
    ax.text(0, 0, f"{int(counts.sum())}\nulasan", ha="center", va="center",
            fontsize=13, fontweight="bold", color="#334155")
    ax.legend(wedges, [l.capitalize() for l in nonzero.index], loc="lower center",
              bbox_to_anchor=(0.5, -0.08), ncol=len(nonzero), frameon=False)
    ax.set_title("Proporsi sentimen", fontsize=12, fontweight="bold", color="#334155")
    ax.axis("equal")
    fig.tight_layout()
    return fig


def fig_bar(counts):
    fig, ax = plt.subplots(figsize=(4.6, 3.8), facecolor="white")
    bars = ax.bar([l.capitalize() for l in counts.index], counts.values,
                  color=[warna(l) for l in counts.index], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), str(int(v)),
                ha="center", va="bottom", fontsize=11, fontweight="bold", color="#334155")
    ax.set_title("Jumlah ulasan per sentimen", fontsize=12, fontweight="bold", color="#334155")
    ax.set_ylabel("Jumlah ulasan", color="#475569")
    ax.set_ylim(0, max(float(counts.max()) * 1.18, 1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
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
    fig, ax = plt.subplots(figsize=(5, 3.2), facecolor="white")
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"Ulasan {label}", fontsize=12, fontweight="bold", color="#334155")
    fig.tight_layout()
    return fig


def tampilkan_fig(fig):
    st.pyplot(fig)
    plt.close(fig)


def fig_ke_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def buat_gambar_dashboard(hasil, cleaned, labels):
    """Pie, bar, dan WordCloud dibuat SEKALI lalu disimpan sebagai PNG (halaman tidak perlu menggambar ulang)."""
    urut = urut_labels(labels)
    counts = hasil["prediksi_sentimen"].value_counts().reindex(urut, fill_value=0)
    prediksi = hasil["prediksi_sentimen"].tolist()
    wc = {}
    for lab in urut:
        teks_kelas = [t for t, p in zip(cleaned, prediksi) if p == lab]
        fig = fig_wordcloud(teks_kelas, lab) if teks_kelas else None
        wc[lab] = fig_ke_png(fig) if fig is not None else None
    return {"pie": fig_ke_png(fig_pie(counts)), "bar": fig_ke_png(fig_bar(counts)), "wc": wc}


def render_dashboard(hasil, cleaned, labels, gambar=None):
    gambar = gambar or buat_gambar_dashboard(hasil, cleaned, labels)
    urut = urut_labels(labels)
    counts = hasil["prediksi_sentimen"].value_counts().reindex(urut, fill_value=0)
    total = int(counts.sum())

    kartu = [kpi("Total ulasan", f"{total}", "berhasil dianalisis", "#4f46e5")]
    for lab in urut:
        kartu.append(kpi(lab.capitalize(), f"{int(counts[lab])}",
                         f"{counts[lab] / total:.1%} dari total", warna(lab)))
    kartu.append(kpi("Rata-rata keyakinan", f"{hasil['keyakinan_persen'].mean():.1f}%",
                     "dari semua prediksi", "#f59e0b"))
    for kolom, html_kartu in zip(st.columns(len(kartu)), kartu):
        kolom.markdown(html_kartu, unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.image(gambar["pie"], width="stretch")
    with c2, st.container(border=True):
        st.image(gambar["bar"], width="stretch")

    st.markdown("#### ☁️ WordCloud kata yang paling sering muncul")
    for kolom, lab in zip(st.columns(len(urut)), urut):
        with kolom, st.container(border=True):
            if gambar["wc"].get(lab) is None:
                st.info(f"Tidak ada kata yang bisa ditampilkan untuk ulasan {lab}.")
            else:
                st.image(gambar["wc"][lab], width="stretch")


# Tampilan
def tampilkan_header():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><div class="hero-title">🎬 Analisis Sentimen Review ShortMax</div>'
        '<div class="hero-sub">Deteksi sentimen positif atau negatif pada ulasan aplikasi Google Play, '
        'ditenagai model Transformer IndoBERT.</div>'
        '<span class="badge">🤖 IndoBERT</span><span class="badge">📱 Google Play</span>'
        '<span class="badge">⚡ Prediksi tunggal &amp; batch</span>'
        '<span class="badge">📊 Dashboard otomatis</span></div>',
        unsafe_allow_html=True)


@st.fragment(run_every=3)
def status_model():
    state = get_state()
    if state["model"] is not None:
        st.success(f"✅ Model siap (dimuat dalam {state['detik']:.0f} detik)")
    elif state["error"]:
        st.error("Model gagal dimuat. Klik Prediksi untuk melihat detail error.")
    else:
        st.warning("⏳ Model sedang disiapkan di latar belakang. Anda bisa mulai mengetik; "
                   "prediksi berjalan begitu model siap.")


def tampilkan_sidebar():
    with st.sidebar:
        st.markdown("### ℹ️ Tentang aplikasi")
        st.write("Aplikasi ini mengklasifikasikan ulasan berbahasa Indonesia menjadi **positif** atau "
                 "**negatif**, lengkap dengan tingkat keyakinan model.")
        st.markdown("**Model:** IndoBERT (`indobert-base-p1`) hasil fine-tuning.")
        st.markdown("**Data latih:** review ShortMax di Google Play. Bintang 1 dianggap negatif, "
                    "bintang 5 positif, dengan jumlah kedua kelas diseimbangkan.")
        st.divider()
        st.markdown("### 🧭 Cara pakai")
        st.markdown("1. **Teks tunggal:** ketik atau tempel satu ulasan, lalu klik *Prediksi*.\n"
                    "2. **Batch:** unggah file CSV atau Excel, pilih kolom teks, lalu klik *Jalankan prediksi*.\n"
                    "3. Lihat dashboard, lalu unduh hasilnya.")
        st.divider()
        st.markdown("### ⚙️ Status model")
        status_model()
        st.caption("Proyek analisis sentimen · IndoBERT + Streamlit")


def isi_contoh(teks):
    st.session_state["teks_tunggal"] = teks


def tab_single():
    st.markdown("#### ✍️ Tulis atau tempel ulasan")
    teks = st.text_area("Teks ulasan", height=140, key="teks_tunggal", label_visibility="collapsed",
                        placeholder="Contoh: aplikasinya bagus, filmnya seru banget")
    for i, (kolom, (nama, isi)) in enumerate(zip(st.columns(len(CONTOH)), CONTOH)):
        kolom.button(nama, on_click=isi_contoh, args=(isi,), key=f"contoh_{i}", width="stretch")

    if st.button("🔍 Prediksi sentimen", type="primary", key="btn_tunggal"):
        bersih = clean_text(teks)
        if not bersih:
            st.warning("Silakan masukkan teks ulasan terlebih dahulu "
                       "(teks tidak boleh kosong atau hanya berisi emoji/simbol).")
            return
        t0 = time.time()
        siap = get_state()["model"] is not None
        with st.spinner("Memprediksi..." if siap else "Menyiapkan model, mohon tunggu sebentar..."):
            try:
                p, labels = prediksi_tunggal(bersih)
            except Exception as e:
                st.error(f"Gagal memuat atau menjalankan model: {e}")
                st.stop()
        detik = time.time() - t0
        p = np.asarray(p)
        idx = int(p.argmax())

        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.markdown(hasil_card(labels[idx], float(p[idx])), unsafe_allow_html=True)
            st.caption(f"⏱ Waktu proses: {detik:.2f} detik")
        with c2:
            st.markdown("**Probabilitas tiap kelas**")
            for lab in urut_labels(labels):
                st.markdown(prob_bar(lab, float(p[labels.index(lab)])), unsafe_allow_html=True)
        with st.expander("Lihat teks setelah preprocessing"):
            st.text(bersih)


def tab_batch():
    st.markdown("#### 📁 Analisis banyak ulasan sekaligus")
    with st.container(border=True):
        st.markdown("**1. Unggah file** CSV atau Excel (.xlsx) berisi kumpulan ulasan")
        up = st.file_uploader("Pilih file", type=["csv", "xlsx"], key="uploader",
                              label_visibility="collapsed")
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
        st.markdown("**2. Pilih kolom** yang berisi teks ulasan")
        col = st.selectbox("Kolom teks", daftar_kolom, index=daftar_kolom.index(tebakan),
                           label_visibility="collapsed")
        with st.expander("Pratinjau data yang diunggah"):
            st.dataframe(df.head(10), width="stretch")

        kunci = (up.name, up.size, col)
        st.markdown("**3. Jalankan** prediksi")
        jalan = st.button("🚀 Jalankan prediksi", type="primary", key="btn_batch")

    if jalan:
        try:
            df_valid, cleaned, n_kosong, n_potong = prepare_texts(df, col)
        except ValueError as e:
            st.session_state.pop("batch", None)
            st.error(str(e))
            return
        t0 = time.time()
        bar = st.progress(0.0, text="Memproses ulasan...")
        probs, labels = jalankan_model(
            cleaned, progress=lambda f: bar.progress(f, text=f"Memproses ulasan... {f:.0%}"))
        bar.progress(1.0, text="Menyusun hasil dan dashboard...")
        hasil_baru = build_result(df_valid, probs, labels)
        detik = time.time() - t0
        st.session_state["batch"] = {
            "kunci": kunci,
            "hasil": hasil_baru,
            "cleaned": cleaned,
            "labels": labels,
            "n_kosong": n_kosong,
            "n_potong": n_potong,
            "detik": detik,
            "gambar": buat_gambar_dashboard(hasil_baru, cleaned, labels),
            "xlsx": make_excel_bytes(hasil_baru),
        }
        bar.empty()

    data = st.session_state.get("batch")
    if not data or data["kunci"] != kunci:
        return

    hasil = data["hasil"]
    if data["n_kosong"]:
        st.warning(f"{data['n_kosong']} baris dilewati karena teksnya kosong atau hanya berisi emoji/simbol.")
    if data["n_potong"]:
        st.warning(f"Hanya {MAX_ROWS} ulasan pertama yang diproses; {data['n_potong']} baris sisanya diabaikan.")

    st.markdown("### 📄 Hasil Prediksi")
    st.caption(f"⏱ {len(hasil)} ulasan dianalisis dalam {data['detik']:.1f} detik")
    st.dataframe(hasil.head(PREVIEW_ROWS), width="stretch")
    if len(hasil) > PREVIEW_ROWS:
        st.caption(f"Menampilkan {PREVIEW_ROWS} dari {len(hasil)} baris. Unduh file untuk melihat semuanya.")

    pilihan = st.selectbox(
        "Pemisah kolom file CSV",
        ["Titik koma (;)  - langsung rapi di Excel Indonesia", "Koma (,)  - standar"])
    sep = ";" if pilihan.startswith("Titik koma") else ","
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download Hasil (CSV)", make_csv_bytes(hasil, sep),
                       file_name="hasil_sentimen.csv", mime="text/csv", key="dl_csv", width="stretch",
                       on_click="ignore")
    d2.download_button("⬇️ Download Hasil (Excel)", data["xlsx"],
                       file_name="hasil_sentimen.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key="dl_xlsx", width="stretch", on_click="ignore")

    st.divider()
    st.markdown("### 📊 Dashboard Visualisasi")
    render_dashboard(hasil, data["cleaned"], data["labels"], data["gambar"])


def main():
    st.set_page_config(page_title="Analisis Sentimen ShortMax", page_icon="🎬", layout="wide")
    mulai_pemanasan()
    tampilkan_header()
    tampilkan_sidebar()
    tab1, tab2 = st.tabs(["✍️ Prediksi Teks Tunggal", "📁 Prediksi Batch (CSV / Excel)"])
    with tab1:
        tab_single()
    with tab2:
        tab_batch()


if __name__ == "__main__":
    main()
