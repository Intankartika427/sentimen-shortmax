import os
import re

import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Lokasi model: folder lokal "model_sentimen" ATAU nama repo Hugging Face (mis. "user/sentimen-shortmax-indobert")
# Repo model di Hugging Face (Public).
HUB_REPO = "intan27/sentimen-shortmax-indobert"
# Urutan: variabel MODEL_PATH -> folder lokal "model_sentimen" (kalau ada) -> repo Hugging Face
MODEL_PATH = os.getenv("MODEL_PATH") or ("model_sentimen" if os.path.isdir("model_sentimen") else HUB_REPO)
MAX_LEN = 128

st.set_page_config(page_title="Analisis Sentimen ShortMax", page_icon="🎬", layout="centered")


def clean_text(t: str) -> str:
    """Harus sama persis dengan preprocessing saat training."""
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = t.encode("ascii", "ignore").decode("ascii")
    t = re.sub(r"(.)\1{3,}", r"\1\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model


def predict(text: str):
    tokenizer, model = load_model()
    inputs = tokenizer(clean_text(text), return_tensors="pt", truncation=True, max_length=MAX_LEN)
    with torch.no_grad():
        probs = F.softmax(model(**inputs).logits, dim=-1)[0]
    idx = int(probs.argmax())
    return model.config.id2label[idx], float(probs[idx]), {model.config.id2label[i]: float(p) for i, p in enumerate(probs)}


st.title("🎬 Analisis Sentimen Review ShortMax")
st.caption("Model: IndoBERT (fine-tuned) untuk review Google Play. Kelas: positif / negatif.")

teks = st.text_area("Masukkan teks ulasan", height=150,
                    placeholder="Contoh: aplikasinya bagus, filmnya seru banget")

if st.button("Prediksi", type="primary"):
    if not teks.strip() or not clean_text(teks):
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
    else:
        label, conf, semua = predict(teks)
        if label == "positif":
            st.success(f"Hasil prediksi: **POSITIF** 😊")
        else:
            st.error(f"Hasil prediksi: **NEGATIF** 😠")
        st.metric("Tingkat keyakinan", f"{conf:.1%}")
        st.progress(conf)
        with st.expander("Detail probabilitas"):
            for k, v in semua.items():
                st.write(f"{k}: {v:.1%}")
