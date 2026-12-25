
import os
import re
import json
import torch
import streamlit as st
from huggingface_hub import snapshot_download

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# Lokasi folder model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

LOCAL_MODEL = os.path.join(BASE_DIR, "Model_Hybrid_NLP")

HF_REPO = "aura15/indobert-hybrid-surat"

if os.path.isfile(os.path.join(LOCAL_MODEL, "model.safetensors")):
    MODEL_PATH = LOCAL_MODEL

else:
    MODEL_PATH = snapshot_download(
        repo_id=HF_REPO,
        token=st.secrets["HF_TOKEN"],
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "vocab.txt"
        ]
    )

# Memuat model dan tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()

# Memuat kamus kata kunci
with open(
    os.path.join(MODEL_PATH, "keywords.json"),
    "r",
    encoding="utf-8"
) as file:
    kamus = json.load(file)

frasa_spesifik = kamus["frasa_spesifik"]
kata_umum = kamus["kata_umum"]
threshold = kamus["threshold"]

nama_kategori = {
    "SK": "Surat Keputusan",
    "SKet": "Surat Keterangan",
    "SPD": "Surat Pengajuan Dana",
    "SPM": "Surat Permohonan",
    "SPem": "Surat Peminjaman",
    "SPn": "Surat Pernyataan",
    "SU": "Surat Undangan",
    "UNKNOWN": "Tidak Teridentifikasi"
}


# Preprocessing teks
def preprocessing(teks):
    teks = teks.lower()
    teks = re.sub(r'https?://\S+|www\.\S+', '', teks)
    teks = re.sub(r'\S+@\S+', '', teks)
    teks = re.sub(r'[^a-z\s]', ' ', teks)
    teks = re.sub(r'\s+', ' ', teks)

    return teks.strip()


# Pencarian kata kunci
def cari_kata_kunci(teks, kamus):
    hasil = []

    for label, daftar_kata in kamus.items():
        for kata in daftar_kata:

            pola = r"\b" + re.escape(kata) + r"\b"
            cocok = re.search(pola, teks)

            if cocok:
                hasil.append({
                    "label": label,
                    "kata_kunci": kata,
                    "posisi": cocok.start(),
                    "panjang": len(kata)
                })

    return sorted(
        hasil,
        key=lambda x: (x["posisi"], -x["panjang"])
    )


# Klasifikasi Rule-Based
def rule_based(teks):

    teks = preprocessing(teks)

    hasil = cari_kata_kunci(teks, frasa_spesifik)

    if hasil:
        return hasil[0]["label"], hasil[0]["kata_kunci"]

    hasil = cari_kata_kunci(teks, kata_umum)

    if hasil:
        return hasil[0]["label"], hasil[0]["kata_kunci"]

    return "UNKNOWN", None


# Klasifikasi IndoBERT
def prediksi_indobert(teks):

    teks = preprocessing(teks)

    inputs = tokenizer(
        teks,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilitas = torch.softmax(outputs.logits, dim=1)

    confidence, prediksi = torch.max(
        probabilitas, dim=1
    )

    label = model.config.id2label[prediksi.item()]

    return label, confidence.item()


# Penggabungan kedua metode
def hybrid_nlp(teks):

    label, kata = rule_based(teks)

    if label != "UNKNOWN":
        return {
            "kode": label,
            "jenis": nama_kategori[label],
            "metode": "Rule-Based",
            "kata_kunci": kata,
            "confidence": None
        }

    label, confidence = prediksi_indobert(teks)

    if confidence < threshold:
        label = "UNKNOWN"

    return {
        "kode": label,
        "jenis": nama_kategori[label],
        "metode": "IndoBERT",
        "kata_kunci": None,
        "confidence": confidence
    }
