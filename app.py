
import streamlit as st

from pypdf import PdfReader
from docx import Document


st.set_page_config(
    page_title="Identifikasi Jenis Surat",
    layout="centered"
)

st.markdown("""
<style>

    .stApp {
    background-color: #FFFFFF;
    }

    [data-testid="stHeader"] {
        background-color: #FFFFFF;
    }

    h1, h2, h3 {
        color: #9D174D !important;
    }

    .stButton > button {
        background-color: #DB2777 !important;
        color: white !important;
        border: none;
        border-radius: 12px;
        padding: 12px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #BE185D !important;
        color: white !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background-color: #FCE7F3;
        border: 2px dashed #F9A8D4;
        border-radius: 16px;
        padding: 25px;
    }

    [data-testid="stMetric"] {
        background-color: #FCE7F3;
        border: 1px solid #F9A8D4;
        padding: 20px;
        border-radius: 16px;
    }

    [data-testid="stAlert"] {
        background-color: #FCE7F3;
        border: 1px solid #F9A8D4;
        border-radius: 12px;
    }

    [data-testid="stExpander"] {
        background-color: #FFF5F9;
        border-radius: 12px;
    }

    .surat-card {
        background-color: #FCE7F3;
        border: 1px solid #F9A8D4;
        border-radius: 15px;
        padding: 18px;
        margin-bottom: 12px;
        min-height: 105px;
        transition: all 0.2s ease;
    }

    .surat-card:hover {
        background-color: #FBCFE8;
        transform: translateY(-3px);
        box-shadow: 0 4px 12px #F9A8D455;
    }

    .surat-kode {
        color: #DB2777;
        font-size: 13px;
        font-weight: bold;
    }

    .surat-nama {
        color: #9D174D;
        font-size: 16px;
        font-weight: 600;
        margin-top: 5px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_classifier():
    from classifier import hybrid_nlp, preprocessing
    return hybrid_nlp, preprocessing


# Fungsi membaca PDF
def baca_pdf(file):
    reader = PdfReader(file)

    teks = ""

    for halaman in reader.pages:
        teks += (halaman.extract_text() or "") + "\n"

    return teks


# Fungsi membaca DOCX
def baca_docx(file):
    dokumen = Document(file)

    return "\n".join(
        paragraf.text
        for paragraf in dokumen.paragraphs
    )


# Tampilan utama
st.title("Identifikasi Jenis Surat")

st.caption(
    "Sistem Klasifikasi Surat Himpunan Mahasiswa "
    "Menggunakan IndoBERT dan Rule-Based Classification"
)

st.write(
    "Unggah dokumen surat untuk mengetahui "
    "jenis surat secara otomatis."
)

st.divider()


st.subheader("Jenis Surat yang Didukung")

st.write(
    "Sistem ini dirancang untuk mengidentifikasi "
    "7 jenis surat himpunan mahasiswa."
)

daftar_surat = {
    "SK": "Surat Keputusan",
    "SKet": "Surat Keterangan",
    "SPD": "Surat Pengajuan Dana",
    "SPM": "Surat Permohonan",
    "SPem": "Surat Peminjaman",
    "SPn": "Surat Pernyataan",
    "SU": "Surat Undangan"
}

cols = st.columns(2)

for i, (kode, nama) in enumerate(daftar_surat.items()):

    with cols[i % 2]:

        st.markdown(f"""
        <div class="surat-card">
            <div class="surat-kode">{kode}</div>
            <div class="surat-nama">{nama}</div>
        </div>
        """, unsafe_allow_html=True)

st.caption(
    "Dokumen di luar kategori tersebut mungkin "
    "tidak dapat diidentifikasi dengan tepat."
)

st.divider()

st.subheader("Unggah Dokumen Surat")


uploaded_file = st.file_uploader(
    "Unggah dokumen surat",
    type=["pdf", "docx"]
)

if uploaded_file is not None:

    st.write("Nama file:", uploaded_file.name)

    try:
        if uploaded_file.name.lower().endswith(".pdf"):
            teks = baca_pdf(uploaded_file)
        else:
            teks = baca_docx(uploaded_file)

    except Exception:
        st.error("Dokumen gagal dibaca.")
        st.stop()

    if not teks.strip():

        st.warning(
            "Tidak ditemukan teks pada dokumen."
        )

    else:

        with st.expander("Lihat isi dokumen"):
            st.text_area(
                "Hasil ekstraksi teks",
                value=teks,
                height=250,
                disabled=True
            )

        if st.button(
            "Identifikasi Surat",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Mengidentifikasi surat..."):
                hybrid_nlp, preprocessing = load_classifier()

                if not preprocessing(teks):
                    st.warning("Tidak ditemukan teks yang dapat diproses.")
                    st.stop()

                hasil = hybrid_nlp(teks)

            st.divider()

            st.subheader("Hasil Identifikasi")

            if hasil["kode"] == "UNKNOWN":

                st.warning(
                    "Jenis surat tidak dapat diidentifikasi."
                )

            else:

                st.success(hasil["jenis"])

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Kode Surat",
                    hasil["kode"]
                )

            with col2:
                st.metric(
                    "Metode",
                    hasil["metode"]
                )

            if hasil["kata_kunci"] is not None:

                st.write(
                    "**Kata kunci terdeteksi:**",
                    hasil["kata_kunci"]
                )

                st.info(
                    "Identifikasi dilakukan berdasarkan "
                    "kata kunci yang ditemukan dalam surat."
                )

            if hasil["confidence"] is not None:

                st.write(
                    f"**Confidence:** "
                    f"{hasil['confidence']:.2%}"
                )

                st.progress(
                    float(hasil["confidence"])
                )

                st.caption(
                    "Prediksi dilakukan menggunakan IndoBERT "
                    "karena tidak ditemukan kata kunci."
                )

st.divider()

st.caption(
    "Hybrid NLP | IndoBERT dan Rule-Based Classification"
)
