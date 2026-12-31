"""
Web demo deteksi polip (U-Net) pada foto endoskopi, dataset Kvasir-SEG.
Cara menjalankan: streamlit run app.py
Butuh: model_polip.onnx.bagian0 sampai 2 (dari model_polip.keras hasil Colab), info_model.json, contoh/, hasil/.
"""
import base64
import io
import json
import os


import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageOps

# ===================== IDENTITAS (ubah di sini) =====================
NAMA = "Taufiqur Rohman S"
MATA_KULIAH = "Komputasi Biomedik"
KAMPUS = "Teknik Informatika · Universitas Yudharta Pasuruan"
LOGO = "logo.png"

UKURAN = 128
TEAL, TEAL_TUA, ABU, JINGGA = "#0E7C86", "#095C63", "#5B6B73", "#E8735A"
H = 400
LANGKAH = ["Foto masuk", "Resize", "Normalisasi", "Masuk U-Net", "Peta keyakinan", "Mask prediksi", "Hasil prediksi", "Cek mask asli"]

st.set_page_config(page_title="Deteksi Polip", page_icon="🩺", layout="wide", initial_sidebar_state="collapsed")

# ===================== GAYA =====================
st.markdown(f"""
<style>
/* sembunyikan sidebar, header, dan tombol Deploy bawaan Streamlit */
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"],
header[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer {{ display: none !important; }}
.block-container {{ padding: 0.6rem 2.2rem 0.4rem 2.2rem !important; max-width: 100% !important; }}
div[data-testid="stVerticalBlock"] {{ gap: 0.55rem; }}
[data-testid="stMarkdownContainer"] {{ margin-bottom: 0 !important; }}
[data-testid="stMarkdownContainer"] p {{ margin-bottom: 0.3rem; }}

.topbar {{ display: flex; align-items: center; justify-content: space-between; gap: 18px;
  background: linear-gradient(120deg, {TEAL} 0%, #12A3A3 100%); border-radius: 14px; padding: 8px 18px;
  box-shadow: 0 4px 14px rgba(14,124,134,.15); }}
.topbar .logo {{ background: white; border-radius: 10px; padding: 4px 10px; display: flex; align-items: center; }}
.topbar .logo img {{ height: 38px; }}
.topbar .judul {{ flex: 1; color: white; }}
.topbar .judul b {{ font-size: 1.25rem; display: block; line-height: 1.2; }}
.topbar .judul span {{ font-size: .8rem; color: #DDF4F4; }}
.topbar .id {{ text-align: right; color: white; font-size: .78rem; line-height: 1.35; }}
.topbar .id b {{ font-size: .92rem; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; padding: 6px 10px; height: auto; }}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 0.5rem; }}

.stepper {{ display: flex; gap: 5px; margin-bottom: 4px; flex-wrap: nowrap; overflow: hidden; }}
.stepper span {{ flex: 1; text-align: center; padding: 5px 3px; border-radius: 999px; font-size: .7rem;
  border: 1px solid #D5E3E7; background: white; color: #8A9AA1; white-space: nowrap; }}
.stepper span.done {{ background: #E3F4F5; color: {TEAL_TUA}; border-color: #BFE3E5; }}
.stepper span.now {{ background: {TEAL}; color: white; border-color: {TEAL}; font-weight: 700; }}

.judul-langkah {{ font-size: 1.35rem; font-weight: 700; color: #12313A; line-height: 1.25; }}
.kecil {{ color: {ABU}; font-size: .85rem; }}
.kotak {{ background: white; border: 1px solid #E3ECEF; border-radius: 12px; padding: 9px 13px; color: #33474F; font-size: .88rem; }}
.kotak b.h {{ display: block; color: {TEAL_TUA}; margin-bottom: 2px; font-size: .9rem; }}
.label-img {{ text-align: center; font-weight: 700; color: #12313A; font-size: .9rem; margin-top: 2px; }}
.label-sub {{ text-align: center; color: {ABU}; font-size: .78rem; }}
.arrow-big {{ text-align: center; color: {TEAL}; font-size: 2.2rem; }}
.metric-card {{ background: white; border: 1px solid #E3ECEF; border-left: 4px solid {TEAL}; border-radius: 10px; padding: 6px 12px; }}
.metric-card .lbl {{ color: {ABU}; font-size: .76rem; }}
.metric-card .val {{ color: #12313A; font-size: 1.25rem; font-weight: 700; line-height: 1.2; }}
.metric-card .sub {{ color: {TEAL_TUA}; font-size: .74rem; }}
.pix {{ border-collapse: collapse; margin: 0 auto; font-family: monospace; }}
.pix td {{ border: 1px solid #D5E3E7; padding: 5px 9px; text-align: center; font-size: .88rem; color: #12313A; background: white; }}
.selesai {{ background: #E9F7EF; border: 1px solid #BFE6CF; border-radius: 12px; padding: 9px 13px; color: #1E5B3A; font-size: .9rem; }}
.fmap-cap {{ text-align: center; font-size: .74rem; color: {ABU}; line-height: 1.25; }}
.fmap-cap b {{ color: #12313A; }}
.note {{ color: #8A6D00; font-size: .74rem; }}
.badge {{ display: inline-block; padding: 3px 12px; border-radius: 999px; color: white; font-weight: 700; font-size: .85rem; }}
.besar {{ font-size: 1.35rem; font-weight: 700; color: #12313A; line-height: 1.2; }}
.grid3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 14px; }}
.grid3 > div {{ background: white; border: 1px solid #E3ECEF; border-radius: 12px; padding: 12px 14px; font-size: .86rem; color: #33474F; }}
.grid3 h4 {{ margin: 0 0 6px 0; color: {TEAL_TUA}; font-size: 1rem; }}
.grid3 ol, .grid3 ul {{ padding-left: 18px; margin: 0; }}
.grid3 li {{ margin-bottom: 4px; }}
</style>
""", unsafe_allow_html=True)
st.markdown("""<style>
[data-testid="stFileUploaderDropzone"] { padding: 6px 10px; min-height: 0; }
.stButton button { padding: 2px 6px; min-height: 0; }
</style>""", unsafe_allow_html=True)


# ===================== MODEL DAN DATA =====================
@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    # model_polip.onnx = isi model_polip.keras dari Colab, disimpan dalam format ringan (tanpa TensorFlow)
    # Filenya dipecah menjadi 3 bagian supaya mudah diunggah ke GitHub, lalu disambung lagi di sini
    isi = b"".join(open(f"model_polip.onnx.bagian{i}", "rb").read() for i in range(3))
    return ort.InferenceSession(isi, providers=["CPUExecutionProvider"])


@st.cache_data
def muat_info():
    return json.load(open("info_model.json")), json.load(open("contoh/daftar.json", encoding="utf8"))


def siapkan(foto):
    """Preprocessing, sama persis dengan saat training: resize 128x128 lalu dibagi 255."""
    kecil = np.array(foto.resize((UKURAN, UKURAN), Image.Resampling.BILINEAR))
    return kecil, kecil.astype("float32") / 255


def tempel(foto, mask):
    """Tandai area polip dengan warna hijau dan garis batas."""
    a = np.array(foto, dtype="float32")
    a[mask] = 0.6 * a[mask] + 0.4 * np.array([30, 220, 120])
    t = max(2, round(min(mask.shape) / 180))
    dalam = mask.copy()
    for s in range(1, t + 1):
        for sumbu in (0, 1):
            for arah in (s, -s):
                dalam &= np.roll(mask, arah, sumbu)
    a[mask & ~dalam] = [0, 255, 136]
    return a.astype("uint8")


@st.cache_data(show_spinner="Model sedang memproses foto...")
def prediksi(berkas):
    foto = Image.open(io.BytesIO(berkas)).convert("RGB")
    kecil, x = siapkan(foto)
    *isi, y = [k[0] for k in muat_model().run(None, {muat_model().get_inputs()[0].name: x[None]})]
    yakin = y[..., 0]
    besar = np.array(Image.fromarray(yakin.astype("float32")).resize(foto.size, Image.Resampling.BILINEAR))
    mask = besar >= 0.5
    return dict(foto=np.array(foto), kecil=kecil, x=x, peta=[h.mean(-1) for h in isi], yakin=yakin,
                mask_kecil=yakin >= 0.5, mask=mask, hasil=tempel(foto, mask))


def mask_128(berkas):
    m = (np.array(Image.open(io.BytesIO(berkas)).convert("L")) > 127).astype("uint8")
    return m > 0, np.array(Image.fromarray(m).resize((UKURAN, UKURAN), Image.Resampling.NEAREST)) > 0


def nilai(tebak, asli):
    irisan = (tebak & asli).sum()
    return 2 * irisan / max(1, tebak.sum() + asli.sum()), irisan / max(1, (tebak | asli).sum())


# ===================== ALAT TAMPILAN =====================
def warnai(a, peta="viridis", tetap=False):
    a = np.asarray(a, "float32")
    if not tetap:
        a = (a - a.min()) / max(1e-6, a.max() - a.min())
    return (plt.get_cmap(peta)(a)[..., :3] * 255).astype("uint8")


def perbesar(a, n=512):
    a = np.asarray(a)
    a = a.astype("uint8") * 255 if a.dtype == bool else a
    return np.array(Image.fromarray(a).resize((n, n), Image.Resampling.NEAREST))


def gambar(col, a, judul, sub="", h=H):
    a = np.asarray(a)
    a = a.astype("uint8") * 255 if a.dtype == bool else a
    col.image(a, width=int(h * a.shape[1] / a.shape[0]))
    col.markdown(f'<div class="label-img" style="text-align:left">{judul}</div><div class="label-sub" style="text-align:left">{sub}</div>', unsafe_allow_html=True)


def kotak(judul, isi):
    st.markdown(f'<div class="kotak"><b class="h">{judul}</b>{isi}</div>', unsafe_allow_html=True)


def kartu(col, label, v, sub=""):
    col.markdown(f'<div class="metric-card"><div class="lbl">{label}</div><div class="val">{v}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


@st.cache_data
def kotak_kecil(id_foto):
    return ImageOps.fit(Image.open(f"contoh/foto/{id_foto}.jpg").convert("RGB"), (220, 180))


def koma(v, d=3):
    return f"{v:.{d}f}".replace(".", ",")


def tabel(arr, fmt):
    return '<table class="pix">' + "".join("<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in r) + "</tr>" for r in arr) + "</table>"


info, daftar = muat_info()
ev = info["evaluasi"]
jumlah_parameter = format(info["parameter"], ",").replace(",", ".")
ss = st.session_state
ss.setdefault("langkah", 0)
if "foto" not in ss:
    ss["foto"] = open(f"contoh/foto/{daftar[0]['id']}.jpg", "rb").read()
    ss["asli"] = open(f"contoh/mask/{daftar[0]['id']}.jpg", "rb").read()
    ss["nama"] = "Foto 1"

# ===================== KEPALA =====================
logo = base64.b64encode(open(LOGO, "rb").read()).decode() if os.path.exists(LOGO) else ""
st.markdown(f"""<div class="topbar"><div class="logo"><img src="data:image/png;base64,{logo}"></div>
<div class="judul"><b>🩺 Deteksi Polip dengan U-Net</b><span>Menandai letak polip pada foto endoskopi · proyek pembelajaran, bukan alat diagnosis medis</span></div>
<div class="id"><b>{NAMA}</b><br>{MATA_KULIAH}<br>{KAMPUS}</div></div>""", unsafe_allow_html=True)

t1, t2, t3, t4 = st.tabs(["🔍 Deteksi polip", "▶️ Langkah demi langkah", "📊 Hasil training", "📖 Cara kerja"])

# ===================== TAB 1: DETEKSI =====================
with t1:
    kiri, kanan = st.columns([3.6, 1], gap="large")
    with kiri:
        st.markdown('<div class="kecil"><b>Pilih foto contoh</b> (dari 100 foto uji yang belum pernah dilihat model)</div>', unsafe_allow_html=True)
        for i, (c, d) in enumerate(zip(st.columns(len(daftar)), daftar)):
            c.image(kotak_kecil(d["id"]), width="stretch")
            if c.button(f"Foto {i + 1}", key=f"p{i}", width="stretch", type="primary" if ss["nama"] == f"Foto {i + 1}" else "secondary"):
                ss["foto"] = open(f"contoh/foto/{d['id']}.jpg", "rb").read()
                ss["asli"] = open(f"contoh/mask/{d['id']}.jpg", "rb").read()
                ss["nama"], ss["langkah"] = f"Foto {i + 1}", 0
                st.rerun()
    with kanan:
        with st.popover("📤 Unggah foto sendiri", width="stretch"):
            f = st.file_uploader("Foto endoskopi", type=["jpg", "jpeg", "png"])
            m = st.file_uploader("Mask asli (boleh dikosongkan)", type=["jpg", "jpeg", "png"])
            if st.button("Proses foto ini", type="primary", disabled=f is None):
                ss["foto"], ss["asli"] = f.getvalue(), m.getvalue() if m else None
                ss["nama"], ss["langkah"] = "Foto unggahan", 0
                st.rerun()
        st.markdown('<div class="note">Gunakan foto endoskopi usus besar. Foto jenis lain tidak akan cocok, karena model hanya belajar dari foto itu.</div>', unsafe_allow_html=True)

    h = prediksi(ss["foto"])
    asli = mask_128(ss["asli"]) if ss["asli"] else None
    if asli and asli[0].shape != h["mask"].shape:
        st.warning("Ukuran mask asli tidak sama dengan fotonya, jadi tidak dicocokkan."); asli = None
    kol = st.columns(4 if asli else 3, gap="small")
    gambar(kol[0], h["foto"], "1. Foto masuk", ss["nama"], 300)
    gambar(kol[1], h["mask"], "2. Mask prediksi", "putih = polip menurut model", 300)
    gambar(kol[2], h["hasil"], "3. Hasil prediksi", "hijau = polip yang ditandai", 300)
    if asli:
        gambar(kol[3], asli[0], "Mask asli", "buatan ahli, untuk mencocokkan", 300)
    k = st.columns(4)
    if h["mask_kecil"].any():
        kartu(k[0], "Hasil", "Area polip ditandai", "lihat warna hijau")
        kartu(k[1], "Luas area polip", f"{koma(h['mask'].mean() * 100, 1)}%", "dari seluruh foto")
    else:
        kartu(k[0], "Hasil", "Tidak ada yang ditandai", "belum tentu tidak ada polip")
        kartu(k[1], "Luas area polip", "0%", "dari seluruh foto")
    if asli:
        d, u = nilai(h["mask_kecil"], asli[1])
        kartu(k[2], "Dice (kecocokan)", koma(d), "1 = tepat sekali, 0 = meleset")
        kartu(k[3], "IoU", koma(u), "seperti Dice, lebih ketat")
    else:
        kartu(k[2], "Dice (kecocokan)", "–", "perlu mask asli")
        kartu(k[3], "IoU", "–", "perlu mask asli")

# ===================== TAB 2: LANGKAH =====================
with t2:
    n = ss["langkah"]
    st.markdown('<div class="stepper">' + "".join(f'<span class="{"now" if i == n else "done" if i < n else ""}">{i + 1}. {s}</span>' for i, s in enumerate(LANGKAH)) + "</div>", unsafe_allow_html=True)
    a, b = st.columns([1, 2.5], gap="large")
    teks = [
        ("Foto endoskopi dipilih. Inilah yang dimasukkan ke model.", "Model hanya menerima foto. Mask asli tidak ikut dimasukkan."),
        ("Ukuran foto diubah menjadi 128×128 piksel.", "Foto di dataset punya 333 macam ukuran, sedangkan model hanya menerima satu ukuran."),
        ("Setiap angka warna 0 sampai 255 dibagi 255, sehingga menjadi 0 sampai 1.", "Model lebih mudah belajar dari angka kecil. Tampilan fotonya tidak berubah."),
        ("Foto melewati U-Net. Sisi turun mengambil ciri, sisi naik membesarkannya lagi menjadi mask.", "Warna di sini hanya cara menampilkan angka di dalam model. Fotonya tidak diwarnai."),
        ("U-Net memberi nilai keyakinan 0 sampai 1 untuk setiap piksel.", "<b>Merah</b> = yakin polip, <b>biru</b> = yakin bukan polip."),
        ("Piksel dengan keyakinan 0,5 ke atas dianggap polip.", "Dari keyakinan harus diambil keputusan: putih = polip, hitam = bukan polip."),
        ("Mask prediksi dikembalikan ke ukuran asli, lalu ditempel ke foto.", "Mask hitam-putih sulit dibaca. Dengan ditempel, letak polipnya langsung terlihat."),
        ("Mask prediksi dicocokkan dengan mask asli buatan ahli.", "Mask asli hanya dipakai di langkah ini, untuk menilai. Bukan sebagai masukan."),
    ][n]
    with a:
        st.markdown(f'<div class="kecil">Langkah {n + 1} dari {len(LANGKAH)} · {ss["nama"]}</div><div class="judul-langkah">{LANGKAH[n]}</div>', unsafe_allow_html=True)
        kotak("🔧 Apa yang dilakukan", teks[0]); kotak("❓ Penjelasan", teks[1])
        x1, x2 = st.columns(2)
        if x1.button("◀ Kembali", width="stretch", disabled=n == 0): ss["langkah"] -= 1; st.rerun()
        if x2.button("Lanjut ▶", width="stretch", type="primary", disabled=n == len(LANGKAH) - 1): ss["langkah"] += 1; st.rerun()
    with b:
        tinggi, lebar = h["foto"].shape[:2]
        if n == 0:
            gambar(st, h["foto"], "Foto masuk", f"{lebar} × {tinggi} piksel", 430)
        elif n == 1:
            c = st.columns(2); gambar(c[0], h["foto"], "Sebelum", f"{lebar} × {tinggi} piksel"); gambar(c[1], perbesar(h["kecil"]), "Sesudah", "128 × 128 piksel (diperbesar supaya terlihat)")
        elif n == 2:
            z = h["kecil"][..., 0].astype(float)
            r, q = max(((r, q) for r in range(30, 94, 4) for q in range(30, 94, 4)), key=lambda t: z[t[0]:t[0] + 5, t[1]:t[1] + 5].std())
            c = st.columns([1.1, 1, 1]); gambar(c[0], perbesar(h["kecil"]), "Foto 128 × 128", "tampilannya tetap sama", 330)
            c[1].markdown('<div class="label-img">Sebelum: 0 sampai 255</div><br>' + tabel(h["kecil"][r:r + 5, q:q + 5, 0], lambda v: v) + '<br><div class="label-sub">contoh 5×5 piksel, warna merah</div>', unsafe_allow_html=True)
            c[2].markdown('<div class="label-img">Sesudah: 0 sampai 1</div><br>' + tabel(h["x"][r:r + 5, q:q + 5, 0], lambda v: koma(v, 2)) + '<br><div class="label-sub">angka yang sama, dibagi 255</div>', unsafe_allow_html=True)
        elif n == 3:
            nama = ["Turun 1", "Turun 2", "Turun 3", "Turun 4", "Dasar", "Naik 1", "Naik 2", "Naik 3", "Naik 4"]
            fil = [16, 32, 64, 128, 256, 128, 64, 32, 16]
            for baris in (range(0, 5), range(5, 9)):
                c = st.columns(5)
                for j, i in enumerate(baris):
                    p = h["peta"][i]; gambar(c[j], perbesar(warnai(p), 256), nama[i], f"{p.shape[0]}×{p.shape[1]}, {fil[i]} filter", 190)
        elif n == 4:
            c = st.columns(2); gambar(c[0], perbesar(h["kecil"]), "Foto"); gambar(c[1], perbesar(warnai(h["yakin"], "jet", True)), "Peta keyakinan", "merah = yakin polip · biru = yakin bukan polip")
        elif n == 5:
            c = st.columns(2); gambar(c[0], perbesar(warnai(h["yakin"], "jet", True)), "Peta keyakinan", "nilai 0 sampai 1"); gambar(c[1], perbesar(h["mask_kecil"]), "Mask prediksi", "0,5 ke atas = putih (polip)")
        elif n == 6:
            c = st.columns(2); gambar(c[0], h["mask"], "Mask prediksi", "ukuran asli"); gambar(c[1], h["hasil"], "Hasil prediksi", "hijau = polip yang ditandai")
        elif asli:
            p, q = h["mask_kecil"], asli[1]
            w = np.zeros((UKURAN, UKURAN, 3), "uint8"); w[p & q] = (30, 200, 110); w[p & ~q] = (240, 80, 65); w[~p & q] = (60, 130, 255)
            c = st.columns(3); gambar(c[0], perbesar(p), "Mask prediksi", "buatan model", 330); gambar(c[1], perbesar(q), "Mask asli", "buatan ahli", 330)
            gambar(c[2], perbesar(w), "Perbandingan", "hijau = benar · merah = kelebihan · biru = terlewat", 330)
            d, u = nilai(p, q); c = st.columns(3); kartu(c[0], "Dice", koma(d), "1 = tepat sekali"); kartu(c[1], "IoU", koma(u), "lebih ketat")
        else:
            st.info("Foto unggahan ini tidak punya mask asli, jadi tidak bisa dicocokkan. Coba salah satu foto contoh.")

# ===================== TAB 3: HASIL =====================
with t3:
    k = st.columns(4)
    kartu(k[0], "Dice", koma(ev["Dice"], 4), "rata-rata 100 foto uji"); kartu(k[1], "IoU", koma(ev["IoU"], 4), "rata-rata 100 foto uji")
    kartu(k[2], "Presisi", koma(ev["Presisi"], 4), "yang ditandai memang polip"); kartu(k[3], "Sensitivitas", koma(ev["Sensitivitas"], 4), "polip yang berhasil ditandai")
    pilihan = {"Kurva training": "kurva.png", "Sebaran Dice": "sebaran.png", "Confusion matrix": "confusion.png", "Contoh hasil": "contoh_hasil.png"}
    a, b = st.columns([1, 3.4], gap="large")
    with a:
        pilih = st.radio("Tampilkan", list(pilihan))
        kotak("Pengaturan", f"Foto 128×128 · 800 latih, 100 validasi, 100 uji<br>{info['epoch']} epoch, dipakai epoch {info['epoch_terbaik']} (loss validasi terkecil)<br>{jumlah_parameter} parameter")
        kotak("Catatan", f"Nilai tengah Dice {koma(info['dice_tengah'], 4)}. Ada {info['dice_di_bawah_0_5']} dari 100 foto uji dengan Dice di bawah 0,5.")
    b.image("hasil/" + pilihan[pilih], width={"kurva.png": 1080, "sebaran.png": 760, "confusion.png": 560, "contoh_hasil.png": 760}[pilihan[pilih]])

# ===================== TAB 4: CARA KERJA =====================
with t4:
    st.markdown("""<div class="grid3">
<div><h4>🎯 Tujuan dan data</h4>Model ini menandai <b>letak dan bentuk polip</b> pada foto endoskopi usus besar.
<ul style="margin-top:8px"><li>Data: Kvasir-SEG, 1.000 pasang foto dan mask asli.</li><li>800 foto untuk belajar, 100 untuk memantau, 100 untuk ujian akhir.</li>
<li><b>Mask asli</b>: gambar hitam-putih buatan ahli, sebagai kunci jawaban.</li><li><b>Mask prediksi</b>: gambar hitam-putih buatan model.</li></ul></div>
<div><h4>🎓 Cara model belajar</h4><ol><li>Foto dijadikan 128×128, nilainya dibagi 255.</li><li>Foto latih dibalik, diputar, dan diubah kecerahannya supaya bervariasi.</li>
<li>U-Net menebak mask, lalu dicocokkan dengan mask asli.</li><li>Kesalahannya diperbaiki. Diulang 50 epoch.</li><li>Yang dipakai adalah model dengan loss validasi terkecil.</li></ol></div>
<div><h4>📖 Istilah</h4><ul><li><b>U-Net</b>: model berbentuk huruf U. Turun untuk mengambil ciri, naik untuk menggambar mask.</li><li><b>Jalan pintas</b>: mengirim detail tepi dari sisi turun ke sisi naik.</li>
<li><b>Dice</b>: kecocokan mask prediksi dengan mask asli, 0 sampai 1.</li><li><b>IoU</b>: mirip Dice, lebih ketat.</li><li><b>Epoch</b>: satu putaran belajar seluruh data latih.</li></ul></div></div>
<div class="kotak" style="margin-top:12px"><b class="h">⚠️ Keterbatasan</b>Data dibagi per foto, dan dataset tidak menyertakan identitas pasien, jadi foto dari pasien yang sama mungkin ada di data latih dan data uji.
Semua foto di dataset berisi polip, jadi model belum diuji pada foto usus yang sehat. Ini proyek pembelajaran, bukan alat diagnosis.</div>
<div class="note" style="margin-top:8px">Dataset: Kvasir-SEG (kaggle.com/datasets/debeshjha1/kvasirseg) · arXiv:1911.07069</div>""", unsafe_allow_html=True)
