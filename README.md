# Web Demo Segmentasi Polip (U-Net)

Menandai letak polip pada foto endoskopi usus besar. Proyek mata kuliah Komputasi Biomedik, Teknik Informatika, Universitas Yudharta Pasuruan.

> Proyek pembelajaran, bukan alat diagnosis medis.

## Hasil pada 100 foto uji

| Dice | IoU | Presisi | Sensitivitas |
|---|---|---|---|
| 0,8634 | 0,7785 | 0,8625 | 0,9017 |

Model U-Net 1.945.521 parameter, masukan 128x128, dilatih 50 epoch (dipakai epoch 46, loss validasi terkecil).

Training diulang 3 kali dengan pengaturan yang sama. Dice uji: 0,8543, 0,8554, dan 0,8634 (rata-rata 0,858). Yang dipakai di sini adalah training ketiga.

## Menjalankan di laptop

```
pip install -r requirements.txt
streamlit run app.py
```

## Isi

- `app.py`: tampilan web
- `model_polip.onnx.bagian0` sampai `bagian2`: model hasil training, dipecah tiga lalu disambung saat web dibuka
- `info_model.json`: catatan hasil training
- `contoh/`: 12 foto contoh dari data uji beserta mask asli
- `hasil/`: grafik hasil training

## Keterbatasan

Data dibagi per foto tanpa identitas pasien, dan semua foto di dataset berisi polip, jadi model belum diuji pada usus yang sehat.

## Dataset

Kvasir-SEG. Jha dkk., *Kvasir-SEG: A Segmented Polyp Dataset*, arXiv:1911.07069. Foto contoh berasal dari dataset tersebut dan dipakai untuk keperluan pendidikan.
