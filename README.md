# Dashboard Analisis Gempa Indonesia (Flask)

## Fitur
- Filter berdasarkan tahun dan provinsi
- KPI total kejadian, rata-rata magnitudo/kedalaman, magnitudo maksimum
- Grafik frekuensi per tahun dan bulan
- Grafik 10 provinsi dengan frekuensi gempa tertinggi
- Peta choropleth menggunakan GeoJSON 38 provinsi
- Ringkasan hasil K-Means (3 cluster)
- Tabel 100 kejadian terbaru sesuai filter

## Menjalankan di Windows (Laragon/VS Code)
1. Ekstrak ZIP.
2. Buka folder project di VS Code.
3. Buat virtual environment:
   `py -m venv venv`
4. Aktifkan:
   `venv\\Scripts\\activate`
5. Instal library:
   `pip install -r requirements.txt`
6. Jalankan:
   `python app.py`
7. Buka `http://127.0.0.1:5000`

## Catatan metodologi
Atribusi wilayah mengikuti notebook EDA: titik gempa yang berada di dalam poligon provinsi diberi provinsi tersebut; titik di luar batas dicocokkan ke provinsi terdekat. Jika jarak lebih dari 200 km, lokasinya diberi label Laut Lepas. Hasil tersebut perlu dijelaskan sebagai estimasi provinsi terdekat untuk kejadian di laut.

## Deploy
Untuk deployment di Render, buat Web Service dari repository GitHub:
- Build Command: `pip install -r requirements.txt`
- Start Command: `gunicorn app:app`

GeoPandas dan dependency geospasial membutuhkan waktu instalasi lebih lama. Jika build gagal karena dependency geospasial, gunakan versi Python 3.11 dan cek log build.


## Perbaikan tampilan
Versi ini menggunakan ukuran grafik Plotly responsif, judul yang lebih ringkas, serta rentang koordinat Indonesia yang ditetapkan agar peta tidak hanya zoom ke satu provinsi saat filter provinsi aktif.
