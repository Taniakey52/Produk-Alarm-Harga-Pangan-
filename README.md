# Sistem Peringatan Dini Lonjakan Harga Pangan Jawa Timur (ASML S2)

Purwarupa proyek akhir **Advanced Statistical Machine Learning (ASML) S2** untuk peringatan dini lonjakan harga **5 komoditas pangan utama** (`Cabai Rawit`, `Bawang Merah`, `Minyak Goreng`, `Gula Pasir`, `Beras`) pada 9 kota/kabupaten di Jawa Timur berbasis data panel PIHPS Bank Indonesia (2018–2026).

## Metode & Kebaruan Ilmiah

1. **Prakiraan Titik SOTA vs Baseline:** `Naive`, `Seasonal Naive`, `SVR (RBF)`, `TimeMixer (Base)`, dan `TimeMixer (Kovariat Volatilitas & Musiman)` (Wang dkk., ICLR 2024), dibandingkan secara statistik dengan **Uji Diebold–Mariano** (koreksi HLN & varians HAC).
2. **Inovasi S2 — `Asym-VW-ACI` + Skor Risiko Konformal:**
   - Normalisasi skor nonkonformitas bertanda secara asimetris ($\kappa_+, \kappa_-$) untuk menangkap lonjakan harga pangan yang miring kanan (*right-skewed*).
   - Bobot kernel RBF atas vektor volatilitas multivariat $\mathbf{v}_t = [\sigma_{4,t}, \sigma_{8,t}, d_{\text{musim},t}, r_{1,t}]^\top$ dengan peluruhan waktu eksponensial ($\tau = 6{,}0$, $\rho = 0{,}985$).
   - Pembaruan adaptif dua ekor ($\alpha_t^+, \alpha_t^-$) dan skor probabilitas risiko lonjakan konformal $\hat{P}_{\text{conf}}(Y_{t+h} > A_t)$.
3. **Uji Generalisasi Multi-Komoditas & Transparansi Data:**
   - **Hortikultura bergejolak (ambang +20%):** Cabai Rawit (kelengkapan 99,8%), Bawang Merah (98,1%).
   - **Bahan pokok stabil (ambang +5%):** Minyak Goreng (71,8%), Gula Pasir (60,9%), Beras (46,8%). Evaluasi uji dilakukan ketat hanya pada observasi aktual PIHPS.

## Struktur Berkas

- `01_pipeline_final_project.py` — Pipeline penuh ASML S2 lintas 5 komoditas (S1–S7, ekspor `hasil/` dan `hasil/models/live_bundle.pkl`).
- `02_dashboard_streamlit.py` — Dashboard interaktif 5 halaman (Peringatan dini, Simulasi & real-time, Dinamika & pita, Evaluasi ASML S2, Alur & metodologi).
- `03_realtime_alarm_job.py` — Skrip CLI penjadwalan alarm real-time (memindai seluruh komoditas × 9 kota, opsional cuaca Open-Meteo & kirim Telegram / Webhook).
- `realtime_engine.py` — Mesin inferensi live multi-komoditas, koordinat 9 kota, konektor Open-Meteo, dan pembangkit rekomendasi awam.
- `.streamlit/config.toml` — Tema editorial light/dark (Inter & JetBrains Mono).

## Cara Menjalankan

### 1. Pasang Dependensi
```powershell
pip install streamlit pandas numpy scikit-learn torch scipy matplotlib pyarrow pydeck requests
```

### 2. Latih Model & Bangun Evaluasi (opsional bila folder `hasil/` sudah ada)
```powershell
python 01_pipeline_final_project.py
```

### 3. Jalankan Dashboard Interaktif
```powershell
streamlit run 02_dashboard_streamlit.py
```

### 4. Jalankan Mode Alarm Real-Time
Uji coba lokal tanpa mengirim pesan (dry-run):
```powershell
python 03_realtime_alarm_job.py --model SVR --dry-run
```

Pengiriman otomatis ke Telegram Bot (atur token dulu di PowerShell):
```powershell
$env:TELEGRAM_BOT_TOKEN="TOKEN_BOT_ANDA"
$env:TELEGRAM_CHAT_ID="CHAT_ID_ANDA"
python 03_realtime_alarm_job.py --model TimeMixer --with-weather
```
Untuk operasi harian otomatis (mis. setiap hari kerja pukul 16.00 WIB), jadwalkan perintah di atas memakai **Windows Task Scheduler** atau **GitHub Actions (cron)**.
