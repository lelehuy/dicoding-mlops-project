# Panduan Langkah Manual - Proyek Akhir Membangun Sistem Machine Learning

Dokumen ini berisi langkah-langkah manual yang harus Anda lakukan untuk menyelesaikan proyek, merekam bukti (screenshot), dan bersiap untuk mengumpulkan proyek guna mendapatkan predikat **Advanced (Nilai 4)**.

---

## 📋 DAFTAR CHECKLIST LANGKAH MANUAL

### 1. Persiapan Environment Lokal
1. Buat virtual environment Python 3.9+ di folder `SMSML_Project/`:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # Untuk Mac/Linux
   # Atau
   venv\Scripts\activate     # Untuk Windows
   ```
2. Masuk ke folder `Membangun_model` dan install dependencies:
   ```bash
   cd Membangun_model
   pip install -r requirements.txt
   ```

### 2. Menjalankan Model & Logging MLflow
1. Jalankan baseline training:
   ```bash
   python modelling.py
   ```
   *Langkah ini akan membuat folder `mlruns` secara lokal dan menyimpan file model `Membangun_model/model.joblib`.*
2. Jalankan hyperparameter tuning untuk mendapatkan kriteria **Advanced**:
   ```bash
   python modelling_tuning.py
   ```
   *Script ini menggunakan `GridSearchCV` dan merekam parameter tuning di MLflow dengan struktur nested child runs.*

### 3. Mengambil Bukti MLflow (Local UI)
1. Aktifkan MLflow UI:
   ```bash
   mlflow ui
   ```
2. Buka browser Anda di `http://localhost:5000` (atau port yang ditunjukkan terminal).
3. **Screenshot Dashboard**:
   * Ambil screenshot halaman utama experiment `Breast_Cancer_Classification` yang menunjukkan list runs (termasuk *Hyperparameter_Tuning_Parent* dan nested runs di bawahnya).
   * Gantikan file `SMSML_Project/Membangun_model/screenshoot_dashboard.txt` dengan gambar screenshot ini (beri nama `screenshoot_dashboard.png` atau `.jpg`).
4. **Screenshot Artifacts**:
   * Klik salah satu run sukses (misalnya run tuning terbaik).
   * Gulir ke bagian **Artifacts** di bagian bawah untuk menunjukkan folder `model` yang berisi file `model.pkl` / `model.joblib`, `MLmodel`, dll.
   * Gantikan file `SMSML_Project/Membangun_model/screenshoot_artifak.txt` dengan gambar screenshot ini (beri nama `screenshoot_artifak.png` atau `.jpg`).

### 4. Menghubungkan ke DagsHub (Kriteria Advanced Remote Tracking)
1. Buat akun gratis di [DagsHub](https://dagshub.com) dan buat sebuah repository baru.
2. Dapatkan Link MLflow Tracking URI Anda di DagsHub (terletak di bagian samping kanan repo Anda: *Remote -> MLflow*).
3. Ubah isi file `SMSML_Project/Membangun_model/DagsHub.txt` dan ganti dummy URL dengan link MLflow tracking repo DagsHub Anda.
4. Jika ingin mencoba log langsung ke DagsHub dari komputer lokal Anda, set environment variables berikut sebelum menjalankan python scripts:
   ```bash
   export MLFLOW_TRACKING_URI="https://dagshub.com/username/repo-name.mlflow"
   export MLFLOW_TRACKING_USERNAME="username_dagshub_anda"
   export MLFLOW_TRACKING_PASSWORD="token_atau_password_dagshub_anda"
   ```

### 5. Push Project ke GitHub & Trigger CI
1. Buat Public Repository di GitHub.
2. Push seluruh folder `SMSML_Project` (pastikan folder `.github` di-push juga).
3. Buka tab **Actions** di repo GitHub Anda.
4. Pastikan workflow **MLOps CI Pipeline** berjalan secara otomatis pada saat push dan berhasil (berwarna hijau).

### 6. Menjalankan Monitoring & Logging Lokal
1. **Jalankan API Serving FastAPI**:
   * Masuk ke folder `Monitoring dan Logging/`
   * Jalankan server FastAPI:
     ```bash
     uvicorn prometheus_exporter:app --host 0.0.0.0 --port 8000
     ```
   * Cek API docs di browser: `http://localhost:8000/docs`. Ambil screenshot endpoint Swagger UI ini dan simpan di folder `1.bukti_serving/` (gantikan/tambahkan dengan gambar `bukti_serving.png`).
2. **Jalankan Traffic Generator (Client)**:
   * Buka terminal baru, aktifkan venv, lalu jalankan script client:
     ```bash
     python Inference.py
     ```
   * Biarkan script ini berjalan terus untuk mengirim request kontinu agar menghasilkan metrik monitoring.
3. **Instalasi dan Konfigurasi Prometheus**:
   * Unduh dan instal Prometheus dari [Prometheus Downloads](https://prometheus.io/download/).
   * Jalankan Prometheus menggunakan file konfigurasi `prometheus.yml` yang sudah disediakan:
     ```bash
     ./prometheus --config.file=prometheus.yml
     ```
   * Buka browser ke `http://localhost:9090`.
   * Buka menu *Status -> Targets*. Pastikan target `fastapi-exporter` statusnya **UP**. Ambil screenshot dan letakkan di `4.bukti monitoring Prometheus/` (beri nama `bukti_prometheus_targets.png`).
   * Coba ketik `api_request_count_total` di search bar Prometheus Graph tab, klik Execute. Ambil screenshot grafik metrik dan taruh di folder `4.bukti monitoring Prometheus/`.
4. **Instalasi dan Konfigurasi Grafana**:
   * Unduh dan jalankan Grafana dari [Grafana Downloads](https://grafana.com/grafana/download).
   * Masuk ke dashboard Grafana di `http://localhost:3000` (default login admin/admin).
   * Tambahkan **Prometheus** sebagai Data Source baru dengan URL `http://localhost:9090`.
   * Buat Dashboard baru.
   * **PENTING**: Beri judul dashboard Grafana Anda dengan menyisipkan kata **"dicoding"** atau username Anda (contoh: *Dicoding MLOps Dashboard*).
   * Tambahkan minimal 3 panel visualisasi di dashboard tersebut:
     * Request Count (`sum(rate(api_request_count_total[1m]))`)
     * Latency (`api_request_latency_seconds_sum / api_request_latency_seconds_count`)
     * Distribution (`sum by (prediction_class) (prediction_value_total_total)`)
   * Ambil screenshot dashboard Grafana tersebut dan letakkan di `5.bukti monitoring Grafana/` (beri nama `bukti_grafana_dashboard.png`).
5. **Konfigurasi Alerting di Grafana**:
   * Buat sebuah alert rule di Grafana untuk metrik throughput request atau latency.
   * Contoh rule: Jika total request melampaui 10 dalam 1 menit, nyalakan alert.
   * Set notification channel ke Email Anda atau Slack webhook.
   * Picu alert tersebut (bisa dengan membiarkan `Inference.py` berjalan cepat).
   * Ambil screenshot halaman rules Grafana yang menunjukkan status **Alerting** / **Firing** serta bukti email notifikasi alert yang masuk ke inbox email Anda.
   * Taruh gambar screenshot di `6.bukti alerting Grafana/` (beri nama `bukti_alerting.png`).

### 7. Langkah Pengiriman Proyek (Zipping)
1. Hentikan semua proses terminal (`Ctrl+C`).
2. Hapus file/folder sampah yang tidak perlu sebelum di-zip (seperti folder `.pytest_cache`, `__pycache__`, dan folder virtual environment `venv/`).
3. **PERINGATAN**: Zip folder `SMSML_Project` secara langsung. Jangan membuat folder zip di dalam zip (extract zip langsung memunculkan struktur `SMSML_Project/...` beserta isinya).
4. Kirim berkas zip tersebut ke platform Dicoding.
