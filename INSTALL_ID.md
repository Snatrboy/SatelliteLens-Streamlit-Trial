# SatelliteLens — Tutorial Streamlit Trial

Versi eksperimen terpisah dari Flask v1.2. Desain, data, laporan internal, dan inferensi berasal dari versi yang ada. Tidak perlu training ulang. Jangan menimpa folder Flask atau repo utama.

## 1. Ekstrak dan siapkan model

Ekstrak ZIP ke folder baru `SatelliteLens_Streamlit`. Di Terminal macOS:

```bash
cd ~/Downloads/SatelliteLens_Streamlit
ls -a
```

Harus ada `streamlit_app.py`, `app.py`, `inference.py`, `.streamlit/config.toml`, `static/`, `models/`, dan `requirements.txt`.

Salin empat file yang sudah digunakan di Flask. Jika folder Flask Anda bernama `SatelliteLens` di Downloads:

```bash
cp ~/Downloads/SatelliteLens/models/{MobileNetV2.keras,EfficientNetB0.keras,ResNet50.keras,model_metadata.json} models/
ls -lh models/
```

Atau unduh keempat file dari Google Drive `MyDrive/SatelliteLens/runs/6d27eefb03d71058/models/`. Jangan menggunakan bobot/checkpoint eksperimen lain: metadata dan checksum harus cocok. Dataset lengkap tidak perlu diunduh untuk inference.

Di Windows, salin keempat file melalui File Explorer. Jangan menyalin folder `.venv` atau `.git` lama.

## 2. Instalasi lokal (macOS / Linux)

Gunakan Python yang kompatibel dengan TensorFlow 2.22 dan Streamlit 1.69 (Python 3.11–3.13, dengan wheel yang kompatibel untuk OS/arsitektur). Python 3.11.18 yang sudah digunakan Farrel direkomendasikan; ganti executable apabila memakai versi lain.

```bash
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import streamlit, tensorflow as tf; print(streamlit.__version__, tf.__version__)"
python -m streamlit run streamlit_app.py --server.port 8501
```

Buka http://localhost:8501. Tidak perlu menjalankan `python app.py` atau Flask di terminal lain. Jika port penuh, gunakan `--server.port 8502`. Berhenti dengan Ctrl+C.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py --server.port 8501
```

Jika aktivasi diblokir, jalankan `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` dan gunakan executable yang sama untuk Streamlit. Sesuaikan versi Python terpasang.

### Alternatif PDM (untuk persyaratan UAP)

Jalankan dari folder project. Pilih salah satu metode instalasi PDM: `brew install pdm` pada macOS, atau `pipx install pdm` jika pipx tersedia. Jangan campurkan metode PDM dan pip dalam satu environment yang sama.

```bash
pdm --version
pdm config python.use_venv true
pdm use -f 3.11
pdm install
pdm run python -m streamlit run streamlit_app.py --server.port 8501
```

Ganti 3.11 dengan versi kompatibel yang tersedia. PDM membuat environment sendiri. `pyproject.toml` sudah memuat dependensi. Jika membuat `pdm.lock`, boleh commit sebagai bagian dari reproduksibilitas lokal.

## 3. Uji lokal sebelum upload

- Status di kanan atas: **3/3 model files ready**. Ini belum berarti model sudah berhasil di-load; lakukan prediksi.
- Overview, Single test, Batch test, Models, Dataset: periksa layout, font, gambar dan animasi pada desktop dan layar kecil.
- Untuk MobileNetV2, EfficientNetB0, ResNet50: uji satu gambar yang sama di Flask dan Streamlit, lihat label, probabilitas, serta Grad-CAM (selisih floating-point kecil wajar).
- Upload JPG, PNG dan WebP. Coba pilihan sample, drag/drop, clear, ganti model.
- Batch: unggah beberapa file dan ZIP eksternal yang sudah tersedia (misalnya NASA 48). Cek hasil per gambar, error file rusak, distribusi, mean confidence, filter, CSV. Mean confidence bukan akurasi.
- Models: periksa confusion matrix, classification report, error analysis, dan Grad-CAM notebook pada masing-masing model. ResNet50 memiliki nol error pada internal test, sehingga tidak ada gambar error untuk ditampilkan.
- Dataset: periksa keempat class dan gallery. Tidak ada hasil evaluasi eksternal yang ditampilkan.
- Uji unit: `python -m unittest discover -s tests -v` (atau `pdm run python -m unittest discover -s tests -v`).
- Batasi awal batch Cloud menjadi 10–20 gambar kecil, kemudian naikkan setelah sukses. Batas aplikasi 100 gambar, 15 MiB/gambar dan 100 MiB total; kuota RAM/waktu Cloud dapat lebih ketat.

## 4. GitHub baru khusus eksperimen

Repo yang direncanakan: `Snatrboy/SatelliteLens-Streamlit-Trial`. Repo utama `ML-UAP_Farrel-Juan-Abimanyu` tidak disentuh. Repository baru belum dibuat oleh asisten karena sesi GitHub belum terautentikasi untuk pembuatan repo.

Buat repo dari https://github.com/new menggunakan akun Snatrboy. Nama: `SatelliteLens-Streamlit-Trial`. Pilih **Private** untuk uji coba (atau Public jika Anda mengizinkan semua file termasuk model dapat diakses). Jangan centang Add README, .gitignore, atau License karena proyek sudah punya README dan .gitignore.

Dari folder Streamlit (cek `pwd` terlebih dahulu):

```bash
git init -b main
git add .
git status
git commit -m "Initial SatelliteLens Streamlit trial"
git remote add origin https://github.com/Snatrboy/SatelliteLens-Streamlit-Trial.git
git push -u origin main
```

Jika Git meminta autentikasi, login dengan GitHub CLI atau credential manager; jangan masukkan token ke README. Alternatif setelah commit dan **jika belum membuat repository melalui web**:

```bash
brew install gh
gh auth login
gh repo create Snatrboy/SatelliteLens-Streamlit-Trial --private --source=. --remote=origin --push
```

Pilih metode web atau gh CLI, bukan keduanya. Jika memakai gh CLI tanpa Homebrew, gunakan https://cli.github.com/ untuk instalasi. Jika menggunakan repo yang sudah ada, clone dengan:

```bash
git clone https://github.com/Snatrboy/SatelliteLens-Streamlit-Trial.git
cd SatelliteLens-Streamlit-Trial
```

### 4a. Sertakan model agar cloud bisa memprediksi

Default .gitignore mengecualikan model supaya tidak terunggah tanpa izin. Untuk trial yang ingin dijalankan di cloud, Anda dapat meng-commit **hanya empat selected inference exports** apabila berhak mendistribusikannya dan menyetujui aksesnya. File individual harus di bawah batas GitHub 100 MiB; periksa ukuran aktual:

```bash
ls -lh models/
python -c "from pathlib import Path; print([(p.name, round(p.stat().st_size/1024**2,2)) for p in Path('models').glob('*.keras')])"
git add -f models/MobileNetV2.keras models/EfficientNetB0.keras models/ResNet50.keras models/model_metadata.json
git commit -m "Add selected inference exports for trial deployment"
git push
```

Jangan menambahkan checkpoint training, dataset, .venv, token atau secrets. Jika ukuran salah satu file melebihi batas, jangan push; pertimbangkan penyimpanan model yang diizinkan (misalnya release atau storage privat dengan downloader terautentikasi). Tidak ada URL model eksternal yang diasumsikan oleh aplikasi ini. Jika tidak menyertakan model, cloud hanya menampilkan data dan metrik, bukan inference nyata.

## 5. Streamlit Community Cloud

1. Buka https://share.streamlit.io, login dan hubungkan akun GitHub.
2. Pilih Create app / Deploy a public app atau opsi deploy dari repository. Jika repo private, berikan akses kepada Streamlit dengan persetujuan Anda; jangan mengubah visibility secara tidak sengaja.
3. Repository: `Snatrboy/SatelliteLens-Streamlit-Trial`; branch: `main`; main file path: `streamlit_app.py`.
4. Advanced settings: pilih Python 3.11 jika tersedia (atau versi kompatibel dengan requirements). Dependencies otomatis dari requirements.txt; Linux memakai tensorflow-cpu versi yang sama.
5. Pilih nama aplikasi yang tersedia, Deploy, dan lihat log. Tidak perlu Docker, ngrok, Flask port, atau memasukkan kredensial ke repo.
6. Setelah running, periksa status 3/3 dan ulangi seluruh checklist pada langkah 3. Uji dari perangkat berbeda, termasuk model ResNet50 dan Grad-CAM. Jangan mengklaim sukses hanya karena halaman terbuka.
7. Salin URL `*.streamlit.app` yang benar ke baris Live demo README trial, commit dan push. Pastikan penguji bisa mengakses (jika app private, atur akses penguji). URL stabil selama app tetap ada; layanan gratis bisa sleep/restart dan memiliki batas resource.
8. Bila deploy gagal, lihat Manage app → logs. Jika out of memory, uji dengan batch kecil; inference sudah memakai lazy loader satu model aktif. Jangan menghapus fitur hanya agar status deploy hijau. Bila perlu gunakan Flask+ngrok yang sudah terbukti bekerja sebagai fallback.

Dokumentasi: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app ; https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app ; https://docs.streamlit.io/develop/concepts/custom-components/components-v2

## 6. Finalisasi ke GitHub utama (nanti)

Setelah trial dinyatakan cocok, backup Flask, pindahkan perubahan melalui branch terpisah atau pull request pada repo utama, lalu sesuaikan README live demo. Jangan force push atau mengganti remote dari repo trial ke repo utama. Notebook hasil eksperimen dapat diganti dengan notebook asli Anda apabila run ID/hasil tetap sesuai. Jangan melatih ulang hanya untuk migrasi UI.

## 7. Troubleshooting

- `ModuleNotFoundError`: pastikan terminal memakai environment yang benar (`which python` atau Windows `Get-Command python`), install dari requirements.
- 0/3 ready: cek folder models, empat nama file dan metadata; jangan bypass hash.
- Model ready tetapi gagal prediksi: cek log, TensorFlow sesuai versi, checksum dan RAM.
- Gambar/plot hilang: jalankan dari root project, pastikan .streamlit/config.toml mengaktifkan static serving dan folder static ikut commit.
- Font/ikon: font Google dan Lucide CDN sama seperti versi sebelumnya, memerlukan akses jaringan; fallback font tersedia. 
- Upload terlalu besar / timeout: kurangi total ukuran batch, jangan unggah data sensitif.
- App Cloud terhenti atau oom: periksa log dan kuota; file weight kecil tidak identik dengan RAM model.
