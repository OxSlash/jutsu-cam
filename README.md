# JutsuCam

Karasu Bunshin no Jutsu, versi webcam. Tahan seal tangan di depan kamera, kamu
menghilang dari frame meeting, bulu hitam beterbangan, ruangan tetap utuh.
Tahan seal lagi untuk muncul kembali.

Semua diproses real-time di laptop sendiri, dikirim ke aplikasi meeting lewat
OBS Virtual Camera. MediaPipe Image Segmenter memisahkan piksel orang dari
background, lalu piksel orang diganti clean plate (rekaman ruangan kosong saat
kalibrasi). Orangnya hilang betulan, bukan overlay.

## Setup

Python 3.13 + OBS Studio, Windows 11.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/download_models.py
```

Model ~8 MB, tidak masuk git. Script download idempoten: kalau sudah ada, skip.

## Cara pakai

```powershell
python -m jutsucam
```

Pertama kali jalan, jendela kalibrasi terbuka. Keluar dari frame kamera dan
lihat angka `orang: X%` di layar. Begitu angkanya di bawah ambang, status
berubah jadi `MEREKAM` (tahan posisi sebentar), lalu `SELESAI`. Hasilnya
disimpan ke `cleanplate.npy` dan dipakai ulang run berikutnya. Pilih "OBS
Virtual Camera" di Zoom/Discord/Meet.

Kalau kalibrasi terus gagal, pesannya menyebut persentase terakhir. Dua pilihan:
keluar lebih jauh dari frame, atau naikkan `cleanplate.person_fraction_max` di
`config.toml` (default 0.05 = 5%).

| Opsi | Fungsi |
|---|---|
| `--calibrate` | Rekam ulang clean plate |
| `--no-vcam` | Tanpa OBS (debug) |
| `--config PATH` | Config lain |

## State dan kontrol

Seal = kedua tangan ditangkupkan di depan dada dengan telunjuk dan tengah lurus
ke atas, jari manis dan kelingking terlipat. Tahan 0.6 detik. Satu tahan = satu
transisi, harus dilepas dulu sebelum trigger lagi.

Saat menghilang, siluetmu pecah jadi bulu hitam plus sekelompok gagak yang
terbang keluar.

Kalau seal terasa susah kebaca, nyalakan `show_landmarks = true` di bagian
`[dev]` `config.toml`. Preview akan menampilkan titik-titik sendi tangan dan
status `seal: YA/TIDAK` supaya kelihatan jari mana yang belum terbaca.

```
NORMAL → CHARGING → VANISHING → HIDDEN → APPEARING → NORMAL
```

ESC di preview atau Ctrl+Shift+J (global, jalan walau preview tidak fokus) =
kill switch instan. Kalau kamera bergeser saat HIDDEN, efek auto-cancel.

## Tuning

Semua threshold di `config.toml`: durasi tahan, jumlah bulu dan gagak, ukuran,
resolusi, hotkey, ambang auto-cancel, ambang kebersihan kalibrasi. Default
`process_scale = 0.5` karena 720p penuh butuh ~173 ms per frame di CPU; 640x360
cuma ~51 ms.

Batas sudut jari buat seal ada di `jutsucam/gestures.py`
(`STRAIGHT_MIN_DEG`, `FOLDED_MAX_DEG`) kalau perlu dilonggarkan.

## Batasan

Orang lain di frame ikut terhapus (mask tidak membedakan identitas). Clean
plate butuh kamera diam. Delegate CPU. Tidak menyentuh audio, tidak rekam ke
disk kecuali `cleanplate.npy`.

## Arah selanjutnya

v1 cuma satu jutsu (Karasu Bunshin). Arsitektur udah siap nambah jutsu lain
lewat `JutsuRegistry` tanpa refactor. Berikutnya: Kage Bunshin (klon, seal
satu tangan, asap puff, dua klon bergeser kiri/kanan).
