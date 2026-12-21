# JutsuCam

**Karasu Bunshin no Jutsu** — *Itachi's Crow Clone Technique*, versi webcam.

JutsuCam mengubah webcam kamu menjadi "virtual camera berjutsu": tahan gestur
seal tangan di depan kamera, dan kamu **menghilang dari frame meeting** —
buyar menjadi bulu-bulu hitam yang beterbangan — sementara ruangan di belakangmu
tetap utuh. Tahan seal yang sama untuk muncul kembali.

Semua diproses real-time di laptop sendiri (tanpa cloud, tanpa rekam layar),
lalu dikirim ke aplikasi meeting lewat **OBS Virtual Camera**.

- **Yang benar-benar terjadi:** person segmentation (MediaPipe Image Segmenter)
  menentukan piksel mana yang "orang", lalu piksel itu diganti *clean plate*
  ruangan yang direkam saat kamu keluar frame. Jadi orangnya hilang betulan,
  bukan fade murahan.
- **Latency:** target < 150 ms dari frame webcam sampai terkirim ke virtual camera.
- **Hemat resource:** saat idle (tidak ada efek) frame cuma di-pass-through;
  segmenter baru di-load dan dipakai ketika efek aktif.

---

## Setup (3 langkah)

Butuh **Python 3.13** dan **OBS Studio** terinstall (untuk OBS Virtual Camera).
Dijalankan di Windows 11; PowerShell atau CMD sama-sama bisa.

```powershell
# 1. Buat virtual environment lalu aktifkan
python -m venv .venv
.venv\Scripts\Activate.ps1        # PowerShell
# .venv\Scripts\activate.bat      # CMD (alternatif)

# 2. Install dependensi
pip install -r requirements.txt

# 3. Unduh aset model MediaPipe (sekali saja, ±8 MB, tidak masuk git)
python scripts/download_models.py
```

`download_models.py` idempoten: kalau `models/hand_landmarker.task` dan
`models/selfie_segmenter_landscape.tflite` sudah ada, skrip hanya mencetak
`[skip]` dan selesai. Boleh dijalankan dari folder mana pun.

---

## Cara pakai

```powershell
python -m jutsucam
```

1. Saat pertama kali jalan, aplikasi minta kamu **melangkah keluar frame**
   ±2 detik supaya bisa merekam *clean plate* ruangan (disimpan ke
   `cleanplate.npy`, dipakai ulang di run berikutnya).
2. Buka aplikasi meeting (Zoom / Google Meet / Teams / Discord) → Settings →
   Camera → pilih **"OBS Virtual Camera"**.
3. Buka preview window JutsuCam untuk melihat diri sendiri + HUD status.
   Di preview kamu tetap terlihat walau di sisi meeting sudah hilang, supaya
   bisa mengatur posisi sebelum muncul lagi.

Opsi CLI:

| Argumen | Fungsi |
|---|---|
| `--calibrate` | Rekam ulang clean plate (mis. setelah kamera dipindah) |
| `--no-vcam` | Jalan tanpa OBS Virtual Camera (debug/preview saja) |
| `--config PATH` | Pakai file config lain (default: `config.toml` di root repo) |

Semua threshold (durasi tahan, jumlah bulu, resolusi kamera, hotkey, ambang
auto-cancel) bisa di-tuning di `config.toml`.

---

## State & kontrol

Alur state:

```
NORMAL ──(seal ditahan ≥ 0.6 s)──► CHARGING ──(charge penuh 0.9 s)──► VANISHING ──(±0.8 s)──► HIDDEN
                                      │                                                            │
                           (seal dilepas > 0.12 s)                                (lepas, lalu seal ditahan ≥ 0.6 s)
                                      ▼                                                            ▼
                                    NORMAL ◄──(±0.6 s)───────────────────────────────────────── APPEARING

Kapan pun (semua state) ──(ESC / Ctrl+Shift+J / scene bergeser)──► NORMAL
```

| State | Yang terlihat | Keluar ke |
|---|---|---|
| `NORMAL` | Kamu utuh, frame asli (pass-through, segmenter tidak jalan) | `CHARGING` setelah seal ditahan ±0.6 s |
| `CHARGING` | Flick merah makin kuat (ramp ±0.9 s) — tanda jutsu disiapkan | `VANISHING` kalau charge penuh; `NORMAL` kalau seal dilepas > 0.12 s atau dibatalkan |
| `VANISHING` | Siluetmu dissolve ke clean plate + bulu hitam mulai beterbangan (±0.8 s) | `HIDDEN` |
| `HIDDEN` | Kamu hilang; yang terlihat hanya ruangan + bulu yang jatuh | `APPEARING` setelah seal dilepas lalu ditahan lagi ±0.6 s; `NORMAL` kalau kamera bergeser (auto-cancel) |
| `APPEARING` | Kamu muncul kembali + bulu (±0.6 s) | `NORMAL` |

Kontrol:

| Kontrol | Efek |
|---|---|
| **Seal** (kedua tangan ditangkupkan di depan dada, ditahan ±0.6 s) | Satu kali tahan = satu transisi. Harus dilepas dulu sebelum bisa memicu transisi berikutnya (*one-shot*), jadi seal yang ditahan terus tidak akan bolak-balik. |
| **ESC** (saat preview window fokus) | Kill switch: langsung `NORMAL` instan, semua state di-reset |
| **Ctrl+Shift+J** (hotkey global, jalan walau preview tidak fokus) | Kill switch yang sama, buat darurat saat kamu sedang share screen |

Bulu dan flick merah cuma efek visual; yang penting: **kapan pun bisa dibatalkan
dengan ESC / Ctrl+Shift+J**, dan frame langsung kembali normal.

---

## Batasan v1 (baca ini sebelum dipakai meeting)

- **Orang lain di frame ikut terhapus.** Mask "person" tidak membedakan
  identitas: siapa pun yang tersegmen sebagai orang akan diganti clean plate.
  Jadi kalau ada rekan/keluarga lewat di belakangmu saat state `HIDDEN`,
  dia ikut hilang dari feed meeting. Ini konsekuensi mekanisme yang dipilih
  (bukan bug); tracking identitas = scope baru.
- **Clean plate butuh kamera diam.** Efek mengganti area orang dengan rekaman
  ruangan *saat kosong*, jadi hanya valid selama kamera dan pencahayaan tidak
  berubah. Kalau laptop tersenggol atau lampu berubah saat `HIDDEN`, aplikasi
  mendeteksi pergeseran scene dan **auto-cancel** kembali ke `NORMAL` (plus
  notifikasi di HUD). Kalau kamera memang dipindah, jalankan `--calibrate`.
- **Satu jutsu saja.** v1 hanya punya Karasu Bunshin (vanish/reappear). Pipeline
  sudah menerima daftar jutsu lewat registry, jadi menambah efek baru tidak
  perlu refactor loop utama.
- **Tidak menyentuh audio, tidak me-logout meeting.** Ini murni efek video.
- **Tidak ada rekaman ke disk.** Satu-satunya file yang ditulis adalah
  `cleanplate.npy` (snapshot ruangan kosong); frame video tidak pernah disimpan.
- **Satu mesin, satu pengguna.** Bukan produk multi-user.
- **Delegate inference: CPU.** GPU delegate MediaPipe Tasks di Windows terbatas.
  Default v1 memakai `camera.process_scale = 0.5` (segmentasi di 640x360, lalu
  mask di-upscale; capture & virtual cam tetap resolusi penuh) karena 720p
  penuh butuh ~173 ms/frame. Kalau fps masih kurang, turunkan lagi ke 0.4;
  kalau mesinmu kuat, naikkan ke 0.75–1.0 (ukur ulang — lihat `docs/TESTING.md`).

---

## Peta modul — apa yang dipelajari di sini

Ini peta besarnya. Kode ditata per komponen supaya tiap teknik bisa dibaca terpisah.

| File | Isi | Yang dipelajari |
|---|---|---|
| `config.toml` + `jutsucam/config.py` | Semua nilai yang bisa di-tuning + loader TOML (`tomllib`) dengan default aman | Pemisahan konfigurasi dari kode, `dataclass`, parsing file TOML |
| `jutsucam/state.py` | State machine jutsu (murni, tanpa kamera): `NORMAL → CHARGING → VANISHING → HIDDEN → APPEARING` | Finite state machine berbasis timestamp, grace period untuk dropout, logika one-shot |
| `jutsucam/gestures.py` | Hand Landmarker MediaPipe + deteksi pose seal dari 21 landmark per tangan | Hand tracking, geometri landmark (jarak & posisi ternormalisasi), ambang confidence |
| `jutsucam/segmentation.py` | Image Segmenter (lazy) + `MaskSmoother` (EMA temporal + morfologi) | Person segmentation, `category_mask`, menghilangkan flicker mask |
| `jutsucam/cleanplate.py` | Capture clean plate (median N frame), simpan/muat `.npy`, validasi "frame benar-benar kosong", deteksi pergeseran scene | Median frame untuk background bersih, mean-abs-diff untuk auto-cancel |
| `jutsucam/compositor.py` | Ganti area person dengan clean plate, dissolve ber-soft-mask (Gaussian blur) | Alpha compositing, feathering mask, blend per-pixel dengan NumPy/OpenCV |
| `jutsucam/effects/feathers.py` | Particle system bulu hitam: spawn di siluet, velocity awal ke atas, gravity + drag + sway sinusoidal, fade | Simulasi partikel sederhana, integrasi Euler, render alpha-blend |
| `jutsucam/effects/charge.py` | Overlay flick merah saat `CHARGING` | Tint BGR, animasi berbasis progress 0..1 |
| `jutsucam/effects/base.py` | Protocol `Effect` / `Jutsu` + `JutsuRegistry` | Desain plugin ringan: pipeline tidak hardcode nama jutsu |
| `jutsucam/vcam.py` | Publisher ke OBS Virtual Camera via `pyvirtualcam` | Virtual camera, context manager, error handling perangkat hilang |
| `jutsucam/preview.py` | Window OpenCV + HUD (nama state, progress bar, fps, hint ESC) | `cv2.putText` / `rectangle`, gambar HUD tanpa memutasi frame input |
| `jutsucam/hotkey.py` | Global hotkey `Ctrl+Shift+J` via `ctypes` `RegisterHotKey` | Win32 API dari Python, thread daemon, polling flag |
| `jutsucam/app.py` | Loop utama: capture → gesture → (efek aktif? segmentasi + compositing + efek) → vcam + preview | Wiring semua komponen, lazy-loading, alur frame real-time |
| `jutsucam/__main__.py` | Entry point `python -m jutsucam`, parsing argumen CLI | `argparse`, shutdown bersih (`KeyboardInterrupt`) |
| `scripts/download_models.py` | Unduh aset model MediaPipe (idempoten, ada progress) | `urllib.request.urlretrieve`, skrip setup idempoten, path relatif ke repo |
| `tests/` | Unit test ringan tanpa kamera: config, state machine, gesture math, smoothing, clean plate, bulu, compositor, preview | Testing logika murni dengan data sintetis |
| `docs/TESTING.md` | Catatan uji manual end-to-end + angka fps/latency terukur + hasil tuning | Cara memverifikasi pipeline real-time dan mendokumentasikan hasil ukur |

Urutan baca yang disarankan kalau tujuanmu belajar: `config.py` → `state.py` →
`gestures.py` → `segmentation.py` → `cleanplate.py` → `compositor.py` →
`effects/` → `app.py`.

---

## Menjalankan test

```powershell
python -m pytest -v
```

Test tidak butuh kamera maupun OBS Virtual Camera. Beberapa test butuh file
model di `models/` (jalankan `python scripts/download_models.py` dulu).
