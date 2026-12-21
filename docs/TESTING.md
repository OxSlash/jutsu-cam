# JutsuCam — Catatan Pengujian Manual (v1, Karasu Bunshin)

Dokumen ini mencatat hasil pengujian end-to-end dan angka yang terukur di
mesin pengembangan. Jalankan ulang checklist ini setiap kali tuning
`config.toml` atau mengubah pipeline.

## Lingkungan uji

| Item | Nilai |
|---|---|
| OS | Windows 11 |
| Python | 3.13.0 (`.venv`) |
| mediapipe | 1.5.0 (delegate CPU) |
| opencv-contrib-python | 5.1.0.95 |
| numpy | 2.5.5 |
| pyvirtualcam | 0.15.0 (backend OBS Virtual Camera) |
| Kamera | webcam bawaan, capture 640x480 (fallback dari 1280x720) |
| Model | `hand_landmarker.task` (7.8 MB), `selfie_segmenter_landscape.tflite` (250 KB) |

## Angka terukur

Segmentasi person per frame (CPU, `PersonSegmenter.segment`):

| `camera.process_scale` | Resolusi proses | Waktu per frame | Perkiraan fps |
|---|---|---|---|
| 1.0 | 1280x720 | 173 ms | ~6 fps |
| 0.75 | 960x540 | 96 ms | ~10 fps |
| **0.5 (default v1)** | **640x360** | **51 ms** | **~20 fps** |

Keputusan tuning: `camera.process_scale = 0.5`. Capture dan virtual camera
tetap resolusi penuh; hanya segmentasi yang diperkecil lalu mask-nya
di-upscale (`INTER_NEAREST`) ke ukuran frame. Ini turun dari 1.0 sesuai
rencana fallback di design (target minimal 24 fps saat efek aktif).

## Checklist end-to-end

- [ ] `python -m jutsucam --calibrate` → diminta keluar frame, hitung mundur
      3 detik, clean plate tersimpan ke `cleanplate.npy`.
- [ ] Kalibrasi ditolak kalau orang masih di frame (minta ulang, maks 3x).
- [ ] `python -m jutsucam` → preview muncul, HUD `NORMAL`, ~30 fps idle.
- [ ] Idle: frame di-pass-through murni; segmenter tidak di-load (verifikasi
      lewat `app.segmenter is None`).
- [ ] Di Zoom/Discord/Google Meet: pilih "OBS Virtual Camera" → tampil normal.
- [ ] Tahan seal ±0.6 s → flick merah (CHARGING) → lepas → VANISHING
      (±0.8 s) → HIDDEN: di sisi meeting hanya ruangan + bulu jatuh.
- [ ] Tahan seal lagi setelah lepas ±0.6 s → APPEARING (±0.6 s) → NORMAL.
- [ ] Seal ditahan terus tidak memicu transisi balik (one-shot).
- [ ] ESC di preview → NORMAL instan.
- [ ] Ctrl+Shift+J (preview tidak fokus) → NORMAL instan.
- [ ] Geser laptop saat HIDDEN → auto-cancel ke NORMAL.
- [ ] Idle 2 menit → CPU rendah (tidak ada segmentasi).

## Yang sudah terverifikasi otomatis (tanpa kamera)

- 108 unit/integration test pass (`python -m pytest -q`).
- Siklus state penuh dengan webcam nyata + segmenter nyata:
  `NORMAL → CHARGING → VANISHING → HIDDEN` (transisi teramati pada 78 ms,
  680 ms, 1594 ms, 2455 ms).
- Partikel bulu spawn 168–200 partikel dari siluet, jatuh, fade, habis
  dalam ~2.2 s.
- `VirtualCam` nyata: `device: OBS Virtual Camera`, 30 frame terkirim tanpa
  error.
- Hotkey global `ctrl+shift+j` terdaftar (`register() -> True`) dan
  di-unregister bersih.
- `python -m jutsucam --help` menampilkan `--config`, `--calibrate`,
  `--no-vcam`.

## Belum terverifikasi (butuh tangan manusia di depan kamera)

- Pose seal terdeteksi `True` oleh model asli saat kedua tangan ditangkupkan
  (pengujian webcam otomatis tidak berisi tangan; jalur positif baru
  diverifikasi lewat unit test geometri `is_seal_pose`).
- Kualitas visual siluet dissolve dan bulu dibandingkan video referensi
  `createCode.mp4` — perlu penilaian mata, lalu tuning
  `gesture.hold_ms`, `gesture.confidence_min`, `feather.count`,
  `feather.size`, `vanish_ms` bila perlu.
- Auto-cancel scene-shift dengan gerakan kamera nyata (sudah terbukti
  bekerja saat plate sintetis tidak cocok dengan frame webcam: efek
  dibatalkan).
- Perilaku di aplikasi meeting nyata (Zoom/Discord/Meet).
