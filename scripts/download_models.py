from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

MODELS: list[tuple[str, str]] = [
    (
        "hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
    ),
    (
        "selfie_segmenter_landscape.tflite",
        "https://huggingface.co/litert-community/"
        "MediaPipe-ImageSegmenter-Selfie-Landscape/resolve/main/"
        "selfie_segmenter_landscape.tflite",
    ),
]


def _human_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes} B"


def _download(url: str, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".part")
    last_pct = -1

    def _report(block_num: int, block_size: int, total_size: int) -> None:
        nonlocal last_pct
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = downloaded * 100 // total_size
        if pct >= last_pct + 10 or pct == 100:
            last_pct = pct
            print(
                f"    {pct:3d}% ({_human_size(downloaded)} / "
                f"{_human_size(total_size)})",
                flush=True,
            )

    try:
        urllib.request.urlretrieve(url, tmp, reporthook=_report)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def download_all(
    models_dir: Path = MODELS_DIR,
    models: list[tuple[str, str]] | None = None,
) -> int:
    targets = MODELS if models is None else models
    models_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in targets:
        dest = models_dir / filename
        if dest.is_file() and dest.stat().st_size > 0:
            print(f"[skip] {filename} sudah ada ({_human_size(dest.stat().st_size)})")
            continue

        print(f"[unduh] {filename}")
        try:
            _download(url, dest)
        except OSError as exc:
            print(f"[gagal] {filename}: {exc}", file=sys.stderr)
            return 1
        print(f"[ok] {filename} ({_human_size(dest.stat().st_size)})")

    return 0


def main() -> int:
    print(f"Folder model: {MODELS_DIR}")
    code = download_all()
    if code == 0:
        print("Semua model siap.")
    return code


if __name__ == "__main__":
    sys.exit(main())
