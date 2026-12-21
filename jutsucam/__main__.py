from __future__ import annotations

import argparse

from jutsucam.app import JutsuCamApp
from jutsucam.config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jutsucam")
    parser.add_argument("--config", default=None)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--no-vcam", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    app = JutsuCamApp(cfg, enable_vcam=not args.no_vcam)
    try:
        if args.calibrate:
            app.calibrate()
            if app.plate is None:
                print("Kalibrasi tidak menghasilkan clean plate.")
                return 1
            return 0
        app.run()
        if app.plate is None:
            return 1
    except KeyboardInterrupt:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
