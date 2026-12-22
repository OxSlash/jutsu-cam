from pathlib import Path

from jutsucam.config import load_config, Config, DEFAULT_CONFIG_PATH


def test_load_config_defaults(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(
        "[camera]\nwidth = 1280\nheight = 720\nfps = 30\nindex = 0\n", encoding="utf-8"
    )
    cfg = load_config(str(p))
    assert isinstance(cfg, Config)
    assert cfg.camera_width == 1280
    assert cfg.gesture_hold_ms == 600


def test_load_config_overrides(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text("[gesture]\nhold_ms = 800\n[camera]\nwidth = 640\n", encoding="utf-8")
    cfg = load_config(str(p))
    assert cfg.gesture_hold_ms == 800
    assert cfg.camera_width == 640


def test_load_config_missing_file_returns_defaults(tmp_path):
    cfg = load_config(str(tmp_path / "missing.toml"))
    assert cfg == Config()


def test_load_config_all_sections_round_trip(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(
        """
[gesture]
hold_ms = 750
confidence_min = 0.75
release_grace_ms = 200

[charge]
duration_ms = 1200

[effect]
vanish_ms = 1000
appear_ms = 450

[effect.feather]
count = 180
size = [8, 20]

[effect.crow]
count = 12
size = [30, 60]

[camera]
index = 2
width = 1920
height = 1080
fps = 60
process_scale = 0.5

[hotkey]
global = "ctrl+alt+k"

[cleanplate]
calibration_frames = 60
path = "plate_lain.npy"
motion_cancel_threshold = 20.5
person_fraction_max = 0.08

[dev]
show_landmarks = true
""",
        encoding="utf-8",
    )
    cfg = load_config(str(p))
    assert cfg.gesture_hold_ms == 750
    assert cfg.gesture_confidence_min == 0.75
    assert cfg.gesture_release_grace_ms == 200
    assert cfg.charge_duration_ms == 1200
    assert cfg.feather_count == 180
    assert cfg.feather_size_min == 8
    assert cfg.feather_size_max == 20
    assert cfg.crow_count == 12
    assert cfg.crow_size_min == 30
    assert cfg.crow_size_max == 60
    assert cfg.vanish_ms == 1000
    assert cfg.appear_ms == 450
    assert cfg.camera_index == 2
    assert cfg.camera_width == 1920
    assert cfg.camera_height == 1080
    assert cfg.camera_fps == 60
    assert cfg.camera_process_scale == 0.5
    assert cfg.hotkey_global == "ctrl+alt+k"
    assert cfg.calibration_frames == 60
    assert cfg.cleanplate_path == "plate_lain.npy"
    assert cfg.motion_cancel_threshold == 20.5
    assert cfg.person_fraction_max == 0.08
    assert cfg.show_landmarks is True


def test_load_config_bad_feather_size_ignored(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(
        "[effect.feather]\ncount = 100\nsize = [6, 14, 30]\n", encoding="utf-8"
    )
    cfg = load_config(str(p))
    assert cfg.feather_count == 100
    assert cfg.feather_size_min == 10
    assert cfg.feather_size_max == 30


def test_load_config_default_path_is_package_root_config_toml():
    assert DEFAULT_CONFIG_PATH.name == "config.toml"
    assert DEFAULT_CONFIG_PATH.parent == Path(__file__).resolve().parents[1]
    assert DEFAULT_CONFIG_PATH.is_file()
    assert load_config() == load_config(str(DEFAULT_CONFIG_PATH))


def test_repo_config_toml_matches_spec_defaults():
    assert load_config() == Config()


def test_crow_defaults_are_dense_enough_for_720p():
    cfg = Config()
    assert cfg.crow_count >= 28
    assert cfg.crow_size_max - cfg.crow_size_min >= 40


def test_motion_cancel_is_disabled_by_default():
    assert Config().motion_cancel_enabled is False


def test_load_config_reads_motion_cancel_enabled(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text("[cleanplate]\nmotion_cancel_enabled = true\n", encoding="utf-8")
    assert load_config(str(p)).motion_cancel_enabled is True