from pathlib import Path

import pytest

from neurites.config import NeuritesConfig, load_config


def test_defaults_when_section_absent(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text("random_seed: 42\n")
    cfg = load_config(p)
    assert isinstance(cfg, NeuritesConfig)
    assert cfg.io.scale == 0.5
    assert cfg.tile.core_um == 1000.0 and cfg.tile.halo_um == 300.0
    assert cfg.soma.min_diam_um == 8.0 and cfg.soma.max_diam_um == 20.0
    assert cfg.stats.min_neurons == 10


def test_override_and_tuple(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text("neurites:\n  io: {scale: 0.25}\n  neurite: {sigmas_um: [1.0, 2.0]}\n")
    cfg = load_config(p)
    assert cfg.io.scale == 0.25
    assert cfg.neurite.sigmas_um == (1.0, 2.0)
    assert cfg.tile.core_um == 1000.0          # untouched default


def test_unknown_key_rejected(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text("neurites:\n  soma: {min_diameter: 8}\n")
    with pytest.raises(ValueError, match="min_diameter"):
        load_config(p)


def test_repo_config_has_section():
    cfg = load_config()
    assert cfg.assign.method in ("geodesic", "flat")
