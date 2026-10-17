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


def test_pia_includes_the_interhemispheric_surface_by_default(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text("random_seed: 42\n")
    assert load_config(p).pia.interhemispheric is True
    p.write_text("neurites:\n  pia: {interhemispheric: false}\n")
    assert load_config(p).pia.interhemispheric is False


def test_bool_options_reject_strings(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text('neurites:\n  pia: {interhemispheric: "false"}\n')
    with pytest.raises(ValueError, match="interhemispheric"):
        load_config(p)


def test_config_fingerprint_follows_the_settings():
    from dataclasses import replace

    from neurites.config import NeuritesConfig, config_fingerprint
    base = NeuritesConfig()
    assert config_fingerprint(base) == config_fingerprint(NeuritesConfig())
    other = replace(base, pia=replace(base.pia, interhemispheric=False))
    assert config_fingerprint(other) != config_fingerprint(base)


def test_config_fingerprint_follows_the_pia_algorithm(monkeypatch):
    from neurites import pia
    from neurites.config import NeuritesConfig, config_fingerprint
    before = config_fingerprint(NeuritesConfig())
    monkeypatch.setattr(pia, "ALGORITHM", "something-else")
    assert config_fingerprint(NeuritesConfig()) != before
