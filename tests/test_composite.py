import json

import numpy as np
from PIL import Image

from ridesplat.data import composite as cp


def test_composite_is_attenuated_scene_plus_reflection():
    T = np.full((2, 3, 3), 0.5, dtype=np.float32)
    phi = np.array([[0.0, 0.5, 1.0]] * 2, dtype=np.float32)
    refl = np.full((2, 3, 3), 0.2, dtype=np.float32)
    out = cp.composite(T, phi, refl)
    assert np.allclose(out[0, :, 0], [0.7, 0.45, 0.2])
    assert cp.composite(np.ones_like(T), np.zeros_like(phi), refl).max() == 1.0      # clipped


def test_footprint_sits_on_the_windshield_sides():
    phi = cp.footprint_synthetic((40, 100), strength=0.6)
    assert phi[:, :5].mean() > 0.4 and phi[:, 45:55].max() < 0.02
    assert phi.max() <= 0.6 + 1e-6


def test_footprint_from_a_mask(tmp_path):
    mask = np.zeros((40, 100), dtype=np.uint8)
    mask[:, 70:] = 38                                  # any nonzero value marks reflection
    Image.fromarray(mask).save(tmp_path / "mask.png")
    phi = cp.footprint_from_mask(str(tmp_path / "mask.png"), (40, 100), strength=0.5)
    assert phi[:, 85:].min() > 0.45 and phi[:, :50].max() == 0.0


def test_static_reflection_is_identical_in_every_frame():
    obs = cp.reflection_wash((20, 30), seed=1)
    support = np.ones((20, 30, 1), dtype=np.float32)
    first = cp.reflection_for_frame(obs, support, 0, 0.0)
    assert all(np.array_equal(first, cp.reflection_for_frame(obs, support, i, 0.0)) for i in range(5))


def test_drift_slides_the_reflection_under_a_fixed_footprint():
    obs = cp.reflection_wash((20, 30), seed=1)
    support = np.linspace(0, 1, 30, dtype=np.float32)[None, :, None].repeat(20, axis=0)
    r3 = cp.reflection_for_frame(obs, support, 3, 0.5)          # 1.5 px rounds to 2
    assert np.allclose(r3, np.roll(obs, 2, axis=1) * support)


def test_build_writes_inputs_targets_and_manifest(tmp_path):
    clean = tmp_path / "clean"
    clean.mkdir()
    rng = np.random.default_rng(0)
    for i in range(3):
        Image.fromarray(rng.integers(0, 256, (24, 64, 3), dtype=np.uint8)).save(clean / f"train_r{i:05d}.png")
    out = tmp_path / "out"
    manifest = cp.build(str(clean), str(out), strength=0.6, drift=1.0)

    assert manifest["drift_px_per_frame"] == 1.0 and len(manifest["frames"]) == 3
    assert json.loads((out / "manifest.json").read_text())["size"] == [24, 64]
    for name in manifest["frames"]:
        assert np.array_equal(np.asarray(Image.open(out / "gt" / name)), np.asarray(Image.open(clean / name)))
        I = np.asarray(Image.open(out / "input" / name)).astype(int)
        T = np.asarray(Image.open(clean / name)).astype(int)
        assert np.abs(I - T)[:, 28:36].max() <= 1 and np.abs(I - T)[:, :4].mean() > 10
    assert (out / "phi.png").is_file()
