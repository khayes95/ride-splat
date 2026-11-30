import json
import os
import struct

import numpy as np
import pytest
from PIL import Image

from ridesplat.eval import drift_sweep


def clean_scene(root, n_train=3, n_eval=2):
    scene = root / "clean"
    names = []
    rng = np.random.default_rng(0)
    for split, prefix, n in (("train", "train_r", n_train), ("eval", "eval_c", n_eval)):
        (scene / split).mkdir(parents=True)
        for i in range(n):
            name = f"{prefix}{i:05d}.png"
            Image.fromarray(rng.integers(0, 256, (24, 64, 3), dtype=np.uint8)).save(scene / split / name)
            names.append(name)
    (scene / "sparse" / "0").mkdir(parents=True)
    with open(scene / "sparse" / "0" / "images.bin", "wb") as f:              # COLMAP image names only
        f.write(struct.pack("<Q", len(names)))
        for i, name in enumerate(names):
            f.write(struct.pack("<i", i + 1) + b"\0" * 56 + struct.pack("<i", 1) + name.encode() + b"\x00")
            f.write(struct.pack("<Q", 0))
    return scene


def test_level_tags():
    assert [drift_sweep.level_tag(d) for d in (0.0, 0.15, 0.5, 1.0, 1.2)] == [
        "d0p0", "d0p15", "d0p5", "d1p0", "d1p2"]


def test_level_scene_has_reflective_training_frames_and_clean_held_out_frames(tmp_path):
    clean = clean_scene(tmp_path)
    out = tmp_path / "d0p5"
    out.mkdir()
    drift_sweep.make_scene(str(clean), str(out), 0.5)
    assert sorted(os.listdir(out / "images")) == sorted(os.listdir(clean / "train") + os.listdir(clean / "eval"))
    a = np.asarray(Image.open(out / "train" / "train_r00000.png")).astype(int)
    b = np.asarray(Image.open(clean / "train" / "train_r00000.png")).astype(int)
    assert np.abs(a - b)[:, :4].mean() > 10                                   # reflection on the sides
    assert np.array_equal(np.asarray(Image.open(out / "images" / "eval_c00000.png")),
                          np.asarray(Image.open(clean / "eval" / "eval_c00000.png")))
    assert json.loads((out / "composite.json").read_text())["drift_px_per_frame"] == 0.5
    assert not (out / "_composite").exists()


def test_jpeg_training_frames_are_refused(tmp_path):
    clean = clean_scene(tmp_path)
    Image.new("RGB", (64, 24)).save(clean / "train" / "train_r00009.jpg")
    with pytest.raises(SystemExit, match="PNG"):
        drift_sweep.make_scene(str(clean), str(tmp_path / "x"), 0.0)


def test_sweep_builds_runs_and_tabulates(tmp_path, monkeypatch, capsys):
    clean = clean_scene(tmp_path)
    out = tmp_path / "sweep"
    calls = []

    def fake_run(scene, model_path, extra):
        calls.append((scene, extra))
        os.makedirs(model_path)
        summary = {"n": 2, "PSNR": 25.0 - len(calls), "SSIM": 0.9, "LPIPS": 0.4}
        with open(os.path.join(model_path, "metrics.json"), "w") as f:
            json.dump({"summary": summary}, f)

    monkeypatch.setattr(drift_sweep, "run_level", fake_run)
    argv = ["--scene", str(clean), "--out", str(out), "--levels", "0", "1.2", "--smoke_test"]
    drift_sweep.main(argv)
    assert [os.path.basename(s) for s, _ in calls] == ["d0p0", "d1p2"]
    assert calls[0][1] == ["--smoke_test"]
    rows = capsys.readouterr().out.strip().splitlines()[-2:]
    assert rows[0].split() == ["0", "24.00", "0.9000", "0.4000"] and rows[1].split()[1] == "23.00"

    drift_sweep.main(argv)                                                    # finished levels are skipped
    assert len(calls) == 2


def test_table_marks_missing_levels(tmp_path):
    assert drift_sweep.table([0.3], str(tmp_path)).splitlines()[1].split() == ["0.3", "-", "-", "-"]
