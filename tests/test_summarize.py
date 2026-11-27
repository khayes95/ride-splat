import json
import os
import re

import pytest

from ridesplat.backbone import REPO_ROOT
from ridesplat.eval import summarize


def write_metrics(root, scene, psnr, ssim, lpips=None):
    os.makedirs(root / scene)
    summary = {"n": 28, "PSNR": psnr, "SSIM": ssim}
    if lpips is not None:
        summary["LPIPS"] = lpips
    (root / scene / "metrics.json").write_text(json.dumps({"summary": summary, "per_frame": []}))


def test_table_lists_scenes_beside_the_paper_and_a_mean(tmp_path):
    write_metrics(tmp_path, "rs2", 20.32, 0.8422, 0.4011)
    write_metrics(tmp_path, "rs1", 16.00, 0.6000, 0.5701)
    os.makedirs(tmp_path / "unfinished")
    rows = summarize.collect(str(tmp_path))
    assert [scene for scene, _ in rows] == ["rs1", "rs2"]
    lines = summarize.table(rows).splitlines()
    assert "Martin" in lines[2] and "20.32" in lines[2] and "20.18 / 0.8420 / 0.4025" in lines[2]
    assert lines[-1].split()[:4] == ["mean", "18.16", "0.7211", "0.4856"]


def test_missing_lpips_shows_as_nan(tmp_path):
    write_metrics(tmp_path, "custom", 25.0, 0.9)
    text = summarize.table(summarize.collect(str(tmp_path)))
    assert "nan" in text.splitlines()[1] and "paper" not in text.splitlines()[1]


def test_no_results_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        summarize.main([str(tmp_path)])


def test_reproduction_script_covers_every_paper_scene():
    with open(os.path.join(REPO_ROOT, "scripts", "reproduce_ridesplat_dataset.sh")) as f:
        scenes = re.search(r"for scene in ([\w ]+); do", f.read()).group(1).split()
    assert scenes == sorted(summarize.PAPER)
