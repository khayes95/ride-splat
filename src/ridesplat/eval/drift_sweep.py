"""Drifting-reflection stress test: one composited scene per drift level, RIDE-Splat on each, and a
table of held-out scores against drift.

Starts from a clean COLMAP scene laid out like the RIDE-Splat Dataset (train/ and eval/ frames and
sparse/0). Each level gets a scene whose training frames carry a reflection drifting at that many
pixels per frame (ridesplat.data.composite); the held-out frames stay clean and the COLMAP model is
shared, so only the reflection changes between levels.

    python -m ridesplat.eval.drift_sweep --scene <clean scene> --out output/drift

The default levels and strength are the ones used for the drift experiment in the paper. Finished
levels are skipped, so rerunning resumes the sweep.
"""
import json
import os
import shutil
import subprocess
import sys
from argparse import ArgumentParser

from ridesplat.backbone import REPO_ROOT
from ridesplat.data.composite import build
from ridesplat.data.prepare import prepare_scene

LEVELS = (0.0, 0.15, 0.3, 0.5, 0.8, 1.2)
STRENGTH = 0.6


def level_tag(drift):
    """0.15 -> 'd0p15': a folder name for a drift level."""
    return "d" + f"{drift:g}".replace(".", "p") + ("p0" if float(drift).is_integer() else "")


def make_scene(clean_scene, out_scene, drift, strength=STRENGTH, seed=0):
    """A copy of clean_scene whose train/ frames carry a reflection drifting at `drift` px/frame."""
    train = os.path.join(clean_scene, "train")
    bad = [f for f in os.listdir(train) if not f.lower().endswith(".png")]
    if bad:
        sys.exit(f"{train}: composited frames are written as PNG, so training frames must be PNG "
                 f"to keep their COLMAP names; found e.g. {bad[:3]}")
    work = os.path.join(out_scene, "_composite")
    build(train, work, strength=strength, drift=drift, seed=seed)
    os.replace(os.path.join(work, "input"), os.path.join(out_scene, "train"))
    os.replace(os.path.join(work, "manifest.json"), os.path.join(out_scene, "composite.json"))
    shutil.rmtree(work)
    for sub in ("eval", "sparse"):
        os.symlink(os.path.abspath(os.path.join(clean_scene, sub)), os.path.join(out_scene, sub))
    prepare_scene(out_scene)


def run_level(scene, model_path, extra):
    cmd = [sys.executable, os.path.join(REPO_ROOT, "run_ridesplat.py"), "-s", scene, "-m", model_path,
           "--gt", os.path.join(scene, "eval")] + extra
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def table(levels, out_root):
    """Held-out PSNR / SSIM / LPIPS per drift level; '-' where a level has no results yet."""
    lines = [f"{'drift px/frame':>14} {'PSNR':>7} {'SSIM':>7} {'LPIPS':>7}"]
    for d in levels:
        path = os.path.join(out_root, "runs", level_tag(d), "metrics.json")
        if not os.path.isfile(path):
            lines.append(f"{d:>14g} {'-':>7} {'-':>7} {'-':>7}")
            continue
        with open(path) as f:
            s = json.load(f)["summary"]
        lines.append(f"{d:>14g} {s['PSNR']:>7.2f} {s['SSIM']:>7.4f} {s.get('LPIPS', float('nan')):>7.4f}")
    return "\n".join(lines)


def main(argv=None):
    ap = ArgumentParser(description="RIDE-Splat under a reflection that drifts across frames")
    ap.add_argument("--scene", required=True, help="clean scene with train/, eval/ and sparse/0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", type=float, nargs="+", default=list(LEVELS), help="drift, px per frame")
    ap.add_argument("--strength", type=float, default=STRENGTH, help="peak reflection opacity")
    ap.add_argument("--seed", type=int, default=0, help="same reflection content at every level")
    ap.add_argument("--build_only", action="store_true", help="make the scenes without training")
    args, extra = ap.parse_known_args(argv)        # anything else goes to run_ridesplat.py

    for d in args.levels:
        scene = os.path.join(args.out, "scenes", level_tag(d))
        if not os.path.isdir(os.path.join(scene, "images")):
            shutil.rmtree(scene, ignore_errors=True)
            os.makedirs(scene)
            make_scene(args.scene, scene, d, args.strength, args.seed)
        if not args.build_only:
            run = os.path.join(args.out, "runs", level_tag(d))
            if not os.path.isfile(os.path.join(run, "metrics.json")):
                run_level(scene, run, extra)
    print(table(args.levels, args.out))


if __name__ == "__main__":
    main()
