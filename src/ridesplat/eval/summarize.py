"""Collect each scene's metrics.json into one table, next to the paper's RIDE-Splat numbers.

    python -m ridesplat.eval.summarize output
"""
import json
import os
import sys

# RIDE-Splat rows of the paper's per-scene tables (PSNR, SSIM, LPIPS), keyed by dataset folder.
PAPER = {"rs1": ("Leesburg", 16.03, 0.6070, 0.5712),
         "rs2": ("Martin", 20.18, 0.8420, 0.4025),
         "rs3": ("Reston", 19.21, 0.7794, 0.4880)}


def collect(out_root):
    """[(scene, summary)] for every <out_root>/<scene>/metrics.json, sorted by scene."""
    rows = []
    for scene in sorted(os.listdir(out_root)):
        path = os.path.join(out_root, scene, "metrics.json")
        if os.path.isfile(path):
            with open(path) as f:
                rows.append((scene, json.load(f)["summary"]))
    return rows


def table(rows, paper=PAPER):
    """Per-scene PSNR / SSIM / LPIPS with the paper's numbers alongside, then the mean over scenes."""
    nan = float("nan")
    lines = [f"{'scene':<10} {'n':>3} {'PSNR':>7} {'SSIM':>7} {'LPIPS':>7}   paper: PSNR / SSIM / LPIPS"]
    for scene, s in rows:
        ref = paper.get(scene)
        ref_txt = f"{ref[0]:<9} {ref[1]:.2f} / {ref[2]:.4f} / {ref[3]:.4f}" if ref else ""
        lines.append(f"{scene:<10} {s['n']:>3} {s['PSNR']:>7.2f} {s['SSIM']:>7.4f} "
                     f"{s.get('LPIPS', nan):>7.4f}   {ref_txt}".rstrip())
    mean = {k: sum(s.get(k, nan) for _, s in rows) / len(rows) for k in ("PSNR", "SSIM", "LPIPS")}
    lines.append(f"{'mean':<10} {'':>3} {mean['PSNR']:>7.2f} {mean['SSIM']:>7.4f} {mean['LPIPS']:>7.4f}")
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out_root = argv[0] if argv else "output"
    rows = collect(out_root)
    if not rows:
        sys.exit(f"No */metrics.json under {out_root}.")
    print(table(rows))


if __name__ == "__main__":
    main()
