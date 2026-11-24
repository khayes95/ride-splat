"""Composite a windshield reflection onto clean frames, optionally drifting from frame to frame.

Builds paired data for the drifting-reflection stress test. The clean frames T are the targets, and
the inputs follow the thin-occluder image formation that DC-Gaussian fits,

    I_i = (1 - phi) * T_i + shift(I_o, i * drift) * phi / max(phi)

phi is a fixed, soft opacity footprint on the left and right sides of the windshield (or one derived
from a mask) and I_o a low-frequency reflection: a blurred cabin image, or a smooth random wash. With
drift 0 the reflection is identical in every frame, which is what RIDE-Splat assumes; drift > 0
slides I_o sideways by that many pixels per frame, breaking the assumption by a controlled amount.

    python -m ridesplat.data.composite --clean <frames> --out <dir> --strength 0.6 --drift 0.5

Writes input/ (reflective frames), gt/ (the clean frames), phi.png and manifest.json. Frames are
processed in name order, which is drive order for our scenes.
"""
import json
import os
import shutil
import sys
from argparse import ArgumentParser

import numpy as np
from PIL import Image, ImageFilter

IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def list_images(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS))


def load_rgb(path, size=None):
    """RGB float32 [H,W,3] in [0,1], resized (bicubic) to size = (H, W) if given."""
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != (size[1], size[0]):
        im = im.resize((size[1], size[0]), Image.BICUBIC)
    return np.asarray(im, dtype=np.float32) / 255.0


def save01(a, path):
    """Save a float image in [0,1] ([H,W] or [H,W,3]) as an 8-bit PNG."""
    Image.fromarray((np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(path)


def blur01(a, radius):
    """Gaussian blur of a float image in [0,1] ([H,W] or [H,W,3]) at 8-bit precision."""
    if radius <= 0:
        return a
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32) / 255.0


def footprint_synthetic(hw, strength=0.35, side_frac=0.22, feather=6.0):
    """Soft opacity phi [H,W]: two lobes hugging the left and right edges, peaking at `strength` and
    falling to zero `side_frac` of the width in from each edge."""
    H, W = hw
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :].repeat(H, axis=0)
    side = np.clip(1.0 - np.minimum(x, 1.0 - x) / max(side_frac, 1e-6), 0.0, 1.0) ** 1.5
    return np.clip(blur01(strength * side, feather), 0.0, 1.0)


def footprint_from_mask(path, hw, strength=0.35, feather=6.0):
    """Soft opacity phi [H,W] from a reflection mask (nonzero = reflection), feathered and scaled."""
    H, W = hw
    mask = (np.asarray(Image.open(path).convert("L").resize((W, H), Image.NEAREST)) > 0).astype(np.float32)
    return np.clip(blur01(mask, feather) * strength, 0.0, 1.0)


def reflection_wash(hw, interior=None, blur=12.0, strength=0.4, seed=0):
    """Low-frequency reflection content I_o [H,W,3]: a blurred cabin image if `interior` is given,
    otherwise a smooth random color wash, scaled by `strength`."""
    H, W = hw
    if interior:
        obs = blur01(load_rgb(interior, (H, W)), blur)
    else:
        small = np.random.RandomState(seed).rand(4, 6, 3).astype(np.float32)
        im = Image.fromarray((small * 255 + 0.5).astype(np.uint8)).resize((W, H), Image.BICUBIC)
        obs = blur01(np.asarray(im, dtype=np.float32) / 255.0, max(blur, 8.0))
    return np.clip(obs * strength, 0.0, 1.0)


def shift(a, dx):
    """Translate an image right by dx pixels (rounded), wrapping around. The wash is smooth, and the
    footprint is zero mid-image, so the wrapped seam does not show."""
    return np.roll(a, int(round(dx)), axis=1)


def reflection_for_frame(obs, support, i, drift):
    """The additive reflection in frame i: I_o slid by i * drift pixels, limited to the footprint."""
    return np.clip((shift(obs, drift * i) if drift else obs) * support, 0.0, 1.0)


def composite(T, phi, reflection):
    """I = (1 - phi) * T + reflection, clipped to [0,1]."""
    return np.clip((1.0 - phi[:, :, None]) * T + reflection, 0.0, 1.0)


def build(clean_dir, out_dir, strength=0.35, drift=0.0, mask=None, interior=None, side_frac=0.22,
          feather=6.0, obs_blur=12.0, obs_strength=0.4, seed=0, limit=None):
    """Composite every frame in clean_dir into out_dir; returns the manifest that is also written."""
    files = list_images(clean_dir)[:limit]
    if not files:
        sys.exit(f"No images in {clean_dir}.")
    H, W = load_rgb(os.path.join(clean_dir, files[0])).shape[:2]
    phi = (footprint_from_mask(mask, (H, W), strength, feather) if mask
           else footprint_synthetic((H, W), strength, side_frac, feather))
    obs = reflection_wash((H, W), interior, obs_blur, obs_strength, seed)
    support = np.clip(phi / max(float(phi.max()), 1e-6), 0.0, 1.0)[:, :, None]

    for sub in ("input", "gt"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    save01(phi, os.path.join(out_dir, "phi.png"))
    for i, name in enumerate(files):
        T = load_rgb(os.path.join(clean_dir, name), (H, W))
        I = composite(T, phi, reflection_for_frame(obs, support, i, drift))
        save01(I, os.path.join(out_dir, "input", os.path.splitext(name)[0] + ".png"))
        shutil.copy2(os.path.join(clean_dir, name), os.path.join(out_dir, "gt", name))

    manifest = {"clean_dir": os.path.abspath(clean_dir), "frames": files, "size": [H, W],
                "strength": strength, "drift_px_per_frame": drift, "mask": mask, "interior": interior,
                "side_frac": side_frac, "feather": feather, "obs_blur": obs_blur,
                "obs_strength": obs_strength, "seed": seed}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[composite] {len(files)} frames, strength {strength}, drift {drift} px/frame -> {out_dir}")
    return manifest


def main(argv=None):
    ap = ArgumentParser(description="Composite a (drifting) windshield reflection onto clean frames")
    ap.add_argument("--clean", required=True, help="folder of clean frames")
    ap.add_argument("--out", required=True)
    ap.add_argument("--strength", type=float, default=0.35, help="peak opacity of the footprint phi")
    ap.add_argument("--drift", type=float, default=0.0, help="reflection drift in pixels per frame")
    ap.add_argument("--mask", default=None, help="reflection mask to shape phi (default: side lobes)")
    ap.add_argument("--interior", default=None, help="cabin image to blur into I_o (default: a wash)")
    ap.add_argument("--side_frac", type=float, default=0.22)
    ap.add_argument("--feather", type=float, default=6.0)
    ap.add_argument("--obs_blur", type=float, default=12.0)
    ap.add_argument("--obs_strength", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N frames")
    a = ap.parse_args(argv)
    build(a.clean, a.out, a.strength, a.drift, a.mask, a.interior, a.side_frac, a.feather, a.obs_blur,
          a.obs_strength, a.seed, a.limit)


if __name__ == "__main__":
    main()
