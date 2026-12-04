#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a full sRGB ASTC 4x4 KTX1 chain from each authenticated PNG."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
KTX1 = b"\xabKTX 11\xbb\r\n\x1a\n"


def srgb_mip(rgb):
    """Average spherical texel areas in linear light, retaining texel-center phase."""
    height, width = rgb.shape[:2]
    h, w = max(1, height // 2), max(1, width // 2)
    values = rgb.astype(np.float32) / 255
    linear = np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)
    weights = np.sin((np.arange(height) + 0.5) * np.pi / height).astype(np.float32)
    summed = (linear * weights[:, None, None]).reshape(h, height // h, w, width // w, 3).sum(axis=(1, 3))
    mean = summed / (weights.reshape(h, height // h).sum(axis=1)[:, None, None] * (width // w))
    encoded = np.where(mean <= 0.0031308, 12.92 * mean, 1.055 * mean ** (1 / 2.4) - 0.055)
    return np.clip(np.rint(encoded * 255), 0, 255).astype(np.uint8)


def bake(name, output, threads, quality_log):
    source = ROOT / "environments" / name
    manifest = json.loads((source / "environment.json").read_bytes())
    texture = manifest["texture"]
    png = source / texture["file"]
    if hashlib.sha256(png.read_bytes()).hexdigest() != texture["sha256"]:
        raise ValueError("Mismatch with source panorama digest: " + name)
    width, height = texture["width"], texture["height"]
    if width != 2 * height or width & (width - 1):
        raise ValueError("Expected a power-of-two equirectangular panorama")
    dest = output / name
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "panorama-astc4x4.ktx"
    rgb = np.asarray(Image.open(png).convert("RGB"))
    if rgb.shape[:2] != (height, width):
        raise ValueError("Source image dimensions disagree with the manifest")
    lo = np.full(3, 255, dtype=np.uint8)
    hi = np.zeros(3, dtype=np.uint8)
    with tempfile.TemporaryDirectory(dir=dest) as work, target.open("wb") as out:
        # KTX 1.1 little-endian, GL_COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR.
        out.write(KTX1 + struct.pack("<13I", 0x04030201, 0, 1, 0, 0x93D0, 0x1908,
                                     width, height, 0, 0, 1, width.bit_length(), 0))
        tile = Path(work) / "level.png"
        block = Path(work) / "level.astc"
        decoded = Path(work) / "decoded.png"
        for level in range(width.bit_length()):
            h, w = rgb.shape[:2]
            Image.fromarray(rgb).save(tile, compress_level=1)
            subprocess.run(["astcenc", "-cs", tile, block, "4x4", "-thorough", "-j", str(threads),
                            "-silent"], check=True)
            data = block.read_bytes()
            if len(data) != 16 + 16 * ((w + 3) // 4) * ((h + 3) // 4):
                raise ValueError("Unexpected ASTC payload length")
            out.write(struct.pack("<I", len(data) - 16))
            out.write(data[16:])
            subprocess.run(["astcenc", "-ds", block, decoded, "-j", str(threads), "-silent"], check=True)
            recon = np.asarray(Image.open(decoded).convert("RGB"))
            lo = np.minimum(lo, recon.min(axis=(0, 1)))
            hi = np.maximum(hi, recon.max(axis=(0, 1)))
            if quality_log is not None:
                delta = np.abs(rgb.astype(np.int16) - recon)
                error = np.mean(np.square(delta.astype(np.float32)), axis=(0, 1))
                quality_log.append(dict(theme=name, level=level, size=[w, h],
                                        psnr_db=[float(10 * np.log10(255**2 / mse)) if mse else None for mse in error],
                                        max_rgb_error=delta.max(axis=(0, 1)).tolist(),
                                        seam_max_error=int(delta[:, [0, -1]].max()),
                                        polar_max_error=int(delta[[0, -1]].max())))
            if w > 1:
                rgb = srgb_mip(rgb)
    texture["astc_4x4"] = dict(file=target.name, sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                               rgb_min=lo.tolist(), rgb_max=hi.tolist())
    (dest / "environment.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(name, target.stat().st_size, texture["astc_4x4"]["sha256"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--quality-report", type=Path)
    args = cli.parse_args()
    quality = [] if args.quality_report else None
    for name in ("qingkong", "liuxia", "xingye"):
        bake(name, args.output, args.threads, quality)
    if quality is not None:
        args.quality_report.write_text(json.dumps(quality, indent=2) + "\n")


if __name__ == "__main__":
    main()
