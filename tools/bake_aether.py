#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bake the six-direction Aether sources and verify the installed theme data."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageFilter, ImageOps, PngImagePlugin

ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = 4096, 2048
COVER_SIZE = (512, 288)
QINGKONG_SHA = "73ad1ce4490fb17505c5ed7c62986a6321de00cf0d736f2864903e418d7f96e8"
# Forward, right and up axes for the row-major source atlas.
DIRECTIONS = (
    ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
    ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ((0, 0, 1), (-1, 0, 0), (0, 1, 0)),
    ((-1, 0, 0), (0, 0, -1), (0, 1, 0)),
    ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
)
FOV = 110
HALF_EXTENT = math.tan(math.radians(FOV / 2))
SRGB = np.arange(256, dtype=np.float32) / 255
LINEAR = np.where(SRGB <= 0.04045, SRGB / 12.92, ((SRGB + 0.055) / 1.055) ** 2.4)
LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_srgb(image, path):
    tags = PngImagePlugin.PngInfo()
    tags.add(b"sRGB", b"\x00")
    image.save(path, pnginfo=tags, compress_level=9)


def smoothstep(low, high, value):
    weight = np.clip((value - low) / (high - low), 0, 1)
    return weight * weight * (3 - 2 * weight)


def angular_feather(projection):
    # Start the overlap well inside each source's 55° half field. The
    # quintic window has zero slope and curvature at both ends.
    t = np.clip((0.98 - np.abs(projection)) / (0.98 - 0.52), 0, 1)
    return t ** 3 * (10 + t * (-15 + 6 * t))


def read_atlas(path):
    with Image.open(path) as image:
        tile = image.width // 3
        require(image.width == 3 * tile and image.height == 2 * tile and tile >= 256,
                f"{path.name} must be a gapless 3×2 grid of square views")
        faces = []
        for index in range(6):
            x = index % 3 * tile
            y = index // 3 * tile
            # The supplied atlases have a one-pixel grid line on cell edges.
            crop = image.crop((x + 2, y + 2, x + tile - 2, y + tile - 2)).convert("RGB")
            faces.append(LINEAR[np.asarray(crop)])
        return np.stack(faces)


def bilinear(image, x, y):
    x = np.clip(x, 0, 1) * (image.shape[1] - 1)
    y = np.clip(y, 0, 1) * (image.shape[0] - 1)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    x1 = np.minimum(x0 + 1, image.shape[1] - 1)
    y1 = np.minimum(y0 + 1, image.shape[0] - 1)
    tx = (x - x0).astype(np.float32)[..., None]
    ty = (y - y0).astype(np.float32)[..., None]
    top = image[y0, x0] * (1 - tx) + image[y0, x1] * tx
    bottom = image[y1, x0] * (1 - tx) + image[y1, x1] * tx
    return top * (1 - ty) + bottom * ty


def limit_angular_gradient(image, step, wrap):
    """Midpoint of lower/upper Lipschitz envelopes along the first axis."""
    if wrap:
        # One full ring on either side gives the U seam the same neighbours.
        length = len(image)
        image = np.concatenate([image, image, image])
    ramp = np.arange(len(image), dtype=np.float32)[:, None, None] * step
    low = np.minimum(np.minimum.accumulate(image - ramp, axis=0) + ramp,
                     np.minimum.accumulate((image + ramp)[::-1], axis=0)[::-1] - ramp)
    high = np.maximum(np.maximum.accumulate(image + ramp, axis=0) - ramp,
                      np.maximum.accumulate((image - ramp)[::-1], axis=0)[::-1] + ramp)
    result = (low + high) * 0.5
    return result[length:2*length] if wrap else result


def night_field(pixels):
    # Filter both angular axes. Horizontal-only exposure matching smears
    # mountain ridges across the sky. Padding makes every filter periodic at U=0.
    padded = Image.fromarray(np.pad(np.rint(pixels).astype(np.uint8),
                                    ((0, 0), (224, 224), (0, 0)), mode="wrap"))
    def band(radius):
        return np.asarray(padded.filter(ImageFilter.GaussianBlur(radius)),
                          np.float32)[:, 224:-224]
    fine, middle, broad = band(2.5), band(19.), band(63.)
    field = broad * 0.36 + middle * 0.13 + np.array([4., 4., 8.], np.float32)
    field += 1.7 * np.tanh((fine - middle) / 8.)
    # Local extrema in fast yaw sweeps are attenuated at the sweep scale.
    stride = round(WIDTH * 180 / (360 * 72))
    for _ in range(4):
        left, right = np.roll(field, stride, axis=1), np.roll(field, -stride, axis=1)
        low, high = np.minimum(left, right), np.maximum(left, right)
        field += (np.maximum(high - field - 6.6, 0.) - np.maximum(field - low - 6.6, 0.)) * 0.5
    return field


def bake_panorama(atlas, theme_id):
    faces = read_atlas(atlas)
    night = theme_id == "aether.xingye"
    longitude = ((np.arange(WIDTH, dtype=np.float32) + 0.5) / WIDTH - 0.5) * 2 * np.pi
    latitude = (0.5 - (np.arange(HEIGHT, dtype=np.float32) + 0.5) / HEIGHT) * np.pi
    result = np.empty((HEIGHT, WIDTH, 3), dtype=np.float32)
    frequency = 2 * np.pi * np.fft.rfftfreq(WIDTH)
    broad = np.exp(-0.5 * (frequency * 42.) ** 2)[None, :, None]
    fine = np.exp(-0.5 * (frequency * 2.5) ** 2)[None, :, None]
    for first in range(0, HEIGHT, 64):
        rows = slice(first, first + 64)
        lat = latitude[rows, None]
        rays = np.stack(np.broadcast_arrays(
            np.cos(lat) * np.sin(longitude), np.sin(lat), -np.cos(lat) * np.cos(longitude)
        ), axis=-1)
        color = np.zeros_like(rays)
        weights = np.zeros(rays.shape[:2], dtype=np.float32)
        for face, (forward, right, up) in zip(faces, DIRECTIONS):
            depth = rays @ np.asarray(forward, np.float32)
            denominator = np.maximum(depth, 1e-5) * HALF_EXTENT
            x = (rays @ np.asarray(right, np.float32)) / denominator
            y = (rays @ np.asarray(up, np.float32)) / denominator
            weight = np.maximum(depth, 0.) ** 2 * angular_feather(x) * angular_feather(y)
            color += bilinear(face, 0.5 + 0.5 * x, 0.5 - 0.5 * y) * weight[..., None]
            weights += weight
        require(np.all(weights > 0), "uncovered atlas directions")
        linear = np.clip(color / weights[..., None], 0, 1)
        srgb = np.where(linear <= 0.0031308, linear * 12.92,
                        1.055 * linear ** (1 / 2.4) - 0.055) * 255
        polar = smoothstep(0.94, 0.9998, np.abs(np.sin(lat)))[..., None]
        srgb += (srgb.mean(axis=1, keepdims=True) - srgb) * polar
        if night:
            result[rows] = srgb
            continue
        # Meter exposure on broad cloud bands. Isolated stars must not set
        # the exposure of an entire row. Retain the authored small features
        # as an achromatic band, preserving the hue continuity across faces.
        spectrum = np.fft.rfft(srgb, axis=1)
        field = np.fft.irfft(spectrum * broad, n=WIDTH, axis=1).astype(np.float32)
        detail = np.fft.irfft(spectrum * fine, n=WIDTH, axis=1).astype(np.float32) - field
        limit = 5.5
        relief = limit * np.tanh((detail @ LUMA) / 10.)[..., None]
        relief = limit_angular_gradient(relief.swapaxes(0, 1), 0.60, True).swapaxes(0, 1)
        result[rows] = limit_angular_gradient(field.swapaxes(0, 1),
                                              0.075, True).swapaxes(0, 1) + relief
    if night:
        result = night_field(result)
        for first in range(0, HEIGHT, 64):
            rows = slice(first, first + 64)
            result[rows] = limit_angular_gradient(result[rows].swapaxes(0, 1), 0.70, True).swapaxes(0, 1)
    for first in range(0, WIDTH, 64):
        cols = slice(first, first + 64)
        result[:, cols] = limit_angular_gradient(result[:, cols], 0.70 if night else 1.8, False)
    return Image.fromarray(np.clip(np.rint(result), 0, 255).astype(np.uint8))


def bake_sky(atlas, directory, theme):
    slug = directory.name
    sky = theme["sky_field"]
    path = directory / sky["file"]
    save_srgb(bake_panorama(atlas, theme["id"]), path)
    with Image.open(atlas) as artwork:
        tile = artwork.width // 3
        front = artwork.crop((2, 2, tile - 2, tile - 2))
        cover_path = directory / theme["cover"]["file"]
        save_srgb(ImageOps.fit(front.convert("RGB"), COVER_SIZE, Image.Resampling.LANCZOS), cover_path)
        theme["cover"]["sha256"] = digest(cover_path)
    sky["sha256"] = digest(path)
    environment = read_json(directory.parent / "qingkong/environment.json")
    environment.update(id=slug, version="1.0.1" if slug == "liuxia" else "1.0.0",
                       name=slug.capitalize(), name_zh_CN=theme["name"])
    environment["texture"].update(file=path.name, sha256=sky["sha256"])
    revision = "imagegen-six-view-linear-stitch-bounded-angular-gradient"
    environment["artwork"].update(
        source_revision=revision,
        source_atlas_sha256=digest(atlas),
        source_atlas_order=["front", "right", "back", "left", "up", "down"],
        stitch_fov_degrees=FOV,
    )
    environment["validation_scope"] = "offline asset and contrast verification"
    write_json(directory / "environment.json", environment)


def bake(src, package):
    for directory in sorted(package.iterdir()):
        if not directory.is_dir():
            continue
        manifest_path = directory / "theme.json"
        theme = read_json(manifest_path)
        slug = directory.name
        cover_source = src / f"{slug}-cover.png"
        with Image.open(cover_source) as image:
            cover = ImageOps.fit(image.convert("RGB"), COVER_SIZE, Image.Resampling.LANCZOS)
        cover_path = directory / theme["cover"]["file"]
        save_srgb(cover, cover_path)
        theme["cover"]["sha256"] = digest(cover_path)
        sky = theme["sky_field"]
        if sky["kind"] == "equirectangular" and slug != "qingkong":
            bake_sky(src / f"{slug}-atlas.png", directory, theme)
        write_json(manifest_path, theme)


def check_digest(path, expected):
    require(digest(path) == expected, f"{path.name} SHA-256 differs from the manifest")


def longitude_continuity(pixels):
    rgb = pixels.astype(np.int16)
    # A 6° chord detects visible short color bands even when interpolation
    # has already limited the difference between neighboring texels.
    radius = round(WIDTH * 3 / 360)
    adjacent = np.abs(np.roll(rgb, -1, axis=1) - rgb).max(axis=-1)
    chord = np.roll(rgb, -radius, axis=1) - np.roll(rgb, radius, axis=1)
    contrast = np.abs(chord).max(axis=-1)
    warmth = np.abs(chord[..., 0] - chord[..., 2])
    half_band = round(WIDTH * 5 / 360)
    boundaries = {}
    for u in (0.125, 0.375, 0.625, 0.875):
        center = round(WIDTH * u)
        band = slice(center - half_band, center + half_band + 1)
        boundaries[str(u)] = {
            "adjacent_max_srgb_codes": int(adjacent[:, band].max()),
            "angle_rgb_max_srgb_codes": int(contrast[:, band].max()),
            "angle_warmth_max_srgb_codes": int(warmth[:, band].max()),
            "angle_warmth_p99_srgb_codes": float(np.quantile(warmth[:, band], 0.99)),
        }
    return {
        "longitude_adjacent_max_srgb_codes": int(adjacent.max()),
        "longitude_6deg_rgb_max_srgb_codes": int(contrast.max()),
        "longitude_6deg_warmth_max_srgb_codes": int(warmth.max()),
        "longitude_internal_boundaries": boundaries,
    }


def check_panorama(path, theme_id):
    with Image.open(path) as image:
        if theme_id == "aether.qingkong" and image.mode == "RGBA":
            require(image.getextrema()[3] == (255, 255), f"{path.name} has transparent texels")
            image = image.convert("RGB")
        require(image.size == (WIDTH, HEIGHT) and image.mode == "RGB",
                f"{path.name} is not {WIDTH}×{HEIGHT} RGB")
        if theme_id != "aether.qingkong":
            require("srgb" in image.info, f"{path.name} has no sRGB PNG marker")
        pixels = np.asarray(image)
    low = LINEAR[pixels.min(axis=(0, 1))].tolist()
    high = LINEAR[pixels.max(axis=(0, 1))].tolist()
    seam = np.abs(pixels[:, 0].astype(np.int16) - pixels[:, -1])
    polar = np.ptp(pixels[[0, -1]], axis=1)
    lat_weight = np.cos((0.5 - (np.arange(HEIGHT) + 0.5) / HEIGHT) * np.pi)
    row_rgb = np.stack([LINEAR[pixels[:, :, c]].mean(axis=1) for c in range(3)], axis=1)
    checks = {
        "seam_max_srgb_codes": int(seam.max()),
        "seam_mean_srgb_codes": float(seam.mean()),
        "pole_max_span_srgb_codes": int(polar.max()),
        "mean_sphere_linear_luma": float(np.average(
            row_rgb @ [0.2126, 0.7152, 0.0722], weights=lat_weight,
        )),
    }
    if theme_id != "aether.qingkong":
        checks.update(longitude_continuity(pixels))
        require(checks["seam_max_srgb_codes"] <= 3, f"{path.name}: discontinuous U seam")
        require(checks["pole_max_span_srgb_codes"] <= 1, f"{path.name}: unstable pole")
        require(checks["longitude_adjacent_max_srgb_codes"] <= 4,
                f"{path.name}: longitudinal texel step exceeds 4 sRGB codes")
        require(checks["longitude_6deg_rgb_max_srgb_codes"] <= 24
                and checks["longitude_6deg_warmth_max_srgb_codes"] <= 32,
                f"{path.name}: full-circle 6° RGB or warmth step exceeds its limit")
        for u, band in checks["longitude_internal_boundaries"].items():
            require(band["adjacent_max_srgb_codes"] <= 3
                    and band["angle_rgb_max_srgb_codes"] <= 18
                    and band["angle_warmth_max_srgb_codes"] <= 26
                    and band["angle_warmth_p99_srgb_codes"] <= 12,
                    f"{path.name}: internal face band near U={u} exceeds its limit: {band}")
    if theme_id == "aether.xingye":
        # A wrapped longitudinal sweep at 180°/s on a 72 Hz display is a
        # reproducible, intentionally fast head-turn proxy at source mip 0.
        luma = pixels @ LUMA
        x_delta = np.abs(luma - np.roll(luma, 1, axis=1))
        y_delta = np.abs(np.diff(luma, axis=0))
        texel_max = float(max(x_delta.max(), y_delta.max()))
        steps = round(WIDTH * 180 / (360 * 72))
        frame_delta = np.abs(luma - np.roll(luma, steps, axis=1))
        frame_p99 = float(np.quantile(frame_delta[::4, ::4], 0.99))
        frame_max = float(frame_delta.max())
        checks.update(texel_luma_delta_max=texel_max,
                      yaw_180deg_s_72hz_luma_delta_p99=frame_p99,
                      yaw_180deg_s_72hz_luma_delta_max=frame_max)
        north_cap = pixels[:HEIGHT // 6].astype(np.int16)
        north_cap_step = int(max(
            np.abs(np.diff(north_cap, axis=0)).max(),
            np.abs(north_cap - np.roll(north_cap, 1, axis=1)).max(),
        ))
        checks["north_cap_adjacent_max_srgb_codes"] = north_cap_step
        require(texel_max <= 1.75 and frame_p99 <= 4 and frame_max <= 8,
                f"{path.name}: high-frequency luminance delta {checks}")
        require(north_cap_step <= 2, f"{path.name}: discontinuous north cap")
    return [low, high], checks


def verify(package, compiler):
    results = {}
    for slug in ("qingkong", "liuxia", "xingye", "lingtou", "jingtou"):
        directory = package / slug
        theme = read_json(directory / "theme.json")
        theme_id = f"aether.{slug}"
        require(theme["schema"] == "xr-aether/1.0" and theme["id"] == theme_id,
                f"{slug}: invalid theme identity")
        cover = theme["cover"]
        cover_path = directory / cover["file"]
        check_digest(cover_path, cover["sha256"])
        with Image.open(cover_path) as image:
            require(image.size == COVER_SIZE and image.mode == "RGB" and "srgb" in image.info,
                    f"{theme_id}: invalid theme cover")
        sky = theme["sky_field"]
        checks = {}
        if slug in ("qingkong", "liuxia", "xingye"):
            require(sky["kind"] == "equirectangular", f"{theme_id}: expected a panorama")
            path = directory / sky["file"]
            check_digest(path, sky["sha256"])
            if slug == "qingkong":
                check_digest(path, QINGKONG_SHA)
            environment = read_json(directory / "environment.json")
            require(all(environment["texture"][key] == sky[key] for key in ("file", "sha256")),
                    f"{theme_id}: environment texture differs from the theme")
            if slug != "qingkong":
                check_digest(ROOT / "artwork-source" / f"{slug}-atlas.png",
                             environment["artwork"]["source_atlas_sha256"])
            bounds, checks = check_panorama(path, theme["id"])
        else:
            expected = "passthrough" if slug == "lingtou" else "additive"
            require(sky == {"kind": expected}, f"{theme_id}: optical mode must not name a sky")
            require(list(directory.glob("*.png")) == [cover_path],
                    f"{theme_id}: optical modes may only contain a cover PNG")
            bounds = [[0, 0, 0], [1, 1, 1] if slug == "lingtou" else [0, 0, 0]]
        request = {"theme": theme}
        if sky["kind"] == "equirectangular":
            request["sky_bounds"] = bounds
        checked = subprocess.run(
            [compiler], input=json.dumps(request), capture_output=True, text=True,
        )
        require(checked.returncode == 0, f"{theme_id}: aether-compiler: {checked.stderr.strip()}")
        material = json.loads(checked.stdout)
        require(min(material["foreground_min_lc"], material["accent_min_lc"]) >= 75
                and material["inner_shadow_attenuation"] == 0,
                f"{theme_id}: material misses APCA or inner-shadow gate")
        results[theme_id] = checks | {
            "sky_linear_rgb_bounds": bounds,
            "aether_compiler": material,
        }
    require(results["aether.xingye"]["mean_sphere_linear_luma"]
            < results["aether.qingkong"]["mean_sphere_linear_luma"],
            "Xingye does not reduce emitted sky luminance compared with Qingkong")
    print(json.dumps(results, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    baking = subparsers.add_parser("bake")
    baking.add_argument("sources", type=Path)
    rebaking = subparsers.add_parser("rebake-panorama")
    rebaking.add_argument("slug", choices=("liuxia", "xingye"))
    checking = subparsers.add_parser("verify")
    checking.add_argument("compiler", type=Path)
    checking.add_argument("--package-root", type=Path, default=ROOT / "environments")
    args = parser.parse_args()
    if args.command == "bake":
        bake(args.sources, ROOT / "environments")
    elif args.command == "rebake-panorama":
        directory = ROOT / "environments" / args.slug
        manifest = directory / "theme.json"
        theme = read_json(manifest)
        bake_sky(ROOT / "artwork-source" / f"{args.slug}-atlas.png", directory, theme)
        write_json(manifest, theme)
    else:
        verify(args.package_root, args.compiler.resolve())


if __name__ == "__main__":
    main()
