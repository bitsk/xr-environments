#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bake the six-direction Aether sources and verify the installed theme data."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageOps, PngImagePlugin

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


def resize_linear(rgb, size, method):
    return np.stack([
        np.asarray(Image.fromarray(rgb[:, :, channel]).resize(size, method))
        for channel in range(3)
    ], axis=-1)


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


def theme_profile(views, horizon, night):
    # Fit a single latitude-only field to the four horizon views and poles.
    # Central strips exclude atlas edges and the four camera footprints.
    equator = views[:4]
    middle = equator.shape[2] // 2
    strip = equator[:, :, middle - 32:middle + 32].mean(axis=(0, 2))
    latitudes = np.array([-90, -50, -38, -24, -12, 0, 12, 24, 38, 50, 90])
    rows = (horizon - np.tan(np.radians(latitudes[1:-1]))
            * (1 - horizon) / HALF_EXTENT)
    rows = np.rint(rows * (len(strip) - 1)).astype(int)
    polar = views[4:, middle - 32:middle + 32, middle - 32:middle + 32].mean(axis=(1, 2))
    if night:
        # Exposure-match the pole tiles to their neighboring latitudes. The
        # original upward tile sees a broad bright cloud close to its center.
        polar = np.minimum(polar, strip[rows[[-1, 0]]] * 0.93)
    profile = np.vstack((polar[1], strip[rows], polar[0]))
    return latitudes, profile


def bake_panorama(atlas, theme_id):
    faces = read_atlas(atlas)
    night = theme_id == "aether.xingye"
    horizon = 0.539 if night else 0.553
    if night:
        # Prefilter small-scale source noise before it can appear as isolated
        # stars on a dark field. The generated clouds remain broad and static.
        faces = np.stack([
            resize_linear(resize_linear(face, (128, 128), Image.Resampling.BOX),
                          face.shape[:2][::-1], Image.Resampling.BICUBIC)
            for face in faces
        ])
    low = np.stack([resize_linear(face, (8, 8), Image.Resampling.BOX) for face in faces])
    lats, colors = theme_profile(faces, horizon, night)
    longitude = ((np.arange(WIDTH, dtype=np.float32) + 0.5) / WIDTH - 0.5) * 2 * np.pi
    latitude = (0.5 - (np.arange(HEIGHT, dtype=np.float32) + 0.5) / HEIGHT) * np.pi
    profile = np.stack([
        np.interp(np.degrees(latitude), lats, colors[:, channel])
        for channel in range(3)
    ], axis=1).astype(np.float32)
    result = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)

    for first in range(0, HEIGHT, 64):
        rows = slice(first, first + 64)
        lat = latitude[rows, None]
        cos_lat = np.cos(lat)
        rays = np.stack(np.broadcast_arrays(
            cos_lat * np.sin(longitude), np.sin(lat), -cos_lat * np.cos(longitude)
        ), axis=-1)
        sky_level = rays[..., 1]
        base = profile[rows, None, :]
        sky_mix = smoothstep(0.29, 0.63, sky_level)
        ground_mix = smoothstep(0.23, 0.60, -sky_level)
        normalize = np.maximum(sky_mix, ground_mix)[..., None]
        if night:
            # Keep broad authored cloud bands through the horizon while
            # reducing azimuthal gradients that turn into short dark-field
            # pulses as the view moves across neighboring directional tiles.
            normalize = 0.72 + 0.28 * normalize
        soft_pole = (1 - smoothstep(0.96, 0.999, np.abs(sky_level)))[..., None]
        detail_limit = (0.014 + 0.021 * smoothstep(-0.05, 0.05, sky_level))[..., None]
        if night:
            detail_limit *= 0.08
        color_sum = np.zeros(rays.shape, dtype=np.float32)
        weight_sum = np.zeros(rays.shape[:2], dtype=np.float32)
        for index, (forward, right, up) in enumerate(DIRECTIONS):
            f, r, u = (np.array(axis, dtype=np.float32) for axis in (forward, right, up))
            depth = np.maximum(0, rays @ f)
            denominator = np.maximum(depth, 1e-5) * HALF_EXTENT
            px, py = (rays @ r) / denominator, (rays @ u) / denominator
            weight = (depth ** 8
                      * (1 - smoothstep(0.80, 0.98, np.abs(px)))
                      * (1 - smoothstep(0.80, 0.98, np.abs(py))))
            x = 0.5 + 0.5 * px
            y = horizon - (1 - horizon) * py if index < 4 else 0.5 - 0.5 * py
            color = bilinear(faces[index], x, y)
            low_color = bilinear(low[index], x, y)
            detail = np.clip(color - low_color, -detail_limit, detail_limit)
            normalized = base + detail * soft_pole
            color_sum += (color * (1 - normalize) + normalized * normalize) * weight[..., None]
            weight_sum += weight
        require(np.all(weight_sum > 0), "six-direction atlas leaves holes in the full sphere")
        linear = np.clip(color_sum / weight_sum[..., None], 0, 1)
        srgb = np.where(linear <= 0.0031308, linear * 12.92,
                        1.055 * linear ** (1 / 2.4) - 0.055)
        result[rows] = np.rint(srgb * 255).astype(np.uint8)

    return Image.fromarray(result)


def bake(src, package):
    qingkong = read_json(package / "qingkong/environment.json")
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
            atlas = src / f"{slug}-atlas.png"
            path = directory / sky["file"]
            save_srgb(bake_panorama(atlas, theme["id"]), path)
            sky["sha256"] = digest(path)
            environment = deepcopy(qingkong)
            environment.update(id=slug, version="1.0.0", name=slug.capitalize(),
                               name_zh_CN=theme["name"])
            environment["texture"].update(file=path.name, sha256=sky["sha256"])
            environment["artwork"].update(
                source_revision="imagegen-atlas-angular-blend-low-frequency-normalization",
                source_atlas_sha256=digest(atlas),
                source_atlas_order=["front", "right", "back", "left", "up", "down"],
                stitch_fov_degrees=FOV,
            )
            environment["validation_scope"] = "offline asset and contrast verification"
            write_json(directory / "environment.json", environment)
        write_json(manifest_path, theme)


def check_digest(path, expected):
    require(digest(path) == expected, f"{path.name} SHA-256 differs from the manifest")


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
        require(checks["seam_max_srgb_codes"] <= 3, f"{path.name}: discontinuous U seam")
        require(checks["pole_max_span_srgb_codes"] <= 1, f"{path.name}: unstable pole")
    if theme_id == "aether.xingye":
        # A wrapped longitudinal sweep at 180°/s on a 72 Hz display is a
        # reproducible, intentionally fast head-turn proxy at source mip 0.
        luma = pixels @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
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
        require(texel_max <= 1.75 and frame_p99 <= 4 and frame_max <= 8,
                f"{path.name}: high-frequency luminance delta {checks}")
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
    checking = subparsers.add_parser("verify")
    checking.add_argument("compiler", type=Path)
    checking.add_argument("--package-root", type=Path, default=ROOT / "environments")
    args = parser.parse_args()
    if args.command == "bake":
        bake(args.sources, ROOT / "environments")
    else:
        verify(args.package_root, args.compiler.resolve())


if __name__ == "__main__":
    main()
