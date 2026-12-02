#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bake the six-direction Aether sources and verify the installed theme data."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

import cv2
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


def face_coordinates(rays, axes):
    forward, right, up = axes
    depth = rays @ forward
    span = np.maximum(depth, 1.e-5) * HALF_EXTENT
    x, y = (rays @ right) / span, -(rays @ up) / span
    weight = np.maximum(depth, 0.) ** 2 * angular_feather(x) * angular_feather(y)
    return x, y, weight


def sample_face(pixels, x, y):
    scale = (len(pixels) - 1) * 0.5
    return cv2.remap(pixels, (np.clip(x, -1, 1) + 1) * scale,
                     (np.clip(y, -1, 1) + 1) * scale,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def horizon_offset(face):
    # The four landscape illustrations place the distant skyline below tile centre.
    # One vertical offset per face keeps the skyline relief, including mountain peaks.
    size = len(face)
    luma = np.sqrt(face @ LUMA)
    profile = cv2.GaussianBlur(luma, (0, 0), 4.)[:, size//5:-size//5].mean(axis=1)
    start, end = int(.38 * size), int(.72 * size)
    ridge = start + np.argmin(np.diff(profile)[start:end]) + .5
    return float(2 * ridge / (size - 1) - 1)


def level_horizon(face, x, y):
    # Anchor both edges of the sourced image while moving its horizon to zero.
    source_y = y + horizon_offset(face) * (1 - y*y)
    return sample_face(face, x, source_y)


def matching_luma(face):
    # Local exposure normalization is for matching only. Keep RGB in linear light.
    luma = np.sqrt(np.maximum(face @ LUMA, 0.))
    mean = cv2.GaussianBlur(luma, (0, 0), 7.)
    variance = cv2.GaussianBlur((luma - mean) ** 2, (0, 0), 7.)
    return np.uint8(np.clip(128 + 32 * (luma - mean) / np.sqrt(variance + .0002), 0, 255))


def register_faces(faces):
    """Pull each overlap towards the same geometry in its local tangent plane."""
    axes = np.asarray(DIRECTIONS, dtype=np.float32)
    size = faces.shape[1]
    x, y = np.meshgrid(np.linspace(-1, 1, size, dtype=np.float32),
                       np.linspace(-1, 1, size, dtype=np.float32))
    faces = [level_horizon(face, x, y) if i < 4 else face for i, face in enumerate(faces)]
    registered = []
    for index, (forward, right, up) in enumerate(axes):
        rays = forward + HALF_EXTENT * (x[..., None]*right - y[..., None]*up)
        face = faces[index]
        reference = matching_luma(face)
        total = angular_feather(x) * angular_feather(y)
        offsets = np.zeros((size, size, 2), np.float32)
        for other, basis in enumerate(axes):
            if np.dot(forward, basis[0]) != 0:
                continue
            u, v, weight = face_coordinates(rays, basis)
            overlap = weight > 0
            neighbour = sample_face(faces[other], u, v)
            neighbour[~overlap] = face[~overlap]
            flow = cv2.calcOpticalFlowFarneback(reference, matching_luma(neighbour), None,
                                                 .5, 4, 35, 5, 7, 1.5, 0)
            # Keep unmatchable individual stars and unrelated clouds from folding the chart.
            flow = cv2.GaussianBlur(flow, (0, 0), 5.)
            length = np.linalg.norm(flow, axis=2)
            flow *= np.minimum(1., (size * .055) / np.maximum(length, .001))[..., None]
            offsets += weight[..., None] * flow
            total += weight
        offsets *= 2. / ((size - 1) * total[..., None])
        registered.append(sample_face(face, x - offsets[..., 0], y - offsets[..., 1]))
    return registered


def bake_panorama(atlas, theme_id):
    faces = register_faces(read_atlas(atlas))
    # Use broad overlap for exposure and a narrower overlap for ridges and stars.
    # Away from overlaps the bands recombine into the original signal.
    low = [cv2.GaussianBlur(face, (0, 0), 7.) for face in faces]
    detail = [face - background for face, background in zip(faces, low)]
    axes = np.asarray(DIRECTIONS, dtype=np.float32)
    # Sample the shared antimeridian and each pole explicitly. Periodic linear
    # filtering then interpolates the same radiance on both sides of the wrap.
    longitude = np.linspace(-np.pi, np.pi, WIDTH, dtype=np.float32)
    latitude = np.linspace(np.pi / 2, -np.pi / 2, HEIGHT, dtype=np.float32)
    result = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for first in range(0, HEIGHT, 64):
        rows = slice(first, first + 64)
        lat = latitude[rows, None]
        rays = np.stack(np.broadcast_arrays(
            np.cos(lat) * np.sin(longitude), np.sin(lat), -np.cos(lat) * np.cos(longitude)
        ), axis=-1)
        base = np.zeros_like(rays)
        texture = np.zeros_like(rays)
        base_sum = np.zeros(rays.shape[:2], dtype=np.float32)
        detail_sum = np.zeros_like(base_sum)
        for basis, background, residual in zip(axes, low, detail):
            x, y, weight = face_coordinates(rays, basis)
            fine_weight = weight ** 4
            base += weight[..., None] * sample_face(background, x, y)
            texture += fine_weight[..., None] * sample_face(residual, x, y)
            base_sum += weight
            detail_sum += fine_weight
        require(np.all(detail_sum > 0), "uncovered spherical direction")
        linear = np.maximum(base / base_sum[..., None] + texture / detail_sum[..., None], 0.)
        if theme_id == "aether.xingye":
            linear *= .68
        srgb = np.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1/2.4) - .055)
        result[rows] = np.uint8(np.clip(np.rint(srgb * 255), 0, 255))
    return Image.fromarray(result)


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
    environment.update(id=slug, version="1.0.2",
                       name=slug.capitalize(), name_zh_CN=theme["name"])
    environment["texture"].update(file=path.name, sha256=sky["sha256"])
    revision = "six-view-tangent-registration-multiband"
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


def detail_retention(pixels, atlas):
    """Compare interior features at equal source angular resolution, including night stars."""
    faces = read_atlas(atlas)
    size = faces.shape[1]
    t = np.linspace(-1, 1, size, dtype=np.float32)
    x, y = np.meshgrid(t, t)
    axes = np.asarray(DIRECTIONS, dtype=np.float32)
    measurements = []
    for index, (forward, right, up) in enumerate(axes):
        rays = forward + HALF_EXTENT * (x[..., None] * right - y[..., None] * up)
        lon = np.arctan2(rays[..., 0], -rays[..., 2])
        lat = np.arctan2(rays[..., 1], np.hypot(rays[..., 0], rays[..., 2]))
        u = (lon / (2 * np.pi) + .5) * (WIDTH - 1)
        v = (.5 - lat / np.pi) * (HEIGHT - 1)
        baked = cv2.remap(pixels, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        face = level_horizon(faces[index], x, y) if index < 4 else faces[index]
        reference = 255 * np.where(face <= .0031308, face * 12.92, 1.055 * face ** (1/2.4) - .055)
        # A 40% central square is inside the single-source region of this chart.
        roi = slice(round(.30 * size), round(.70 * size))
        def high_band(rgb):
            luma = rgb.astype(np.float32) @ LUMA
            return (luma - cv2.GaussianBlur(luma, (0, 0), 2.))[roi, roi].ravel()
        ref, candidate = high_band(reference), high_band(baked)
        ratio = np.quantile(np.abs(candidate), .95) / np.quantile(np.abs(ref), .95)
        measurements.append({"source_face": index, "p95_contrast_ratio": float(ratio),
                             "detail_correlation": float(np.corrcoef(ref, candidate)[0, 1])})
    return measurements


def seam_steps(pixels):
    # Natural ridges and stars have real contrast. Compare each seam's slope to
    # the surrounding texture instead of imposing a flatness limit on the sky.
    rgb = pixels.astype(np.int16)
    delta = np.abs(rgb - np.roll(rgb, 1, axis=1)).max(axis=2)
    result = {}
    for u in (0., .125, .375, .625, .875):
        k = round(WIDTH * u)
        # Include both shoulders of the common antimeridian sample.
        centre = np.take(delta, np.arange(k-2, k+3), axis=1, mode="wrap")
        nearby = np.take(delta, k + np.r_[-32:-4, 5:33], axis=1, mode="wrap")
        result[str(u)] = {"centre_p99_codes": float(np.quantile(centre, .99)),
                          "nearby_p99_codes": float(np.quantile(nearby, .99))}
    return result


def cube_edge_steps(pixels):
    """Measure colour steps across all twelve authored edges and nearby parallel arcs."""
    normals = np.asarray(DIRECTIONS, dtype=np.float32)[:, 0]
    along = np.linspace(-.70, .70, 513, dtype=np.float32)[:, None]
    step = 2 * np.pi / WIDTH
    edges = {}
    for i, a in enumerate(normals):
        for j, b in enumerate(normals[i+1:], i+1):
            if a @ b != 0:
                continue
            mid = (a + b) / np.sqrt(2.)
            across = (b - a) / np.sqrt(2.)
            ray = mid + along * np.cross(mid, across)
            ray /= np.linalg.norm(ray, axis=1, keepdims=True)
            offsets = np.asarray([-18, -17, -1, 0, 1, 17, 18], np.float32) * step
            samples = ray[:, None, :] * np.cos(offsets)[:, None] + across * np.sin(offsets)[:, None]
            lon = np.arctan2(samples[..., 0], -samples[..., 2])
            lat = np.arctan2(samples[..., 1], np.hypot(samples[..., 0], samples[..., 2]))
            colours = cv2.remap(pixels, (.5 + lon/(2*np.pi)) * (WIDTH-1),
                                (.5 - lat/np.pi) * (HEIGHT-1), cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_WRAP).astype(np.int16)
            delta = np.abs(np.diff(colours, axis=1)).max(axis=2)
            edges[f"{i}-{j}"] = {"edge_p99_codes": float(np.quantile(delta[:, 2:4], .99)),
                                 "nearby_p99_codes": float(np.quantile(delta[:, [0,5]], .99))}
    return edges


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
        atlas = ROOT / "artwork-source" / (path.stem.removesuffix("-360") + "-atlas.png")
        checks["source_detail"] = detail_retention(pixels, atlas)
        for face in checks["source_detail"]:
            require(.60 <= face["p95_contrast_ratio"] <= 1.15 and face["detail_correlation"] >= .93,
                    f"{path.name}: source features lost or displaced: {face}")
        checks["seam_steps"] = seam_steps(pixels)
        for u, step in checks["seam_steps"].items():
            require(step["centre_p99_codes"] <= 2 + 1.5 * step["nearby_p99_codes"],
                    f"{path.name}: anomalous seam at U={u}: {step}")
        checks["cube_edge_steps"] = cube_edge_steps(pixels)
        for edge, sample in checks["cube_edge_steps"].items():
            require(sample["edge_p99_codes"] <= 2 + 1.5 * sample["nearby_p99_codes"],
                    f"{path.name}: anomalous cube edge {edge}: {sample}")
        if theme_id == "aether.xingye":
            luma = pixels @ LUMA
            for hz in (72, 90):
                stride = round(WIDTH * 180 / (360 * hz))
                sweep = np.abs(luma - np.roll(luma, stride, axis=1))
                checks[f"yaw_180deg_s_{hz}hz_luma_delta_p99"] = float(np.quantile(sweep, .99))
                checks[f"yaw_180deg_s_{hz}hz_luma_delta_max"] = float(sweep.max())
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
