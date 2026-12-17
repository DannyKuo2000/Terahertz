"""
Make fixed-duration slideshows from saved patch-to-output diagnostics.

Examples (run in an environment with numpy, matplotlib, and Pillow):
    python make_patch_to_output_video.py --seconds 0.5 --overwrite
    python make_patch_to_output_video.py
    python make_patch_to_output_video.py --seconds 1 --fills patch_mean
    python make_patch_to_output_video.py --scale original --seconds 0.5

FFmpeg is discovered on PATH or in the current/base conda environment,
or can be supplied with --ffmpeg. No model inference is performed.
"""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from PIL import Image


DEFAULT_FOLDER = Path(__file__).resolve().parent / "latent_analysis/occlusion_comparison/TS_v5"


def find_ffmpeg(explicit):
    candidates = [explicit] if explicit else [shutil.which("ffmpeg")]
    if not explicit:
        roots = [Path(sys.prefix), Path(sys.base_prefix)]
        if os.environ.get("CONDA_PREFIX"):
            roots.append(Path(os.environ["CONDA_PREFIX"]))
        # Named conda environments live under BASE/envs/NAME. Their base
        # environment may supply FFmpeg even when it is absent from PATH.
        for root in list(roots):
            if root.parent.name.lower() == "envs":
                roots.append(root.parent.parent)
        conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
        if conda:
            roots.append(Path(conda).resolve().parent.parent)
        for root in dict.fromkeys(roots):
            candidates.extend([root / "Library/bin/ffmpeg.exe", root / "bin/ffmpeg"])
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(Path(candidate).resolve())
    raise ValueError("FFmpeg not found. Add it to PATH or pass --ffmpeg PATH.")


def load_maps(root, fills):
    result = {}
    for fill in fills:
        with np.load(root / f"maps_{fill}.npz", allow_pickle=False) as data:
            ids = data["region_ids"]
            absolute = data["mean_abs_output_change"]
            error = data["mean_pixel_mse_change"]
        if (ids.ndim != 1 or len(ids) == 0 or absolute.ndim != 3
                or absolute.shape != error.shape or len(ids) != len(absolute)
                or not np.issubdtype(ids.dtype, np.integer)
                or len(np.unique(ids)) != len(ids)):
            raise ValueError(f"Invalid map arrays in maps_{fill}.npz")
        if not np.isfinite(absolute).all() or not np.isfinite(error).all():
            raise ValueError(f"Nonfinite map values in maps_{fill}.npz")
        order = np.argsort(ids)
        result[fill] = (ids[order], absolute[order], error[order])
    return result


def render_fixed(source, absolute, error, title, abs_max, mse_max, size):
    # The diagnostic exporter saves the mean latent only inside its PNGs.
    # Retain its left panel, including the original patch rectangle and label.
    # This crop follows export_diagnostics' three-column, figsize=(13,4) layout.
    with Image.open(source) as image:
        image = image.convert("RGB")
        left = image.crop((0, round(image.height * 0.08),
                           round(image.width * 0.31), image.height))
    width, height = size
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    try:
        left_axis = fig.add_axes([0.005, 0.02, 0.31, 0.88])
        left_axis.imshow(left)
        left_axis.axis("off")
        for bounds, values, cmap, norm, panel_title in [
            ([0.35, 0.09, 0.245, 0.74], absolute, "magma",
             matplotlib.colors.Normalize(0, abs_max), "Mean absolute output change"),
            ([0.68, 0.09, 0.245, 0.74], error, "RdBu_r",
             TwoSlopeNorm(vmin=-mse_max, vcenter=0, vmax=mse_max),
             "Mean pixel MSE change (+ worse)"),
        ]:
            axis = fig.add_axes(bounds)
            artist = axis.imshow(values, cmap=cmap, norm=norm)
            axis.set_title(panel_title, fontsize=12)
            axis.axis("off")
            fig.colorbar(artist, ax=axis, fraction=0.046, pad=0.025)
        fig.suptitle(title, fontsize=15, y=0.98)
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    finally:
        plt.close(fig)


def render_original(source, size):
    with Image.open(source) as image:
        return np.asarray(image.convert("RGB").resize(size, Image.Resampling.LANCZOS))


def encode_video(ffmpeg, target, frames, size, fps, repeats, overwrite, codec):
    width, height = size
    command = [ffmpeg, "-hide_banner", "-loglevel", "error",
               "-y" if overwrite else "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s:v", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
               "-an", "-c:v", codec]
    command += (["-preset", "medium", "-crf", "18"] if codec == "libx264"
                else ["-q:v", "2"])
    command += [
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    log_path = target.with_suffix(".ffmpeg.log")
    try:
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
            try:
                for frame in frames:
                    raw = frame.tobytes()
                    for _ in range(repeats):
                        process.stdin.write(raw)
                process.stdin.close()
                code = process.wait()
            except BaseException:
                try:
                    process.stdin.close()
                except OSError:
                    pass
                if process.poll() is None:
                    process.terminate()
                process.wait()
                raise
        if code:
            raise RuntimeError(log_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RuntimeError(log_path.read_text(encoding="utf-8")) from exc
    else:
        log_path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", type=Path, default=DEFAULT_FOLDER,
                        help="Model output directory, or its patch_to_output directory")
    parser.add_argument("--seconds", type=float, default=0.75, help="Seconds per patch (default: 0.75)")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--fills", nargs="+", choices=["patch_mean", "zero"],
                        default=["patch_mean", "zero"])
    parser.add_argument("--scale", choices=["fixed", "original"], default="fixed",
                        help="fixed: shared color limits across all patches AND selected fills; "
                             "original: preserve each original PNG's color limits")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ffmpeg", help="Path to ffmpeg executable")
    parser.add_argument("--codec", choices=["auto", "libx264", "mpeg4"], default="auto",
                        help="auto: use H.264 when available, otherwise MPEG-4 Part 2")
    parser.add_argument("--scale-scope", choices=["all", "fill"], default="all",
                        help="Share fixed scales across all selected fills, or within each fill")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.fps <= 0:
        parser.error("--seconds and --fps must be positive finite values")
    repeats = max(1, int(math.floor(args.seconds * args.fps + 0.5)))
    actual_seconds = repeats / args.fps
    root = args.folder.resolve()
    if root.name != "patch_to_output":
        root /= "patch_to_output"
    output = args.output_dir or root / "videos"
    ffmpeg = find_ffmpeg(args.ffmpeg)
    encoders = subprocess.run([ffmpeg, "-hide_banner", "-encoders"],
                              capture_output=True, text=True, check=True).stdout
    codec = args.codec
    if codec == "auto":
        codec = "libx264" if "libx264" in encoders else "mpeg4"
    if codec not in encoders:
        raise ValueError(f"This FFmpeg does not include the {codec} encoder.")
    maps = load_maps(root, args.fills)
    abs_max = max(max(float(v[1].max()) for v in maps.values()), 1e-12)
    mse_max = max(max(float(np.abs(v[2]).max()) for v in maps.values()), 1e-12)
    # Preflight all source images and destinations before encoding any videos.
    jobs = []
    size = None
    for fill, (ids, absolute, error) in maps.items():
        sources = [root / f"patch_{int(region_id):04d}_{fill}.png" for region_id in ids]
        for source in sources:
            with Image.open(source) as image:
                if size is None:
                    # H.264 yuv420p requires even dimensions.
                    size = (image.width + image.width % 2, image.height + image.height % 2)
                image.verify()
        target = output / f"patch_to_output_{fill}_{args.scale}.mp4"
        for path in [target, target.with_suffix(".json"), target.with_suffix(".preview.png")]:
            if path.exists() and not args.overwrite:
                raise ValueError(f"Output exists: {path}. Use --overwrite to replace it.")
        jobs.append((fill, ids, absolute, error, sources, target))
    output.mkdir(parents=True, exist_ok=True)
    print(f"Each patch: {actual_seconds:g} s ({repeats} frames at {args.fps} fps)", flush=True)
    print(f"MP4 codec: {codec}", flush=True)
    for fill, ids, absolute, error, sources, target in jobs:
        limits = (abs_max, mse_max) if args.scale_scope == "all" else (
            max(float(absolute.max()), 1e-12), max(float(np.abs(error).max()), 1e-12))
        def frames():
            for index, (region_id, source) in enumerate(zip(ids, sources)):
                if args.scale == "fixed":
                    frame = render_fixed(source, absolute[index], error[index],
                                         f"{root.parent.name} | {fill} | latent patch #{region_id}"
                                         f" | {index + 1}/{len(ids)} | shared color scales",
                                         *limits, size)
                else:
                    frame = render_original(source, size)
                if index == 0:
                    Image.fromarray(frame).save(target.with_suffix(".preview.png"))
                if index % 10 == 0 or index == len(ids) - 1:
                    print(f"{fill}: {index + 1}/{len(ids)}", flush=True)
                yield frame
        encode_video(ffmpeg, target, frames(), size, args.fps, repeats, args.overwrite, codec)
        metadata = dict(source=str(root), fill=fill, scale=args.scale,
                        region_ids=ids.tolist(), requested_seconds=args.seconds,
                        seconds_per_patch=actual_seconds, fps=args.fps,
                        frames_per_patch=repeats, duration_seconds=len(ids) * actual_seconds,
                        frame_count=len(ids) * repeats, width=size[0], height=size[1],
                        codec=codec, scale_scope=args.scale_scope,
                        shared_fills=(list(maps) if args.scale_scope == "all" else [fill])
                        if args.scale == "fixed" else None,
                        absolute_color_limits=[0, limits[0]] if args.scale == "fixed" else None,
                        mse_color_limits=[-limits[1], limits[1]] if args.scale == "fixed" else None)
        target.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {target} ({metadata['duration_seconds']:g} s)", flush=True)


if __name__ == "__main__":
    main()
