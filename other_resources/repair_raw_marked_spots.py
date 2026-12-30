from itertools import groupby

import numpy as np
from PIL import Image, ImageDraw

from repair_corrected_raw_float import INPUT_DIR, OUTPUT_DIR, read_raw, repair_raw


DEST = OUTPUT_DIR.with_name("01_manual_corrected_raw_refined")
SPOTS = ((174, 54, 3, 6), (170, 105, 5, 10))
FIT_RADIUS = 16


def estimate_correction(reference, span):
    correction = np.zeros_like(reference)
    y, x = np.mgrid[-FIT_RADIUS:FIT_RADIUS + 1, -FIT_RADIUS:FIT_RADIUS + 1]
    distance = np.hypot(x, y)
    design = np.stack([
        (x / FIT_RADIUS) ** i * (y / FIT_RADIUS) ** j
        for i in range(4) for j in range(4 - i)
    ], axis=-1)
    peaks = []
    for cx, cy, inner, outer in SPOTS:
        roi = np.s_[cy - FIT_RADIUS:cy + FIT_RADIUS + 1, cx - FIT_RADIUS:cx + FIT_RADIUS + 1]
        patch = reference[roi]
        ring = (distance >= outer + 1) & (distance <= FIT_RADIUS)
        coefficients = np.linalg.lstsq(design[ring], patch[ring], rcond=None)[0]
        residual = design @ coefficients - patch
        noise = np.median(np.abs(residual[ring])) * 1.4826
        floor = max(2 * noise, span / 255)
        weight = np.clip((outer - distance) / (outer - inner), 0, 1)
        weight = weight**2 * (3 - 2 * weight)
        patch_fix = np.maximum(residual - floor, 0) * weight
        correction[roi] += patch_fix.astype(np.float32)
        peaks.append(float(patch_fix.max() * 255 / span))
    return correction, peaks


def preview(frame, low, span):
    return Image.fromarray(np.clip(np.rint((frame - low) * (255 / span)), 0, 255).astype(np.uint8))


def save_comparison(examples):
    sheet = Image.new("L", (768, 480 * len(examples)))
    draw = ImageDraw.Draw(sheet)
    for row, (name, previous, revised) in enumerate(examples):
        y0 = row * 480
        for col, (label, image) in enumerate((("Previous", previous), ("Refined", revised))):
            x0 = col * 384
            draw.text((x0 + 8, y0 + 5), f"{name} | {label}", fill=255)
            sheet.paste(image, (x0, y0 + 24))
            for index, (x, y, _, _) in enumerate(SPOTS):
                left = x0 + index * 192 + 18
                zoom = image.crop((x - 13, y - 13, x + 13, y + 13))
                sheet.paste(zoom.resize((156, 156), Image.Resampling.NEAREST), (left, y0 + 312))
    sheet.save(DEST / "marked_spots_comparison.png")


def main():
    sources = sorted(INPUT_DIR.glob("*_Corrected.raw"))
    if not sources:
        raise FileNotFoundError(INPUT_DIR)
    DEST.mkdir(parents=True, exist_ok=True)
    first = strongest = None
    strongest_peak = -1
    for sample, group in groupby(sources, key=lambda path: path.stem.rsplit("_", 2)[0]):
        files = list(group)
        frames = []
        for path in files:
            width, height, raw = read_raw(path)
            if (width, height) != (384, 288) or raw.dtype != np.dtype("<f4"):
                raise ValueError(f"Unexpected RAW format: {path}")
            frames.append(repair_raw(raw)[0])
        reference = np.median(frames, axis=0)
        low, high = np.percentile(reference, (1, 99))
        span = max(high - low, 1e-12)
        correction, peaks = estimate_correction(reference, span)
        for index, (path, frame) in enumerate(zip(files, frames)):
            revised = frame + correction
            (DEST / path.name).write_bytes(path.read_bytes()[:8] + revised.astype("<f4").tobytes())
            new_preview = preview(revised, low, span)
            new_preview.save(DEST / f"{path.stem}.png")
            if index == 0:
                example = (sample, preview(frame, low, span), new_preview)
                if first is None:
                    first = example
                elif peaks[0] > strongest_peak:
                    strongest = example
                    strongest_peak = peaks[0]
        print(f"{sample}: {len(files)} frames, {np.count_nonzero(correction)} adjusted coordinates, peak gray-level corrections {np.round(peaks, 1)}")
    save_comparison([first, strongest] if strongest else [first])
    print(f"{len(sources)} RAW and PNG pairs: {DEST}")


if __name__ == "__main__":
    main()
