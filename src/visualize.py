"""Visualisation utilities for terrain predictions (pure NumPy/PIL; no model or UI code).

Palette: Okabe-Ito colours, chosen to stay distinguishable under the common colour-vision deficiencies.
Excluded pixels (ignore masks) are drawn as a dimmed, hatched version of the image, never as a terrain colour.
"""
import io
import json
import os
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

IGNORE = 255
CLASS_KEYS = ["soil", "bedrock", "sand", "bigrock"]
DISPLAY = {"soil": "Soil", "bedrock": "Bedrock", "sand": "Sand", "bigrock": "Big rock"}
HEX = {"soil": "#E69F00", "bedrock": "#0072B2", "sand": "#F0E442", "bigrock": "#CC79A7"}
EXCLUDED_HEX = "#3A3A3A"
RGB = np.array([[int(HEX[k][i:i + 2], 16) for i in (1, 3, 5)] for k in CLASS_KEYS], np.uint8)
EXCLUDED_RGB = np.array([0x3A, 0x3A, 0x3A], np.uint8)
DISCLAIMER = ("Model prediction only. Percentages are the share of predicted labels over the analysed pixels, "
              "not a measured terrain composition, and are not a rover safety or traversability assessment.")


def _grey3(grey):
    return np.repeat(grey[..., None], 3, axis=-1)


def _hatch(shape, spacing=12, width=2):
    yy, xx = np.indices(shape)
    return ((xx + yy) % spacing) < width


def colorize(classes):
    """Class map -> RGB mask image; excluded pixels in neutral dark grey."""
    out = np.empty(classes.shape + (3,), np.uint8)
    valid = classes != IGNORE
    out[valid] = RGB[classes[valid]]
    out[~valid] = EXCLUDED_RGB
    return out


def _excluded_look(rgb, grey, excluded):
    if excluded.any():
        dim = (_grey3(grey).astype(np.float32) * 0.35).astype(np.uint8)
        dim[_hatch(grey.shape) & excluded] = (150, 150, 150)
        rgb[excluded] = dim[excluded]
    return rgb


def overlay(grey, classes, alpha=0.5):
    """Colour overlay blended on the greyscale image. alpha in [0, 1]."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    base = _grey3(grey).astype(np.float32)
    valid = classes != IGNORE
    out = base.copy()
    out[valid] = (1 - alpha) * base[valid] + alpha * RGB[classes[valid]].astype(np.float32)
    return _excluded_look(out.round().astype(np.uint8), grey, ~valid)


def _edges(m):
    e = np.zeros_like(m)
    e[1:, :] |= m[1:, :] != m[:-1, :]
    e[:-1, :] |= m[1:, :] != m[:-1, :]
    e[:, 1:] |= m[:, 1:] != m[:, :-1]
    e[:, :-1] |= m[:, 1:] != m[:, :-1]
    return e & m


def thicken(m, r=1):
    o = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            o |= np.roll(np.roll(m, dy, 0), dx, 1)
    return o


def sand_view(grey, classes, alpha=0.65):
    """Everything dimmed except predicted sand, which is filled in yellow and outlined."""
    base = _grey3(grey).astype(np.float32) * 0.55
    sand = classes == 2
    out = base.copy()
    a = float(np.clip(alpha, 0.15, 1.0))
    out[sand] = (1 - a) * _grey3(grey)[sand] + a * RGB[2]
    out = out.round().astype(np.uint8)
    edge = thicken(_edges(sand), r=1 if max(grey.shape) <= 1100 else 2)
    out[edge] = (20, 20, 20)
    return _excluded_look(out, grey, classes == IGNORE)


def distribution_html(dist):
    """Horizontal bar chart (HTML) of predicted class shares over valid pixels."""
    rows = []
    for k in CLASS_KEYS:
        p = 100 * dist["share"][k]
        rows.append(
            f'<div class="dist-row"><span class="dist-label"><i style="background:{HEX[k]}"></i>{DISPLAY[k]}</span>'
            f'<span class="dist-track"><span class="dist-bar" style="width:{p:.2f}%;background:{HEX[k]}"></span></span>'
            f'<span class="dist-val">{p:.1f}%</span></div>')
    tot = dist["valid_pixels"] + dist["excluded_pixels"]
    exc = 100 * dist["excluded_pixels"] / tot if tot else 0
    return (f'<div class="dist"><div class="dist-title">Predicted terrain share</div>'
            f'<div class="dist-sub">Model output over {dist["valid_pixels"]:,} analysed pixels'
            f'{f" ({exc:.1f}% of the frame excluded)" if dist["excluded_pixels"] else ""}</div>'
            + "".join(rows) + f'<div class="dist-note">{DISCLAIMER}</div></div>')


def legend_html():
    items = "".join(f'<span class="legend-item"><i style="background:{HEX[k]}"></i>{DISPLAY[k]}</span>'
                    for k in CLASS_KEYS)
    items += ('<span class="legend-item"><i class="legend-excluded"></i>Excluded '
              '(ignore mask)</span>')
    return f'<div class="legend">{items}</div>'


def to_png_bytes(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="PNG", compress_level=6)  # optimize=True cost ~0.35 s per 1024² image
    return b.getvalue()


def export_bundle(pred, alpha, out_dir, stem="segmentation"):
    """Write a zip with: class-index mask (PNG, 0-3, 255 excluded), colour mask, overlay, sand view, stats JSON."""
    os.makedirs(out_dir, exist_ok=True)
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in os.path.splitext(stem)[0])[:80] or "segmentation"
    if pred.in_scope is False:  # results the user chose to see despite the input guard: say so everywhere
        stem += "_OUT_OF_SCOPE"
    path = os.path.join(out_dir, f"{stem}_terrain_{time.strftime('%Y%m%d-%H%M%S')}.zip")
    stats = {"in_scope": pred.in_scope, "input_guard": pred.info.get("guard"), "disclaimer": DISCLAIMER, "classes": {"0": "soil", "1": "bedrock", "2": "sand", "3": "big rock",
                                                   "255": "excluded (ignore mask)"},
             "palette": HEX, "distribution": pred.distribution(), "model": pred.info, "notes": pred.notes}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{stem}_classes.png", to_png_bytes(pred.classes))
        z.writestr(f"{stem}_mask_colour.png", to_png_bytes(colorize(pred.classes)))
        z.writestr(f"{stem}_overlay.png", to_png_bytes(overlay(pred.grey, pred.classes, alpha)))
        z.writestr(f"{stem}_sand.png", to_png_bytes(sand_view(pred.grey, pred.classes)))
        z.writestr(f"{stem}_stats.json", json.dumps(stats, indent=1))
    return path


def scope_html(pred):
    """Input-guard status shown above the results."""
    g = pred.info.get("guard")
    if not g:
        return ('<div class="scope scope-off">Input check unavailable (guard file not found): the model labels '
                'any image as terrain.</div>')
    if g.get("status") == "caution":
        return (f'<div class="scope scope-warn"><b>Input check: unusual for this model.</b> The image is '
                f'{g["relative"]:.2f}× the typical distance from the Navcam training images (beyond 99 % of genuine '
                f'validation images, but not far enough to rule it out). Cropped or edited Navcam frames can land '
                f'here, and so can images from other cameras or scenes that are not terrain. Treat the result with '
                f'extra caution.</div>')
    if g["in_scope"]:
        return (f'<div class="scope scope-ok">✓ Input check passed: similar to the Curiosity Navcam training images '
                f'({g["relative"]:.2f}× the typical distance limit).</div>')
    return (f'<div class="scope scope-bad"><b>⚠ This image is outside what this model was trained on.</b><br>'
            f'The model was trained only on greyscale Curiosity navigation-camera (Navcam) frames, exposed for the '
            f'ground. That does not mean your image is not Mars: colour or processed Mars photos, other rover or '
            f'orbital cameras, and frames with large bright skies are also outside its training data, as are '
            f'everyday photos. The model labels every pixel as soil, bedrock, sand or big rock regardless, so its '
            f'output here is unverified and may be wrong.<br>'
            f'<span class="scope-detail">Distance from the training images: {g["relative"]:.1f}× the typical limit '
            f'(only 0.1 % of genuine Navcam validation images go beyond {g["block_threshold"] / g["threshold"]:.2f}×). '
            f'To see the model\'s output anyway, tick <i>Show results anyway</i>.</span></div>')


def _font(size):
    for f in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def panel(pred, alpha=0.5, tile=420, title=None):
    """README/example figure: original | overlay | mask | sand view, with labels and a legend strip."""
    views = [("Input", _grey3(pred.grey)), ("Overlay", overlay(pred.grey, pred.classes, alpha)),
             ("Predicted mask", colorize(pred.classes)), ("Sand highlighted", sand_view(pred.grey, pred.classes))]
    h, w = pred.grey.shape
    tw, th = (tile, round(tile * h / w)) if w >= h else (round(tile * w / h), tile)
    pad, head, foot = 10, 34 + (26 if title else 0), 40
    W = 4 * tw + 5 * pad
    canvas = Image.new("RGB", (W, th + head + foot), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    f, fs = _font(17), _font(15)
    if title:
        d.text((pad, 6), title, fill=(30, 30, 30), font=f)
    for i, (name, im) in enumerate(views):
        x = pad + i * (tw + pad)
        d.text((x, head - 26), name, fill=(40, 40, 40), font=f)
        canvas.paste(Image.fromarray(im).resize((tw, th), Image.NEAREST if name == "Predicted mask" else Image.BILINEAR),
                     (x, head))
    x, y = pad, head + th + 12
    dist = pred.distribution()["share"]
    for k in CLASS_KEYS:
        d.rectangle([x, y + 2, x + 16, y + 18], fill=HEX[k], outline=(60, 60, 60))
        label = f"{DISPLAY[k]} {100 * dist[k]:.1f}%"
        d.text((x + 22, y), label, fill=(40, 40, 40), font=fs)
        x += 30 + int(d.textlength(label, font=fs)) + 18
    if (pred.classes == IGNORE).any():
        d.rectangle([x, y + 2, x + 16, y + 18], fill=EXCLUDED_HEX, outline=(60, 60, 60))
        d.text((x + 22, y), "Excluded", fill=(40, 40, 40), font=fs)
    return canvas
