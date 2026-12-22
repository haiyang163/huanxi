#!/usr/bin/env python3
"""Revise the 4K reading-contest title card.

Changes:
- slightly lower overall saturation
- remove the leading dashes on the subtitle
- move the subtitle down a little
- flatten the heavy 3D main title
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

TEXT = "书香润德   ·   阅见初心"
DEFAULT_FONT = "/tmp/fonts/SourceHanSansSC-Heavy.otf"


def reconstruct_title_band(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    top = np.median(frame[790:828].astype(np.float32), axis=0)
    bot = np.median(frame[1188:1224].astype(np.float32), axis=0)
    top = cv2.GaussianBlur(top[None, :, :], (0, 0), 8.0)[0]
    bot = cv2.GaussianBlur(bot[None, :, :], (0, 0), 8.0)[0]

    y0, y1 = 848, 1188
    band_h = y1 - y0
    recon = np.zeros((band_h, w, 3), np.float32)
    for i in range(band_h):
        t = i / max(band_h - 1, 1)
        te = t * t * (3 - 2 * t)
        recon[i] = top * (1 - te) + bot * te
    recon_u8 = cv2.GaussianBlur(np.clip(recon, 0, 255).astype(np.uint8), (0, 0), 1.4)

    fade = 26
    edge = 90
    xw = np.ones(w, np.float32)
    for x in range(edge):
        xw[x] = x / edge
        xw[w - 1 - x] = x / edge

    out_f = frame.astype(np.float32)
    for i, y in enumerate(range(y0, y1)):
        if i < fade:
            a = i / fade
        elif i > band_h - 1 - fade:
            a = (band_h - 1 - i) / fade
        else:
            a = 1.0
        aa = (a * xw)[:, None]
        out_f[y] = frame[y].astype(np.float32) * (1 - aa) + recon_u8[i].astype(np.float32) * aa

    yy, xx = np.mgrid[0:h, 0:w]
    plate = np.exp(-((yy - 1020) ** 2) / (2 * 118 ** 2) - ((xx - w / 2) ** 2) / (2 * 980 ** 2))
    out_f *= 1 - plate.astype(np.float32)[:, :, None] * 0.22
    return np.clip(out_f, 0, 255).astype(np.uint8)


def render_title_rgba(font_path: str, size: int = 324, y_center: int = 1018, w: int = 3840, h: int = 2160) -> Image.Image:
    font = ImageFont.truetype(font_path, size)
    dummy = Image.new("L", (w, h), 0)
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), TEXT, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (w - tw) // 2 - bbox[0]
    y = int(y_center - th / 2 - bbox[1])

    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).text((x, y), TEXT, font=font, fill=255)
    mask_np = np.array(mask)

    grad = np.zeros((h, w, 3), np.uint8)
    top = np.array([242, 196, 78], np.float32)
    bot = np.array([196, 138, 36], np.float32)
    y_a = y_center - th / 2
    for yy in range(h):
        t = min(max((yy - y_a) / max(th, 1), 0), 1)
        grad[yy] = (top * (1 - t) + bot * t).astype(np.uint8)

    dist = cv2.distanceTransform((mask_np > 0).astype(np.uint8), cv2.DIST_L2, 5)
    hi = np.clip((dist - 1.2) / 22.0, 0, 1)
    fill = grad.astype(np.int16)
    fill[:, :, 0] = np.clip(fill[:, :, 0] + hi * 16, 0, 255)
    fill[:, :, 1] = np.clip(fill[:, :, 1] + hi * 14, 0, 255)
    fill[:, :, 2] = np.clip(fill[:, :, 2] + hi * 6, 0, 255)

    fill_img = Image.fromarray(fill.astype(np.uint8), "RGB").convert("RGBA")
    fill_img.putalpha(mask)

    edge = mask.filter(ImageFilter.FIND_EDGES).point(lambda p: 140 if p > 18 else 0)
    edge_layer = Image.new("RGBA", (w, h), (112, 72, 18, 0))
    edge_layer.putalpha(edge)

    shadow = mask.filter(ImageFilter.GaussianBlur(3.2))
    shadow_layer = Image.new("RGBA", (w, h), (12, 8, 4, 0))
    shadow_layer.putalpha(shadow.point(lambda p: int(p * 0.22)))
    shadow_layer = ImageChops.offset(shadow_layer, 1, 2)

    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    layer.alpha_composite(shadow_layer)
    layer.alpha_composite(fill_img)
    layer.alpha_composite(edge_layer)
    return layer


def composite_title(bg_bgr: np.ndarray, title_rgba: Image.Image) -> np.ndarray:
    base = Image.fromarray(cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    base.alpha_composite(title_rgba)
    return cv2.cvtColor(np.array(base.convert("RGB")), cv2.COLOR_RGB2BGR)


def keep_orb(original: np.ndarray, composed: np.ndarray) -> np.ndarray:
    y0, y1, x0, x1 = 960, 1105, 1840, 2000
    roi = original[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    mask = ((h >= 8) & (h <= 40) & (s >= 40) & (v >= 70)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    if n > 1:
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        clean[labels == i] = 255
    clean = cv2.dilate(clean, np.ones((5, 5), np.uint8), iterations=1)
    a = cv2.GaussianBlur(clean, (0, 0), 1.0).astype(np.float32) / 255.0
    out = composed.copy()
    aa = a[:, :, None]
    out[y0:y1, x0:x1] = (
        composed[y0:y1, x0:x1].astype(np.float32) * (1 - aa) + roi.astype(np.float32) * aa
    ).astype(np.uint8)
    return out


def edit_subtitle(frame: np.ndarray, dy: int = 28) -> np.ndarray:
    h, w = frame.shape[:2]
    y0, y1, x0, x1 = 1208, 1348, 500, 3380
    roi = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hh, ss, vv = cv2.split(hsv)
    mask = ((hh >= 10) & (hh <= 42) & (ss >= 30) & (vv >= 65)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 12:
            clean[labels == i] = 255
    mask = clean
    xs = np.where((mask > 0).sum(axis=0) > 0)[0]
    if len(xs) == 0:
        return frame
    char_start = None
    for x in xs:
        ys = np.where(mask[:, x] > 0)[0]
        if len(ys) and (ys[-1] - ys[0] + 1) >= 28:
            char_start = int(x)
            break
    if char_start is None:
        char_start = int(xs[0])
    text_mask = mask.copy()
    text_mask[:, :char_start] = 0
    cover_roi = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=1)
    cover = np.zeros((h, w), np.uint8)
    cover[y0:y1, x0:x1] = cover_roi
    cleaned = cv2.inpaint(frame, cover, 4, cv2.INPAINT_TELEA)
    src_alpha = np.zeros((h, w), np.float32)
    src_alpha[y0:y1, x0:x1] = cv2.GaussianBlur(text_mask, (0, 0), 0.6).astype(np.float32) / 255.0
    shifted_rgb = np.zeros_like(frame)
    shifted_a = np.zeros((h, w), np.float32)
    shifted_rgb[dy:] = frame[:-dy]
    shifted_a[dy:] = src_alpha[:-dy]
    out = cleaned.astype(np.float32)
    a = shifted_a[:, :, None]
    out = out * (1 - a) + shifted_rgb.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def reduce_sat(frame: np.ndarray, sat: float = 0.84, val: float = 0.96) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * val, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def process_frame(frame: np.ndarray, title_rgba: Image.Image) -> np.ndarray:
    recon = reconstruct_title_band(frame)
    drawn = composite_title(recon, title_rgba)
    drawn = keep_orb(frame, drawn)
    drawn = edit_subtitle(drawn, dy=28)
    return reduce_sat(drawn)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--font", default=DEFAULT_FONT)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    title_rgba = render_title_rgba(args.font)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.input}")
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = process_frame(frame, title_rgba)
        cv2.imwrite(str(out_dir / f"frame_{idx:04d}.png"), result)
        idx += 1
        if idx % 12 == 0:
            print(f"processed {idx} frames", flush=True)
    cap.release()
    print(f"done {idx} frames", flush=True)


if __name__ == "__main__":
    main()
