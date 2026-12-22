"""Image content framing and bounded local pixel decode; never resolve URLs or paths."""

import hashlib
import base64
import binascii
import io
import math
import warnings
from dataclasses import dataclass
from PIL import Image, ImageOps
from api_protocol import APIError, check, fields

MAX_BYTES = 16 * 1024 * 1024  # 16 MiB decoded image (~21.3 MiB base64 inside the 32 MiB HTTP body)
MAX_SIDE = 16384
MAX_PIXELS = 100 * 1000 * 1000  # accepts high-DPI captures & scope exports up to 100 MP
FULL_HD = (1920, 1080)  # Qwen4 single-frame cap: about 2,040 tokens
NC_MAX_CELLS = 3025  # 55x55 cells fit in bjn-nc's 330 MiB shared workspace; area cap allows 1080p 1:1
NC_MAX_GRID = 110
NC_SINGLE_SIDE = 2200
NC_TILE_SIDE = 1540  # stays 100% inside NemoChonk's trained 2D-RoPE window
OVERVIEW_SIDE = 1024
TILE_TRIGGER_SIDE = 2200
TILE_TRIGGER_PIXELS = 3_500_000
TILE_OVERLAP = 0.08
FORMATS = {"data:image/png;base64": "PNG", "data:image/jpeg;base64": "JPEG", "data:image/webp;base64": "WEBP"}

Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def source(url):
    check(isinstance(url, str), "image_url must be a string", "image_url")
    hdr, sep, data = url.partition(",")
    check(
        sep and hdr in FORMATS, "Use a base64 data URL for PNG, JPEG or WebP; remote URLs are not fetched", "image_url"
    )
    check(0 < len(data) <= 4 * ((MAX_BYTES + 2) // 3), "Image data exceeds 16 MiB", "image_url")
    return FORMATS[hdr], data


def message_content(v, role):
    from api_protocol import text_value, VISION

    if not isinstance(v, list) or not any(
        isinstance(p, dict) and p.get("type") in ("input_image", "image_url") for p in v
    ):
        return text_value(v)
    check(VISION[0], "This model does not read images", "messages")
    check(role == "user", "Images are supported in user messages only")
    out = []
    for p in v:
        if isinstance(p, dict) and p.get("type") in ("input_image", "image_url"):
            if p["type"] == "input_image":
                fields(p, "type image_url detail")
                url = p.get("image_url")
                detail = p.get("detail", "auto")
            else:
                fields(p, "type image_url")
                im = p.get("image_url")
                fields(im, "url detail")
                url = im.get("url")
                detail = im.get("detail", "auto")
            check(detail in ("auto", "low", "high"), "Unsupported image detail")
            source(url)
            out.append({"type": "image_url", "image_url": {"url": url, "detail": detail}})
        else:
            out.append({"type": "text", "text": text_value([p])})
    return out


def nc_grid(w, h, *, max_cells=NC_MAX_CELLS, max_side=NC_SINGLE_SIDE, max_grid=NC_MAX_GRID):
    scale = min(1.0, max_side / max(w, h))
    nx = max(1, (round(w * scale) + 27) // 28)
    ny = max(1, (round(h * scale) + 27) // 28)
    if nx > max_grid or ny > max_grid or nx * ny > max_cells:
        f = min(max_grid / max(nx, ny), math.sqrt(max_cells / (nx * ny)))
        nx = max(1, min(max_grid, int(nx * f)))
        ny = max(1, min(max_grid, int(ny * f)))
        while nx * ny > max_cells:
            if nx >= ny and nx > 1:
                nx -= 1
            else:
                ny -= 1
    return nx * 28, ny * 28


def tile_grid(w, h, detail="auto"):
    """Adaptive (cols, rows) grid for high-resolution images; (1, 1) means no tiling."""
    if detail == "low":
        return 1, 1
    if max(w, h) <= TILE_TRIGGER_SIDE and w * h <= TILE_TRIGGER_PIXELS:
        return 1, 1
    if w > 2 * h:
        return (3, 1) if w <= 5000 else (4, 1)
    if h > 2 * w:
        return (1, 3) if h <= 5000 else (1, 4)
    if max(w, h) <= 5000 and w * h <= 16_000_000:
        return 2, 2
    return (3, 2) if w >= h else (2, 3)


def _fit_frame(pic, *, nc, max_side=None, box=None):
    if nc:
        grid = nc_grid(pic.width, pic.height, max_side=max_side or NC_SINGLE_SIDE)
        out = pic if pic.size == grid else pic.resize(grid, Image.Resampling.LANCZOS)
        return out.width, out.height, out.tobytes()
    out = pic.copy()
    if box is None:
        side = max_side or FULL_HD[0]
        box = (side, side)
    out.thumbnail(box, Image.Resampling.LANCZOS)
    return out.width, out.height, out.tobytes()


def _decode_rgb(spec):
    fmt, data = source(spec["url"])
    try:
        raw = base64.b64decode(data, validate=True)
        check(len(raw) <= MAX_BYTES, "Image too large")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw), formats=[fmt]) as im:
                check(im.format == fmt and not getattr(im, "is_animated", False), "Invalid format or animated image")
                w, h = im.size
                check(
                    0 < w <= MAX_SIDE and 0 < h <= MAX_SIDE and w * h <= MAX_PIXELS and max(w, h) <= 200 * min(w, h),
                    "Image above pixel budget",
                )
                im = ImageOps.exif_transpose(im)
                return im.convert("RGB")
    except (OSError, ValueError, binascii.Error, Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        raise APIError("Invalid or oversized image data", param="image_url") from e


def rgb(spec, nc=False):
    pic = _decode_rgb(spec)
    if nc:
        return _fit_frame(pic, nc=True, max_side=512 if spec["detail"] == "low" else NC_SINGLE_SIDE)
    # Larger pictures are scaled down to Full HD, in either orientation; smaller ones stay as they are.
    box = (512, 512) if spec["detail"] == "low" else FULL_HD if pic.width >= pic.height else FULL_HD[::-1]
    return _fit_frame(pic, nc=False, box=box)


@dataclass
class VisionInput:
    """A prompt with pictures: ("IDS", token IDs), ("RGB", (width, height, pixels, key)) for a picture to encode,
    ("REF", file) for one the engine already holds."""

    parts: list


def picture_parts(engine, spec, nc=False):
    """Return [(label_or_None, kind, data), ...] for one client image; large images expand to overview + labeled tiles."""
    base_key = hashlib.sha256((spec["detail"] + "," + spec["url"]).encode()).hexdigest()
    known = getattr(engine, "pictures", {})
    if base_key in known:
        return [(None, "REF", known[base_key])]
    layouts = getattr(engine, "picture_layouts", None)
    if layouts is not None and base_key in layouts:
        layout = layouts[base_key]
        if all(sk in known for _, sk in layout):
            return [(lbl, "REF", known[sk]) for lbl, sk in layout]

    pic = _decode_rgb(spec)
    w, h = pic.size
    cols, rows = tile_grid(w, h, spec["detail"])
    if cols == 1 and rows == 1:
        if nc:
            frame = _fit_frame(pic, nc=True, max_side=512 if spec["detail"] == "low" else NC_SINGLE_SIDE)
        else:
            box = (512, 512) if spec["detail"] == "low" else FULL_HD if w >= h else FULL_HD[::-1]
            frame = _fit_frame(pic, nc=False, box=box)
        return [(None, "RGB", (*frame, base_key))]

    items = []
    layout = []
    ov_key = f"{base_key}:ov"
    ov_label = f"\n[Full image overview ({w}x{h})]\n"
    layout.append((ov_label, ov_key))
    if ov_key in known:
        items.append((ov_label, "REF", known[ov_key]))
    else:
        ov_frame = _fit_frame(pic, nc=nc, max_side=OVERVIEW_SIDE)
        items.append((ov_label, "RGB", (*ov_frame, ov_key)))

    for r in range(rows):
        y0 = max(0, int(h * (r / rows - (TILE_OVERLAP / 2 if r > 0 else 0))))
        y1 = min(h, int(h * ((r + 1) / rows + (TILE_OVERLAP / 2 if r + 1 < rows else 0))))
        for c in range(cols):
            x0 = max(0, int(w * (c / cols - (TILE_OVERLAP / 2 if c > 0 else 0))))
            x1 = min(w, int(w * ((c + 1) / cols + (TILE_OVERLAP / 2 if c + 1 < cols else 0))))
            tk = f"{base_key}:r{r}c{c}"
            label = f"\n[Zoomed tile row {r + 1}/{rows}, col {c + 1}/{cols}]\n"
            layout.append((label, tk))
            if tk in known:
                items.append((label, "REF", known[tk]))
            else:
                crop = pic.crop((x0, y0, x1, y1))
                frame = _fit_frame(crop, nc=nc, max_side=NC_TILE_SIDE)
                items.append((label, "RGB", (*frame, tk)))

    if layouts is not None:
        layouts[base_key] = layout
    return items


def picture_part(engine, spec, nc=False):
    _, kind, data = picture_parts(engine, spec, nc=nc)[0]
    return kind, data


def encode(engine, req):
    images = [
        p["image_url"]
        for m in req.messages
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if p["type"] == "image_url"
    ]
    # A picture the engine has already encoded is named by its key: it is neither decoded nor encoded again.
    segs = engine.enc.encode(
        req.messages,
        req.tools or None,
        add_generation_prompt=True,
        reasoning_effort=req.effort,
        preserve_thinking=req.preserve,
    )
    parts = []
    ids = []
    n = 0
    j = 0
    for s in segs:
        if s.tag.endswith("/image") and s.allow_special:
            check(j < len(images), "Inconsistent image segments")
            for label, kind, data in picture_parts(engine, images[j], nc=False):
                if label:
                    lv = engine.tok.encode(label, disallowed_special=())
                    ids.extend(lv)
                    n += len(lv)
                    if n + req.limit > engine.cap:
                        raise APIError("Prompt and output exceed configured context", 400, "context_length_exceeded")
                if ids:
                    parts.append(("IDS", ids))
                    ids = []
                parts.append((kind, data))
            j += 1
        else:
            v = (
                engine.tok.encode(s.text, allowed_special="all")
                if s.allow_special
                else engine.tok.encode(s.text, disallowed_special=())
            )
            ids.extend(v)
            n += len(v)
            if n + req.limit > engine.cap:
                raise APIError("Prompt and output exceed configured context", 400, "context_length_exceeded")
    check(j == len(images), "Missing image slots")
    if not images:
        return ids
    if ids:
        parts.append(("IDS", ids))
    return VisionInput(parts)
