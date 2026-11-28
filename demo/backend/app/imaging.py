"""Decoding and preprocessing of user images so they match the dataset format (80x60 RGB, white background)."""
from __future__ import annotations

import base64
import io
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Dataset geometry: utils_data.read_one_img(w=60, h=80)
TARGET_W, TARGET_H = 60, 80
BACKGROUND = (255, 255, 255)  # dataset backgrounds are white (99 % of corner pixels have all channels >= 240)

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
# Decompression-bomb / memory guards. JPEGs are decoded directly at a reduced scale (draft mode), so a
# 48 MP phone photo stays small in RAM; PNG / WebP are decoded at full size, hence the lower limit.
MAX_JPEG_PIXELS = 100_000_000
MAX_PIXELS = 16_000_000
DRAFT_SIZE = (TARGET_W * 4, TARGET_H * 4)
ALLOWED_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


class ImageError(ValueError):
    """Raised for uploads that cannot be used; the message is safe to return to the client."""

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def decode_upload(data: bytes) -> tuple[Image.Image, str]:
    if not data:
        raise ImageError("The uploaded file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageError(f"Image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB", status_code=413)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data))
            fmt = img.format
            if fmt not in ALLOWED_FORMATS:
                raise ImageError("Unsupported image format; use JPEG, PNG or WebP", status_code=415)
            original_size = img.size
            if fmt == "JPEG":
                if img.width * img.height > MAX_JPEG_PIXELS:
                    raise ImageError("Image resolution is too large", status_code=413)
                img.draft("RGB", DRAFT_SIZE)  # DCT scaling: decodes at 1/2, 1/4 or 1/8 of the size
            elif img.width * img.height > MAX_PIXELS:
                raise ImageError("Image resolution is too large (max 16 megapixels for PNG / WebP)", status_code=413)
            img.load()
            img.info["original_size"] = original_size
    except ImageError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageError("The file is not a readable image", status_code=415) from None
    except (OSError, ValueError, SyntaxError):
        raise ImageError("The image is corrupted or truncated", status_code=422) from None
    return img, fmt


def to_model_input(img: Image.Image) -> np.ndarray:
    """
    EXIF orientation -> RGB (transparency flattened on white) -> fit inside 60x80 keeping the aspect
    ratio -> centred on a white 60x80 canvas. Returns uint8 (80, 60, 3), the array read_one_img produces.
    """
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, BACKGROUND)
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        img = canvas
    else:
        img = img.convert("RGB")

    if img.size != (TARGET_W, TARGET_H):
        scale = min(TARGET_W / img.width, TARGET_H / img.height)
        size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
        img = img.resize(size, Image.Resampling.LANCZOS, reducing_gap=3.0)
        canvas = Image.new("RGB", (TARGET_W, TARGET_H), BACKGROUND)
        canvas.paste(img, ((TARGET_W - size[0]) // 2, (TARGET_H - size[1]) // 2))
        img = canvas
    return np.asarray(img, dtype=np.uint8).copy()


def png_base64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8)).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")
