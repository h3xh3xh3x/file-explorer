from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal, Optional, Union

from PIL import Image, ImageOps


ImageFormat = Literal["png", "jpeg", "webp"]


@dataclass(frozen=True)
class VisionImagePayload:
    type: str  # always "image"
    mime_type: str
    data_base64: str
    data_url: str
    width: int
    height: int
    byte_size: int
    sha256: str
    filename: Optional[str] = None


def _mime_for(fmt: ImageFormat) -> str:
    return {
        "png": "image/png",
        "jpeg": "image/jpeg",
        "webp": "image/webp",
    }[fmt]


def build_vision_image_payload(
    source: Union[str, Path, bytes],
    *,
    filename: Optional[str] = None,
    target_format: ImageFormat = "png",
    max_side: Optional[int] = 1536,
    jpeg_quality: int = 90,
    webp_quality: int = 85,
) -> dict:
    """
    Create a JSON-serializable image payload suitable for MCP tool output.

    - source: file path or raw bytes
    - target_format: png/jpeg/webp
    - max_side: if set, downscale so max(width,height) <= max_side (keeps aspect)
    """
    # 1) Read bytes
    if isinstance(source, (str, Path)):
        p = Path(source)
        raw = p.read_bytes()
        filename = filename or p.name
    else:
        raw = source

    # 2) Decode and normalize orientation (EXIF)
    with Image.open(io.BytesIO(raw)) as im:
        im = ImageOps.exif_transpose(im)  # applies orientation safely
        im = im.convert("RGB") if target_format in ("jpeg", "webp") else im.convert("RGBA")

        # 3) Downscale (optional)
        if max_side is not None:
            w, h = im.size
            m = max(w, h)
            if m > max_side:
                scale = max_side / float(m)
                new_w = max(1, int(round(w * scale)))
                new_h = max(1, int(round(h * scale)))
                im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)

        # 4) Re-encode
        out = io.BytesIO()
        save_kwargs = {}
        if target_format == "jpeg":
            save_kwargs.update({"quality": jpeg_quality, "optimize": True})
            im = im.convert("RGB")
        elif target_format == "webp":
            save_kwargs.update({"quality": webp_quality, "method": 6})
            im = im.convert("RGB")
        elif target_format == "png":
            save_kwargs.update({"optimize": True})

        im.save(out, format=target_format.upper(), **save_kwargs)
        encoded_bytes = out.getvalue()
        width, height = im.size

    # 5) Hash + base64
    sha256 = hashlib.sha256(encoded_bytes).hexdigest()
    b64 = base64.b64encode(encoded_bytes).decode("ascii")
    mime = _mime_for(target_format)
    data_url = f"data:{mime};base64,{b64}"

    payload = VisionImagePayload(
        type="image",
        mime_type=mime,
        data_base64=b64,
        data_url=data_url,
        width=width,
        height=height,
        byte_size=len(encoded_bytes),
        sha256=sha256,
        filename=filename,
    )
    # MCP tools typically return dict/JSON
    return asdict(payload)
