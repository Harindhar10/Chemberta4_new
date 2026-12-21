"""Turning a dataset image into chat content.

A multimodal query holds ``<ImageHere>`` where its image belongs. The image
goes inline as a base64 data URI, which is what both the OpenAI-compatible
endpoint a vLLM vision model serves and the hosted vision APIs accept.
"""

from __future__ import annotations

import base64
import io
import re
from typing import Any

#: Modes Pillow can write as PNG; anything else (CMYK, F, ...) is converted first.
PNG_MODES = ("1", "L", "LA", "I", "I;16", "P", "RGB", "RGBA")


def to_data_uri(image: Any, fmt: str = "PNG") -> str:
    """A PIL image as a ``data:image/png;base64,...`` URI."""
    if image.mode not in PNG_MODES:
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/{fmt.lower()};base64,{encoded}"


def content_parts(query: str, image: Any) -> list[dict[str, Any]]:
    """The user message's content: the query's text, with the image after the first part.

    ``<ImageHere>`` marks where the image belongs. The split keeps the text
    around it, and the image is placed at the first marker; a query without one
    gets the image after its text.

    >>> from PIL import Image
    >>> [p["type"] for p in content_parts("look: <ImageHere> and answer", Image.new("RGB", (1, 1)))]
    ['text', 'image_url', 'text']
    """
    parts: list[dict[str, Any]] = []
    uri = to_data_uri(image)
    for i, segment in enumerate(re.split(r"<ImageHere>", query)):
        text = segment.strip()
        if text:
            parts.append({"type": "text", "text": text})
        if i == 0:
            parts.append({"type": "image_url", "image_url": {"url": uri}})
    if not parts:
        parts.append({"type": "image_url", "image_url": {"url": uri}})
    return parts
