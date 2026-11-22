from io import BytesIO

import pytest
from model import CaptionInput
from PIL import Image
from pydantic import ValidationError


def test_png_at_pixel_limit_is_accepted():
    output = BytesIO()
    Image.new("RGB", (1024, 1024)).save(output, format="PNG")
    image = output.getvalue()
    assert CaptionInput(image=image).image == image


def test_png_with_bad_checksum_is_rejected():
    output = BytesIO()
    Image.new("RGB", (8, 8)).save(output, format="PNG")
    image = bytearray(output.getvalue())
    chunk_type = image.index(b"IDAT")
    chunk_length = int.from_bytes(image[chunk_type - 4 : chunk_type], "big")
    # Corrupt the CRC without touching the image data
    image[chunk_type + 4 + chunk_length] ^= 1
    with pytest.raises(ValidationError, match="Invalid image bytes"):
        CaptionInput(image=bytes(image))
