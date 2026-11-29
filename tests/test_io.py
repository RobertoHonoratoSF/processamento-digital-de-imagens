from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from pdi.io import load_png, to_png_bytes


def encoded(mode):
    channels = {"RGB": 3, "RGBA": 4}
    shape = (4, 5) if mode == "L" else (4, 5, channels[mode])
    buffer = BytesIO()
    Image.fromarray(np.zeros(shape, dtype=np.uint8), mode=mode).save(buffer, "PNG")
    buffer.seek(0)
    return buffer


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_png_round_trip(mode):
    image, detected = load_png(encoded(mode))
    assert detected == mode
    restored, restored_mode = load_png(BytesIO(to_png_bytes(image)))
    assert restored_mode == mode
    assert np.array_equal(image, restored)


def test_rejects_rgba():
    with pytest.raises(ValueError, match="não suportado"):
        load_png(encoded("RGBA"))



def png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, "PNG")
    buffer.seek(0)
    return buffer


@pytest.mark.parametrize(
    "image",
    [
        Image.new("P", (4, 4)),
        Image.new("I;16", (4, 4)),
        Image.new("1", (4, 4)),
        Image.new("LA", (4, 4)),
    ],
    ids=["paletizado", "cinza-16-bits", "1-bit", "cinza-alfa"],
)
def test_rejeita_profundidades_nao_suportadas(image):
    with pytest.raises(ValueError, match="não suportado"):
        load_png(png_bytes(image))


def test_rejeita_rgb_48_bits():
    data = bytearray(encoded("RGB").getvalue())
    data[24] = 16
    with pytest.raises(ValueError, match="16 bits"):
        load_png(BytesIO(bytes(data)))


def test_rejeita_png_corrompido():
    data = encoded("RGB").getvalue()
    with pytest.raises(ValueError):
        load_png(BytesIO(data[:40]))
    with pytest.raises(ValueError, match="PNG"):
        load_png(BytesIO(b"nao e png"))


@pytest.mark.parametrize("corte", [0, 8, 16, 20, 26, 32])
def test_rejeita_png_truncado(corte):
    data = encoded("L").getvalue()[:corte]
    with pytest.raises(ValueError):
        load_png(BytesIO(data))
