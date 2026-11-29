"""Validação e serialização de imagens PNG suportadas."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image


PNG_ASSINATURA = b"\x89PNG\r\n\x1a\n"
TIPOS_DE_COR = {0: "escala de cinza", 2: "RGB", 3: "paletizado", 4: "cinza + alfa", 6: "RGBA"}
SUPORTADOS = {(8, 0): "L", (8, 2): "RGB"}


def load_png(source) -> tuple[np.ndarray, str]:
    """Carrega somente PNG L (8 bits) ou RGB (24 bits), sem conversão silenciosa.

    A profundidade e o tipo de cor são lidos do cabeçalho IHDR, pois o Pillow converte
    alguns formatos (ex.: RGB de 48 bits) ao decodificar.
    """
    data = source.read() if hasattr(source, "read") else open(source, "rb").read()
    # Assinatura (8) + comprimento (4) + "IHDR" (4) + dados do IHDR (13) + CRC (4) = 33.
    if len(data) < 33:
        raise ValueError("Arquivo PNG incompleto ou corrompido.")
    if data[:8] != PNG_ASSINATURA or data[12:16] != b"IHDR":
        raise ValueError("O arquivo precisa estar no formato PNG.")
    profundidade, tipo_cor = data[24], data[25]
    modo = SUPORTADOS.get((profundidade, tipo_cor))
    if modo is None:
        descricao = TIPOS_DE_COR.get(tipo_cor, f"tipo de cor {tipo_cor}")
        raise ValueError(
            f"PNG {descricao} com {profundidade} bits por amostra não suportado. "
            "Use escala de cinza de 8 bits ou RGB de 24 bits."
        )
    try:
        image = Image.open(BytesIO(data))
        image.load()
    except (OSError, SyntaxError) as error:
        raise ValueError(f"PNG corrompido ou ilegível: {error}") from error
    if image.mode != modo:
        raise ValueError(f"Modo decodificado '{image.mode}' difere do cabeçalho ({modo}).")
    return np.asarray(image, dtype=np.uint8), modo


def to_png_bytes(array: np.ndarray) -> bytes:
    """Codifica uma matriz uint8 2-D ou RGB em PNG."""
    data = np.clip(array, 0, 255).astype(np.uint8)
    mode = "L" if data.ndim == 2 else "RGB"
    buffer = BytesIO()
    Image.fromarray(data, mode=mode).save(buffer, format="PNG")
    return buffer.getvalue()

