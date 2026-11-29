"""Operações de PDI puras: recebem e devolvem matrizes NumPy uint8."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _u8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


def _canais(image: np.ndarray, funcao) -> np.ndarray:
    if image.ndim == 2:
        return funcao(image)
    return np.stack([funcao(image[..., i]) for i in range(3)], axis=-1)


def escala_de_cinza(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.copy()
    return _u8(
        0.2126 * image[..., 0] + 0.7152 * image[..., 1] + 0.0722 * image[..., 2]
    )


def decomposicao_rgb(image: np.ndarray) -> dict[str, np.ndarray]:
    if image.ndim != 3:
        raise ValueError("A decomposição RGB exige uma imagem colorida.")
    return {name: image[..., i].copy() for i, name in enumerate(("R", "G", "B"))}


def decomposicao_hsv(image: np.ndarray) -> dict[str, np.ndarray]:
    if image.ndim != 3:
        raise ValueError("A decomposição HSV exige uma imagem colorida.")
    rgb = image.astype(np.float64) / 255.0
    maximum = rgb.max(axis=2)
    minimum = rgb.min(axis=2)
    delta = maximum - minimum
    hue = np.zeros_like(maximum)
    mask = delta > 0
    red = mask & (maximum == rgb[..., 0])
    green = mask & (maximum == rgb[..., 1])
    blue = mask & (maximum == rgb[..., 2])
    hue[red] = ((rgb[..., 1][red] - rgb[..., 2][red]) / delta[red]) % 6
    hue[green] = (rgb[..., 2][green] - rgb[..., 0][green]) / delta[green] + 2
    hue[blue] = (rgb[..., 0][blue] - rgb[..., 1][blue]) / delta[blue] + 4
    hue /= 6.0
    saturation = np.divide(delta, maximum, out=np.zeros_like(delta), where=maximum > 0)
    return {"H": _u8(hue * 255), "S": _u8(saturation * 255), "V": _u8(maximum * 255)}


def limiarizacao(image: np.ndarray, k: int) -> np.ndarray:
    return np.where(escala_de_cinza(image) >= k, 255, 0).astype(np.uint8)


def logaritmica(image: np.ndarray, ganho: float) -> np.ndarray:
    normalizado = image.astype(np.float64) / 255.0
    return _u8(255 * ganho * np.log1p(normalizado) / np.log(2.0))


def lei_de_potencia(image: np.ndarray, ganho: float, gamma: float) -> np.ndarray:
    return _u8(255 * ganho * (image.astype(np.float64) / 255.0) ** gamma)


def histograma(image: np.ndarray) -> np.ndarray:
    if image.ndim != 2:
        raise ValueError("O histograma de intensidade exige imagem em escala de cinza.")
    return np.bincount(image.ravel(), minlength=256)


def equalizar_histograma(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if image.ndim != 2:
        raise ValueError("A equalização exige imagem em escala de cinza.")
    antes = histograma(image)
    cdf = antes.cumsum()
    nao_zero = cdf[cdf > 0]
    if not len(nao_zero) or nao_zero[0] == cdf[-1]:
        resultado = image.copy()
    else:
        lut = np.round((cdf - nao_zero[0]) * 255 / (cdf[-1] - nao_zero[0]))
        resultado = _u8(lut[image])
    return resultado, antes, histograma(resultado)


def fatiamento_intensidade(image: np.ndarray, baixo: int, alto: int, preservar: bool) -> np.ndarray:
    base = escala_de_cinza(image)
    selecionado = (base >= baixo) & (base <= alto)
    fundo = base if preservar else np.zeros_like(base)
    return np.where(selecionado, 255, fundo).astype(np.uint8)


def media_gaussiana(image: np.ndarray, tamanho: int, sigma: float) -> np.ndarray:
    raio = (tamanho - 1) / 2
    truncar = raio / sigma
    return _canais(image, lambda c: _u8(ndimage.gaussian_filter(c, sigma, mode="reflect", truncate=truncar)))


def filtro_de_ordem(image: np.ndarray, tamanho: int, tipo: str) -> np.ndarray:
    filtros = {
        "Mediana": ndimage.median_filter,
        "Mínimo": ndimage.minimum_filter,
        "Máximo": ndimage.maximum_filter,
    }
    if tipo not in filtros:
        raise ValueError(f"Filtro de ordem desconhecido: {tipo}")
    return _canais(image, lambda c: _u8(filtros[tipo](c, size=tamanho, mode="reflect")))


def mediana_adaptativa(image: np.ndarray, tamanho_max: int) -> np.ndarray:
    def canal(data: np.ndarray) -> np.ndarray:
        resultado = data.copy().astype(np.int32)
        nao_resolvido = np.ones(data.shape, dtype=bool)
        ultima_med = data.astype(np.int32)
        for tamanho in range(3, tamanho_max + 1, 2):
            med = ndimage.median_filter(data, tamanho, mode="reflect").astype(np.int32)
            baixo = ndimage.minimum_filter(data, tamanho, mode="reflect").astype(np.int32)
            alto = ndimage.maximum_filter(data, tamanho, mode="reflect").astype(np.int32)
            ultima_med = med
            mediana_valida = (med > baixo) & (med < alto) & nao_resolvido
            pixel_ruidoso = (data <= baixo) | (data >= alto)
            resultado[mediana_valida & pixel_ruidoso] = med[mediana_valida & pixel_ruidoso]
            nao_resolvido[mediana_valida] = False
            if not nao_resolvido.any():
                break
        resultado[nao_resolvido] = ultima_med[nao_resolvido]
        return _u8(resultado)
    return _canais(image, canal)


def mascara_de_agucamento(image: np.ndarray, tamanho: int, sigma: float, ganho: float) -> np.ndarray:
    borrado = media_gaussiana(image, tamanho, sigma).astype(np.float64)
    return _u8(image.astype(np.float64) + ganho * (image.astype(np.float64) - borrado))


def realce_laplaciano(image: np.ndarray, tamanho: int, ganho: float) -> tuple[np.ndarray, np.ndarray]:
    """Realce Laplaciano; tamanho>3 faz pré-suavização na janela solicitada."""
    def canal(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fonte = data.astype(float)
        if tamanho > 3:
            fonte = ndimage.gaussian_filter(fonte, sigma=tamanho / 6, mode="reflect")
        lap = ndimage.laplace(fonte, mode="reflect")
        realcada = _u8(data.astype(float) - ganho * lap)
        visual = _u8(127.5 + lap / (np.max(np.abs(lap)) or 1) * 127.5)
        return realcada, visual
    if image.ndim == 2:
        return canal(image)
    pares = [canal(image[..., i]) for i in range(3)]
    return np.stack([p[0] for p in pares], -1), np.stack([p[1] for p in pares], -1)


def gradiente_sobel(image: np.ndarray, tamanho: int) -> np.ndarray:
    """Magnitude de Sobel; tamanho>3 controla uma pré-suavização local."""
    def canal(data: np.ndarray) -> np.ndarray:
        fonte = data.astype(float)
        if tamanho > 3:
            fonte = ndimage.uniform_filter(fonte, size=tamanho, mode="reflect")
        gx = ndimage.sobel(fonte, axis=1, mode="reflect")
        gy = ndimage.sobel(fonte, axis=0, mode="reflect")
        magnitude = np.hypot(gx, gy)
        return _u8(magnitude / (magnitude.max() or 1) * 255)
    return _canais(image, canal)


def filtro_frequencia(
    image: np.ndarray, familia: str, tipo_passe: str, corte: float, ordem: int = 2
) -> np.ndarray:
    linhas, colunas = image.shape[:2]
    y, x = np.ogrid[:linhas, :colunas]
    distancia = np.sqrt((y - linhas / 2) ** 2 + (x - colunas / 2) ** 2)
    if familia == "Gaussiano":
        passa_baixa = np.exp(-(distancia**2) / (2 * corte**2))
    elif familia == "Butterworth":
        passa_baixa = 1 / (1 + (distancia / corte) ** (2 * ordem))
    else:
        raise ValueError(f"Família desconhecida: {familia}")
    transferencia = passa_baixa if tipo_passe == "Passa-baixa" else 1 - passa_baixa
    def canal(data: np.ndarray) -> np.ndarray:
        espectro = np.fft.fftshift(np.fft.fft2(data))
        restaurado = np.real(np.fft.ifft2(np.fft.ifftshift(espectro * transferencia)))
        if tipo_passe == "Passa-alta":
            restaurado += 127.5
        return _u8(restaurado)
    return _canais(image, canal)


def ruido_gaussiano(
    image: np.ndarray, media: float, sigma: float, semente: int | None = None
) -> np.ndarray:
    rng = np.random.default_rng(semente)
    ruido = rng.normal(media, sigma, image.shape)
    return _u8(image.astype(float) + ruido)


def ruido_impulsivo(
    image: np.ndarray,
    tipo: str,
    proporcao: float,
    fracao_sal: float = 0.5,
    semente: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(semente)
    resultado = image.copy()
    seletor = rng.random(image.shape[:2])
    if tipo == "Sal":
        sal, pimenta = seletor < proporcao, np.zeros(seletor.shape, bool)
    elif tipo == "Pimenta":
        pimenta, sal = seletor < proporcao, np.zeros(seletor.shape, bool)
    elif tipo == "Sal e pimenta":
        sal = seletor < proporcao * fracao_sal
        pimenta = (seletor >= proporcao * fracao_sal) & (seletor < proporcao)
    else:
        raise ValueError(f"Ruído desconhecido: {tipo}")
    resultado[sal] = 255
    resultado[pimenta] = 0
    return resultado
