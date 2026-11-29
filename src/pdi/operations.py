"""Operações de PDI puras: recebem e devolvem matrizes NumPy uint8.

Os cálculos intermediários são feitos em float64; a conversão para uint8
(arredondamento ao inteiro mais próximo e saturação em [0, 255]) ocorre só no final.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _u8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _ajuste(data: np.ndarray) -> np.ndarray:
    """Escala min-máx para [0, 255], usada só na visualização."""
    minimo, maximo = float(data.min()), float(data.max())
    if maximo - minimo < 1e-9:
        return np.zeros(data.shape, dtype=np.uint8)
    return _u8((data - minimo) * 255.0 / (maximo - minimo))


def _binomial(n: int) -> np.ndarray:
    """Coeficientes binomiais de (1 + x)^(n-1): suavização discreta de n pontos."""
    coeficientes = np.array([1.0])
    for _ in range(n - 1):
        coeficientes = np.convolve(coeficientes, [1.0, 1.0])
    return coeficientes


def _grade(n: int) -> tuple[np.ndarray, np.ndarray]:
    raio = n // 2
    return np.mgrid[-raio : raio + 1, -raio : raio + 1].astype(np.float64)


def mascara_gaussiana(tamanho: int, sigma: float) -> np.ndarray:
    y, x = _grade(tamanho)
    mascara = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return mascara / mascara.sum()


def mascara_sobel(tamanho: int) -> np.ndarray:
    """Máscara Gx de Sobel n×n: suavização binomial ⊗ derivada binomial.

    Para n=3 resulta na máscara clássica [[-1,0,1],[-2,0,2],[-1,0,1]]; para n>3 é
    reescalada para ter a mesma resposta da 3×3 numa rampa f(x, y) = x.
    """
    derivada = np.convolve(_binomial(tamanho - 1), [-1.0, 1.0])
    mascara = np.outer(_binomial(tamanho), derivada)
    _, x = _grade(tamanho)
    return mascara * 8.0 / np.sum(mascara * x)


def mascara_laplaciana(tamanho: int, diagonais: bool = False) -> np.ndarray:
    """Laplaciano n×n com centro negativo; soma dos coeficientes igual a zero.

    n=3 usa a máscara de 4 vizinhos [[0,1,0],[1,-4,1],[0,1,0]]. Para n>3 usa
    d²/dx² ⊗ suavização + suavização ⊗ d²/dy² (binomiais), reescalada para ter a mesma
    resposta da 3×3 em f(x, y) = x² + y².
    """
    if tamanho == 3 and diagonais:
        # "Laplacianos diagonais" dos slides: isotrópica para rotações de 45°.
        return np.array([[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]])
    if tamanho == 3:
        return np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    segunda = np.convolve(_binomial(tamanho - 2), [1.0, -2.0, 1.0])
    suave = _binomial(tamanho)
    mascara = np.outer(suave, segunda) + np.outer(segunda, suave)
    y, x = _grade(tamanho)
    return mascara * 4.0 / np.sum(mascara * (x**2 + y**2))


def _correlacao(data: np.ndarray, mascara: np.ndarray) -> np.ndarray:
    return ndimage.correlate(data.astype(np.float64), mascara, mode="reflect")


def _canais(image: np.ndarray, funcao) -> np.ndarray:
    if image.ndim == 2:
        return funcao(image)
    return np.stack([funcao(image[..., i]) for i in range(3)], axis=-1)


def escala_de_cinza(image: np.ndarray) -> np.ndarray:
    """V = 0,299R + 0,587G + 0,114B (slide 110 de imagens coloridas, ITU-R BT.601)."""
    if image.ndim == 2:
        return image.copy()
    return _u8(0.299 * image[..., 0] + 0.587 * image[..., 1] + 0.114 * image[..., 2])


def decomposicao_rgb(image: np.ndarray) -> dict[str, np.ndarray]:
    if image.ndim != 3:
        raise ValueError("A decomposição RGB exige uma imagem colorida.")
    return {name: image[..., i].copy() for i, name in enumerate(("R", "G", "B"))}


def decomposicao_hsv(image: np.ndarray) -> dict[str, np.ndarray]:
    if image.ndim != 3:
        raise ValueError("A decomposição HSV exige uma imagem colorida.")
    """Fórmulas dos slides da disciplina (RGB normalizado para [0, 1]):

    θ = arccos(0,5[(R−G) + (R−B)] / (√((R−G)² + (R−B)(G−B)) + ε)), em graus;
    H = θ/360 se B ≤ G, senão (360 − θ)/360;
    S = 1 − 3·min(R, G, B)/(R + G + B) se V > 0, senão 0;
    V = (R + G + B)/3.

    Pixels acromáticos (R = G = B: preto, cinza, branco) não têm matiz definido
    (S = 0). A fórmula dos slides dá θ = arccos(0) = 90° nesse caso, ou seja,
    H = 0,25 (64 na imagem de 8 bits); o valor é mantido para seguir o material.
    """
    rgb = image.astype(np.float64) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    eps = 1e-10
    numerador = 0.5 * ((r - g) + (r - b))
    denominador = np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + eps
    theta = np.degrees(np.arccos(np.clip(numerador / denominador, -1.0, 1.0)))
    hue = np.where(b <= g, theta, 360.0 - theta) / 360.0
    soma = r + g + b
    value = soma / 3.0
    saturation = np.zeros_like(value)
    positivo = value > 0
    saturation[positivo] = 1.0 - 3.0 * rgb.min(axis=2)[positivo] / soma[positivo]
    return {"H": _u8(hue * 255), "S": _u8(saturation * 255), "V": _u8(value * 255)}


def limiarizacao(image: np.ndarray, k: int) -> np.ndarray:
    return np.where(escala_de_cinza(image) >= k, 255, 0).astype(np.uint8)


GANHO_LOG_PADRAO = 255.0 / np.log(256.0)


def logaritmica(image: np.ndarray, ganho: float) -> np.ndarray:
    """s = c · ln(1 + r), com r em [0, 255]; c = 255/ln(256) leva 255 em 255."""
    return _u8(ganho * np.log1p(image.astype(np.float64)))


def lei_de_potencia(image: np.ndarray, ganho: float, gamma: float) -> np.ndarray:
    """s = c · r^γ, com r normalizado para [0, 1] e reescalado para [0, 255]."""
    return _u8(255 * ganho * (image.astype(np.float64) / 255.0) ** gamma)


def histograma(image: np.ndarray) -> np.ndarray:
    if image.ndim != 2:
        raise ValueError("O histograma de intensidade exige imagem em escala de cinza.")
    return np.bincount(image.ravel(), minlength=256)


def equalizar_histograma(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if image.ndim != 2:
        raise ValueError("A equalização exige imagem em escala de cinza.")
    antes = histograma(image)
    cdf = antes.cumsum() / image.size
    resultado = _u8(255 * cdf)[image]
    return resultado, antes, histograma(resultado)


def fatiamento_intensidade(image: np.ndarray, baixo: int, alto: int, preservar: bool) -> np.ndarray:
    base = escala_de_cinza(image)
    selecionado = (base >= baixo) & (base <= alto)
    fundo = base if preservar else np.zeros_like(base)
    return np.where(selecionado, 255, fundo).astype(np.uint8)


def media_gaussiana(image: np.ndarray, tamanho: int, sigma: float) -> np.ndarray:
    mascara = mascara_gaussiana(tamanho, sigma)
    return _canais(image, lambda c: _u8(_correlacao(c, mascara)))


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


def etapas_agucamento(
    image: np.ndarray, tamanho: int, sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    """f̄ (suavizada) e g_m = f − f̄ (máscara de nitidez), em float64."""
    mascara = mascara_gaussiana(tamanho, sigma)
    suavizada = _canais(image, lambda c: _correlacao(c, mascara))
    return suavizada, image.astype(np.float64) - suavizada


def mascara_de_agucamento(image: np.ndarray, tamanho: int, sigma: float, ganho: float) -> np.ndarray:
    """g = f + k·g_m, com g_m = f − f̄ (slides 163–164)."""
    _, detalhes = etapas_agucamento(image, tamanho, sigma)
    return _u8(image.astype(np.float64) + ganho * detalhes)


def realce_laplaciano(
    image: np.ndarray, tamanho: int, ganho: float, diagonais: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """g = f − c·∇²f (centro negativo). O Laplaciano ajustado é ∇²f escalado para [0, 255]."""
    lap = laplaciano(image, tamanho, diagonais)
    realcada = _u8(image.astype(np.float64) - ganho * lap)
    return realcada, _canais(lap, _ajuste)


def laplaciano(image: np.ndarray, tamanho: int, diagonais: bool = False) -> np.ndarray:
    """∇²f em float64, por canal, sem ajuste de visualização."""
    mascara = mascara_laplaciana(tamanho, diagonais)
    return _canais(image, lambda c: _correlacao(c, mascara))


def gradiente_sobel(image: np.ndarray, tamanho: int, aproximada: bool = False) -> np.ndarray:
    """Magnitude |∇f| = √(Gx² + Gy²) (ou |Gx| + |Gy|), dividida pelo máximo global."""
    magnitude = magnitude_sobel(image, tamanho, aproximada)
    return _u8(magnitude * 255.0 / (magnitude.max() or 1.0))


def magnitude_sobel(image: np.ndarray, tamanho: int, aproximada: bool = False) -> np.ndarray:
    """Magnitude do gradiente de Sobel em float64, sem ajuste de visualização.

    aproximada=True usa M ≈ |gx| + |gy| (eq. 91 dos slides) em vez de √(gx² + gy²).
    """
    gx_mascara = mascara_sobel(tamanho)

    def canal(c: np.ndarray) -> np.ndarray:
        gx, gy = _correlacao(c, gx_mascara), _correlacao(c, gx_mascara.T)
        return np.abs(gx) + np.abs(gy) if aproximada else np.hypot(gx, gy)
    return _canais(image, canal)


def funcao_transferencia(
    shape: tuple[int, int], familia: str, tipo_passe: str, corte: float, ordem: int = 2
) -> np.ndarray:
    """H(u, v) centralizada: D(u, v) é medida a partir de (M//2, N//2), posição da
    componente DC após o fftshift, também para dimensões ímpares."""
    linhas, colunas = shape
    y, x = np.ogrid[:linhas, :colunas]
    distancia = np.sqrt((y - linhas // 2) ** 2 + (x - colunas // 2) ** 2)
    if familia == "Gaussiano":
        passa_baixa = np.exp(-(distancia**2) / (2 * corte**2))
    elif familia == "Butterworth":
        passa_baixa = 1 / (1 + (distancia / corte) ** (2 * ordem))
    else:
        raise ValueError(f"Família desconhecida: {familia}")
    return passa_baixa if tipo_passe == "Passa-baixa" else 1 - passa_baixa


def dimensoes_preenchidas(shape: tuple[int, ...], preenchimento: bool = True) -> tuple[int, int]:
    linhas, colunas = shape[:2]
    return (2 * linhas, 2 * colunas) if preenchimento else (linhas, colunas)


def filtro_frequencia_bruto(
    image: np.ndarray,
    familia: str,
    tipo_passe: str,
    corte: float,
    ordem: int = 2,
    preenchimento: bool = True,
) -> np.ndarray:
    """Parte real de IDFT[H · DFT(f)] em float64, sem ajuste de visualização.

    Com preenchimento, segue o procedimento dos slides (p. 149–150): f é preenchida com
    zeros até P × Q = 2M × 2N, H é especificada diretamente com dimensões P × Q, centrada
    em (P/2, Q/2), e o resultado é a região M × N do quadrante superior esquerdo.
    É a "alternativa 2" dos slides (p. 143–145): o preenchimento não elimina o erro de
    wraparound, mas minimiza a sua intensidade, sem o ringing da alternativa 1.
    O fftshift equivale a multiplicar por (−1)^(x+y), pois P e Q são pares.
    """
    linhas, colunas = image.shape[:2]
    forma = dimensoes_preenchidas(image.shape, preenchimento)
    transferencia = funcao_transferencia(forma, familia, tipo_passe, corte, ordem)

    def canal(data: np.ndarray) -> np.ndarray:
        espectro = np.fft.fftshift(np.fft.fft2(data.astype(np.float64), s=forma))
        filtrada = np.real(np.fft.ifft2(np.fft.ifftshift(espectro * transferencia)))
        return filtrada[:linhas, :colunas]
    return _canais(image, canal)


def filtro_frequencia(
    image: np.ndarray,
    familia: str,
    tipo_passe: str,
    corte: float,
    ordem: int = 2,
    preenchimento: bool = True,
    normalizar: bool = False,
) -> np.ndarray:
    """Resultado para exibição: saturado em [0, 255] por padrão.

    No passa-alta a componente DC é removida, então a resposta oscila em torno de zero
    e, saturada, fica escura (como nos exemplos dos slides). normalizar=True aplica
    escala mínimo-máximo para [0, 255], útil para ver os detalhes. A média da resposta
    é nula na imagem P × Q completa, mas não necessariamente na região M × N recortada.
    """
    resultado = filtro_frequencia_bruto(image, familia, tipo_passe, corte, ordem, preenchimento)
    return _ajuste(resultado) if normalizar else _u8(resultado)


def espectros(
    image: np.ndarray,
    familia: str,
    tipo_passe: str,
    corte: float,
    ordem: int = 2,
    preenchimento: bool = True,
) -> dict[str, np.ndarray]:
    """Imagens auxiliares para exibição, das matrizes efetivamente usadas no filtro.

    Para RGB usa a escala de cinza (os três canais usam o mesmo H). Os espectros são
    mostrados como log(1 + |F|), escalados para [0, 255]; H(u, v) ∈ [0, 1] → [0, 255].
    """
    cinza = escala_de_cinza(image).astype(np.float64)
    forma = dimensoes_preenchidas(image.shape, preenchimento)
    espectro = np.fft.fftshift(np.fft.fft2(cinza, s=forma))
    transferencia = funcao_transferencia(forma, familia, tipo_passe, corte, ordem)
    return {
        "Espectro |F(u,v)|": _ajuste(np.log1p(np.abs(espectro))),
        "Filtro H(u,v)": _u8(255 * transferencia),
        "Espectro filtrado |H·F|": _ajuste(np.log1p(np.abs(espectro * transferencia))),
    }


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
