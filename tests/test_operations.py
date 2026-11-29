import numpy as np
import pytest

from pdi import operations as op


@pytest.fixture
def gray():
    return np.arange(64, dtype=np.uint8).reshape(8, 8) * 4


@pytest.fixture
def rgb(gray):
    return np.stack((gray, np.flipud(gray), np.fliplr(gray)), axis=-1)


def assert_image(result, shape):
    assert result.shape == shape
    assert result.dtype == np.uint8
    assert result.min() >= 0 and result.max() <= 255


def test_decomposicoes_coloridas(rgb):
    assert set(op.decomposicao_rgb(rgb)) == {"R", "G", "B"}
    hsv = op.decomposicao_hsv(rgb)
    assert set(hsv) == {"H", "S", "V"}
    assert all(canal.shape == rgb.shape[:2] for canal in hsv.values())


def test_operacoes_de_intensidade(gray, rgb):
    for resultado in (
        op.limiarizacao(rgb, 100), op.logaritmica(gray, 1),
        op.lei_de_potencia(gray, 1, 2), op.fatiamento_intensidade(gray, 50, 150, True),
    ):
        assert resultado.dtype == np.uint8
    assert set(np.unique(op.limiarizacao(rgb, 100))) <= {0, 255}


def test_equalizacao_e_histogramas(gray):
    resultado, antes, depois = op.equalizar_histograma(gray)
    assert_image(resultado, gray.shape)
    assert antes.sum() == gray.size == depois.sum()


@pytest.mark.parametrize("tipo", ["Mediana", "Mínimo", "Máximo"])
def test_filtros_espaciais(gray, tipo):
    assert_image(op.media_gaussiana(gray, 5, 1.2), gray.shape)
    assert_image(op.filtro_de_ordem(gray, 3, tipo), gray.shape)
    assert_image(op.mediana_adaptativa(gray, 5), gray.shape)
    assert_image(op.mascara_de_agucamento(gray, 3, 1, 1), gray.shape)
    realcada, laplaciano = op.realce_laplaciano(gray, 5, 1)
    assert_image(realcada, gray.shape)
    assert_image(laplaciano, gray.shape)
    assert_image(op.gradiente_sobel(gray, 5), gray.shape)


@pytest.mark.parametrize("familia", ["Gaussiano", "Butterworth"])
@pytest.mark.parametrize("tipo_passe", ["Passa-baixa", "Passa-alta"])
def test_filtros_frequencia(rgb, familia, tipo_passe):
    assert_image(op.filtro_frequencia(rgb, familia, tipo_passe, 4, 2), rgb.shape)


def test_ruido_e_reproduzivel(gray):
    primeiro = op.ruido_gaussiano(gray, 0, 10, semente=7)
    segundo = op.ruido_gaussiano(gray, 0, 10, semente=7)
    assert np.array_equal(primeiro, segundo)
    impulsivo = op.ruido_impulsivo(gray, "Sal e pimenta", 0.5, 0.3, semente=7)
    assert_image(impulsivo, gray.shape)
    assert np.any(impulsivo == 0) and np.any(impulsivo == 255)


def test_rejeita_equalizacao_incompativel(rgb):
    with pytest.raises(ValueError):
        op.equalizar_histograma(rgb)


# --- Testes de propriedade matemática: bloco Caio ---

def test_limiarizacao_borda(gray):
    flat = np.full((8, 8), 100, dtype=np.uint8)
    assert op.limiarizacao(flat, 100).min() == 255
    abaixo = np.full((8, 8), 99, dtype=np.uint8)
    assert op.limiarizacao(abaixo, 100).max() == 0


def test_logaritmica_monotona_e_ganho_zero(gray):
    resultado = op.logaritmica(gray, 1.0)
    assert np.all(np.diff(resultado.astype(np.int32).ravel()) >= 0)
    assert op.logaritmica(gray, 0.0).max() == 0


def test_lei_de_potencia_efeito_gamma(gray):
    media_base = gray.astype(float).mean()
    claro = op.lei_de_potencia(gray, 1.0, 0.4).astype(float).mean()
    escuro = op.lei_de_potencia(gray, 1.0, 2.5).astype(float).mean()
    assert claro > media_base
    assert escuro < media_base


def test_fatiamento_fundo_zero(gray):
    resultado = op.fatiamento_intensidade(gray, 80, 180, preservar=False)
    gray_view = op.escala_de_cinza(gray)
    fora = (gray_view < 80) | (gray_view > 180)
    assert resultado[fora].max() == 0


def test_fatiamento_fundo_preservado(gray):
    resultado = op.fatiamento_intensidade(gray, 80, 180, preservar=True)
    gray_u8 = op.escala_de_cinza(gray)
    fora = (gray_u8 < 80) | (gray_u8 > 180)
    assert np.array_equal(resultado[fora], gray_u8[fora])


def test_mediana_adaptativa_reduz_ruido_impulsivo(gray):
    ruidosa = op.ruido_impulsivo(gray, "Sal e pimenta", 0.5, 0.5, semente=0)
    filtrada = op.mediana_adaptativa(ruidosa, 7)
    mse_ruidosa = float(np.mean((gray.astype(int) - ruidosa.astype(int)) ** 2))
    mse_filtrada = float(np.mean((gray.astype(int) - filtrada.astype(int)) ** 2))
    assert mse_filtrada < mse_ruidosa


# --- Testes de propriedade matemática: bloco Pedro ---

def test_mascara_agucamento_ganho_zero_identidade(gray):
    resultado = op.mascara_de_agucamento(gray, 5, 1.0, 0.0)
    assert np.array_equal(resultado, gray)


def test_laplaciano_imagem_uniforme_e_zero(gray):
    flat = np.full((16, 16), 128, dtype=np.uint8)
    for tamanho in (3, 5, 7):
        realcada, laplaciano = op.realce_laplaciano(flat, tamanho, 1.0)
        assert np.array_equal(realcada, flat)
        assert laplaciano.max() == 0


def test_sobel_imagem_uniforme_e_zero(gray):
    flat = np.full((16, 16), 200, dtype=np.uint8)
    for tamanho in (3, 5, 7):
        assert op.gradiente_sobel(flat, tamanho).max() == 0


def test_passa_baixa_suaviza(gray):
    resultado = op.filtro_frequencia(gray, "Gaussiano", "Passa-baixa", 4.0)
    assert resultado.astype(float).std() < gray.astype(float).std()


def test_ruido_gaussiano_media_zero_aprox(gray):
    ruidosa = op.ruido_gaussiano(gray, 0.0, 30.0, semente=42)
    diff = ruidosa.astype(float) - gray.astype(float)
    assert abs(diff.mean()) < 5.0


def test_ruido_sal_sem_novos_zeros(gray):
    resultado = op.ruido_impulsivo(gray, "Sal", 0.1, 0.5, semente=1)
    novos_zeros = (resultado == 0) & (gray != 0)
    assert not novos_zeros.any()


def test_ruido_pimenta_sem_novos_brancos(gray):
    resultado = op.ruido_impulsivo(gray, "Pimenta", 0.1, 0.5, semente=1)
    novos_brancos = (resultado == 255) & (gray != 255)
    assert not novos_brancos.any()


# --- Testes de correção matemática ---

def test_limiarizacao_valores_vizinhos_ao_limiar():
    imagem = np.array([[99, 100, 101]], dtype=np.uint8)
    assert op.limiarizacao(imagem, 100).tolist() == [[0, 255, 255]]


def test_logaritmica_formula():
    imagem = np.array([[0, 1, 100, 255]], dtype=np.uint8)
    esperado = np.rint(np.clip(30 * np.log1p(imagem.astype(float)), 0, 255))
    assert np.array_equal(op.logaritmica(imagem, 30), esperado)
    extremos = op.logaritmica(np.array([[0, 255]], dtype=np.uint8), op.GANHO_LOG_PADRAO)
    assert extremos.tolist() == [[0, 255]]


def test_potencia_identidade_e_formula(gray):
    assert np.array_equal(op.lei_de_potencia(gray, 1, 1), gray)
    imagem = np.array([[0, 51, 255]], dtype=np.uint8)
    assert op.lei_de_potencia(imagem, 1, 2).tolist() == [[0, 10, 255]]


def test_equalizacao_classica():
    imagem = np.array([[0, 0, 1, 2]], dtype=np.uint8)
    resultado, _, depois = op.equalizar_histograma(imagem)
    # s(k) = round(255 · CDF(k)): CDF = 0,5; 0,75; 1
    assert resultado.tolist() == [[128, 128, 191, 255]]
    assert depois[[128, 191, 255]].tolist() == [2, 1, 1]


def test_fatiamento_inclui_extremos():
    imagem = np.array([[49, 50, 100, 150, 151]], dtype=np.uint8)
    assert op.fatiamento_intensidade(imagem, 50, 150, True).tolist() == [[49, 255, 255, 255, 151]]
    assert op.fatiamento_intensidade(imagem, 50, 150, False).tolist() == [[0, 255, 255, 255, 0]]


def test_filtros_de_ordem_valores_conhecidos():
    imagem = np.full((3, 3), 10, dtype=np.uint8)
    imagem[1, 1] = 200
    imagem[0, 0] = 0
    assert op.filtro_de_ordem(imagem, 3, "Mediana")[1, 1] == 10
    assert op.filtro_de_ordem(imagem, 3, "Mínimo")[1, 1] == 0
    assert op.filtro_de_ordem(imagem, 3, "Máximo")[1, 1] == 200


@pytest.mark.parametrize("tamanho", [3, 5, 7])
def test_mascara_gaussiana(tamanho):
    mascara = op.mascara_gaussiana(tamanho, 1.5)
    assert mascara.shape == (tamanho, tamanho)
    assert np.isclose(mascara.sum(), 1)
    assert np.allclose(mascara, mascara.T) and np.allclose(mascara, mascara[::-1, ::-1])
    flat = np.full((9, 9), 77, dtype=np.uint8)
    assert np.array_equal(op.media_gaussiana(flat, tamanho, 1.5), flat)


@pytest.mark.parametrize("tamanho", [3, 5, 7, 9])
def test_mascaras_diferenciais_respeitam_janela(tamanho):
    sobel = op.mascara_sobel(tamanho)
    laplaciana = op.mascara_laplaciana(tamanho)
    assert sobel.shape == laplaciana.shape == (tamanho, tamanho)
    assert np.isclose(sobel.sum(), 0) and np.isclose(laplaciana.sum(), 0)
    assert laplaciana[tamanho // 2, tamanho // 2] < 0
    assert np.abs(sobel[[0, -1]]).sum() > 0 and np.abs(laplaciana[[0, -1]]).sum() > 0


def test_mascaras_3x3_classicas():
    assert op.mascara_sobel(3).tolist() == [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    assert op.mascara_laplaciana(3).tolist() == [[0, 1, 0], [1, -4, 1], [0, 1, 0]]


def test_sobel_rampa():
    rampa = np.tile(np.arange(0, 100, 10, dtype=np.uint8), (10, 1))
    for tamanho in (3, 5):
        magnitude = op.magnitude_sobel(rampa, tamanho)
        raio = tamanho // 2
        miolo = magnitude[raio:-raio, raio:-raio]
        assert miolo.size > 0
        assert np.allclose(miolo, 80)


def test_laplaciano_ajustado_escala_completa(gray):
    imagem = np.zeros((9, 9), dtype=np.uint8)
    imagem[4, 4] = 100
    realcada, ajustado = op.realce_laplaciano(imagem, 3, 1.0)
    assert realcada[4, 4] == 255 and realcada[3, 4] == 0
    assert ajustado.min() == 0 and ajustado.max() == 255
    assert ajustado[4, 4] == 0


@pytest.mark.parametrize("shape", [(8, 8), (5, 5), (7, 10), (9, 4)])
@pytest.mark.parametrize("familia", ["Gaussiano", "Butterworth"])
def test_frequencia_componente_dc(shape, familia):
    passa_baixa = op.funcao_transferencia(shape, familia, "Passa-baixa", 3, 2)
    assert passa_baixa[shape[0] // 2, shape[1] // 2] == 1
    flat = np.full(shape, 90, dtype=np.uint8)
    baixa = op.filtro_frequencia_bruto(flat, familia, "Passa-baixa", 3, 2, preenchimento=False)
    alta = op.filtro_frequencia_bruto(flat, familia, "Passa-alta", 3, 2, preenchimento=False)
    assert np.allclose(baixa, 90)
    assert np.allclose(alta, 0, atol=1e-9)
    assert np.array_equal(
        op.filtro_frequencia(flat, familia, "Passa-baixa", 3, 2, preenchimento=False), flat
    )


def test_passa_alta_remove_media(gray):
    alta = op.filtro_frequencia_bruto(gray, "Butterworth", "Passa-alta", 2, 3, preenchimento=False)
    assert abs(alta.mean()) < 1e-9


@pytest.mark.parametrize("shape", [(8, 8), (7, 10)])
def test_preenchimento_mantem_dimensao_e_evita_wraparound(shape):
    # Linha brilhante só na borda superior: sem preenchimento ela "vaza" para a
    # borda inferior (convolução circular); com preenchimento isso não ocorre.
    imagem = np.zeros(shape, dtype=np.uint8)
    imagem[0, :] = 255
    com = op.filtro_frequencia_bruto(imagem, "Gaussiano", "Passa-baixa", 2)
    sem = op.filtro_frequencia_bruto(imagem, "Gaussiano", "Passa-baixa", 2, preenchimento=False)
    assert com.shape == shape
    assert com[-1].mean() < sem[-1].mean()
    assert abs(com[-1].mean()) < 1.0


def test_hsv_formulas_dos_slides():
    pixels = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]]], np.uint8)
    hsv = op.decomposicao_hsv(pixels)
    # Vermelho θ=0°, verde 120°, azul 240° → H = 0, 85, 170 em [0, 255]
    assert hsv["H"][0, :3].tolist() == [0, 85, 170]
    # Cores puras: S = 1 − 3·0/1 = 1; V = 1/3
    assert hsv["S"][0, :3].tolist() == [255, 255, 255]
    assert hsv["V"][0, :3].tolist() == [85, 85, 85]
    # Cinza: S = 0 e V = média dos canais
    assert hsv["S"][0, 3] == 0 and hsv["V"][0, 3] == 128


def test_ruido_impulsivo_reproduzivel(gray):
    primeiro = op.ruido_impulsivo(gray, "Sal e pimenta", 0.2, 0.5, semente=3)
    segundo = op.ruido_impulsivo(gray, "Sal e pimenta", 0.2, 0.5, semente=3)
    assert np.array_equal(primeiro, segundo)


def test_laplaciano_com_diagonais():
    mascara = op.mascara_laplaciana(3, diagonais=True)
    assert mascara.tolist() == [[1, 1, 1], [1, -8, 1], [1, 1, 1]]
    flat = np.full((6, 6), 50, dtype=np.uint8)
    realcada, _ = op.realce_laplaciano(flat, 3, 1.0, diagonais=True)
    assert np.array_equal(realcada, flat)


def test_sobel_magnitude_aproximada(gray):
    exata = op.magnitude_sobel(gray, 3)
    aproximada = op.magnitude_sobel(gray, 3, aproximada=True)
    assert np.all(aproximada >= exata - 1e-9)
    assert np.all(aproximada <= np.sqrt(2) * exata + 1e-9)


def test_escala_de_cinza_bt601():
    pixels = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [10, 10, 10]]], np.uint8)
    assert op.escala_de_cinza(pixels).tolist() == [[76, 150, 29, 10]]


@pytest.mark.parametrize("nivel", [0, 1, 128, 255])
def test_hsv_acromaticos(nivel):
    pixel = np.full((1, 1, 3), nivel, dtype=np.uint8)
    hsv = op.decomposicao_hsv(pixel)
    assert hsv["S"][0, 0] == 0
    assert hsv["V"][0, 0] == nivel
    assert hsv["H"][0, 0] == 64  # θ = 90° pela fórmula dos slides (matiz indefinido)


def test_passa_alta_saturado_e_normalizado(gray):
    bruto = op.filtro_frequencia_bruto(gray, "Gaussiano", "Passa-alta", 2)
    saturado = op.filtro_frequencia(gray, "Gaussiano", "Passa-alta", 2)
    normalizado = op.filtro_frequencia(gray, "Gaussiano", "Passa-alta", 2, normalizar=True)
    assert np.array_equal(saturado, np.clip(np.rint(bruto), 0, 255).astype(np.uint8))
    assert normalizado.min() == 0 and normalizado.max() == 255


def test_espectros_dimensoes(rgb):
    auxiliares = op.espectros(rgb, "Butterworth", "Passa-baixa", 3, 2)
    assert all(img.shape == (16, 16) for img in auxiliares.values())
    filtro = auxiliares["Filtro H(u,v)"]
    assert filtro[8, 8] == 255 and filtro.min() < 255
    sem = op.espectros(rgb, "Gaussiano", "Passa-alta", 3, preenchimento=False)
    assert sem["Filtro H(u,v)"].shape == (8, 8) and sem["Filtro H(u,v)"][4, 4] == 0


def test_etapas_agucamento(gray):
    suavizada, detalhes = op.etapas_agucamento(gray, 3, 1.0)
    assert np.allclose(suavizada + detalhes, gray)
    esperado = np.clip(np.rint(gray + 2.0 * detalhes), 0, 255).astype(np.uint8)
    assert np.array_equal(op.mascara_de_agucamento(gray, 3, 1.0, 2.0), esperado)


def test_laplaciano_bruto_consistente(gray):
    lap = op.laplaciano(gray, 3)
    realcada, _ = op.realce_laplaciano(gray, 3, 1.0)
    assert np.array_equal(realcada, np.clip(np.rint(gray - lap), 0, 255).astype(np.uint8))
