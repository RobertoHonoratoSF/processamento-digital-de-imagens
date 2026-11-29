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
    assert np.all(np.diff(resultado.ravel()) >= 0)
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
    _, laplaciano = op.realce_laplaciano(flat, 3, 1.0)
    centro = 127
    assert np.all(np.abs(laplaciano.astype(int) - centro) <= 1)


def test_sobel_imagem_uniforme_e_zero(gray):
    flat = np.full((16, 16), 200, dtype=np.uint8)
    resultado = op.gradiente_sobel(flat, 3)
    assert resultado.max() == 0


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
