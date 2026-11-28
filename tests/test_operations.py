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


def test_color_decompositions(rgb):
    assert set(op.decompose_rgb(rgb)) == {"R", "G", "B"}
    hsv = op.decompose_hsv(rgb)
    assert set(hsv) == {"H", "S", "V"}
    assert all(channel.shape == rgb.shape[:2] for channel in hsv.values())


def test_intensity_operations(gray, rgb):
    for result in (
        op.threshold(rgb, 100), op.logarithmic(gray, 1),
        op.power_law(gray, 1, 2), op.intensity_slice(gray, 50, 150, True),
    ):
        assert result.dtype == np.uint8
    assert set(np.unique(op.threshold(rgb, 100))) <= {0, 255}


def test_equalization_and_histograms(gray):
    result, before, after = op.equalize_histogram(gray)
    assert_image(result, gray.shape)
    assert before.sum() == gray.size == after.sum()


@pytest.mark.parametrize("kind", ["Mediana", "Mínimo", "Máximo"])
def test_spatial_filters(gray, kind):
    assert_image(op.gaussian_mean(gray, 5, 1.2), gray.shape)
    assert_image(op.order_filter(gray, 3, kind), gray.shape)
    assert_image(op.adaptive_median(gray, 5), gray.shape)
    assert_image(op.unsharp_mask(gray, 3, 1, 1), gray.shape)
    enhanced, laplacian = op.laplacian_enhance(gray, 5, 1)
    assert_image(enhanced, gray.shape)
    assert_image(laplacian, gray.shape)
    assert_image(op.sobel_gradient(gray, 5), gray.shape)


@pytest.mark.parametrize("family", ["Gaussiano", "Butterworth"])
@pytest.mark.parametrize("pass_type", ["Passa-baixa", "Passa-alta"])
def test_frequency_filters(rgb, family, pass_type):
    assert_image(op.frequency_filter(rgb, family, pass_type, 4, 2), rgb.shape)


def test_noise_is_reproducible(gray):
    first = op.gaussian_noise(gray, 0, 10, seed=7)
    second = op.gaussian_noise(gray, 0, 10, seed=7)
    assert np.array_equal(first, second)
    impulse = op.impulse_noise(gray, "Sal e pimenta", 0.5, 0.3, seed=7)
    assert_image(impulse, gray.shape)
    assert np.any(impulse == 0) and np.any(impulse == 255)


def test_rejects_incompatible_equalization(rgb):
    with pytest.raises(ValueError):
        op.equalize_histogram(rgb)


# --- Testes de propriedade matemática: bloco Caio ---

def test_threshold_boundary(gray):
    flat = np.full((8, 8), 100, dtype=np.uint8)
    assert op.threshold(flat, 100).min() == 255
    below = np.full((8, 8), 99, dtype=np.uint8)
    assert op.threshold(below, 100).max() == 0


def test_logarithmic_monotone_and_zero_gain(gray):
    result = op.logarithmic(gray, 1.0)
    assert np.all(np.diff(result.ravel()) >= 0)
    assert op.logarithmic(gray, 0.0).max() == 0


def test_power_law_gamma_effect(gray):
    base_mean = gray.astype(float).mean()
    bright = op.power_law(gray, 1.0, 0.4).astype(float).mean()
    dark = op.power_law(gray, 1.0, 2.5).astype(float).mean()
    assert bright > base_mean
    assert dark < base_mean


def test_intensity_slice_zero_background(gray):
    result = op.intensity_slice(gray, 80, 180, preserve=False)
    gray_view = op.grayscale(gray)
    outside = (gray_view < 80) | (gray_view > 180)
    assert result[outside].max() == 0


def test_intensity_slice_preserved_background(gray):
    result = op.intensity_slice(gray, 80, 180, preserve=True)
    gray_u8 = op.grayscale(gray)
    outside = (gray_u8 < 80) | (gray_u8 > 180)
    assert np.array_equal(result[outside], gray_u8[outside])


def test_adaptive_median_reduces_impulse_noise(gray):
    noisy = op.impulse_noise(gray, "Sal e pimenta", 0.5, 0.5, seed=0)
    filtered = op.adaptive_median(noisy, 7)
    mse_noisy = float(np.mean((gray.astype(int) - noisy.astype(int)) ** 2))
    mse_filtered = float(np.mean((gray.astype(int) - filtered.astype(int)) ** 2))
    assert mse_filtered < mse_noisy


# --- Testes de propriedade matemática: bloco Pedro ---

def test_unsharp_mask_zero_gain_identity(gray):
    result = op.unsharp_mask(gray, 5, 1.0, 0.0)
    assert np.array_equal(result, gray)


def test_laplacian_uniform_image_is_zero(gray):
    flat = np.full((16, 16), 128, dtype=np.uint8)
    _, laplacian = op.laplacian_enhance(flat, 3, 1.0)
    center = 127
    assert np.all(np.abs(laplacian.astype(int) - center) <= 1)


def test_sobel_uniform_image_is_zero(gray):
    flat = np.full((16, 16), 200, dtype=np.uint8)
    result = op.sobel_gradient(flat, 3)
    assert result.max() == 0


def test_frequency_lowpass_smooths(gray):
    result = op.frequency_filter(gray, "Gaussiano", "Passa-baixa", 4.0)
    assert result.astype(float).std() < gray.astype(float).std()


def test_gaussian_noise_zero_mean_approx(gray):
    noisy = op.gaussian_noise(gray, 0.0, 30.0, seed=42)
    diff = noisy.astype(float) - gray.astype(float)
    assert abs(diff.mean()) < 5.0


def test_impulse_noise_sal_no_new_zeros(gray):
    result = op.impulse_noise(gray, "Sal", 0.1, 0.5, seed=1)
    new_zeros = (result == 0) & (gray != 0)
    assert not new_zeros.any()


def test_impulse_noise_pimenta_no_new_whites(gray):
    result = op.impulse_noise(gray, "Pimenta", 0.1, 0.5, seed=1)
    new_whites = (result == 255) & (gray != 255)
    assert not new_whites.any()

