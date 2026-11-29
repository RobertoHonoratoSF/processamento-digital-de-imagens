"""Interface Streamlit do projeto de Processamento Digital de Imagens."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from pdi import operations as op  # noqa: E402
from pdi.io import load_png, to_png_bytes  # noqa: E402


st.set_page_config(page_title="Processamento Digital de Imagens", page_icon="🖼️", layout="wide")
st.title("Processamento Digital de Imagens")
st.caption("Carregue um PNG L (8 bits) ou RGB (24 bits), configure a operação e compare os resultados.")

uploaded = st.sidebar.file_uploader("Imagem de entrada", type=["png"])
if uploaded is None:
    st.info("Carregue uma imagem PNG pela barra lateral para começar.")
    st.stop()

try:
    image, mode = load_png(uploaded)
except (ValueError, OSError) as error:
    st.error(str(error))
    st.stop()

is_rgb = mode == "RGB"
st.sidebar.success(f"{mode} · {image.shape[1]} × {image.shape[0]} px")

all_operations = [
    "Decomposição RGB", "Decomposição HSV", "Limiarização",
    "Transformação logarítmica", "Transformação de potência",
    "Equalização de histograma", "Fatiamento por intensidade",
    "Média gaussiana", "Filtro de ordem", "Mediana adaptativa",
    "Máscara de aguçamento", "Realce por Laplaciano", "Gradiente de Sobel",
    "Filtro em frequência", "Ruído gaussiano", "Ruído impulsivo",
]
incompatible = {"Equalização de histograma"} if is_rgb else {"Decomposição RGB", "Decomposição HSV"}
available = [name for name in all_operations if name not in incompatible]
operation = st.sidebar.selectbox("Operação", available)
if incompatible:
    st.sidebar.caption("Indisponíveis neste modo: " + ", ".join(sorted(incompatible)))


def odd_window(label: str = "Tamanho da janela", maximum: int = 15, value: int = 3) -> int:
    return st.sidebar.slider(label, 3, maximum, value, step=2)


elapsed = 0.0


def timed(function, *args, **kwargs):
    """Executa uma função de processamento e acumula só o tempo de cálculo."""
    global elapsed
    start = time.perf_counter()
    result = function(*args, **kwargs)
    elapsed += time.perf_counter() - start
    return result


def matrix(mask: np.ndarray, decimals: int = 4) -> pd.DataFrame:
    raio = mask.shape[0] // 2
    labels = [str(i) for i in range(-raio, raio + 1)]
    return pd.DataFrame(np.round(mask, decimals), index=labels, columns=labels)


def count(label: str, amount: int, total: int) -> str:
    return f"{label}: {amount:,} px ({100 * amount / total:.2f}%)".replace(",", ".")


outputs: dict[str, np.ndarray] = {}
histograms: tuple[np.ndarray, np.ndarray] | None = None
auxiliary: dict[str, np.ndarray] = {}   # imagens intermediárias (não substituem o resultado)
details: list = []                       # funções que desenham informações extras
total_pixels = image.shape[0] * image.shape[1]

if operation == "Decomposição RGB":
    outputs = timed(op.decomposicao_rgb, image)
    details.append(lambda: st.caption("Cada canal é a intensidade da componente, em [0, 255]."))
elif operation == "Decomposição HSV":
    outputs = timed(op.decomposicao_hsv, image)
    details.append(lambda: st.markdown(
        "Fórmulas dos slides (RGB em [0, 1]): H a partir de θ = arccos(·), em [0°, 360°]; "
        "S = 1 − 3·min(R,G,B)/(R+G+B); **V = (R+G+B)/3**. Cada canal é exibido em [0, 255]. "
        "Pixels cinza (R = G = B) têm S = 0 e matiz indefinido; a fórmula dá θ = 90° (H = 64)."))
elif operation == "Limiarização":
    k = st.sidebar.slider("Limiar k", 0, 255, 127)
    result = timed(op.limiarizacao, image, k)
    outputs = {"Limiarizada": result}
    white = int((result == 255).sum())
    details.append(lambda: st.write(count("Brancos (≥ k)", white, total_pixels) + " · "
                                    + count("Pretos (< k)", total_pixels - white, total_pixels)))
    if is_rgb:
        details.append(lambda: st.caption("Imagem RGB convertida antes por V = 0,299R + 0,587G + 0,114B."))
elif operation in ("Transformação logarítmica", "Transformação de potência"):
    if operation == "Transformação logarítmica":
        gain = st.sidebar.number_input("Ganho c", 0.0, value=float(op.GANHO_LOG_PADRAO), format="%.4f",
                                       help="s = c·ln(1 + r), r ∈ [0, 255]. c = 255/ln 256 leva 255 em 255.")
        transform = lambda data: op.logaritmica(data, gain)  # noqa: E731
        label = "Logarítmica"
    else:
        gain = st.sidebar.number_input("Ganho c", 0.0, value=1.0, step=0.1, format="%.4f",
                                       help="s = 255·c·(r/255)^γ")
        gamma = st.sidebar.number_input("Gama γ", 0.0, value=1.0, step=0.1, format="%.4f")
        transform = lambda data: op.lei_de_potencia(data, gain, gamma)  # noqa: E731
        label = "Potência"
    outputs = {label: timed(transform, image)}
    levels = np.arange(256, dtype=np.uint8)
    curve = pd.DataFrame({"s = T(r)": transform(levels).astype(int), "Identidade": levels.astype(int)},
                         index=pd.Index(levels.astype(int), name="r"))
    details.append(lambda: (st.markdown("**Função de transformação** (mesma função aplicada à imagem)"),
                            st.line_chart(curve)))
elif operation == "Equalização de histograma":
    result, before, after = timed(op.equalizar_histograma, image)
    outputs = {"Equalizada": result}
    histograms = before, after
elif operation == "Fatiamento por intensidade":
    low, high = st.sidebar.slider("Faixa [A, B]", 0, 255, (80, 180))
    preserve = st.sidebar.checkbox("Preservar fundo", value=True)
    outputs = {"Fatiamento": timed(op.fatiamento_intensidade, image, low, high, preserve)}
    base = op.escala_de_cinza(image)
    inside = int(((base >= low) & (base <= high)).sum())
    details.append(lambda: st.write(count("Na faixa [A, B]", inside, total_pixels) + " · "
                                    + count("Fora da faixa", total_pixels - inside, total_pixels)))
elif operation == "Média gaussiana":
    size = odd_window()
    sigma = st.sidebar.number_input("Desvio padrão σ", 0.01, value=1.0, step=0.1, format="%.4f")
    outputs = {"Suavizada": timed(op.media_gaussiana, image, size, sigma)}
    mask = op.mascara_gaussiana(size, sigma)
    details.append(lambda: (st.markdown(f"**Máscara {size}×{size}** (σ = {sigma:g}); "
                                        f"soma dos coeficientes = {mask.sum():.6f}"),
                            st.dataframe(matrix(mask))))
elif operation == "Filtro de ordem":
    kind = st.sidebar.selectbox("Tipo", ["Mediana", "Mínimo", "Máximo"])
    size = odd_window()
    outputs = {kind: timed(op.filtro_de_ordem, image, size, kind)}
    criterio = {"Mediana": "valor central", "Mínimo": "menor valor", "Máximo": "maior valor"}[kind]
    details.append(lambda: st.write(f"Vizinhança {size}×{size}: o pixel recebe o {criterio} "
                                    "das intensidades ordenadas (filtro não linear, sem máscara de pesos)."))
elif operation == "Mediana adaptativa":
    size = odd_window("Tamanho máximo da janela")
    outputs = {"Mediana adaptativa": timed(op.mediana_adaptativa, image, size)}
    details.append(lambda: st.write(
        f"Janelas de 3×3 até {size}×{size}. Estágio A: se z_min < z_med < z_max vai ao estágio B; "
        "senão aumenta a janela (no limite, usa z_med). Estágio B: se z_min < z_xy < z_max mantém "
        "z_xy; senão usa z_med."))
elif operation == "Máscara de aguçamento":
    size = odd_window()
    sigma = st.sidebar.number_input("Desvio padrão σ da suavização", 0.01, value=1.0, step=0.1, format="%.4f")
    gain = st.sidebar.number_input("Ganho k", 0.0, value=1.0, step=0.1, format="%.4f",
                                   help="g = f + k·(f − f̄). k = 1: máscara de nitidez; k > 1: high-boost.")
    outputs = {"Aguçada": timed(op.mascara_de_agucamento, image, size, sigma, gain)}
    blurred, mask_detail = op.etapas_agucamento(image, size, sigma)
    auxiliary = {"Suavizada f̄": op._u8(blurred), "Máscara g = f − f̄ (ajustada)": op._ajuste(mask_detail)}
elif operation == "Realce por Laplaciano":
    size = odd_window()
    diagonals = st.sidebar.checkbox("Incluir diagonais (centro −8)", value=False, disabled=size != 3,
                                    help="Só para 3×3. Janelas maiores já consideram as diagonais.")
    diagonals = diagonals and size == 3
    gain = st.sidebar.number_input("Ganho c", 0.0, value=1.0, step=0.1, format="%.4f",
                                   help="g = f − c·∇²f (máscara com centro negativo)")
    enhanced, laplacian = timed(op.realce_laplaciano, image, size, gain, diagonals)
    outputs = {"Realçada": enhanced, "Laplaciano ajustado": laplacian}
    raw = op.laplaciano(image, size, diagonals)
    mask = op.mascara_laplaciana(size, diagonals)
    details.append(lambda: (st.markdown(f"**Máscara {size}×{size}**; ∇²f antes do ajuste: "
                                        f"mín = {raw.min():.2f}, máx = {raw.max():.2f}"),
                            st.dataframe(matrix(mask))))
elif operation == "Gradiente de Sobel":
    size = odd_window()
    magnitude_kind = st.sidebar.radio("Magnitude", ["√(gx² + gy²)", "|gx| + |gy|"])
    approx = magnitude_kind == "|gx| + |gy|"
    outputs = {"Magnitude do gradiente": timed(op.gradiente_sobel, image, size, approx)}
    raw = op.magnitude_sobel(image, size, approx)
    gx = op.mascara_sobel(size)

    def sobel_details():
        st.markdown(f"Magnitude **{magnitude_kind}** antes da normalização: "
                    f"máx = {raw.max():.2f}, média = {raw.mean():.2f}")
        left, right = st.columns(2)
        left.markdown("**Gx**")
        left.dataframe(matrix(gx, 3))
        right.markdown("**Gy = Gxᵀ**")
        right.dataframe(matrix(gx.T, 3))
    details.append(sobel_details)
elif operation == "Filtro em frequência":
    family = st.sidebar.selectbox("Família", ["Gaussiano", "Butterworth"])
    pass_type = st.sidebar.selectbox("Tipo", ["Passa-baixa", "Passa-alta"])
    cutoff = st.sidebar.number_input("Frequência de corte D₀", 0.01, value=30.0, step=1.0, format="%.2f",
                                     help="Distância, em pixels, ao centro do espectro centralizado.")
    order = int(st.sidebar.number_input("Ordem n", 1, value=2, step=1, disabled=family != "Butterworth"))
    padding = st.sidebar.checkbox("Preenchimento com zeros (P = 2M, Q = 2N)", value=True,
                                  help="Minimiza a intensidade do erro de wraparound (não o elimina). "
                                       "D₀ é medida no espectro P × Q.")
    normalize = st.sidebar.checkbox("Exibir com escala mín–máx", value=False,
                                    help="Desligado: valores saturados em [0, 255] (passa-alta fica escuro, "
                                         "pois a componente DC é removida). Ligado: realça os detalhes.")
    raw = timed(op.filtro_frequencia_bruto, image, family, pass_type, cutoff, order, padding)
    shown = op._ajuste(raw) if normalize else op._u8(raw)
    outputs = {f"{pass_type} {family}": shown}
    auxiliary = op.espectros(image, family, pass_type, cutoff, order, padding)
    P, Q = op.dimensoes_preenchidas(image.shape, padding)

    def frequency_details():
        st.write(f"Imagem M × N = {image.shape[0]} × {image.shape[1]} · espectro P × Q = {P} × {Q} · "
                 f"D₀ = {cutoff:g}" + (f" · ordem n = {order}" if family == "Butterworth" else ""))
        st.write(f"Resposta antes do ajuste: mín = {raw.min():.2f}, máx = {raw.max():.2f}")
        st.caption("Espectros em log(1 + |F|). H(u, v) ∈ [0, 1] exibido em [0, 255]."
                   + (" Para RGB, os espectros mostram a escala de cinza; o filtro é o mesmo nos 3 canais."
                      if is_rgb else ""))
    details.append(frequency_details)
elif operation == "Ruído gaussiano":
    mean = st.sidebar.number_input("Média μ", value=0.0, step=1.0)
    sigma = st.sidebar.number_input("Intensidade (desvio padrão σ)", 0.0, value=20.0, step=1.0)
    seed = st.sidebar.number_input("Semente", 0, 999999, 42)
    result = timed(op.ruido_gaussiano, image, mean, sigma, int(seed))
    outputs = {"Com ruído gaussiano": result}
    diff = result.astype(float) - image.astype(float)
    details.append(lambda: st.write(
        f"Configurado: μ = {mean:g}, σ = {sigma:g} · Observado na imagem (após saturação em "
        f"[0, 255]): média = {diff.mean():.2f}, desvio = {diff.std():.2f}"))
elif operation == "Ruído impulsivo":
    kind = st.sidebar.selectbox("Tipo", ["Sal", "Pimenta", "Sal e pimenta"])
    amount = st.sidebar.slider("Proporção de pixels", 0.0, 1.0, 0.05, 0.01)
    ratio = st.sidebar.slider("Fração de sal na distribuição", 0.0, 1.0, 0.5, 0.05,
                              disabled=kind != "Sal e pimenta")
    seed = st.sidebar.number_input("Semente", 0, 999999, 42)
    result = timed(op.ruido_impulsivo, image, kind, amount, ratio, int(seed))
    outputs = {f"Ruído {kind.lower()}": result}
    changed = result != image if result.ndim == 2 else (result != image).any(axis=2)
    to_white = changed & (result == 255 if result.ndim == 2 else (result == 255).all(axis=2))
    to_black = changed & (result == 0 if result.ndim == 2 else (result == 0).all(axis=2))
    details.append(lambda: st.write(
        f"Proporção pedida: {100 * amount:.1f}% · " + count("Alterados", int(changed.sum()), total_pixels)
        + f" (sal: {int(to_white.sum())}, pimenta: {int(to_black.sum())}). "
        "Pixels sorteados que já tinham o valor do ruído não contam como alterados."))

columns = st.columns(min(4, len(outputs) + 1))
with columns[0]:
    st.subheader("Original")
    st.image(image, clamp=True, width="stretch")
for index, (name, result) in enumerate(outputs.items(), start=1):
    with columns[index % len(columns)]:
        st.subheader(name)
        st.image(result, clamp=True, width="stretch")
        st.download_button(
            f"Baixar {name}.png", to_png_bytes(result),
            file_name=f"{name.lower().replace(' ', '_')}.png", mime="image/png",
            key=f"download-{index}", width="stretch",
        )

st.caption(f"⏱️ Tempo de processamento: {1000 * elapsed:.1f} ms")

if histograms:
    st.subheader("Histogramas de intensidade")
    figure, axes = plt.subplots(1, 2, figsize=(12, 3), sharey=True)
    for axis, values, title in zip(axes, histograms, ("Antes", "Depois")):
        axis.bar(np.arange(256), values, width=1, color="#2563eb")
        axis.set(title=title, xlabel="Intensidade", ylabel="Pixels", xlim=(0, 255))
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

if auxiliary:
    st.subheader("Etapas intermediárias")
    for column, (name, picture) in zip(st.columns(len(auxiliary)), auxiliary.items()):
        column.markdown(f"**{name}**")
        column.image(picture, clamp=True, width="stretch")

with st.expander("Detalhes do processamento", expanded=bool(details)):
    for draw in details:
        draw()
    stats = pd.DataFrame(
        [
            {"Imagem": name, "Canal": channel, "Mín": int(data.min()), "Máx": int(data.max()),
             "Média": round(float(data.mean()), 2), "Desvio padrão": round(float(data.std()), 2)}
            for name, picture in {"Original": image, **outputs}.items()
            for channel, data in (
                [("—", picture)] if picture.ndim == 2
                else [(c, picture[..., i]) for i, c in enumerate("RGB")]
            )
        ]
    )
    st.markdown("**Estatísticas de intensidade**")
    st.dataframe(stats, hide_index=True)
    st.caption(
        "Todas as operações partem sempre da imagem original carregada. Filtros espaciais usam "
        "extensão refletida nas bordas. Laplaciano ajustado é escalado para [0, 255] para exibição."
    )
