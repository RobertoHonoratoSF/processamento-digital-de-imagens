# Processamento Digital de Imagens

Aplicação didática com interface web para aplicar e comparar operações de processamento
em imagens PNG em escala de cinza de 8 bits (`L`) e RGB de 24 bits (`RGB`). A imagem
original permanece visível, cada saída pode ser baixada como PNG e operações incompatíveis
com o tipo carregado não aparecem no seletor.

## Executar

Testado com Python 3.10 e as versões fixadas em `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

O Streamlit informa o endereço local (normalmente `http://localhost:8501`). Carregue pela
barra lateral um PNG que já esteja em modo `L` ou `RGB`; arquivos paletizados, RGBA e outros
formatos são recusados explicitamente para não mascarar uma conversão de profundidade.

## Operações disponíveis

- decomposição dos canais RGB e HSV;
- limiarização, transformações logarítmica e de potência;
- equalização com histogramas antes/depois (somente escala de cinza);
- fatiamento por intensidade, com preservação opcional do fundo;
- média gaussiana, mediana, mínimo, máximo e mediana adaptativa;
- máscara de aguçamento, realce Laplaciano e gradiente de Sobel;
- passa-baixa e passa-alta Gaussianos e Butterworth no domínio da frequência;
- ruído gaussiano, sal, pimenta e sal-e-pimenta, com semente reproduzível.

As transformações de intensidade e os filtros são aplicados separadamente a cada canal de
uma imagem RGB. Limiarização e fatiamento produzem uma saída de intensidade em escala de
cinza. A equalização foi restringida a imagens `L`, conforme o exemplo explícito do
enunciado.

## Informações exibidas

Além da original e dos resultados, a interface mostra o tempo de processamento (só o
cálculo) e um painel **Detalhes do processamento** com estatísticas (mín., máx., média e
desvio) de cada imagem e informações próprias da operação: percentual de pixels
brancos/pretos (limiarização) ou dentro da faixa (fatiamento), curva s = T(r) das
transformações, máscaras usadas (gaussiana, Laplaciano, Gx/Gy de Sobel), etapas da máscara
de aguçamento (f̄ e f − f̄), espectros |F|, H(u, v) e |H·F| com as dimensões P×Q nos filtros em
frequência, e contagens de pixels alterados nos ruídos. Tudo é calculado pelas mesmas funções
de `src/pdi/operations.py` usadas no processamento.

## Decisões matemáticas

- **HSV:** fórmulas dos slides, com RGB em [0, 1]: θ = arccos(0,5[(R−G)+(R−B)] /
  (√((R−G)² + (R−B)(G−B)) + ε)); H = θ/360 se B ≤ G, senão (360−θ)/360; S = 1 − 3·min/(R+G+B);
  V = (R+G+B)/3. Cada canal é exibido escalado para [0, 255]. Pixels acromáticos (R = G = B)
  têm S = 0 e matiz indefinido; a fórmula dá θ = 90°, ou seja, H = 64, valor mantido para seguir
  os slides.
- **Precisão:** os cálculos são feitos em `float64`; o resultado é arredondado ao inteiro
  mais próximo e saturado em [0, 255] somente no final.
- **Escala de cinza (limiarização, fatiamento e espectros em RGB):** V = 0,299R + 0,587G +
  0,114B (slide 110 de imagens coloridas, ITU-R BT.601).
- **Logarítmica:** s = c·ln(1 + r), com r ∈ [0, 255]. O valor padrão c = 255/ln 256 ≈ 45,99
  leva 255 em 255.
- **Potência:** s = 255·c·(r/255)^γ; c = 1 e γ = 1 reproduzem a imagem original.
- **Equalização:** s(k) = round(255·CDF(k)), onde CDF é a distribuição acumulada normalizada.
- **Média gaussiana:** máscara n×n explícita, w(x, y) ∝ exp(−(x² + y²)/2σ²), normalizada
  para soma 1.
- **Máscara de aguçamento:** g = f + k·(f − f̄), com f̄ obtida pela média gaussiana acima.
- **Sobel:** máscara Gx n×n = suavização binomial (linhas) ⊗ derivada binomial (colunas);
  Gy = Gxᵀ. Para n = 3 é a máscara clássica [[−1,0,1],[−2,0,2],[−1,0,1]]; para n > 3 a
  máscara é reescalada para ter a mesma resposta da 3×3 em uma rampa. A magnitude
  √(Gx² + Gy²), ou a aproximação |Gx| + |Gy| (eq. 91 dos slides), é dividida pelo máximo global (de todos os canais) para exibição.
- **Laplaciano:** n = 3 usa [[0,1,0],[1,−4,1],[0,1,0]]; n > 3 usa d²/dx² ⊗ suavização +
  suavização ⊗ d²/dy² (binomiais), reescalado para ter a mesma resposta da 3×3 em x² + y².
  Para 3×3 há a opção dos “laplacianos diagonais” dos slides, [[1,1,1],[1,−8,1],[1,1,1]].
  Todas têm soma zero (resposta nula em regiões constantes) e centro negativo, logo o realce
  é g = f − c·∇²f. O **Laplaciano ajustado** é ∇²f escalado para [0, 255] (mínimo → 0,
  máximo → 255).
- **Bordas:** filtros espaciais usam reflexão, evitando faixas artificiais de zeros.
- **Domínio da frequência:** procedimento dos slides: a imagem M×N é preenchida com zeros
  até P×Q = 2M×2N, a DFT é centralizada (`fftshift`, equivalente
  a (−1)^(x+y) para P e Q pares), H tem dimensões P×Q centrada em (P/2, Q/2) e o resultado é
  a região M×N do quadrante superior esquerdo de Re{IDFT}. Como H é especificada diretamente
  em P×Q (“alternativa 2”, slides 143–145), o preenchimento **minimiza a intensidade do erro de
  wraparound, mas não o elimina** — em troca, não há o ringing da alternativa 1. O
  preenchimento pode ser desligado na interface para comparar. Gaussiano: H = exp(−D²/2D₀²); Butterworth: H = 1/(1 + (D/D₀)^2n);
  passa-alta = 1 − passa-baixa. Por padrão o resultado é saturado em [0, 255]; como o
  passa-alta remove a componente DC, a imagem fica escura, como nos slides. A opção “escala
  mín–máx” leva o mínimo a 0 e o máximo a 255 para mostrar os detalhes. A média da resposta
  do passa-alta é nula na imagem P×Q completa, mas não necessariamente na região M×N recortada.
- **Ruído gaussiano:** “intensidade e distribuição” foi interpretado como desvio padrão e
  média; a semente também é configurável para permitir repetir a demonstração.
- **Sal e pimenta:** cada pixel é corrompido com probabilidade igual à proporção informada
  (a quantidade exata varia); “distribuição” é a fração de sal entre os pixels corrompidos.
- **PNG:** profundidade e tipo de cor são lidos do cabeçalho IHDR; só são aceitos cinza de
  8 bits e RGB de 8 bits por canal.

## Testes

Instale as dependências de desenvolvimento e rode:

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

Os testes cobrem leitura/exportação, compatibilidade de modos, formato e faixa das saídas,
histogramas, famílias de filtros espaciais e de frequência e reprodutibilidade dos ruídos.

## Estrutura

```text
app.py                 interface Streamlit
src/pdi/io.py          validação e exportação PNG
src/pdi/operations.py  núcleo numérico independente da interface
tests/                 testes automatizados
```
