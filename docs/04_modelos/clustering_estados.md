# Clustering de estados (Fase 4 e 5)

Bloco 7 do plano da Parte 2. Agrupa os estados dos EUA pelos agregados dos pedidos feitos em cada
um, aceites e rejeitados, entre 2007-06 e 2014-12. Compara dois algoritmos (k-means e hierárquico
de Ward), escolhe o número de grupos, avalia a estabilidade e descreve os grupos, com um mapa. O
clustering de mutuários está em `clustering.md`.

| Ficheiro | Conteúdo |
|---|---|
| `notebooks/04d_clustering.ipynb` | Secções 9 a 12, com os resultados gravados |
| `src/lending/clustering.py` | Agregados, pré-processamento e estabilidade (`StateAggregator`), grelhas (`kmeans_spec`, `ward_spec`, `ClusterGrid`), medidas (`ClusterEvaluator`) |
| `tests/test_clustering.py` | 69 testes (mutuários e estados) |
| `reports/results/clustering_states*.csv` | Resultados (secção 9 deste documento) |
| `reports/figures/mod_clu_est_*.png` | Figuras do relatório |
| `data/processed/clustering/states/` | Grupo de cada estado em cada configuração (fora do git) |

---

## 1. Requisitos do enunciado

| Requisito | Onde |
|---|---|
| Exemplo do enunciado: *"States, based on aggregate approval rates, requested amounts, and risk scores, combining accepted and rejected files"* | As 5 variáveis incluem as três (secção 2) |
| *"Apply at least two clustering algorithms"* | k-means e hierárquico de Ward (04d, secção 10) |
| *"Vary their relevant hyperparameters, including the number of clusters"* | k de 2 a 6 nos dois; número de inícios do k-means (secção 10) |
| *"Describe the resulting groups and assess their stability and interpretability"* | Estabilidade (secções 10 e 11); perfis, mapa de calor e mapa dos EUA (secção 12) |
| *"For clustering, use appropriate internal measures alongside substantive interpretation"* | WSS, silhueta, Davies-Bouldin e Dunn, comparadas com dados sem grupos (secção 11), e a leitura dos grupos (secção 12) |
| *"Prepare one comparison table for each task, including baselines"* | `clustering_states_comparison.csv`, com uma partição aleatória e os quartis da taxa de aprovação como referências |
| *"Discuss ... selection bias, unequal follow-up, temporal change, and fairness"* | Secção 8 deste documento; 04d, secções 11 e 12 |

---

## 2. Dados e variáveis

- **Coorte:** 466 124 empréstimos aceites e 3 424 228 pedidos rejeitados do desenvolvimento
  (2007-06 a 2014-12). Saem 21 rejeitados sem estado. O teste de 2015 não é usado.
- **Unidade:** um estado (50 estados e o Distrito de Columbia).
- **Variáveis do ajuste** (`STATE_FEATURES`, calculadas por `StateAggregator.table`):

  | Variável | Cálculo | Porquê assim |
  |---|---|---|
  | `approval_rate` | Aceites / (aceites + rejeitados), em % | Pedida no enunciado |
  | `amount_accepted` | Montante médio dos aceites | Média, porque os montantes são valores redondos: a mediana é exatamente 12 000 USD em metade dos estados |
  | `amount_rejected` | Montante médio pedido nos rejeitados | Igual |
  | `dti` | DTI mediano de todos os pedidos | Mediana, porque há valores até 1000% nos rejeitados |
  | `risk_score` | *Risk score* médio de todos os pedidos até 2013-10 | A 2013-11-06 os rejeitados passam de FICO para VantageScore, e as escalas não se podem misturar |

- **Mínimo de 1 000 pedidos** (`StateAggregator.profiles`):
  - ND, ID, ME, IA e NE têm 47 a 211 pedidos e ficam fora do ajuste. O estado seguinte tem 7 844, por isso qualquer mínimo entre 212 e 7 844 separa os mesmos cinco. Ficam **46 estados**.
  - A mesma regra aplica-se ao *risk score*. O do Mississippi vem de 515 pedidos, porque 96% dos pedidos do estado são de 2014. Fica em falta e é imputado.
- **Pré-processamento** (`StateAggregator.pipeline`): imputação pela mediana e padronização. Não
  há logaritmo nem *clipping*, porque cada valor já resume milhares de pedidos (a maior assimetria
  é 0,77).
- **Correlações:** o *risk score* e o montante dos rejeitados têm 0,87 (Spearman). Ficam as duas,
  porque o enunciado as pede, e a secção 5 mostra que os grupos quase não dependem disso.

---

## 3. Algoritmos e grelha

| Algoritmo | Grelha | Detalhes |
|---|---|---|
| k-means (`kmeans_spec`) | k de 2 a 6 | `n_init=1000`, semente 42; cerca de 4 s por ajuste |
| Hierárquico de Ward (`ward_spec`) | k de 2 a 6 | Determinístico; cada k é um corte da mesma árvore; instantâneo |

- **Porquê o Ward e não o GMM dos mutuários:** com 5 variáveis, 4 gaussianas de covariância completa
  têm 83 parâmetros, para 46 estados.
- **Porquê 1 000 inícios.** Com poucos pontos há muitos mínimos locais. Com 10 inícios, como nos
  mutuários, os grupos mudavam com a semente em todos os k:

  | k | ARI médio entre 5 sementes, 10 inícios | 1 000 inícios (médio / mínimo) |
  |---|---|---|
  | 2 | 0,91 | 1,00 / 1,00 |
  | 3 | 0,84 | 1,00 / 1,00 |
  | 4 | 0,75 | 1,00 / 1,00 |
  | 5 | 0,77 | 0,90 / 0,83 |
  | 6 | 0,56 | 0,63 / 0,44 |

- **Medidas** (`ClusterEvaluator`): as dos mutuários, mas calculadas em todos os pontos, sem amostras.
- **Dendrograma:** calculado com o SciPy. O notebook confirma que os cortes da árvore dão os mesmos
  grupos que a grelha.

---

## 4. Resultados

| k | Silhueta k-means | Silhueta Ward | Concordância k-means / Ward (ARI) | Amostras sem grupos com silhueta igual ou maior |
|---|---|---|---|---|
| 2 | **0,306** | 0,256 | 87% (0,54) | 18% |
| 3 | 0,289 | **0,274** | 87% (0,66) | 6,5% |
| **4** | 0,291 | 0,273 | 74% (0,55) | **6%** |
| 5 | 0,276 | 0,244 | 85% (0,68) | 13,5% |
| 6 | 0,238 | 0,227 | 61% (0,43) | 74% |

- **A última coluna é uma referência nula.** Aplica-se o mesmo k-means a 200 amostras de 46 pontos
  de uma só normal, com as correlações dos dados, ou seja, sem grupos. Nenhum k fica abaixo dos 5%
  habituais: **não há prova de que os estados formem grupos separados**.
- **Dendrograma:** a última fusão, a mais cara (30% da WSS total), separa 16 estados, quase todos do
  Sul e do Midwest, dos outros 30. Esse grupo mantém-se inteiro no Ward de k = 2 a 6.

**Tabela de comparação** (k = 4; ARI e concordância face ao k-means):

| Método | Silhueta | Davies-Bouldin | Dunn | ARI | Concordância | ARI ao tirar um estado |
|---|---|---|---|---|---|---|
| Partição aleatória (média de 1 000) | -0,090 | 7,12 | 0,067 | 0,00 | 37% | — |
| Quartis da taxa de aprovação | 0,064 | 2,40 | 0,075 | 0,32 | 59% | — |
| **k-means** | **0,291** | 1,23 | **0,133** | 1 | 100% | **0,95** |
| Ward | 0,273 | **1,09** | 0,129 | 0,55 | 74% | 0,77 |

---

## 5. Estabilidade

`StateAggregator.stability` refaz tudo (imputação, padronização e ajuste) com cada variante dos dados
e compara os grupos com os originais, nos estados em comum. ARI médio do k-means, com o pior caso entre
parênteses:

| Teste | Variantes | k = 2 | k = 3 | k = 4 | k = 5 | k = 6 |
|---|---|---|---|---|---|---|
| Sem um estado | 46 | 0,95 (0,67) | 0,89 (0,60) | **0,95 (0,88)** | 0,85 (0,66) | 0,57 (0,42) |
| Sem uma variável | 5 | 0,67 (0,47) | 0,71 (0,46) | **0,78 (0,58)** | 0,69 (0,44) | 0,48 (0,32) |
| Metade dos pedidos | 10 | 0,79 (0,54) | 0,85 (0,62) | 0,85 (0,61) | 0,76 (0,43) | 0,48 (0,37) |
| Um período | 2 | 0,57 (0,39) | 0,54 (0,53) | 0,69 (0,49) | 0,69 (0,55) | 0,47 (0,45) |

Em k = 4:
- **Variáveis:** sem o montante dos rejeitados, 98% dos estados ficam no mesmo grupo, e sem o *risk score* 96%. As que mais contam são o DTI (74%) e o montante dos aceites (76%).
- **Períodos:** só com 2013–2014, 96% dos estados ficam no mesmo grupo; só com 2007–2012, 70%. Os grupos descrevem sobretudo os dois últimos anos, que têm 78% dos pedidos.
- **O Ward é menos estável** nos quatro testes: 0,77, 0,39, 0,57 e 0,59.

---

## 6. Escolha: k-means com k = 4

- **A favor:** é o k mais estável ao tirar um estado ou uma variável, as sementes dão sempre os mesmos
  grupos, é (com k = 3) o que mais se afasta dos dados sem grupos, e descreve mais do que "melhor" e "pior" crédito.
- **Contra:** a silhueta é máxima em k = 2 (0,306 contra 0,291) e o Ward concorda mais em k = 3 e 5.
- **Porque não k = 2:** os dados sem grupos também têm a silhueta mais alta em k = 2 (0,279 em média,
  contra 0,255 em k = 4). A vantagem de 0,015 não é sinal de melhores grupos.

O Ward com k = 4 é a solução do segundo algoritmo.

---

## 7. Os quatro grupos

Os nomes são dados por regra (o extremo de uma variável em cada grupo), verificada no notebook. Os
valores são médias dos estados, cada um com o mesmo peso. O juro e o *default* são dos empréstimos de
cada grupo, calculados depois do ajuste com as regras dos mutuários.

| Grupo | Estados | Aprovação | Aceites (USD) | Rejeitados (USD) | DTI | *Risk score* | Juro | *Default* (IC 95%) |
|---|---|---|---|---|---|---|---|---|
| **Aprovação alta** | AZ, CA, CO, CT, FL, MN, NV, NY, OR, RI, WA | 13,7% | 13 915 | 13 191 | 17,1% | 651 | 13,8% | 15,1% [15,0; 15,3] |
| **Montantes altos** | AK, DC, IL, MA, MD, NJ, VA | 13,4% | 15 218 | 12 980 | 16,2% | 646 | 13,8% | 14,4% [14,2; 14,7] |
| **DTI alto** | HI, KS, MT, NH, NM, SD, UT, VT, WV, WY | 12,0% | 14 234 | 13 844 | 21,5% | 652 | 13,9% | 13,1% [12,7; 13,6] |
| **Aprovação baixa** | AL, AR, DE, GA, IN, KY, LA, MI, MO, MS, NC, OH, OK, PA, SC, TN, TX, WI | 9,9% | 14 324 | 11 992 | 19,5% | 640 | 13,9% | 14,9% [14,7; 15,1] |

- **Os grupos são em grande parte regiões,** sem a localização ter entrado no ajuste. "Aprovação baixa"
  é um bloco quase contínuo do Sul e do Midwest.
- **"Aprovação baixa" é o grupo mais nítido** (silhueta média de 0,45). **"Montantes altos" é o mais
  fraco** (0,02), e o Ward põe 6 dos seus 7 estados com "Aprovação alta".
- **Os grupos quase não separam o risco dos empréstimos concedidos:** o *default* vai de 13,1% a 15,1%,
  contra 8,6% a 19,1% nos grupos de mutuários. Para o risco conta o perfil do mutuário.

---

## 8. Limitações

- **Estrutura fraca:** os estados são um contínuo. Os grupos são uma segmentação estável, e não categorias naturais.
- ***Selection bias:*** os agregados descrevem quem pediu crédito à LendingClub em cada estado, e não a
  população. O *default* só existe para os pedidos aceites.
- **A taxa de aprovação é a % de pedidos financiados.** Um pedido aprovado que não chegou a ser financiado
  não está em nenhum dos ficheiros.
- **Datas diferentes:** os aceites têm o mês do financiamento e os rejeitados o dia do pedido.
- **Mudança temporal:** os grupos descrevem sobretudo 2013–2014, e o *risk score* só vai até 2013-10.
- ***Follow-up* desigual:** só afeta o *default*, que usa apenas os empréstimos com o desfecho observável.
- **Cada estado pesa o mesmo:** "DTI alto" tem 10 estados e 5% dos pedidos.
- ***Fairness:*** o estado pode ser um *proxy* de características protegidas. Os grupos são descritivos, não
  entram em nenhum modelo e não devem ser usados para aprovar ou fixar a taxa de um pedido.

---

## 9. Resultados gravados (`reports/results/`)

| Ficheiro | Conteúdo |
|---|---|
| `clustering_states_table.csv` | Agregados dos 51 estados, incluindo os cinco fora do ajuste |
| `clustering_states.csv` | Uma linha por configuração do k-means (5) e do Ward (5): medidas internas e tempos |
| `clustering_states_seeds.csv` | ARI entre sementes, com 10 e com 1 000 inícios |
| `clustering_states_null.csv` | Silhueta do k-means em 200 amostras sem grupos, por k |
| `clustering_states_stability.csv` | Os quatro testes de estabilidade, por algoritmo, k e variante |
| `clustering_states_comparison.csv` | Tabela de comparação com as referências (k = 4) |
| `clustering_states_groups.csv` | Os quatro grupos finais: perfil, risco e estados |

---

## 10. Como correr

- **Antes:** `01_preprocessamento.ipynb` (gera `aceites_dev.pkl`) e `01b_rejeitados.ipynb` (gera
  `rejeitados_dev.pkl`).
- As secções 9 a 12 fazem parte do `04d_clustering.ipynb` e seguem o mesmo `RECALCULAR` (ver
  `clustering.md`, secção 11).
- **O mapa usa o plotly.** Precisa de internet para ir buscar as fronteiras dos estados, e do Chrome para
  exportar o PNG (pacote kaleido). Sem o Chrome, o notebook avisa e continua; a imagem já está em
  `reports/figures/mod_clu_est_mapa.png`.

---

## 11. Perguntas prováveis na defesa

- **Porquê 1 000 pedidos de mínimo?** Há um buraco nos dados entre 211 e 7 844. Qualquer valor no meio dá a
  mesma divisão, e foi escolhido antes de correr qualquer modelo.
- **Porque não escolheram o k com a maior silhueta?** Porque a silhueta favorece k = 2 mesmo em dados sem
  grupos. O k = 4 é o mais estável.
- **Então os grupos existem?** Não há prova de que sejam grupos separados. São uma segmentação estável, e o
  facto de coincidirem com regiões que não entraram no ajuste dá-lhes alguma credibilidade.
- **Se o Ward e o k-means minimizam a WSS, porque dão grupos diferentes?** O Ward junta de baixo para cima e
  nunca desfaz uma fusão. O k-means pode mudar qualquer estado em cada iteração, e por isso chega a uma WSS
  4% a 7% mais baixa.
- **Como se lê o dendrograma?** A altura de cada fusão é √(2 × subida da WSS). Cortar na horizontal dá tantos
  grupos quantos os ramos cortados.
- **A LendingClub discrimina o Sul?** Os dados não chegam para o dizer. O *risk score* médio também é mais
  baixo nesses estados, e a aprovação acompanha-o.
