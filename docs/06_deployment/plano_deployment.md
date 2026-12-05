# Plano de deployment

Responde à fase 6 do enunciado: *"Describe a deployment plan covering the prediction point,
required inputs, saved preprocessing, monitoring, and the limits."* Descreve como os três modelos
finais seriam usados na LendingClub, como se vigiam e quando se treinam de novo.

O projeto não põe nenhum serviço em produção. Entrega o que esse serviço precisa:
- os modelos gravados, com hash (`models/`, no OneDrive);
- a classe que os carrega, valida os pedidos e prevê (`ModelStore`);
- a monitorização (`Monitor`, em `src/lending/deployment.py`);
- as fichas dos modelos (`fichas_modelos.md`);
- a demonstração com 2015 como produção simulada (`notebooks/06_deployment.ipynb`).

| Modelo | Tarefa | Ficheiro | Treino |
|---|---|---|---|
| LightGBM | Taxa de juro (regressão) | `models/regression/lightgbm.joblib` | 2013-01 a 2014-12 |
| Regressão logística, limiar 0,57 | Risco de *default* (classificação) | `models/classification/regress_o_log_stica_final.joblib` | 2007-06 a 2011-12, 36 meses |
| k-means, k = 4 | Perfis de mutuários (clustering) | `models/clustering/k_means.joblib` | 2007-06 a 2014-12 |

---

## 1. O percurso de um pedido

```mermaid
flowchart LR
    A[Pedido + relatório de crédito] --> B[Conversão e limpeza<br/>SchemaParser + regras da Parte 1]
    B --> C["T0: regressão<br/>taxa sugerida"]
    C --> D[Pricing da LendingClub<br/>grau, taxa, prestação]
    D --> E["Originação: classificação<br/>score e alerta"]
    E -->|assinalado| F[Revisão por um analista]
    E -->|não assinalado| G[Segue o processo normal]
    B --> H["Clustering<br/>perfil do mutuário"]
    H --> I[Relatórios da carteira]
```

Os modelos **apoiam** decisões e não as tomam:
- a taxa sugerida é revista no pricing;
- o alerta manda o pedido a um analista e não o recusa;
- o perfil serve para descrever a carteira.

## 2. Momento de previsão

| Modelo | Quando | O que já se sabe | O que **não** pode entrar |
|---|---|---|---|
| Regressão | **T0**: o pedido chegou e o relatório de crédito foi consultado | O pedido (montante, prazo, finalidade, emprego, rendimento, habitação, DTI) e o histórico de crédito | `grade`, `sub_grade`, `installment` (definem ou reconstroem a taxa) e `issue_d` (data futura do financiamento) |
| Classificação | **Originação**: depois do pricing, antes do financiamento | Tudo o de T0 + a taxa, o grau, o sub-grau, a prestação, o montante financiado, a verificação do rendimento e o mês previsto do financiamento (`issue_d`) | Tudo o que é posterior à concessão: pagamentos, recuperações, `last_fico_*`, `hardship_*`, `settlement_*` |
| Clustering | Qualquer momento a partir de T0 | O perfil de crédito | O desfecho e o que é posterior à concessão |

O alvo da classificação, o *default*, só se conhece no fim do prazo, 36 meses depois. Isto decide
a monitorização (secção 5) e o retreino (secção 6).

## 3. Entradas obrigatórias

- **Colunas.** Um pedido completo tem as **100 colunas** de entrada da classificação
  (`ModelStore("classification").columns`). As da regressão (90) e as do clustering (13) são
  subconjuntos dessas. A elegibilidade de cada coluna está em
  `docs/01_formulacao_problema/elegibilidade_colunas.md` e as features novas em
  `docs/03_features/features.md`.
- **Formato.** Cada pedido tem de passar primeiro pelas mesmas regras fixas da Parte 1. Nenhuma
  aprende com os dados:
  1. conversão de tipos com o `SchemaParser`: percentagens sem "%", prazo em meses, datas
     mês-ano, antiguidade no emprego em anos;
  2. `recode_disguised_missing`: um 0 em "meses desde o último atraso/registo" com contagem 0
     passa a "nunca aconteceu" (valor em falta);
  3. `recode_cap_codes`: os códigos de teto 9 999 999 passam a valor em falta.

  As 6 colunas destas regras fazem parte das entradas.
- **Valores em falta** são aceites, porque o pipeline imputa-os. **Categorias novas** não dão erro:
  caem na categoria "rara" do *one-hot* ou ficam a zeros (ver as fichas).
- **Validação na entrada.** `ModelStore.check` recusa um pedido sem alguma coluna de entrada ou
  com números e datas em texto, e diz quais (notebook 06, secção 2).
- **`issue_d` na classificação e no clustering:** é o mês previsto do financiamento. Serve só para
  calcular a antiguidade do crédito (`issue_d` − `earliest_cr_line`); o ano de emissão não entra
  no modelo de risco.

## 4. Pré-processamento guardado

Cada ficheiro `.joblib` guarda um `Pipeline` inteiro, ajustado só no treino. Em produção aplica-se
o mesmo objeto, **sem reajustar nada**. Reescrever o pré-processamento à parte criaria o risco de
o modelo receber dados preparados de outra forma (*training-serving skew*).

| Modelo | Passos do pipeline |
|---|---|
| Regressão | `FeatureBuilder` → `ColumnTransformer` (montantes: `log1p`, limites nos quantis 0,5% e 99,5%, mediana + indicador de falta, padronização; numéricas: igual sem `log1p`; categorias: "em falta" + *one-hot*) → LightGBM |
| Classificação | O mesmo → `ColumnDropper` (`dti_with_loan`, `issue_year`) → regressão logística |
| Clustering | `FeatureBuilder` → `ColumnTransformer` (8 variáveis: `log1p` no rendimento, limites, mediana, padronização) → k-means |

**Integridade e versões:**
- **Hash.** O SHA-256 de cada ficheiro está em `reports/results/<tarefa>_frozen.json`. O
  `ModelStore` confirma-o antes de carregar o modelo e recusa um ficheiro diferente.
- **Versões.** Os ficheiros `joblib` dependem das versões das bibliotecas. O registo guarda-as
  (numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, lightgbm 4.7.0), e o `requirements.txt` fixa as
  mesmas. Em produção usa-se esse ambiente; mudar de versão obriga a treinar e gravar de novo.
- **Origem.** O registo guarda o commit do código que treinou cada modelo.

Para usar:

```python
from lending.deployment import ModelStore

ModelStore("regression").predict(pedidos)       # int_rate_prevista
ModelStore("classification").predict(pedidos)   # score, assinalado (score >= 0,57)
ModelStore("clustering").predict(pedidos)       # grupo, nome
```

## 5. Monitorização

Todos os meses, `Monitor(ModelStore(tarefa), dados_de_treino).report(pedidos_do_mês)` compara o
mês com o treino. Dá os sinais, um estado (ok / atenção / alerta) e o motivo.

| Sinal | Modelo | Quando se vê | Atenção | Alerta |
|---|---|---|---|---|
| PSI máximo das entradas (*data drift*) | Os três | Logo | ≥ 0,10 | ≥ 0,25 |
| Viés da taxa (prevista − cobrada) | Regressão | Logo: a taxa cobrada conhece-se no pricing | ≥ 0,5 p.p. | ≥ 1,0 p.p. |
| % assinalada face ao treino (25,3%) | Classificação | Logo | ≥ 2,5 p.p. | ≥ 5 p.p. |
| PSI do score | Classificação | Logo | ≥ 0,10 | ≥ 0,25 |
| PSI da mistura dos 4 grupos | Clustering | Logo | ≥ 0,10 | ≥ 0,25 |

De onde vêm os limiares (foram fixados antes de olhar para 2015):
- PSI: a convenção de risco de crédito;
- viés: metade do MAE da validação (~2,1 p.p.);
- % assinalada: 5 p.p. são ~40% mais revisões manuais.

**Além do `Monitor`:**
- **Equidade, todos os meses:** a % assinalada por quintil de rendimento. Vê-se logo e é a
  primeira indicação de falsos alarmes concentrados. O `Monitor` atual não separa por rendimento;
  o cálculo é o do `subgroup_table` do notebook 05.
- **Desempenho real, quando os desfechos chegam** (36 meses depois): F1 macro, AUC, recall de
  *default* e falsos alarmes por quintil de rendimento, como no notebook 05. Inclui a comparação
  com a ordenação pelo grau da LendingClub.

**O que 2015 teria mostrado** (notebook 06, secção 3):
- **Regressão:** alerta desde **janeiro**, pelo viés (+1,45 p.p., a subir até +2,09 em novembro),
  com as entradas estáveis (PSI ≤ 0,05). Mudou o preço para o mesmo perfil (*concept drift*).
- **Classificação:** alerta todos os meses pelas entradas (PSI do `purpose` ~0,5, do `int_rate`
  até 0,81). O score ficou estável (PSI ≤ 0,03). A % assinalada desceu de 24,9% para ~20%:
  "atenção" em junho, "alerta" em outubro.
  - O PSI das entradas fica sempre alto neste modelo, porque o treino tem 3 a 4 anos de atraso
    (o desfecho demora 36 meses). O sinal que pede ação é a % assinalada.
- **Clustering:** ok todos os meses (PSI da mistura ≤ 0,014).

## 6. Retreino e novas versões

| Modelo | Quando | Com que dados | Regra para substituir o modelo em produção |
|---|---|---|---|
| Regressão | Todos os **trimestres**; mais cedo se o viés der "atenção" (≥ 0,5 p.p.) em **dois meses seguidos** ou "alerta" (≥ 1 p.p.) num mês | Os empréstimos dos 2 anos mais recentes (a janela do treino atual), com os folds trimestrais da validação | O novo modelo tem de ter MAE menor do que o atual nos trimestres mais recentes |
| Classificação | Todos os **anos**. Se a % assinalada der "alerta" entre retreinos, rever o limiar com a área de risco sem esperar (ver abaixo) | Os empréstimos de 36 meses cujo prazo já terminou: o desfecho tem de ser observável na data do retreino | Validação temporal com os folds anuais; limiar escolhido de novo nas previsões fora do fold, nunca nos dados de produção; comparação com a ordenação pelo grau da LendingClub |
| Clustering | Todos os anos, ou se o PSI da mistura der "atenção" | Os empréstimos dos anos mais recentes | Voltar a dar os nomes pela regra das medianas; medir a concordância com os grupos anteriores (ARI), para os relatórios não mudarem de sentido sem aviso |

**Revisão do limiar entre retreinos** (recomendação 2 do sumário). Quando a % assinalada se afasta
da do treino sem a taxa real de *default* mudar, o limiar fixo deixa de corresponder ao mesmo
risco. Ainda não há desfechos para escolher outro limiar pelo F1. Por isso, a decisão é da área de
risco, com uma de duas regras:
- manter o número de revisões: o limiar passa a ser o quantil do score dos meses recentes que dá a
  % assinalada do treino;
- manter o limiar e aceitar menos revisões.

A decisão fica registada como uma versão nova do modelo (secção 6).

Enquanto o modelo de risco não superar claramente o grau da LendingClub na AUC, o grau continua
a ser a referência e o modelo é uma segunda opinião. Em 2015, o grau ordenou ligeiramente melhor
(0,667 contra 0,660).

**Cada versão nova segue o processo do bloco 8:**
1. validação cruzada (`scripts/run_cv.py`);
2. gravação (`scripts/freeze_models.py`): novo `.joblib`, JSON com hash, commit e versões;
3. commit e tag;
4. avaliação num período posterior que o treino não viu;
5. atualização das fichas.

As versões anteriores (ficheiro + JSON) ficam guardadas, para se poder voltar atrás.

## 7. Limites

- **Viés de seleção.**
  - Os modelos só viram empréstimos **aceites e financiados**. Não se aplicam aos pedidos que
    a LendingClub recusaria, nem a outra plataforma.
  - O enunciado lembra que associação não é causalidade: o score e o perfil não explicam *porque*
    é que alguém falha.
- **Pedidos conjuntos.** Todos os empréstimos de treino são individuais; em 2015 há 511 pedidos
  conjuntos. Os campos conjuntos e os do segundo requerente estavam vazios no treino, e o pipeline
  ignora-os. Para um pedido conjunto, os modelos só olham para o requerente principal, por isso
  esses pedidos devem ir para revisão manual até haver dados para treinar.
- **Prazo.** O modelo de risco só viu empréstimos de **36 meses**, no treino e no teste. Não deve
  ser usado nos de 60 meses.
- **Tempo.** Os modelos degradam-se: a regressão ganhou um viés de +1,75 p.p. num ano, e o
  classificador vê uma população muito diferente da do treino. Sem o retreino da secção 6, não
  devem ser usados.
- **O score de risco não é uma probabilidade.** Com os pesos balanceados, a média é 0,44 contra
  14,9% de *default* real. Serve para ordenar e para comparar com o limiar; não serve para estimar
  perdas.
- **Equidade.**
  - Em 2015, os falsos alarmes foram de 49,9% no quintil de rendimento mais baixo e de 5,9% no
    mais alto. Por isso, o modelo de risco nunca deve recusar automaticamente.
  - Antes de qualquer uso automático, as áreas de risco e jurídica têm de definir um limite
    aceitável de falsos alarmes por escalão de rendimento, e esse valor tem de ser medido todos os
    meses.
  - A geografia (estado, região) não entra nos modelos, mas pode estar representada por outras
    variáveis. O erro por região mede-se no notebook 05.
- **A regressão sugere, não decide.** Puxa as taxas para o meio: sobrestima os sub-graus A e
  subestima os F e G. É uma estimativa inicial para o pricing.
- **O clustering descreve, não decide.** A estrutura é fraca (silhueta 0,14): os 4 grupos são uma
  segmentação estável de um contínuo, e não grupos naturais. Serve para relatórios da carteira e
  para perguntas de negócio. Por exemplo, a recomendação 5 do sumário pede para comparar o preço
  dos "Endividados" com o do "Rendimento alto" dentro do mesmo prazo.
- **Técnicos.**
  - Os pedidos têm de chegar convertidos e limpos (secção 3).
  - Os modelos não estão no Git (OneDrive, link no README).
  - O ambiente tem de ter as versões do `requirements.txt`.
  - Não há um serviço (API) implementado: o `ModelStore` é a peça que esse serviço chamaria.

## 8. Ligação ao sumário executivo

| Recomendação do sumário executivo | Onde está no plano |
|---|---|
| 1. Retreinar o modelo de taxa todos os trimestres e acompanhar todos os meses o viés; retreinar logo que passe de 0,5 p.p. em dois meses seguidos | Secções 5 (viés) e 6 (regressão) |
| 2. Usar o modelo de risco para escolher os empréstimos a rever, e não para recusar; vigiar a % assinalada | Secções 1, 5 (% assinalada) e 7 (equidade) |
| 3. Retreinar o modelo de risco todos os anos e compará-lo com o grau da LendingClub | Secção 6 (classificação) |
| 4. Definir com as áreas de risco e jurídica um limite de falsos alarmes por escalão de rendimento, e medi-lo todos os meses | Secções 5 (equidade) e 7 (equidade) |
| 5. Rever o preço do segmento "Endividados" | Secção 7 (clustering) |
