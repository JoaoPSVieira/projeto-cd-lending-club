# Fichas dos modelos finais

Uma ficha por modelo final (*model card*): o que é, com que dados foi treinado, o que recebe e
devolve, como se comportou e para que serve e **não** serve. Responde ao entregável *"The final
trained models should be saved and documented to enable possible future deployment"*.

Fontes dos números (não há números escritos à mão sem fonte):
- configuração, treino, validação cruzada, ficheiro, hash e versões:
  `reports/results/<tarefa>_frozen.json`, o mesmo que `ModelStore(<tarefa>).card()` devolve
  (tag `modelos-congelados`);
- teste de 2015: `reports/results/<tarefa>_test.csv`, `classification_test_confusion.csv`,
  `*_test_subgroups.csv` e `test_drift.csv` (notebook 05, `docs/05_avaliacao/avaliacao_final.md`).

Os ficheiros dos modelos não estão no Git: estão na pasta `models/` do OneDrive (link no README).

## Como usar

```python
from lending.deployment import ModelStore

taxa = ModelStore("regression")        # modelo final da tarefa, lido do registo congelado
risco = ModelStore("classification")

taxa.predict(pedidos)     # coluna int_rate_prevista (p.p.)
risco.predict(pedidos)    # colunas score e assinalado (score >= 0,57)
risco.card()              # a parte desta ficha que vem do registo congelado
```

`pedidos` é um `DataFrame` com uma linha por pedido e as colunas de entrada já convertidas pelo
`SchemaParser` e limpas pelas regras da Parte 1 (zeros que significam "nunca aconteceu" e
códigos 9 999 999 passados a valor em falta). Antes de prever, o `ModelStore`:
- confirma o hash SHA-256 do ficheiro;
- recusa pedidos sem alguma coluna de entrada;
- recusa números ou datas que venham em texto.

Valores em falta são aceites, porque o pipeline os imputa.

## Pré-processamento guardado (igual nos dois modelos)

O pré-processamento está **dentro** de cada pipeline, ajustado só no treino. Em produção não se
reajusta nada.

| Passo | O que faz |
|---|---|
| `features` (`FeatureBuilder`) | As features novas da Parte 1 (`docs/03_features/features.md`), calculadas linha a linha |
| `pre` → montantes (19 colunas) | Colunas vazias no treino fora; `log1p`; limites nos quantis 0,5% e 99,5% do treino; mediana do treino nos valores em falta, com indicador de falta; padronização |
| `pre` → numéricas (80) | Igual, sem o `log1p` |
| `pre` → categorias (8) | Falta = categoria "em falta"; *one-hot*. As categorias com menos de 0,5% no treino juntam-se numa categoria "rara". Uma categoria nova em produção não dá erro: cai na "rara" ou, se a variável não a tiver, fica com todas as colunas a zero |
| `drop` (só na classificação) | Tira `dti_with_loan` (soma de `dti` e `installment_to_income`) e `issue_year` |
| `model` | O modelo final |

---

## 1. Regressão: taxa de juro (`int_rate`)

### Identificação

| Campo | Valor |
|---|---|
| Modelo | LightGBM (`LGBMEarlyStoppingRegressor`), `learning_rate` 0,05, `num_leaves` 63, até 500 árvores com paragem antecipada nos 15% de treino mais recentes (ficaram 451) |
| Configuração | `618fcc2f32` |
| Ficheiro | `models/regression/lightgbm.joblib` (1,0 MB) |
| SHA-256 | `1662fb9199564aff0452949cf3538125d717d479230838d9789aa8c0e218fb49` |
| Congelado | 2026-11-21, commit `1b4a196`, tag `modelos-congelados` |
| Versões | numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, lightgbm 4.7.0 |

### Dados de treino

370 278 empréstimos aceites emitidos de 2013-01 a 2014-12 (coorte em
`docs/02_preprocessamento/coortes.md`). O treino demorou 26 s.

### Momento de previsão e entradas

**T0, antes do pricing**: quando o pedido chega, com o relatório de crédito, e antes de a
LendingClub atribuir grau e taxa. São 90 colunas de entrada (`ModelStore("regression").columns`):
- o pedido: `loan_amnt`, `term`, `purpose`, `emp_length`, `home_ownership`, `annual_inc`, `dti`,
  `application_type` e os campos do pedido conjunto;
- o histórico de crédito (FICO, contas, utilização, atrasos, consultas), incluindo o segundo
  requerente (`sec_app_*`).

Proibidos, por fuga de informação (`docs/01_formulacao_problema/elegibilidade_colunas.md`):
- `grade`, `sub_grade` e `installment`, que definem ou reconstroem a taxa;
- `issue_d`, que é a data futura do financiamento;
- tudo o que é posterior à concessão.

### Saída

`int_rate_prevista`: a taxa prevista, em pontos percentuais.

### Desempenho

| Métrica | Validação cruzada (6 trimestres de 2013T3 a 2014T4) | Teste 2015 (420 888) | IC 95% no teste |
|---|---|---|---|
| MAE (p.p.) | 2,144 ± 0,419 | 2,690 | [2,685; 2,696] |
| RMSE (p.p.) | 2,697 ± 0,494 | 3,299 | [3,293; 3,305] |
| R² | 0,603 ± 0,157 | 0,416 | [0,413; 0,420] |

*Baselines* no teste: mediana por prazo, com MAE 3,425; mediana, com MAE 3,726.

O modelo foi escolhido pelo MAE médio da validação, uma regra fixada antes do teste. No teste,
o Ridge (2,653) e a Random Forest (2,665) erram um pouco menos.

### Comportamento conhecido

- **Viés crescente em 2015.**
  - O modelo prevê, em média, 1,75 p.p. acima da taxa cobrada.
  - A diferença sobe de +1,45 p.p. em janeiro para +2,09 p.p. em novembro: a taxa real
    desceu, e a prevista não.
  - As entradas quase não mudaram (PSI < 0,04 em todas). O que mudou foi o preço para o mesmo
    perfil (*concept drift*).
- **Puxa as taxas para o meio** (validação): sobrestima os sub-graus A e subestima os F e G.

### Equidade

O viés no teste aumenta com o rendimento: +1,45 p.p. no quintil mais baixo e +2,07 no mais
alto. Por região, fica entre +1,67 e +1,81 p.p.

### Uso pretendido e limites

- **Serve para:** dar uma estimativa inicial da taxa a um pedido novo, como apoio ao pricing.
- **Não serve para:**
  - fixar a taxa sem revisão;
  - pedidos fora da população aprovada pela LendingClub (viés de seleção: só viu empréstimos
    aceites);
  - ser usado longe do período de treino sem retreino.
- **Monitorização:** viés médio por mês, porque a taxa real conhece-se logo; PSI das entradas;
  retreino trimestral (`plano_deployment.md`).

---

## 2. Classificação: risco de *default*

### Identificação

| Campo | Valor |
|---|---|
| Modelo | Regressão logística L2, `C` = 0,1, `class_weight="balanced"`, sem `issue_year` nem `dti_with_loan` |
| Configuração | `7ffecf631c` |
| Limiar | 0,57: o que maximiza o F1 macro nas previsões fora do fold. Fixado antes do teste |
| Ficheiro | `models/classification/regress_o_log_stica_final.joblib` (< 0,1 MB) |
| SHA-256 | `64e18f9bacb0506daa5035ea3387f07ce6c6e3c3a582bd99f694f74eeb2c1cb3` |
| Congelado | 2026-11-21, commit `1b4a196`, tag `modelos-congelados` |
| Versões | numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1 |

### Dados de treino

31 522 empréstimos **de 36 meses** emitidos de 2007-06 a 2011-12, todos com o prazo terminado,
e portanto com o desfecho observado (`coortes.md`).
- **Alvo binário:** Default (Charged Off, Default; no teste, também os *At risk*) contra Good
  standing (Fully Paid).
- **Desequilíbrio:** 12,3% de Default no treino, tratado com pesos das classes, sem
  reamostragem.
- **Tempo de treino:** 1,4 s.

### Momento de previsão e entradas

**Na originação, depois do pricing**: a LendingClub já fixou a taxa, o grau e a prestação. São
100 colunas de entrada (`ModelStore("classification").columns`): as da regressão mais
`int_rate`, `grade`, `sub_grade`, `installment`, `funded_amnt`, `verification_status(_joint)`,
`initial_list_status`, `issue_d` e `earliest_cr_line`.

O `issue_d` é o mês previsto do financiamento e só serve para calcular a antiguidade do crédito
(`issue_d` − `earliest_cr_line`). O ano de emissão foi tirado do modelo.

### Saída

- `score`: o `predict_proba` da classe Default.
- `assinalado`: verdadeiro quando o score é ≥ 0,57.

**O score não é uma probabilidade.**
- Com os pesos balanceados, cada Default pesou cerca de 7 vezes mais no treino, por isso o
  score fica muito acima da taxa real: média de 0,44 no teste, contra 14,9% de Default.
- Serve para ordenar os empréstimos (AUC) e para comparar com o limiar, que está na mesma
  escala.
- Não serve para estimar a taxa de Default nem perdas esperadas.

### Desempenho

| Métrica | Validação cruzada (3 anos, 2009 a 2011) | Teste 2015 (282 996, 36 meses) | IC 95% no teste |
|---|---|---|---|
| F1 macro | 0,570 ± 0,008 | 0,569 | [0,567; 0,572] |
| AUC | 0,668 ± 0,020 | 0,660 | [0,658; 0,663] |
| Recall de Default | 0,257 ± 0,015 | 0,369 | [0,364; 0,374] |
| Accuracy | — | 0,741 | [0,739; 0,742] |

Matriz de confusão no teste (linhas = classe real):

| | Previsto Good standing | Previsto Default |
|---|---:|---:|
| Good standing (240 792) | 194 006 (80,6%) | 46 786 (19,4%) |
| Default (42 204, com os 75 *At risk*) | 26 629 (63,1%) | 15 575 (36,9%) |

*Baselines* no teste:
- taxa de Default do grau: F1 macro 0,527, AUC **0,667**, recall 0,09;
- classe maioritária: F1 macro 0,460, AUC 0,500.

O modelo assinala muito melhor do que a regra do grau, mas **ordena um pouco pior do que o grau
da LendingClub de 2015** (AUC 0,660 contra 0,667). Na validação era ao contrário.

### Comportamento conhecido

- **Assinala 22,0% dos empréstimos de 2015.**
  - A percentagem desce de 24,9% em janeiro para 20,5% em dezembro, com a taxa real estável.
  - O limiar fixo deixa de corresponder ao mesmo risco: tem de ser revisto.
- **Entre os assinalados, 25,0% entram em default**, contra 14,9% na coorte.
- **A população de 2015 é muito diferente da de 2007–2011:** PSI de 0,485 no `purpose`, 0,429
  no `dti` e 0,371 no FICO. Mesmo assim, a AUC ficou estável.

### Equidade

Por quintil de rendimento:

| Quintil | Default real | Assinalados | Falsos alarmes (Good standing assinalados) |
|---|---:|---:|---:|
| Q1 (< 36 mil $) | 20,4% | 53,4% | 49,9% |
| Q5 (≥ 89 mil $) | 11,1% | 6,8% | 5,9% |

O quintil mais baixo é assinalado 7,8 vezes mais do que o mais alto, para um risco real só 1,8
vezes maior. Por região, os falsos alarmes ficam entre 18,4% e 21,8%.

### Uso pretendido e limites

- **Serve para:** assinalar empréstimos para **revisão manual** e ordenar uma carteira por
  risco, como segunda opinião ao lado do grau da LendingClub.
- **Não serve para:**
  - recusar automaticamente: os falsos alarmes caem sobretudo nos rendimentos baixos;
  - estimar probabilidades ou perdas;
  - empréstimos de **60 meses**, que não estiveram no treino nem no teste;
  - pedidos fora da população aprovada.
- **Monitorização:** a percentagem assinalada e a distribuição do score todos os meses; o PSI
  das entradas; os falsos alarmes por rendimento quando os desfechos chegarem (36 meses
  depois); retreino anual (`plano_deployment.md`).
