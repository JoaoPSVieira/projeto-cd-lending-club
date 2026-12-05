"""
Operacionalização: os modelos finais prontos a usar (fase 6, bloco 9)

Requisitos do enunciado:
    - "The final trained models should be saved and documented to enable possible future
      deployment": os pipelines finais já foram gravados pelo scripts/freeze_models.py
      (models/<tarefa>/*.joblib, fora do Git) e descritos em reports/results/<tarefa>_frozen.json.
      O ModelStore lê-os daí, confirma o hash de cada ficheiro e dá a ficha de cada modelo.
    - "Describe a deployment plan covering the prediction point, required inputs, saved
      preprocessing, monitoring, and the limits": o pré-processamento guardado está dentro de
      cada pipeline (features novas, imputação, limites, padronização e codificação, ajustados
      só no treino). O ModelStore diz que colunas de entrada são obrigatórias e recusa pedidos
      sem elas ou com tipos errados, antes de prever.

Na regressão e na classificação, não treina nem escolhe nada: usa só o que a tag
modelos-congelados fixou. O clustering de mutuários é descritivo e não tem teste, por isso não
foi congelado no bloco 8: freeze_borrower_clusters() grava-o agora, com a configuração escolhida
no notebook 04d (k-means, k = 4) e no mesmo formato (joblib + JSON com hash).
"""

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from lending import config
from lending.clustering import BorrowerProfiles, ClusterEvaluator, kmeans_spec
from lending.evaluation import positive_proba
from lending.experiment import RESULTS_DIR, TASKS, CrossValidationRunner
from lending.final_evaluation import (MODELS_DIR, file_sha256, frozen_path, load_frozen,
                                      load_pipeline, write_frozen)
from lending.schema import ACCEPTED_SCHEMA
from lending.storage import PickleStore

# Tipos do schema da Parte 1 que, depois da conversão, têm de chegar como números ou datas
NUMERIC_KINDS = {"number", "term", "emp_length"}
DATE_KINDS = {"month_year"}

# Clustering de mutuários: a escolha do notebook 04d (secção 6)
N_GROUPS = 4


def name_groups(table, labels):
    """
    Nomes dos grupos pela regra do notebook 04d (secção 7): cada nome vai para o grupo com a
    mediana mais extrema da sua variável, em unidades originais

    Parameters:
        table (pd.DataFrame): BorrowerProfiles().table(dados)
        labels (np.ndarray): Grupo de cada linha

    Returns:
        dict[int, str]: Grupo -> nome

    Raises:
        ValueError: Se dois nomes calharem no mesmo grupo (a regra deixava de servir)
    """
    medians = table.groupby(labels).median()
    names = {int(medians["fico_range_low"].idxmax()): "FICO alto",
             int(medians["annual_inc"].idxmax()): "Rendimento alto",
             int(medians["credit_history_years"].idxmin()): "Historial curto",
             int(medians["dti"].idxmax()): "Endividados"}
    if len(names) != N_GROUPS:
        raise ValueError(f"A regra dos nomes não dá um grupo diferente para cada nome: {names}")
    return names


def freeze_borrower_clusters(data=None, models_dir=MODELS_DIR, results_path=None):
    """
    Grava o clustering de mutuários pronto a usar: pré-processamento + k-means (k = 4)

    Ajusta como o notebook 04d: o pipeline do BorrowerProfiles e o k-means (10 inícios,
    semente 42) em todos os empréstimos de desenvolvimento (2007-06 a 2014-12; o teste de 2015
    nunca é usado). Dá os nomes aos grupos com a mesma regra e mede o agrupamento com o
    ClusterEvaluator. Grava models/clustering/k_means.joblib (fora do Git) e
    reports/results/clustering_frozen.json, no formato dos modelos supervisionados, para o
    ModelStore("clustering") confirmar o hash antes de usar.

    Parameters:
        data (pd.DataFrame | None): Empréstimos de desenvolvimento; por omissão, config.ACCEPTED_DEV_PKL
        models_dir (Path): Pasta dos modelos
        results_path (Path | None): JSON; por omissão, reports/results/clustering_frozen.json

    Returns:
        dict: O registo gravado
    """
    if data is None:
        data = PickleStore.load(config.ACCEPTED_DEV_PKL, expected_type=pd.DataFrame)
    profiles = BorrowerProfiles()
    spec = kmeans_spec([N_GROUPS])
    cid, params = spec.configs()[0]

    start = time.perf_counter()
    pipe = Pipeline(profiles.pipeline().steps + [("model", spec.make(params))])
    labels = pipe.fit_predict(data[profiles.source_columns()])
    fit_seconds = round(time.perf_counter() - start, 1)
    names = name_groups(profiles.table(data)[profiles.features], labels)
    internal = ClusterEvaluator().evaluate(pipe[:-1].transform(data[profiles.source_columns()])
                                           .to_numpy(dtype="float64"), labels)

    path = models_dir / "clustering" / "k_means.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"task": "clustering", "model": spec.name, "config_id": cid,
                 "fit_seconds": fit_seconds, "pipeline": pipe}, path, compress=3)
    shares = 100 * np.bincount(labels, minlength=N_GROUPS) / len(labels)
    entry = {"model": spec.name, "config_id": cid, "params": params, "threshold": None,
             "drop_features": [], "cv": None,
             "group_names": {str(g): names[g] for g in sorted(names)},
             "group_shares": {names[g]: round(float(shares[g]), 1) for g in sorted(names)},
             "internal": {k: round(float(v), 4) for k, v in internal.items()},
             "file": f"clustering/{path.name}", "sha256": file_sha256(path),
             "size_mb": round(path.stat().st_size / 2**20, 1), "fit_seconds": fit_seconds,
             "n_train": int(len(data))}
    dates = data["issue_d"]
    record = {"task": "clustering", "final_model": spec.name, "models": [entry],
              "train": {"rows": int(len(data)), "first": str(dates.min().date()),
                        "last": str(dates.max().date())}}
    return write_frozen(record, path=results_path or frozen_path("clustering", RESULTS_DIR))


class ModelStore:
    """
    O modelo final de uma tarefa, pronto a prever pedidos novos

    Parameters:
        task (str): "regression", "classification" ou "clustering" (mutuários)
        frozen (dict | None): Registo congelado; por omissão, reports/results/<tarefa>_frozen.json
        columns (list[str] | None): Colunas de entrada; por omissão, as do treino (as do runner
            nas tarefas supervisionadas, as do BorrowerProfiles no clustering)
        models_dir (Path): Pasta com os pipelines congelados (fora do Git)

    Attributes:
        entry (dict): A linha do registo congelado do modelo final
        columns (list[str]): Colunas obrigatórias num pedido

    Methods:
        card(): Ficha do modelo final (configuração, treino, métricas, ficheiro, versões)
        check(requests): Confirma as colunas e os tipos e devolve só as colunas de entrada
        predict(requests): Taxa prevista (regressão), score e alerta (classificação) ou grupo
            (clustering)
    """

    def __init__(self, task, frozen=None, columns=None, models_dir=MODELS_DIR):
        if task not in (*TASKS, "clustering"):
            raise ValueError(f"Tarefa desconhecida: {task!r}")
        self.task = task
        self.frozen = frozen or load_frozen(task)
        if self.frozen["task"] != task:
            raise ValueError(f"O registo congelado é da tarefa {self.frozen['task']!r}, não de {task!r}.")
        final = self.frozen["final_model"]
        self.entry = next(e for e in self.frozen["models"] if e["model"] == final)
        if columns is not None:
            self.columns = list(columns)
        elif task == "clustering":
            self.columns = BorrowerProfiles().source_columns()
        else:
            self.columns = CrossValidationRunner(task, verbose=False).columns
        self.models_dir = models_dir
        self._pipeline = None

    @property
    def threshold(self):
        """Limiar congelado da classificação (None na regressão)."""
        return self.entry["threshold"]

    @property
    def pipeline(self):
        """O pipeline congelado, lido uma só vez e só depois de confirmar o hash."""
        if self._pipeline is None:
            self._pipeline = load_pipeline(self.entry, self.models_dir)
        return self._pipeline

    def card(self):
        """
        Ficha do modelo final, a partir do registo congelado

        Returns:
            dict: Tarefa, modelo, hiperparâmetros, limiar, período e linhas de treino, colunas,
                métricas da validação cruzada (média ± desvio), ficheiro e hash, data do
                congelamento, commit e versões das bibliotecas. No clustering, em vez da
                validação cruzada: os grupos (% dos empréstimos) e as medidas internas
        """
        e, f = self.entry, self.frozen
        card = {"tarefa": self.task, "modelo": e["model"], "config_id": e["config_id"],
                "hiperparâmetros": e["params"], "limiar": e["threshold"],
                "colunas tiradas": e["drop_features"], "treino": f.get("train"),
                "linhas de treino": e["n_train"], "colunas de entrada": len(self.columns),
                "validação cruzada": e["cv"], "ficheiro": e["file"], "sha256": e["sha256"],
                "tamanho (MB)": e["size_mb"], "treino (s)": e["fit_seconds"],
                "congelado em": f.get("frozen_at"), "commit": f.get("git_commit"),
                "versões": f.get("versions")}
        if self.task == "clustering":
            card.update({"grupos (%)": e["group_shares"], "medidas internas": e["internal"]})
        return card

    def check(self, requests):
        """
        Validação dos pedidos antes de prever (é a fronteira com quem chama o modelo)

        As colunas de entrada têm de existir todas (podem ter valores em falta, que o pipeline
        imputa). As do schema da Parte 1 têm de vir já convertidas: números como números e
        datas como datas, como devolve o SchemaParser. Um "13.5%" em texto seria um erro
        silencioso noutro sítio; aqui é recusado.

        Parameters:
            requests (pd.DataFrame): Um pedido por linha; colunas a mais são ignoradas

        Returns:
            pd.DataFrame: Só as colunas de entrada, pela ordem do treino

        Raises:
            ValueError: Se faltarem colunas ou alguma tiver o tipo errado
        """
        missing = [c for c in self.columns if c not in requests.columns]
        if missing:
            raise ValueError(f"Faltam {len(missing)} colunas no pedido: {missing}")
        wrong = [c for c in self.columns
                 if (ACCEPTED_SCHEMA.get(c) in NUMERIC_KINDS
                     and not pd.api.types.is_numeric_dtype(requests[c]))
                 or (ACCEPTED_SCHEMA.get(c) in DATE_KINDS
                     and not pd.api.types.is_datetime64_any_dtype(requests[c]))]
        if wrong:
            raise ValueError(f"Colunas com o tipo errado (converter primeiro com o SchemaParser): {wrong}")
        return requests[self.columns]

    def predict(self, requests):
        """
        Previsão do modelo final para cada pedido

        Regressão: a taxa de juro prevista, em pontos percentuais.
        Classificação: o score de risco (predict_proba da classe Default) e o alerta
        (score >= limiar congelado). O score não é uma probabilidade: com pesos das classes
        balanceados fica muito acima da taxa real de Default; serve para ordenar e para
        comparar com o limiar, que foi escolhido na mesma escala.
        Clustering: o grupo do centro mais próximo, depois do mesmo pré-processamento, e o seu
        nome. É uma descrição do perfil, não uma decisão de crédito.

        Parameters:
            requests (pd.DataFrame): Pedidos, com as colunas de entrada já convertidas

        Returns:
            pd.DataFrame: Com o índice dos pedidos; "int_rate_prevista" na regressão,
                "score" e "assinalado" na classificação, "grupo" e "nome" no clustering
        """
        X = self.check(requests)
        if self.task == "classification":
            score = positive_proba(self.pipeline, X)
            return pd.DataFrame({"score": score, "assinalado": score >= self.threshold},
                                index=requests.index)
        if self.task == "clustering":
            group = self.pipeline.predict(X)
            names = self.entry["group_names"]          # as chaves do JSON são texto
            return pd.DataFrame({"grupo": group, "nome": [names[str(g)] for g in group]},
                                index=requests.index)
        return pd.DataFrame({"int_rate_prevista": self.pipeline.predict(X)}, index=requests.index)
