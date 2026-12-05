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

Não treina nem escolhe nada: usa só o que a tag modelos-congelados fixou.
"""

import pandas as pd

from lending.evaluation import positive_proba
from lending.experiment import TASKS, CrossValidationRunner
from lending.final_evaluation import MODELS_DIR, load_frozen, load_pipeline
from lending.schema import ACCEPTED_SCHEMA

# Tipos do schema da Parte 1 que, depois da conversão, têm de chegar como números ou datas
NUMERIC_KINDS = {"number", "term", "emp_length"}
DATE_KINDS = {"month_year"}


class ModelStore:
    """
    O modelo final de uma tarefa, pronto a prever pedidos novos

    Parameters:
        task (str): "regression" ou "classification"
        frozen (dict | None): Registo congelado; por omissão, reports/results/<tarefa>_frozen.json
        columns (list[str] | None): Colunas de entrada; por omissão, as do runner da tarefa
            (as mesmas com que o pipeline foi treinado)
        models_dir (Path): Pasta com os pipelines congelados (fora do Git)

    Attributes:
        entry (dict): A linha do registo congelado do modelo final
        columns (list[str]): Colunas obrigatórias num pedido

    Methods:
        card(): Ficha do modelo final (configuração, treino, métricas de CV, ficheiro, versões)
        check(requests): Confirma as colunas e os tipos e devolve só as colunas de entrada
        predict(requests): Taxa prevista (regressão) ou score e alerta (classificação)
    """

    def __init__(self, task, frozen=None, columns=None, models_dir=MODELS_DIR):
        self.task = TASKS[task]
        self.frozen = frozen or load_frozen(task)
        if self.frozen["task"] != task:
            raise ValueError(f"O registo congelado é da tarefa {self.frozen['task']!r}, não de {task!r}.")
        final = self.frozen["final_model"]
        self.entry = next(e for e in self.frozen["models"] if e["model"] == final)
        self.columns = (list(columns) if columns is not None
                        else CrossValidationRunner(task, verbose=False).columns)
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
                congelamento, commit e versões das bibliotecas
        """
        e, f = self.entry, self.frozen
        return {"tarefa": self.task.name, "modelo": e["model"], "config_id": e["config_id"],
                "hiperparâmetros": e["params"], "limiar": e["threshold"],
                "colunas tiradas": e["drop_features"], "treino": f.get("train"),
                "linhas de treino": e["n_train"], "colunas de entrada": len(self.columns),
                "validação cruzada": e["cv"], "ficheiro": e["file"], "sha256": e["sha256"],
                "tamanho (MB)": e["size_mb"], "treino (s)": e["fit_seconds"],
                "congelado em": f.get("frozen_at"), "commit": f.get("git_commit"),
                "versões": f.get("versions")}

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

        Parameters:
            requests (pd.DataFrame): Pedidos, com as colunas de entrada já convertidas

        Returns:
            pd.DataFrame: Com o índice dos pedidos; "int_rate_prevista" na regressão,
                "score" e "assinalado" na classificação
        """
        X = self.check(requests)
        if self.task.is_classification:
            score = positive_proba(self.pipeline, X)
            return pd.DataFrame({"score": score, "assinalado": score >= self.threshold},
                                index=requests.index)
        return pd.DataFrame({"int_rate_prevista": self.pipeline.predict(X)}, index=requests.index)
