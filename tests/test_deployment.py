"""
Testes do ModelStore (deployment.py): modelos finais lidos do registo congelado
"""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from lending import final_evaluation as fe
from lending.deployment import ModelStore
from lending.evaluation import positive_proba

COLUMNS = ["x1", "x2"]


def requests(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
                         "extra": "ignorada"}, index=pd.RangeIndex(1000, 1000 + n))


def freeze(tmp_path, task, pipeline, threshold=None):
    """Grava o pipeline como o freeze_models.py e devolve um registo com 2 modelos (o 2.º é o final)."""
    (tmp_path / task).mkdir()
    path = tmp_path / task / "final.joblib"
    joblib.dump({"task": task, "model": "Final", "config_id": "abc", "fit_seconds": 0.1,
                 "pipeline": pipeline}, path, compress=3)
    entry = {"model": "Final", "config_id": "abc", "params": {"C": 0.1}, "preprocess": True,
             "max_train_rows": None, "drop_features": [], "threshold": threshold,
             "cv": {"auc": "0.700 ± 0.010"}, "file": f"{task}/final.joblib",
             "sha256": fe.file_sha256(path), "size_mb": 0.0, "fit_seconds": 0.1, "n_train": 200}
    baseline = {**entry, "model": "Baseline", "config_id": "xyz", "file": f"{task}/outro.joblib"}
    return {"task": task, "tag": fe.TAG, "final_model": "Final", "models": [baseline, entry],
            "train": {"rows": 200, "first": "2007-06-01", "last": "2011-12-01"},
            "frozen_at": "2026-11-21T20:37:10", "git_commit": "1b4a196", "versions": {"numpy": "2"}}


@pytest.fixture
def reg(tmp_path):
    X = requests()
    pipe = Ridge().fit(X[COLUMNS], 12 + 3 * X["x1"])
    store = ModelStore("regression", freeze(tmp_path, "regression", pipe), columns=COLUMNS,
                       models_dir=tmp_path)
    return store, pipe, tmp_path


@pytest.fixture
def cls(tmp_path):
    X = requests()
    y = np.where(X["x1"] > 0.5, "Default", "Good standing")
    pipe = LogisticRegression().fit(X[COLUMNS], y)
    store = ModelStore("classification", freeze(tmp_path, "classification", pipe, threshold=0.4),
                       columns=COLUMNS, models_dir=tmp_path)
    return store, pipe


def test_regression_predicts_like_the_frozen_pipeline(reg):
    store, pipe, _ = reg
    X = requests(50, seed=1)
    out = store.predict(X)
    assert list(out.columns) == ["int_rate_prevista"]
    assert out.index.equals(X.index)                       # cada previsão fica com o seu pedido
    assert out["int_rate_prevista"].to_numpy() == pytest.approx(pipe.predict(X[COLUMNS]))


def test_classification_score_and_flag(cls):
    store, pipe = cls
    X = requests(50, seed=2)
    out = store.predict(X)
    assert out["score"].to_numpy() == pytest.approx(positive_proba(pipe, X[COLUMNS]))
    assert (out["assinalado"] == (out["score"] >= 0.4)).all()
    assert 0 < out["assinalado"].mean() < 1


def test_card_is_the_final_model(cls):
    card = cls[0].card()
    assert card["modelo"] == "Final" and card["limiar"] == 0.4
    assert card["treino"]["last"] == "2011-12-01" and card["colunas de entrada"] == 2
    assert card["validação cruzada"]["auc"] == "0.700 ± 0.010" and card["commit"] == "1b4a196"


def test_refuses_a_changed_file(reg):
    store, _, tmp_path = reg
    path = tmp_path / "regression" / "final.joblib"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="hash"):
        store.predict(requests(5))


def test_refuses_missing_columns_and_wrong_types(reg):
    store = reg[0]
    with pytest.raises(ValueError, match="Faltam 1 colunas.*x2"):
        store.predict(requests(5).drop(columns="x2"))
    typed = ModelStore("regression", store.frozen, columns=["loan_amnt", "issue_d", "purpose"],
                       models_dir=store.models_dir)
    good = pd.DataFrame({"loan_amnt": [10_000.0], "issue_d": pd.to_datetime(["2015-01-01"]),
                         "purpose": ["car"]})
    assert list(typed.check(good).columns) == ["loan_amnt", "issue_d", "purpose"]
    bad = good.assign(loan_amnt="10000", issue_d="Jan-2015")
    with pytest.raises(ValueError, match=r"tipo errado.*\['loan_amnt', 'issue_d'\]"):
        typed.check(bad)


def test_refuses_a_record_of_another_task(reg):
    with pytest.raises(ValueError, match="outra|tarefa"):
        ModelStore("classification", reg[0].frozen, columns=COLUMNS)


def test_real_frozen_records():
    """Os registos do projeto (no Git): não precisam dos ficheiros dos modelos para a ficha."""
    cls, reg = ModelStore("classification"), ModelStore("regression")
    assert cls.card()["modelo"] == "Regressão logística final" and cls.threshold == 0.57
    assert reg.card()["modelo"] == "LightGBM" and reg.threshold is None
    assert len(cls.columns) == 100 and len(reg.columns) == 90
    assert "int_rate" in cls.columns and "int_rate" not in reg.columns   # alvo da regressão
