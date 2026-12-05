"""
Testes do ModelStore (deployment.py): modelos finais lidos do registo congelado
"""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression, Ridge

from lending import final_evaluation as fe
from lending.deployment import (Monitor, ModelStore, alert_level, freeze_borrower_clusters,
                                name_groups)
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
    with pytest.raises(ValueError, match="tarefa 'regression'"):
        ModelStore("classification", reg[0].frozen, columns=COLUMNS)
    with pytest.raises(ValueError, match="desconhecida"):
        ModelStore("states", reg[0].frozen, columns=COLUMNS)


# ---------------------------------------------------------------------------------------
# Clustering de mutuários
# ---------------------------------------------------------------------------------------

# Quatro perfis bem separados, cada um extremo na variável que dá o nome ao grupo
PROFILES = {"FICO alto": dict(fico=800, dti=10, income=60_000, years=15),
            "Rendimento alto": dict(fico=680, dti=15, income=250_000, years=20),
            "Historial curto": dict(fico=680, dti=15, income=50_000, years=2),
            "Endividados": dict(fico=680, dti=35, income=50_000, years=15)}


def borrowers(n=150, seed=0):
    """Mutuários sintéticos com as 13 colunas do BorrowerProfiles e o perfil verdadeiro."""
    rng = np.random.default_rng(seed)
    issue = pd.Timestamp("2014-06-01")
    parts = []
    for name, p in PROFILES.items():
        months = p["years"] * 12 + rng.integers(-6, 7, n)
        parts.append(pd.DataFrame({
            "fico_range_low": p["fico"] + rng.normal(0, 5, n), "dti": p["dti"] + rng.normal(0, 1, n),
            "revol_util": rng.uniform(20, 80, n), "annual_inc": p["income"] * rng.lognormal(0, 0.05, n),
            "loan_amnt": rng.uniform(5_000, 15_000, n), "issue_d": issue,
            "earliest_cr_line": pd.to_datetime([issue - pd.DateOffset(months=int(m)) for m in months]),
            "revol_bal": rng.uniform(1_000, 10_000, n), "open_acc": rng.integers(5, 15, n).astype(float),
            "total_acc": rng.integers(20, 30, n).astype(float), "delinq_2yrs": 0.0,
            "mths_since_last_delinq": np.nan, "pub_rec": 0.0, "perfil": name}))
    return pd.concat(parts, ignore_index=True)


def test_freeze_borrower_clusters_names_and_predicts(tmp_path):
    data = borrowers()
    record = freeze_borrower_clusters(data, models_dir=tmp_path, results_path=tmp_path / "c.json")
    entry = record["models"][0]
    assert record["final_model"] == "k-means" and entry["params"] == {"n_clusters": 4}
    assert sorted(entry["group_names"].values()) == sorted(PROFILES)
    assert entry["group_shares"] == {name: 25.0 for name in PROFILES}
    assert entry["internal"]["silhouette"] > 0.3 and record["train"]["rows"] == 600
    assert fe.file_sha256(tmp_path / entry["file"]) == entry["sha256"]

    store = ModelStore("clustering", record, models_dir=tmp_path)
    assert len(store.columns) == 13 and "issue_d" in store.columns
    new = borrowers(n=20, seed=1)                          # mutuários que o ajuste não viu
    out = store.predict(new)
    assert (out["nome"] == new["perfil"]).all()
    assert (out["nome"] == out["grupo"].astype(str).map(entry["group_names"])).all()
    card = store.card()
    assert card["grupos (%)"]["Endividados"] == 25.0 and "dunn" in card["medidas internas"]


def test_name_groups_refuses_two_names_in_one_group():
    # O grupo 0 tem o FICO e o rendimento mais altos: dois nomes no mesmo grupo
    table = pd.DataFrame({"fico_range_low": [800, 600, 600, 600], "annual_inc": [9e5, 1, 1, 1],
                          "credit_history_years": [10, 1, 10, 10], "dti": [1, 1, 50, 1]})
    with pytest.raises(ValueError, match="regra dos nomes"):
        name_groups(table, np.array([0, 1, 2, 3]))


def test_real_frozen_records():
    """Os registos do projeto (no Git): não precisam dos ficheiros dos modelos para a ficha."""
    cls, reg, clu = ModelStore("classification"), ModelStore("regression"), ModelStore("clustering")
    assert cls.card()["modelo"] == "Regressão logística final" and cls.threshold == 0.57
    assert reg.card()["modelo"] == "LightGBM" and reg.threshold is None
    assert len(cls.columns) == 100 and len(reg.columns) == 90 and len(clu.columns) == 13
    assert "int_rate" in cls.columns and "int_rate" not in reg.columns   # alvo da regressão
    assert clu.card()["grupos (%)"] == {"Historial curto": 23.9, "Rendimento alto": 32.5,
                                        "Endividados": 27.5, "FICO alto": 16.2}   # como no 04d


# ---------------------------------------------------------------------------------------
# Monitorização
# ---------------------------------------------------------------------------------------

def month(df, start):
    return df.assign(issue_d=pd.Timestamp(start))


def test_alert_level():
    assert [alert_level(v, 0.1, 0.25) for v in (0.05, -0.15, 0.25, np.nan)] == \
        ["ok", "atenção", "alerta", "ok"]


def test_monitor_regression_input_drift_and_bias(reg):
    store, pipe, _ = reg
    normal = month(requests(1000, seed=1), "2015-01-01")
    shifted = month(requests(1000, seed=2), "2015-02-01")
    shifted["x1"] += 2                                       # a população mudou
    biased = month(requests(1000, seed=3), "2015-03-01")
    for df, offset in ((normal, 0), (shifted, 0), (biased, 1.5)):
        df["int_rate"] = pipe.predict(df[COLUMNS]) - offset  # biased: o modelo prevê 1,5 p.p. a mais
    report = Monitor(store, requests(2000), columns=COLUMNS).report(
        pd.concat([normal, shifted, biased], ignore_index=True))
    assert list(report.index) == ["2015-01", "2015-02", "2015-03"]
    assert report.loc["2015-01", "estado"] == "ok" and report.loc["2015-01", "viés"] == pytest.approx(0)
    assert report.loc["2015-01", "motivo"] == ""
    assert report.loc["2015-02", "variável"] == "x1" and report.loc["2015-02", "PSI máximo"] > 0.25
    assert report.loc["2015-02", ["estado", "motivo"]].tolist() == ["alerta", "PSI x1"]
    assert report.loc["2015-03", "viés"] == pytest.approx(1.5)
    assert report.loc["2015-03", ["estado", "motivo"]].tolist() == ["alerta", "viés"]
    assert report.loc["2015-03", "PSI máximo"] < 0.1         # o alerta vem do viés, não das entradas


def test_monitor_classification_flag_rate(cls):
    store, _ = cls
    normal = month(requests(1000, seed=1), "2015-01-01")
    riskier = month(requests(1000, seed=2), "2015-02-01")
    riskier["x1"] += 1                                       # mais pedidos acima do limiar
    report = Monitor(store, requests(2000), columns=COLUMNS).report(
        pd.concat([normal, riskier], ignore_index=True))
    assert abs(report.loc["2015-01", "face ao treino (p.p.)"]) < 2.5
    assert report.loc["2015-01", "estado"] == "ok"
    assert report.loc["2015-02", "face ao treino (p.p.)"] > 5 and report.loc["2015-02", "PSI do score"] > 0.25
    assert report.loc["2015-02", "estado"] == "alerta"


def test_monitor_clustering_mix(tmp_path):
    data = borrowers()
    record = freeze_borrower_clusters(data, models_dir=tmp_path, results_path=tmp_path / "c.json")
    store = ModelStore("clustering", record, models_dir=tmp_path)
    new = borrowers(n=50, seed=1)
    normal = month(new, "2015-01-01")
    indebted = month(new[new["perfil"] == "Endividados"], "2015-02-01")
    report = Monitor(store, data).report(pd.concat([normal, indebted], ignore_index=True))
    assert report.loc["2015-01", "Endividados (%)"] == 25.0 and report.loc["2015-01", "PSI da mistura"] < 0.1
    assert report.loc["2015-02", "Endividados (%)"] == 100.0 and report.loc["2015-02", "estado"] == "alerta"
