"""
Testes das medidas de avaliação do clustering (src/lending/clustering.py)

O cdist do SciPy e as medidas do scikit-learn aparecem aqui SÓ como referência para
confirmar os resultados do índice de Dunn e da WSS, que são calculados por nós.
"""

import json
from functools import partial

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from lending.clustering import (PROFILE_DESCRIPTORS, PROFILE_FEATURES, STATE_FEATURES, BorrowerProfiles,
                                ClusterEvaluator, ClusterGrid, StateAggregator, dunn_index,
                                euclidean_distances,
                                cached_csv, core_distances, dbscan_scan, disjoint_halves,
                                fit_predict, gmm_spec, group_outcomes,
                                group_profiles, kmeans_spec, outcome_observed, proportion_ci,
                                match_labels, matched_share, model_info, seed_stability,
                                subset_stability, ward_spec, within_cluster_ss)
from lending.experiment import ModelSpec


@pytest.fixture
def blobs():
    """Três grupos bem separados em 4 dimensões."""
    X, labels = make_blobs(n_samples=600, centers=3, n_features=4, cluster_std=0.6,
                           random_state=0)
    return X, labels


def dunn_brute_force(X, labels):
    """Referência direta: matriz de distâncias completa e a definição à letra."""
    D = cdist(X, X)
    same = labels[:, None] == labels[None, :]
    return D[~same].min() / D[same].max()


# ---------------------------------------------------------------------------------------
# Distâncias
# ---------------------------------------------------------------------------------------

def test_euclidean_distances_match_scipy():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(50, 6)), rng.normal(size=(30, 6))
    np.testing.assert_allclose(euclidean_distances(A, B), cdist(A, B), atol=1e-10)


def test_euclidean_distance_of_a_point_to_itself_is_zero():
    A = np.array([[1e3, -2e3, 5.5]])
    assert euclidean_distances(A, A)[0, 0] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------------------
# Índice de Dunn
# ---------------------------------------------------------------------------------------

def test_dunn_hand_computed_example():
    # Grupo A = {0, 1} (diâmetro 1); grupo B = {5, 7} (diâmetro 2); separação = 5 - 1 = 4
    X = np.array([[0.0], [1.0], [5.0], [7.0]])
    assert dunn_index(X, ["A", "A", "B", "B"]) == pytest.approx(4 / 2)


def test_dunn_matches_brute_force(blobs):
    X, labels = blobs
    assert dunn_index(X, labels) == pytest.approx(dunn_brute_force(X, labels))


def test_dunn_matches_brute_force_with_overlapping_groups():
    # Grupos ao acaso (sem estrutura): separação quase 0, Dunn muito pequeno
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 5))
    labels = rng.integers(0, 4, size=400)
    assert dunn_index(X, labels) == pytest.approx(dunn_brute_force(X, labels))
    assert dunn_index(X, labels) < 0.1


def test_dunn_chunk_size_does_not_change_the_result(blobs):
    X, labels = blobs
    assert dunn_index(X, labels, chunk_size=7) == pytest.approx(dunn_index(X, labels))


def test_dunn_does_not_depend_on_label_names(blobs):
    X, labels = blobs
    renamed = np.array(["c", "a", "b"])[labels]
    assert dunn_index(X, renamed) == pytest.approx(dunn_index(X, labels))


def test_dunn_is_higher_for_well_separated_groups(blobs):
    X, labels = blobs
    shuffled = np.random.default_rng(0).permutation(labels)
    assert dunn_index(X, labels) > 10 * dunn_index(X, shuffled)


def test_dunn_needs_two_groups():
    with pytest.raises(ValueError, match="2 grupos"):
        dunn_index(np.zeros((5, 2)), [0] * 5)


def test_dunn_with_single_point_groups_is_infinite():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 0.0]])
    assert dunn_index(X, [0, 1, 2]) == np.inf


def test_dunn_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="etiquetas"):
        dunn_index(np.zeros((5, 2)), [0, 1])


# ---------------------------------------------------------------------------------------
# Soma dos quadrados dentro dos grupos (WSS)
# ---------------------------------------------------------------------------------------

def test_wss_equals_kmeans_inertia(blobs):
    X, _ = blobs
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
    assert within_cluster_ss(X, km.labels_) == pytest.approx(km.inertia_, rel=1e-6)


def test_wss_hand_computed_example():
    # Grupo A = {0, 2} (média 1: 1 + 1); grupo B = {10} (0)
    X = np.array([[0.0], [2.0], [10.0]])
    assert within_cluster_ss(X, [0, 0, 1]) == pytest.approx(2.0)


# ---------------------------------------------------------------------------------------
# ClusterEvaluator
# ---------------------------------------------------------------------------------------

def test_evaluate_returns_every_measure(blobs):
    X, labels = blobs
    result = ClusterEvaluator().evaluate(X, labels)
    assert list(result) == ["n_clusters", "smallest_cluster_pct", "wss", "silhouette",
                            "davies_bouldin", "dunn"]
    assert result["n_clusters"] == 3
    assert result["smallest_cluster_pct"] == pytest.approx(100 / 3)


def test_evaluate_without_sampling_matches_full_measures(blobs):
    # As amostras (20 000 e 5 000) são maiores do que os dados: usa todos os pontos
    X, labels = blobs
    result = ClusterEvaluator().evaluate(X, labels)
    assert result["silhouette"] == pytest.approx(silhouette_score(X, labels))
    assert result["dunn"] == pytest.approx(dunn_brute_force(X, labels))


def test_evaluate_prefers_the_true_groups(blobs):
    X, labels = blobs
    evaluator = ClusterEvaluator()
    good = evaluator.evaluate(X, labels)
    bad = evaluator.evaluate(X, np.random.default_rng(0).permutation(labels))
    assert good["silhouette"] > bad["silhouette"]
    assert good["davies_bouldin"] < bad["davies_bouldin"]
    assert good["dunn"] > bad["dunn"]
    assert good["wss"] < bad["wss"]


def test_sample_is_the_same_for_every_configuration():
    evaluator = ClusterEvaluator(silhouette_sample=100, dunn_sample=50)
    first = evaluator.sample_index(1_000, 100)
    second = evaluator.sample_index(1_000, 100)
    np.testing.assert_array_equal(first, second)
    assert len(np.unique(first)) == 100
    assert np.all(np.diff(first) > 0)


def test_evaluate_with_sampling_is_reproducible(blobs):
    X, labels = blobs
    evaluator = ClusterEvaluator(silhouette_sample=200, dunn_sample=100)
    first, second = evaluator.evaluate(X, labels), evaluator.evaluate(X, labels)
    assert first == second
    # Com amostra, a silhueta é uma estimativa próxima da de todos os pontos
    assert first["silhouette"] == pytest.approx(silhouette_score(X, labels), abs=0.05)


def test_evaluate_needs_two_groups():
    with pytest.raises(ValueError, match="2 grupos"):
        ClusterEvaluator().evaluate(np.zeros((5, 2)), [1] * 5)


# ---------------------------------------------------------------------------------------
# Estabilidade (ARI)
# ---------------------------------------------------------------------------------------

def test_stability_ignores_group_names(blobs):
    _, labels = blobs
    renamed = np.array([2, 0, 1])[labels]
    table = ClusterEvaluator.stability({"semente 1": labels, "semente 2": renamed})
    assert list(table.columns) == ["a", "b", "ari"]
    assert table.loc[0, "ari"] == pytest.approx(1.0)


def test_stability_of_random_groups_is_near_zero(blobs):
    _, labels = blobs
    rng = np.random.default_rng(0)
    table = ClusterEvaluator.stability([labels, rng.permutation(labels)])
    assert abs(table.loc[0, "ari"]) < 0.05


def test_stability_has_one_row_per_pair(blobs):
    _, labels = blobs
    table = ClusterEvaluator.stability([labels] * 5)
    assert len(table) == 5 * 4 // 2
    assert isinstance(table, pd.DataFrame)


def test_match_labels_undoes_a_renaming(blobs):
    _, labels = blobs
    renamed = np.array([2, 0, 1])[labels]
    np.testing.assert_array_equal(match_labels(labels, renamed), labels)
    assert matched_share(labels, renamed) == 1.0


def test_match_labels_hand_computed_example():
    reference = np.array([0, 0, 0, 1, 1, 1])
    other = np.array([5, 5, 7, 7, 7, 5])     # 5 parece-se mais com 0, 7 com 1
    np.testing.assert_array_equal(match_labels(reference, other), [0, 0, 1, 1, 1, 0])
    assert matched_share(reference, other) == pytest.approx(4 / 6)


def test_match_labels_with_more_groups_in_other():
    reference = np.array([0, 0, 1, 1, 1, 1])
    other = np.array([3, 3, 4, 4, 9, 9])      # 3 -> 0; 4 ou 9 -> 1; o que sobra -> 2
    matched = match_labels(reference, other)
    assert set(matched) == {0, 1, 2}
    assert list(matched[:2]) == [0, 0]
    assert matched_share(reference, other) == pytest.approx(4 / 6)


def test_match_labels_rejects_bad_inputs():
    with pytest.raises(ValueError, match="Tamanhos"):
        match_labels([0, 1], [0])
    with pytest.raises(ValueError, match="inteiros"):
        match_labels(["a", "b"], [0, 1])


def test_fit_predict_labels_every_point_and_uses_the_seed(blobs):
    X, _ = blobs
    spec = counting_spec((3,))
    labels = fit_predict(spec, {"n_clusters": 3}, X, fit_rows=np.arange(100), seed=7)
    assert len(labels) == len(X)
    spec_seeded = ModelSpec("k-means", partial(KMeans, n_init=1), {"n_clusters": [3]})
    a = fit_predict(spec_seeded, {"n_clusters": 3}, X, seed=1)
    b = fit_predict(spec_seeded, {"n_clusters": 3}, X, seed=1)
    np.testing.assert_array_equal(a, b)


def test_seed_stability_of_clear_groups_is_perfect(blobs):
    X, _ = blobs
    table = seed_stability(counting_spec((3,)), {"n_clusters": 3}, X)
    assert len(table) == 10                       # 5 sementes -> 10 pares
    assert list(table.columns) == ["a", "b", "ari", "matched"]
    assert table["ari"].min() == pytest.approx(1.0)
    assert table["matched"].min() == pytest.approx(1.0)


def test_disjoint_halves_split_every_point_once():
    splits = disjoint_halves(101, n_splits=3, seed=0)
    assert len(splits) == 3
    for a, b in splits:
        assert len(a) == 50 and len(b) == 51
        assert not set(a) & set(b)
        assert sorted(np.concatenate([a, b])) == list(range(101))
    assert not np.array_equal(splits[0][0], splits[1][0])
    np.testing.assert_array_equal(disjoint_halves(101, 3, seed=0)[0][0], splits[0][0])


def test_subset_stability_of_clear_groups_is_perfect(blobs):
    X, _ = blobs
    a, b = disjoint_halves(len(X), n_splits=1, seed=0)[0]
    table = subset_stability(counting_spec((3,)), {"n_clusters": 3}, X, {"A": a, "B": b})
    assert len(table) == 1
    assert table.loc[0, "ari"] == pytest.approx(1.0)


def test_subset_stability_of_noise_is_low():
    # Sem estrutura (ruído uniforme), duas metades dão divisões diferentes com k alto
    X = np.random.default_rng(0).uniform(size=(2_000, 2))
    spec = ModelSpec("k-means", partial(KMeans, n_init=1, random_state=0), {"n_clusters": [8]})
    splits = disjoint_halves(len(X), n_splits=3, seed=0)
    ari = [subset_stability(spec, {"n_clusters": 8}, X, {"A": a, "B": b}).loc[0, "ari"]
           for a, b in splits]
    assert np.mean(ari) < 0.9


def test_cached_csv_computes_once(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return pd.DataFrame({"x": [1, 2]})

    path = tmp_path / "res" / "tabela.csv"
    first = cached_csv(path, compute)
    second = cached_csv(path, compute)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second)
    cached_csv(path, compute, recompute=True)
    assert len(calls) == 2


def test_group_profiles_hand_computed_example():
    table = pd.DataFrame({"fico_range_low": [660.0, 700.0, 740.0, 800.0, 820.0],
                          "ever_delinquent": [1.0, 0.0, 1.0, 0.0, 0.0]})
    profile = group_profiles(table, ["a", "a", "a", "b", "b"])
    assert list(profile.columns) == ["empréstimos", "% dos empréstimos", "fico_range_low",
                                     "ever_delinquent"]
    assert profile.loc["a", "empréstimos"] == 3
    assert profile.loc["a", "% dos empréstimos"] == pytest.approx(60.0)
    assert profile.loc["a", "fico_range_low"] == 700.0           # mediana
    assert profile.loc["a", "ever_delinquent"] == pytest.approx(200 / 3)   # % com 1
    assert profile.loc["b", "ever_delinquent"] == 0.0


def test_group_profiles_rejects_missing_groups():
    table = pd.DataFrame({"dti": [1.0, 2.0]})
    with pytest.raises(ValueError, match="sem grupo"):
        group_profiles(table, ["a", None])


def test_core_distances_agree_with_dbscan_core_points(blobs):
    X, _ = blobs
    distances = core_distances(X, min_samples=10)
    assert len(distances) == len(X) and np.all(np.diff(distances) >= 0)
    for eps in (0.3, 0.6, 1.0):
        core = DBSCAN(eps=eps, min_samples=10).fit(X).core_sample_indices_
        assert len(core) == int((distances <= eps).sum())


def test_dbscan_scan_finds_the_blobs_and_reports_noise(blobs):
    X, labels = blobs
    table = dbscan_scan(X, eps_values=[0.05, 1.0], min_samples_values=[10], reference=labels)
    assert list(table.columns) == ["min_samples", "eps", "n_clusters", "noise_pct", "largest_pct",
                                   "second_pct", "silhouette", "ari_reference", "fit_seconds"]
    tiny, good = table.iloc[0], table.iloc[1]
    assert tiny["n_clusters"] == 0 and tiny["noise_pct"] == 100.0      # eps pequeno: tudo ruído
    assert np.isnan(tiny["silhouette"])
    assert good["n_clusters"] == 3 and good["noise_pct"] < 5
    assert good["ari_reference"] > 0.9


def loans_with_outcomes():
    return pd.DataFrame({
        "issue_d": pd.to_datetime(["2014-12-01", "2013-12-01", "2014-01-01", "2012-05-01",
                                   "2011-03-01", "2010-07-01"]),
        "term": [36.0, 60.0, 60.0, 36.0, 36.0, 36.0],
        "loan_status": ["Fully Paid", "Charged Off", "Fully Paid", "Current",
                        "Late (31-120 days)", None],
        "int_rate": [10.0, 20.0, 15.0, 12.0, 18.0, 9.0],
    })


def test_outcome_observed_follows_the_cutoff():
    observed = outcome_observed(loans_with_outcomes())
    # 36 meses de 2014-12: termina 2017-12 (sim); 60 meses de 2013-12: termina 2018-12 (sim);
    # 60 meses de 2014-01: termina 2019-01 (não); Current e em falta: desfecho desconhecido
    assert observed.tolist() == [True, True, False, False, True, False]


def test_proportion_ci_matches_the_wilson_formula():
    p, low, high = proportion_ci([50], [100])
    assert p[0] == 0.5
    assert low[0] == pytest.approx(0.4038, abs=1e-4)
    assert high[0] == pytest.approx(0.5962, abs=1e-4)
    p, low, high = proportion_ci([0], [20])
    assert low[0] == pytest.approx(0.0, abs=1e-12) and 0 < high[0] < 0.2


def test_group_outcomes_counts_defaults_only_with_observed_outcome():
    df = loans_with_outcomes()
    table = group_outcomes(df, ["a", "a", "a", "b", "b", "b"])
    assert table.loc["a", "empréstimos"] == 3
    assert table.loc["a", "com desfecho"] == 2           # o 60 meses de 2014 fica de fora
    assert table.loc["a", "defaults"] == 1               # Charged Off
    assert table.loc["a", "default (%)"] == pytest.approx(50.0)
    assert table.loc["a", "juro médio (%)"] == pytest.approx(15.0)   # todos os empréstimos
    assert table.loc["a", "60 meses (%)"] == pytest.approx(200 / 3)
    # Late depois do fim do prazo conta como Default (como na classificação)
    assert table.loc["b", "com desfecho"] == 1 and table.loc["b", "defaults"] == 1
    assert table.loc["a", "IC 95% inferior"] < 50 < table.loc["a", "IC 95% superior"]


def test_stability_rejects_bad_inputs(blobs):
    _, labels = blobs
    with pytest.raises(ValueError, match="pelo menos 2"):
        ClusterEvaluator.stability([labels])
    with pytest.raises(ValueError, match="tamanhos diferentes"):
        ClusterEvaluator.stability([labels, labels[:10]])


# ---------------------------------------------------------------------------------------
# Perfis dos mutuários (BorrowerProfiles)
# ---------------------------------------------------------------------------------------

@pytest.fixture
def loans():
    """Empréstimos sintéticos com as colunas de origem do clustering, com alguns em falta."""
    rng = np.random.default_rng(0)
    n = 2_000
    issue = pd.to_datetime("2012-01-01") + pd.to_timedelta(rng.integers(0, 1_000, n), unit="D")
    issue = issue.to_period("M").to_timestamp()
    earliest = (issue - pd.to_timedelta(rng.integers(400, 12_000, n), unit="D")).to_period("M").to_timestamp()
    df = pd.DataFrame({
        "fico_range_low": rng.choice(np.arange(660, 850, 5), n).astype(float),
        "dti": rng.uniform(0, 40, n),
        "revol_util": rng.uniform(0, 100, n),
        "annual_inc": np.exp(rng.normal(11, 0.6, n)),
        "loan_amnt": rng.uniform(1_000, 35_000, n),
        "revol_bal": rng.exponential(15_000, n),
        "open_acc": rng.integers(1, 20, n).astype(float),
        "total_acc": rng.integers(20, 60, n).astype(float),
        "issue_d": issue,
        "earliest_cr_line": earliest,
        "delinq_2yrs": rng.poisson(0.3, n).astype(float),
        "mths_since_last_delinq": np.where(rng.random(n) < 0.5, np.nan, rng.integers(1, 100, n)),
        "pub_rec": rng.poisson(0.1, n).astype(float),
        "int_rate": rng.uniform(5, 25, n),   # coluna que não pode entrar
    })
    df.loc[:9, "revol_util"] = np.nan
    df.loc[10:12, "annual_inc"] = np.nan
    return df


def test_profiles_default_variables():
    profiles = BorrowerProfiles()
    assert profiles.features == PROFILE_FEATURES
    assert len(profiles.features) == 8
    assert "credit_history_years" in profiles.features
    assert profiles.log_features == ["annual_inc"]


def test_profile_pipeline_gives_standardized_columns_without_missing(loans):
    profiles = BorrowerProfiles()
    X = profiles.pipeline().fit_transform(loans[profiles.source_columns()])
    assert list(X.columns) == PROFILE_FEATURES   # sem indicadores de falta nem binárias
    assert not X.isna().any().any()
    np.testing.assert_allclose(X.mean(), 0, atol=1e-9)
    np.testing.assert_allclose(X.std(ddof=0), 1, atol=1e-9)


def test_profile_pipeline_logs_only_the_income(loans):
    profiles = BorrowerProfiles()
    X = profiles.pipeline().fit_transform(loans[profiles.source_columns()])
    income = np.log1p(loans["annual_inc"])
    income = income.clip(income.quantile(0.005), income.quantile(0.995))
    income = income.fillna(income.median())
    expected = (income - income.mean()) / income.std(ddof=0)
    np.testing.assert_allclose(X["annual_inc"], expected, atol=1e-9)
    # O DTI não leva log: a ordem dos valores e a forma da distribuição mantêm-se
    dti = loans["dti"].clip(loans["dti"].quantile(0.005), loans["dti"].quantile(0.995))
    np.testing.assert_allclose(X["dti"], (dti - dti.mean()) / dti.std(ddof=0), atol=1e-9)


def test_profile_pipeline_ignores_other_columns(loans):
    profiles = BorrowerProfiles()
    X = profiles.pipeline().fit_transform(loans)   # com int_rate e tudo o resto
    assert "int_rate" not in X.columns
    assert list(X.columns) == PROFILE_FEATURES


def test_profile_table_is_in_original_units(loans):
    profiles = BorrowerProfiles()
    table = profiles.table(loans)
    assert list(table.columns) == PROFILE_FEATURES + PROFILE_DESCRIPTORS
    np.testing.assert_allclose(table["fico_range_low"], loans["fico_range_low"])
    years = ((loans["issue_d"].dt.year - loans["earliest_cr_line"].dt.year) * 12
             + loans["issue_d"].dt.month - loans["earliest_cr_line"].dt.month) / 12
    np.testing.assert_allclose(table["credit_history_years"], years)
    assert set(table["has_public_record"].dropna().unique()) <= {0.0, 1.0}
    assert table["revol_util"].isna().sum() == 10   # a tabela não imputa


def test_profile_pipeline_can_be_pickled(loans):
    import pickle
    profiles = BorrowerProfiles()
    fitted = profiles.pipeline().fit(loans[profiles.source_columns()])
    restored = pickle.loads(pickle.dumps(fitted))
    pd.testing.assert_frame_equal(restored.transform(loans), fitted.transform(loans))


def test_profiles_reject_ineligible_variables():
    # total_pymnt: pós-concessão (proibida); int_rate: ❌ no clustering (tabela da Fase 1)
    with pytest.raises(ValueError, match="não elegíveis"):
        BorrowerProfiles(features=["fico_range_low", "total_pymnt"], log_features=[])
    with pytest.raises(ValueError, match="não elegíveis"):
        BorrowerProfiles(features=["fico_range_low", "int_rate"], log_features=[])


def test_profiles_reject_inconsistent_lists():
    with pytest.raises(ValueError, match="log"):
        BorrowerProfiles(features=["fico_range_low", "dti"], log_features=["annual_inc"])
    with pytest.raises(ValueError, match="descritores"):
        BorrowerProfiles(descriptors=["dti"])


# ---------------------------------------------------------------------------------------
# Estados (StateAggregator)
# ---------------------------------------------------------------------------------------

@pytest.fixture
def state_table():
    """Pedidos de 3 estados, com valores que se confirmam à mão."""
    accepted = pd.DataFrame({
        "addr_state": ["CA", "CA", "CA", "TX"],
        "issue_d": pd.to_datetime(["2012-01-01", "2014-01-01", "2014-02-01", "2013-10-01"]),
        "loan_amnt": [10_000.0, 20_000.0, 3_000.0, 8_000.0],
        "dti": [10.0, 20.0, 90.0, 30.0],
        "fico_range_low": [700.0, 720.0, 740.0, 660.0],
        "fico_range_high": [704.0, 724.0, 744.0, 664.0],
    }, index=[7, 3, 9, 5])   # índice fora de ordem, como depois de uma filtragem
    rejected = pd.DataFrame({
        "addr_state": ["CA", "CA", "CA", "ND", None],
        "application_date": pd.to_datetime(["2012-05-10", "2013-11-03", "2014-06-01", "2012-02-02",
                                            "2012-03-03"]),
        "amount_requested": [5_000.0, 1_000.0, 12_000.0, 3_000.0, 9_000.0],
        "dti": [40.0, np.nan, 15.0, 5.0, 50.0],
        "risk_score": [600.0, 800.0, 900.0, np.nan, 500.0],
    })
    return StateAggregator().table(accepted, rejected).set_index("state")


def test_state_table_combines_accepted_and_rejected(state_table):
    ca = state_table.loc["CA"]
    assert (ca["n_applications"], ca["n_accepted"]) == (6, 3)
    assert ca["approval_rate"] == pytest.approx(50.0)
    assert ca["amount_accepted"] == pytest.approx(11_000)   # média (a mediana seria 10 000)
    assert ca["amount_rejected"] == pytest.approx(6_000)    # média (a mediana seria 5 000)
    assert ca["dti"] == pytest.approx(20.0)                 # mediana (a média seria 35)


def test_state_risk_score_uses_only_the_months_before_the_scale_change(state_table):
    # Ficam o aceite de 2012 (ponto médio 702) e o rejeitado de 2012 (600). Saem os pedidos de
    # 2014 e o rejeitado de 2013-11-03, do mês em que a escala mudou
    assert state_table.loc["CA", "risk_score"] == pytest.approx((702 + 600) / 2)
    assert state_table.loc["CA", "n_risk_score"] == 2


def test_state_without_accepted_loans_stays_in_the_table(state_table):
    nd = state_table.loc["ND"]
    assert nd["approval_rate"] == 0
    assert np.isnan(nd["amount_accepted"]) and np.isnan(nd["risk_score"])
    assert nd["n_risk_score"] == 0


def test_applications_without_state_are_left_out(state_table):
    assert list(state_table.index) == ["CA", "ND", "TX"]
    assert state_table["n_applications"].sum() == 8


def test_state_profiles_need_a_minimum_of_applications(state_table):
    table = state_table.reset_index()
    everyone = StateAggregator(min_applications=1).profiles(table)
    assert list(everyone.index) == ["CA", "ND", "TX"]
    assert list(everyone.columns) == STATE_FEATURES
    assert list(StateAggregator(min_applications=2).profiles(table).index) == ["CA"]


def test_state_risk_score_from_too_few_applications_becomes_missing(state_table):
    # CA tem 6 pedidos, mas só 2 com risk score no período FICO
    table = state_table.reset_index()
    assert StateAggregator(min_applications=2).profiles(table).loc["CA", "risk_score"] == 651
    profile = StateAggregator(min_applications=3).profiles(table).loc["CA"]
    assert np.isnan(profile["risk_score"])
    assert profile["approval_rate"] == pytest.approx(50.0)     # as outras variáveis ficam
    assert table.set_index("state").loc["CA", "risk_score"] == 651   # a tabela não muda


def test_state_pipeline_imputes_the_median_and_standardizes():
    profiles = pd.DataFrame({"approval_rate": [8.0, 10.0, 12.0, 14.0],
                             "risk_score": [630.0, 640.0, 665.0, np.nan]},
                            index=["AL", "OH", "CA", "MS"])
    X = StateAggregator().pipeline().fit_transform(profiles)
    assert list(X.index) == ["AL", "OH", "CA", "MS"] and list(X.columns) == list(profiles.columns)
    assert X.loc["MS", "risk_score"] == X.loc["OH", "risk_score"]   # 640, a mediana dos outros
    np.testing.assert_allclose(X.mean(), 0, atol=1e-12)
    np.testing.assert_allclose(X.std(ddof=0), 1)


def test_state_stability_compares_the_common_states():
    # Dois grupos de três estados, bem separados nas duas variáveis
    profiles = pd.DataFrame({"approval_rate": [8.0, 8.1, 8.2, 15.0, 15.1, 15.2],
                             "dti": [22.0, 22.1, 22.2, 14.0, 14.1, 14.2]},
                            index=["AL", "AR", "KY", "CA", "NY", "WA"])
    swapped = profiles.copy()
    swapped.loc[["KY", "CA"]] = profiles.loc[["CA", "KY"]].to_numpy()   # KY e CA trocam de grupo
    variants = {("estado", "AL"): profiles.drop(index="AL"),
                ("variável", "dti"): profiles.drop(columns="dti"),
                ("período", "troca"): swapped.iloc[::-1]}               # outra ordem das linhas
    table = StateAggregator().stability(profiles, variants, [kmeans_spec([2]), ward_spec([2, 3])])

    assert len(table) == 3 * 3                                          # variantes x configurações
    k2 = table[table["k"] == 2].set_index(["modelo", "variante"])
    for model in ("k-means", "Ward"):
        assert k2.loc[(model, "AL"), "estados"] == 5                    # só os estados em comum
        assert k2.loc[(model, "AL"), "ari"] == 1 and k2.loc[(model, "dti"), "ari"] == 1
        assert k2.loc[(model, "troca"), "matched"] == pytest.approx(4 / 6)
        assert k2.loc[(model, "troca"), "ari"] < 0.5


# ---------------------------------------------------------------------------------------
# Grelhas (ClusterGrid)
# ---------------------------------------------------------------------------------------

class CountingKMeans(KMeans):
    """KMeans que conta quantas vezes foi ajustado (para testar a retoma)."""
    fits = 0

    def fit(self, X, y=None, sample_weight=None):
        CountingKMeans.fits += 1
        return super().fit(X, y, sample_weight)


def counting_spec(k_values=(2, 3, 4)):
    factory = partial(CountingKMeans, n_init=3, random_state=0)
    return ModelSpec("k-means", factory, {"n_clusters": list(k_values)})


@pytest.fixture
def grid(tmp_path):
    CountingKMeans.fits = 0
    return ClusterGrid("teste", results_dir=tmp_path / "results", labels_dir=tmp_path / "labels",
                       verbose=False)


def test_kmeans_spec_default_grid():
    spec = kmeans_spec()
    assert spec.name == "k-means"
    assert [params["n_clusters"] for _, params in spec.configs()] == list(range(2, 11))
    model = spec.make({"n_clusters": 4})
    assert model.n_init == 10 and model.random_state == 42
    assert kmeans_spec([4], n_init=1_000).make({"n_clusters": 4}).n_init == 1_000


def test_grid_runs_every_configuration(grid, blobs):
    X, _ = blobs
    table = grid.run(X, [counting_spec()])
    assert len(table) == 3
    assert grid.results_path.name == "clustering_teste.csv"
    assert {"n_iter", "wss", "silhouette", "davies_bouldin", "dunn", "fit_seconds"} <= set(table.columns)
    # Os blobs têm 3 grupos: a silhueta é máxima em k = 3
    best = table.loc[table["silhouette"].idxmax(), "params"]
    assert json.loads(best) == {"n_clusters": 3}
    # A WSS medida é a inertia do k-means (ajustado em todos os pontos)
    for row in table.itertuples():
        labels = grid.labels(row.model, row.config_id)
        assert len(labels) == len(X)
        assert row.wss == pytest.approx(within_cluster_ss(X, labels))


def test_grid_resumes_without_refitting(grid, blobs):
    X, _ = blobs
    first = grid.run(X, [counting_spec()])
    assert CountingKMeans.fits == 3
    second = grid.run(X, [counting_spec((2, 3, 4, 5))])   # só k = 5 é novo
    assert CountingKMeans.fits == 4
    assert len(second) == 4
    pd.testing.assert_frame_equal(second.iloc[:3].reset_index(drop=True), first)


def test_grid_recompute_starts_again(grid, blobs):
    X, _ = blobs
    grid.run(X, [counting_spec()])
    table = grid.run(X, [counting_spec((2,))], recompute=True)
    assert CountingKMeans.fits == 4
    assert len(table) == 1


def test_grid_refits_a_configuration_without_labels(grid, blobs):
    X, _ = blobs
    table = grid.run(X, [counting_spec()])
    lost = table.iloc[0]
    grid._labels_path(lost["model"], lost["config_id"]).unlink()
    again = grid.run(X, [counting_spec()])
    assert CountingKMeans.fits == 4
    assert len(again) == 3                                  # sem linhas repetidas
    assert again["config_id"].is_unique


def test_grid_fits_on_a_sample_but_labels_every_point(grid, blobs):
    X, _ = blobs
    spec = ModelSpec("GMM", partial(GaussianMixture, random_state=0),
                     {"n_components": [3]}, max_train_rows=200)
    table = grid.run(X, [spec])
    row = table.iloc[0]
    assert row["n_fit"] == 200 and row["n_points"] == len(X)
    assert {"bic", "aic", "converged", "mean_max_proba"} <= set(table.columns)
    assert len(grid.labels(row["model"], row["config_id"])) == len(X)


def test_gmm_spec_default_grid():
    spec = gmm_spec()
    configs = [params for _, params in spec.configs()]
    assert len(configs) == 9 * 2
    assert {p["covariance_type"] for p in configs} == {"full", "diag"}
    assert sorted({p["n_components"] for p in configs}) == list(range(2, 11))
    model = spec.make({"n_components": 3, "covariance_type": "diag"})
    assert model.n_init == 3 and model.random_state == 42
    assert spec.max_train_rows is None


def test_ward_spec_default_grid():
    spec = ward_spec()
    assert spec.name == "Ward"
    assert [params["n_clusters"] for _, params in spec.configs()] == list(range(2, 7))
    assert spec.make({"n_clusters": 3}).linkage == "ward"


def test_grid_runs_ward_without_predict(grid, blobs):
    X, truth = blobs
    table = grid.run(X, [ward_spec()])
    assert len(table) == 5
    best = table.loc[table["silhouette"].idxmax()]
    assert json.loads(best["params"]) == {"n_clusters": 3}
    # Um grupo por ponto, pela ordem de X
    assert matched_share(truth, grid.labels("Ward", best["config_id"])) == 1.0


def test_grid_rejects_a_sample_when_the_model_cannot_predict(grid, blobs):
    X, _ = blobs
    spec = ModelSpec("Ward", AgglomerativeClustering, {"n_clusters": [3]}, max_train_rows=200)
    with pytest.raises(ValueError, match="predict"):
        grid.run(X, [spec])


def test_model_info_of_gmm_and_kmeans(blobs):
    X, _ = blobs
    gmm = GaussianMixture(3, random_state=0).fit(X)
    info = model_info(gmm, X)
    assert info["bic"] == pytest.approx(gmm.bic(X))
    assert info["converged"] is True
    # Blobs bem separados: cada ponto pertence claramente a um grupo
    assert 0.95 < info["mean_max_proba"] <= 1.0
    km_info = model_info(KMeans(3, n_init=3, random_state=0).fit(X), X)
    assert set(km_info) == {"n_iter"}


def test_gmm_bic_prefers_the_true_number_of_groups(grid, blobs):
    X, _ = blobs
    spec = ModelSpec("GMM", partial(GaussianMixture, random_state=0),
                     {"n_components": [2, 3, 4, 5], "covariance_type": ["full"]})
    table = grid.run(X, [spec])
    best = table.loc[table["bic"].idxmin(), "params"]
    assert json.loads(best)["n_components"] == 3


def test_grid_labels_must_exist(grid):
    with pytest.raises(FileNotFoundError):
        grid.labels("k-means", "nao_existe")
