"""Tests for multiclass SLIM-GSGP (slim_gsgp.main_slim_mc)."""
import random

import pytest
import torch
from sklearn.datasets import load_iris, make_classification
from sklearn.metrics import f1_score, log_loss

from slim_gsgp.algorithms.GP.representations.tree import Tree as GP_Tree
from slim_gsgp.algorithms.GSGP.representations.tree import Tree
from slim_gsgp.algorithms.SLIM_GSGP_MC.operators.mutators import (mc_deflate_mutation, mc_inflate_mutation,
                                                                  sample_mask)
from slim_gsgp.config.slim_config import CONSTANTS, FUNCTIONS
from slim_gsgp.evaluators.fitness_functions import cross_entropy, macro_f1_loss
from slim_gsgp.main_slim_mc import slim_mc
from slim_gsgp.utils.utils import check_slim_version, get_terminals, train_test_split

VERSIONS = ["SLIM+SIG2", "SLIM*SIG2", "SLIM+SIG1", "SLIM*SIG1", "SLIM+ABS", "SLIM*ABS"]


@pytest.fixture(scope="module")
def iris_split():
    iris = load_iris()
    X = torch.tensor(iris.data, dtype=torch.float32)
    y = torch.tensor(iris.target)
    return train_test_split(X, y, p_test=0.3, seed=0)


def _run(data, **kw):
    X_train, X_test, y_train, y_test = data
    params = dict(pop_size=20, n_iter=10, seed=1, verbose=0, log_level=0)
    params.update(kw)
    return slim_mc(X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, **params)


# end-to-end
@pytest.mark.parametrize("version", VERSIONS)
def test_all_versions_run_and_are_consistent(iris_split, version):
    X_train, X_test, y_train, y_test = iris_split
    elite = _run(iris_split, slim_version=version)
    B, K, n = elite.train_semantics.shape
    assert (B, K, n) == (elite.size, 3, len(X_train))
    # predict() recomputes from the structure: must match the cached semantics
    assert torch.allclose(elite.predict_logits(X_train), elite.logits(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(elite.predict_logits(X_test), elite.logits(testing=True), atol=1e-4, rtol=1e-4)
    proba = elite.predict_proba(X_test)
    assert proba.shape == (len(X_test), 3)
    assert torch.allclose(proba.sum(dim=1), torch.ones(len(X_test)))
    assert set(elite.predict(X_test).tolist()) <= {0, 1, 2}


def test_n_classes_inferred_and_generic():
    X, y = make_classification(n_samples=200, n_features=6, n_informative=4, n_classes=5,
                               n_clusters_per_class=1, random_state=0)
    data = train_test_split(torch.tensor(X, dtype=torch.float32), torch.tensor(y), p_test=0.3, seed=0)
    elite = _run(data)
    assert elite.n_classes == 5 and elite.train_semantics.shape[1] == 5
    elite2 = _run(data[:2] + data[2:], n_classes=5)
    assert elite2.n_classes == 5


def test_binary_case(iris_split):
    X_train, X_test, y_train, y_test = iris_split
    keep_tr, keep_te = y_train < 2, y_test < 2
    elite = _run((X_train[keep_tr], X_test[keep_te], y_train[keep_tr], y_test[keep_te]))
    assert elite.n_classes == 2


def test_reproducible(iris_split):
    assert _run(iris_split).fitness == _run(iris_split).fitness


def test_test_fitness_matches_predictions(iris_split):
    X_train, X_test, y_train, y_test = iris_split
    elite = _run(iris_split, fitness_function="macro_f1")
    expected = 1 - f1_score(y_test.numpy(), elite.predict(X_test).numpy(), average="macro", zero_division=0)
    assert elite.test_fitness == pytest.approx(expected, abs=1e-6)


def test_invalid_labels_rejected(iris_split):
    X_train, X_test, y_train, y_test = iris_split
    with pytest.raises(AssertionError):
        slim_mc(X_train=X_train, y_train=y_train, n_classes=2, n_iter=1, pop_size=4)


# operators
def _base_population(X, version, K=3, mask_mode="bernoulli"):
    """Build one base individual + an inflate operator outside the solver."""
    from slim_gsgp.algorithms.SLIM_GSGP_MC.representations.block import MultiBlock
    from slim_gsgp.algorithms.SLIM_GSGP_MC.representations.individual import MCIndividual
    from slim_gsgp.initializers.initializers import rhh

    op, sig, two = check_slim_version(version)
    TERMINALS = get_terminals(X)
    for cls in (Tree, GP_Tree):
        cls.FUNCTIONS, cls.TERMINALS, cls.CONSTANTS = FUNCTIONS, TERMINALS, CONSTANTS
    trees = [rhh(4, 4, FUNCTIONS, TERMINALS, CONSTANTS, 0.2)[0] for _ in range(K)]
    base = MultiBlock([Tree(t, None, None, True) for t in trees], [1] * K, op)
    ind = MCIndividual([base], operator=op)
    ind.calculate_semantics(X)
    inflate = mc_inflate_mutation(FUNCTIONS, TERMINALS, CONSTANTS, K, two_trees=two, operator=op, sig=sig,
                                  mask_mode=mask_mode)
    return ind, inflate


@pytest.mark.parametrize("version", VERSIONS)
def test_inflate_leaves_inactive_classes_unchanged(iris_split, version):
    X = iris_split[0]
    random.seed(0)
    torch.manual_seed(0)
    ind, inflate = _base_population(X, version, mask_mode="one_hot")
    for _ in range(5):
        off = inflate(ind, 0.5, X, max_depth=4, p_c=0.2)
        mask = off.collection[-1].mask
        before, after = ind.logits(), off.logits()
        for k, m in enumerate(mask):
            if not m:
                assert torch.equal(before[:, k], after[:, k])
        ind = off


@pytest.mark.parametrize("version", ["SLIM+SIG2", "SLIM+SIG1", "SLIM+ABS"])
def test_additive_step_is_bounded_by_ms(iris_split, version):
    X = iris_split[0]
    random.seed(1)
    ind, inflate = _base_population(X, version, mask_mode="all")
    ms = 0.3
    off = inflate(ind, ms, X, max_depth=4, p_c=0.2)
    assert torch.all(torch.abs(off.logits() - ind.logits()) <= ms + 1e-6)


def test_inflate_then_deflate_restores_semantics(iris_split):
    X = iris_split[0]
    random.seed(2)
    ind, inflate = _base_population(X, "SLIM+SIG2")
    off = inflate(ind, 0.5, X, max_depth=4, p_c=0.2)
    back = mc_deflate_mutation(off)  # only one delta block -> must remove it
    assert back.size == 1 and torch.equal(back.logits(), ind.logits())


def test_size_attributes(iris_split):
    X = iris_split[0]
    random.seed(3)
    ind, inflate = _base_population(X, "SLIM+SIG2", mask_mode="one_hot")
    for _ in range(4):
        ind = inflate(ind, 0.5, X, max_depth=4, p_c=0.2)
    assert sum(ind.blocks_per_class) == ind.size - 1 + ind.n_classes  # base counts for every class
    assert ind.nodes_count == sum(ind.nodes_per_class)


def test_sample_mask():
    random.seed(0)
    for _ in range(200):
        assert sum(sample_mask(4, "bernoulli", 0.1)) >= 1
        assert sum(sample_mask(4, "one_hot")) == 1
    assert sample_mask(4, "all") == [1, 1, 1, 1]


# fitness
def test_fitness_functions_match_sklearn():
    torch.manual_seed(0)
    logits = torch.randn(50, 4)
    y = torch.randint(0, 4, (50,))
    ref_ce = log_loss(y.numpy(), torch.softmax(logits, 1).numpy(), labels=[0, 1, 2, 3])
    assert float(cross_entropy(y, logits)) == pytest.approx(ref_ce, rel=1e-5)
    ref_f1 = f1_score(y.numpy(), logits.argmax(1).numpy(), average="macro", zero_division=0)
    assert float(macro_f1_loss(y, logits)) == pytest.approx(1 - ref_f1, abs=1e-6)


# ------------------------------------------------------------------ optional improvements
def _iris_tensors():
    iris = load_iris()
    return torch.tensor(iris.data, dtype=torch.float32), torch.tensor(iris.target)


def _improved(X, y, **kwargs):
    params = dict(n_iter=15, pop_size=20, init_depth=2, seed=1, mask_mode="one_hot", slim_version="SLIM+SIG1",
                  ms_upper=10, test_elite=False)
    return slim_mc(X_train=X, y_train=y, **{**params, **kwargs})


@pytest.mark.parametrize("operator", ["sum", "mul"])
def test_optimal_step_never_increases_the_loss(operator):
    from slim_gsgp.algorithms.SLIM_GSGP_MC.operators.mutators import optimal_step
    torch.manual_seed(0)
    y = torch.randint(0, 3, (80,))
    for _ in range(20):
        logits, direction = torch.randn(80, 3), torch.zeros(80, 3)
        direction[:, 1] = 2 * torch.rand(80) - 1
        if operator == "mul":
            direction = direction * logits
        ms, loss = optimal_step(logits, direction, y, ms_max=10)
        assert abs(ms) <= 10
        assert loss <= float(torch.nn.functional.cross_entropy(logits, y)) + 1e-5


@pytest.mark.parametrize("version", ["SLIM+SIG2", "SLIM*SIG2", "SLIM+SIG1", "SLIM*SIG1", "SLIM+ABS", "SLIM*ABS"])
def test_improved_options_run_and_predict_consistently(version):
    X, y = _iris_tensors()
    elite = _improved(X, y, slim_version=version, ms_mode="optimal", n_candidates=3, class_mode="error",
                      deflate_mode="least_harm", class_balance=0.5, parsimony=1e-4)
    assert torch.allclose(elite.logits(), elite.predict_logits(X), rtol=1e-3, atol=1e-3)


def test_refine_prunes_without_exceeding_the_tolerance():
    from slim_gsgp.algorithms.SLIM_GSGP_MC.refine import refine
    X, y = _iris_tensors()
    elite = _improved(X, y, ms_mode="optimal", n_candidates=3)

    def loss(m):
        return float(torch.nn.functional.cross_entropy(m.predict_logits(X), y))

    refit, pruned = refine(elite, X, y, tol=0), refine(elite, X, y, tol=0.05)
    assert loss(refit) <= loss(elite) + 1e-3
    assert loss(pruned) <= loss(refit) * 1.05 + 1e-3
    assert pruned.nodes_count <= refit.nodes_count == elite.nodes_count


def test_fast_step_matches_the_general_one():
    from slim_gsgp.algorithms.SLIM_GSGP_MC.operators.mutators import optimal_step, optimal_steps_one_class
    torch.manual_seed(0)
    y, logits, units = torch.randint(0, 4, (100,)), torch.randn(100, 4), 2 * torch.rand(5, 100) - 1
    before = float(torch.nn.functional.cross_entropy(logits, y))
    steps, change = optimal_steps_one_class(logits, units, 2, y, ms_max=10, n_steps=20)
    for i in range(5):
        direction = torch.zeros(100, 4)
        direction[:, 2] = units[i]
        ms, loss = optimal_step(logits, direction, y, ms_max=10, n_steps=20)
        assert abs(ms - float(steps[i])) < 1e-2
        assert abs(loss - before - float(change[i])) < 1e-4


@pytest.mark.parametrize("version", ["SLIM+SIG1", "SLIM+ABS"])
def test_compact_count_matches_the_compact_expression(version):
    """Rebuild z_k as base + constant + sum of a*sig(t) or a/(1+|t|): same logits, nodes counted by hand."""
    from slim_gsgp.algorithms.GSGP.representations.tree_utils import apply_tree
    X, y = _iris_tensors()
    elite = _improved(X, y, slim_version=version, ms_mode="optimal", n_candidates=3)
    z, nodes = elite.collection[0].predict(X), sum(elite.collection[0].nodes)
    for k in range(3):
        constant, active = 0.0, [b.components[k] for b in elite.collection[1:] if b.mask[k]]
        for c in active:
            out, ms = apply_tree(c.structure[1], X), float(c.structure[-1])
            if version == "SLIM+SIG1":
                z[k], constant = z[k] + 2 * ms * torch.sigmoid(out), constant - ms
                nodes += 1 + 3 + c.structure[1].nodes  # +, a, *, sig
            else:
                z[k], constant = z[k] - 2 * ms / (1 + torch.abs(out)), constant + ms
                nodes += 1 + 5 + c.structure[1].nodes  # +, a, /, 1, +, abs
        if active:
            z[k], nodes = z[k] + constant, nodes + 2
    assert torch.allclose(z.T, elite.predict_logits(X), atol=1e-3)
    assert nodes == elite.compact_nodes_count
