# MIT License
#
# Copyright (c) 2024 DALabNOVA
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""
Entry point of multiclass SLIM-GSGP.

Generalises SLIM-GSGP to K-class classification: every individual carries K trees
(one per class) in its base block, and each inflate adds a block whose class mask decides
which of the K classes receive a SLIM delta. The number of classes K is a run parameter
(inferred from y_train if not given). All six original SLIM versions are supported.
"""
import os
import uuid
import warnings

import torch
from slim_gsgp.algorithms.SLIM_GSGP_MC.operators.mutators import (CLASS_MODES, DEFLATE_MODES, MASK_MODES, MS_MODES,
                                                                  mc_deflate_mutation, mc_inflate_mutation,
                                                                  mc_least_harm_deflate)
from slim_gsgp.algorithms.SLIM_GSGP_MC.slim_gsgp_mc import SLIM_GSGP_MC
from slim_gsgp.config.slim_config import CONSTANTS, FUNCTIONS, initializer_options
from slim_gsgp.evaluators.fitness_functions import cross_entropy, error_rate, macro_f1_loss
from slim_gsgp.selection.selection_algorithms import tournament_selection_min
from slim_gsgp.utils.logger import log_settings
from slim_gsgp.utils.utils import check_slim_version, generate_random_uniform, get_best_min, get_terminals

classification_fitness_options = {
    "cross_entropy": cross_entropy,
    "macro_f1": macro_f1_loss,
    "error_rate": error_rate,
}


def slim_mc(X_train: torch.Tensor, y_train: torch.Tensor, X_test: torch.Tensor = None, y_test: torch.Tensor = None,
            dataset_name: str = None,
            slim_version: str = "SLIM+SIG2",
            n_classes: int = None,
            mask_mode: str = "bernoulli",
            p_mask: float = 0.5,
            pop_size: int = 100,
            n_iter: int = 100,
            elitism: bool = True,
            n_elites: int = 1,
            init_depth: int = 6,
            ms_lower: float = 0, ms_upper: float = 1,
            p_inflate: float = 0.2,
            log_path: str = None,
            seed: int = 74,
            log_level: int = 0,
            verbose: int = 0,
            fitness_function: str = "cross_entropy",
            initializer: str = "rhh",
            prob_const: float = 0.2,
            tree_functions: list = list(FUNCTIONS.keys()),
            tree_constants: list = [float(key.replace("constant_", "").replace("_", "-")) for key in CONSTANTS],
            copy_parent: bool = True,
            max_depth: int | None = 15,
            n_jobs: int = 1,
            tournament_size: int = 2,
            test_elite: bool = True,
            ms_mode: str = "random",
            class_mode: str = "uniform",
            n_candidates: int = 1,
            deflate_mode: str = "random",
            class_balance: float = 0.0,
            parsimony: float = 0.0):
    """
    Run multiclass SLIM-GSGP.

    Parameters (only those that differ from `slim_gsgp.main_slim.slim` are listed)
    ----------
    y_train, y_test : torch.Tensor
        Integer class labels in 0..K-1.
    n_classes : int, optional
        Number of classes K. Inferred as max(y_train) + 1 if None.
    mask_mode : {"bernoulli", "one_hot", "all"}
        How the class mask of each inflate block is sampled.
    p_mask : float
        Probability of each class being active in a block (mask_mode="bernoulli").
    fitness_function : {"cross_entropy", "macro_f1", "error_rate"}
        Classification fitness computed on the (n, K) logits; always minimised.
    ms_mode : {"random", "optimal"}
        "random": ms ~ U(ms_lower, ms_upper), as in the original SLIM. "optimal": ms is the signed step in
        [-ms_upper, ms_upper] that minimises the training cross-entropy.
    class_mode : {"uniform", "error"}
        With mask_mode="one_hot", choose the class uniformly or in proportion to its current difficulty.
    n_candidates : int
        With ms_mode="optimal", random blocks tried per inflate (the best one is kept).
    deflate_mode : {"random", "least_harm"}
        Remove a random block (original) or the one whose removal hurts the training cross-entropy least.
    class_balance : float in [0, 1]
        0: plain cross-entropy; 1: classes weighted by inverse frequency; in between: softer weights.
    parsimony : float
        Fitness penalty per node, used in selection and elitism.

    Returns
    -------
    MCIndividual
        Best individual found. Use .predict(X), .predict_proba(X), .print_tree_representation().
    """
    # ================================ input validation
    op, sig, two_trees = check_slim_version(slim_version=slim_version)
    X_train = torch.as_tensor(X_train, dtype=torch.float32)
    y_train = torch.as_tensor(y_train).long()
    if X_test is not None:
        X_test = torch.as_tensor(X_test, dtype=torch.float32)
    if y_test is not None:
        y_test = torch.as_tensor(y_test).long()

    if n_classes is None:
        n_classes = int(y_train.max()) + 1
    assert isinstance(n_classes, int) and n_classes >= 2, "n_classes must be an int >= 2"
    for name, y in (("y_train", y_train), ("y_test", y_test)):
        if y is not None:
            assert y.min() >= 0 and y.max() < n_classes, f"{name} labels must be in 0..{n_classes - 1}"
    if len(torch.unique(y_train)) < n_classes:
        warnings.warn("Some classes do not appear in y_train.")

    assert mask_mode in MASK_MODES, f"mask_mode must be one of {MASK_MODES}"
    assert 0 < p_mask <= 1, "p_mask must be in (0, 1]"
    assert fitness_function in classification_fitness_options, \
        f"fitness_function must be one of {list(classification_fitness_options)}"
    assert initializer in initializer_options, f"initializer must be one of {list(initializer_options)}"
    assert isinstance(ms_lower, (int, float)) and isinstance(ms_upper, (int, float)), \
        "Both ms_lower and ms_upper must be either int or float"
    if max_depth is not None:
        assert init_depth + 6 <= max_depth, f"max_depth must be at least {init_depth + 6}"
    if test_elite and (X_test is None or y_test is None):
        warnings.warn("If test_elite is True, a test dataset must be provided. test_elite has been set to False")
        test_elite = False
    if dataset_name is None:
        dataset_name = "dataset_1"
    if log_path is None:
        log_path = os.path.join(os.getcwd(), "log", "slim_gsgp_mc.csv")
    if not elitism:
        n_elites = 0

    assert ms_mode in MS_MODES, f"ms_mode must be one of {MS_MODES}"
    assert class_mode in CLASS_MODES, f"class_mode must be one of {CLASS_MODES}"
    assert deflate_mode in DEFLATE_MODES, f"deflate_mode must be one of {DEFLATE_MODES}"
    assert n_candidates >= 1, "n_candidates must be at least 1"
    assert 0 <= class_balance <= 1, "class_balance must be in [0, 1]"
    assert parsimony >= 0, "parsimony must be >= 0"
    loss_weights = None
    if class_balance > 0:
        counts = torch.bincount(y_train, minlength=n_classes).clamp(min=1).float()
        loss_weights = (len(y_train) / (n_classes * counts)) ** class_balance

    # ================================ parameters (fresh dicts: no shared module state)
    pi_init = {
        "FUNCTIONS": {key: FUNCTIONS[key] for key in tree_functions},
        "TERMINALS": get_terminals(X_train),
        "CONSTANTS": {f"constant_{str(n).replace('-', '_')}": (lambda _, num=n: torch.tensor(num))
                      for n in tree_constants},
        "init_pop_size": pop_size,
        "init_depth": init_depth,
        "p_c": prob_const,
    }
    params = {
        "initializer": initializer_options[initializer],
        "selector": tournament_selection_min(tournament_size),
        "inflate_mutator": mc_inflate_mutation(
            FUNCTIONS=pi_init["FUNCTIONS"], TERMINALS=pi_init["TERMINALS"], CONSTANTS=pi_init["CONSTANTS"],
            n_classes=n_classes, two_trees=two_trees, operator=op, sig=sig, mask_mode=mask_mode, p_mask=p_mask,
            ms_mode=ms_mode, class_mode=class_mode, n_candidates=n_candidates, ms_max=ms_upper, y_train=y_train,
            loss_weights=loss_weights),
        "deflate_mutator": (mc_deflate_mutation if deflate_mode == "random"
                            else mc_least_harm_deflate(y_train, loss_weights)),
        "ms": generate_random_uniform(ms_lower, ms_upper),
        "find_elit_func": get_best_min,
        "n_classes": n_classes,
        "p_inflate": p_inflate,
        "pop_size": pop_size,
        "seed": seed,
        "operator": op,
        "copy_parent": copy_parent,
        "parsimony": parsimony,
    }
    ffunction = classification_fitness_options[fitness_function]
    if loss_weights is not None and fitness_function == "cross_entropy":
        def ffunction(y_true, y_pred):
            return torch.nn.functional.cross_entropy(y_pred, y_true.long(), weight=loss_weights)
    run_id = uuid.uuid1()
    solve_params = {
        "run_info": [slim_version, run_id, dataset_name],
        "n_iter": n_iter, "elitism": elitism, "n_elites": n_elites, "log": log_level, "verbose": verbose,
        "test_elite": test_elite, "log_path": log_path, "ffunction": ffunction,
        "max_depth": max_depth, "n_jobs": n_jobs,
    }

    # ================================ run
    optimizer = SLIM_GSGP_MC(pi_init=pi_init, **params)
    optimizer.solve(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, curr_dataset=dataset_name,
                    **solve_params)

    if log_level != 0:
        log_settings(
            path=os.path.join(os.path.dirname(log_path), "slim_mc_settings.csv"),
            settings_dict=[solve_params, params, pi_init,
                           {"mask_mode": mask_mode, "p_mask": p_mask, "fitness_function": fitness_function}],
            unique_run_id=run_id,
        )
    optimizer.elite.version = slim_version
    return optimizer.elite
