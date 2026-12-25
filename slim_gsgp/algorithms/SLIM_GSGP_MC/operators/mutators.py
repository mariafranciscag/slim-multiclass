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
Inflate and deflate mutations for multiclass SLIM-GSGP.

Inflate: samples a class mask m in {0,1}^K and appends a MultiBlock with one SLIM delta
(built with the ORIGINAL two_trees_delta / one_tree_delta variators) per active class.
Deflate: removes one random non-base block (from all classes), as in the original SLIM.
"""
import random

import torch
from slim_gsgp.algorithms.GSGP.representations.tree import Tree
from slim_gsgp.algorithms.SLIM_GSGP.operators.mutators import one_tree_delta, two_trees_delta
from slim_gsgp.algorithms.SLIM_GSGP_MC.representations.block import MultiBlock
from slim_gsgp.algorithms.SLIM_GSGP_MC.representations.individual import MCIndividual
from slim_gsgp.utils.utils import get_random_tree

MASK_MODES = ("bernoulli", "one_hot", "all")
MS_MODES = ("random", "optimal")
CLASS_MODES = ("uniform", "error")
DEFLATE_MODES = ("random", "least_harm")


def class_difficulty(logits, y):
    """One value per class: 1 - mean predicted probability of the true class (0 = solved)."""
    p_true = torch.softmax(logits, dim=1).gather(1, y.view(-1, 1)).squeeze(1)
    k = logits.shape[1]
    total = torch.zeros(k, dtype=p_true.dtype).index_add_(0, y, 1 - p_true)
    return total / torch.bincount(y, minlength=k).clamp(min=1)


def optimal_step(logits, directions, y, ms_max, weights=None, n_steps=4, l2=1e-3):
    """
    Mutation step that minimises the training cross-entropy of logits + ms * directions.

    The loss is convex in ms, so a few Newton steps are enough. The result is signed and clipped to
    [-ms_max, ms_max]; l2 keeps it finite when the direction separates the classes perfectly.

    Returns (ms, loss at ms).
    """
    w = torch.ones(len(y)) if weights is None else weights[y]
    w = w / w.sum()
    d_true = directions.gather(1, y.view(-1, 1)).squeeze(1)
    ms = 0.0
    for _ in range(n_steps):
        p = torch.softmax(logits + ms * directions, dim=1)
        mean = (p * directions).sum(1)
        grad = float((w * (mean - d_true)).sum()) + l2 * ms
        hess = float((w * ((p * directions ** 2).sum(1) - mean ** 2)).sum()) + l2
        new = max(-ms_max, min(ms_max, ms - grad / hess))
        if abs(new - ms) < 1e-3:
            ms = new
            break
        ms = new
    loss = float(torch.nn.functional.cross_entropy(logits + ms * directions, y, weight=weights))
    return ms, loss


def optimal_steps_one_class(logits, units, k, y, ms_max, weights=None, n_steps=4, l2=1e-3):
    """
    optimal_step for blocks that change the logit of a single class k, for C candidates at once.

    units has shape (C, n): change of logit k per unit of ms. Only the margin of class k against the
    log-sum-exp of the others matters, so the K-class problem becomes a one-dimensional logistic loss.

    Returns (ms, change in training cross-entropy), both of shape (C,).
    """
    w = torch.ones(len(y)) if weights is None else weights[y]
    w = w / w.sum()
    others = torch.cat([logits[:, :k], logits[:, k + 1:]], dim=1)
    margin = logits[:, k] - torch.logsumexp(others, dim=1)
    sign = 1 - 2 * (y == k).float()  # -1 for class k, +1 for the others
    target = (y == k).float()
    ms = torch.zeros(len(units))
    for _ in range(n_steps):
        q = torch.sigmoid(margin + ms.unsqueeze(1) * units)
        grad = ((q - target) * units) @ w + l2 * ms
        hess = (q * (1 - q) * units ** 2) @ w + l2
        ms = torch.clamp(ms - grad / hess, -ms_max, ms_max)
    softplus = torch.nn.functional.softplus
    change = (softplus(sign * (margin + ms.unsqueeze(1) * units)) - softplus(sign * margin)) @ w
    return ms, change


def sample_mask(n_classes, mask_mode="bernoulli", p_mask=0.5, class_weights=None):
    """
    Sample the class mask of a new block.

    bernoulli : each bit ~ Bernoulli(p_mask), resampled until at least one bit is 1
    one_hot   : exactly one class, chosen uniformly (or proportionally to class_weights)
    all       : every class
    """
    if mask_mode == "all":
        return [1] * n_classes
    if mask_mode == "one_hot":
        mask = [0] * n_classes
        if class_weights is None or not sum(class_weights) > 0:
            mask[random.randrange(n_classes)] = 1
        else:
            mask[random.choices(range(n_classes), weights=class_weights)[0]] = 1
        return mask
    if mask_mode == "bernoulli":
        while True:
            mask = [int(random.random() < p_mask) for _ in range(n_classes)]
            if any(mask):
                return mask
    raise ValueError(f"mask_mode must be one of {MASK_MODES}")


def mc_inflate_mutation(FUNCTIONS, TERMINALS, CONSTANTS, n_classes, two_trees=True, operator="sum",
                        sig=False, mask_mode="bernoulli", p_mask=0.5, ms_mode="random", class_mode="uniform",
                        n_candidates=1, ms_max=1.0, y_train=None, loss_weights=None):
    """
    Generate a multiclass inflate mutation.

    Parameters mirror slim_gsgp.algorithms.SLIM_GSGP.operators.mutators.inflate_mutation,
    plus n_classes, mask_mode, p_mask and:

    ms_mode : "random" (original) or "optimal" (step that minimises the training cross-entropy)
    class_mode : "uniform" (original) or "error" (one_hot picks harder classes more often)
    n_candidates : with ms_mode="optimal", number of random blocks tried per inflate; the best is kept
    """
    variator = two_trees_delta(operator=operator) if two_trees else one_tree_delta(operator=operator, sig=sig)
    logistic = True if two_trees else sig
    n_random_trees = 2 if two_trees else 1

    def inflate(individual, ms, X, max_depth=8, p_c=0.1, X_test=None, grow_probability=1, reconstruct=True):
        class_weights = (class_difficulty(individual.logits(), y_train).tolist()
                         if class_mode == "error" else None)
        mask = sample_mask(n_classes, mask_mode, p_mask, class_weights)
        chosen = None
        if ms_mode == "optimal":
            logits, best = individual.logits(), float("inf")
            if sum(mask) == 1:  # fast path: one active class, all candidates at once
                k = mask.index(1)
                options = [[get_random_tree(max_depth, FUNCTIONS, TERMINALS, CONSTANTS, inputs=X, p_c=p_c,
                                            grow_probability=grow_probability, logistic=logistic)
                            for _ in range(n_random_trees)] for _ in range(n_candidates)]
                units = torch.stack([variator(*rts, 1.0, testing=False).expand(len(y_train)) for rts in options])
                if operator != "sum":
                    units = (units - 1) * logits[:, k]
                steps, change = optimal_steps_one_class(logits, units, k, y_train, ms_max, loss_weights)
                best = int(torch.argmin(change))
                ms, chosen = float(steps[best]), [options[best] if m else None for m in mask]
            for _ in range(n_candidates if chosen is None else 0):
                trees = [[get_random_tree(max_depth, FUNCTIONS, TERMINALS, CONSTANTS, inputs=X, p_c=p_c,
                                          grow_probability=grow_probability, logistic=logistic)
                          for _ in range(n_random_trees)] if m else None for m in mask]
                directions = torch.zeros_like(logits)
                for k, rts in enumerate(trees):
                    if rts is not None:
                        unit = variator(*rts, 1.0, testing=False)  # delta (sum) or 1 + delta (mul) for ms = 1
                        directions[:, k] = unit if operator == "sum" else (unit - 1) * logits[:, k]
                step, loss = optimal_step(logits, directions, y_train, ms_max, loss_weights)
                if chosen is None or loss < best:
                    best, chosen, ms = loss, trees, step
        components = []
        for k in range(n_classes):
            if not mask[k]:
                components.append(None)
                continue
            random_trees = chosen[k] if chosen is not None else [
                get_random_tree(max_depth, FUNCTIONS, TERMINALS, CONSTANTS, inputs=X, p_c=p_c,
                                grow_probability=grow_probability, logistic=logistic)
                for _ in range(n_random_trees)
            ]
            if X_test is not None:
                for rt in random_trees:
                    rt.calculate_semantics(X_test, testing=True, logistic=logistic)
            components.append(Tree(
                structure=[variator, *random_trees, ms],
                train_semantics=variator(*random_trees, ms, testing=False),
                test_semantics=variator(*random_trees, ms, testing=True) if X_test is not None else None,
                reconstruct=True,
            ))

        block = MultiBlock(components, mask, operator)
        block.calculate_semantics(X)
        if X_test is not None:
            block.calculate_semantics(X_test, testing=True)

        train = torch.cat([individual.train_semantics, block.train_semantics.unsqueeze(0)])
        test = (torch.cat([individual.test_semantics, block.test_semantics.unsqueeze(0)])
                if individual.test_semantics is not None and block.test_semantics is not None else None)
        return MCIndividual([*individual.collection, block], train, test, operator)

    return inflate


def mc_deflate_mutation(individual, reconstruct=True):
    """Remove one random delta block (the base block, index 0, is never removed)."""
    return _remove_block(individual, random.randint(1, individual.size - 1))


def _remove_block(individual, p):
    collection = [*individual.collection[:p], *individual.collection[p + 1:]]
    train = torch.cat([individual.train_semantics[:p], individual.train_semantics[p + 1:]])
    test = (torch.cat([individual.test_semantics[:p], individual.test_semantics[p + 1:]])
            if individual.test_semantics is not None else None)
    return MCIndividual(collection, train, test, individual.operator)


def mc_least_harm_deflate(y_train, loss_weights=None):
    """Deflate that removes the delta block whose removal gives the lowest training cross-entropy."""

    def deflate(individual, reconstruct=True):
        sem = individual.train_semantics
        if individual.operator == "sum":
            without = individual.logits().T.unsqueeze(0) - sem[1:]
        else:
            without = torch.stack([torch.prod(torch.cat([sem[:p], sem[p + 1:]]), dim=0)
                                   for p in range(1, individual.size)])
        b, k, n = without.shape
        losses = torch.nn.functional.cross_entropy(without.transpose(1, 2).reshape(b * n, k), y_train.repeat(b),
                                                   weight=loss_weights, reduction="none").view(b, n).sum(1)
        return _remove_block(individual, int(torch.argmin(losses)) + 1)

    return deflate
