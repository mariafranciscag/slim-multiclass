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
Final refinement of an additive multiclass SLIM-GSGP individual.

The structure found by evolution is kept: the mutation steps of all delta blocks are jointly refitted
on the training data (a convex problem) and blocks that the model can do without are removed. The
result is still a sum of SLIM blocks, so every method of MCIndividual works on it.
"""
import torch
from slim_gsgp.algorithms.GSGP.representations.tree import Tree
from slim_gsgp.algorithms.SLIM_GSGP_MC.representations.block import MultiBlock
from slim_gsgp.algorithms.SLIM_GSGP_MC.representations.individual import MCIndividual


def _fit_steps(base, units, y, weights, start, l2):
    """Steps minimising CE(base + sum_b ms_b * units_b) + l2/2 * mean(ms^2)."""
    steps = start.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([steps], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = base + torch.einsum("b,bnk->nk", steps, units)
        loss = torch.nn.functional.cross_entropy(logits, y, weight=weights) + 0.5 * l2 * (steps ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    steps = steps.detach()
    with torch.no_grad():
        logits = base + torch.einsum("b,bnk->nk", steps, units)
        loss = float(torch.nn.functional.cross_entropy(logits, y, weight=weights))
    return steps, loss, logits


def _reductions(structure):
    """All trees obtained by replacing one function node of a tuple tree by one of its arguments."""
    if not isinstance(structure, tuple):
        return []
    out = list(structure[1:])
    for i in range(1, len(structure)):
        out += [(*structure[:i], sub, *structure[i + 1:]) for sub in _reductions(structure[i])]
    return out


def _new_tree(structure):
    if isinstance(structure, str):  # a single terminal: Tree only computes size and depth of functions
        tree = Tree(None, train_semantics=None, test_semantics=None, reconstruct=False)
        tree.structure, tree.depth, tree.nodes = structure, 1, 1
        return tree
    return Tree(structure, train_semantics=None, test_semantics=None, reconstruct=True)


def _with_steps(blocks, steps):
    out = []
    for b, s in zip(blocks, steps.tolist()):
        out.append(MultiBlock([None if c is None else _new_tree([*c.structure[:-1], s]) for c in b.components],
                              b.mask, "sum"))
    return out


def _block_reductions(block):
    """Copies of a block (base or delta) with one of its trees made smaller."""
    out = []
    for k, c in enumerate(block.components):
        if c is None:
            continue
        if isinstance(c.structure, tuple):
            variants = [_new_tree(t) for t in _reductions(c.structure) if isinstance(t, tuple)]
        else:
            variants = [_new_tree([*c.structure[:i], _new_tree(t), *c.structure[i + 1:]])
                        for i in range(1, len(c.structure) - 1) for t in _reductions(c.structure[i].structure)]
        out += [MultiBlock([*block.components[:k], v, *block.components[k + 1:]], block.mask, "sum")
                for v in variants]
    return out


def refine(individual, X, y, tol=0.01, class_balance=0.0, l2=1e-4, shrink_trees=True):
    """
    Refit the mutation steps, then make the individual smaller.

    Each move removes a block or replaces a function node inside a tree by one of its arguments, whichever
    raises the training cross-entropy least per node saved; the steps are refitted after every move.

    Parameters
    ----------
    individual : MCIndividual
        Individual of a SLIM+ version (operator "sum").
    X, y : torch.Tensor
        TRAINING data and integer labels. Never pass validation or test data here.
    tol : float
        Moves are accepted while the training cross-entropy stays below (1 + tol) times its value after
        the refit of the full individual. 0 only refits.
    class_balance : float
        Same meaning as in slim_mc.
    l2 : float
        Ridge penalty on the steps.
    shrink_trees : bool
        If False, only whole blocks are removed.
    """
    assert individual.operator == "sum", "refine only supports the additive (SLIM+) versions"
    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y).long()
    blocks = [b for b in individual.collection[1:] if any(float(c.structure[-1]) != 0
                                                          for c in b.components if c is not None)]
    if not blocks:
        return individual
    weights = None
    if class_balance > 0:
        counts = torch.bincount(y, minlength=individual.n_classes).clamp(min=1).float()
        weights = (len(y) / (individual.n_classes * counts)) ** class_balance

    def ce(logits):
        return float(torch.nn.functional.cross_entropy(logits, y, weight=weights))

    def unit_of(block):
        return _with_steps([block], torch.ones(1))[0].predict(X).T

    cache = {}  # id(block) -> (block, [(smaller block, its semantics)]): each block is expanded once

    def smaller(block, base=False):
        if id(block) not in cache:
            cache[id(block)] = (block, [(v, v.predict(X).T if base else unit_of(v))
                                        for v in _block_reductions(block)])
        return cache[id(block)][1]

    base_block = individual.collection[0]
    base = base_block.predict(X).T.clamp(-1e6, 1e6)
    steps = torch.tensor([float(next(c for c in b.components if c is not None).structure[-1]) for b in blocks])
    units = torch.stack([unit_of(b) for b in blocks])  # (B, n, K)
    steps, loss, logits = _fit_steps(base, units, y, weights, steps, l2)
    limit = loss * (1 + tol)

    while tol > 0:
        moves = []  # (harm per node saved, kind, block index, replacement, semantics)
        for i, b in enumerate(blocks):
            without = logits - steps[i] * units[i]
            if len(blocks) > 1:
                moves.append(((ce(without) - loss) / (sum(b.nodes) + 1), "drop", i, None, None))
            if shrink_trees:
                for v, u in smaller(b):
                    saved = sum(b.nodes) - sum(v.nodes)
                    moves.append(((ce(without + steps[i] * u) - loss) / saved, "swap", i, v, u))
        if shrink_trees:
            for v, u in smaller(base_block, base=True):
                saved = sum(base_block.nodes) - sum(v.nodes)
                moves.append(((ce(logits - base + u.clamp(-1e6, 1e6)) - loss) / saved, "base", 0, v, u))
        moves.sort(key=lambda m: m[0])
        accepted = False
        for _, kind, i, v, u in moves[:3]:
            n_blocks, n_units, n_steps, n_base, n_base_block = blocks, units, steps, base, base_block
            if kind == "drop":
                keep = [j for j in range(len(blocks)) if j != i]
                n_blocks, n_units, n_steps = [blocks[j] for j in keep], units[keep], steps[keep]
            elif kind == "swap":
                n_blocks = [*blocks[:i], v, *blocks[i + 1:]]
                n_units = units.clone()
                n_units[i] = u
            else:
                n_base, n_base_block = u.clamp(-1e6, 1e6), v
            fitted = _fit_steps(n_base, n_units, y, weights, n_steps, l2)
            if fitted[1] <= limit:
                blocks, units, base, base_block = n_blocks, n_units, n_base, n_base_block
                steps, loss, logits = fitted
                accepted = True
                break
        if not accepted:
            break

    refined = MCIndividual([base_block, *_with_steps(blocks, steps)], operator="sum")
    refined.version = individual.version
    return refined
