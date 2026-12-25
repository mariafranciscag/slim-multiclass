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
SLIM_GSGP_MC: evolutionary loop of multiclass SLIM-GSGP.

Same control flow as SLIM_GSGP.solve (inflate/deflate probabilities, copy_parent,
max_depth handling, elitism); only the representation changes.
"""
import random
import time

import numpy as np
import torch
from slim_gsgp.algorithms.GP.representations.tree import Tree as GP_Tree
from slim_gsgp.algorithms.GSGP.representations.tree import Tree
from slim_gsgp.algorithms.SLIM_GSGP_MC.representations.block import MultiBlock
from slim_gsgp.algorithms.SLIM_GSGP_MC.representations.individual import MCIndividual
from slim_gsgp.algorithms.SLIM_GSGP_MC.representations.population import MCPopulation
from slim_gsgp.utils.logger import logger
from slim_gsgp.utils.utils import verbose_reporter


class SLIM_GSGP_MC:
    def __init__(self, pi_init, initializer, selector, inflate_mutator, deflate_mutator, ms, find_elit_func,
                 n_classes, p_inflate=0.3, pop_size=100, seed=0, operator="sum", copy_parent=True,
                 settings_dict=None, parsimony=0.0, **kwargs):
        self.pi_init = pi_init
        self.initializer = initializer
        self.selector = selector
        self.inflate_mutator = inflate_mutator
        self.deflate_mutator = deflate_mutator
        self.ms = ms
        self.find_elit_func = find_elit_func
        self.n_classes = n_classes
        self.p_inflate = p_inflate
        self.p_deflate = 1 - p_inflate
        self.pop_size = pop_size
        self.seed = seed
        self.operator = operator
        self.copy_parent = copy_parent
        self.settings_dict = settings_dict
        self.parsimony = parsimony

        Tree.FUNCTIONS = GP_Tree.FUNCTIONS = pi_init["FUNCTIONS"]
        Tree.TERMINALS = GP_Tree.TERMINALS = pi_init["TERMINALS"]
        Tree.CONSTANTS = GP_Tree.CONSTANTS = pi_init["CONSTANTS"]

    # ------------------------------------------------------------------ helpers
    def _initial_population(self):
        """K independent ramped half-and-half populations, zipped: individual i gets tree i of each."""
        tree_sets = [self.initializer(**self.pi_init) for _ in range(self.n_classes)]
        individuals = []
        for i in range(self.pop_size):
            components = [Tree(tree_sets[k][i], train_semantics=None, test_semantics=None, reconstruct=True)
                          for k in range(self.n_classes)]
            base = MultiBlock(components, [1] * self.n_classes, self.operator)
            individuals.append(MCIndividual([base], operator=self.operator))
        return MCPopulation(individuals)

    def _penalise(self, population):
        """Add the size penalty to the training fitness (recomputed every generation by evaluate)."""
        if self.parsimony > 0:
            for ind in population.population:
                ind.fitness += self.parsimony * ind.nodes_count
            population.fit = [ind.fitness for ind in population.population]

    @staticmethod
    def _copy(parent):
        return MCIndividual(parent.collection, parent.train_semantics, parent.test_semantics, parent.operator)

    def _inflate(self, parent, X_train, X_test):
        return self.inflate_mutator(parent, self.ms(), X_train, max_depth=self.pi_init["init_depth"],
                                    p_c=self.pi_init["p_c"], X_test=X_test)

    def _offspring(self, population, X_train, X_test, max_depth):
        """One offspring, following the original SLIM_GSGP.solve logic."""
        p1 = self.selector(population)
        if random.random() < self.p_deflate:
            if p1.size == 1:
                return self._copy(p1) if self.copy_parent else self._inflate(p1, X_train, X_test)
            return self.deflate_mutator(p1)

        if max_depth is not None and p1.depth == max_depth:
            return self._copy(p1) if self.copy_parent else self.deflate_mutator(p1)
        off = self._inflate(p1, X_train, X_test)
        if max_depth is not None and off.depth > max_depth:
            # p1.size == 1 cannot be deflated: fall back to copying it
            return self._copy(p1) if self.copy_parent or p1.size == 1 else self.deflate_mutator(p1)
        return off

    def _report(self, it, population, timing, log, log_path, run_info, verbose, curr_dataset):
        if log != 0:
            logger(log_path, it, self.elite.fitness, timing, float(population.nodes_count),
                   additional_infos=[self.elite.test_fitness, self.elite.nodes_count, log],
                   run_info=run_info, seed=self.seed)
        if verbose != 0:
            verbose_reporter(curr_dataset, it, self.elite.fitness, self.elite.test_fitness, timing,
                             self.elite.nodes_count)

    # -------------------------------------------------------------------- solve
    def solve(self, X_train, X_test, y_train, y_test, curr_dataset, run_info, n_iter=20, elitism=True, log=0,
              verbose=0, test_elite=False, log_path=None, ffunction=None, max_depth=17, n_elites=1, n_jobs=1,
              **kwargs):
        if test_elite and (X_test is None or y_test is None):
            raise Exception("If test_elite is True you need to provide a test dataset")
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)

        start = time.time()
        population = self._initial_population()
        population.calculate_semantics(X_train)
        population.evaluate(ffunction, y=y_train, n_jobs=n_jobs)
        self._penalise(population)
        self.elites, self.elite = self.find_elit_func(population, n_elites)
        if test_elite:
            population.calculate_semantics(X_test, testing=True)
            self.elite.evaluate(ffunction, y=y_test, testing=True)
        self._report(0, population, time.time() - start, log, log_path, run_info, verbose, curr_dataset)

        # X_test is only propagated to offspring when the elite is tested (as in the original)
        X_test_offs = X_test if test_elite else None
        for it in range(1, n_iter + 1):
            start = time.time()
            offs = list(self.elites) if elitism else []
            while len(offs) < self.pop_size:
                offs.append(self._offspring(population, X_train, X_test_offs, max_depth))
            population = MCPopulation(offs[: self.pop_size])
            population.calculate_semantics(X_train)
            population.evaluate(ffunction, y=y_train, n_jobs=n_jobs)
            self._penalise(population)
            self.population = population
            self.elites, self.elite = self.find_elit_func(population, n_elites)
            if test_elite:
                self.elite.calculate_semantics(X_test, testing=True)
                self.elite.evaluate(ffunction, y=y_test, testing=True)
            self._report(it, population, time.time() - start, log, log_path, run_info, verbose, curr_dataset)
        return self.elite
