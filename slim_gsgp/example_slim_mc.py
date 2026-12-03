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
"""Example: multiclass SLIM-GSGP on the Iris dataset (K = 3)."""
import torch
from sklearn.datasets import load_iris
from sklearn.metrics import f1_score
from slim_gsgp.main_slim_mc import slim_mc
from slim_gsgp.utils.utils import train_test_split

iris = load_iris()
X = torch.tensor(iris.data, dtype=torch.float32)
y = torch.tensor(iris.target)

X_train, X_test, y_train, y_test = train_test_split(X, y, p_test=0.3, seed=0)

elite = slim_mc(X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, dataset_name="iris",
                slim_version="SLIM+SIG2", mask_mode="bernoulli", p_mask=0.5,
                pop_size=100, n_iter=100, fitness_function="cross_entropy", verbose=1)

pred = elite.predict(X_test)
print("test macro-F1:", f1_score(y_test, pred, average="macro"))
print("nodes per class:", elite.nodes_per_class, "| total:", elite.nodes_count)
elite.print_tree_representation(feature_names=iris.feature_names, class_names=list(iris.target_names))
