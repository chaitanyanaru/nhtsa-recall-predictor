"""
ML Model Implementations — pure NumPy
NHTSA Recall Predictor  |  Chaitanya Naru  |  MIT License
=======================================
Implements three classifiers from scratch so you understand every operation.

1. LogisticRegression  — gradient descent with L2 regularisation
2. DecisionTreeClassifier — CART with Gini impurity
3. RandomForestClassifier — bagging ensemble of DecisionTrees

LEARNING POINTS embedded in comments throughout.
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
#  Utilities
# ─────────────────────────────────────────────────────────────────────────────

def sigmoid(z):
    """
    σ(z) = 1 / (1 + e^(-z))  — squashes any real number to (0, 1).

    Uses the log-sum-exp stable formulation to avoid float64 overflow:
      z >= 0 → standard form   1 / (1 + exp(-z))
      z <  0 → equivalent form exp(z) / (1 + exp(z))
    Both branches are safe: exp is never called with a large positive arg.
    """
    return np.where(z >= 0,
                    1.0 / (1.0 + np.exp(-z)),
                    np.exp(z) / (1.0 + np.exp(z)))


def gini_impurity(y):
    """
    Gini impurity = 1 - Σ p_k²
    Measures how 'mixed' a node is. Pure node → 0.  50/50 split → 0.5.
    """
    if len(y) == 0:
        return 0.0
    p1 = np.mean(y)
    return 1.0 - p1**2 - (1.0 - p1)**2


def _stratified_indices(y, test_size, val_size, rng):
    """
    Split indices while preserving class proportions in every partition.
    Operates on pos/neg indices separately, then shuffles and merges.

    Split order: train (front) | val (middle) | test (end).
    An assertion guards against degenerate classes too small to split.
    """
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    splits = []
    for cls_idx in [pos_idx, neg_idx]:
        cls_idx = rng.permutation(cls_idx)
        n       = len(cls_idx)
        n_val   = max(1, int(n * val_size))
        n_test  = max(1, int(n * test_size))
        if n_val + n_test >= n:
            raise ValueError(
                f"Class has only {n} samples — too few for "
                f"val_size={val_size} + test_size={test_size}."
            )
        splits.append((
            cls_idx[:n - n_val - n_test],          # train
            cls_idx[n - n_val - n_test:n - n_test], # val
            cls_idx[n - n_test:],                   # test
        ))

    train_idx = rng.permutation(np.concatenate([splits[0][0], splits[1][0]]))
    val_idx   = rng.permutation(np.concatenate([splits[0][1], splits[1][1]]))
    test_idx  = rng.permutation(np.concatenate([splits[0][2], splits[1][2]]))
    return train_idx.astype(int), val_idx.astype(int), test_idx.astype(int)


def train_test_split(X, y, test_size=0.20, val_size=0.10, seed=42):
    """
    True stratified split — class distribution is preserved in every partition.

    Returns X/y arrays for train/val/test AND the row indices used, so callers
    can apply the same split to auxiliary arrays (e.g. raw texts for TF-IDF).
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = _stratified_indices(y, test_size, val_size, rng)
    return (X[train_idx], X[val_idx], X[test_idx],
            y[train_idx], y[val_idx], y[test_idx],
            train_idx, val_idx, test_idx)


def standardise(X_train, X_val, X_test):
    """
    Z-score normalisation: x' = (x - μ) / σ
    Fit on train only; apply same transform to val/test to prevent leakage.
    """
    mu    = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma[sigma == 0] = 1.0   # avoid divide-by-zero for constant features
    return ((X_train - mu) / sigma,
            (X_val   - mu) / sigma,
            (X_test  - mu) / sigma,
            mu, sigma)


# ─────────────────────────────────────────────────────────────────────────────
#  1. Logistic Regression
# ─────────────────────────────────────────────────────────────────────────────

class LogisticRegression:
    """
    Binary logistic regression trained with full-batch gradient descent.

    At each iteration the entire training set is used to compute the gradient
    (full-batch, not mini-batch). This is appropriate for the dataset size
    here (~6K groups) and matches the description in the paper.

    Loss = -1/N Σ [y·log(ŷ) + (1-y)·log(1-ŷ)] + λ/2 · ‖w‖²
           ↑ cross-entropy                          ↑ L2 regularisation

    Gradient w.r.t. w:  (1/N) Xᵀ(ŷ - y) + λ·w
    Gradient w.r.t. b:  (1/N) Σ(ŷ - y)
    """

    def __init__(self, lr=0.05, max_iter=1000, lam=0.01, tol=1e-4):
        self.lr       = lr
        self.max_iter = max_iter
        self.lam      = lam     # L2 penalty strength
        self.tol      = tol
        self.w        = None
        self.b        = 0.0
        self.loss_history = []

    def fit(self, X, y):
        n, p = X.shape
        self.w = np.zeros(p, dtype=np.float64)
        self.b = 0.0

        for i in range(self.max_iter):
            z   = X @ self.w + self.b          # linear combination
            y_hat = sigmoid(z)                  # predicted probabilities

            # cross-entropy + L2 loss
            eps  = 1e-9
            loss = -np.mean(y * np.log(y_hat + eps) +
                            (1 - y) * np.log(1 - y_hat + eps))
            loss += (self.lam / 2) * np.dot(self.w, self.w)
            self.loss_history.append(loss)

            # gradients
            err  = y_hat - y
            dw   = (X.T @ err) / n + self.lam * self.w
            db   = np.mean(err)

            # parameter update (gradient descent step)
            self.w -= self.lr * dw
            self.b -= self.lr * db

            if i > 10 and abs(self.loss_history[-2] - loss) < self.tol:
                print(f"    LogReg converged at iteration {i}")
                break

        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
#  2. Decision Tree (CART)
# ─────────────────────────────────────────────────────────────────────────────

class _Node:
    __slots__ = ["feature", "threshold", "left", "right", "value", "proba"]

    def __init__(self):
        self.feature   = None
        self.threshold = None
        self.left      = None
        self.right     = None
        self.value     = None   # majority class (leaf)
        self.proba     = None   # P(y=1) at leaf


class DecisionTreeClassifier:
    """
    Binary CART (Classification and Regression Tree).

    At each node, search all features and thresholds for the split that
    minimises weighted Gini impurity:
        Gini_split = (n_L/n)·Gini(L) + (n_R/n)·Gini(R)

    Stop when:
      • max_depth reached, or
      • node has fewer than min_samples samples, or
      • node is already pure (Gini = 0)
    """

    def __init__(self, max_depth=5, min_samples=10, rng=None, seed=None):
        self.max_depth   = max_depth
        self.min_samples = min_samples
        # Accept a pre-created Generator (from RF parent) or create a fresh one.
        # Never mutate the global np.random state.
        if rng is not None:
            self._rng = rng
        else:
            self._rng = np.random.default_rng(seed)
        self.root        = None
        self.feature_importances_ = None

    def fit(self, X, y):
        self._n_features = X.shape[1]
        self._importance  = np.zeros(self._n_features)
        self.root = self._build(X, y, depth=0)
        total = self._importance.sum()
        self.feature_importances_ = (self._importance / total
                                     if total > 0 else self._importance)
        return self

    def _build(self, X, y, depth):
        node = _Node()
        node.proba = float(np.mean(y)) if len(y) > 0 else 0.0
        node.value = int(node.proba >= 0.5)

        # stopping criteria
        if (depth >= self.max_depth or
                len(y) < self.min_samples or
                gini_impurity(y) < 1e-6):
            return node

        best_feat, best_thr, best_gain = self._best_split(X, y)
        if best_gain <= 0:
            return node

        # record importance gain (weighted impurity decrease)
        self._importance[best_feat] += best_gain * len(y)

        mask = X[:, best_feat] <= best_thr
        node.feature   = best_feat
        node.threshold = best_thr
        node.left  = self._build(X[mask],  y[mask],  depth + 1)
        node.right = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def _best_split(self, X, y):
        n, p = X.shape
        best_gain = 0.0
        best_feat = 0
        best_thr  = 0.0
        parent_gini = gini_impurity(y)

        # sample random subset of features (sqrt heuristic, used in RF too)
        n_try = max(1, int(np.sqrt(p)))
        feats = self._rng.choice(p, size=n_try, replace=False)

        for feat in feats:
            vals = X[:, feat]
            thresholds = np.unique(vals)
            if len(thresholds) > 20:
                thresholds = np.percentile(vals, np.linspace(5, 95, 20))

            for thr in thresholds:
                mask = vals <= thr
                if mask.sum() < self.min_samples or (~mask).sum() < self.min_samples:
                    continue
                g = (mask.sum() / n * gini_impurity(y[mask]) +
                     (~mask).sum() / n * gini_impurity(y[~mask]))
                gain = parent_gini - g
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thr  = thr

        return best_feat, best_thr, best_gain

    def _predict_row(self, x):
        node = self.root
        while node.feature is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.proba, node.value

    def predict_proba(self, X):
        # Row-by-row tree traversal: O(n · depth) in Python.
        # Correct and sufficient for n=8,421 groups; for larger datasets
        # vectorised inference (flat node arrays) would be needed.
        return np.array([self._predict_row(x)[0] for x in X])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
#  3. Random Forest
# ─────────────────────────────────────────────────────────────────────────────

class RandomForestClassifier:
    """
    Bagging ensemble of DecisionTrees.

    Each tree is trained on a bootstrap sample (sample with replacement)
    of the training data, and at each split only sqrt(p) features are
    considered. Averaging the predictions reduces variance without
    increasing bias — this is the core idea of ensemble learning.
    """

    def __init__(self, n_trees=50, max_depth=5, min_samples=10, seed=42):
        self.n_trees     = n_trees
        self.max_depth   = max_depth
        self.min_samples = min_samples
        self.seed        = seed
        self.trees_      = []
        self.feature_importances_ = None

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n   = len(y)
        importances = []

        for t in range(self.n_trees):
            # bootstrap sample
            idx  = rng.integers(0, n, size=n)
            Xb, yb = X[idx], y[idx]

            # Derive a child Generator for this tree — no global state mutation
            tree_rng = np.random.default_rng(int(rng.integers(0, 2**31)))
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples=self.min_samples,
                rng=tree_rng,
            )
            tree.fit(Xb, yb)
            self.trees_.append(tree)
            importances.append(tree.feature_importances_)

            if (t + 1) % 10 == 0:
                print(f"    RF: trained {t+1}/{self.n_trees} trees")

        self.feature_importances_ = np.mean(importances, axis=0)
        return self

    def predict_proba(self, X):
        """Soft vote: average predicted probabilities across all trees."""
        return np.mean([t.predict_proba(X) for t in self.trees_], axis=0)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
#  Dummy baseline: always predicts the majority class
# ─────────────────────────────────────────────────────────────────────────────

class MajorityClassBaseline:
    def fit(self, X, y):
        self.majority_ = int(np.mean(y) >= 0.5)
        self.rate_     = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.full(len(X), self.rate_)

    def predict(self, X, threshold=0.5):
        return np.full(len(X), self.majority_, dtype=int)
