"""Per-articulator spline features for the one-layer KAN fits (fit_tilt_spline.py, fit_shift_spline.py):
each articulator value a_k becomes [a_k, the curved terms of a natural cubic spline in a_k] (ESL 5.4-5.5;
straight beyond the end knots), knots at quantiles of a_k over the fitting trials, each curved term scaled to
a_k's spread so one ridge suits all. A model linear in these is sum_k phi_k(a_k) with phi_k a spline."""
import numpy as np


def ns_terms(a, xi):
    """the natural cubic spline's curved terms: K knots -> K - 2 columns"""
    if len(xi) <= 2:
        return np.zeros((len(a), 0))
    d = lambda k: (np.maximum(a - xi[k], 0) ** 3 - np.maximum(a - xi[-1], 0) ** 3) / (xi[-1] - xi[k])
    last = d(len(xi) - 2)
    return np.stack([d(k) - last for k in range(len(xi) - 2)], 1)


def make_basis(A_train, qs):
    """per articulator (columns of A_train): knots (its distinct quantiles qs; None = straight only) and scales"""
    spec = []
    for c in range(A_train.shape[1]):
        a = A_train[:, c]
        if qs is None:
            spec.append((np.zeros(0), np.zeros(0)))
            continue
        q = np.quantile(a, qs)
        tol = 1e-3 * max(q[-1] - q[0], 1e-9)
        xi = [q[0]]
        for v in q[1:]:
            if v - xi[-1] > tol:
                xi.append(v)
        xi = np.array(xi)
        T = ns_terms(a, xi)
        spec.append((xi, a.std() / np.maximum(T.std(0), 1e-12)))
    return spec


def features(A, spec):
    """[T, K] articulator values -> [T, F]: each a_k, then its scaled curved terms"""
    cols = []
    for c, (xi, sc) in enumerate(spec):
        cols.append(A[:, c:c + 1])
        if len(xi) > 2:
            cols.append(ns_terms(A[:, c], xi) * sc)
    return np.concatenate(cols, 1)


def straight_columns(spec):
    """indices of the a_k columns in features(): the linear model's subset"""
    out, at = [], 0
    for xi, _ in spec:
        out.append(at)
        at += 1 + max(0, len(xi) - 2)
    return np.array(out)


def phi(a, c, coef, spec):
    """articulator c's fitted curve at values a: coef [F, ...] from a model linear in features()"""
    at = straight_columns(spec)[c]
    xi, sc = spec[c]
    f = np.concatenate([a[:, None], ns_terms(a, xi) * sc], 1) if len(xi) > 2 else a[:, None]
    return f @ coef[at:at + f.shape[1]]
