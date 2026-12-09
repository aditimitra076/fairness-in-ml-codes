
import numpy as np
from sklearn.decomposition import PCA


# Standard PCA
def standard_pca(X, d=2):

    model = PCA(n_components=d)
    model.fit(X)

    V = model.components_.T

    return X @ V, V


# Top d eigenvectors
def top_eigenvectors(M, d):

    M = (M + M.T) / 2

    values, vectors = np.linalg.eigh(M)

    indices = np.argsort(values)[::-1][:d]

    return vectors[:, indices]


# Optimal group-specific approximation
def opt_approx(M, d):

    V = top_eigenvectors(M.T @ M, d)

    P = V @ V.T

    return M @ P


# Multiplicative weights algorithm
# Adapted from the original MATLAB mw.m
def multiplicative_weights(A, B, d, eta, T=10):

    nA = len(A)
    nB = len(B)

    n_features = A.shape[1]

    covA = A.T @ A
    covB = B.T @ B

    Ahat = opt_approx(A, d)
    Bhat = opt_approx(B, d)

    alpha = np.linalg.norm(Ahat, "fro") ** 2
    beta = np.linalg.norm(Bhat, "fro") ** 2

    weights = np.array([0.5, 0.5])

    P_sum = np.zeros(
        (n_features, n_features)
    )

    def group_losses(P):

        z1 = (
            alpha - np.sum(covA * P)
        ) / nA

        z2 = (
            beta - np.sum(covB * P)
        ) / nB

        return np.array([z1, z2])

    for t in range(T):

        # Weighted covariance oracle
        weighted_cov = (
            weights[0] * covA / nA
            + weights[1] * covB / nB
        )

        V = top_eigenvectors(weighted_cov, d)

        P_temp = V @ V.T

        losses = group_losses(P_temp)

        # Numerically stable weight update
        log_weights = (
            np.log(np.maximum(weights, 1e-300))
            + eta * losses
        )

        log_weights -= log_weights.max()

        weights = np.exp(log_weights)
        weights /= weights.sum()

        P_sum += P_temp

    P_average = P_sum / T

    z_average = max(group_losses(P_average))
    z_last = max(group_losses(P_temp))

    # Original authors' selection procedure
    if z_average < z_last:

        P_smart = P_average

    else:

        P_smart = P_temp

    return P_smart


# Fair-PCA
def fair_pca(X, groups, d=2):

    A = X[groups == "A"].copy()
    B = X[groups == "B"].copy()

    # Center demographic groups separately
    A -= A.mean(axis=0)
    B -= B.mean(axis=0)

    eta = 35 / d
    T = 10

    P_smart = multiplicative_weights(
        A, B, d, eta, T
    )

    V = top_eigenvectors(P_smart, d)

    X_fair = X @ V

    return X_fair, V


# Excess reconstruction loss
def reconstruction_losses(X, groups, V):

    d = V.shape[1]

    P = V @ V.T

    results = {}

    for g in ["A", "B"]:

        M = X[groups == g].copy()

        M -= M.mean(axis=0)

        Mhat = opt_approx(M, d)

        actual_error = (
            np.linalg.norm(
                M - M @ P, "fro"
            ) ** 2
        )

        optimal_error = (
            np.linalg.norm(
                M - Mhat, "fro"
            ) ** 2
        )

        results[g] = (
            actual_error - optimal_error
        ) / len(M)

    return results
