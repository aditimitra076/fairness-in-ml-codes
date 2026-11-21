
import time
import numpy as np



#Distance helpers

def _euclidean_distance_matrix(X: np.ndarray) -> np.ndarray:
    
    # Vectorised via broadcasting: avoids an explicit Python loop.
    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]   # (n, n, 2)
    D = np.sqrt((diff ** 2).sum(axis=2))                 # (n, n)
    return D



#Core PAM steps

def initialize_medoids(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    
    return rng.choice(n, size=k, replace=False)


def assign_clusters(D: np.ndarray, medoid_indices: np.ndarray) -> np.ndarray:
    
    # Distances from every point to each medoid: shape (n, k)
    dist_to_medoids = D[:, medoid_indices]
    labels = np.argmin(dist_to_medoids, axis=1)
    return labels


def calculate_total_cost(
    D: np.ndarray,
    medoid_indices: np.ndarray,
    labels: np.ndarray,
) -> float:
    n = D.shape[0]
    assigned_medoids = medoid_indices[labels]          # shape (n,)
    costs = D[np.arange(n), assigned_medoids]          # shape (n,)
    return float(costs.sum())


def find_best_swap(
    D: np.ndarray,
    medoid_indices: np.ndarray,
) -> tuple:
    n = D.shape[0]
    k = len(medoid_indices)
    medoid_set = set(medoid_indices.tolist())
    non_medoids = np.array([i for i in range(n) if i not in medoid_set])

    # Baseline cost with current medoids
    labels_curr = assign_clusters(D, medoid_indices)
    best_cost = calculate_total_cost(D, medoid_indices, labels_curr)
    best_medoid_indices = medoid_indices.copy()
    improved = False

    for j in range(k):
        for c in non_medoids:
            candidate = medoid_indices.copy()
            candidate[j] = c
            labels_cand = assign_clusters(D, candidate)
            cost_cand = calculate_total_cost(D, candidate, labels_cand)
            if cost_cand < best_cost - 1e-10:
                best_cost = cost_cand
                best_medoid_indices = candidate.copy()
                improved = True

    return best_cost, best_medoid_indices, improved


def run_normal_pam(
    X: np.ndarray,
    k: int = 2,
    n_init: int = 10,
    max_iter: int = 100,
    seed: int = 42,
) -> dict:
    n = X.shape[0]
    D = _euclidean_distance_matrix(X)
    rng = np.random.default_rng(seed)

    best_overall_cost = np.inf
    best_overall_result = None

    for init_idx in range(n_init):
        t0 = time.time()
        medoid_indices = initialize_medoids(n, k, rng)
        n_swaps = 0

        for _ in range(max_iter):
            _, new_medoids, improved = find_best_swap(D, medoid_indices)
            if not improved:
                break
            medoid_indices = new_medoids
            n_swaps += 1

        labels = assign_clusters(D, medoid_indices)
        total_cost = calculate_total_cost(D, medoid_indices, labels)
        runtime = time.time() - t0

        if total_cost < best_overall_cost:
            best_overall_cost = total_cost
            best_overall_result = {
                'medoid_indices': medoid_indices.copy(),
                'medoid_coords':  X[medoid_indices].copy(),
                'labels':         labels.copy(),
                'total_cost':     total_cost,
                'n_swaps':        n_swaps,
                'runtime_s':      runtime,
            }

    return best_overall_result
