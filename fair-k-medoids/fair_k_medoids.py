

import time
import numpy as np

# Reuse distance/assignment helpers from normal PAM
from normal_k_medoids import (
    _euclidean_distance_matrix,
    initialize_medoids,
    assign_clusters,
)


# Fair-objective helpers


def calculate_group_costs(
    D: np.ndarray, # dist matrix pf all data points
    medoid_indices: np.ndarray, #indices of the selected medoids
    labels: np.ndarray, # cluster assignmenet of every data point
    groups: np.ndarray, # group membership of every data point
) -> tuple:
   
    n = D.shape[0] # nXn distance matrix
    assigned_medoids = medoid_indices[labels]   
    #tells us which cluster each point belongs to         # shape (n,)
    point_costs = D[np.arange(n), assigned_medoids]     
    # shape (n,) #retrieves dist bw every data point and its assigned medoid

#sepearating the group
    mask_A = (groups == 'A')
    mask_B = (groups == 'B')

#avg costs
    cost_A = float(point_costs[mask_A].mean()) if mask_A.any() else 0.0
    cost_B = float(point_costs[mask_B].mean()) if mask_B.any() else 0.0

    return cost_A, cost_B

#fair pam objective
def calculate_fair_objective(
    D: np.ndarray,
    medoid_indices: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
) -> float:
    
    cost_A, cost_B = calculate_group_costs(D, medoid_indices, labels, groups)
    return max(cost_A, cost_B) #taking max


def find_best_fair_swap(
    D: np.ndarray,
    medoid_indices: np.ndarray,
    groups: np.ndarray,
) -> tuple:
   
    n = D.shape[0]
    k = len(medoid_indices)
    medoid_set = set(medoid_indices.tolist()) 
    #store current medoid in a set
    non_medoids = np.array([i for i in range(n) if i not in medoid_set]) 
    #identifying non medoid points

    # Baseline fair objective
    labels_curr = assign_clusters(D, medoid_indices)
    best_fair_obj = calculate_fair_objective(D, medoid_indices, labels_curr, groups) 
    #fairness objective of current clustering
    best_medoid_indices = medoid_indices.copy()
    improved = False

#start trying medoid replacements
    for j in range(k):
        for c in non_medoids:
            candidate = medoid_indices.copy()
            candidate[j] = c
            labels_cand = assign_clusters(D, candidate)
            fair_obj = calculate_fair_objective(D, candidate, labels_cand, groups)
            if fair_obj < best_fair_obj - 1e-10:
                best_fair_obj = fair_obj
                best_medoid_indices = candidate.copy()
                improved = True

    return best_fair_obj, best_medoid_indices, improved


def run_fair_pam(
    X: np.ndarray,
    groups: np.ndarray,
    k: int = 2,
    n_init: int = 10,
    max_iter: int = 100,
    seed: int = 42,
) -> dict:
    
    n = X.shape[0]
    D = _euclidean_distance_matrix(X)
    # Use the SAME seed as normal PAM so both algorithms get identical init candidates
    rng = np.random.default_rng(seed)

    best_overall_fair = np.inf
    best_overall_result = None

    for init_idx in range(n_init):
        t0 = time.time()
        medoid_indices = initialize_medoids(n, k, rng)
        n_swaps = 0

        for _ in range(max_iter):
            _, new_medoids, improved = find_best_fair_swap(D, medoid_indices, groups)
            if not improved:
                break
            medoid_indices = new_medoids
            n_swaps += 1

        labels = assign_clusters(D, medoid_indices)
        cost_A, cost_B = calculate_group_costs(D, medoid_indices, labels, groups)
        fair_obj = max(cost_A, cost_B)

        # Total cost (reported for comparison, NOT used for swap selection)
        from normal_k_medoids import calculate_total_cost
        total_cost = calculate_total_cost(D, medoid_indices, labels)

        runtime = time.time() - t0

        if fair_obj < best_overall_fair:
            best_overall_fair = fair_obj
            best_overall_result = {
                'medoid_indices': medoid_indices.copy(),
                'medoid_coords':  X[medoid_indices].copy(),
                'labels':         labels.copy(),
                'total_cost':     total_cost,
                'cost_A':         cost_A,
                'cost_B':         cost_B,
                'fair_obj':       fair_obj,
                'n_swaps':        n_swaps,
                'runtime_s':      runtime,
            }

    return best_overall_result
