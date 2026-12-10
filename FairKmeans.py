import numpy as np
from Data import make_fair_kmeans_demo_data


# Algorithm 2: Line Search
def line_search(X, groups, labels, k, T=60, eps=1e-12):
    #identify the demographic groups
    d = X.shape[1]
    maskA = groups == "A"
    maskB = groups == "B"
    nA = maskA.sum()
    nB = maskB.sum() #Here |A|=400 and |B|=100


    #initialize the mathematical parameters
    muA = np.zeros((k, d)) #MA
    muB = np.zeros((k, d)) #MB
    alpha = np.zeros(k)
    beta = np.zeros(k)
    l = np.zeros(k)
    base_A = 0.0
    base_B = 0.0
    #all these parameters are calculated once for the current partition,
    #before starting the gamma search


    #seperate the demographic groups inside each cluster
    for i in range(k):
        Ai = X[maskA & (labels == i)] #Ai = AnUi
        Bi = X[maskB & (labels == i)] #Bi = BnUi

        #calculate alpha and beta
        alpha[i] = len(Ai) / nA
        beta[i] = len(Bi) / nB

        #calculate the group specific means
        if len(Ai) > 0:
            muA[i] = Ai.mean(axis=0)
            base_A += np.sum((Ai - muA[i]) ** 2) / nA #calculate fixed internal cost
        if len(Bi) > 0:
            muB[i] = Bi.mean(axis=0)
            base_B += np.sum((Bi - muB[i]) ** 2) / nB #calculate fixed internal cost
            #internal segment length
        if len(Ai) > 0 and len(Bi) > 0:
            l[i] = np.linalg.norm(muA[i] - muB[i]) #li = miuA - miuB
#### THE TWO COST FUNCTION ####
    def f_A(x):
        return base_A + np.sum(alpha * x ** 2)

    def f_B(x):
        return base_B + np.sum(beta * (l - x) ** 2)
#### IMPLEMENT THE CANDIDATE POSITION FORMULA (xi) (lemma 2) ####
    def x_of_gamma(gamma):
        denominator = gamma * alpha + (1 - gamma) * beta
        numerator = (1 - gamma) * beta * l
        x = np.divide(numerator, denominator, out=np.zeros_like(l),
                      where=denominator > 0)
        return np.clip(x, 0, l)

#deference bw group costs fA-fB
    def gap(gamma):
        x = x_of_gamma(gamma)
        return f_A(x) - f_B(x)

    # Boundary handling
    if gap(0.0) <= 0:
        gamma = 0.0
    elif gap(1.0) >= 0:
        gamma = 1.0
    else:
        #actual gamma search
        gamma = 0.5
        for t in range(1, T + 1):
            difference = gap(gamma)
            if abs(difference) < eps or t == T:
                break
            step = 2.0 ** (-(t + 1))
            if difference > 0:
                gamma += 1/step
            else:
                gamma -= 1/step

#recover the actual fair centers (ci)
    x = x_of_gamma(gamma)
    centers = np.zeros((k, d))
    for i in range(k):
        if l[i] > eps:
            centers[i] = muA[i] + (x[i] / l[i]) * (muB[i] - muA[i]) #equivalent expression of the one given in paper work
        elif alpha[i] > 0:
            centers[i] = muA[i]
        elif beta[i] > 0:
            centers[i] = muB[i]
    return centers


def assign_clusters(X, centers):
    distances = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return np.argmin(distances, axis=1)


# Algorithm 1: Fair-Lloyd
def fair_lloyd(X, groups, k, init_centers, max_iter=100, tol=1e-8, ls_iters=60):
    centers = np.array(init_centers, dtype=float).copy()
    labels = None
    #assign points to their nearest centres
    for it in range(1, max_iter + 1):
        new_labels = assign_clusters(X, centers)
        #check whether the partition has changed
        #if cluster assignments are identical to those of the previous
        #the algorithm stops
        if labels is not None:
            if np.array_equal(new_labels, labels):
                break
        labels = new_labels
        #call algorithm 2 ->line search
        new_centers = line_search(X, groups, labels, k, T=ls_iters)
        for i in range(k):
            if not np.any(labels == i):
                new_centers[i] = centers[i]

        ## CHECK CONVERGENCE ##
        shift = np.linalg.norm(new_centers - centers)
        centers = new_centers
        if shift < tol:
            break
#if the centers have efficiently stopped moving, Fair-Lloyd terminates.
#Otherwise , we return to the nearest-center assignment step and repeat the entire process.
    
    
    labels = assign_clusters(X, centers) #ensure the lables correspond to the final centers.
    return centers, labels, it


def clustering_cost(X, labels, centers, mask=None):
    if mask is not None:
        X = X[mask]
        labels = labels[mask]
    if len(X) == 0:
        return 0.0
    distances = np.sum((X - centers[labels]) ** 2, axis=1)
    return distances.mean()


def fair_lloyd_multistart(X, groups, k, n_init=50, seed=0, max_iter=100, ls_iters=60):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        init = X[rng.choice(len(X), size=k, replace=False)]
        centers, labels, n_iter = fair_lloyd(X, groups, k, init,
                                             max_iter=max_iter, ls_iters=ls_iters)
        costA = clustering_cost(X, labels, centers, mask=(groups == "A"))
        costB = clustering_cost(X, labels, centers, mask=(groups == "B"))
        #evaluate theh fair objective and select the best initialisation
        phi = max(costA, costB) #socially fair k means objective 

        #select the best initialisation
        if best is None or phi < best[0]:
            best = (phi, costA, costB, centers.copy(), labels.copy(), n_iter)
    return best


def run_fair_lloyd_demo(seed=0, k=2, plot=True, save_path=None, n_init=30):
    X, groups = make_fair_kmeans_demo_data(seed=seed)
    phi, costA, costB, centers, labels, n_iter = fair_lloyd_multistart(
        X, groups, k, n_init=n_init, seed=seed)
    overall = clustering_cost(X, labels, centers)
    print("Fair-Lloyd results")
    print("Centers:\n", centers)
    print("Iterations:", n_iter)
    print("Group A cost:", costA)
    print("Group B cost:", costB)
    print("Overall cost:", overall)
    print("Worst-group cost:", phi)
    print("Group cost gap:", abs(costA - costB))
    if plot:
        from standard_kmeans import plot_result
        plot_result(X, groups, labels, centers, title="Fair k-means", save_path=save_path)
    return centers, labels, X, groups


if __name__ == "__main__":
    run_fair_lloyd_demo(save_path="fair_kmeans_result.png")
