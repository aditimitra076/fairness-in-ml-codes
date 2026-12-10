import numpy as np


def make_fair_kmeans_demo_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    nA = 200
    blueL = rng.normal(loc=(0, 115), scale=(15, 12), size=(nA, 2))
    blueR = rng.normal(loc=(90, 115), scale=(15, 12), size=(nA, 2))
    nB = 50
    purpleL = rng.normal(loc=(0, 20), scale=(12, 10), size=(nB, 2))
    purpleR = rng.normal(loc=(90, 20), scale=(12, 10), size=(nB, 2))
    X = np.vstack([blueL, blueR, purpleL, purpleR])
    groups = np.array(['A'] * (nA * 2) + ['B'] * (nB * 2))
    return X, groups


if __name__ == "__main__":
    X, groups = make_fair_kmeans_demo_data()
    print("Total points:", len(X))
    print("Group A (blue):", (groups == 'A').sum())
    print("Group B (purple):", (groups == 'B').sum())