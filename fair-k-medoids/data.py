
import numpy as np


def make_fair_kmedoids_demo_data(seed: int = 0):
   
    rng = np.random.default_rng(seed)

    # ---- Group A : majority group, two upper blobs ----
    nA = 200

    blueL = rng.normal(
        loc=(0, 115),
        scale=(15, 12),
        size=(nA, 2)
    )

    blueR = rng.normal(
        loc=(90, 115),
        scale=(15, 12),
        size=(nA, 2)
    )

    # ---- Group B : minority group, two lower blobs ----
    nB = 50

    purpleL = rng.normal(
        loc=(0, 20),
        scale=(12, 10),
        size=(nB, 2)
    )

    purpleR = rng.normal(
        loc=(90, 20),
        scale=(12, 10),
        size=(nB, 2)
    )

    X = np.vstack([blueL, blueR, purpleL, purpleR])

    groups = np.array(
        ['A'] * (nA * 2) + ['B'] * (nB * 2)
    )

    return X, groups


if __name__ == "__main__":
    X, groups = make_fair_kmedoids_demo_data(seed=0)
    print(f"Dataset shape : {X.shape}")
    print(f"Group A count : {(groups == 'A').sum()}")
    print(f"Group B count : {(groups == 'B').sum()}")
    print(f"X range       : [{X[:, 0].min():.1f}, {X[:, 0].max():.1f}]")
    print(f"Y range       : [{X[:, 1].min():.1f}, {X[:, 1].max():.1f}]")
