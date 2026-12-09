
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from real_data import make_titanic_fair_kmeans_data

from standard_kmeans import (
    kmeans_multistart,
    clustering_cost
)

from FairKmeans import (
    fair_lloyd_multistart,
    line_search,
    assign_clusters
)

from fair_pca import (
    standard_pca,
    fair_pca,
    reconstruction_losses
)


# Experiment settings
N_INIT = 50
SEED = 0
N_COMPONENTS = 2
K_VALUES = range(4, 16)


# Evaluate clustering in original feature space
def evaluate_original(
    X, groups, labels, k, fair=False
):

    if fair:

        centers = line_search(
            X, groups, labels, k
        )

    else:

        centers = np.zeros(
            (k, X.shape[1])
        )

        for i in range(k):

            members = X[labels == i]

            if len(members) > 0:

                centers[i] = members.mean(axis=0)

    costA = clustering_cost(
        X, labels, centers,
        mask=(groups == "A")
    )

    costB = clustering_cost(
        X, labels, centers,
        mask=(groups == "B")
    )

    return costA, costB


# Run both clustering algorithms
def run_experiment(
    X_original, X_projected, groups, name
):

    results = []

    for k in K_VALUES:

        # Standard Lloyd
        _, centers, _, _ = kmeans_multistart(
            X_projected,
            k,
            n_init=N_INIT,
            seed=SEED
        )

        labels = assign_clusters(
            X_projected, centers
        )

        lloyd_A, lloyd_B = evaluate_original(
            X_original,
            groups,
            labels,
            k,
            fair=False
        )

        # Fair-Lloyd
        _, _, _, fcenters, flabels, _ = (
            fair_lloyd_multistart(
                X_projected,
                groups,
                k,
                n_init=N_INIT,
                seed=SEED
            )
        )

        fair_A, fair_B = evaluate_original(
            X_original,
            groups,
            flabels,
            k,
            fair=True
        )

        lloyd_worst = max(lloyd_A, lloyd_B)
        fair_worst = max(fair_A, fair_B)

        lloyd_gap = abs(lloyd_A - lloyd_B)
        fair_gap = abs(fair_A - fair_B)

        improvement = (
            100 * (lloyd_worst - fair_worst)
            / lloyd_worst
        )

        results.append({

            "experiment": name,
            "k": k,

            "lloyd_female": lloyd_A,
            "lloyd_male": lloyd_B,

            "fair_female": fair_A,
            "fair_male": fair_B,

            "lloyd_worst_cost": lloyd_worst,
            "fair_worst_cost": fair_worst,

            "lloyd_gap": lloyd_gap,
            "fair_gap": fair_gap,

            "worst_cost_improvement_percent":
                improvement
        })

        print(
            f"{name:15s} | k={k:2d} | "
            f"Lloyd F={lloyd_A:.4f} "
            f"M={lloyd_B:.4f} | "
            f"Fair F={fair_A:.4f} "
            f"M={fair_B:.4f} | "
            f"Gap={fair_gap:.4f}",
            flush=True
        )

    return pd.DataFrame(results)


# Plot results in the original paper's style
def plot_results(ax, df, title):

    k = df["k"]

    ax.plot(
        k,
        df["lloyd_female"],
        color="#a52a70",
        linewidth=2,
        label="Lloyd (Female)"
    )

    ax.plot(
        k,
        df["fair_female"],
        color="#398568",
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="Fair-Lloyd (Female)"
    )

    ax.plot(
        k,
        df["fair_male"],
        color="#d8ad38",
        marker="o",
        markerfacecolor="none",
        markersize=4,
        linewidth=1.5,
        label="Fair-Lloyd (Male)"
    )

    ax.plot(
        k,
        df["lloyd_male"],
        color="navy",
        linewidth=2,
        label="Lloyd (Male)"
    )

    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )

    ax.set_xlabel("k")
    ax.set_ylabel("Average cost")

    ax.set_xticks(range(4, 16, 2))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():

    # Load Titanic dataset
    X, groups, features = (
        make_titanic_fair_kmeans_data()
    )

    print("Titanic dataset")
    print("Original shape:", X.shape)
    print("Features:", features)
    print("Female:", np.sum(groups == "A"))
    print("Male:", np.sum(groups == "B"))

    # Standard PCA
    X_pca, V_pca = standard_pca(
        X, N_COMPONENTS
    )

    # Fair-PCA
    X_fair_pca, V_fair = fair_pca(
        X, groups, N_COMPONENTS
    )

    print("PCA shape:", X_pca.shape)
    print("Fair-PCA shape:", X_fair_pca.shape)

    # Reconstruction loss evaluation
    pca_losses = reconstruction_losses(
        X, groups, V_pca
    )

    fair_pca_losses = reconstruction_losses(
        X, groups, V_fair
    )

    print("\nPCA losses:", pca_losses)
    print("Fair-PCA losses:", fair_pca_losses)

    reconstruction_df = pd.DataFrame([

        {
            "method": "PCA",
            "female_loss": pca_losses["A"],
            "male_loss": pca_losses["B"],
            "worst_loss": max(pca_losses.values())
        },

        {
            "method": "Fair-PCA",
            "female_loss": fair_pca_losses["A"],
            "male_loss": fair_pca_losses["B"],
            "worst_loss": max(
                fair_pca_losses.values()
            )
        }
    ])

    reconstruction_df.to_csv(
        "titanic_pca_reconstruction.csv",
        index=False
    )

    # Experiment 1
    print("\nRunning Without PCA...")

    df_none = run_experiment(
        X, X, groups, "Without PCA"
    )

    # Experiment 2
    print("\nRunning With PCA...")

    df_pca = run_experiment(
        X, X_pca, groups, "With PCA"
    )

    # Experiment 3
    print("\nRunning With Fair-PCA...")

    df_fair = run_experiment(
        X, X_fair_pca, groups, "With Fair-PCA"
    )

    # Save numerical results
    combined = pd.concat(
        [df_none, df_pca, df_fair],
        ignore_index=True
    )

    combined.to_csv(
        "titanic_pca_results.csv",
        index=False
    )

    experiments = [

        (
            df_none,
            "Without PCA",
            "titanic_without_pca.png"
        ),

        (
            df_pca,
            "With PCA",
            "titanic_with_pca.png"
        ),

        (
            df_fair,
            "With Fair-PCA",
            "titanic_with_fair_pca.png"
        )
    ]

    # Common y-axis range
    cost_columns = [
        "lloyd_female",
        "lloyd_male",
        "fair_female",
        "fair_male"
    ]

    ymin = combined[cost_columns].min().min()
    ymax = combined[cost_columns].max().max()

    padding = 0.05 * (ymax - ymin)

    # Save individual graphs
    for df, title, filename in experiments:

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        plot_results(ax, df, title)

        ax.set_ylim(
            ymin - padding,
            ymax + padding
        )

        ax.legend(fontsize=8)

        fig.tight_layout()

        fig.savefig(
            filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    # Combined three-panel graph
    fig, axes = plt.subplots(
        3, 1,
        figsize=(6, 10),
        sharey=True
    )

    fig.suptitle(
        "Titanic Dataset",
        fontsize=16,
        fontweight="bold"
    )

    for ax, (df, title, _) in zip(
        axes, experiments
    ):

        plot_results(ax, df, title)

        ax.set_ylim(
            ymin - padding,
            ymax + padding
        )

    axes[0].legend(fontsize=8)

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    fig.savefig(
        "titanic_pca_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    # Final numerical summary
    print("\nEXPERIMENT SUMMARY")

    for df, title, _ in experiments:

        print("\n", title)

        print(
            "Mean Lloyd gap:",
            df["lloyd_gap"].mean()
        )

        print(
            "Mean Fair-Lloyd gap:",
            df["fair_gap"].mean()
        )

        print(
            "Average worst-group improvement (%):",
            df["worst_cost_improvement_percent"].mean()
        )

    print("\nAll graphs and CSV files saved.")

    plt.show()


if __name__ == "__main__":

    main()
