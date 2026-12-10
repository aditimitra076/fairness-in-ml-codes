
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from titanic_pca_experiment import plot_results


def main():

    results_file = Path("titanic_pca_results.csv")

    if not results_file.exists():

        print("Run titanic_pca_experiment.py first.")
        return

    # Load the exact same experimental results
    results = pd.read_csv(results_file)

    baseline = results[
        results["experiment"] == "Without PCA"
    ].copy()

    baseline = baseline.sort_values("k")

    # Same axis range as the combined graph
    cost_columns = [
        "lloyd_female",
        "lloyd_male",
        "fair_female",
        "fair_male"
    ]

    ymin = results[cost_columns].min().min()
    ymax = results[cost_columns].max().max()

    padding = 0.05 * (ymax - ymin)

    # Plot the exact same baseline results
    fig, ax = plt.subplots(figsize=(6, 4))

    plot_results(
        ax,
        baseline,
        "Titanic Dataset - Without PCA"
    )

    ax.set_ylim(
        ymin - padding,
        ymax + padding
    )

    ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        "titanic_fairness_sweep.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("Baseline graph saved successfully.")

    print(baseline[
        [
            "k",
            "lloyd_female",
            "lloyd_male",
            "fair_female",
            "fair_male"
        ]
    ].to_string(index=False))

    plt.show()


if __name__ == "__main__":
    main()
