"""
Makes a summary figure that compares model outcomes with
baselines, evaluated for the test set.
"""

import matplotlib.pyplot as plt
import pandas as pd


def main():

    df = pd.read_csv("results/model_o48.csv")
    _, axs = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    metrics = {"avg_rmse": "Average RMSE", "avg_acc": "Average ACC"}
    labels = {
        "z_500": "500 hPa geopotential",
        "t_850": "850 hPa temperature",
        "2t": "2m temperature",
    }

    for i, m in enumerate(metrics):
        for j, v in enumerate(df["variable"].unique()):
            unit = r"m$^2$/s$^2$" if "z" in v else "K"
            axs[0, j].set_title(labels[v])
            for t in df["method"].unique():
                s = (df["method"] == t) & (df["variable"] == v)
                axs[i, j].plot(df["lead_hours"][s] / 24, df[m][s], lw=2, label=t)
                axs[i, j].set_ylabel(
                    f"{metrics[m]} [{unit}]" if "rmse" in m else metrics[m]
                )
                axs[i, j].minorticks_on()
                axs[i, j].tick_params(
                    which="both", direction="in", top=True, right=True
                )
    for j in range(3):
        axs[-1, j].set_xlabel("Lead time [days]")
        axs[-1, j].set_ylim(-0.05, 1.05)
        axs[-1, j].axhline(0.6, color="grey", ls="--", lw=2)
    plt.subplots_adjust(hspace=0.05, wspace=0.3)
    axs[0, 1].legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.4), fontsize=14)
    plt.savefig("results/outcomes.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
