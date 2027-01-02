"""
Makes a summary figure that compares model outcomes with
baselines, evaluated for the test set. Also makes a map plot
that shows the average deviation in temperature across forecasts.
"""

from glob import glob

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from anemoi.datasets import open_dataset

from miniweather.data import make_array


def make_summary_plots():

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


def make_map_plot():

    path = "data/era5-o48-2020-2021-6h-v1.zip"
    ds_2021 = open_dataset(path, start="2021-08-08", end="2021-12-31")
    truth_all = make_array(ds_2021, "2t")

    k = 12  # 12 steps of 6 hours = 3 days
    errors = []
    for file in sorted(glob("data/forecasts/*.nc")):
        forecast = xr.open_dataset(file)
        truth = truth_all.sel(time=forecast.time)
        errors.append(forecast["2t"].values[k] - truth.values[k])
    mean_error = np.mean(errors, axis=0)  # one value per grid point

    _, ax = plt.subplots(figsize=(10, 6), subplot_kw={"projection": ccrs.PlateCarree()})
    p = ax.scatter(
        truth_all.lon,
        truth_all.lat,
        c=mean_error,
        s=8,
        linewidths=0,
        vmin=-2,
        vmax=2,
        cmap="RdBu_r",
        transform=ccrs.PlateCarree(),
    )
    ax.coastlines()
    ax.set_title("Mean 2m temperature error at 3 days (forecast - truth)")
    plt.colorbar(
        p,
        label="Error [K]",
        orientation="horizontal",
        extend="both",
        shrink=0.7,
        pad=0.05,
    )
    plt.savefig("results/error_map.png", dpi=100, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_summary_plots()
    make_map_plot()
