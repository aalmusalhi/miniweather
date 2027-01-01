"""
Evaluates persistence, climatology, and trained model predictions
over the test samples. Each metric is averaged over all forecasts,
where each set proceeds up to 20 (six-hour) time steps.
"""

from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from anemoi.datasets import open_dataset

from miniweather.baselines import climatology
from miniweather.data import make_array
from miniweather.metrics import pred_acc, pred_rmse


def main():

    path = "data/era5-o48-2020-2021-6h-v1.zip"
    ds_2020 = open_dataset(path, start=2020, end=2020)  # for climatology
    ds_2021 = open_dataset(path, start="2021-08-08", end="2021-12-31")  # test set

    variables = ["z_500", "t_850", "2t"]
    files = sorted(glob("data/forecasts/*.nc"))
    rows = []

    # for each variable, populates scores across all forecasts
    for v in variables:
        truth_all = make_array(ds_2021, v)
        clim_all = climatology(make_array(ds_2020, v), truth_all)

        # one row per forecast, one column per lead time
        rmse_model = np.zeros((len(files), 20))
        rmse_pers = np.zeros((len(files), 20))
        rmse_clim = np.zeros((len(files), 20))
        acc_model = np.zeros((len(files), 20))
        acc_pers = np.zeros((len(files), 20))

        for i, file in enumerate(files):
            forecast = xr.open_dataset(file)
            forecast = forecast.rename(
                {"values": "point", "latitude": "lat", "longitude": "lon"}
            )
            model = forecast[v]
            truth = truth_all.sel(time=forecast.time)
            clim = clim_all.sel(time=forecast.time)
            start = truth[0:1]  # persistence

            for k in range(1, 21):
                m, t, c = model[k : k + 1], truth[k : k + 1], clim[k : k + 1]
                rmse_model[i, k - 1] = pred_rmse(m, t)
                rmse_pers[i, k - 1] = pred_rmse(start, t)
                rmse_clim[i, k - 1] = pred_rmse(c, t)
                acc_model[i, k - 1] = pred_acc(m, t, c)
                acc_pers[i, k - 1] = pred_acc(start, t, c)

        # average the squares, root last
        avg_rmse_model = np.sqrt(np.mean(rmse_model**2, axis=0))
        avg_rmse_pers = np.sqrt(np.mean(rmse_pers**2, axis=0))
        avg_rmse_clim = np.sqrt(np.mean(rmse_clim**2, axis=0))

        avg_acc_model = np.mean(acc_model, axis=0)
        avg_acc_pers = np.mean(acc_pers, axis=0)

        hours = np.arange(1, 21) * 6
        for i, h in enumerate(hours):
            rows.append(["persistence", v, h, avg_rmse_pers[i], avg_acc_pers[i]])
            rows.append(["climatology", v, h, avg_rmse_clim[i], np.nan])
            rows.append(["model", v, h, avg_rmse_model[i], avg_acc_model[i]])

    columns = ["method", "variable", "lead_hours", "avg_rmse", "avg_acc"]
    df = pd.DataFrame(rows, columns=columns)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/model_o48.csv", index=False)


# needed because anemoi-datasets starts a second process that imports this file
if __name__ == "__main__":
    main()
