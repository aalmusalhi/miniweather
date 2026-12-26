"""
Score persistence and climatology on the O48 sample and save a CSV.

Climatology comes from 2020 and both baselines are scored on 2021.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from anemoi.datasets import open_dataset

from miniweather.baselines import climatology
from miniweather.data import make_array
from miniweather.metrics import pred_acc, pred_rmse


def main():
    ds = open_dataset("data/era5-o48-2020-2021-6h-v1.zip")

    rows = []
    for variable in ["z_500", "t_850", "2t"]:
        arr = make_array(ds, variable)
        train = arr.sel(time="2020")
        test = arr.sel(time="2021")
        all_clim = climatology(train, test)

        for lead in [6, 24, 48, 72, 120]:
            steps = lead // 6  # the data is 6-hourly
            truth = test[steps:]
            clim = all_clim[steps:]
            pers = test[:-steps]  # persistence

            rmse = pred_rmse(pers, truth)
            acc = pred_acc(pers, truth, clim)
            rows.append(["persistence", variable, lead, rmse, acc])

            # ACC is undefined for climatology because its anomalies are zero
            rmse = pred_rmse(clim, truth)
            rows.append(["climatology", variable, lead, rmse, np.nan])

    columns = ["baseline", "variable", "lead_hours", "rmse", "acc"]
    scores = pd.DataFrame(rows, columns=columns)
    Path("results").mkdir(exist_ok=True)
    scores.to_csv("results/baselines_o48.csv", index=False)
    print(scores)


# needed because anemoi-datasets starts a second process that imports this file
if __name__ == "__main__":
    main()
