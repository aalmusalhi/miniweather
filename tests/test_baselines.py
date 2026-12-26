import numpy as np
import pandas as pd
import pytest
import xarray as xr

from miniweather import baselines


# runs three dates to forecast and the expected outcome
@pytest.mark.parametrize(
    ("date", "expected"),
    [
        ("2021-06-02 00:00", 15),  # mean of 10 and 20
        ("2021-06-02 12:00", 50),  # the only nearby value at 12:00
        ("2021-01-01 00:00", 2),  # mean of 1 and 3, on either side of New Year
    ],
)
def test_climatology(date, expected):
    train_dates = [
        "2020-01-02 00:00",
        "2020-06-01 00:00",
        "2020-06-01 12:00",
        "2020-06-03 00:00",
        "2020-12-31 00:00",
    ]
    train = xr.DataArray(
        [[1.0], [10.0], [50.0], [20.0], [3.0]],  # one value per date, at one point
        dims=("time", "point"),
        coords={"time": pd.to_datetime(train_dates)},
    )
    test = xr.DataArray(
        [[0.0]],  # not used by climatology, only its date is
        dims=("time", "point"),
        coords={"time": pd.to_datetime([date])},
    )

    result = baselines.climatology(train, test)
    np.testing.assert_allclose(result.values, [[expected]])
