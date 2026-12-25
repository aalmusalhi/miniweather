import numpy as np

from miniweather import data


class fake_data:
    def __init__(self):
        self.dates = ["2020-01-01", "2020-01-03"]
        self.latitudes = [-0.5, 0.0, 0.5]
        self.longitudes = [1, 3, 5]
        self.name_to_index = {"f": 0, "d": 1}
        self.values = np.array(
            [[[[1, 2, 3]], [[10, 20, 30]]], [[[4, 5, 6]], [[40, 50, 60]]]]
        )

    def __getitem__(self, index):
        return self.values[index]


def test_data():

    fake_ds = fake_data()
    variable = "d"
    fake_arr = data.make_array(fake_ds, variable)

    assert fake_arr.name == variable
    assert fake_arr.dims == ("time", "point")
    np.testing.assert_array_equal(fake_arr.lon, fake_ds.longitudes)
    np.testing.assert_array_equal(fake_arr.lat, fake_ds.latitudes)
    np.testing.assert_array_equal(fake_arr.sel(time="2020-01-03").values, [40, 50, 60])
