import xarray as xr


def make_array(ds, variable):
    """
    Takes a loaded anemoi dataset and a given variable, then
    makes an xarray object with dimensions (time, point), with
    longitude and latitude for each point.
    """

    arr = xr.DataArray(
        ds[:, ds.name_to_index[variable], 0, :],
        dims=("time", "point"),
        coords={
            "time": ds.dates,
            "lat": ("point", ds.latitudes),
            "lon": ("point", ds.longitudes),
        },
        name=variable,
    )
    return arr
