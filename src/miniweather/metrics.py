import numpy as np


def weight_lats(latitudes):
    """
    Means favour regions with more points, so we need to weight by area.
    Regular lat-lon grids bunch up at the poles since every ring has the
    same number of points. A ring's area is proportional to cos(lat), and
    its points share that area. Octahedral grids already have fewer points
    at the poles. To get the correct weighting, need to divide by number
    of points in each latitude ring.

    Inputs:
    - latitudes (in degrees)

    Outputs:
    - one weight per point, normalised to 1
    """

    _, idx, counts = np.unique(latitudes, return_counts=True, return_inverse=True)
    w = np.cos(np.radians(np.asarray(latitudes))) / counts[idx]
    return w / np.sum(w)


def pred_rmse(forecast, truth):
    """
    Area-weighted root mean square error. Averages the squared errors over
    points, then over time, then takes the root.

    Inputs are DataArrays with dimensions (time, point). Row i of each must
    describe the same moment.
    """

    w = weight_lats(forecast.lat)
    squared_errors = (forecast.values - truth.values) ** 2
    mse_per_time = np.sum(w * squared_errors, axis=1)
    return np.sqrt(np.mean(mse_per_time))


def pred_acc(forecast, truth, climatology):
    """
    Area-weighted anomaly correlation coefficient, averaged over time.
    1 means the forecast has the right pattern of anomalies, 0 means no skill.

    Inputs are DataArrays with dimensions (time, point). Row i of each must
    describe the same moment.

    Based on WeatherBench 2 paper definitions (arXiv:2308.15560).
    """

    w = weight_lats(forecast.lat)
    f = forecast.values - climatology.values
    o = truth.values - climatology.values

    top = np.sum(w * f * o, axis=1)
    bot = np.sqrt(np.sum(w * f**2, axis=1) * np.sum(w * o**2, axis=1))
    return np.mean(top / bot)
