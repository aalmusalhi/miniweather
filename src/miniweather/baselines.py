import numpy as np


def climatology(train, test, window=7):
    """
    Forecasts the average weather for each time in `test`: the mean of all
    training fields at the same hour and within `window` days of the same day
    of the year.

    Leap years shift the day of the year by one after February. This is
    ignored because it is small compared with the window.
    """
    train_days = train.time.dt.dayofyear.values
    train_hours = train.time.dt.hour.values
    test_days = test.time.dt.dayofyear.values
    test_hours = test.time.dt.hour.values

    fields = []
    for day, hour in zip(test_days, test_hours):
        days_apart = np.abs(train_days - day)
        # the second part catches dates on either side of New Year
        nearby = (days_apart <= window) | (366 - days_apart <= window)
        same_hour = train_hours == hour
        fields.append(np.mean(train.values[nearby & same_hour], axis=0))

    # same times and coordinates as test, but with the new values
    return test.copy(data=np.array(fields))
