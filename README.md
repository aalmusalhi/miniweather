# miniweather

[![basic CI](https://github.com/aalmusalhi/miniweather/actions/workflows/ci.yml/badge.svg)](https://github.com/aalmusalhi/miniweather/actions/workflows/ci.yml)

A small machine learning weather model, trained on one year of global data and tested on forecasts of up to five days.

I built this to learn how data-driven weather forecasting works from end to end: data handling, training a model on a cloud GPU, and scoring the forecasts fairly. The question I set out to answer here was:

> How many days ahead does a small transformer, trained on a single year of coarse (~2°) weather data, stay useful?

The conclusion was that a simple model seems effective for up to five days, and it beats baseline forecasts at every lead time tested. By the usual threshold for a useful forecast (ACC above 0.6), it lasts nearly five days for temperature, and more than five days for 500 hPa geopotential.

## Procedure

- **Data** – I used ECMWF's [O48 sample](https://anemoi.readthedocs.io/projects/datasets/en/latest/howtos/create/00-redo-sample-dataset.html) of the [ERA5](https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5) reanalysis, which covers 2020 and 2021 in 6-hour steps. The model was trained on 2020, validated on January to June 2021, and tested on August to December 2021.
- **Baselines and metrics** – I implemented area-weighted RMSE and ACC, plus two simple forecasts to beat: persistence ("the weather won't change from today") and climatology ("it will be like the average for this time of year").
- **Training** – The model is a transformer with about 4 million parameters, built with [Anemoi](https://anemoi.readthedocs.io/en/latest/) and trained for 10 epochs on one A10 GPU. It learns to predict the weather 6 hours ahead.
- **Forecasting** – The model's output is fed back in recursively (autoregressive rollout) up to 20 times to reach 5 days. This was repeated from 57 start dates over the test set, and the resulting scores were averaged.

## Outcomes

![RMSE and ACC against lead time for the model, persistence and climatology](results/outcomes.png)

*Top: size of the error (lower is better). Bottom: how well the pattern of anomalies is captured (higher is better), with the 0.6 threshold dashed. Zigzags in 2 m temperature happen because of daily temperature fluctuations that the persistence model fails to capture. Exact scores for every lead time are in [results/model_o48.csv](results/model_o48.csv).*

![Map of the mean 2 m temperature error at 3 days](results/error_map.png)

*Bias in average 2 m temperature at 3 days, where red means too hot and blue is too cold.*

After 3 days, the model tends to be too warm over much of the land, including Tibet, southern Africa and Australia. Its bias is small over most of the ocean.

Some limitations of this work:

- The test covers only August to December 2021, so not every season is included.
- Climatology comes from a single year, which makes it a weaker baseline than the usual multi-decade average. This also affects ACC, which is measured relative to climatology.
- I trained one model with one random seed, so it's not necessarily robust.
- At roughly 2° resolution, the model can't represent local weather.

## The other stuff

Most of the tools and concepts involved here were new to me personally. The information that follows mostly stems from my own notes.

### Running the code

Training and forecasting need a Modal account and can cost money, but everything else runs on a laptop.

1. Install packages with `uv sync`.
2. Download the [O48 sample](https://anemoi.readthedocs.io/projects/datasets/en/latest/howtos/create/00-redo-sample-dataset.html) zip into `data/`, and upload a copy to `data/` on a Modal volume called `miniweather`.
3. Train with `uv run modal run --detach cloud/train.py`.
4. Put the path of the new checkpoint in `configs/forecast_o48.yaml`, then run `uv run modal run --detach cloud/infer.py`.
5. Copy the forecast files from the volume into the local `data/forecasts/` folder.
6. Score them with `uv run python scripts/evaluate.py`, then create the figures with `uv run python scripts/make_plots.py`.

### Tools

| Purpose | Tools |
| --- | --- |
| Weather modelling | Anemoi framework for [datasets](https://anemoi.readthedocs.io/projects/datasets/en/latest/), [graphs](https://anemoi.readthedocs.io/projects/graphs/en/latest/), [models](https://anemoi.readthedocs.io/projects/models/en/latest/), [training](https://anemoi.readthedocs.io/projects/training/en/latest/) and [inference](https://anemoi.readthedocs.io/projects/inference/en/latest/) |
| Cloud GPUs | [Modal](https://modal.com/docs/guide) |
| Analysis and plots | [Xarray](https://docs.xarray.dev/en/stable/), [Cartopy](https://scitools.org.uk/cartopy/docs/latest/) |
| Development | [uv](https://docs.astral.sh/uv/), [Ruff](https://docs.astral.sh/ruff/), [pytest](https://docs.pytest.org/en/stable/), [GitHub Actions](https://docs.github.com/en/actions) |

### Glossary

- **Weather data:**
    - **Reanalysis:** a best estimate of past weather, made by combining observations with a physical model. [ERA5](https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5) is ECMWF's, and is treated as the truth here.
    - **500 hPa geopotential (`z500`):** a measure of how high the 500 hPa pressure level sits, around 5.5 km up. It shows the large-scale flow that steers weather systems.
    - **850 hPa temperature (`t850`):** the temperature around 1.5 km up, where the day-night cycle has less effect than at the surface.
    - **O48 grid:** an [octahedral reduced Gaussian grid](https://confluence.ecmwf.int/display/FCST/Introducing+the+octahedral+reduced+Gaussian+grid), with points about 2° (roughly 200 km) apart. It has fewer points in the rings near the poles, so points don't bunch up there as they do on a regular latitude-longitude grid.
    - **Zarr:** a [format](https://zarr.readthedocs.io/) that stores large arrays in chunks, so you can read only the part you need.

- **Forecast evaluation:** [WeatherBench 2](https://arxiv.org/abs/2308.15560) is the main reference for the concepts here.
    - **Lead time:** how far ahead a forecast is for.
    - **Persistence:** a baseline that assumes the weather stays as it is now; it is hard to beat over a few hours and gets worse with time.
    - **Climatology:** a baseline that predicts the average for that time of year and hour of day; its error stays roughly the same at every lead time.
    - **Root mean square error (RMSE):** the typical size of the error, in the variable's own units.
    - **Anomaly:** the difference from climatology, such as "3 K warmer than normal".
    - **Anomaly correlation coefficient (ACC):** how well the forecast matches the real pattern of anomalies. 1 is perfect, 0 is "no skill", and 0.6 is a common threshold for a useful forecast.
    - **Area weighting:** counting each grid point by the area it covers, so that regions with more points don't dominate the score.

- **The model:**
    - **Attention:** a way for each point to gather information from other points, with learned weights that decide which ones matter most.
    - **Transformer:** a neural network built from layers of attention, introduced in [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
    - **Encoder, processor, decoder:** the three parts of the model; the encoder moves the data onto a coarser mesh, the processor (here, the transformer) does most of the work there, and the decoder returns the result to the original grid (ECMWF's [AIFS](https://arxiv.org/abs/2406.01465) is built the same way).
    - **Autoregressive rollout:** reaching longer lead times by feeding each forecast back in as the next input; small errors build up at every step, which is why skill drops with lead time.

**Licence** – The code in this repository is available under the [MIT licence](LICENSE).

### Data attribution
ERA5 is produced by ECMWF for the Copernicus Climate Change Service. The data is available under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence.
