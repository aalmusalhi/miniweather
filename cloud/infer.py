import subprocess

import modal

volume = modal.Volume.from_name("miniweather")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        [
            "xarray==2026.12.0",
            "anemoi-datasets==0.5.52",
            "anemoi-models==0.22.0",
            "anemoi-graphs[tri]==0.10.0",
            "anemoi-inference[netcdf]==0.14.4",
        ]
    )
    .env(
        {
            "PYTEST_VERSION": "1",
        }
    )
    .add_local_dir("configs", remote_path="/configs")
)
app = modal.App("miniweather-infer", image=image)


@app.function(volumes={"/vol": volume}, timeout=7200, gpu="A10", cpu=4)
def forecast():
    """
    Runs the trained model on a test set of dates spaced apart by 60 hours each.
    The config file specifies that the forecast is then fed back into the
    model up to 20 times in order to study how the prediction diverges
    with longer lead times.
    """

    import pandas as pd

    dates = pd.date_range("2021-08-08", "2021-12-26", freq="60h")
    for date in dates:
        print(date.isoformat())

        subprocess.run(
            [
                "anemoi-inference",
                "run",
                "forecast_o48.yaml",
                "date=" + date.isoformat(),
                f"output.netcdf.path=/vol/output/forecast_{date.date().isoformat()}.nc",
            ],
            check=True,
            cwd="/configs",
        )


@app.local_entrypoint()
def main():
    forecast.spawn()
