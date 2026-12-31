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
            "MLFLOW_ALLOW_FILE_STORE": "true",
            "HYDRA_FULL_ERROR": "1",
            "PYTEST_VERSION": "1",
        }
    )
    .add_local_dir("configs", remote_path="/configs")
)
app = modal.App("miniweather-infer", image=image)


@app.function(volumes={"/vol": volume}, timeout=1200, gpu="A10", cpu=4)
def forecast():
    subprocess.run(
        [
            "anemoi-inference",
            "run",
            "forecast_o48.yaml",
        ],
        check=True,
        cwd="/configs",
    )


@app.local_entrypoint()
def main():
    forecast.remote()
