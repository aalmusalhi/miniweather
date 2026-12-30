import subprocess

import modal

volume = modal.Volume.from_name("miniweather")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        [
            "xarray==2026.12.0",
            "anemoi-datasets==0.5.52",
            "anemoi-training[plotting]==0.19.0",
            "anemoi-models==0.22.0",
            "anemoi-graphs[tri]==0.10.0",
        ]
    )
    .env(
        {
            "MLFLOW_ALLOW_FILE_STORE": "true",
            "HYDRA_FULL_ERROR": "1",
            # Makes Anemoi use one fixed Triton setting. Without it, every run
            # spends several minutes trying 128 settings for each attention kernel.
            "PYTEST_VERSION": "1",
        }
    )
    .add_local_dir("configs", remote_path="/configs")
)
app = modal.App("miniweather-train", image=image)


@app.function(volumes={"/vol": volume}, timeout=1200)
def validate_config():
    subprocess.run(
        [
            "anemoi-training",
            "config",
            "validate",
            "--config-path",
            "/configs",
            "--config-name",
            "trial_o48.yaml",
        ],
        check=True,
    )


@app.function(volumes={"/vol": volume}, timeout=5400, gpu="A10", cpu=4)
def train():
    subprocess.run(
        [
            "anemoi-training",
            "train",
            "--config-name",
            "trial_o48.yaml",
        ],
        check=True,
        cwd="/configs",
    )


@app.local_entrypoint()
def main():
    validate_config.remote()
    train.spawn()
