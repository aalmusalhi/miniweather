import subprocess

import modal

volume = modal.Volume.from_name("miniweather")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    [
        "xarray==2026.12.0",
        "anemoi-datasets==0.5.52",
        "anemoi-training==0.19.0",
        "anemoi-models==0.22.0",
        "anemoi-graphs==0.10.0",
    ]
)
image = image.add_local_dir("configs", remote_path="/configs")
app = modal.App("miniweather-train", image=image)


@app.function(volumes={"/vol": volume}, timeout=300)
def validate():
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


@app.local_entrypoint()
def main():
    validate.remote()
