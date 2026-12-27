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
app = modal.App("example-data-loading", image=image)


@app.function(volumes={"/data": volume}, timeout=300)
def check_data():
    from anemoi.datasets import open_dataset

    ds = open_dataset("/data/data/era5-o48-2020-2021-6h-v1.zip")
    print(ds.shape)


@app.local_entrypoint()
def main():
    check_data.remote()
