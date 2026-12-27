import subprocess

import modal

app = modal.App("example-gpu")


@app.function(gpu="T4", timeout=60)
def show_gpu():
    subprocess.run(["nvidia-smi"], check=True)


@app.local_entrypoint()
def main():
    show_gpu.remote()
