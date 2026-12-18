import modal

app = modal.App("digit-classifier-gpu")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("tensorflow[and-cuda]==2.21.0", "gradio==6.31.0", "fastapi[standard]==0.162.0", "pillow")
    .add_local_file("model.keras", "/root/model.keras")
    .add_local_file("preprocess.py", "/root/preprocess.py")
    .add_local_file("gradio_app.py", "/root/gradio_app.py")
)


@app.function(
    image=image,
    gpu="T4",               # minta GPU T4 untuk function ini
    max_containers=1,
    scaledown_window=300,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    import os
    import sys

    import gradio as gr
    import tensorflow as tf
    from fastapi import FastAPI

    print("GPU terdeteksi:", tf.config.list_physical_devices("GPU"))

    sys.path.insert(0, "/root")
    os.chdir("/root")
    from gradio_app import demo, CSS

    return gr.mount_gradio_app(app=FastAPI(), blocks=demo.queue(), path="/", css=CSS)
