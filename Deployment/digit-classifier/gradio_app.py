import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

from preprocess import preprocess

model = tf.keras.models.load_model("model.keras")

CANVAS_SIZE = 280
blank = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)  # latar hitam


def predict(drawing):
    if drawing is None:
        return None, None
    x = preprocess(Image.fromarray(drawing["composite"]))
    if x is None:
        return None, None
    probs = model.predict(x, verbose=0)[0]
    scores = {str(i): float(p) for i, p in enumerate(probs)}
    preview = x[0, :, :, 0].astype("uint8")
    return scores, preview


# Sembunyikan tombol "Clear canvas" bawaan editor (membuat kanvas jadi putih)
CSS = 'button[aria-label="Clear canvas"] { display: none !important; }'

with gr.Blocks(title="Digit Classifier") as demo:
    gr.Markdown("# Digit Classifier\nGambar satu angka dengan kuas putih di kanvas hitam, lalu klik **Predict**.")
    with gr.Row():
        with gr.Column():
            sketch = gr.Sketchpad(
                value=blank,
                canvas_size=(CANVAS_SIZE, CANVAS_SIZE),
                brush=gr.Brush(colors=["#FFFFFF"], default_color="#FFFFFF", default_size=8, color_mode="fixed"),
                label="Gambar satu digit (0-9)",
            )
            with gr.Row():
                clear_btn = gr.Button("Clear")
                predict_btn = gr.Button("Predict", variant="primary")
        with gr.Column():
            label = gr.Label(num_top_classes=3, label="Prediksi")
            preview = gr.Image(label="Input yang dilihat model (28x28)", image_mode="L", width=140, height=140)

    predict_btn.click(predict, inputs=sketch, outputs=[label, preview])
    clear_btn.click(None, js="() => window.location.reload()")  # muat ulang halaman: kanvas kembali hitam

if __name__ == "__main__":
    demo.launch(css=CSS)
