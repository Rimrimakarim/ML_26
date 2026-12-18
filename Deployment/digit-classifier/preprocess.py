import numpy as np
from PIL import Image


def preprocess(img: Image.Image):
    img = img.convert("L")
    arr = np.array(img)

    # Cari area yang berisi coretan
    ys, xs = np.nonzero(arr > 20)
    if len(xs) == 0:
        return None  # kanvas kosong

    # Crop sekitar digit, skala ke 20 px (sisi terpanjang), lalu letakkan di tengah 28x28
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    digit = img.crop(box)
    scale = 20 / max(digit.size)
    new_size = (max(1, round(digit.width * scale)), max(1, round(digit.height * scale)))
    digit = digit.resize(new_size, Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - new_size[0]) // 2, (28 - new_size[1]) // 2))

    return np.array(canvas, dtype="float32").reshape(1, 28, 28, 1)
