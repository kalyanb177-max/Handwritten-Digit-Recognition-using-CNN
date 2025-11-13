# gui_application.py
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageOps, ImageGrab, ImageChops
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import math

MODEL_PATH = "model.h5"

# Try load model
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    messagebox.showerror("Model Error", f"Failed to load model '{MODEL_PATH}'.\nTrain model first using train_model.py\n\nError: {e}")
    raise SystemExit()

# --- image preprocessing utilities ---
def preprocess_pil_image(img):
    """
    Input: PIL Image (mode 'L' or 'RGB'), expected canvas capture.
    Output: numpy array shaped (1,28,28,1), normalized in [0,1]
    Steps:
      - convert to grayscale
      - invert if background is light
      - crop to content bbox
      - resize keeping aspect ratio (target 20x20)
      - pad to 28x28
      - center using center-of-mass shift
    """
    # grayscale
    img = img.convert('L')

    # get numpy array
    arr = np.array(img)

    # determine if invert needed (if background is dark, we want white background)
    if np.mean(arr) < 127:
        # image darker than mid -> invert so strokes are dark on white background
        arr = 255 - arr

    # threshold to binary to find content
    thresh = 20
    bw = (arr > thresh).astype(np.uint8)  # content mask (1 where stroke exists)

    # if no content found, return blank 28x28
    if bw.sum() == 0:
        blank = np.zeros((1,28,28,1), dtype=np.float32)
        return blank

    # bounding box of content
    coords = np.argwhere(bw)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)

    # crop with a small margin
    margin = 8
    h, w = arr.shape
    y0 = max(0, y0 - margin)
    x0 = max(0, x0 - margin)
    y1 = min(h - 1, y1 + margin)
    x1 = min(w - 1, x1 + margin)

    cropped = arr[y0:y1+1, x0:x1+1]

    # convert back to PIL
    im = Image.fromarray(cropped)

    # resize keeping aspect ratio to fit in 20x20 box (as original MNIST)
    max_side = max(im.size)
    # scale to 20 px on longest side
    scale = 20.0 / max_side
    new_size = (max(1, int(im.size[0]*scale)), max(1, int(im.size[1]*scale)))
    try:
        resample = Image.Resampling.LANCZOS
    except AttributeError:
        resample = Image.LANCZOS
    im = im.resize(new_size, resample=resample)

    # Create 28x28 image and paste the resized image centered
    new_im = Image.new('L', (28,28), color=0)  # background black (we will invert later)
    left = (28 - im.size[0]) // 2
    top = (28 - im.size[1]) // 2
    new_im.paste(im, (left, top))

    # Convert to numpy and invert so that model sees white background & dark stroke (MNIST-like)
    arr28 = np.array(new_im)
    arr28 = 255 - arr28  # invert: stroke dark (high) -> good for normalization

    # Center by center of mass
    def get_center_of_mass(a):
        a = a.astype(np.float32)
        total = a.sum()
        if total == 0:
            return (14,14)
        # coordinates: rows (y), cols (x)
        indices = np.indices(a.shape)
        y_coords = indices[0]
        x_coords = indices[1]
        cy = (a * y_coords).sum() / total
        cx = (a * x_coords).sum() / total
        return (cy, cx)

    cy, cx = get_center_of_mass(arr28)
    shiftx = int(round(arr28.shape[1] / 2.0 - cx))
    shifty = int(round(arr28.shape[0] / 2.0 - cy))
    # apply shift using ImageChops.offset on PIL image
    pil_centered = Image.fromarray(255 - arr28)  # invert back to paste to use offset (white bg)
    pil_centered = ImageChops.offset(pil_centered, shiftx, shifty)
    arr_shifted = 255 - np.array(pil_centered)  # invert back so stroke intensity positive

    # normalize to [0,1]
    arr_norm = arr_shifted.astype(np.float32) / 255.0
    arr_norm = arr_norm.reshape(1,28,28,1)
    return arr_norm

# --- GUI ---
root = tk.Tk()
root.title("Handwritten Digit Recognition - Improved")
root.geometry("420x560")
root.configure(bg="#f7f7f7")

# Canvas area (bigger to draw comfortably)
CANVAS_SIZE = 320
canvas = tk.Canvas(root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg='white', bd=2, relief='solid')
canvas.pack(pady=12)

# drawing state
brush_size = 16
current_color = 'black'
is_drawing = False
last_x = None
last_y = None

def start_draw(event):
    global is_drawing, last_x, last_y
    is_drawing = True
    last_x, last_y = event.x, event.y

def draw(event):
    global last_x, last_y
    if not is_drawing:
        return
    x, y = event.x, event.y
    canvas.create_line(last_x, last_y, x, y, width=brush_size, fill=current_color, capstyle=tk.ROUND, smooth=True)
    last_x, last_y = x, y

def stop_draw(event):
    global is_drawing
    is_drawing = False

canvas.bind("<Button-1>", start_draw)
canvas.bind("<B1-Motion>", draw)
canvas.bind("<ButtonRelease-1>", stop_draw)

# Buttons and result
frame = tk.Frame(root, bg="#f7f7f7")
frame.pack(pady=8)

result_label = tk.Label(root, text="Prediction: -", font=("Arial", 18), bg="#f7f7f7")
result_label.pack(pady=6)

def clear_canvas():
    canvas.delete('all')
    result_label.config(text="Prediction: -")

def save_canvas_image(tmp_path="tmp_capture.png"):
    # capture the canvas as PIL image
    x = root.winfo_rootx() + canvas.winfo_x()
    y = root.winfo_rooty() + canvas.winfo_y()
    x1 = x + canvas.winfo_width()
    y1 = y + canvas.winfo_height()
    img = ImageGrab.grab().crop((x, y, x1, y1))
    img.save(tmp_path)
    return tmp_path

def predict_from_canvas():
    tmp = save_canvas_image()
    img = Image.open(tmp).convert('L')
    arr = preprocess_pil_image(img)
    pred = model.predict(arr, verbose=0)
    digit = int(np.argmax(pred))
    conf = float(pred[0][digit]) * 100.0
    result_label.config(text=f"Prediction: {digit}  ({conf:.1f}%)")

def upload_and_predict():
    path = filedialog.askopenfilename(filetypes=[("Image files","*.png;*.jpg;*.jpeg;*.bmp"), ("All files","*.*")])
    if not path:
        return
    img = Image.open(path).convert('L')
    arr = preprocess_pil_image(img)
    pred = model.predict(arr, verbose=0)
    digit = int(np.argmax(pred))
    conf = float(pred[0][digit]) * 100.0
    result_label.config(text=f"Prediction: {digit}  ({conf:.1f}%)")

btn_predict = tk.Button(frame, text="Predict", command=predict_from_canvas, width=12, bg="#1976d2", fg="white")
btn_predict.grid(row=0, column=0, padx=6, pady=6)

btn_clear = tk.Button(frame, text="Clear", command=clear_canvas, width=12, bg="#6c757d", fg="white")
btn_clear.grid(row=0, column=1, padx=6, pady=6)

btn_upload = tk.Button(frame, text="Upload", command=upload_and_predict, width=12, bg="#28a745", fg="white")
btn_upload.grid(row=0, column=2, padx=6, pady=6)

note = tk.Label(root, text="Tip: draw in the center; press Predict. Use Upload for image files.", bg="#f7f7f7")
note.pack(pady=6)

root.mainloop()
