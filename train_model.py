import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Hide TF INFO logs

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.datasets import mnist
import numpy as np
import matplotlib.pyplot as plt
import cv2

# -------------------- CONFIG --------------------
MODEL_PATH = "model.h5"
BATCH_SIZE = 128
EPOCHS = 15
RANDOM_SEED = 42

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# -------------------- LOAD & PREPROCESS DATA --------------------
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# --- Match GUI preprocessing: center + normalize ---
def center_image(img):
    """Center the digit image based on center of mass (like GUI)."""
    cy, cx = ndimage.center_of_mass(255 - img)
    rows, cols = img.shape
    shiftx = np.round(cols/2.0 - cx).astype(int)
    shifty = np.round(rows/2.0 - cy).astype(int)
    M = np.float32([[1, 0, shiftx], [0, 1, shifty]])
    shifted = cv2.warpAffine(img, M, (cols, rows), borderValue=255)
    return shifted

from scipy import ndimage
x_train_proc = []
x_test_proc = []

for img in x_train:
    img = cv2.resize(img, (28, 28))
    img = center_image(img)
    x_train_proc.append(img)

for img in x_test:
    img = cv2.resize(img, (28, 28))
    img = center_image(img)
    x_test_proc.append(img)

x_train = np.array(x_train_proc, dtype=np.float32) / 255.0
x_test = np.array(x_test_proc, dtype=np.float32) / 255.0

# Add channel dimension
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

# One-hot encode labels
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# -------------------- DATA AUGMENTATION --------------------
datagen = ImageDataGenerator(
    rotation_range=12,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.10
)
datagen.fit(x_train)

# -------------------- MODEL DEFINITION --------------------
def build_model():
    inp = layers.Input(shape=(28,28,1))
    x = layers.Conv2D(32, (3,3), padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(32, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = layers.Dropout(0.15)(x)

    x = layers.Conv2D(64, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(2,2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(10, activation='softmax')(x)

    model = models.Model(inp, out)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_model()
model.summary()

# -------------------- CALLBACKS --------------------
callbacks = [
    ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1),
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1)
]

# -------------------- TRAINING --------------------
history = model.fit(
    datagen.flow(x_train, y_train_cat, batch_size=BATCH_SIZE),
    validation_data=(x_test, y_test_cat),
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=2
)

# -------------------- EVALUATION --------------------
loss, acc = model.evaluate(x_test, y_test_cat, verbose=0)
print(f"\n Final Test Accuracy: {acc*100:.2f}%")

# -------------------- PLOT TRAINING CURVES --------------------
plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend(); plt.title('Loss')

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend(); plt.title('Accuracy')

plt.tight_layout()
plt.show()

print(f"Best model saved to '{MODEL_PATH}' ")
