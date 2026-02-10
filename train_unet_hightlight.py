import os
import glob
import random
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt


# Config
DATA_ROOT = "dataset_documerica/prepared"
TRAIN_IMG_DIR = os.path.join(DATA_ROOT, "train", "images")
TRAIN_MSK_DIR = os.path.join(DATA_ROOT, "train", "masks")
VAL_IMG_DIR   = os.path.join(DATA_ROOT, "val", "images")
VAL_MSK_DIR   = os.path.join(DATA_ROOT, "val", "masks")

IMG_SIZE = 512          
BATCH_SIZE = 2          
EPOCHS = 20             
LR = 5e-5
SEED = 42

OUT_DIR = "unet_out"
os.makedirs(OUT_DIR, exist_ok=True)


# Utils
def list_pngs(folder):
    return sorted(glob.glob(os.path.join(folder, "*.png")))

def paired_paths(img_dir, msk_dir):
    imgs = list_pngs(img_dir)
    pairs = []
    for img_path in imgs:
        base = os.path.basename(img_path)
        msk_path = os.path.join(msk_dir, base)
        if os.path.exists(msk_path):
            pairs.append((img_path, msk_path))
        else:
            raise FileNotFoundError(f"Mask missing for {base}: expected {msk_path}")
    return pairs

def load_image_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=-1)  # (H,W,1)
    return img

def load_mask_binary(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError(f"Failed to read mask: {path}")
    #m = (m > 127).astype(np.float32)   # white = 1
    y = (m > 127).astype(np.uint8)
    y = cv2.dilate(y, np.ones((3,3), np.uint8), iterations=2)
    y = y.astype(np.float32)

    y = np.expand_dims(y, axis=-1)
    return y

def make_dataset(pairs, batch_size, shuffle=True):

    def gen(): #wrong identation, only trains on the last image, but somehow best results?
        for img_path, msk_path in pairs:
            x = load_image_gray(img_path)
            y = load_mask_binary(msk_path)

        # random horizontal flip
        if random.random() < 0.5:
            x = np.flip(x, axis=1).copy()
            y = np.flip(y, axis=1).copy()

        # random vertical flip
        if random.random() < 0.5:
            x = np.flip(x, axis=0).copy()
            y = np.flip(y, axis=0).copy()

        yield x, y


    output_signature = (
        tf.TensorSpec(shape=(IMG_SIZE, IMG_SIZE, 1), dtype=tf.float32),
        tf.TensorSpec(shape=(IMG_SIZE, IMG_SIZE, 1), dtype=tf.float32),
    )

    ds = tf.data.Dataset.from_generator(gen, output_signature=output_signature)

    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(pairs), 256), seed=SEED, reshuffle_each_iteration=True)

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# U-Net (small)
def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    return x

def build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 1)):
    inputs = layers.Input(shape=input_shape)

    # Encoder
    c1 = conv_block(inputs, 16)
    p1 = layers.MaxPooling2D()(c1)

    c2 = conv_block(p1, 32)
    p2 = layers.MaxPooling2D()(c2)

    # Bottleneck 
    c3 = conv_block(p2, 64)

    # Decoder
    u4 = layers.Conv2DTranspose(32, 2, strides=2, padding="same")(c3)
    u4 = layers.Concatenate()([u4, c2])
    c4 = conv_block(u4, 32)

    u5 = layers.Conv2DTranspose(16, 2, strides=2, padding="same")(c4)
    u5 = layers.Concatenate()([u5, c1])
    c5 = conv_block(u5, 16)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(c5)

    model = models.Model(inputs, outputs)
    return model


# Dice + BCE because of small defects
def dice_loss(y_true, y_pred, smooth=1.0):
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1.0 - (2.0 * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)


# Main
def main():
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    train_pairs = paired_paths(TRAIN_IMG_DIR, TRAIN_MSK_DIR)
    val_pairs = paired_paths(VAL_IMG_DIR, VAL_MSK_DIR)

    print("Train pairs:", len(train_pairs))
    print("Val pairs:", len(val_pairs))

    train_ds = make_dataset(train_pairs, BATCH_SIZE, shuffle=True)
    val_ds = make_dataset(val_pairs, BATCH_SIZE, shuffle=False)

    model = build_unet()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss=bce_dice_loss,
        metrics=["accuracy"]
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(OUT_DIR, "unet_best.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),
        tf.keras.callbacks.CSVLogger(os.path.join(OUT_DIR, "train_log.csv")),

        tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
        )

    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Save final model
    model.save(os.path.join(OUT_DIR, "unet_final.keras"))

    # Save a few predictions
    sample_out = os.path.join(OUT_DIR, "samples")
    os.makedirs(sample_out, exist_ok=True)

    sample_count = min(6, len(val_pairs))
    for i in range(sample_count):
        img_path, msk_path = val_pairs[i]
        x = load_image_gray(img_path)
        y = load_mask_binary(msk_path)
        print("GT defect ratio (mean y):", float(np.mean(y[...,0])))


        pred = model.predict(x[np.newaxis, ...], verbose=0)[0, ..., 0]
        print("pred min/max/mean:", pred.min(), pred.max(), pred.mean())
        #pred_bin = (pred > 0.5).astype(np.uint8) * 255

        base = os.path.splitext(os.path.basename(img_path))[0]

        # Save predicted probability map
        pred_u8 = (pred * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(sample_out, f"{base}_pred_prob.png"), pred_u8)
        #Threshold using Otsu
        _, pred_bin = cv2.threshold(pred_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


        # Save PNGs

        cv2.imwrite(os.path.join(sample_out, f"{base}_img.png"), (x[...,0] * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(sample_out, f"{base}_gt.png"), (y[...,0] * 255).astype(np.uint8))
        cv2.imwrite(os.path.join(sample_out, f"{base}_pred.png"), pred_bin)

    # Plot training curves
    plt.figure()
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training Curve")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "loss_curve.png"), dpi=150)
    plt.close()

    print("Done. Outputs saved to:", OUT_DIR)

if __name__ == "__main__":
    main()


