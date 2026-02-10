import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt


# CONFIG
MODEL_PATH = "unet_out/unet_best.keras"
IMG_PATH = "dataset_documerica/prepared/val/images/3681590415_d441ddf3e1_o.png"
OUT_DIR = "hybrid_out_v6_or"
os.makedirs(OUT_DIR, exist_ok=True)

# Utils
def keep_small_components(mask_u8, max_area=1200):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask_u8 > 0).astype(np.uint8), 8
    )
    out = np.zeros_like(mask_u8)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area <= max_area:
            out[labels == i] = 255
    return out

# Load model
model = tf.keras.models.load_model(MODEL_PATH, compile=False)


# Load image
gray_u8 = cv2.imread(IMG_PATH, cv2.IMREAD_GRAYSCALE)
if gray_u8 is None:
    raise RuntimeError(f"Failed to read {IMG_PATH}")

x = (gray_u8.astype(np.float32) / 255.0)[..., np.newaxis]


# U-Net prediction
pred = model.predict(x[np.newaxis, ...], verbose=0)[0, ..., 0]
pred_u8 = (pred * 255).astype(np.uint8)

# Threshold UNet prob with Otsu
_, unet_mask = cv2.threshold(
    pred_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)


# CLASSICAL DEFECT DETECTION (bright + dark)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

tophat = cv2.morphologyEx(gray_u8, cv2.MORPH_TOPHAT, kernel)
blackhat = cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, kernel)

enhanced = cv2.max(tophat, blackhat)

# Adaptive threshold
_, classic_mask = cv2.threshold(
    enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# add edges for scratches
edges = cv2.Canny(gray_u8, 50, 150)
classic_mask = cv2.bitwise_or(classic_mask, edges)

# Clean small noise
classic_mask = cv2.morphologyEx(
    classic_mask,
    cv2.MORPH_OPEN,
    np.ones((3,3), np.uint8),
    iterations=1
)

# HYBRID COMBINATION
hybrid_mask = cv2.bitwise_or(classic_mask, unet_mask) #maybe change to and?

# Remove large blobs (shadows etc.)
hybrid_mask = keep_small_components(hybrid_mask, max_area=1200)


# INPAINTING
restored = cv2.inpaint(gray_u8, hybrid_mask, 3, cv2.INPAINT_TELEA)


# SAVE RESULTS
base = os.path.splitext(os.path.basename(IMG_PATH))[0]

cv2.imwrite(os.path.join(OUT_DIR, f"{base}_orig.png"), gray_u8)
cv2.imwrite(os.path.join(OUT_DIR, f"{base}_pred_prob.png"), pred_u8)
cv2.imwrite(os.path.join(OUT_DIR, f"{base}_classic.png"), classic_mask)
cv2.imwrite(os.path.join(OUT_DIR, f"{base}_unet_mask.png"), unet_mask)
cv2.imwrite(os.path.join(OUT_DIR, f"{base}_hybrid.png"), hybrid_mask)
cv2.imwrite(os.path.join(OUT_DIR, f"{base}_restored.png"), restored)


# PLOT OVERVIEW
plt.figure(figsize=(12, 8))

plt.subplot(2,3,1)
plt.title("Original")
plt.imshow(gray_u8, cmap="gray")
plt.axis("off")

plt.subplot(2,3,2)
plt.title("U-Net Probability")
plt.imshow(pred, cmap="gray", vmin=0, vmax=1)
plt.axis("off")

plt.subplot(2,3,3)
plt.title("Classic Mask")
plt.imshow(classic_mask, cmap="gray")
plt.axis("off")

plt.subplot(2,3,4)
plt.title("U-Net Mask")
plt.imshow(unet_mask, cmap="gray")
plt.axis("off")

plt.subplot(2,3,5)
plt.title("Hybrid Mask")
plt.imshow(hybrid_mask, cmap="gray")
plt.axis("off")

plt.subplot(2,3,6)
plt.title("Restored")
plt.imshow(restored, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"{base}_overview.png"), dpi=150)
plt.close()

print("Saved results to:", OUT_DIR)
