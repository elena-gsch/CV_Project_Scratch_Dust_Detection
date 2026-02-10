import os
import glob
import random
import cv2
import numpy as np

ROOT = "dataset_documerica"
DAMAGED_DIR = os.path.join(ROOT, "damaged")
DEFECTS_DIR = os.path.join(ROOT, "defects_only")

OUT_ROOT = os.path.join(ROOT, "prepared")
OUT_TRAIN_IMG = os.path.join(OUT_ROOT, "train", "images")
OUT_TRAIN_MSK = os.path.join(OUT_ROOT, "train", "masks")
OUT_VAL_IMG = os.path.join(OUT_ROOT, "val", "images")
OUT_VAL_MSK = os.path.join(OUT_ROOT, "val", "masks")

TARGET_SIZE = (512, 512)   # (width, height)
VAL_SPLIT = 0.2
SEED = 42

os.makedirs(OUT_TRAIN_IMG, exist_ok=True)
os.makedirs(OUT_TRAIN_MSK, exist_ok=True)
os.makedirs(OUT_VAL_IMG, exist_ok=True)
os.makedirs(OUT_VAL_MSK, exist_ok=True)

def letterbox(img, target_size=(512, 512), is_mask=False, fill_value=0):
    """Resize with aspect ratio preserved + pad to target_size."""
    th, tw = target_size[1], target_size[0]
    h, w = img.shape[:2]

    scale = min(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale)) #new width/height after scaling

    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA #INTER_NEAREST for masks to keep discrete values, INTER_AREA for images for better quality
    resized = cv2.resize(img, (nw, nh), interpolation=interp)

    # create canvas
    if img.ndim == 2:
        canvas = np.full((th, tw), fill_value, dtype=resized.dtype)
        #canvas = np.zeros((th, tw), dtype=resized.dtype)
    else:
        #canvas = np.zeros((th, tw, img.shape[2]), dtype=resized.dtype)
        canvas = np.full((th, tw, img.shape[2]), fill_value, dtype=resized.dtype)
    # center paste
    x0 = (tw - nw) // 2
    y0 = (th - nh) // 2
    canvas[y0:y0+nh, x0:x0+nw] = resized
    return canvas



def find_matching_file(folder, basename_no_ext):
    # try common extensions
    for ext in ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]:
        p = os.path.join(folder, f"{basename_no_ext}.{ext}")
        if os.path.exists(p):
            return p
    return None

# collect damaged files
damaged_files = []
for ext in ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]:
    damaged_files.extend(glob.glob(os.path.join(DAMAGED_DIR, f"*.{ext}")))

damaged_files = sorted(damaged_files)
if not damaged_files:
    raise RuntimeError(f"No images found in {DAMAGED_DIR}")

random.seed(SEED)
random.shuffle(damaged_files)

n_val = int(round(len(damaged_files) * VAL_SPLIT))
val_set = set(damaged_files[:n_val])
train_set = set(damaged_files[n_val:])

def process_one(img_path, out_img_dir, out_msk_dir):
    base = os.path.splitext(os.path.basename(img_path))[0]
    defects_path = find_matching_file(DEFECTS_DIR, base)
    if defects_path is None:
        raise RuntimeError(f"Missing defects_only file for: {base}")

    # read damaged (keep color), defects_only (gray)
    damaged = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if damaged is None:
        raise RuntimeError(f"Failed reading {img_path}")

    defects = cv2.imread(defects_path, cv2.IMREAD_GRAYSCALE)
    if defects is None:
        raise RuntimeError(f"Failed reading {defects_path}")

    # letterbox damaged and defects
    damaged_lb = letterbox(damaged, TARGET_SIZE, is_mask=False, fill_value=0)
    defects_lb = letterbox(defects, TARGET_SIZE, is_mask=True, fill_value=255)


    # MASK: white = defect
    mask = (defects_lb < 128).astype(np.uint8) * 255



    # save
    out_img = os.path.join(out_img_dir, f"{base}.png")
    out_msk = os.path.join(out_msk_dir, f"{base}.png")
    cv2.imwrite(out_img, damaged_lb)
    cv2.imwrite(out_msk, mask)

# run
for p in damaged_files:
    if p in val_set:
        process_one(p, OUT_VAL_IMG, OUT_VAL_MSK)
    else:
        process_one(p, OUT_TRAIN_IMG, OUT_TRAIN_MSK)

print("Done.")
print("Train images:", len(os.listdir(OUT_TRAIN_IMG)))
print("Val images:", len(os.listdir(OUT_VAL_IMG)))
print("Output folder:", OUT_ROOT)
