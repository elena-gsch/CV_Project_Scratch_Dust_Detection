import cv2
import numpy as np
import matplotlib.pyplot as plt

from train_unet import load_mask_binary

mask_path = "dataset_documerica/prepared/train/masks/3678468445_6defb0f514_o.png"

mask = cv2.imread(
    #"unet_out/samples/3681590415_d441ddf3e1_o_gt.png",
    mask_path,
    0
)
print("min/max:", mask.min(), mask.max())
print("unique (first 10):", np.unique(mask)[:10])
print("white_ratio (>127):", np.mean(mask > 127))
print("black_ratio (<=127):", np.mean(mask <= 127))

white_ratio = np.mean(mask > 127)
black_ratio = np.mean(mask <= 127)

#y = load_mask_binary("dataset_documerica/prepared/train/masks/3678468445_6defb0f514_o.png")
#print("GT defect ratio:", float(np.mean(y)))

#p = "dataset_documerica/prepared/train/masks/DEINE_DATEI.png"
m = cv2.imread(mask_path, 0)

y = (m > 127).astype(np.float32)

print("m unique:", np.unique(m))
print("m white_ratio:", np.mean(m > 127))

print("y unique:", np.unique(y))
print("y mean:", float(np.mean(y)))


