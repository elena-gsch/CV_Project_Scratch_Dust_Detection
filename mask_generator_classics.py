import cv2
import numpy as np
import matplotlib.pyplot as plt

#Load the Picture
img = cv2.imread("test_img/base.jpg")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#Canny Edge
edges = cv2.Canny(
    gray,
    threshold1=50,
    threshold2=150
)


# Morphologische Operationen
kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT, (10, 3)
)

scratch_candidates = cv2.morphologyEx(
    edges,
    cv2.MORPH_CLOSE,
    kernel
)


#binary Mask

_, scratch_mask = cv2.threshold(
    scratch_candidates,

    0,
    255,
    cv2.THRESH_BINARY
)

# eliminate little disruptions
scratch_mask = cv2.medianBlur(scratch_mask, 5)

#impainting
restored = cv2.inpaint(
    img,
    scratch_mask,
    inpaintRadius=3,
    flags=cv2.INPAINT_TELEA
)

restored_rgb = cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)

#results
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.title("Original")
plt.imshow(img_rgb)
plt.axis("off")

plt.subplot(2, 2, 2)
plt.title("Canny Edges")
plt.imshow(edges, cmap="gray")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.title("Scratch Mask")
plt.imshow(scratch_mask, cmap="gray")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.title("Restored (Inpainting)")
plt.imshow(restored_rgb)
plt.axis("off")

plt.tight_layout()
plt.show()
