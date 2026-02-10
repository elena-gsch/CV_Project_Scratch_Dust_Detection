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

_, scratch_mask_classic = cv2.threshold(
    scratch_candidates,

    0,
    255,
    cv2.THRESH_BINARY
)

# eliminate little disruptions
scratch_mask_classic = cv2.medianBlur(scratch_mask_classic, 5)

# HOUGH LINE DETECTION

lines = cv2.HoughLinesP(
    edges,
    rho=1,
    theta=np.pi / 180,
    threshold=60,
    minLineLength=60,
    maxLineGap=20
)

hough_mask = np.zeros_like(edges)

if lines is not None:
    for line in lines:
        x1, y1, x2, y2 = line[0]
        cv2.line(hough_mask, (x1, y1), (x2, y2), 255, 2)

hough_mask = cv2.dilate(
    hough_mask,
    cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
)

final_mask = cv2.bitwise_and(scratch_mask_classic, hough_mask)




#impainting
restored = cv2.inpaint(
    img,
    final_mask,
    inpaintRadius=3,
    flags=cv2.INPAINT_TELEA
)

restored_rgb = cv2.cvtColor(restored, cv2.COLOR_BGR2RGB)

#results
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.title("Original")
plt.imshow(img_rgb)
plt.axis("off")

plt.subplot(2, 3, 2)
plt.title("Canny Edges")
plt.imshow(edges, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.title("Scratch Mask")
plt.imshow(scratch_mask_classic, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.title("Scratch Hough Mask")
plt.imshow(hough_mask, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.title("Final Mask")
plt.imshow(final_mask, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 6)
plt.title("Restored (Inpainting)")
plt.imshow(restored_rgb)
plt.axis("off")

plt.tight_layout()
plt.show()
