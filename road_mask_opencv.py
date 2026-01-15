import cv2
import numpy as np

print("Script started")

img = cv2.imread("input.png")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

h, w = img.shape[:2]
scale = 1024 / max(h, w)
if scale < 1:
    img = cv2.resize(img, (int(w * scale), int(h * scale)))

hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

lower = np.array([0, 0, 50])
upper = np.array([180, 60, 180])

mask = cv2.inRange(hsv, lower, upper)
# -----------------------------
# Remove high-texture regions using edges
# -----------------------------
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

edges = cv2.Canny(gray, 50, 150)

# Areas with lots of edges are NOT roads
edge_density = cv2.blur(edges, (21, 21))

# Suppress pixels with high edge density
mask[edge_density > 50] = 0

cv2.imwrite("debug_1b_edge_suppressed.png", mask)


cv2.imwrite("debug_1_hsv.png", mask)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
cv2.imwrite("debug_2_morph.png", mask)

num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

clean = np.zeros_like(mask)
for i in range(1, num_labels):
    if stats[i, cv2.CC_STAT_AREA] > 1500:
        clean[labels == i] = 255

mask = clean
cv2.imwrite("debug_3_area.png", mask)

contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

filtered = np.zeros_like(mask)

for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    area = cv2.contourArea(cnt)

    if area < 2000:
        continue

    aspect = max(w, h) / (min(w, h) + 1e-5)

    if aspect > 1.5:
        cv2.drawContours(filtered, [cnt], -1, 255, -1)

mask = filtered
cv2.imwrite("debug_4_elongation.png", mask)

cv2.imwrite("road_mask.png", mask)

overlay = img.copy()
overlay[mask > 0] = [255, 0, 0]
cv2.imwrite("road_overlay.png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

print("Finished, wrote files")