import cv2
import numpy as np

# -----------------------------
# Load road mask
# -----------------------------
mask = cv2.imread("road_mask.png", cv2.IMREAD_GRAYSCALE)

if mask is None:
    raise FileNotFoundError("road_mask.png not found")

# Ensure binary
_, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

# -----------------------------
# Step 1: Erode to stabilize curb position
# -----------------------------
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
inner = cv2.erode(mask, kernel, iterations=1)

cv2.imwrite("debug_inner_mask.png", inner)

# -----------------------------
# Step 2: Extract curb edge (outer boundary)
# -----------------------------
curb_edge = cv2.subtract(mask, inner)

cv2.imwrite("debug_curb_edge.png", curb_edge)

# -----------------------------
# Step 3: Find curb contours
# -----------------------------
contours, _ = cv2.findContours(
    curb_edge,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_NONE
)

print("Total curb contours found:", len(contours))

# -----------------------------
# Step 4: Filter short fragments
# -----------------------------
filtered = []
for cnt in contours:
    length = cv2.arcLength(cnt, False)
    if length > 100:  # minimum curb length (tune if needed)
        filtered.append(cnt)

print("Filtered curb contours:", len(filtered))

# -----------------------------
# Step 5: Simplify polylines (CAD-friendly)
# -----------------------------
simplified = []
for cnt in filtered:
    epsilon = 2.0  # smaller = more detail, larger = smoother
    approx = cv2.approxPolyDP(cnt, epsilon, False)
    simplified.append(approx)

print("Simplified curb polylines:", len(simplified))

# -----------------------------
# Optional: visualize simplified curbs
# -----------------------------
vis = np.zeros_like(mask)
cv2.drawContours(vis, simplified, -1, 255, 1)
cv2.imwrite("debug_curb_polylines.png", vis)

print("✅ Curb extraction complete")