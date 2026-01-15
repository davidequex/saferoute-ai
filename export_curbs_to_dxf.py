import cv2
import ezdxf
import numpy as np

# -----------------------------
# Config
# -----------------------------
INPUT_IMAGE = "debug_curb_polylines.png"
OUTPUT_DXF = "curbs.dxf"

PIXEL_TO_FEET = 0.5  # <-- adjust scale if needed (ft per pixel)
FLIP_Y = True        # CAD Y-axis goes up

# -----------------------------
# Load curb polyline image
# -----------------------------
img = cv2.imread(INPUT_IMAGE, cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError(f"{INPUT_IMAGE} not found")

_, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

h, w = img.shape

# -----------------------------
# Find polylines
# -----------------------------
contours, _ = cv2.findContours(
    img,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_NONE
)

print("Contours to export:", len(contours))

# -----------------------------
# Create DXF
# -----------------------------
doc = ezdxf.new(setup=True)
msp = doc.modelspace()

doc.layers.new(name="CURB", dxfattribs={
    "color": 7  # white
})

# -----------------------------
# Convert contours → DXF polylines
# -----------------------------
for cnt in contours:
    if len(cnt) < 10:
        continue

    points = []
    for p in cnt:
        x, y = p[0]

        if FLIP_Y:
            y = h - y

        x *= PIXEL_TO_FEET
        y *= PIXEL_TO_FEET

        points.append((x, y))

    msp.add_lwpolyline(
        points,
        dxfattribs={
            "layer": "CURB",
            "lineweight": 25
        }
    )

# -----------------------------
# Save
# -----------------------------
doc.saveas(OUTPUT_DXF)

print(f"✅ DXF exported: {OUTPUT_DXF}")