
from ultralytics import YOLO
import cv2
import os
from collections import Counter


model = YOLO("yolo11n.pt")


image = cv2.imread("videos/traffic.jpg")

if image is None:
    print("Image not found!")
    exit()


results = model.predict(
    image,
    classes=[2, 3, 5, 7],
    conf=0.5,
    imgsz=1280,
    verbose=False
)

result = results[0]


counts = Counter()

for box in result.boxes:
    class_id = int(box.cls[0])
    counts[model.names[class_id]] += 1

total = sum(counts.values())


print("\n===== VEHICLE COUNT =====")
print("Total vehicles:", total)

for name in ["car", "motorcycle", "bus", "truck"]:
    print(f"{name.capitalize()}: {counts[name]}")


annotated = result.plot(
    line_width=3,
    font_size=0.7,
    labels=True,
    conf=True
)


max_width = 1000
max_height = 750

h, w = annotated.shape[:2]

scale = min(max_width / w, max_height / h)

new_w = int(w * scale)
new_h = int(h * scale)

display = cv2.resize(
    annotated,
    (new_w, new_h),
    interpolation=cv2.INTER_AREA
)


panel_width = 310
panel_height = 190

panel = display.copy()

cv2.rectangle(
    panel,
    (10, 10),
    (panel_width, panel_height),
    (25, 25, 25),
    -1
)


display = cv2.addWeighted(
    panel, 0.85,
    display, 0.15,
    0
)


cv2.putText(
    display,
    "TRAFFIC MONITORING",
    (25, 45),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.65,
    (0, 255, 255),
    2
)

cv2.putText(
    display,
    f"TOTAL VEHICLES: {total}",
    (25, 85),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.65,
    (255, 255, 255),
    2
)


y = 120

for name in ["car", "motorcycle", "bus", "truck"]:

    text = f"{name.capitalize()}: {counts[name]}"

    cv2.putText(
        display,
        text,
        (25, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )

    y += 30


os.makedirs("output", exist_ok=True)

cv2.imwrite(
    "output/vehicle_count.jpg",
    display
)


cv2.namedWindow(
    "YOLO11 Traffic Monitoring",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "YOLO11 Traffic Monitoring",
    new_w,
    new_h
)

cv2.imshow(
    "YOLO11 Traffic Monitoring",
    display
)

cv2.waitKey(0)
cv2.destroyAllWindows()
