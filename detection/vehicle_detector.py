
from ultralytics import YOLO
import cv2
import os
from collections import Counter


model = YOLO("yolo11n.pt")


cap = cv2.VideoCapture("videos/traffic.mp4")

if not cap.isOpened():
    print("Cannot open traffic video!")
    exit()


fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Original resolution:", width, "x", height)


os.makedirs("output", exist_ok=True)

writer = cv2.VideoWriter(
    "output/detected_video.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    print("Cannot create output video!")
    cap.release()
    exit()


vehicle_classes = [2, 3, 5, 7]

frame_count = 0

window_name = "YOLO11 Traffic Detection"


cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

       
        results = model(
            frame,
            classes=vehicle_classes,
            conf=0.4,
            verbose=False
        )

        result = results[0]

        
        counts = Counter()

        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            counts[class_name] += 1

        total = sum(counts.values())

        annotated = result.plot(line_width=2)

        writer.write(annotated)

       
        max_width = 1100
        max_height = 650

        scale = min(
            max_width / width,
            max_height / height
        )

        display_width = int(width * scale)
        display_height = int(height * scale)

        display = cv2.resize(
            annotated,
            (display_width, display_height),
            interpolation=cv2.INTER_AREA
        )

     
        cv2.rectangle(
            display,
            (10, 10),
            (260, 75),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            display,
            f"TOTAL VEHICLES: {total}",
            (20, 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Frame: {frame_count}",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

       
        cv2.imshow(window_name, display)

        
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:
            break

        if cv2.getWindowProperty(
            window_name,
            cv2.WND_PROP_VISIBLE
        ) < 1:
            break

finally:

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

print("\nProcessing completed!")
print("Frames processed:", frame_count)
print("Output: output/detected_video.mp4")
