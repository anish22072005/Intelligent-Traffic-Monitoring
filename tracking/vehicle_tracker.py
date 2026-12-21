
from ultralytics import YOLO
import cv2
import os


model = YOLO("yolo11n.pt")


cap = cv2.VideoCapture("videos/traffic.mp4")

if not cap.isOpened():
    print("Cannot open video!")
    exit()


fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


os.makedirs("output", exist_ok=True)

writer = cv2.VideoWriter(
    "output/tracked_video.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)


vehicle_classes = [2, 3, 5, 7]

frame_count = 0

window_name = "YOLO11 ByteTrack Vehicle Tracking"


max_width = 1100
max_height = 650

scale = min(
    max_width / width,
    max_height / height
)

display_width = int(width * scale)
display_height = int(height * scale)

cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1


        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=vehicle_classes,
            conf=0.4,
            verbose=False
        )

        result = results[0]


        display = cv2.resize(
            frame,
            (display_width, display_height),
            interpolation=cv2.INTER_AREA
        )


        if result.boxes.id is not None:

            track_ids = result.boxes.id.int().cpu().tolist()

            for box, track_id in zip(result.boxes, track_ids):

                class_id = int(box.cls[0])
                class_name = model.names[class_id].upper()

                confidence = float(box.conf[0])

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )


                center_x = (x1 + x2) // 2
                bottom_y = y2

                print(
                    f"Frame: {frame_count} | "
                    f"ID: {track_id} | "
                    f"Vehicle: {class_name} | "
                    f"Position: ({center_x}, {bottom_y})"
                )


                dx1 = int(x1 * scale)
                dy1 = int(y1 * scale)
                dx2 = int(x2 * scale)
                dy2 = int(y2 * scale)


                cv2.rectangle(
                    display,
                    (dx1, dy1),
                    (dx2, dy2),
                    (0, 255, 0),
                    2
                )


                label = f"ID: {track_id} | {class_name}"


                (text_w, text_h), baseline = cv2.getTextSize(
                    label,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    2
                )

                label_y = max(dy1 - 8, text_h + 10)

                cv2.rectangle(
                    display,
                    (dx1, label_y - text_h - 8),
                    (dx1 + text_w + 10, label_y + baseline),
                    (0, 180, 0),
                    -1
                )


                cv2.putText(
                    display,
                    label,
                    (dx1 + 5, label_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )


        cv2.putText(
            display,
            f"Frame: {frame_count}",
            (15, display_height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )


        annotated = frame.copy()

        if result.boxes.id is not None:

            for box, track_id in zip(
                result.boxes,
                track_ids
            ):

                class_id = int(box.cls[0])
                class_name = model.names[class_id].upper()

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                label = f"ID: {track_id} | {class_name}"

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    4
                )

                cv2.putText(
                    annotated,
                    label,
                    (x1, max(y1 - 12, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (255, 255, 255),
                    3
                )

        writer.write(annotated)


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

print("\nTracking completed!")
print("Total frames processed:", frame_count)
print("Saved: output/tracked_video.mp4")
