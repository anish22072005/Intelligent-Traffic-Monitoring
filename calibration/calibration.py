
from ultralytics import YOLO
import cv2
import os
import csv

from roi import get_roi, is_inside_roi, draw_roi
from virtual_lines import (
    get_virtual_lines,
    draw_virtual_lines,
    crossed_line
)


model = YOLO("yolo11n.pt")


cap = cv2.VideoCapture("videos/traffic.mp4")

if not cap.isOpened():
    print("Cannot open video!")
    exit()


fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


roi_points = get_roi(width, height)

line_a, line_b = get_virtual_lines(height)


os.makedirs("output", exist_ok=True)

writer = cv2.VideoWriter(
    "output/day4_calibration.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)


vehicle_classes = [2, 3, 5, 7]

previous_positions = {}
crossing_records = {}

csv_rows = []

frame_count = 0

window_name = "Day 4 - ROI and Virtual Lines"

cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        timestamp = frame_count / fps


        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=vehicle_classes,
            conf=0.4,
            verbose=False
        )

        result = results[0]


        annotated = draw_roi(frame.copy(), roi_points)

        annotated = draw_virtual_lines(
            annotated,
            line_a,
            line_b
        )


        if result.boxes.id is not None:

            track_ids = result.boxes.id.int().cpu().tolist()

            for box, track_id in zip(
                result.boxes,
                track_ids
            ):

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                center_x = (x1 + x2) // 2
                bottom_y = y2

                current_point = (center_x, bottom_y)


                inside = is_inside_roi(
                    current_point,
                    roi_points
                )

                if not inside:
                    continue


                if track_id not in crossing_records:

                    crossing_records[track_id] = {
                        "Line A": None,
                        "Line B": None
                    }


                if track_id in previous_positions:

                    previous_y = previous_positions[track_id]

                    for line_name, line_y in [
                        ("Line A", line_a),
                        ("Line B", line_b)
                    ]:

                        if crossing_records[track_id][line_name] is None:

                            if crossed_line(
                                previous_y,
                                bottom_y,
                                line_y
                            ):

                                crossing_records[track_id][line_name] = timestamp

                                csv_rows.append([
                                    track_id,
                                    line_name,
                                    round(timestamp, 3),
                                    center_x,
                                    bottom_y
                                ])

                                print(
                                    f"Vehicle ID: {track_id} | "
                                    f"{line_name} crossed | "
                                    f"Time: {timestamp:.3f}s"
                                )

                previous_positions[track_id] = bottom_y


                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (255, 255, 0),
                    3
                )


                label = f"ID: {track_id}"

                cv2.putText(
                    annotated,
                    label,
                    (x1, max(y1 - 10, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2
                )


        cv2.putText(
            annotated,
            f"Frame: {frame_count}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )


        writer.write(annotated)


        scale = min(
            1100 / width,
            650 / height
        )

        display = cv2.resize(
            annotated,
            (
                int(width * scale),
                int(height * scale)
            ),
            interpolation=cv2.INTER_AREA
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


    with open(
        "output/crossing_events.csv",
        "w",
        newline=""
    ) as file:

        csv_writer = csv.writer(file)

        csv_writer.writerow([
            "Vehicle_ID",
            "Virtual_Line",
            "Timestamp_Seconds",
            "Center_X",
            "Bottom_Y"
        ])

        csv_writer.writerows(csv_rows)

print("\nDay 4 processing completed!")
print("Frames processed:", frame_count)
print("Crossing events:", len(csv_rows))
print("Saved: output/day4_calibration.mp4")
print("Saved: output/crossing_events.csv")
