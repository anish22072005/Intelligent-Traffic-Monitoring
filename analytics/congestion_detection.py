
import sys
import os
import cv2
import csv

from collections import deque
from ultralytics import YOLO






BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(BASE_DIR)

from calibration.roi import get_roi, draw_roi






model = YOLO(
    os.path.join(BASE_DIR, "yolo11n.pt")
)






video_path = os.path.join(
    BASE_DIR,
    "videos",
    "traffic.mp4"
)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    raise RuntimeError("Cannot open traffic video!")






fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    raise ValueError("Invalid video FPS")






vehicle_classes = [2, 3, 5, 7]

HISTORY_LENGTH = 10

STATIONARY_THRESHOLD = 35


MIN_VEHICLES = 3


MODERATE_RATIO = 0.10
HIGH_RATIO = 0.25


MODERATE_VEHICLES = 4
HIGH_VEHICLES = 6

vehicle_history = {}






roi_points = get_roi(width, height)






output_dir = os.path.join(
    BASE_DIR,
    "output"
)

os.makedirs(output_dir, exist_ok=True)

output_video = os.path.join(
    output_dir,
    "congestion_detection.mp4"
)

csv_path = os.path.join(
    output_dir,
    "congestion_report.csv"
)

writer = cv2.VideoWriter(
    output_video,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output video!")






frame_count = 0

normal_frames = 0
moderate_frames = 0
congested_frames = 0

maximum_vehicles = 0






window_name = "YOLO11 Traffic Congestion Detection"

scale = min(
    1400 / width,
    850 / height
)

display_width = int(width * scale)
display_height = int(height * scale)

cv2.namedWindow(
    window_name,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    window_name,
    display_width,
    display_height
)






try:

    with open(
        csv_path,
        "w",
        newline=""
    ) as file:

        csv_writer = csv.writer(file)

        csv_writer.writerow([
            "Frame",
            "Timestamp",
            "Total_Vehicles",
            "Stationary_Vehicles",
            "Assessed_Vehicles",
            "Stationary_Percentage",
            "Congestion_Status",
            "Classification_Reason"
        ])


        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1

            timestamp = (frame_count - 1) / fps






            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=vehicle_classes,
                conf=0.4,
                verbose=False
            )

            result = results[0]

            annotated = draw_roi(
                frame.copy(),
                roi_points
            )

            total_vehicles = 0
            stationary_vehicles = 0
            assessed_vehicles = 0






            if (
                result.boxes.id is not None
                and len(result.boxes) > 0
            ):

                track_ids = (
                    result.boxes.id.int().cpu().tolist()
                )

                for box, track_id in zip(
                    result.boxes,
                    track_ids
                ):

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].tolist()
                    )

                    class_id = int(box.cls[0])

                    class_name = model.names[class_id]

                    center_x = (x1 + x2) // 2
                    center_y = y2

                    point = (center_x, center_y)



                    inside = cv2.pointPolygonTest(
                        roi_points,
                        point,
                        False
                    )

                    if inside < 0:
                        continue

                    total_vehicles += 1






                    if track_id not in vehicle_history:

                        vehicle_history[track_id] = deque(
                            maxlen=HISTORY_LENGTH
                        )

                    history = vehicle_history[track_id]

                    history.append(
                        (center_x, center_y)
                    )

                    is_stationary = False

                    displacement = None

                    if len(history) == HISTORY_LENGTH:

                        first_point = history[0]
                        last_point = history[-1]

                        displacement = (
                            (
                                (last_point[0] - first_point[0]) ** 2
                                +
                                (last_point[1] - first_point[1]) ** 2
                            ) ** 0.5
                        )

                        assessed_vehicles += 1

                        if displacement < STATIONARY_THRESHOLD:

                            is_stationary = True

                            stationary_vehicles += 1






                    if is_stationary:

                        box_color = (0, 0, 255)

                        label = (
                            f"ID:{track_id} STOPPED"
                        )

                    else:

                        box_color = (0, 255, 255)

                        label = (
                            f"ID:{track_id} MOVING"
                        )

                    cv2.rectangle(
                        annotated,
                        (x1, y1),
                        (x2, y2),
                        box_color,
                        3
                    )

                    cv2.putText(
                        annotated,
                        label,
                        (x1, max(y1 - 12, 25)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        box_color,
                        2
                    )






            if assessed_vehicles > 0:

                stationary_percentage = (
                    stationary_vehicles / assessed_vehicles
                ) * 100

            else:

                stationary_percentage = 0.0






            if total_vehicles >= MIN_VEHICLES:

                if (
                    total_vehicles >= HIGH_VEHICLES
                    or stationary_percentage >= HIGH_RATIO * 100
                ):

                    status = "CONGESTED"

                    status_message = "HEAVY TRAFFIC WARNING"

                    status_color = (0, 0, 255)

                    reason = "High vehicle volume or stationary ratio"

                    congested_frames += 1


                elif (
                    total_vehicles >= MODERATE_VEHICLES
                    or stationary_percentage >= MODERATE_RATIO * 100
                ):

                    status = "MODERATE"

                    status_message = "SLOW TRAFFIC AHEAD"

                    status_color = (0, 165, 255)

                    reason = "Moderate vehicle volume or stationary ratio"

                    moderate_frames += 1


                else:

                    status = "NORMAL"

                    status_message = "TRAFFIC FLOWING"

                    status_color = (0, 255, 0)

                    reason = "Low vehicle volume and stationary ratio"

                    normal_frames += 1

            else:

                status = "NORMAL"

                status_message = "TRAFFIC FLOWING"

                status_color = (0, 255, 0)

                reason = "Vehicle count below minimum threshold"

                normal_frames += 1


            maximum_vehicles = max(
                maximum_vehicles,
                total_vehicles
            )






            panel_width = min(
                int(width * 0.94),
                width - 20
            )

            panel_height = min(
                int(height * 0.38),
                height - 20
            )

            font_scale = max(
                0.7,
                min(1.2, width / 1000)
            )

            font = cv2.FONT_HERSHEY_SIMPLEX

            overlay = annotated.copy()


            cv2.rectangle(
                overlay,
                (10, 10),
                (panel_width, panel_height),
                (15, 15, 15),
                -1
            )

            annotated = cv2.addWeighted(
                overlay,
                0.90,
                annotated,
                0.10,
                0
            )


            cv2.rectangle(
                annotated,
                (10, 10),
                (panel_width, panel_height),
                (0, 255, 255),
                4
            )


            cv2.putText(
                annotated,
                "TRAFFIC CONGESTION MONITOR",
                (25, int(panel_height * 0.17)),
                font,
                font_scale,
                (0, 255, 255),
                3
            )


            cv2.line(
                annotated,
                (25, int(panel_height * 0.24)),
                (panel_width - 20, int(panel_height * 0.24)),
                (255, 255, 255),
                2
            )


            cv2.putText(
                annotated,
                f"TOTAL VEHICLES: {total_vehicles}",
                (25, int(panel_height * 0.38)),
                font,
                font_scale,
                (255, 255, 255),
                3
            )


            cv2.putText(
                annotated,
                f"STOPPED: {stationary_vehicles}",
                (25, int(panel_height * 0.51)),
                font,
                font_scale * 0.85,
                (255, 255, 255),
                2
            )


            cv2.putText(
                annotated,
                f"STATIONARY: {stationary_percentage:.1f}%",
                (25, int(panel_height * 0.64)),
                font,
                font_scale * 0.85,
                (255, 255, 255),
                2
            )


            cv2.putText(
                annotated,
                f"STATUS: {status}",
                (25, int(panel_height * 0.78)),
                font,
                font_scale * 1.05,
                status_color,
                3
            )


            cv2.putText(
                annotated,
                status_message,
                (25, int(panel_height * 0.92)),
                font,
                font_scale * 0.75,
                status_color,
                2
            )






            print(
                f"Frame: {frame_count} | "
                f"Vehicles: {total_vehicles} | "
                f"Assessed: {assessed_vehicles} | "
                f"Stopped: {stationary_vehicles} | "
                f"Stationary: {stationary_percentage:.1f}% | "
                f"Status: {status}"
            )






            csv_writer.writerow([
                frame_count,
                round(timestamp, 3),
                total_vehicles,
                stationary_vehicles,
                assessed_vehicles,
                round(stationary_percentage, 2),
                status,
                reason
            ])






            writer.write(annotated)

            display = cv2.resize(
                annotated,
                (display_width, display_height),
                interpolation=cv2.INTER_AREA
            )

            cv2.imshow(
                window_name,
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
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






print("\n====================================")

print("TRAFFIC CONGESTION ANALYSIS COMPLETE")

print("====================================")

print("Total frames:", frame_count)

print("Maximum vehicles:", maximum_vehicles)

print("Normal frames:", normal_frames)

print("Moderate frames:", moderate_frames)

print("Congested frames:", congested_frames)

print("\nSaved video:", output_video)

print("Saved CSV:", csv_path)

print("====================================")
