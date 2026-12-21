
import sys
import os
import cv2
import csv

from collections import deque, Counter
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

if fps <= 0 or width <= 0 or height <= 0:
    cap.release()
    raise ValueError("Invalid video properties!")






vehicle_classes = [2, 3, 5, 7]


LOW_LIMIT = 2
MEDIUM_LIMIT = 3


SMOOTHING_WINDOW = 15

recent_counts = deque(
    maxlen=SMOOTHING_WINDOW
)






roi_points = get_roi(width, height)






output_dir = os.path.join(
    BASE_DIR,
    "output"
)

os.makedirs(output_dir, exist_ok=True)

output_video = os.path.join(
    output_dir,
    "traffic_density.mp4"
)

csv_path = os.path.join(
    output_dir,
    "traffic_density_report.csv"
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

maximum_vehicles = 0

density_summary = Counter()






window_name = "YOLO11 Traffic Density Monitoring"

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
            "Vehicle_Count",
            "Average_Count",
            "Traffic_Density",
            "Cars",
            "Motorcycles",
            "Buses",
            "Trucks"
        ])

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1

            timestamp = (frame_count - 1) / fps






            results = model(
                frame,
                classes=vehicle_classes,
                conf=0.4,
                verbose=False
            )

            result = results[0]

            annotated = draw_roi(
                frame.copy(),
                roi_points
            )

            vehicle_count = 0

            category_counts = Counter()






            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                class_id = int(box.cls[0])

                class_name = model.names[class_id]

                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                point = (center_x, center_y)

                inside = cv2.pointPolygonTest(
                    roi_points,
                    point,
                    False
                )

                if inside < 0:
                    continue

                vehicle_count += 1

                category_counts[class_name] += 1



                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 255),
                    max(2, int(width / 500))
                )


                cv2.putText(
                    annotated,
                    class_name.upper(),
                    (x1, max(y1 - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, width / 1600),
                    (0, 255, 255),
                    2
                )






            recent_counts.append(vehicle_count)

            average_count = (
                sum(recent_counts) /
                len(recent_counts)
            )

            if average_count <= LOW_LIMIT:

                density = "LOW"
                density_color = (0, 255, 0)

            elif average_count <= MEDIUM_LIMIT:

                density = "MEDIUM"
                density_color = (0, 165, 255)

            else:

                density = "HIGH"
                density_color = (0, 0, 255)


            maximum_vehicles = max(
                maximum_vehicles,
                vehicle_count
            )

            density_summary[density] += 1






            panel_width = min(
                int(width * 0.94),
                width - 20
            )

            panel_height = min(
                int(height * 0.38),
                height - 20
            )


            font_scale = max(
                0.65,
                min(1.3, min(width / 1000, height / 750))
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
                0.88,
                annotated,
                0.12,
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
                "TRAFFIC DENSITY MONITORING",
                (25, int(panel_height * 0.18)),
                font,
                font_scale,
                (0, 255, 255),
                3
            )


            cv2.line(
                annotated,
                (25, int(panel_height * 0.25)),
                (panel_width - 20, int(panel_height * 0.25)),
                (255, 255, 255),
                2
            )


            cv2.putText(
                annotated,
                f"VEHICLES DETECTED: {vehicle_count}",
                (25, int(panel_height * 0.42)),
                font,
                font_scale,
                (255, 255, 255),
                3
            )


            cv2.putText(
                annotated,
                f"AVERAGE COUNT: {average_count:.1f}",
                (25, int(panel_height * 0.57)),
                font,
                font_scale * 0.85,
                (255, 255, 255),
                2
            )


            cv2.putText(
                annotated,
                f"TRAFFIC LEVEL: {density}",
                (25, int(panel_height * 0.75)),
                font,
                font_scale * 1.05,
                density_color,
                3
            )


            cv2.putText(
                annotated,
                f"MAX VEHICLES: {maximum_vehicles}",
                (25, int(panel_height * 0.91)),
                font,
                font_scale * 0.8,
                (0, 255, 255),
                2
            )






            csv_writer.writerow([
                frame_count,
                round(timestamp, 3),
                vehicle_count,
                round(average_count, 2),
                density,
                category_counts["car"],
                category_counts["motorcycle"],
                category_counts["bus"],
                category_counts["truck"]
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






print("\n======================================")

print("TRAFFIC DENSITY ANALYSIS COMPLETED")

print("======================================")

print("Frames processed:", frame_count)

print("Maximum vehicles:", maximum_vehicles)

print("LOW traffic frames:", density_summary["LOW"])

print("MEDIUM traffic frames:", density_summary["MEDIUM"])

print("HIGH traffic frames:", density_summary["HIGH"])

print("\nOutput files:")

print("Video:", output_video)

print("CSV:", csv_path)

print("======================================")
