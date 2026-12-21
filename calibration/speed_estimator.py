
import os
import sys
import csv
from datetime import datetime, timezone
from pathlib import Path

import cv2
from ultralytics import YOLO






BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "calibration"))

from roi import get_roi, draw_roi
from virtual_lines import get_virtual_lines, draw_virtual_lines
from speed_config import DISTANCE_METERS, CAMERA_ID, MOVEMENT_DIRECTION

from database.mongodb import insert_violation






VIDEO_PATH = BASE_DIR / "videos" / "traffic.mp4"
MODEL_PATH = BASE_DIR / "yolo11n.pt"

OUTPUT_DIR = BASE_DIR / "output"
EVIDENCE_DIR = OUTPUT_DIR / "evidence"

OUTPUT_VIDEO = OUTPUT_DIR / "speed_estimation.mp4"
SPEED_CSV = OUTPUT_DIR / "vehicle_speed_report.csv"
VIOLATION_CSV = OUTPUT_DIR / "violation_report.csv"


SPEED_LIMIT_KMH = 40.0


VEHICLE_CLASSES = [2, 3, 5, 7]


MAX_DISPLAY_WIDTH = 1800
MAX_DISPLAY_HEIGHT = 900






OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)






print("\nLoading YOLO11 model...")

model = YOLO(str(MODEL_PATH))

print("YOLO11 model loaded successfully.")






cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")






fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    cap.release()
    raise ValueError("Invalid video FPS.")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("\nVIDEO INFORMATION")
print("--------------------------------")
print("Resolution:", width, "x", height)
print("FPS:", round(fps, 2))
print("Total frames:", total_frames)
print("Speed limit:", SPEED_LIMIT_KMH, "km/h")
print("--------------------------------")






if DISTANCE_METERS <= 0:
    cap.release()
    raise ValueError("Invalid distance configuration.")

if MOVEMENT_DIRECTION not in ("up", "down", "both"):
    cap.release()
    raise ValueError("Invalid movement direction.")

roi_points = get_roi(width, height)

line_a, line_b = get_virtual_lines(height)

if line_a >= line_b:
    cap.release()
    raise ValueError("Line A must be above Line B.")






writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output video.")






previous_positions = {}
vehicle_data = {}

speed_results = []
violation_results = []


violation_logged = set()

frame_count = 0






window_name = "SPEED AND VIOLATION MONITORING"


display_scale = min(
    MAX_DISPLAY_WIDTH / width,
    MAX_DISPLAY_HEIGHT / height,
    1.0
)

display_width = int(width * display_scale)
display_height = int(height * display_scale)


UI_SCALE = 1.0 / display_scale

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

cv2.resizeWindow(
    window_name,
    display_width,
    display_height
)

print("\nDISPLAY CONFIGURATION")
print("--------------------------------")
print("Display size:", display_width, "x", display_height)
print("UI scale:", round(UI_SCALE, 2))
print("--------------------------------")






try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1


        video_timestamp = (frame_count - 1) / fps





        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=VEHICLE_CLASSES,
            conf=0.4,
            verbose=False
        )

        result = results[0]

        annotated = frame.copy()


        annotated = draw_roi(annotated, roi_points)

        annotated = draw_virtual_lines(
            annotated,
            line_a,
            line_b
        )

        current_violations = 0





        if result.boxes is not None and result.boxes.id is not None:

            track_ids = result.boxes.id.int().cpu().tolist()

            for box, track_id in zip(result.boxes, track_ids):

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                class_id = int(box.cls[0])
                class_name = model.names[class_id]

                current_y = y2


                if track_id not in vehicle_data:

                    vehicle_data[track_id] = {
                        "class": class_name,
                        "line_a": None,
                        "line_b": None,
                        "speed": None,
                        "direction": None,
                        "is_violation": False,
                        "snapshot_path": None
                    }

                data = vehicle_data[track_id]

                previous_y = previous_positions.get(track_id)





                if previous_y is not None:

                    direction = None

                    if current_y > previous_y:
                        direction = "Down"

                    elif current_y < previous_y:
                        direction = "Up"


                    if (
                        direction == "Down"
                        and MOVEMENT_DIRECTION in ("down", "both")
                    ):

                        if (
                            previous_y < line_a <= current_y
                            and data["line_a"] is None
                            and data["line_b"] is None
                        ):

                            data["line_a"] = video_timestamp
                            data["direction"] = "Down"

                        elif (
                            previous_y < line_b <= current_y
                            and data["line_a"] is not None
                            and data["line_b"] is None
                        ):

                            data["line_b"] = video_timestamp


                    elif (
                        direction == "Up"
                        and MOVEMENT_DIRECTION in ("up", "both")
                    ):

                        if (
                            previous_y > line_b >= current_y
                            and data["line_b"] is None
                            and data["line_a"] is None
                        ):

                            data["line_b"] = video_timestamp
                            data["direction"] = "Up"

                        elif (
                            previous_y > line_a >= current_y
                            and data["line_b"] is not None
                            and data["line_a"] is None
                        ):

                            data["line_a"] = video_timestamp

                previous_positions[track_id] = current_y





                if (
                    data["line_a"] is not None
                    and data["line_b"] is not None
                    and data["speed"] is None
                ):

                    time_taken = abs(
                        data["line_b"] - data["line_a"]
                    )

                    if time_taken > 0:

                        speed = (
                            DISTANCE_METERS / time_taken
                        ) * 3.6

                        data["speed"] = speed

                        speed_record = {
                            "Camera_ID": CAMERA_ID,
                            "Vehicle_ID": track_id,
                            "Vehicle_Class": class_name,
                            "Line_A_Time": round(data["line_a"], 3),
                            "Line_B_Time": round(data["line_b"], 3),
                            "Time_Taken": round(time_taken, 3),
                            "Distance_Meters": DISTANCE_METERS,
                            "Direction": data["direction"],
                            "Speed_KMH": round(speed, 2)
                        }

                        speed_results.append(speed_record)

                        print("\n================================")
                        print("VEHICLE SPEED ESTIMATED")
                        print("================================")
                        print("Vehicle ID:", track_id)
                        print("Vehicle:", class_name)
                        print("Time:", round(time_taken, 3), "seconds")
                        print("Distance:", DISTANCE_METERS, "metres")
                        print("Speed:", round(speed, 2), "km/h")
                        print("Direction:", data["direction"])





                        if (
                            speed > SPEED_LIMIT_KMH
                            and track_id not in violation_logged
                        ):

                            data["is_violation"] = True

                            violation_logged.add(track_id)

                            print("\n🚨 OVERSPEEDING DETECTED!")
                            print("Vehicle ID:", track_id)
                            print("Measured speed:", round(speed, 2))
                            print("Speed limit:", SPEED_LIMIT_KMH)





                            evidence_frame = annotated.copy()

                            cv2.rectangle(
                                evidence_frame,
                                (x1, y1),
                                (x2, y2),
                                (0, 0, 255),
                                max(4, int(4 * UI_SCALE))
                            )

                            evidence_label = (
                                f"OVERSPEEDING | ID {track_id} | "
                                f"{speed:.1f} KM/H"
                            )

                            cv2.putText(
                                evidence_frame,
                                evidence_label,
                                (
                                    int(30 * UI_SCALE),
                                    int(60 * UI_SCALE)
                                ),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.2 * UI_SCALE,
                                (0, 0, 255),
                                max(2, int(3 * UI_SCALE))
                            )

                            snapshot_name = (
                                f"violation_{CAMERA_ID}_"
                                f"vehicle_{track_id}_"
                                f"frame_{frame_count}.jpg"
                            )

                            snapshot_file = EVIDENCE_DIR / snapshot_name

                            snapshot_saved = cv2.imwrite(
                                str(snapshot_file),
                                evidence_frame
                            )

                            if not snapshot_saved:

                                print("WARNING: Snapshot could not be saved.")

                                data["is_violation"] = False
                                violation_logged.discard(track_id)

                            else:

                                snapshot_relative_path = (
                                    snapshot_file.relative_to(BASE_DIR).as_posix()
                                )

                                data["snapshot_path"] = snapshot_relative_path





                                event_data = {
                                    "camera_id": CAMERA_ID,
                                    "tracking_id": int(track_id),
                                    "vehicle_class": str(class_name),
                                    "estimated_speed": round(float(speed), 2),
                                    "speed_limit": float(SPEED_LIMIT_KMH),
                                    "direction": str(data["direction"]),
                                    "timestamp": datetime.now(timezone.utc),
                                    "video_timestamp_seconds": round(
                                        video_timestamp, 3
                                    ),
                                    "snapshot_path": snapshot_relative_path,
                                    "violation_type": "overspeeding"
                                }

                                try:

                                    inserted_id = insert_violation(event_data)

                                    if inserted_id:

                                        violation_results.append({
                                            "Camera_ID": CAMERA_ID,
                                            "Vehicle_ID": track_id,
                                            "Vehicle_Class": class_name,
                                            "Estimated_Speed": round(speed, 2),
                                            "Speed_Limit": SPEED_LIMIT_KMH,
                                            "Direction": data["direction"],
                                            "Video_Timestamp": round(
                                                video_timestamp, 3
                                            ),
                                            "Snapshot_Path": snapshot_relative_path,
                                            "MongoDB_ID": inserted_id
                                        })

                                        print("MongoDB event saved!")
                                        print("MongoDB ID:", inserted_id)
                                        print("Snapshot:", snapshot_relative_path)

                                    else:

                                        print("WARNING: MongoDB insertion failed.")
                                        violation_logged.discard(track_id)

                                except Exception as error:

                                    print("MongoDB storage error:", error)
                                    violation_logged.discard(track_id)

                        print("================================\n")





                if data["is_violation"]:

                    label = (
                        f"OVERSPEED | ID {track_id} | "
                        f"{data['speed']:.1f} KM/H"
                    )

                    color = (0, 0, 255)
                    current_violations += 1

                elif data["speed"] is not None:

                    label = (
                        f"ID {track_id} | "
                        f"SPEED {data['speed']:.1f} KM/H"
                    )

                    color = (0, 220, 0)

                elif (
                    data["line_a"] is not None
                    or data["line_b"] is not None
                ):

                    label = f"ID {track_id} | MEASURING"

                    color = (0, 200, 255)

                else:

                    label = f"ID {track_id} | TRACKING"

                    color = (255, 255, 255)

                box_thickness = max(
                    3,
                    int(3 * UI_SCALE)
                )

                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    color,
                    box_thickness
                )

                font = cv2.FONT_HERSHEY_SIMPLEX

                font_scale = 0.9 * UI_SCALE
                thickness = max(2, int(2 * UI_SCALE))

                (text_width, text_height), baseline = cv2.getTextSize(
                    label,
                    font,
                    font_scale,
                    thickness
                )

                label_y = max(
                    y1 - int(15 * UI_SCALE),
                    text_height + int(20 * UI_SCALE)
                )

                cv2.rectangle(
                    annotated,
                    (
                        x1,
                        label_y - text_height - int(12 * UI_SCALE)
                    ),
                    (
                        min(
                            x1 + text_width + int(15 * UI_SCALE),
                            width - 1
                        ),
                        label_y + baseline + int(5 * UI_SCALE)
                    ),
                    color,
                    -1
                )

                cv2.putText(
                    annotated,
                    label,
                    (
                        x1 + int(5 * UI_SCALE),
                        label_y - int(5 * UI_SCALE)
                    ),
                    font,
                    font_scale,
                    (0, 0, 0),
                    thickness
                )





        panel_width = min(
            int(700 * UI_SCALE),
            width - 20
        )

        panel_height = min(
            int(300 * UI_SCALE),
            height - 20
        )

        panel_margin = int(10 * UI_SCALE)

        cv2.rectangle(
            annotated,
            (panel_margin, panel_margin),
            (panel_width, panel_height),
            (15, 15, 15),
            -1
        )

        cv2.rectangle(
            annotated,
            (panel_margin, panel_margin),
            (panel_width, panel_height),
            (0, 255, 255),
            max(2, int(3 * UI_SCALE))
        )

        dashboard_font = cv2.FONT_HERSHEY_SIMPLEX

        dashboard_thickness = max(
            2,
            int(2 * UI_SCALE)
        )


        cv2.putText(
            annotated,
            "GOTISHEEL TRAFFIC MONITORING",
            (
                int(25 * UI_SCALE),
                int(55 * UI_SCALE)
            ),
            dashboard_font,
            0.85 * UI_SCALE,
            (0, 255, 255),
            dashboard_thickness
        )


        cv2.putText(
            annotated,
            f"SPEED LIMIT: {SPEED_LIMIT_KMH:.1f} KM/H",
            (
                int(25 * UI_SCALE),
                int(110 * UI_SCALE)
            ),
            dashboard_font,
            0.75 * UI_SCALE,
            (255, 255, 255),
            dashboard_thickness
        )


        cv2.putText(
            annotated,
            f"VEHICLES MEASURED: {len(speed_results)}",
            (
                int(25 * UI_SCALE),
                int(165 * UI_SCALE)
            ),
            dashboard_font,
            0.75 * UI_SCALE,
            (255, 255, 255),
            dashboard_thickness
        )


        cv2.putText(
            annotated,
            f"OVERSPEED EVENTS: {len(violation_results)}",
            (
                int(25 * UI_SCALE),
                int(220 * UI_SCALE)
            ),
            dashboard_font,
            0.75 * UI_SCALE,
            (0, 0, 255),
            dashboard_thickness
        )


        status_text = (
            "VIOLATION DETECTED"
            if current_violations > 0
            else "MONITORING TRAFFIC"
        )

        status_color = (
            (0, 0, 255)
            if current_violations > 0
            else (0, 255, 0)
        )

        cv2.putText(
            annotated,
            status_text,
            (
                int(25 * UI_SCALE),
                int(275 * UI_SCALE)
            ),
            dashboard_font,
            0.75 * UI_SCALE,
            status_color,
            dashboard_thickness
        )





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

        key = cv2.waitKey(
            max(1, int(1000 / fps))
        ) & 0xFF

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






speed_columns = [
    "Camera_ID",
    "Vehicle_ID",
    "Vehicle_Class",
    "Line_A_Time",
    "Line_B_Time",
    "Time_Taken",
    "Distance_Meters",
    "Direction",
    "Speed_KMH"
]

with open(
    SPEED_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    csv_writer = csv.DictWriter(
        file,
        fieldnames=speed_columns
    )

    csv_writer.writeheader()
    csv_writer.writerows(speed_results)






violation_columns = [
    "Camera_ID",
    "Vehicle_ID",
    "Vehicle_Class",
    "Estimated_Speed",
    "Speed_Limit",
    "Direction",
    "Video_Timestamp",
    "Snapshot_Path",
    "MongoDB_ID"
]

with open(
    VIOLATION_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    csv_writer = csv.DictWriter(
        file,
        fieldnames=violation_columns
    )

    csv_writer.writeheader()
    csv_writer.writerows(violation_results)






print("\n========================================")
print("GOTISHEEL TRAFFIC MONITORING COMPLETED")
print("========================================")

print("Total frames processed:", frame_count)
print("Vehicles measured:", len(speed_results))
print("Overspeeding events:", len(violation_results))

print("\nOUTPUT FILES")
print("----------------------------------------")
print("Processed video:", OUTPUT_VIDEO)
print("Speed report:", SPEED_CSV)
print("Violation report:", VIOLATION_CSV)
print("Evidence folder:", EVIDENCE_DIR)

print("\nMongoDB collection: gotisheel_traffic.violations")

print("========================================")
