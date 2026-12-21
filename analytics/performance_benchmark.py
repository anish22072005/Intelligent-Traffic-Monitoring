
import csv
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_PATH = BASE_DIR / "videos" / "traffic.mp4"
MODEL_PATH = BASE_DIR / "yolo11n.pt"

OUTPUT_DIR = BASE_DIR / "output"
REPORT_PATH = OUTPUT_DIR / "performance_benchmark.csv"

VEHICLE_CLASSES = [2, 3, 5, 7]
CONFIDENCE = 0.4

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("\nLoading YOLO11 model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully.")


cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
video_fps = cap.get(cv2.CAP_PROP_FPS)

if video_fps <= 0:
    cap.release()
    raise ValueError("Invalid video FPS.")


frame_count = 0
total_detections = 0

unique_track_ids = set()

processing_times = []

start_time = time.perf_counter()


print("\nStarting performance benchmark...")
print("----------------------------------------")

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_start = time.perf_counter()

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=VEHICLE_CLASSES,
            conf=CONFIDENCE,
            verbose=False
        )

        frame_end = time.perf_counter()

        processing_time = frame_end - frame_start

        processing_times.append(processing_time)

        frame_count += 1

        result = results[0]

        if result.boxes is not None:

            total_detections += len(result.boxes)

            if result.boxes.id is not None:

                track_ids = (
                    result.boxes.id.int().cpu().tolist()
                )

                unique_track_ids.update(track_ids)

        if frame_count % 50 == 0:

            print(
                f"Processed {frame_count}/{total_frames} frames"
            )

finally:

    cap.release()


end_time = time.perf_counter()

total_processing_time = end_time - start_time

if frame_count == 0:
    raise RuntimeError("No video frames were processed.")

processing_times = np.array(processing_times)

average_frame_time = float(np.mean(processing_times))

average_processing_fps = (
    frame_count / total_processing_time
)

average_inference_fps = (
    1 / average_frame_time
    if average_frame_time > 0
    else 0
)

p95_frame_time = float(
    np.percentile(processing_times, 95)
)

maximum_frame_time = float(
    np.max(processing_times)
)

average_detections = (
    total_detections / frame_count
)


print("\n========================================")
print("GOTISHEEL PERFORMANCE BENCHMARK")
print("========================================")

print(f"Video FPS: {video_fps:.2f}")

print(f"Frames processed: {frame_count}")

print(f"Total processing time: {total_processing_time:.2f} seconds")

print(f"Average frame processing time: {average_frame_time * 1000:.2f} ms")

print(f"95th percentile frame time: {p95_frame_time * 1000:.2f} ms")

print(f"Maximum frame processing time: {maximum_frame_time * 1000:.2f} ms")

print(f"Average processing FPS: {average_processing_fps:.2f}")

print(f"Average inference FPS: {average_inference_fps:.2f}")

print(f"Total vehicle detections: {total_detections}")

print(f"Unique tracking IDs: {len(unique_track_ids)}")

print(f"Average detections per frame: {average_detections:.2f}")

print("========================================")


benchmark_data = {
    "Video": VIDEO_PATH.name,
    "Model": MODEL_PATH.name,
    "Video_FPS": round(video_fps, 2),
    "Frames_Processed": frame_count,
    "Total_Processing_Time_Seconds": round(
        total_processing_time, 3
    ),
    "Average_Frame_Time_ms": round(
        average_frame_time * 1000, 2
    ),
    "P95_Frame_Time_ms": round(
        p95_frame_time * 1000, 2
    ),
    "Maximum_Frame_Time_ms": round(
        maximum_frame_time * 1000, 2
    ),
    "Average_Processing_FPS": round(
        average_processing_fps, 2
    ),
    "Average_Inference_FPS": round(
        average_inference_fps, 2
    ),
    "Total_Detections": total_detections,
    "Unique_Tracking_IDs": len(unique_track_ids),
    "Average_Detections_Per_Frame": round(
        average_detections, 2
    )
}

with open(
    REPORT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=benchmark_data.keys()
    )

    writer.writeheader()
    writer.writerow(benchmark_data)


print("\nBenchmark completed successfully!")

print("Report saved at:")
print(REPORT_PATH)
