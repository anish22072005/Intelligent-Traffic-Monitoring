
import os
import sys
import cv2
import csv
import json
import numpy as np
from ultralytics import YOLO


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

VIDEO_PATH = os.path.join(
    BASE_DIR, "videos", "traffic.mp4"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "yolo11n.pt"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "output"
)

ANNOTATION_PATH = os.path.join(
    OUTPUT_DIR, "ground_truth_annotations.json"
)

REPORT_PATH = os.path.join(
    OUTPUT_DIR, "detection_accuracy_report.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


VEHICLE_CLASSES = [2, 3, 5, 7]
CONFIDENCE_THRESHOLD = 0.40
IOU_THRESHOLD = 0.50

NUMBER_OF_FRAMES = 30

MAX_DISPLAY_WIDTH = 1400
MAX_DISPLAY_HEIGHT = 850

WINDOW_NAME = "Vehicle Ground Truth Annotation"

current_boxes = []
drawing = False
start_point = None
drag_end = None
current_frame = None
display_scale = 1.0


def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection_area = (
        intersection_width * intersection_height
    )

    area1 = (
        (box1[2] - box1[0]) *
        (box1[3] - box1[1])
    )

    area2 = (
        (box2[2] - box2[0]) *
        (box2[3] - box2[1])
    )

    union_area = area1 + area2 - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def mouse_callback(event, x, y, flags, param):

    global drawing
    global start_point
    global drag_end
    global current_boxes
    global current_frame
    global display_scale

    if current_frame is None:
        return

    height, width = current_frame.shape[:2]

    original_x = int(x / display_scale)
    original_y = int(y / display_scale)

    original_x = max(0, min(original_x, width - 1))
    original_y = max(0, min(original_y, height - 1))

    if event == cv2.EVENT_LBUTTONDOWN:

        drawing = True

        start_point = (
            original_x,
            original_y
        )

        drag_end = (
            original_x,
            original_y
        )

    elif event == cv2.EVENT_MOUSEMOVE and drawing:

        drag_end = (
            original_x,
            original_y
        )

    elif event == cv2.EVENT_LBUTTONUP and drawing:

        drawing = False

        end_point = (
            original_x,
            original_y
        )

        if start_point is not None:

            x1 = min(start_point[0], end_point[0])
            y1 = min(start_point[1], end_point[1])

            x2 = max(start_point[0], end_point[0])
            y2 = max(start_point[1], end_point[1])

            if x2 - x1 > 5 and y2 - y1 > 5:

                current_boxes.append([
                    x1, y1, x2, y2
                ])

                print(
                    f"Vehicle annotation added: "
                    f"[{x1}, {y1}, {x2}, {y2}]"
                )

        start_point = None
        drag_end = None


def select_frames():

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError(
            "Cannot open traffic.mp4"
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(
            "Invalid video frame count."
        )

    selected_frames = np.linspace(
        0,
        total_frames - 1,
        min(NUMBER_OF_FRAMES, total_frames),
        dtype=int
    )

    cap.release()

    return selected_frames.tolist()


def annotate_frames(frame_numbers):

    global current_boxes
    global current_frame
    global display_scale
    global drawing
    global start_point
    global drag_end

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError(
            "Cannot open traffic video."
        )

    annotations = []

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    print("\n====================================")
    print("GROUND TRUTH ANNOTATION")
    print("====================================")
    print("Draw rectangles around visible vehicles.")
    print("N = Save frame and continue")
    print("U = Undo last rectangle")
    print("Q = Finish and evaluate saved frames")
    print("====================================\n")

    try:

        for index, frame_number in enumerate(frame_numbers):

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number
            )

            ret, frame = cap.read()

            if not ret:
                print(
                    f"Could not read frame {frame_number}"
                )
                continue

            current_frame = frame.copy()
            current_boxes = []

            drawing = False
            start_point = None
            drag_end = None

            height, width = frame.shape[:2]

            display_scale = min(
                MAX_DISPLAY_WIDTH / width,
                MAX_DISPLAY_HEIGHT / height,
                1.0
            )

            display_width = int(
                width * display_scale
            )

            display_height = int(
                height * display_scale
            )

            cv2.resizeWindow(
                WINDOW_NAME,
                display_width,
                display_height
            )

            cv2.setMouseCallback(
                WINDOW_NAME,
                mouse_callback
            )

            while True:

                display = cv2.resize(
                    current_frame,
                    (display_width, display_height)
                )

                for box in current_boxes:

                    x1, y1, x2, y2 = box

                    p1 = (
                        int(x1 * display_scale),
                        int(y1 * display_scale)
                    )

                    p2 = (
                        int(x2 * display_scale),
                        int(y2 * display_scale)
                    )

                    cv2.rectangle(
                        display,
                        p1,
                        p2,
                        (0, 255, 0),
                        2
                    )

                if drawing and start_point and drag_end:

                    p1 = (
                        int(start_point[0] * display_scale),
                        int(start_point[1] * display_scale)
                    )

                    p2 = (
                        int(drag_end[0] * display_scale),
                        int(drag_end[1] * display_scale)
                    )

                    cv2.rectangle(
                        display,
                        p1,
                        p2,
                        (0, 0, 255),
                        2
                    )

                cv2.putText(
                    display,
                    f"Frame {index + 1}/{len(frame_numbers)}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    display,
                    f"Vehicles: {len(current_boxes)}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    display,
                    "N: Next | U: Undo | Q: Finish",
                    (20, display_height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(
                    WINDOW_NAME,
                    display
                )

                key = cv2.waitKey(20) & 0xFF

                if key == ord("n"):

                    annotations.append({
                        "frame_number": frame_number,
                        "boxes": current_boxes.copy()
                    })

                    print(
                        f"Saved {len(current_boxes)} "
                        f"ground-truth vehicles."
                    )

                    break

                elif key == ord("u"):

                    if current_boxes:

                        current_boxes.pop()

                        print(
                            "Last annotation removed."
                        )

                elif key == ord("q"):

                    print(
                        "\nFinishing annotation and "
                        "evaluating saved frames..."
                    )

                    if current_boxes:

                        annotations.append({
                            "frame_number": frame_number,
                            "boxes": current_boxes.copy()
                        })

                        print(
                            f"Saved {len(current_boxes)} "
                            f"ground-truth vehicles."
                        )

                    return annotations

    finally:

        cap.release()
        cv2.destroyAllWindows()

    return annotations


def save_annotations(annotations):

    with open(
        ANNOTATION_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            annotations,
            file,
            indent=4
        )

    print(
        f"\nGround truth saved at:\n{ANNOTATION_PATH}"
    )


def evaluate_detections(annotations):

    print("\nLoading YOLO11 model...")

    model = YOLO(MODEL_PATH)

    print("Model loaded successfully.")

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        raise RuntimeError(
            "Cannot reopen traffic video."
        )

    report_rows = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    try:

        for index, annotation in enumerate(annotations):

            frame_number = annotation["frame_number"]
            ground_truth_boxes = annotation["boxes"]

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number
            )

            ret, frame = cap.read()

            if not ret:
                print(
                    f"Skipping unreadable frame {frame_number}"
                )
                continue

            results = model.predict(
                frame,
                classes=VEHICLE_CLASSES,
                conf=CONFIDENCE_THRESHOLD,
                verbose=False
            )

            predictions = []

            result = results[0]

            if result.boxes is not None:

                for box in result.boxes:

                    coordinates = (
                        box.xyxy[0]
                        .cpu()
                        .numpy()
                        .astype(int)
                        .tolist()
                    )

                    predictions.append(coordinates)

            possible_matches = []

            for gt_index, gt_box in enumerate(
                ground_truth_boxes
            ):

                for pred_index, pred_box in enumerate(
                    predictions
                ):

                    iou = calculate_iou(
                        gt_box,
                        pred_box
                    )

                    if iou >= IOU_THRESHOLD:

                        possible_matches.append((
                            iou,
                            gt_index,
                            pred_index
                        ))

            possible_matches.sort(
                reverse=True
            )

            matched_gt = set()
            matched_predictions = set()

            for iou, gt_index, pred_index in possible_matches:

                if (
                    gt_index not in matched_gt
                    and pred_index not in matched_predictions
                ):

                    matched_gt.add(gt_index)
                    matched_predictions.add(pred_index)

            tp = len(matched_gt)

            fp = len(predictions) - tp

            fn = len(ground_truth_boxes) - tp

            total_tp += tp
            total_fp += fp
            total_fn += fn

            report_rows.append({
                "Frame": frame_number,
                "Ground_Truth": len(ground_truth_boxes),
                "Predictions": len(predictions),
                "TP": tp,
                "FP": fp,
                "FN": fn
            })

            print(
                f"Frame {index + 1}/{len(annotations)} | "
                f"GT: {len(ground_truth_boxes)} | "
                f"Predictions: {len(predictions)} | "
                f"TP: {tp} | FP: {fp} | FN: {fn}"
            )

    finally:

        cap.release()

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0
        else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0
        else 0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0
    )

    fieldnames = [
        "Frame",
        "Ground_Truth",
        "Predictions",
        "TP",
        "FP",
        "FN",
        "Precision_Percent",
        "Recall_Percent",
        "F1_Score_Percent"
    ]

    with open(
        REPORT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for row in report_rows:

            writer.writerow({
                **row,
                "Precision_Percent": "",
                "Recall_Percent": "",
                "F1_Score_Percent": ""
            })

        writer.writerow({
            "Frame": "OVERALL",
            "Ground_Truth": total_tp + total_fn,
            "Predictions": total_tp + total_fp,
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "Precision_Percent": round(
                precision * 100, 2
            ),
            "Recall_Percent": round(
                recall * 100, 2
            ),
            "F1_Score_Percent": round(
                f1_score * 100, 2
            )
        })

    print("\n======================================")
    print("YOLO11 DETECTION EVALUATION RESULTS")
    print("======================================")

    print(f"Frames evaluated: {len(report_rows)}")

    print(f"True Positives: {total_tp}")
    print(f"False Positives: {total_fp}")
    print(f"False Negatives: {total_fn}")

    print("--------------------------------------")

    print(
        f"Precision: {precision * 100:.2f}%"
    )

    print(
        f"Recall: {recall * 100:.2f}%"
    )

    print(
        f"F1 Score: {f1_score * 100:.2f}%"
    )

    print("--------------------------------------")

    print("Evaluation completed successfully!")

    print(
        f"Report saved at:\n{REPORT_PATH}"
    )

    print("======================================")


def main():

    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_PATH}"
        )

    frame_numbers = select_frames()

    print(
        f"\nSelected {len(frame_numbers)} frames "
        "for manual annotation."
    )

    annotations = annotate_frames(
        frame_numbers
    )

    if not annotations:
        print(
            "\nNo annotations were saved. "
            "Please run the script again."
        )
        return

    save_annotations(annotations)

    evaluate_detections(annotations)


if __name__ == "__main__":

    main()
