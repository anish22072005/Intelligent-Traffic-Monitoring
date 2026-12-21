
import cv2
import numpy as np

def get_roi(width, height):

    points = np.array([
        [int(width * 0.08), int(height * 0.50)],
        [int(width * 0.92), int(height * 0.50)],
        [int(width * 0.88), int(height * 0.78)],
        [int(width * 0.12), int(height * 0.78)]
    ], dtype=np.int32)

    return points


def is_inside_roi(point, roi_points):

    result = cv2.pointPolygonTest(
        roi_points,
        (float(point[0]), float(point[1])),
        False
    )

    return result >= 0


def draw_roi(frame, roi_points):

    overlay = frame.copy()

    cv2.fillPoly(
        overlay,
        [roi_points],
        (0, 180, 0)
    )

    frame = cv2.addWeighted(
        overlay, 0.12,
        frame, 0.88,
        0
    )

    cv2.polylines(
        frame,
        [roi_points],
        True,
        (0, 255, 0),
        4
    )

    return frame
