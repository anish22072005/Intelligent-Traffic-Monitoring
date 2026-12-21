
import cv2

def get_virtual_lines(height):

    line_a = int(height * 0.59)
    line_b = int(height * 0.72)

    return line_a, line_b


def draw_virtual_lines(frame, line_a, line_b):

    width = frame.shape[1]

    cv2.line(
        frame,
        (0, line_a),
        (width, line_a),
        (0, 255, 0),
        4
    )

    cv2.line(
        frame,
        (0, line_b),
        (width, line_b),
        (0, 0, 255),
        4
    )

    cv2.putText(
        frame,
        "LINE A",
        (20, line_a - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        3
    )

    cv2.putText(
        frame,
        "LINE B",
        (20, line_b - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        3
    )

    return frame


def crossed_line(previous_y, current_y, line_y):

    return (
        previous_y < line_y <= current_y
        or
        previous_y > line_y >= current_y
    )
