
import cv2

VIDEO_PATH = "videos/traffic.mp4"
WINDOW_NAME = "Day 8 - Traffic Violation Video"

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Could not open videos/traffic.mp4")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

duration = total_frames / fps if fps > 0 else 0

print("\nVIDEO INFORMATION")
print("-----------------")
print("Width:", width)
print("Height:", height)
print("FPS:", fps)
print("Total Frames:", total_frames)
print("Duration:", round(duration, 2), "seconds")
print("\nPress Q or ESC to close the video.")


cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 960, 540)


delay = max(1, int(1000 / fps)) if fps > 0 else 30

while True:
    ret, frame = cap.read()

    if not ret:
        print("Video playback finished.")
        break


    max_width = 960
    max_height = 540

    scale = min(
        max_width / frame.shape[1],
        max_height / frame.shape[0]
    )

    new_width = int(frame.shape[1] * scale)
    new_height = int(frame.shape[0] * scale)

    resized_frame = cv2.resize(
        frame,
        (new_width, new_height)
    )

    cv2.imshow(WINDOW_NAME, resized_frame)

    key = cv2.waitKey(delay) & 0xFF


    if key == ord("q") or key == 27:
        print("Video closed by user.")
        break


    try:
        if cv2.getWindowProperty(
            WINDOW_NAME,
            cv2.WND_PROP_VISIBLE
        ) < 1:
            break
    except cv2.error:
        break

cap.release()
cv2.destroyAllWindows()

print("Video preview closed successfully.")
