"""Preview vehicle detections on a recorded fixed-camera traffic clip."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def estimate_background(capture, frame_count, reference):
    """Estimate the empty road by sampling throughout the recording."""
    frames = []
    target = cv2.resize(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5)
    for index in np.linspace(0, frame_count - 1, min(35, frame_count), dtype=int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok:
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5)
            try:
                _, warp = cv2.findTransformECC(target, small, np.eye(2, 3, dtype=np.float32),
                                               cv2.MOTION_AFFINE,
                                               (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 45, 1e-4))
            except cv2.error:
                continue
            warp[:, 2] *= 2
            frames.append(cv2.warpAffine(frame, warp, (reference.shape[1], reference.shape[0]),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
    if not frames:
        raise ValueError("Could not read video frames.")
    return np.median(frames, axis=0).astype(np.uint8)


def find_vehicle_boxes(frame, background):
    difference = cv2.absdiff(frame, background)
    strength = difference.max(axis=2)
    mask = cv2.threshold(cv2.medianBlur(strength, 3), 40, 255, cv2.THRESH_BINARY)[1]
    # Shadows on grey asphalt mainly reduce brightness while preserving colour.
    current = frame.astype(np.float32)
    base = background.astype(np.float32)
    scale = (current * base).sum(axis=2) / ((base * base).sum(axis=2) + 1)
    residual = np.abs(current - scale[:, :, None] * base).max(axis=2)
    shadow = (scale > 0.42) & (scale < 0.95) & (residual < 9)
    mask[shadow] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height = frame.shape[0]
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        # Distant vehicles near the top occupy fewer pixels.
        min_area = 40 + 280 * ((y + h) / height) ** 2
        if cv2.contourArea(contour) >= min_area and w >= 12 + 0.06 * y and h >= 9 + 0.035 * y and w < 4.5 * h:
            boxes.append((x, y, w, h))
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", default="videos/cars.mp4")
    parser.add_argument("--frame", type=int, default=100, help="Zero-based preview frame")
    args = parser.parse_args()
    capture = cv2.VideoCapture(args.video)
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or count < 1:
            raise SystemExit(f"Could not read {args.video}")
        if not 0 <= args.frame < count:
            raise SystemExit(f"Choose a frame between 0 and {count - 1}.")

        capture.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
        ok, frame = capture.read()
        if not ok:
            raise SystemExit("Could not read the preview frame.")
        background = estimate_background(capture, count, frame)
    finally:
        capture.release()

    boxes = find_vehicle_boxes(frame, background)
    for x, y, w, h in boxes:
        cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)
    output = Path("vehicle_detections_v2.jpg")
    if not cv2.imwrite(str(output), frame):
        raise SystemExit("Could not save the preview.")
    print(f"Saved {output} with {len(boxes)} candidate regions.")


if __name__ == "__main__":
    main()
