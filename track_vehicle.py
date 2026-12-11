"""Follow features on one selected vehicle in the CEAM traffic clip."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from detect_vehicles_v2 import estimate_background, find_vehicle_boxes


def find_start_points(first, second, box):
    """Use ORB descriptors and Hamming matching to choose trackable points."""
    x, y, w, h = box
    mask = np.zeros(first.shape, np.uint8)
    # Stay inside the detection to reduce points on the surrounding road.
    mask[y + h // 8:y + 7 * h // 8, x + w // 8:x + 7 * w // 8] = 255
    orb = cv2.ORB_create(nfeatures=600, fastThreshold=7)
    k1, d1 = orb.detectAndCompute(first, mask)
    search = cv2.dilate(mask, np.ones((19, 19), np.uint8))
    k2, d2 = orb.detectAndCompute(second, search)
    if d1 is None or d2 is None or len(d2) < 2:
        raise ValueError("Too few ORB descriptors in this region.")
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    points = []
    cells = set()
    for pair in matcher.knnMatch(d1, d2, k=2):
        if len(pair) != 2:
            continue
        best, other = pair
        p = np.array(k1[best.queryIdx].pt)
        q = np.array(k2[best.trainIdx].pt)
        cell = tuple((p // 5).astype(int))
        if best.distance < 0.75 * other.distance and np.linalg.norm(p - q) < 20 and cell not in cells:
            cells.add(cell)
            points.append(p)
    if len(points) < 6:
        raise ValueError("Too few reliable matches. Try a larger or more textured vehicle.")
    return np.float32(points).reshape(-1, 1, 2)


def follow(previous, current, points):
    """Reject lost points and those that fail a round trip between frames."""
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if forward is None:
        return None
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None)
    if back is None:
        return None
    valid = (ok.ravel() != 0) & (back_ok.ravel() != 0)
    valid &= np.linalg.norm((points - back).reshape(-1, 2), axis=1) < 1.2
    if valid.sum() < 5:
        return None
    old, new = points[valid], forward[valid]
    transform, inliers = cv2.estimateAffinePartial2D(old, new, method=cv2.RANSAC,
                                                     ransacReprojThreshold=2.5)
    if transform is None or inliers.sum() < 5:
        return None
    return transform, new[inliers.ravel().astype(bool)]


def draw(frame, points, trail, frame_no):
    canvas = frame.copy()
    path = np.int32(np.round(trail))
    cv2.polylines(canvas, [path], False, (0, 210, 255), 5)
    for x, y in points.reshape(-1, 2):
        cv2.circle(canvas, (round(float(x)), round(float(y))), 3, (40, 255, 80), -1)
    cv2.circle(canvas, tuple(path[-1]), 7, (0, 210, 255), -1)
    delta = np.linalg.norm(trail[-1] - trail[0])
    cv2.rectangle(canvas, (0, 0), (590, 56), (24, 24, 24), -1)
    cv2.putText(canvas, f"Car 1   |   Frame {frame_no}   |   {delta:.1f} px", (14, 37),
                cv2.FONT_HERSHEY_SIMPLEX, 0.88, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.resize(canvas, (canvas.shape[1] // 2, canvas.shape[0] // 2),
                      interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="?", default="videos/cars.mp4")
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--point", nargs=2, type=int, default=(980, 310), metavar=("X", "Y"),
                        help="Pixel inside the target vehicle in the starting frame.")
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    video = cv2.VideoCapture(args.video)
    try:
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if args.steps < 1 or not 0 <= args.start < count - 1:
            raise SystemExit("Check the video path, starting frame and tracking duration.")
        fps = video.get(cv2.CAP_PROP_FPS) or 25
        video.set(cv2.CAP_PROP_POS_FRAMES, args.start)
        ok, first = video.read()
        if not ok:
            raise SystemExit("Could not read the starting frame.")
        bg = estimate_background(video, count, first)
        px, py = args.point
        boxes = [b for b in find_vehicle_boxes(first, bg)
                 if b[0] <= px < b[0]+b[2] and b[1] <= py < b[1]+b[3]]
        if not boxes:
            raise SystemExit("Choose a point inside a detected vehicle.")
        box = min(boxes, key=lambda b: b[2] * b[3])
        video.set(cv2.CAP_PROP_POS_FRAMES, args.start + 1)
        ok, frame = video.read()
        if not ok:
            raise SystemExit("Could not read the next frame.")
        previous = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
        points = find_start_points(previous, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), box)
        trail = [np.array([box[0]+box[2]/2, box[1]+box[3]/2])]
        frames = [draw(first, points, trail, args.start)]
        for step in range(1, args.steps + 1):
            current = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            result = follow(previous, current, points)
            if result is None:
                break
            transform, points = result
            trail.append(transform[:, :2] @ trail[-1] + transform[:, 2])
            frames.append(draw(frame, points, trail, args.start + step))
            previous = current
            ok, frame = video.read()
            if not ok:
                break
    finally:
        video.release()
    if len(frames) < 2:
        raise SystemExit("No reliable motion could be measured.")
    output = Path("vehicle_motion.gif")
    animation = cv2.Animation()
    animation.frames = frames
    animation.durations = [max(10, round(1000/fps))] * len(frames)
    animation.loop_count = 0
    if not cv2.imwriteanimation(str(output), animation):
        raise SystemExit("Could not save the GIF.")
    print(f"Saved {output}: {len(frames)} frames, displacement {np.linalg.norm(trail[-1]-trail[0]):.1f} px.")


if __name__ == "__main__":
    main()
