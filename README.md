# Vehicle Motion Tracker

CEAM Week 3 explores classical computer vision on a highway traffic clip. This Python project detects moving regions and follows one selected blue car using sparse optical flow.

## Tracking demo

![Green points on a blue car and a yellow trail showing its movement](vehicle_motion.gif)

The green dots are tracked features. The yellow trail shows the estimated motion of the centre of the initial detection box. In the example, the tracker follows the car from frame 100 to frame 147. Its estimated net displacement is 192.1 pixels in the original 1280 × 720 frames.

## How it works

1. Align sampled frames and estimate the background using their median. Compare a frame with that background, reduce shadows, and draw boxes around candidate moving regions.
2. Select the detection box containing the starting point (980, 310). Detect ORB features and compare their descriptors across two frames using Hamming distance. A ratio test filters ambiguous matches.
3. Use Lucas–Kanade optical flow to follow those points. A forward–backward check removes unreliable points. RANSAC estimates the motion from consistent matches and updates the trail.
4. Export the annotated frames as an animated GIF. Tracking ends early when too few reliable points remain.

## Run the example

Download the [Supervisely highway traffic sample](https://github.com/supervisely-ecosystem/static-camera-vehicle-tracking-sample#download). Extract the archive and copy the video from `project/ds0/video/cars.mp4` into a `videos` folder beside the scripts.

With uv installed, open a terminal in the project folder and run:

```sh
uv run --python 3.12 --with opencv-python --with numpy python detect_vehicles_v2.py
uv run --python 3.12 --with opencv-python --with numpy python track_vehicle.py
```

The first command saves a detection preview. The second saves the tracking GIF. To select another vehicle, pass `--start FRAME --point X Y` to the tracking script, using a point inside a detected box in the chosen frame.

## Limitations

In crowded areas the detector can group adjacent vehicles or split a vehicle into several regions. The demo tracks one selected vehicle at a time. Displacement is measured in image pixels; estimating real distances would require camera calibration.
