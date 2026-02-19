# Real-Time Multi-Object Tracker 

This project implements a robust Multi-Object Tracking (MOT) system designed to identify and track circles and rectangles in a simulated video feed. The system is built to handle occlusions, temporary disappearances, and partial views at the frame boundaries.

![Tracking visualization](tracking_visualization.png)
---

## Architecture Overview

The solution is modularized into three main components:

- **detector.py**: Handles image processing, shape recognition (Circles/Rectangles), and color extraction using OpenCV.
- **tracker.py**: Implements the tracking logic using a Kalman Filter for motion prediction and the Hungarian Algorithm for optimal data association.
- **main.py**: The entry point that orchestrates the video processing loop and generates the output visualization.
- **video_generator.py**: A specialized synthetic generator that creates a controlled environment with dynamic spawning, linear motion models, and intentional "blink" occlusions to stress-test tracking persistence.

---

## Key Technical Features

### 1. Object Detection

The detector uses a combination of:

- **Preprocessing (Gaussian Blur)**
  A Gaussian filter is applied to reduce image noise and smooth edges, ensuring more stable contour extraction.

- **Threshold-based Binarization**  
  Leverages the high contrast between the black background and the objects to isolate potential candidates efficiently.

- **Contour Analysis**  
  Calculates the circularity and the ratio of contour area to its bounding box area to distinguish between circles and rectangles accurately. This last ratio allows us to distinguish between both shapes even when they are seen only partially.

- **Boundary Awareness**  
  Detects if an object is touching the frame edges to trigger the centroid reconstruction logic.

---

### 2. Robust Tracking (Kalman Filter + Hungarian algorithm)

- **Motion Model**  
  Each track maintains a Kalman Filter with a constant velocity model. This allows the system to predict the position of an object even if it disappears for several frames (addressing the 2.5% disappearance requirement).

- **Data Association**  
  The Hungarian Algorithm is used to match detections with existing tracks. The cost matrix considers:

  - **Euclidean Distance**: Proximity between prediction and detection centroids.
  - **Color Consistency (HSV space)**: Comparison of color profiles. HSV is used instead of BGR because it separates intensity (Value) from chromaticity (Hue/Saturation), making the tracker significantly more robust to lighting changes or shadows that might affect raw RGB values.
  - **Shape Constancy**: Hard penalty for switching between different geometric shapes.
- **Configurable Persistence**: The tracker allows fine-tuning how long a track is kept alive without detections.

  **Implementation Tip**: It is recommended to initialize the tracker by defining the maximum time (in seconds) an object can be occluded and multiplying it by the video's FPS:
    ```bash 
    # Example: Allow 3 seconds of occlusion at 30 FPS
    max_missed_frames = max_seconds * fps 
    tracker = MultiObjectTracker(max_missed=max_missed_frames)
    ```

---

### 3. Boundary & Occlusion Handling

- **Centroid Reconstruction**  
  When an object is partially visible at the edges, the tracker calculates the "true" center using the last known full dimensions, preventing the track from drifting toward the visible fragment.

- **Occlusion Detection**  
  The system monitors the area of detections. If a sudden area increase is detected (suggesting a "blob merge"), the tracker ignores the measurement and relies on the Kalman prediction until the objects separate.

- **Track Confirmation**  
  To filter out noise, tracks are only displayed after persisting for at least 3 consecutive frames.

---

## How to Run

### Prerequisites

Ensure you have the required libraries installed:

```bash
pip install opencv-python numpy scipy
```
### Execution
1. Generate the input video using the `video_generator.py`script. 
```bash
python video_generator.py 
```
2. Run the main script:
```bash
python main.py --video sample_video.mp4 --output output_tracking.mp4
```
### Usage of components
#### Object detector
```bash
from detector import ObjectDetector

detector = ObjectDetector()
detections = detector.detect(frame)  # Returns list of dicts with bbox, centroid, shape, color
```

It is also possible to test the detector with the script `test_detector.py`. A window will open showing the bounding boxes and detected labels overlaid on the video. Excute the following command to run it:
  ```bash
  python test_detector.py
  ```

#### Tracker 
  ```bash
  from tracker import MultiObjectTracker

  tracker = MultiObjectTracker(max_missed=90) # Persist for 90 frames (e.g., 3s at 30fps)
  tracks = tracker.update(detections)  # Returns confirmed Track objects
  ```
### Visualization
The output video `output_tracking.mp4` displays:

* **Bounding Boxes**: Reconstructed boxes that follow the object even outside the frame.

* **IDs & Labels**: Persistent unique identifiers and recognized shapes.

* **Trajectory Lines**: The historical path of each object, showing smooth movement even during temporary disappearances.