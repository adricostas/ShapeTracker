import cv2
import argparse
from detector import ObjectDetector
from tracker import MultiObjectTracker
import random


def get_color(track_id):
    random.seed(track_id)
    return (
        random.randint(50, 255),
        random.randint(50, 255),
        random.randint(50, 255),
    )

def draw_tracks(frame, tracks):
    """
       Draw detections and tracks
    """
    for track in tracks:
        color = get_color(track.id)

        if len(track.history) < 2:
            continue

        cx, cy = track.history[-1]

        # Draw bounding box
        x1 = int(cx - track.full_w / 2)
        y1 = int(cy - track.full_h / 2)
        x2 = int(cx + track.full_w / 2)
        y2 = int(cy + track.full_h / 2)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw centroid
        cv2.circle(frame, (cx, cy), 4, color, -1)

        # Draw ID
        cv2.putText(frame, f"ID {track.id}", (x1, y1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw label
        cv2.putText(frame, f"{track.shape}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # Draw trajectory
        for i in range(1, len(track.history)):
            cv2.line(frame, track.history[i - 1], track.history[i], color, 2)            

      

def main(video_path, output_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error opening video file")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    detector = ObjectDetector()
    #Establish the maximum time that an object can be missing as 3 seconds, that is, during 3*fps frames
    tracker = MultiObjectTracker(max_missed= 3*fps) 

    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        #1. Detection phase
        detections = detector.detect(frame)
        #2. Tracking phase (Kalman + Data Association)
        tracks = tracker.update(detections, frame.shape)
        #3. Visualization
        draw_tracks(frame, tracks)
        
        out.write(frame)
        cv2.imshow("Tracking", frame)

        key = cv2.waitKey(1)
        if key == 27:  
            break

        frame_idx += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Processing finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="sample_video.mp4")
    parser.add_argument("--output", type=str, default="output_tracking.mp4")

    args = parser.parse_args()
    main(args.video, args.output)
