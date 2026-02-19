import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment


class Track:
    def __init__(self, track_id, detection, frame_shape=(1080, 1920)):
        self.id = track_id
        # Initialize Kalman Filter with the first detected centroid
        self.kalman = self._init_kalman(detection["centroid"])
        
        self.frame_h, self.frame_w = frame_shape[:2]

        self.color = detection["color"]
        self.shape = detection["shape"]

        self.history = [detection["centroid"]]
        self.missed_frames = 0
        self.age = 1 
        self.is_confirmed = False 

        # Reference dimensions for occlusion handling and reconstruction
        self.ref_area = detection["area"]
        self.full_w = detection["bbox"][2]
        self.full_h = detection["bbox"][3]
        
        self.is_occluded = False
        # Indicates if the object has been seen fully at least once
        self.dims_locked = not detection.get("is_at_boundary", False)

    def _init_kalman(self, centroid):
        kf = cv2.KalmanFilter(4, 2)
        # Transition matrix for constant velocity model [x, y, vx, vy]
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        
        # Noise parameters tuned for synthetic linear trajectories
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.01
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.1
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        kf.statePost = np.array([[centroid[0]], [centroid[1]], [0], [0]], np.float32)
        return kf

    def predict(self):
        if self.is_occluded or self.missed_frames > 0:
            # Apply slight friction to velocity if in blind prediction mode
            self.kalman.statePost[2] *= 0.95
            self.kalman.statePost[3] *= 0.95
        pred = self.kalman.predict()
        return int(pred[0, 0]), int(pred[1, 0])

    def update(self, detection):
        cx, cy = detection["centroid"]
        is_at_boundary = detection.get("is_at_boundary", False)
        
        # Centroid reconstruction if the object is partially out of bounds
        if is_at_boundary:
            on_edges = detection.get("on_edges", {})
            x, y, w, h = detection["bbox"]
            if on_edges.get("left"): cx = x + w - (self.full_w / 2)
            elif on_edges.get("right"): cx = x + (self.full_w / 2)
            if on_edges.get("top"): cy = y + h - (self.full_h / 2)
            elif on_edges.get("bottom"): cy = y + (self.full_h / 2)

        if not is_at_boundary:
            self.ref_area = detection["area"]
            self.full_w = detection["bbox"][2]
            self.full_h = detection["bbox"][3]
            self.dims_locked = True

        self.kalman.correct(np.array([[np.float32(cx)], [np.float32(cy)]]))
        self.history.append((int(cx), int(cy)))
        self.missed_frames = 0
        self.age += 1
        # Confirm the track after 3 frames of stability
        if self.age >= 3: self.is_confirmed = True
        self.is_occluded = False

    def mark_missed(self, tracks_nearby=None):
        self.missed_frames += 1
        px, py = self.predict()
        self.history.append((px, py))
        
        if self.is_occluded:
            return

        # Occlusion logic: if another confirmed track is near our predicted path
        if tracks_nearby:
            for other in tracks_nearby:
                if other.id == self.id or not other.is_confirmed: 
                    continue
                ox, oy = other.history[-1]
                dist = np.linalg.norm(np.array([px, py]) - np.array(other.history[-1]))
                collision_dist = (self.full_w + other.full_w) * 0.75
                if dist < collision_dist:
                    self.is_occluded = True
                    break

    def should_terminate(self, max_missed):
        px, py = self.history[-1]
        
        # Out of bounds check
        left = px - (self.full_w / 2)
        right = px + (self.full_w / 2)
        top = py - (self.full_h / 2)
        bottom = py + (self.full_h / 2)

        is_fully_out = (right < 0 or left > self.frame_w or 
                        bottom < 0 or top > self.frame_h)
        
        if is_fully_out:
            return self.missed_frames > 1
        
        if self.is_occluded:
            return self.missed_frames > max_missed
            
        return self.missed_frames > 7


class MultiObjectTracker:
    def __init__(self, max_missed=90, dist_threshold=250):
        self.tracks = []
        self.next_id = 0
        self.max_missed = max_missed
        self.dist_threshold = dist_threshold
        self.frame_shape = (1080, 1920)

    def update(self, detections, frame_shape=None):
        if frame_shape is not None:
            self.frame_shape = frame_shape

        predictions = [track.predict() for track in self.tracks]
        
        if len(self.tracks) > 0 and len(detections) > 0:
            cost_matrix = self._compute_cost_matrix(predictions, detections)
            row_idx, col_idx = linear_sum_assignment(cost_matrix)
            matched_tracks, matched_dets = set(), set()

            for r, c in zip(row_idx, col_idx):
                if cost_matrix[r, c] > self.dist_threshold: 
                    continue
                track, det = self.tracks[r], detections[c]

                # Occlusion by fusion handling: Area-based check
                # Sudden massive area increase (merging boxes) shouldn't update the track
                if track.dims_locked and det["area"] > 2.5 * track.ref_area:
                    track.mark_missed(self.tracks)
                    track.is_occluded = True
                else:
                    track.update(det)
                
                matched_tracks.add(r)
                matched_dets.add(c)

            for i, track in enumerate(self.tracks):
                if i not in matched_tracks: 
                    track.mark_missed(self.tracks)
            
            for j, det in enumerate(detections):
                if j not in matched_dets: 
                    # Strict filtering for new tracks
                    if not self._is_redundant_detection(det):
                        self._start_new_track(det)
        else:
            for track in self.tracks: 
                track.mark_missed()
            for det in detections: 
                if not self._is_redundant_detection(det):
                    self._start_new_track(det)

        self.tracks = [t for t in self.tracks if not t.should_terminate(self.max_missed)]
        return [t for t in self.tracks if t.is_confirmed]

    def _calculate_iou(self, bbox1, bbox2):
        """Calculates Intersection over Union (IoU) between two bounding boxes."""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        if inter_area == 0:
            return 0.0
            
        union_area = (w1 * h1) + (w2 * h2) - inter_area
        return inter_area / union_area

    def _is_redundant_detection(self, det):
        """
        Aggressive filtering to prevent ghost IDs when shapes touch.
        """
        det_bbox = det["bbox"]
        dx, dy, dw, dh = det_bbox
        dcx, dcy = det["centroid"]
        
        for track in self.tracks:
            # Predict location for the current frame
            tx, ty = track.history[-1]
            
            # 1. IoU Check
            track_bbox = [int(tx - track.full_w/2), int(ty - track.full_h/2), 
                          int(track.full_w), int(track.full_h)]
            iou = self._calculate_iou(det_bbox, track_bbox)
            if iou > 0.3: return True
                
            # 2. Point-in-box Check (Aggressive)
            # If the center of the NEW detection is inside the box of an OLD track, ignore it.
            # This handles cases where a corner-merge creates a box that 'swallows' an ID.
            if (track_bbox[0] <= dcx <= track_bbox[0] + track_bbox[2]) and \
               (track_bbox[1] <= dcy <= track_bbox[1] + track_bbox[3]):
                return True

            # 3. Area/Container Check
            if (dx <= tx <= dx + dw) and (dy <= ty <= dy + dh):
                if det["area"] > 1.7 * track.ref_area:
                    return True

        return False

    def _start_new_track(self, detection):
        # Increased strictness for area and shape
        if detection["area"] > 50000: return 
        if detection["shape"] == "unknown": return
        
        # Don't spawn if too close to an existing track's history
        for track in self.tracks:
            dist = np.linalg.norm(np.array(detection["centroid"]) - np.array(track.history[-1]))
            if dist < 60: return

        self.tracks.append(Track(self.next_id, detection, self.frame_shape))
        self.next_id += 1

    def _compute_cost_matrix(self, predictions, detections):
        costs = np.zeros((len(predictions), len(detections)), dtype=np.float32)
        for i, (px, py) in enumerate(predictions):
            track = self.tracks[i]
            for j, det in enumerate(detections):
                dist = np.linalg.norm(np.array([px, py]) - np.array(det["centroid"]))
                
                # Appearance cost
                h_dist = abs(track.color[0] - det["color"][0])
                h_dist = min(h_dist, 180 - h_dist)                 
                color_dist = (h_dist * 4.0) + (abs(track.color[1] - det["color"][1]) * 0.5)
                shape_penalty = 0 if det["shape"] == track.shape else 200
                
                # We give more weight to color and shape to avoid switching IDs
                costs[i, j] = dist + (color_dist * 0.6) + shape_penalty
        return costs