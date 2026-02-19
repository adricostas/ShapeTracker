import cv2
import numpy as np


class ObjectDetector:
    def detect(self, frame):
        """
        Detects objects in the frame using color and shape analysis.
        Returns a list of dictionaries containing detection data.
        """
        detections = []
        height, width = frame.shape[:2]

        # Convert to HSV for more robust color extraction and processing
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Enhanced binarization
        _, mask = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)
        
        # Morphological operations to clean noise
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 100:  # Minimum size filter
                continue

            # Bounding box calculation
            x, y, w, h = cv2.boundingRect(cnt)
            
            # --- BOUNDARY DETECTION ---
            margin = 2
            on_edges = {
                "left": x <= margin,
                "right": (x + w) >= (width - margin),
                "top": y <= margin,
                "bottom": (y + h) >= (height - margin)
            }
            is_at_boundary = any(on_edges.values())

            shape = self._classify_shape(cnt, is_at_boundary)
            
            cx = int(x + w / 2)
            cy = int(y + h / 2)

            # Extract mean color in HSV space
            color = self._extract_color(hsv, cnt)

            detections.append({
                "centroid": (cx, cy),
                "bbox": (x, y, w, h),
                "color": color,     
                "shape": shape if shape else "unknown",
                "area": area,
                "is_at_boundary": is_at_boundary,
                "on_edges": on_edges
            })

        return detections

    def _classify_shape(self, contour, is_at_boundary):
        """
        Classifies the shape using Extent and Circularity.
        The 'Extent' (Area / BBox Area) is prioritized as it's more robust
        than vertex counting for both partial and full shapes.
        """
        peri = cv2.arcLength(contour, True)
        if peri == 0: 
            return None

        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        bbox_area = w * h
        if bbox_area == 0: return None
        
        # Extent: Ratio of contour area to its bounding box area.
        # Theoretical: Circle ~0.785, Rectangle ~1.0
        extent = area / bbox_area
        
        # Circularity: (4 * pi * Area) / (Perimeter^2)
        # More sensitive to edge noise than Extent, used as secondary check.
        circularity = 4 * np.pi * area / (peri * peri)

        if extent < 0.85:
            # Secondary check with circularity for non-boundary objects to increase precision
            if not is_at_boundary and circularity < 0.6:
                return "unknown" 
            return "circle"
        else:
            # High extent objects are rectangles/squares
            return "rectangle"

    def _extract_color(self, hsv_frame, contour):
        """
        Extracts the average HSV color within the contour area.
        """
        mask = np.zeros(hsv_frame.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        mean_color = cv2.mean(hsv_frame, mask=mask)[:3]
        return np.array(mean_color, dtype=np.float32)