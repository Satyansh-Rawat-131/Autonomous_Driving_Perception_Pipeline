import cv2
import numpy as np


class RoadTracker:
    """Tracks the drivable ego-lane corridor and forward path cleanly for both photos and videos."""

    def __init__(self, smoothing: float = 0.65):
        self.smoothing = smoothing
        self.prev_left = None   # (slope, intercept)
        self.prev_right = None  # (slope, intercept)

    def reset(self):
        self.prev_left = None
        self.prev_right = None

    def _isolate_lane_paint(self, frame: np.ndarray) -> np.ndarray:
        """Isolates white and yellow lane paint from gray asphalt."""
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)

        # White lane markings
        white_mask = cv2.inRange(hls, np.array([0, 185, 0]), np.array([180, 255, 255]))
        # Yellow lane markings
        yellow_mask = cv2.inRange(hls, np.array([15, 30, 90]), np.array([35, 220, 255]))

        paint_mask = cv2.bitwise_or(white_mask, yellow_mask)
        kernel = np.ones((3, 3), np.uint8)
        paint_mask = cv2.dilate(paint_mask, kernel, iterations=1)

        blur = cv2.GaussianBlur(paint_mask, (5, 5), 0)
        return cv2.Canny(blur, 50, 150)

    def _smooth_fit(self, current_fit, prev_fit):
        if current_fit is None:
            return prev_fit
        if prev_fit is None:
            return current_fit
        slope = self.smoothing * prev_fit[0] + (1 - self.smoothing) * current_fit[0]
        intercept = self.smoothing * prev_fit[1] + (1 - self.smoothing) * current_fit[1]
        return (slope, intercept)

    def process(self, frame: np.ndarray, is_video: bool = True) -> np.ndarray:
        height, width = frame.shape[:2]
        edges = self._isolate_lane_paint(frame)

        # In dashcam video, crop at 75% to avoid the car hood; in full road photos, go down to 92%
        y_bottom = int(height * 0.75) if is_video else int(height * 0.92)
        # Stop at the road horizon (56% height) so lines never overshoot into the sky
        y_horizon = int(height * 0.56)

        roi_vertices = np.array([[
            (int(width * 0.15), y_bottom),
            (int(width * 0.85), y_bottom),
            (int(width * 0.58), y_horizon),
            (int(width * 0.36), y_horizon),
        ]], dtype=np.int32)

        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, roi_vertices, 255)
        masked_edges = cv2.bitwise_and(edges, mask)

        lines = cv2.HoughLinesP(
            masked_edges,
            rho=2,
            theta=np.pi / 180,
            threshold=25,
            minLineLength=25,
            maxLineGap=160,
        )

        left_fits, left_weights = [], []
        right_fits, right_weights = [], []

        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                length = np.hypot(x2 - x1, y2 - y1)
                intercept = y1 - slope * x1

                x_bot = (y_bottom - intercept) / slope
                x_hor = (y_horizon - intercept) / slope

                # Left lane boundary: slopes down-left (-2.2 to -0.45)
                if -2.2 <= slope <= -0.45 and (width * 0.15) <= x_bot <= (width * 0.52) and (width * 0.35) <= x_hor <= (width * 0.50):
                    left_fits.append((slope, intercept))
                    left_weights.append(length)

                # Right lane boundary: slopes down-right (+0.40 to +2.2)
                elif 0.40 <= slope <= 2.2 and (width * 0.48) <= x_bot <= (width * 0.85) and (width * 0.44) <= x_hor <= (width * 0.60):
                    right_fits.append((slope, intercept))
                    right_weights.append(length)

        curr_left = tuple(np.average(left_fits, axis=0, weights=left_weights)) if left_fits else None
        curr_right = tuple(np.average(right_fits, axis=0, weights=right_weights)) if right_fits else None

        if is_video:
            self.prev_left = self._smooth_fit(curr_left, self.prev_left)
            self.prev_right = self._smooth_fit(curr_right, self.prev_right)
            active_left, active_right = self.prev_left, self.prev_right
        else:
            # No temporal memory needed for static photos
            active_left, active_right = curr_left, curr_right

        def to_endpoints(fit):
            if fit is None:
                return None
            slope, intercept = fit
            x_b = int(np.clip((y_bottom - intercept) / slope, 0, width))
            x_t = int(np.clip((y_horizon - intercept) / slope, 0, width))
            return (x_b, y_bottom), (x_t, y_horizon)

        left_pts = to_endpoints(active_left)
        right_pts = to_endpoints(active_right)

        overlay = frame.copy()
        if left_pts and right_pts:
            # Enforce minimum lane width at the horizon (prevents collapsing into a triangle tip)
            if left_pts[0][0] < right_pts[0][0] - 40 and left_pts[1][0] < right_pts[1][0] - 20:
                road_poly = np.array([[left_pts[0], left_pts[1], right_pts[1], right_pts[0]]], dtype=np.int32)
                cv2.fillPoly(overlay, road_poly, (0, 220, 100))
                frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

                center_bot = (int((left_pts[0][0] + right_pts[0][0]) / 2), y_bottom)
                center_top = (int((left_pts[1][0] + right_pts[1][0]) / 2), y_horizon)
                cv2.arrowedLine(frame, center_bot, center_top, (255, 220, 0), 3, tipLength=0.12)

                lane_center_x = center_bot[0]
                offset_px = (width * 0.50) - lane_center_x
                status = "Centered" if abs(offset_px) < 40 else ("Drifting Right" if offset_px > 0 else "Drifting Left")
                cv2.putText(frame, f"Ego-Lane Path: {status}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if left_pts:
            cv2.line(frame, left_pts[0], left_pts[1], (0, 255, 0), 4)
        if right_pts:
            cv2.line(frame, right_pts[0], right_pts[1], (0, 255, 0), 4)

        return frame


_tracker = RoadTracker(smoothing=0.65)


def reset_tracker():
    _tracker.reset()


def detect_lanes(frame: np.ndarray, is_video: bool = True) -> np.ndarray:
    return _tracker.process(frame, is_video=is_video)
