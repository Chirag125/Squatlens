import cv2
import numpy as np
from tracking.barbell_detector import BarbellDetector as BaseDetector


class BarbellDetector(BaseDetector):
    def get_roi(self, frame, landmarks, side):
        result = super().get_roi(frame, landmarks, side)
        if result is None:
            return None
        shoulder = landmarks[f"{side}_shoulder"]
        h, w = frame.shape[:2]
        r = result["torso_length"] * 1.65
        x, y = shoulder["x"], shoulder["y"]
        result["roi"] = [max(0, int(x-r)), max(0, int(y-r)),
                         min(w, int(x+r)), min(h, int(y+r))]
        return result

    def generate_candidates(self, frame, roi, torso_length):
        x1, y1, x2, y2 = roi
        crop = frame[y1:y2, x1:x2]
        if not crop.size:
            return []
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 2)
        candidates = []
        # Separate bands allow concentric hypotheses to survive Hough suppression.
        for low, high in ((.20, .55), (.50, .95), (.90, 1.40)):
            lo = max(5, int(low*torso_length))
            hi = min(int(high*torso_length), min(gray.shape)//2)
            if hi <= lo:
                continue
            circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                minDist=max(10, torso_length*.25), param1=100, param2=30,
                minRadius=lo, maxRadius=hi)
            if circles is None:
                continue
            for x, y, r in circles[0]:
                p = dict(x=float(x+x1), y=float(y+y1), radius=float(r))
                if not any(np.hypot(p['x']-q['x'], p['y']-q['y']) < .12*r
                           and abs(r-q['radius']) < .12*r for q in candidates):
                    candidates.append(p)
        return candidates

    def rank_candidates(self, frame, candidates, landmarks, side, torso_length):
        ranked = super().rank_candidates(frame, candidates, landmarks, side, torso_length)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 50, 100)
        dist = cv2.distanceTransform(255-edges, cv2.DIST_L2, 3)
        h, w = gray.shape
        angles = np.linspace(0, 2*np.pi, 72, endpoint=False)
        output = []
        for p in ranked:
            x, y, r = p['x'], p['y'], p['radius']
            if not (r <= x < w-r and r <= y < h-r):
                continue
            xs = np.clip(np.rint(x+r*np.cos(angles)).astype(int), 0, w-1)
            ys = np.clip(np.rint(y+r*np.sin(angles)).astype(int), 0, h-1)
            support = float(np.mean(dist[ys, xs] <= max(2., .035*r)))
            p['edge_support'] = support
            p['features']['edge_support'] = support
            p['score'] = .65*p['score'] + .35*support
            output.append(p)
        return sorted(output, key=lambda p: p['score'], reverse=True)
