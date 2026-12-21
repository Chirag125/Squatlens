import math
import cv2


class BarbellTracker:
    """Track plate-centre proxy; scores are detector scores, not probabilities."""
    def __init__(self, detector, interval=10, detection_only=False):
        self.detector = detector
        self.interval = max(1, interval)
        self.detection_only = detection_only
        self.tracker = None
        self.last = None
        self.last_detection = None

    def _initialize(self, frame, p):
        factory = getattr(cv2, 'TrackerCSRT_create', None)
        if factory is None:
            factory = getattr(getattr(cv2, 'legacy', None), 'TrackerCSRT_create', None)
        if factory is None:
            raise RuntimeError('CSRT requires opencv-contrib-python; use --mode detect otherwise')
        h, w = frame.shape[:2]
        x, y, r = p['x'], p['y'], p['radius']
        x1, y1 = max(0, round(x-r)), max(0, round(y-r))
        x2, y2 = min(w, round(x+r)), min(h, round(y+r))
        if x2-x1 < 2 or y2-y1 < 2:
            return None
        tracker = factory()
        ok = tracker.init(frame, (x1, y1, x2-x1, y2-y1))
        return tracker if ok is not False else None

    def _valid(self, p, frame, reference):
        h, w = frame.shape[:2]
        x, y, r = (p[k] for k in ('x','y','radius'))
        if not all(map(math.isfinite, (x,y,r))) or r <= 0:
            return False
        if not (r <= x <= w-r and r <= y <= h-r):
            return False
        if reference:
            if not 0.7 <= r/reference['radius'] <= 1.3:
                return False
            if math.hypot(x-reference['x'], y-reference['y']) > 0.8*reference['radius']:
                return False
        return True

    def update(self, frame, landmarks, side, frame_id):
        predicted = None
        if self.tracker is not None:
            ok, (x,y,w,h) = self.tracker.update(frame)
            if ok:
                p = dict(x=x+w/2, y=y+h/2, radius=(w+h)/4)
                if self._valid(p, frame, self.last):
                    predicted = p
        refresh = (self.detection_only or predicted is None or
                   self.last_detection is None or frame_id-self.last_detection >= self.interval)
        if refresh:
            result = self.detector.detect(frame, landmarks, side) if landmarks else None
            candidate = result.get('best_candidate') if result else None
            # A successful refresh must agree with the recent position, if available.
            reference = predicted or self.last
            if candidate and self._valid(candidate, frame, reference):
                p = {k: float(candidate[k]) for k in ('x','y','radius')}
                self.tracker = None if self.detection_only else self._initialize(frame, p)
                self.last, self.last_detection = p, frame_id
                return dict(**p, status='detected', method='hough_circle', score=float(candidate['score']))
            # Do not silently keep tracking after failed validation. Allow fresh acquisition next frame.
            self.tracker = self.last = self.last_detection = None
            return dict(x=None,y=None,radius=None,status='unavailable',method=None,score=None)
        self.last = predicted
        return dict(**predicted,status='tracked',method='csrt',score=None)
 