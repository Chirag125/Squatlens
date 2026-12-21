from tracking.barbell_tracker import BarbellTracker as BaseTracker
from tracking.plate_initializer import PlateInitializer


class BarbellTracker(BaseTracker):
    def __init__(self, detector, interval=10, detection_only=False):
        super().__init__(detector, interval, detection_only)
        self.initializer = PlateInitializer(min_score=detector.min_score)
        self.initialization = None

    def update(self, frame, landmarks, side, frame_id):
        predicted, prediction_reason = (None, "detection_only")
        if not self.detection_only and self.radius_anchor is not None:
            predicted, prediction_reason = self.predict(frame, frame_id)
        refresh = (self.radius_anchor is None or self.detection_only
                   or predicted is None or self.last_refresh_attempt is None
                   or frame_id-self.last_refresh_attempt >= self.interval)
        if refresh:
            self.last_refresh_attempt = frame_id
            result = self.detector.detect(frame, landmarks, side) if landmarks else None
            candidates = [p for p in (result or {}).get('candidates', [])
                          if p['score'] >= self.detector.min_score
                          and self.validate_geometry(p, frame)[0]]
            if self.radius_anchor is None:
                init = self.initializer.update(candidates, frame_id)
                if init['status'] != 'confirmed':
                    row = self.mark_unavailable(init['reason'])
                    row['hypothesis_count'] = len(init['hypotheses'])
                    return row
                candidate = init['candidate']
                anchor = init['radius_anchor']
                if not self.MIN_ANCHOR_RADIUS_RATIO <= candidate['radius']/anchor <= self.MAX_ANCHOR_RADIUS_RATIO:
                    return self.mark_unavailable('initial_anchor_mismatch')
                self.radius_anchor = anchor
                self.initialization = dict(frame_id=frame_id, hits=init['confirmation_hits'],
                                           score=init['hypothesis_score'])
                row = self.accept_detection(candidate, frame, frame_id)
                row['initialization'] = self.initialization
                row['quality_reason'] = 'multi_frame_support'
                return row
            compatible = [p for p in candidates if self.validate_detection(p, frame, frame_id, predicted)[0]]
            candidate = self.detector.select_candidate(compatible)
            if candidate is not None:
                return self.accept_detection(candidate, frame, frame_id)
            if candidates and not compatible:
                return self.mark_unavailable('no_compatible_candidate')
            if len(compatible) > 1:
                return self.mark_unavailable('ambiguous_refresh')
        if predicted is not None and self.last_detection is not None:
            if frame_id-self.last_detection < self.interval*self.MAX_UNCONFIRMED_INTERVALS:
                return self.accept_prediction(predicted, frame_id,
                    'refresh_missed_prediction_retained' if refresh else 'validated_prediction')
            return self.mark_unavailable('detection_confirmation_expired')
        return self.mark_unavailable(prediction_reason or 'detection_unavailable')
