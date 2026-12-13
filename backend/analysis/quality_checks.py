"""Engineering evidence checks, not squat standards."""
import math

def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

def landmark_quality(point, threshold=0.6):
    point = point or {}
    return {"visibility": point.get("visibility"), "presence": point.get("presence"),
            "in_frame": point.get("in_frame", False),
            "usable": bool(point.get("in_frame") and all(finite(point.get(k)) for k in ('x','y','visibility','presence')) and point['visibility'] >= threshold and point['presence'] >= threshold)}

def plate_usable(frame):
    return frame.get('status') in ('detected','tracked') and all(finite(frame.get(k)) for k in ('x','y','radius')) and frame['radius'] > 0
