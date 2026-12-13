import argparse
import json
import time
import math
from pathlib import Path
from collections import Counter, deque
import cv2
from tracking.barbell_detector import BarbellDetector
from tracking.barbell_tracker import BarbellTracker
from analysis.barbell_metrics import summarize_reps

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['hybrid','detect'], default='hybrid')
    parser.add_argument('--interval', type=int, default=10)
    parser.add_argument('--video', type=Path, default=ROOT/'data/squat.mp4')
    parser.add_argument('--pose', type=Path, default=ROOT/'outputs/rep_analysis.json')
    args = parser.parse_args()
    data = json.loads(args.pose.read_text(encoding='utf-8'))
    records = {r['frame_id']:r for r in data['frames']}
    out = ROOT/'outputs'/args.mode
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    w,h = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
    if not math.isfinite(fps) or fps <= 0 or min(w,h)<=0:
        cap.release(); raise RuntimeError('Invalid video metadata')
    writer = cv2.VideoWriter(str(out/'barbell_annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    if not writer.isOpened():
        cap.release(); raise RuntimeError('Cannot create video writer')
    tracker = BarbellTracker(BarbellDetector(), args.interval, args.mode=='detect')
    rows, trail = [], deque(maxlen=max(2,round(fps*2)))
    elapsed = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            i = len(rows)
            record = records.get(i,{})
            t = time.perf_counter()
            p = tracker.update(frame,record.get('landmarks') or {},data['selected_side'],i)
            elapsed += time.perf_counter()-t
            mid = (record.get('metrics') or {}).get('midfoot_x')
            if mid is not None and not math.isfinite(mid): mid = None
            row = dict(frame_id=i,timestamp_ms=record.get('timestamp_ms',round(i*1000/fps)),midfoot_x=mid,**p)
            rows.append(row)
            if p['x'] is not None:
                center = (round(p['x']),round(p['y']))
                color = (0,255,0) if p['status']=='detected' else (0,200,255)
                cv2.circle(frame,center,round(p['radius']),color,2)
                cv2.circle(frame,center,4,color,-1)
                trail.append(center)
                for a,b in zip(trail,list(trail)[1:]): cv2.line(frame,a,b,(255,255,0),2)
            else: trail.clear()
            if mid is not None: cv2.line(frame,(round(mid),0),(round(mid),h-1),(255,0,255),1)
            cv2.putText(frame,f"{i}: {p['status']}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            writer.write(frame)
    finally:
        cap.release(); writer.release()
    if not rows: raise RuntimeError('No decoded frames')
    counts = dict(Counter(r['status'] for r in rows))
    output = dict(mode=args.mode,fps=fps,width=w,height=h,tracking_seconds=elapsed,
        tracking_fps=len(rows)/elapsed if elapsed else None,counts=counts,
        repetitions=data['repetitions'],rep_metrics=summarize_reps(rows,data['repetitions']),frames=rows)
    (out/'barbell_tracking.json').write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:output[k] for k in ('counts','tracking_seconds','tracking_fps','rep_metrics')},indent=2))
    print('Outputs:',out)

if __name__=='__main__': main()
