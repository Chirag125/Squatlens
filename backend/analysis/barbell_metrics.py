import math


def summarize_reps(frames, repetitions):
    results = []
    for rep in repetitions:
        rows = [f for f in frames if rep['start_frame'] <= f['frame_id'] <= rep['end_frame']]
        valid = [f for f in rows if f['x'] is not None]
        offsets = [f['x']-f['midfoot_x'] for f in valid if f['midfoot_x'] is not None]
        by_id = {f['frame_id']: f for f in valid}
        start, bottom = (by_id.get(rep[k]) for k in ('start_frame','bottom_frame'))
        results.append(dict(rep_id=rep['rep_id'], frames=len(rows), valid_frames=len(valid),
            coverage=len(valid)/len(rows) if rows else 0,
            horizontal_range_px=max(f['x'] for f in valid)-min(f['x'] for f in valid) if valid else None,
            descent_vertical_px=bottom['y']-start['y'] if start and bottom else None,
            descent_horizontal_px=bottom['x']-start['x'] if start and bottom else None,
            midfoot_coverage=len(offsets)/len(rows) if rows else 0,
            midfoot_rmse_px=math.sqrt(sum(x*x for x in offsets)/len(offsets)) if offsets else None,
            max_abs_midfoot_offset_px=max(map(abs, offsets)) if offsets else None))
    return results