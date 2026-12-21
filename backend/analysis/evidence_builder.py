"""Join existing CV outputs without rerunning inference or grading form."""
from collections import Counter
from .tracking_quality import TrackingQualityEvaluator
from .quality_checks import finite, landmark_quality, plate_usable

def index_frames(records):
    result = {r['frame_id']: r for r in records}
    if len(result) != len(records):
        raise ValueError('Duplicate frame IDs')
    return result

def build_evidence(pose, tracking):
    meta = pose['metadata']
    for key in ('fps','width','height'):
        if meta[key] != tracking[key]:
            raise ValueError(f'Input mismatch: {key}')
    p, b = index_frames(pose['frames']), index_frames(tracking['frames'])
    if not p or p.keys() != b.keys():
        raise ValueError('Pose and tracking frame IDs differ or are empty')
    if any(p[i]['timestamp_ms'] != b[i]['timestamp_ms'] for i in p):
        raise ValueError('Frame timestamps differ')
    side = pose['selected_side']
    if side not in ('left','right'):
        raise ValueError('Invalid selected side')
    warnings = []
    if meta['frame_count'] != len(p):
        warnings.append(f"Metadata reports {meta['frame_count']} frames; {len(p)} records processed. Cause unknown.")
    stats = {r['rep_id']:r for r in tracking['rep_metrics']}
    reps = []
    seen = set()
    for r in tracking['repetitions']:
        rid = r['rep_id']
        if rid in seen: raise ValueError('Duplicate repetition ID')
        seen.add(rid)
        start, bottom, end = (r[k] for k in ('start_frame','bottom_frame','end_frame'))
        if not start <= bottom <= end or any(i not in p for i in range(start,end+1)):
            raise ValueError(f'Invalid frame range for rep {rid}')
        ids = list(range(start,end+1))
        landmarks = p[bottom].get('landmarks') or {}
        quality = {k:landmark_quality(landmarks.get(f'{side}_{k}')) for k in ('shoulder','hip','knee','ankle','heel','foot_index')}
        valid = [i for i in ids if plate_usable(b[i])]
        offsets = [i for i in valid if finite(b[i].get('midfoot_x'))]
        metric_coverage = {k:sum(finite((p[i].get('metrics') or {}).get(k)) for i in ids)/len(ids) for k in ('knee_angle','hip_angle','back_angle','depth_proxy_px','midfoot_x')}
        stored = dict(stats[rid])
        evaluator = TrackingQualityEvaluator()
        initialization = next((b[i].get('initialization') for i in sorted(b) if i <= end and b[i].get('initialization')), None)
        tracking_quality = evaluator.evaluate([b[i] for i in ids], meta['fps'], initialization=initialization, identity_verified=False)
        tracking_quality['measurement_quality'] = evaluator.measurement_quality(stored, tracking_quality)
        stored['quality'] = tracking_quality
        if stored['frames'] != len(ids) or stored['valid_frames'] != len(valid):
            warnings.append(f'Rep {rid}: stored tracking counts differ from frame-level checks')
        reps.append({'rep_id':rid, 'candidate_id':r.get('candidate_id',rid), 'segmentation_validation':r.get('segmentation_validation',{}), 'timing':{k:r[k] for k in ('start_frame','bottom_frame','end_frame','start_time','bottom_time','end_time','duration','descent_duration','ascent_duration')},
            'biomechanics':{k:r[k] for k in ('min_knee_angle','min_hip_angle','min_back_angle','raw_min_knee_angle','raw_min_hip_angle','raw_min_back_angle','bottom_metrics','raw_bottom_metrics')},
            'barbell':{k:v for k,v in stored.items() if k!='rep_id'},
            'bottom_plate':b[bottom], 'quality':{'bottom_landmarks':quality,'raw_metric_coverage':metric_coverage,'plate_coverage':len(valid)/len(ids),'midfoot_coverage':len(offsets)/len(ids),'unavailable_plate_frames':[i for i in ids if i not in valid]},
            'limitations':['2D projected geometry; camera perspective not validated','Plate centre is a barbell-axis proxy','Hip and knee joint centres are not hip crease and patella landmarks','Landmark quality scores and tracking coverage are not accuracy estimates']})
        reps[-1]['limitations'].extend(r.get('segmentation_validation',{}).get('warnings',[]))
    if seen != set(stats): raise ValueError('Repetition metric IDs differ')
    counts = dict(Counter(f.get('status','unknown') for f in b.values()))
    if any(counts.get(k,0)!=v for k,v in tracking['counts'].items()): warnings.append('Stored tracking counts differ from frame records')
    return {'schema_version':'1.0','video':{**meta,'processed_frame_count':len(p),'first_timestamp_ms':p[min(p)]['timestamp_ms'],'last_timestamp_ms':p[max(p)]['timestamp_ms']},'pose':{'selected_side':side,'side_quality_scores':pose.get('side_quality_scores')},'tracking':{'mode':tracking['mode'],'counts':counts,'coverage':sum(plate_usable(f) for f in b.values())/len(b),'tracking_seconds':tracking.get('tracking_seconds'),'tracking_fps':tracking.get('tracking_fps')},'quality_policy':{'landmark_visibility_min':0.6,'landmark_presence_min':0.6,'purpose':'Engineering quality checks only'},'warnings':warnings,'repetition_count':len(reps),'repetitions':reps}
