"""Conservative video-level coaching from validated findings; no new inference."""

def build_coaching_summary(result):
    reps = {r['rep_id']: r for r in result.get('repetitions', [])}
    strengths, priorities = [], []
    findings = {}
    for a in result.get('assessments', []):
        if not a.get('validation', {}).get('valid'):
            continue
        for f in a['validation'].get('findings', []):
            if f.get('validation_passed'):
                findings.setdefault(f['criterion_id'], []).append((a['rep_id'], f))
    def item(title, text, entries, phase='bottom'):
        links, citations = [], {}
        for rid, f in entries:
            t = reps.get(rid, {}).get('timing', {})
            frames = f.get('resolved_evidence', {}).get('frames', [])
            sec = frames[0]['timestamp_ms']/1000 if frames else t.get(phase+'_time')
            if sec is not None:
                links.append({'rep_id':rid,'seconds':sec})
            for c in f.get('resolved_evidence', {}).get('skill_citations', []):
                citations[c['pdf_page']] = c
        return {'title':title,'text':text,'links':links,'citations':list(citations.values())}
    supported = [r for r in reps.values() if r.get('segmentation_validation',{}).get('status')=='supported']
    if supported:
        durations = [r['timing']['duration'] for r in supported]
        strengths.append({'title':'Repeatable movement segments' if len(supported)>1 else 'A complete movement segment', 'text':f'{len(supported)} repetition(s) had supported start, bottom and end estimates. '+('Recorded durations: '+', '.join(f'{d:.2f} s' for d in durations)+'. This describes tempo, not correct form.'), 'links':[{'rep_id':r['rep_id'],'seconds':r['timing']['bottom_time']} for r in supported], 'citations':[]})
    for cid, entries in findings.items():
        for verdict, target in [('meets', strengths), ('does_not_meet', priorities)]:
            for rid,f in entries:
                if f.get('verdict')==verdict:
                    target.append(item(f.get('criterion_name',cid),f.get('feedback') or f.get('explanation',''),[(rid,f)]))
    def measured(cid):
        return [(rid,f) for rid,f in findings.get(cid,[]) if f.get('verdict')=='cannot_assess' and f.get('resolved_evidence',{}).get('measurements')]
    depth = measured('squat_depth')
    if depth:
        vals = [m['value'] for _,f in depth for m in f['resolved_evidence']['measurements'] if m['name']=='depth_proxy']
        detail = 'Estimated hip joint centres were above knee joint centres at the sampled bottoms. ' if vals and all(v<0 for v in vals) else 'Joint-centre estimates are available, but exact anatomical depth is unclear. '
        priorities.append(item('Check your squat depth',detail+'Review whether your hip crease passes below the top of your kneecap. This is a review cue, not a confirmed depth failure.',depth))
    bar = measured('vertical_bar_path')
    if bar:
        priorities.append(item('Review your bar path','Watch the estimated plate trajectory during descent and ascent. Aim for controlled vertical movement; the tracked object identity and camera alignment are not verified.',bar,'start'))
    hip = measured('hip_drive')
    if hip:
        priorities.append(item('Review your hip drive','Watch how your hips and shoulders move as you rise. Focus on upward hip movement rather than lifting the chest alone. The projected landmarks do not establish a technique fault.',hip))
    foot = measured('foot_contact')
    if foot:
        priorities.append(item('Check foot contact','Review the selected frames and check whether your heels stay on the floor. Estimated heel movement alone cannot establish loss of contact.',foot))
    if not priorities:
        priorities.append({'title':'Improve the recording','text':'Record a stationary side view with the entire body, feet and plate visible before drawing technique conclusions.','links':[],'citations':[]})
    n=len(reps); inconclusive=result.get('summary',{}).get('verdict_distribution',{}).get('cannot_assess',0)
    return {'method':'validated_evidence_templates_v1','overall':f'{n} repetition(s) were detected. {inconclusive} technique findings remain inconclusive. Use the review cues below to inspect your movement rather than treating them as confirmed faults.', 'strengths':strengths,'priorities':priorities[:4],'next_set': 'Focus on '+priorities[0]['title'].lower().replace('check your','checking your').replace('review your','reviewing your')+'. Use the linked evidence to guide your review before changing technique.', 'limitations':'2D estimates and selected frames cannot establish every technique criterion. Tracking coverage is not accuracy. This is not a safety certification.'}
