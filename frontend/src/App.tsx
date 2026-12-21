import { useEffect, useRef, useState } from 'react';
import type { ChangeEvent, FormEvent } from 'react';
import './App.css';

const API = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const LAST_JOB = 'squatlens:lastCompletedJob';
type Mode = 'quick' | 'detailed' | 'full';
type Tab = 'overview' | 'coach' | 'details';
type Verdict = 'meets' | 'does_not_meet' | 'cannot_assess';
type LinkPoint = { rep_id: number; seconds: number };
type Citation = { pdf_page: number; reference_page: number | string };
type Note = { title: string; text: string; kind: string; links: LinkPoint[]; citations: Citation[] };
type Criterion = { id: string; title: string; status: string; text: string; standard?: string; links: LinkPoint[]; citations: Citation[]; rep_findings: {rep_id: number; verdict: Verdict}[] };
type MovementCheck = {id: string; title: string; status: 'in_target'|'review'|'unavailable'|'estimated_only'; target: string; value: string|null; detail: string; suggestion: string; limitation: string; seconds: number|null};
type MovementRep = {rep_id: number; score: number|null; status: 'passed'|'needs_review'|'insufficient'; reason: string; assessed: number; passed: number; total: number; checks: MovementCheck[]};
type MovementScore = {score: number|null; status: 'passed'|'needs_review'|'insufficient'; message: string; threshold: number; assessed_checks: number; total_checks: number; repetitions: MovementRep[]; notice: string; limits: Record<string,number>};
type Report = {
  movement_score?: MovementScore;
  headline: string; tone: string; summary: string; repetitions: number; supported_repetitions: number;
  checks: { meets: number; needs_attention: number; unconfirmed: number; total: number; coverage: number; pass_rate: number | null };
  strengths: Note[]; priorities: Note[]; review_cues: Note[]; next_set: string; criteria: Criterion[];
  consistency: {name: string; value: number; unit: string; limit: number; within: boolean}[];
  thresholds: Record<string, number>; limitations: string;
};
type Repetition = {rep_id: number; timing: {start_time: number; bottom_time: number; end_time: number; duration: number}; segmentation_validation?: {status?: string; warnings?: string[]}; biomechanics?: {bottom_metrics?: Record<string, number>} };
type Finding = {criterion_id: string; criterion_name: string; verdict: Verdict; standard?: string; explanation?: string; feedback?: string; confidence?: string; evidence_basis?: string; validation_passed?: boolean; uncertainties?: string[]; resolved_evidence?: {measurements?: {name: string; value: unknown; unit: string; interpretation: string}[]; frames?: {frame_id: number; timestamp_ms: number}[]; skill_citations?: Citation[]; retrieved_passage_citations?: Citation[]} | null };
type Result = {job_id: string; video_url?: string; consumer_report?: Report; repetitions: Repetition[]; configuration?: {analysis_mode?: Mode; reference_assessment?: string}; summary?: {tracking_counts?: Record<string, number>}; statistics?: {total_seconds?: number; stage_timings?: Record<string, number>}; tracking_identity_verified?: boolean; warnings?: string[]; excluded_candidates?: unknown[]; assessments?: {rep_id: number; validation?: {valid: boolean; findings: Finding[]}}[]};
type Health = {status: string; max_size_bytes: number; max_duration_seconds: number; extensions: string[]};
type Job = {job_id: string; status: string; stage?: string; progress?: number; message?: string; error?: string};
type CoachAnswer = {answer: string; topic: string; rep_id: number | null; method: 'local_ai_routed' | 'evidence_summary'; notice?: string | null; citations: Citation[]; links: LinkPoint[]};
type Message = {question: string; response?: CoachAnswer; error?: string};
const fmt = (x: unknown, digits = 1) => typeof x === 'number' && Number.isFinite(x) ? x.toFixed(digits) : '-';
const human = (x: string) => x.replace(/_/g, ' ');
const stateLabel: Record<string, string> = { looks_good: 'Looks good', partly_checked: 'Partly checked', needs_attention: 'Needs review', review: 'Check in video', not_checked: 'Not confirmed' };
const verdictLabel: Record<Verdict, string> = {meets: 'Meets reference', does_not_meet: 'Needs review', cannot_assess: 'Not confirmed'};
const modeLabel: Record<Mode, string> = {quick: 'Fast score', detailed: 'Visual review', full: 'Full AI review'};
const stepLabels: Record<string, string> = {
  queued: 'Waiting to start', validating_video: 'Checking your video', pose_estimation: 'Reading body movement',
  repetition_analysis: 'Finding your repetitions', barbell_tracking: 'Following the weight plate',
  evidence_construction: 'Checking movement', temporal_analysis: 'Reviewing your movement',
  keyframe_extraction: 'Finding key moments', retrieval: 'Checking the squat reference',
  assessment: 'Preparing your feedback', validation: 'Checking the results', saving_results: 'Saving your review',
  encoding_video: 'Preparing your playback', completed: 'Review ready'
};
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(API + path, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === 'string' ? body.detail : 'Request failed (' + response.status + ').');
  }
  return response.json() as Promise<T>;
}
function previousJob(): string { try { return localStorage.getItem(LAST_JOB) || ''; } catch { return ''; } }
function setLastJob(id: string) { try { localStorage.setItem(LAST_JOB, id); } catch { /* storage may be disabled */ } }
function SourceLinks({ citations }: {citations: Citation[]}) {
  const unique = Array.from(new Map(citations.map(c => [c.pdf_page, c])).values());
  return unique.length ? <div className="source-links">{unique.map(c => <a key={c.pdf_page} href={API + '/api/reference#page=' + c.pdf_page} target="_blank" rel="noreferrer">Ref. page {c.reference_page}</a>)}</div> : null;
}
function Moments({links, jump}: {links: LinkPoint[]; jump: (l: LinkPoint) => void}) {
  return links.length ? <div className="moments">{links.map((l,i) => <button key={l.rep_id + '-' + l.seconds + '-' + i} className="moment" onClick={() => jump(l)}>Rep {l.rep_id} <span>{fmt(l.seconds)}s</span></button>)}</div> : null;
}
function NoteCard({note, jump}: {note: Note; jump: (l: LinkPoint) => void}) {
  return <div className={'note ' + note.kind}><strong>{note.title}</strong><p>{note.text}</p><Moments links={note.links} jump={jump}/><SourceLinks citations={note.citations}/></div>;
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [file, setFile] = useState<File | null>(null), [preview, setPreview] = useState('');
  const [job, setJob] = useState<Job | null>(null), [result, setResult] = useState<Result | null>(null);
  const [mode, setMode] = useState<Mode>('quick'), [busy, setBusy] = useState(false), [upload, setUpload] = useState(0);
  const [error, setError] = useState(''), [tab, setTab] = useState<Tab>('overview');
  const [rep, setRep] = useState(1), [time, setTime] = useState(0), [filter, setFilter] = useState('all');
  const [question, setQuestion] = useState(''), [messages, setMessages] = useState<Message[]>([]);
  const [asking, setAsking] = useState(false), [useAI, setUseAI] = useState(false);
  const [lastJob, setLast] = useState(previousJob), [existingJob, setExistingJob] = useState(''), [skill, setSkill] = useState<unknown>(null), [skillError, setSkillError] = useState('');
  const video = useRef<HTMLVideoElement>(null), uploadInput = useRef<HTMLInputElement>(null), lastSeek = useRef<number | null>(null);
  const chatEnd = useRef<HTMLDivElement>(null);
  const chatGeneration = useRef(0);
  useEffect(() => {
    request<Health>('/api/health').then(setHealth).catch(() => setError('Cannot connect to SquatLens. Start the backend on port 8000.'));
  }, []);
  useEffect(() => {
    if (!file) { setPreview(''); return; }
    const url = URL.createObjectURL(file); setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  useEffect(() => {
    if (tab === 'coach' && messages.length) chatEnd.current?.scrollIntoView({behavior:'smooth', block:'nearest'});
  }, [messages, tab, asking]);

  function choose(candidate?: File) {
    if (!candidate || busy) return;
    setError('');
    const allowed = health?.extensions ?? ['.mp4','.mov','.avi','.webm'];
    const extension = candidate.name.slice(candidate.name.lastIndexOf('.')).toLowerCase();
    if (!allowed.includes(extension) || candidate.size > (health?.max_size_bytes ?? 104857600) || !candidate.size) {
      setError('Choose a nonempty MP4, MOV, AVI or WEBM file under the upload limit.'); return;
    }
    setFile(candidate);
  }
  function showResult(data: Result) {
    setResult(data); setRep(data.repetitions[0]?.rep_id ?? 1); setTab('overview'); setTime(0); lastSeek.current = null;
    setMessages([]); setQuestion(''); setFilter('all'); setLastJob(data.job_id); setLast(data.job_id);
  }
  async function start() {
    if (!file || busy) return;
    setBusy(true); setError(''); setResult(null); setJob(null); setUpload(0);
    try {
      const body = new FormData(); body.append('file', file); body.append('analysis_mode', mode);
      const created = await new Promise<Job>((resolve, reject) => {
        const x = new XMLHttpRequest(); x.open('POST', API + '/api/analyze'); x.timeout = 120000;
        x.upload.onprogress = e => { if(e.lengthComputable) setUpload(Math.round(100 * e.loaded / e.total)); };
        x.onload = () => { try { const data = JSON.parse(x.responseText); if (x.status >= 200 && x.status < 300) resolve(data); else reject(new Error(typeof data.detail === 'string' ? data.detail : 'Upload failed.')); } catch(e) { reject(e); } };
        x.onerror = () => reject(new Error('Upload connection failed.')); x.ontimeout = () => reject(new Error('Upload timed out.')); x.send(body);
      });
      setJob(created);
      for (;;) {
        const status = await request<Job>('/api/jobs/' + created.job_id); setJob(status);
        if(status.status === 'failed') throw new Error(status.error || status.message || 'Analysis failed.');
        if(status.status === 'completed') { showResult(await request<Result>('/api/results/' + created.job_id)); break; }
        await new Promise(r => setTimeout(r, 1250));
      }
    } catch(e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(false); }
  }
  async function reopen(id: string) {
    if (busy) return;
    id = id.trim().toLowerCase();
    if (!/^[0-9a-f]{32}$/.test(id)) { setError('Enter a valid 32-character analysis ID.'); return; }
    setBusy(true); setError('');
    try { showResult(await request<Result>('/api/results/' + id)); }
    catch { setError('The previous analysis could not be opened. It may have been removed from this computer.'); }
    finally { setBusy(false); }
  }
  function reset() {
    chatGeneration.current += 1; setAsking(false); setResult(null); setFile(null); setJob(null); setError(''); setMessages([]); setQuestion('');
  }
  function seek(t: number) {
    if (!Number.isFinite(t)) return;
    const player = video.current;
    if (player && player.readyState > 0) { player.currentTime = Math.max(0, Math.min(t, player.duration || t)); player.pause(); setTime(player.currentTime); }
    else lastSeek.current = t;
  }
  function jump(l: LinkPoint) { setRep(l.rep_id); seek(l.seconds); video.current?.scrollIntoView({behavior:'smooth', block:'center'}); }
  async function ask(input: string) {
    const q = input.trim(); if (!q || !result || asking) return;
    const token = chatGeneration.current;
    const previous = [...messages].reverse().find(m => m.response)?.response;
    setAsking(true); setQuestion(''); setMessages(m => [...m, {question:q}]);
    try {
      const response = await request<CoachAnswer>('/api/jobs/' + result.job_id + '/chat', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({question:q, use_ai:useAI, previous_topic:previous?.topic || null, previous_rep:previous?.rep_id ?? null})});
      if(token === chatGeneration.current) setMessages(m => [...m.slice(0,-1), {question:q,response}]);
    } catch(e) {
      if(token === chatGeneration.current) setMessages(m => [...m.slice(0,-1), {question:q,error:e instanceof Error ? e.message : String(e)}]);
    } finally { if(token === chatGeneration.current) setAsking(false); }
  }
  async function inspectSkill() {
    setSkillError('');
    try { setSkill(await request<unknown>('/api/skills')); } catch(e) { setSkillError(String(e)); }
  }
  const report = result?.consumer_report;
  const movement = report?.movement_score;
  const scoredRep = movement?.repetitions.find(r=>r.rep_id===rep);
  const current = result?.repetitions.find(r => r.rep_id === rep);
  const assessment = result?.assessments?.find(a => a.rep_id === rep)?.validation;
  const findings = assessment?.findings ?? [];
  const counts = result?.summary?.tracking_counts;
  const coverage = counts ? ((counts.detected || 0) + (counts.tracked || 0)) / Math.max(1, (counts.detected || 0) + (counts.tracked || 0) + (counts.unavailable || 0)) * 100 : null;

  return <>
    <header className="topbar"><div className="nav-inner"><button className="brand" onClick={() => { if(!busy) reset(); }} aria-label="SquatLens home"><span className="brand-icon" aria-hidden="true"><i/><i/><i/></span>SquatLens<span className="brand-ai">AI</span></button><div className="nav-actions"><span className={'connection '+(health?'online':'')}><span/>{health ? 'Ready' : 'Backend offline'}</span>{result && <button className="outline" onClick={reset}>New analysis</button>}</div></div></header>
    <main>
      {error && <div className="error" role="alert">{error}<button onClick={() => setError('')}>Dismiss</button></div>}
      {!result ? <>
        <div className="intro"><h1>Train with intention.<br/><span>Squat with feedback.</span></h1><p>Upload your squat video and see what went well, what to review, and what to focus on next.</p></div>
        <div className="upload-layout">
          <section className="panel upload-panel"><div className="section-head"><h2>Analyze your squat</h2>{lastJob && <button className="text-btn" disabled={busy} onClick={()=>void reopen(lastJob)}>Open last review</button>}</div>
            <div className="drop" onDragOver={e => e.preventDefault()} onDrop={e=>{e.preventDefault();choose(e.dataTransfer.files[0]);}}>
              <div className="upload-symbol" aria-hidden="true">+</div><strong>{file ? file.name : 'Drop your video here'}</strong><small>{file ? (file.size / 1048576).toFixed(1)+' MB' : 'MP4, MOV, AVI or WEBM'}</small>
              <input ref={uploadInput} type="file" accept=".mp4,.mov,.avi,.webm" disabled={busy} onChange={(e:ChangeEvent<HTMLInputElement>)=>choose(e.target.files?.[0])} hidden/>
              <button className="outline" disabled={busy} onClick={()=>uploadInput.current?.click()}>{file ? 'Choose another video' : 'Browse files'}</button><small>Up to {Math.round((health?.max_size_bytes ?? 104857600)/1048576)} MB / {health?.max_duration_seconds ?? 60} seconds</small>
            </div>
            {preview && <video className="preview" src={preview} controls muted playsInline/>}
            <details className="settings"><summary>Analysis options <span>{modeLabel[mode]}</span></summary><label htmlFor="mode-select">Review mode</label><select id="mode-select" disabled={busy} value={mode} onChange={e=>setMode(e.target.value as Mode)}><option value="quick">Fast score - recommended</option><option value="detailed">Detailed - adds visual AI</option><option value="full">Full - visual AI and reasoning</option></select><p className="muted">{mode === 'quick' ? 'Pose and barbell tracking, then a fast movement score. No document search or generative inference.' : mode === 'detailed' ? 'Adds a review of selected video frames by the local vision model. May take longer.' : 'Includes additional model reasoning. Slowest option, and uncertain evidence can still remain uncertain.'}</p></details>
            <button className="primary" disabled={!file || busy || !health} onClick={start}>{busy ? 'Working on your review...' : 'Analyze my squat'}</button>
            <details className="existing-review"><summary>Open an existing analysis</summary><form className="chat-form" onSubmit={e=>{e.preventDefault();void reopen(existingJob);}}><label className="sr-only" htmlFor="existing-job">Analysis ID</label><input id="existing-job" value={existingJob} onChange={e=>setExistingJob(e.target.value)} placeholder="Paste a previous job ID" maxLength={32} disabled={busy}/><button type="submit" disabled={busy||!existingJob.trim()}>Open</button></form><small>Reuse a completed local job without analyzing the video again.</small></details>
            {busy && <div className="progress-block" aria-live="polite"><div><strong>{job ? stepLabels[job.stage || 'queued'] || 'Analyzing your video' : 'Preparing video'}</strong><span>{job?.progress ?? upload}%</span></div><progress max={100} value={job?.progress ?? upload}/><small>Keep this page open while the review runs.</small></div>}
          </section>
          <section className="panel guide"><h2>Get the best feedback</h2><p>A clear recording makes a more useful review.</p>
            <div className="guide-row"><span aria-hidden="true">+</span><div><strong>Film from the side</strong><p>Use a stationary camera with the whole body and weight plate in frame.</p></div></div>
            <div className="guide-row"><span aria-hidden="true">+</span><div><strong>Capture complete reps</strong><p>Keep your feet visible, including the start and finish of each squat.</p></div></div>
            <div className="guide-row"><span aria-hidden="true">+</span><div><strong>Use good lighting</strong><p>Avoid objects blocking your hips, knees and heels.</p></div></div>
            <div className="subtle">Designed for low-bar back squats. The supplied squat reference is preserved; the fast score uses separate provisional movement targets. <a href={API+'/api/reference'} target="_blank" rel="noreferrer">View reference</a></div>
          </section>
        </div>
      </> : <>
        <div className="result-heading"><div><span className="kicker">YOUR SESSION</span><h1>Squat review</h1><p>{result.repetitions.length} {result.repetitions.length === 1 ? 'rep' : 'reps'} detected{result.configuration?.analysis_mode ? ' / '+modeLabel[result.configuration.analysis_mode] : ''}</p></div><a className="text-btn" href={API+'/api/reference'} target="_blank" rel="noreferrer">Squat reference</a></div>
        {!report ? <div className="error">The backend did not return the consumer report. Install the matching backend update and restart Uvicorn.</div> : <>
        <section className={'hero '+report.tone}><div><h2>{report.headline}</h2><p>{report.summary}</p></div><div className="hero-stat"><strong>{movement?.score != null ? fmt(movement.score,0)+'/100' : movement ? 'Not scored' : report.repetitions}</strong><span>{movement ? 'MVP movement score' : 'Reps detected'}</span></div></section>
        <div className="results-layout">
          <aside className="panel video-panel"><h2>Your recording</h2><video ref={video} src={API+'/api/videos/'+result.job_id} controls playsInline onLoadedMetadata={()=>{if(lastSeek.current !== null){seek(lastSeek.current);lastSeek.current=null;}}} onTimeUpdate={e=>setTime(e.currentTarget.currentTime)} onError={()=>setError('Annotated video could not be played. Check the video endpoint.')}/>
            <div className="play-meta"><span>Annotated playback</span><strong>{fmt(time)}s</strong></div>
            <div className="moments">{result.repetitions.map(r=><button key={r.rep_id} className={'moment '+(rep===r.rep_id?'selected':'')} onClick={()=>jump({rep_id:r.rep_id,seconds:r.timing.bottom_time})}>Rep {r.rep_id}<span>{fmt(r.timing.bottom_time)}s</span></button>)}</div>
            {current && <div className="phase-buttons">{(['start_time','bottom_time','end_time'] as const).map(p=><button key={p} onClick={()=>seek(current.timing[p])}>{p.split('_')[0]}</button>)}</div>}
            <details><summary>About the overlay</summary><p>Green: estimated body landmarks. Cyan: estimated plate path. Magenta: projected midfoot. {result.tracking_identity_verified?'Plate identity is marked verified.':'Plate identity is not independently verified; the path may be incorrect.'}</p></details>
            <a className="text-btn" href={API+'/api/videos/'+result.job_id} target="_blank" rel="noreferrer">Open annotated video</a>
          </aside>
          <div className="result-content">
            <div className="tabs" role="group" aria-label="Review sections"><button className={tab==='overview'?'active':''} onClick={()=>setTab('overview')}>Overview</button><button className={tab==='coach'?'active':''} onClick={()=>setTab('coach')}>AI Coach</button><button className={tab==='details'?'active':''} onClick={()=>setTab('details')}>Details</button></div>
            {tab==='overview' && <>
              {movement && <section className="panel movement-panel">
                <div className="section-head"><h2>Movement score</h2><span className={'status '+(movement.status==='passed'?'looks_good':movement.status==='needs_review'?'needs_attention':'not_checked')}>{movement.status==='passed'?'MVP target met':movement.status==='needs_review'?'Review needed':'Not enough evidence'}</span></div>
                <p>{movement.message}</p>
                <div className="score-meta"><strong>{movement.score===null?'No score':fmt(movement.score,0)+' / 100'}</strong><span>Target: {movement.threshold}/100</span></div>
                {movement.score!==null && <div className="score-track" aria-label={'Score '+movement.score+' of 100; target '+movement.threshold}><i style={{width:movement.score+'%'}}/><b style={{left:movement.threshold+'%'}}/></div>}
                <small>{movement.assessed_checks} of {movement.total_checks} movement checks scored. Each rep must meet the target. The original reference is assessed separately.</small>
                <div className="moments score-reps">{movement.repetitions.map(r=><button className={'moment '+(rep===r.rep_id?'selected':'')} key={r.rep_id} onClick={()=>{setRep(r.rep_id); const v=result.repetitions.find(x=>x.rep_id===r.rep_id); if(v)seek(v.timing.bottom_time);}}>Rep {r.rep_id}<span>{r.score===null?'Not scored':fmt(r.score,0)+'/100'}</span></button>)}</div>
                {scoredRep && <><h3>Rep {scoredRep.rep_id}: {scoredRep.status==='passed'?'Target met':scoredRep.status==='needs_review'?'Review needed':'Not enough evidence'}</h3><div className="criteria-list">{scoredRep.checks.map(c=><details key={c.id} className="criterion"><summary><strong>{c.title}</strong><span className={'status '+(c.status==='in_target'?'looks_good':c.status==='review'?'needs_attention':'not_checked')}>{c.status==='in_target'?'In target':c.status==='review'?'Review':c.status==='estimated_only'?'Estimate only':'Not scored'}</span></summary>{c.value&&<p><strong>{c.value}</strong></p>}<p>{c.detail}</p><small>Target: {c.target}</small><p>{c.limitation}</p><p>{c.suggestion}</p>{c.seconds!==null&&<Moments links={[{rep_id:scoredRep.rep_id,seconds:c.seconds}]} jump={jump}/>}</details>)}</div></>}
                <details><summary>How the score is calculated</summary><p>{movement.notice}</p><p>Targets are configurable product heuristics, not a replacement for the original squat reference.</p></details>
              </section>}
              <section className="panel"><h2><span className="section-mark good"/>What went well</h2>{report.strengths.length ? report.strengths.slice(0,3).map((n,i)=><NoteCard key={i} note={n} jump={jump}/>) : <p>There was not enough reliable evidence to identify a specific strength yet.</p>}</section>
              <section className="panel"><h2><span className="section-mark improve"/>What to work on</h2>{report.priorities.length ? report.priorities.map((n,i)=><NoteCard key={i} note={n} jump={jump}/>) : <p>No original-reference technique fault was confirmed. Check the movement review cues below.</p>}{report.review_cues.length>0 && <><h3>Review cues</h3><small>Check these in your video; they are not confirmed faults.</small>{report.review_cues.slice(0,2).map((n,i)=><NoteCard key={i} note={n} jump={jump}/>)}{report.review_cues.length>2 && <details><summary>More review cues</summary>{report.review_cues.slice(2).map((n,i)=><NoteCard key={i} note={n} jump={jump}/>)}</details>}</>}</section>
              <section className="next-panel"><h2>Focus for your next set</h2><p>{report.next_set}</p><button className="primary small" onClick={()=>setTab('coach')}>Ask your coach</button></section>
              <section className="panel compact-panel"><details><summary>Original reference assessment</summary>{result.configuration?.reference_assessment==='skipped_in_quick_mode'&&<p>Fast score skips formal document and AI assessment. Choose Visual or Full review for the original reference-based assessment.</p>}<div className="section-head"><h2>Technique checks</h2><span className="small-label">Reference-based</span></div><div className="check-grid"><div><strong className="green">{report.checks.meets}</strong><span>Met reference</span></div><div><strong className="orange">{report.checks.needs_attention}</strong><span>Flagged</span></div><div><strong>{report.checks.unconfirmed}</strong><span>Not confirmed</span></div></div><div className="check-bar" aria-label="Technique check counts">{report.checks.total>0 && <><i className="met" style={{width:100*report.checks.meets/report.checks.total+'%'}}/><i className="flagged" style={{width:100*report.checks.needs_attention/report.checks.total+'%'}}/></>}</div><small>Unchecked criteria are not mistakes. {report.supported_repetitions} of {report.repetitions} movement cycles had supported boundaries.</small></details></section>
              <section className="panel compact-panel"><details className="all-checks"><summary>View all technique checks</summary><div className="criteria-list">{report.criteria.map(c=><details key={c.id} className="criterion"><summary><strong>{c.title}</strong><span className={'status '+c.status}>{stateLabel[c.status]||c.status}</span></summary><p>{c.text}</p>{c.standard&&<p className="muted">Reference: {c.standard}</p>}<Moments links={c.links} jump={jump}/><SourceLinks citations={c.citations}/><div className="moments">{c.rep_findings.map(f=><span key={f.rep_id} className="rep-label">Rep {f.rep_id}: {verdictLabel[f.verdict]}</span>)}</div></details>)}</div></details></section>
            </>}
            {tab==='coach' && <section className="panel coach-panel"><div className="section-head"><h2>Ask your AI coach</h2><span className="small-label">This session only</span></div><p>Ask questions about your own video. Answers use your saved evidence and the low-bar squat reference.</p>
              <div className="suggestions">{['What went well?','What should I improve?','How was my squat depth?','How consistent were my reps?'].map(q=><button disabled={asking} key={q} onClick={()=>void ask(q)}>{q}</button>)}</div>
              <div className="chat" aria-live="polite">{messages.length===0 && <div className="coach-bubble"><strong>SquatLens Coach</strong><p>I've reviewed the available findings. Ask me about a specific rep, your form, or what to check in your next recording.</p></div>}{messages.map((m,i)=><div className="chat-turn" key={i}><div className="user-bubble">{m.question}</div><div className="coach-bubble">{m.response?<><div className="message-label">{m.response.method==='local_ai_routed'?'Local AI + saved evidence':'Saved evidence'}</div><p className="answer">{m.response.answer}</p><Moments links={m.response.links} jump={jump}/><SourceLinks citations={m.response.citations}/>{m.response.notice&&<small>{m.response.notice}</small>}</>:m.error?<p role="alert">{m.error}</p>:<p>Reviewing your question...</p>}</div></div>)}<div ref={chatEnd}/></div>
              <form className="chat-form" onSubmit={(e:FormEvent)=>{e.preventDefault();void ask(question);}}><label className="sr-only" htmlFor="coach-question">Your question</label><input id="coach-question" placeholder="Ask about your squat..." value={question} maxLength={500} onChange={e=>setQuestion(e.target.value)} disabled={asking}/><button type="submit" className="primary" disabled={!question.trim()||asking}>{asking?'Thinking...':'Send'}</button></form>
              <details><summary>Coach options</summary><label className="checkbox"><input type="checkbox" checked={useAI} disabled={asking} onChange={e=>setUseAI(e.target.checked)}/> Use local AI to interpret follow-up questions</label><p className="muted">With AI off, questions use fast keyword matching. The coach never reruns video analysis and cannot change the validated findings.</p></details>
            </section>}
            {tab==='details' && <>
              <section className="panel"><h2>Analysis details</h2><div className="technical-grid"><div><small>Processing time</small><strong>{fmt(result.statistics?.total_seconds)}s</strong></div><div><small>Plate estimate coverage</small><strong>{fmt(coverage)}%</strong></div><div><small>Plate identity</small><strong>{result.tracking_identity_verified?'Verified':'Unverified'}</strong></div><div><small>Confirmed check coverage</small><strong>{fmt(report.checks.coverage*100,0)}%</strong></div></div><details><summary>Stage timings and configuration</summary><pre>{JSON.stringify({configuration:result.configuration,stage_timings:result.statistics?.stage_timings,tracking_counts:counts},null,2)}</pre></details><details><summary>Provisional decision rules</summary><p>These are product thresholds for repeatability and minimum evidence coverage, not squat-reference standards.</p><pre>{JSON.stringify({movement_limits:movement?.limits,thresholds:report.thresholds,observations:report.consistency},null,2)}</pre></details>{result.warnings?.length ? <details><summary>Processing warnings ({result.warnings.length})</summary><ul>{result.warnings.map((w,i)=><li key={i}>{w}</li>)}</ul></details>:null}</section>
              {current && <section className="panel"><div className="section-head"><h2>Repetition {rep}</h2><select aria-label="Select repetition" value={rep} onChange={e=>setRep(Number(e.target.value))}>{result.repetitions.map(r=><option key={r.rep_id} value={r.rep_id}>Rep {r.rep_id}</option>)}</select></div><p>Segmentation: {current.segmentation_validation?.status||'unknown'} / {fmt(current.timing.duration,2)}s</p><div className="technical-grid">{['knee','hip','back'].map(k=><div key={k}><small>{k==='back'?'Torso':k} angle at bottom</small><strong>{fmt(current.biomechanics?.bottom_metrics?.[k+'_angle'])} degrees</strong></div>)}</div><small>Reference validation: {assessment?.valid?'passed structural checks':result.configuration?.reference_assessment==='skipped_in_quick_mode'?'skipped for fast score':'not verified'}</small></section>}
              <section className="panel"><div className="section-head"><h2>Validated findings</h2><select aria-label="Filter findings" value={filter} onChange={e=>setFilter(e.target.value)}><option value="all">All</option><option value="evidence">With measurements</option><option value="meets">Meets</option><option value="does_not_meet">Does not meet</option><option value="cannot_assess">Cannot assess</option></select></div>{findings.filter(f => filter==='all'||(filter==='evidence'?Boolean(f.resolved_evidence?.measurements?.length):f.verdict===filter)).map(f=><details key={f.criterion_id} className="criterion"><summary><strong>{f.criterion_name}</strong><span className="status">{verdictLabel[f.verdict]}</span></summary><p>{f.standard}</p><p>{f.explanation}</p><p>{f.feedback}</p><small>{human(f.evidence_basis||'unknown')} evidence / {f.confidence||'unknown'} confidence</small>{f.resolved_evidence?.measurements?.map(m=><div className="measurement" key={m.name}><strong>{human(m.name)}: {fmt(m.value,2)} {m.unit}</strong><p>{m.interpretation}</p></div>)}<Moments links={(f.resolved_evidence?.frames||[]).map(fr=>({rep_id:rep,seconds:fr.timestamp_ms/1000}))} jump={jump}/><SourceLinks citations={[...(f.resolved_evidence?.skill_citations||[]),...(f.resolved_evidence?.retrieved_passage_citations||[])]}/>{f.uncertainties?.map((u,i)=><p key={i}>{u}</p>)}</details>)}{!findings.some(f=>filter==='all'||(filter==='evidence'?Boolean(f.resolved_evidence?.measurements?.length):f.verdict===filter))&&<p>No matching findings.</p>}</section>
              <section className="panel"><h2>Reference and artifacts</h2><p>Excluded movement candidates: {result.excluded_candidates?.length||0}</p><details><summary>Excluded candidates</summary><pre>{JSON.stringify(result.excluded_candidates||[],null,2)}</pre></details><div className="moments"><a className="text-btn" href={API+'/api/results/'+result.job_id} target="_blank" rel="noreferrer">Complete JSON evidence</a><a className="text-btn" href={API+'/api/reference'} target="_blank" rel="noreferrer">Reference PDF</a><button onClick={()=>void inspectSkill()}>Inspect skill</button></div>{skillError&&<p>{skillError}</p>}{skill!==null&&<pre>{JSON.stringify(skill,null,2)}</pre>}</section>
            </>}
            <p className="disclaimer">{report.limitations}</p>
          </div>
        </div></>}
      </>}
    </main>
    <footer>SquatLens AI <span> / </span> Evidence-guided movement review</footer>
  </>;
}
