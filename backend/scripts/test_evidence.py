import argparse
import json
from pathlib import Path
from analysis.evidence_builder import build_evidence

def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument('--pose', type=Path, default=root/'outputs/pose_data.json')
    parser.add_argument('--tracking', type=Path, default=root/'outputs/hybrid/barbell_tracking.json')
    parser.add_argument('--output', type=Path, default=root/'outputs/evidence.json')
    args = parser.parse_args()
    evidence = build_evidence(json.loads(args.pose.read_text(encoding='utf-8')), json.loads(args.tracking.read_text(encoding='utf-8')))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False), encoding='utf-8')
    print(f"Repetitions: {evidence['repetition_count']}")
    for warning in evidence['warnings']: print('WARNING:',warning)
    for r in evidence['repetitions']:
        print(f"Rep {r['rep_id']}: plate coverage {r['quality']['plate_coverage']:.2%}; missing frames {r['quality']['unavailable_plate_frames']}")
    print('Saved:',args.output)

if __name__ == '__main__': main()
