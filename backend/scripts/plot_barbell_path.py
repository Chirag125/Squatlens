import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['hybrid','detect'],default='hybrid'); args=p.parse_args()
    out=ROOT/'outputs'/args.mode
    d=json.loads((out/'barbell_tracking.json').read_text(encoding='utf-8'))
    rows=d['frames']
    def arr(key): return np.array([r.get(key) if r.get(key) is not None else np.nan for r in rows],dtype=float)
    x,y,t,mid=arr('x'),arr('y'),arr('timestamp_ms')/1000,arr('midfoot_x')
    fig,ax=plt.subplots(figsize=(7,8))
    for rep in d['repetitions']:
        mask=np.array([rep['start_frame']<=r['frame_id']<=rep['end_frame'] for r in rows])
        ax.plot(np.where(mask,x,np.nan),np.where(mask,y,np.nan),label=f"Rep {rep['rep_id']}")
    ax.invert_yaxis(); ax.set_aspect('equal',adjustable='box'); ax.set(xlabel='X (px)',ylabel='Y (px)',title='Plate centre proxy trajectory'); ax.grid(); ax.legend(); fig.tight_layout(); fig.savefig(out/'barbell_path.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4)); ax.plot(t,x-mid,label='Plate X minus midfoot X'); ax.axhline(0,color='gray',linestyle='--'); ax.set(xlabel='Time (s)',ylabel='Signed offset (px)',title='Projected midfoot offset'); ax.grid(); ax.legend(); fig.tight_layout(); fig.savefig(out/'barbell_displacement.png',dpi=150); plt.close(fig)

if __name__=='__main__': 
    main()
