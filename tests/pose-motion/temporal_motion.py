"""Compare equal-timestamp 2D motion on constant-rate unlabeled footage.

Usage: python temporal_motion.py REPLAY.json WIDTH HEIGHT FPS
Both series use the same track, target timestamps, native joint indices and
confidence mask. A smaller second difference can mean less jitter OR flatter
real motion. Do not use this as ground-truth joint accuracy.
"""
import json
import sys
from pathlib import Path

import numpy as np


def report(path, width, height, fps):
    d = json.loads(Path(path).read_text())
    poses = {(r['image_id'], r['track_id']): r for r in d['results']}
    hist = {}; motion = []; seen = set(); ages = []
    for f in d['temporal']:
        target = round(f['time']*fps)
        g = f['geometry']; offset = 0
        while offset < len(g):
            tid, ns, nw = map(int, g[offset:offset+3]); offset += 3
            v = np.array(g[offset:offset+4*ns]).reshape(-1,4); offset += 4*(ns+nw)
            key = (target,tid)
            if key in seen or key not in poses: continue
            seen.add(key); ages.append(f['age_ms'])
            live = np.array(poses[key]['keypoints']).reshape(-1,3)
            assert len(live)==ns, 'use native output layouts'
            pair = np.stack((live[:,:2], v[:,:2]*[width,height]), axis=1)
            mask = (v[:,3]>=.4) & (live[:,2]>=.4)
            if (target-2,tid) in hist and (target-1,tid) in hist:
                a,m = hist[target-2,tid]; b,n = hist[target-1,tid]
                motion.extend(np.linalg.norm((pair-2*b+a)[mask&m&n],axis=2))
            hist[key]=pair,mask
    print(Path(path).stem,'observed target frames',len({k[0] for k in seen}),
          'median age ms', round(float(np.median(ages)),2), 'matched joint triplets',len(motion),
          'p95 second difference px/frame² (legacy, temporal)', np.round(np.percentile(motion,95,axis=0),3))

if __name__=='__main__':
    report(sys.argv[1],*map(int,sys.argv[2:]))
