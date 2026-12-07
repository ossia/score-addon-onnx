"""Generate and score a translated labeled COCO still (not genuine 120 fps video).

make OUT BODY_ANNOTATIONS IMAGE ANNOTATION_ID; score OUT REPLAY.json [...]
Dependencies: Pillow, NumPy. Use node bench in sequence / AS_IS mode with
list.txt and ONNX_TEST_POSE_BENCH_PTS=OUT/pts. Single COCO17 person required.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def make(out, annotations, path, annotation_id):
    out.mkdir(exist_ok=True, parents=True)
    a = next(x for x in json.loads(Path(annotations).read_text())['annotations']
             if x['id'] == int(annotation_id))
    x, y, w, h = a['bbox']
    image = Image.open(path).convert('RGB')
    gt = np.array(a['keypoints'], dtype=float).reshape(-1, 3)
    box = (math.floor(x)-12, math.floor(y)-12, math.ceil(x+w)+12, math.ceil(y+h)+12)
    crop = image.crop(box)
    sprite = crop.resize((round(crop.width*290/crop.height), 290), Image.Resampling.LANCZOS)
    gt[:, :2] = (gt[:, :2]-box[:2])*np.array(sprite.size)/np.array(crop.size)
    pts, labels, names = [], [], []
    rng = np.random.default_rng(33)
    for i in range(360):
        # Jitter and occasional lost frame on a nominal 120 Hz rendered timeline.
        t = (pts[-1] if pts else 0.) + (1+.06*math.sin(i*1.75)+(i%89==88))/120
        pts.append(t)
        ox = round(250 + 105*2/math.pi*math.asin(math.sin(2*math.pi*t*.85)))
        oy = round(32 + 22*math.sin(2*math.pi*t*1.4))
        frame = Image.new('RGB', (640, 360), (111, 126, 118))
        frame.paste(sprite, (ox, oy))
        arr = np.asarray(frame, dtype=np.int16)
        arr += rng.integers(-10, 11, size=arr.shape, dtype=np.int16)
        name = out/f'{i:04}.jpg'; Image.fromarray(np.uint8(np.clip(arr, 0, 255))).save(name, quality=80)
        names.append(f'{i} {name.resolve()}')
        g = gt.copy(); g[:, :2] += (ox, oy); labels.append(g.tolist())
    (out/'list.txt').write_text('\n'.join(names)+'\n'); (out/'pts').write_text('\n'.join(map(str,pts))+'\n')
    (out/'labels.json').write_text(json.dumps(labels))


def score(out, *replays):
    pts = np.loadtxt(out/'pts'); gt = np.array(json.loads((out/'labels.json').read_text()))
    for name in replays:
        data = json.loads(Path(name).read_text()); rows = []
        live = {p['image_id']: p for p in data['results']}
        for f in data['temporal']:
            g = f['geometry']; i = f['frame']; target = np.argmin(abs(pts-f['time']))
            if not g or target not in live: continue
            assert abs(pts[target]-f['time'])<1e-8 and g[1:3]==[17,0] and len(g)==71
            j = np.array(g[3:]).reshape(-1,4)[:,:2]*[640,360]
            e = np.array(live[target]['keypoints']).reshape(-1,3)[:,:2]
            keep = gt[target,:,2]==2
            rows.extend(np.stack([np.linalg.norm(a[keep]-b[keep],axis=1) for a,b in
                [(e,gt[target,:,:2]),(j,gt[target,:,:2]),(j,gt[i,:,:2])]],axis=1))
        a=np.array(rows)
        print(Path(name).stem, 'visible joint-observations',len(a),'RMSE px legacy@target / temporal@target / temporal@live',
              np.round(np.sqrt((a*a).mean(axis=0)),3))

if __name__=='__main__':
    {'make': make,'score': score}[sys.argv[1]](Path(sys.argv[2]), *sys.argv[3:])
