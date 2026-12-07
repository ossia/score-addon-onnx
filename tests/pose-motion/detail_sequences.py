# Synthetic tracking sequences with ground-truth identities: photos of hands
# (MediaPipe's test images) or people (COCO crops) moving over a blurred
# background, with motion blur from sub-frame positions, sensor noise, crossings
# that occlude, exits and re-entries. Writes <out>/<seq>/NNNNN.jpg, list.txt
# ("<frame> <path>") and gt.json ({frame: [[id, x, y, w, h], ...]}).
import json, math, os, sys
import numpy as np
from PIL import Image, ImageFilter

S = sys.argv[1]
OUT = os.path.join(S, 'trk', 'seq')
W, H, N = 1280, 720, 300


def hand_sprite(name, h):
    im = Image.open(f'{S}/fix/hands/{name}').convert('RGB')
    w0, h0 = im.size
    side = int(min(w0, h0) * 0.8)  # the hand fills the centre of these photos
    im = im.crop(((w0 - side) // 2, (h0 - side) // 2, (w0 + side) // 2, (h0 + side) // 2))
    return im.resize((h, h), Image.BICUBIC)

def person_sprites(k, h):
    ann = json.load(open(f'{S}/coco/body_sub.json'))
    ims = {i['id']: i for i in ann['images']}
    big = sorted((a for a in ann['annotations'] if a['num_keypoints'] >= 14 and a['bbox'][3] > 300
                  and not a.get('iscrowd')), key=lambda a: -a['bbox'][3])
    out = []
    for a in big[:k]:
        x, y, w, hh = a['bbox']
        im = Image.open(f"{S}/coco/{ims[a['image_id']]['dir']}/{ims[a['image_id']]['file_name']}").convert('RGB')
        im = im.crop((int(x), int(y), int(x + w), int(y + hh)))
        out.append(im.resize((int(w * h / hh), h), Image.BICUBIC))
    return out

def background():
    bg = Image.open(f'{S}/coco/val/000000002006.jpg').convert('RGB').resize((W, H))
    return np.asarray(bg.filter(ImageFilter.GaussianBlur(6)), dtype=np.float32)

def render(seq, sprites, path_fn, blur_steps=8, noise=6.0):
    d = os.path.join(OUT, seq); os.makedirs(d, exist_ok=True)
    bg = background(); gt = {}; lst = []
    arrs = [np.asarray(s, dtype=np.float32) for s in sprites]
    for f in range(N):
        acc = np.zeros_like(bg)
        # Motion blur: the frame is the mean of sub-frame renders along the motion.
        for s in range(blur_steps):
            t = f - 1 + (s + 1) / blur_steps
            frame = bg.copy()
            for k, a in enumerate(arrs):  # later sprites are in front
                p = path_fn(k, t)
                if p is None: continue
                cx, cy = p; h, w = a.shape[:2]
                x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
                xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
                if xb > xa and yb > ya:
                    frame[ya:yb, xa:xb] = a[ya - y0:yb - y0, xa - x0:xb - x0]
            acc += frame
        img = acc / blur_steps + np.random.default_rng(f).normal(0, noise, acc.shape)
        p = os.path.join(d, f'{f:05d}.jpg')
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(p, quality=92)
        lst.append(f'{f} {p}')
        boxes = []
        for k, a in enumerate(arrs):
            q = path_fn(k, f)
            if q is None: continue
            h, w = a.shape[:2]
            x, y = q[0] - w / 2, q[1] - h / 2
            # Ground truth only while at least half the sprite is in the frame.
            vis = max(0, min(W, x + w) - max(0, x)) * max(0, min(H, y + h) - max(0, y)) / (w * h)
            if vis >= 0.5: boxes.append([k + 1, x, y, w, h])
        gt[f] = boxes
    open(os.path.join(d, 'list.txt'), 'w').write('\n'.join(lst) + '\n')
    json.dump(gt, open(os.path.join(d, 'gt.json'), 'w'))
    print(seq, 'done')

hands = [hand_sprite('victory.jpg', 230), hand_sprite('thumb_up.jpg', 230)]

# Two hands sweeping across each other: they cross (and occlude) twice a cycle.
render('crossing', hands, lambda k, t: (640 + (1 if k == 0 else -1) * 420 * math.sin(t / 22.0),
                                        330 + 60 * math.sin(t / 9.0 + k)))
# Fast loops: up to ~70 px per frame, heavy blur.
render('fast', hands, lambda k, t: (420 + k * 440 + 170 * math.cos(t / 3.2 + k),
                                    360 + 150 * math.sin(t / 2.6 + 2 * k)), blur_steps=12)
# In and out: each hand leaves the frame for a while and comes back.
render('inout', hands, lambda k, t: (None if (int(t) // 70) % 3 == 2 - k else
                                     (330 + k * 620 + 120 * math.sin(t / 7.0), 360 + 90 * math.cos(t / 5.0 + k))))
# Two mirrored hands crossing fast: the fourth historical hand sequence.
pair = [hands[0], hands[0].transpose(Image.Transpose.FLIP_LEFT_RIGHT)]
render('pair', pair, lambda k, t: (640 + (1 if k == 0 else -1) * 380 * math.sin(t / 11.0),
                                   360 + (1 if k == 0 else -1) * 120 * math.sin(t / 7.0)))
if 'bodies' not in sys.argv[2:]:
    sys.exit(0)
# Three people walking across each other.
people = person_sprites(3, 520)
render('bodies', people, lambda k, t: (640 + (300 + 120 * k) * math.sin(t / (30.0 + 7 * k) + 2 * k), 380))
