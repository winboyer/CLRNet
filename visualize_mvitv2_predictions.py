#!/usr/bin/env python3
"""MViTv2-Tiny & MViTv2-Small prediction visualization vs GT."""

import os, sys, cv2, json, torch, numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clrnet.utils.config import Config
from clrnet.models.registry import build_net
from clrnet.utils.net_utils import load_network
from mmcv.parallel import MMDataParallel

CONFIG_T = 'configs/clrnet/clr_mvitv2-t_tusimple.py'
CONFIG_S = 'configs/clrnet/clr_mvitv2-s_tusimple.py'
CKPT_T = 'work_dirs/clr/mvitv2_tusimple/finetune_20260626_lr_8e-04_b_32/20260626_090408_lr_8e-04_b_32/ckpt/69.pth'
CKPT_S = 'work_dirs/clr/mvitv2_tusimple/finetune_mvitv2-s_20260626_lr_8e-04_b_32/20260626_093420_lr_8e-04_b_32/ckpt/69.pth'
TEST_JSON = 'data/tusimple/test_label.json'
IMG_ROOT = 'data/tusimple'
OUTPUT_DIR = 'mvitv2_predictions'
NUM_VIS = 8

os.makedirs(OUTPUT_DIR, exist_ok=True)
COLORS = [(255,50,50),(50,255,50),(50,50,255),(255,255,50),(255,50,255),(50,255,255),(255,165,0),(180,50,180)]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_model(cpath, ckpt, label):
    print(f'Loading {label}...')
    cfg = Config.fromfile(cpath)
    cfg.gpus = 1
    net = build_net(cfg)
    net = MMDataParallel(net, device_ids=range(cfg.gpus)).to(DEVICE)
    load_network(net, ckpt, logger=None)
    net.eval()
    return net, cfg

net_t, cfg_t = load_model(CONFIG_T, CKPT_T, 'MViTv2-Tiny')
net_s, cfg_s = load_model(CONFIG_S, CKPT_S, 'MViTv2-Small')
img_w, img_h = cfg_t.img_w, cfg_t.img_h
ori_w, ori_h = cfg_t.ori_img_w, cfg_t.ori_img_h

with open(TEST_JSON, 'r') as f:
    test_data = [json.loads(l) for l in f.readlines()]
print(f'Test images: {len(test_data)}')

def preprocess(img_path):
    img = cv2.imread(img_path)
    if img is None: return None, None
    orig = img.copy()
    img = cv2.resize(img, (img_w, img_h))
    mean = np.array([103.939,116.779,123.68], dtype=np.float32)
    img = img.astype(np.float32)
    img = (img - mean) / 1.0
    img = torch.from_numpy(img).permute(2,0,1).unsqueeze(0)
    return img, orig

def draw(image, pred_lanes, gt_raw, h_samples, title=''):
    vis = cv2.resize(image, (img_w, img_h))
    # GT dashed
    for lidx, lane in enumerate(gt_raw):
        c = COLORS[lidx % len(COLORS)]
        pts = []
        for x, y in zip(lane, h_samples):
            if x < 0: continue
            pts.append((int(x*img_w/ori_w), int(y)))
        if len(pts) >= 2:
            for i in range(len(pts)-1):
                if i%2==0: cv2.line(vis, pts[i], pts[i+1], c, 2, cv2.LINE_AA)
    # Pred solid
    if pred_lanes:
        for lidx, lane in enumerate(pred_lanes):
            c = COLORS[lidx % len(COLORS)]
            pts = []
            for p in lane.points:
                x, y = float(p[0])*ori_w, float(p[1])*ori_h
                px, py = int(x*img_w/ori_w), int(y)
                if 0 <= px < img_w and 0 <= py < img_h:
                    pts.append((px, py))
            if len(pts) >= 2:
                for i in range(len(pts)-1):
                    cv2.line(vis, pts[i], pts[i+1], c, 3, cv2.LINE_AA)
    cv2.rectangle(vis, (0,0), (img_w, 26), (30,30,30), -1)
    cv2.putText(vis, title, (6,18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    return vis

def predict(net, tensor):
    with torch.no_grad():
        out = net({'img': tensor.to(DEVICE)})
        return net.module.heads.get_lanes(out)[0]

print('Running inference...')
results = []
for item in tqdm(test_data):
    ipath = os.path.join(IMG_ROOT, item['raw_file'])
    if not os.path.exists(ipath): continue
    img_t, orig = preprocess(ipath)
    if img_t is None: continue
    pt = predict(net_t, img_t.clone())
    ps = predict(net_s, img_t.clone())
    nt = len(pt) if pt else 0
    ns = len(ps) if ps else 0
    results.append(dict(original=orig, pred_t=pt, pred_s=ps,
                        gt_raw=item['lanes'], h_samples=item['h_samples'],
                        raw_file=item['raw_file'], score=nt+ns, nt=nt, ns=ns))
results.sort(key=lambda x: x['score'], reverse=True)

print(f'\nTop {NUM_VIS} images (Tiny lanes + Small lanes):')
for i, r in enumerate(results[:NUM_VIS]):
    gt_n = sum(1 for l in r['gt_raw'] if any(x>=0 for x in l))
    print(f'  {i+1}. Tiny={r["nt"]}  Small={r["ns"]}  GT={gt_n}  {os.path.basename(r["raw_file"])}')

# Side-by-side panels
print(f'\nSaving {NUM_VIS} comparison images...')
for i, r in enumerate(results[:NUM_VIS]):
    gt_n = sum(1 for l in r['gt_raw'] if any(x>=0 for x in l))
    # GT | Tiny | Small
    gt_p = draw(r['original'], [], r['gt_raw'], r['h_samples'], f'GT ({gt_n} lanes)')
    t_p = draw(r['original'], r['pred_t'], r['gt_raw'], r['h_samples'], f'MViTv2-Tiny ({r["nt"]} pred)')
    s_p = draw(r['original'], r['pred_s'], r['gt_raw'], r['h_samples'], f'MViTv2-Small ({r["ns"]} pred)')
    full = np.hstack([gt_p, t_p, s_p])
    cv2.imwrite(os.path.join(OUTPUT_DIR, f'cmp_{i+1:02d}.png'), full)

# Summary grids
print('Creating summary grids...')
gr, gc = 2, 4

def make_grid(key, name, outname):
    grid = np.zeros((img_h*gr, img_w*gc, 3), dtype=np.uint8)
    for i in range(min(gr*gc, len(results))):
        r = results[i]
        gt_n = sum(1 for l in r['gt_raw'] if any(x>=0 for x in l))
        n = r['nt'] if key=='pred_t' else r['ns']
        panel = draw(r['original'], r[key], r['gt_raw'], r['h_samples'],
                     f'{name}: {n} pred  GT: {gt_n}')
        row, col = i//gc, i%gc
        grid[row*img_h:(row+1)*img_h, col*img_w:(col+1)*img_w] = panel
    p = os.path.join(OUTPUT_DIR, outname)
    cv2.rectangle(grid, (0,0), (img_w*gc, 28), (30,30,30), -1)
    cv2.putText(grid, f'MViTv2-{name} | TuSimple Test (solid=pred, dashed=GT)',
                (8,20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
    cv2.imwrite(p, grid)
    return p

pt = make_grid('pred_t', 'Tiny', 'summary_tiny.png')
ps = make_grid('pred_s', 'Small', 'summary_small.png')
print(f'Saved: {pt}')
print(f'Saved: {ps}')
print('Done!')
