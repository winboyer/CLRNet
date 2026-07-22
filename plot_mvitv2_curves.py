#!/usr/bin/env python3
"""Parse MViTv2-Tiny & MViTv2-Small training logs and generate comparison curves."""

import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LOG_T = 'work_dirs/clr/mvitv2_tusimple/finetune_20260626_lr_8e-04_b_32/20260626_090408_lr_8e-04_b_32/log.txt'
LOG_S = 'work_dirs/clr/mvitv2_tusimple/finetune_mvitv2-s_20260626_lr_8e-04_b_32/20260626_093420_lr_8e-04_b_32/log.txt'
OUTPUT = 'mvitv2_training_curves.png'

W = 5  # smoothing window

def parse_log(path, label):
    """Extract training steps and eval metrics from a log file."""
    with open(path) as f:
        log = f.read()

    # Training steps
    step_pat = (r'epoch:\s+(\d+)\s+step:\s+(\d+)\s+lr:\s+([\d.e+\-]+)\s+'
                r'loss:\s+([\d.]+)\s+cls_loss:\s+([\d.]+)\s+reg_xytl_loss:\s+([\d.]+)\s+'
                r'seg_loss:\s+([\d.]+)\s+iou_loss:\s+([\d.]+)')
    steps_raw = re.findall(step_pat, log)

    epochs = np.array([int(s[0]) for s in steps_raw])
    global_steps = np.array([int(s[1]) for s in steps_raw])
    lr_arr = np.array([float(s[2]) for s in steps_raw])
    loss = np.array([float(s[3]) for s in steps_raw])
    cls_loss = np.array([float(s[4]) for s in steps_raw])
    reg_loss = np.array([float(s[5]) for s in steps_raw])
    seg_loss = np.array([float(s[6]) for s in steps_raw])
    iou_loss = np.array([float(s[7]) for s in steps_raw])

    # Smooth
    def smooth(arr):
        kernel = np.ones(W) / W
        return np.convolve(arr, kernel, mode='valid')

    half = W // 2
    gs = global_steps[half:-half] if len(global_steps) > W else global_steps
    loss_s = smooth(loss)
    cls_s = smooth(cls_loss)
    reg_s = smooth(reg_loss)
    seg_s = smooth(seg_loss)
    iou_s = smooth(iou_loss)

    # Evaluation
    eval_pat = r'Accuracy.*?([\d.]+).*?F1_score.*?([\d.]+).*?FP.*?([\d.]+).*?FN.*?([\d.]+)'
    evals_raw = re.findall(eval_pat, log)
    eval_epochs = np.arange(2, 2 + 3 * len(evals_raw), 3)
    if len(eval_epochs) > len(evals_raw):
        eval_epochs = eval_epochs[:len(evals_raw)]
    acc_arr = np.array([float(e[0]) for e in evals_raw])
    f1_arr = np.array([float(e[1]) for e in evals_raw])
    fp_arr = np.array([float(e[2]) for e in evals_raw])
    fn_arr = np.array([float(e[3]) for e in evals_raw])

    return {
        'label': label,
        'global_steps': gs,
        'loss': loss_s,
        'cls_loss': cls_s,
        'reg_loss': reg_s,
        'iou_loss': iou_s,
        'seg_loss': seg_s,
        'lr': lr_arr,
        'lr_steps': global_steps,
        'eval_epochs': eval_epochs,
        'acc': acc_arr,
        'f1': f1_arr,
        'fp': fp_arr,
        'fn': fn_arr,
    }


# ---- Parse both logs ----
print('Parsing MViTv2-Tiny log...')
mv_t = parse_log(LOG_T, 'MViTv2-Tiny')
print(f'  Steps: {len(mv_t["global_steps"])}, Eval: {len(mv_t["eval_epochs"])}')
print(f'  Best Acc={mv_t["acc"].max():.4f} (ep{mv_t["eval_epochs"][mv_t["acc"].argmax()]})  '
      f'Best F1={mv_t["f1"].max():.4f} (ep{mv_t["eval_epochs"][mv_t["f1"].argmax()]})')

print('Parsing MViTv2-Small log...')
mv_s = parse_log(LOG_S, 'MViTv2-Small')
print(f'  Steps: {len(mv_s["global_steps"])}, Eval: {len(mv_s["eval_epochs"])}')
print(f'  Best Acc={mv_s["acc"].max():.4f} (ep{mv_s["eval_epochs"][mv_s["acc"].argmax()]})  '
      f'Best F1={mv_s["f1"].max():.4f} (ep{mv_s["eval_epochs"][mv_s["f1"].argmax()]})')

# ---- Plot ----
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('MViTv2-Tiny vs MViTv2-Small Fine-tuning Training Curves\n(TuSimple, lr=8e-4, batch=32, AdamW)',
             fontsize=15, fontweight='bold', y=0.98)

# Colors
c_t = '#e74c3c'   # Tiny = red
c_s = '#2980b9'   # Small = blue

# --- Loss: Total ---
ax = axes[0, 0]
for d, c, ls in [(mv_t, c_t, '-'), (mv_s, c_s, '--')]:
    ax.plot(d['global_steps'], d['loss'], color=c, linewidth=1.8, linestyle=ls, label=f'{d["label"]} Total')
ax.set_xlabel('Global Step')
ax.set_ylabel('Loss')
ax.set_title('Total Loss Comparison')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)

# --- Loss: Cls + IoU ---
ax = axes[0, 1]
for d, c in [(mv_t, c_t), (mv_s, c_s)]:
    ax.plot(d['global_steps'], d['cls_loss'], color=c, linewidth=1.2, alpha=0.8, label=f'{d["label"]} Cls')
    ax.plot(d['global_steps'], d['iou_loss'], color=c, linewidth=1.2, alpha=0.4, linestyle=':', label=f'{d["label"]} IoU')
ax.set_xlabel('Global Step')
ax.set_ylabel('Loss')
ax.set_title('Cls & IoU Loss Comparison')
ax.legend(fontsize=6, ncol=2)
ax.grid(True, alpha=0.3)

# --- Loss: Reg + Seg ---
ax = axes[0, 2]
for d, c in [(mv_t, c_t), (mv_s, c_s)]:
    ax.plot(d['global_steps'], d['reg_loss'], color=c, linewidth=1.2, alpha=0.8, label=f'{d["label"]} Reg')
    ax.plot(d['global_steps'], d['seg_loss'], color=c, linewidth=1.2, alpha=0.4, linestyle=':', label=f'{d["label"]} Seg')
ax.set_xlabel('Global Step')
ax.set_ylabel('Loss')
ax.set_title('Reg & Seg Loss Comparison')
ax.legend(fontsize=6, ncol=2)
ax.grid(True, alpha=0.3)

# --- Accuracy ---
ax = axes[1, 0]
for d, c, m in [(mv_t, c_t, 'o'), (mv_s, c_s, 's')]:
    ax.plot(d['eval_epochs'], d['acc'], marker=m, color=c, linewidth=2, markersize=6, label=f'{d["label"]} Acc')
    best_i = d['acc'].argmax()
    ax.axhline(y=d['acc'][best_i], color=c, linestyle='--', alpha=0.35)
    ax.annotate(f'{d["acc"][best_i]:.4f}',
                xy=(d['eval_epochs'][best_i], d['acc'][best_i]),
                xytext=(d['eval_epochs'][best_i] + 6, d['acc'][best_i] - 0.03),
                fontsize=8, color=c, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=c, lw=1.0))
ax.set_xlabel('Epoch')
ax.set_ylabel('Accuracy')
ax.set_title('Validation Accuracy')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_ylim(0.4, 1.0)

# --- F1 ---
ax = axes[1, 1]
for d, c, m in [(mv_t, c_t, 'o'), (mv_s, c_s, 's')]:
    ax.plot(d['eval_epochs'], d['f1'], marker=m, color=c, linewidth=2, markersize=6, label=f'{d["label"]} F1')
    best_i = d['f1'].argmax()
    ax.axhline(y=d['f1'][best_i], color=c, linestyle='--', alpha=0.35)
    ax.annotate(f'{d["f1"][best_i]:.4f}',
                xy=(d['eval_epochs'][best_i], d['f1'][best_i]),
                xytext=(d['eval_epochs'][best_i] + 6, d['f1'][best_i] - 0.03),
                fontsize=8, color=c, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color=c, lw=1.0))
ax.set_xlabel('Epoch')
ax.set_ylabel('F1-Score')
ax.set_title('Validation F1-Score')
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_ylim(0.4, 1.0)

# --- FP + FN ---
ax = axes[1, 2]
for d, c in [(mv_t, c_t), (mv_s, c_s)]:
    ax.plot(d['eval_epochs'], d['fp'], color=c, linewidth=1.5, marker='D', markersize=4, alpha=0.8, label=f'{d["label"]} FP')
    ax.plot(d['eval_epochs'], d['fn'], color=c, linewidth=1.5, marker='v', markersize=4, alpha=0.4, linestyle=':', label=f'{d["label"]} FN')
ax.set_xlabel('Epoch')
ax.set_ylabel('Rate')
ax.set_title('Validation FP & FN')
ax.legend(fontsize=6, ncol=2)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 0.8)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(OUTPUT, dpi=150, bbox_inches='tight', facecolor='white')
print(f'\nSaved: {OUTPUT}')