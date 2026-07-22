#!/usr/bin/env python3
"""Parse ResNet34 training log and generate Loss & Accuracy curves."""

import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LOG_PATH = 'work_dirs/clr/r34_tusimple/20260626_153246_lr_8e-04_b_32/log.txt'
OUTPUT = 'r34_training_curves.png'

log = open(LOG_PATH).read()

# ── Parse training steps ──────────────────────────────────────────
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

# Smoothing for curves (moving average)
W = 5
def smooth(arr):
    kernel = np.ones(W) / W
    return np.convolve(arr, kernel, mode='valid')

half = W // 2
gsteps_s = global_steps[half: -half] if len(global_steps) > W else global_steps
loss_s = smooth(loss)
cls_s = smooth(cls_loss)
reg_s = smooth(reg_loss)
seg_s = smooth(seg_loss)
iou_s = smooth(iou_loss)

# ── Parse evaluation metrics ───────────────────────────────────────
eval_pat = (r'Accuracy.*?([\d.]+).*?F1_score.*?([\d.]+).*?'
            r'FP.*?([\d.]+).*?FN.*?([\d.]+)')
evals_raw = re.findall(eval_pat, log)
eval_epochs = np.arange(2, 2 + 3 * len(evals_raw), 3)
acc_arr = np.array([float(e[0]) for e in evals_raw])
f1_arr = np.array([float(e[1]) for e in evals_raw])
fp_arr = np.array([float(e[2]) for e in evals_raw])
fn_arr = np.array([float(e[3]) for e in evals_raw])

if len(eval_epochs) > len(acc_arr):
    eval_epochs = eval_epochs[:len(acc_arr)]

best_acc_idx = np.argmax(acc_arr)
best_f1_idx = np.argmax(f1_arr)

# ── Plot ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('CLRNet + ResNet34 Fine-tuning Training Curves\n(TuSimple, lr=8e-4, batch=32, AdamW)', 
             fontsize=15, fontweight='bold', y=0.98)

# --- Loss curves ---
ax0 = axes[0, 0]
ax0.plot(gsteps_s, loss_s, color='#2c3e50', linewidth=1.5, label='Total Loss')
ax0.plot(gsteps_s, cls_s, color='#e74c3c', linewidth=1.2, alpha=0.7, label='Cls Loss')
ax0.plot(gsteps_s, reg_s, color='#2980b9', linewidth=1.2, alpha=0.7, label='Reg Loss')
ax0.plot(gsteps_s, iou_s, color='#8e44ad', linewidth=1.2, alpha=0.7, label='IoU Loss')
ax0.plot(gsteps_s, seg_s, color='#27ae60', linewidth=1.2, alpha=0.7, label='Seg Loss')
ax0.set_xlabel('Global Step')
ax0.set_ylabel('Loss Value')
ax0.set_title('Training Loss (Smoothed)')
ax0.legend(fontsize=7, loc='upper right')
ax0.grid(True, alpha=0.3)

# --- Total Loss zoom ---
ax1 = axes[0, 1]
ax1.plot(gsteps_s, loss_s, color='#2c3e50', linewidth=2)
ax1.set_xlabel('Global Step')
ax1.set_ylabel('Total Loss')
ax1.set_title('Total Loss Trend')
ax1.grid(True, alpha=0.3)
ax1.fill_between(gsteps_s, loss_s, alpha=0.15, color='#2c3e50')

# --- Learning Rate ---
ax2 = axes[0, 2]
ax2.plot(global_steps, lr_arr, color='#e67e22', linewidth=2)
ax2.set_xlabel('Global Step')
ax2.set_ylabel('Learning Rate')
ax2.set_title('LR Schedule (Cosine Annealing)')
ax2.grid(True, alpha=0.3)
ax2.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))

# --- Accuracy & F1 ---
ax3 = axes[1, 0]
ax3.plot(eval_epochs, acc_arr, 'o-', color='#2980b9', linewidth=2, markersize=6, label='Accuracy')
ax3.plot(eval_epochs, f1_arr, 's-', color='#27ae60', linewidth=2, markersize=6, label='F1-Score')
ax3.axhline(y=acc_arr[best_acc_idx], color='#2980b9', linestyle='--', alpha=0.4)
ax3.axhline(y=f1_arr[best_f1_idx], color='#27ae60', linestyle='--', alpha=0.4)
ax3.annotate(f'Best Acc={acc_arr[best_acc_idx]:.4f}\n(Epoch {eval_epochs[best_acc_idx]})',
             xy=(eval_epochs[best_acc_idx], acc_arr[best_acc_idx]),
             xytext=(eval_epochs[best_acc_idx] + 8, acc_arr[best_acc_idx] - 0.05),
             fontsize=8, color='#2980b9',
             arrowprops=dict(arrowstyle='->', color='#2980b9', lw=1.2))
ax3.annotate(f'Best F1={f1_arr[best_f1_idx]:.4f}\n(Epoch {eval_epochs[best_f1_idx]})',
             xy=(eval_epochs[best_f1_idx], f1_arr[best_f1_idx]),
             xytext=(eval_epochs[best_f1_idx] + 8, f1_arr[best_f1_idx] - 0.05),
             fontsize=8, color='#27ae60',
             arrowprops=dict(arrowstyle='->', color='#27ae60', lw=1.2))
ax3.set_xlabel('Epoch')
ax3.set_ylabel('Score')
ax3.set_title('Validation Accuracy & F1-Score')
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)
ax3.set_ylim(0.4, 1.0)

# --- FP / FN ---
ax4 = axes[1, 1]
ax4.plot(eval_epochs, fp_arr, 'D-', color='#e74c3c', linewidth=1.5, markersize=5, label='FP (False Positive)')
ax4.plot(eval_epochs, fn_arr, 'v-', color='#8e44ad', linewidth=1.5, markersize=5, label='FN (False Negative)')
ax4.set_xlabel('Epoch')
ax4.set_ylabel('Rate')
ax4.set_title('Validation FP & FN')
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3)
ax4.set_ylim(0, 0.6)

# --- Loss distribution (pie) ---
ax5 = axes[1, 2]
loss_components = ['Cls', 'Reg', 'IoU', 'Seg']
final_losses = [cls_s[-1], reg_s[-1], iou_s[-1], seg_s[-1]]
colors_pie = ['#e74c3c', '#2980b9', '#8e44ad', '#27ae60']
wedges, texts, autotexts = ax5.pie(final_losses, labels=loss_components, 
                                     colors=colors_pie, autopct='%1.1f%%',
                                     explode=(0.02, 0.02, 0.02, 0.02),
                                     textprops={'fontsize': 10})
ax5.set_title(f'Final Loss Composition\n(Total={loss_s[-1]:.3f})', fontsize=10)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(OUTPUT, dpi=150, bbox_inches='tight', facecolor='white')
print(f'Saved: {OUTPUT}')
print(f'Total steps: {len(steps_raw)}, Eval points: {len(evals_raw)}')
print(f'Best Accuracy: {acc_arr[best_acc_idx]:.4f} at epoch {eval_epochs[best_acc_idx]}')
print(f'Best F1: {f1_arr[best_f1_idx]:.4f} at epoch {eval_epochs[best_f1_idx]}')
print(f'Final Loss: {loss_s[-1]:.4f} (Cls={cls_s[-1]:.4f}, Reg={reg_s[-1]:.4f}, IoU={iou_s[-1]:.4f}, Seg={seg_s[-1]:.4f})')