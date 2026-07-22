#!/bin/bash
# ============================================================
# 后台训练启动脚本（nohup）
# 用法: bash run_bg.sh <config_path> [--gpus 0] [--finetune_from <ckpt>]
#
# 示例:
#   bash run_bg.sh configs/clrnet/clr_resnet18_tusimple_pretrain160.py --gpus 0
#   bash run_bg.sh configs/clrnet/clr_mvitv2-t_tusimple_transfer60_finetune.py --gpus 0 --finetune_from work_dirs/clr/mvitv2_t_tusimple_pretrain160/20260703_144657_lr_8e-04_b_32/ckpt/69.pth
#
# 训练日志保存到: work_dirs/<model>/bg_train_YYYYmmdd_HHMMSS.log
# 进程 PID 保存到: work_dirs/<model>/bg_train.pid
# ============================================================

set -e

# ---------- 环境 ----------
export CUDA_HOME=/home/jinyfeng/setups/anaconda3/envs/clrnet
export PATH=/home/jinyfeng/setups/anaconda3/envs/clrnet/bin:$PATH
PYTHON=/home/jinyfeng/setups/anaconda3/envs/clrnet/bin/python
PROJECT_DIR=/home/jinyfeng/projects/CLRNet

cd "$PROJECT_DIR"

# ---------- 参数 ----------
if [ $# -lt 1 ]; then
    echo "用法: bash run_bg.sh <config_path> [extra args...]"
    echo "示例: bash run_bg.sh configs/clrnet/clr_resnet18_tusimple_pretrain160.py --gpus 0"
    exit 1
fi

CONFIG="$1"
shift
EXTRA_ARGS="$@"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# 从 config 路径提取模型名，用于日志目录
MODEL_NAME=$(basename "$CONFIG" .py)
WORK_DIR="work_dirs/clr/${MODEL_NAME}"
mkdir -p "$WORK_DIR"

LOG_FILE="${WORK_DIR}/bg_train_${TIMESTAMP}.log"
PID_FILE="${WORK_DIR}/bg_train.pid"

echo "=============================================="
echo "  后台训练启动"
echo "=============================================="
echo "Config:      $CONFIG"
echo "Extra args:  $EXTRA_ARGS"
echo "Log file:    $LOG_FILE"
echo "PID file:    $PID_FILE"
echo "=============================================="

# ---------- 启动 ----------
nohup "$PYTHON" main.py "$CONFIG" $EXTRA_ARGS > "$LOG_FILE" 2>&1 &

PID=$!
echo "$PID" > "$PID_FILE"

echo ""
echo "训练已在后台启动！"
echo "  PID:     $PID"
echo ""
echo "断开 SSH 后训练照常运行。"
echo ""
echo "查看实时日志:"
echo "  tail -f $LOG_FILE"
echo ""
echo "查看训练进度（最近 metric）:"
echo "  grep 'metric' $LOG_FILE | tail -n 5"
echo ""
echo "查看进程状态:"
echo "  ps -p $PID -o pid,stat,etime,cmd"
echo ""
echo "终止训练:"
echo "  kill $PID"
echo "=============================================="
