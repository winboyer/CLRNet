"""
CLRNet + MViTv2-Tiny + 增强损失函数

基于 clr_mvitv2_tusimple.py，新增：
- bending_energy_loss:    弯曲能量正则（TPS 最小化目标）
- tv_smoothness_loss:     总变分平滑约束
- curvature_smooth_l1:    曲率加权的坐标回归损失（替换原始 reg_loss 中的 smooth_l1）
- integrated_line_iou:    连续化车道 IoU 损失（替换原始 line_iou）
- lane_kernel_smooth:     TPS 核后处理平滑（推理阶段）

使用方法:
    cd CLRNet
    python main.py configs/clrnet/clr_mvitv2_tusimple_enhanced.py --gpus 0
"""
net = dict(type='Detector', )

# ======================== Backbone (与原始 mvitv2 一致) ========================
backbone = dict(
    type='TimmBackbone',
    model_name='mvitv2_tiny',
    pretrained=True,
    out_indices=(1, 2, 3),
    project_channels=[128, 256, 512],
    freeze_backbone=True,
)

# ======================== CLRHead (num_points=72, refine_layers=3) ========================
num_points = 72
max_lanes = 5
sample_y = range(710, 150, -10)

heads = dict(type='CLRHead',
             num_priors=192,
             refine_layers=3,
             fc_hidden_dim=64,
             sample_points=36)

# ======================== 损失权重 ========================
cls_loss_weight = 6.           # 分类损失
xyt_loss_weight = 0.5          # 起点/角度/长度回归

# ---- 增强损失 ----
curvature_smooth_l1_weight = 1.0    # 曲率感知平滑 L1（增强版坐标回归）
bending_energy_weight = 0.15        # 弯曲能量正则
tv_smoothness_weight = 0.1          # 总变分平滑约束
seg_loss_weight = 1.0               # 分割辅助损失

# ---- IoU 损失（二选一）----
line_iou_type = "integrated"        # "integrated" | "original"
integrated_line_iou_weight = 2.0    # 连续化 IoU（当 line_iou_type=integrated）
iou_loss_weight = 2.                # 原始离散 IoU（当 line_iou_type=original）
line_iou_length = 15                # IoU 线宽

# ---- 原始正则项（保留兼容）----
local_slope_loss_weight = 0.0       # 0 = 由 tv_smoothness 替代
curve_smooth_loss_weight = 0.0      # 0 = 由 bending_energy 替代

# ---- 消融开关 ----
loss_ablation_mode = 'all'          # all | bending_only | iou_only | baseline

# ======================== TPS 核后处理（推理阶段）========================
lane_post_smooth = dict(
    enabled=True,
    kernel_type="tps",             # tps | rbf | matern
    reg_lambda=1e-4,               # 正则化强度
)

# ======================== 训练配置 ========================
work_dirs = "work_dirs/clr/mvitv2_tusimple_enhanced"

neck = dict(type='FPN',
            in_channels=[128, 256, 512],
            out_channels=64,
            num_outs=3,
            attention=False)

test_parameters = dict(conf_threshold=0.40, nms_thres=50, nms_topk=max_lanes)

epochs = 70
batch_size = 40

optimizer = dict(type='AdamW', lr=1.0e-3)
total_iter = (3616 // batch_size + 1) * epochs
scheduler = dict(type='CosineAnnealingLR', T_max=total_iter)

eval_ep = 3
save_ep = epochs

img_norm = dict(mean=[103.939, 116.779, 123.68], std=[1., 1., 1.])
ori_img_w = 1280
ori_img_h = 720
img_h = 320
img_w = 800
cut_height = 160

train_process = [
    dict(
        type='GenerateLaneLine',
        transforms=[
            dict(name='Resize',
                 parameters=dict(size=dict(height=img_h, width=img_w)),
                 p=1.0),
            dict(name='HorizontalFlip', parameters=dict(p=1.0), p=0.5),
            dict(name='ChannelShuffle', parameters=dict(p=1.0), p=0.1),
            dict(name='MultiplyAndAddToBrightness',
                 parameters=dict(mul=(0.85, 1.15), add=(-10, 10)),
                 p=0.6),
            dict(name='AddToHueAndSaturation',
                 parameters=dict(value=(-10, 10)),
                 p=0.7),
            dict(name='OneOf',
                 transforms=[
                     dict(name='MotionBlur', parameters=dict(k=(3, 5))),
                     dict(name='MedianBlur', parameters=dict(k=(3, 5)))
                 ],
                 p=0.2),
            dict(name='Affine',
                 parameters=dict(translate_percent=dict(x=(-0.1, 0.1),
                                                        y=(-0.1, 0.1)),
                                 rotate=(-10, 10),
                                 scale=(0.8, 1.2)),
                 p=0.7),
            dict(name='Resize',
                 parameters=dict(size=dict(height=img_h, width=img_w)),
                 p=1.0),
        ],
    ),
    dict(type='ToTensor', keys=['img', 'lane_line', 'seg']),
]

val_process = [
    dict(type='GenerateLaneLine',
         transforms=[
             dict(name='Resize',
                  parameters=dict(size=dict(height=img_h, width=img_w)),
                  p=1.0),
         ],
         training=False),
    dict(type='ToTensor', keys=['img']),
]

dataset_path = './data/tusimple'
dataset_type = 'TuSimple'
test_json_file = 'data/tusimple/test_label.json'
dataset = dict(train=dict(
    type=dataset_type,
    data_root=dataset_path,
    split='trainval',
    processes=train_process,
),
val=dict(
    type=dataset_type,
    data_root=dataset_path,
    split='test',
    processes=val_process,
),
test=dict(
    type=dataset_type,
    data_root=dataset_path,
    split='test',
    processes=val_process,
))

workers = 10
log_interval = 100
num_classes = 6 + 1
ignore_label = 255
bg_weight = 0.4
lr_update_by_epoch = False