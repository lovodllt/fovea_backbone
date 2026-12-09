# V6 视频检测交接 · 2026-12-09

V6.0 已锁权并完成 VisDrone-VID val 官方评分。V6.1 已完成三处模型修复，尚未开训。工作区以本机 Git 为源码主线，集群仅运行其固定部署副本。

## 已验收的结果

7 段、2,846 帧，作者工具版本 `b5712fb`。延迟为独占 RTX 5090、B=1，从已解码 RGB 到 CPU 检测框，包含后处理。Full-high 与 Event 在同一批帧上交替计时。

| 模式 | 视频 AP | AP50 | P50 / P95（ms） |
|---|---:|---:|---:|
| Full-high E12 | 24.04 | 51.32 | 13.35 / 14.90 |
| V6.0 E24 每帧稠密 | 17.37 | 41.97 | 11.20 / 12.64 |
| V6.0 E24 脉冲流式 | 10.44 | 27.74 | 6.44 / 10.37 |

流式相对 Full-high 全量加速 **2.07× / 1.44×**，8%–20% 活跃子集 596 帧为 **2.16× / 1.94×**。流式相对自身稠密下降 6.93 AP。V6.0 DET val 为 22.58 AP / 45.69 AP50，Full-high 为 29.19 / 52.75。完整官方回执见 [v60_official.json](results/v60_official.json)，逐段时延见 [v60_vid.json](results/v60_vid.json)，历史同轮 DET 结果见 [det_milestones.csv](results/det_milestones.csv)。

## 唯一配置与锁权

[project_config.py](project_config.py) 定义训练、评测、数据及权重路径。本机使用现有 Conda 环境 `sam3`。本机项目为 `/home/galbot/Documents/ChatGPT/深度学习/work/fovea_backbone`，权重在 `assets/weights/`，数据原件在 `assets/datasets/`。集群为 `act-env2`，根目录 `/data1/Data2Server/llt`。

| 集群资源（相对根目录） | 用途 |
|---|---|
| `project/fovea_backbone/` | 唯一源码部署目录 |
| `datasets/coco2017/`、`datasets/visdrone_det2019_stage1b/`、`datasets/visdrone_vid2019/VisDrone2019-VID-val/` | COCO 118,287/5,000，DET 6,471/548，VID 2,846 帧 |
| `weights/convnext_tiny-983f1562.pth` | 冻结教师 |
| `weights/fovea_backbone/` | Full-high `full_high_e12.pt`（74d47c2f）、V6.0 `v60_backbone_ema.pt`（c44f9428）、`v60_detector_ema.pt`（bc8cc05c） |
| `runs/fovea_backbone/`、`results/fovea_backbone/` | 新运行、独立回传产物 |

## 新会话从这里开始

[v61_model.py](v6_snn_backbone/v61_model.py) 在冷帧用当前 C5 建立跨注意力记忆，二维位置编码采用物理网格中心坐标，C4/C5 暖态部署按活跃位使用 Triton 读取 halo 并原位写缓存。训练仍走可反传路径。最终版本在独占 RTX 5090 的 96×128 暖帧短测中更新 3 个活跃块、丢块 0；C4/C5 八个缓存和最终场景记忆与 FP64 常规实现的最大绝对差为 0。

**优先修复真实分桶并复验。** 先前的 CUDA 12.8 条件图在设备计数正确时选错了分支，例如活动数 1 应选桶 1，实测仍为桶 0。独立全幅 FP64 对照通过，上一版 FP32 解码框最大差 `1.526e-5`，超过 `1e-5`。这些均是长训前的未通过项。新会话沿用原门槛，不调低阈值。

本机在仓库根执行 `/home/galbot/anaconda3/envs/sam3/bin/python run.py check`，需要传代码或接结果时运行 `/home/galbot/anaconda3/envs/sam3/bin/python run.py receive`。在集群的固定代码目录执行：

```bash
cd /data1/Data2Server/llt/project/fovea_backbone
/opt/perception/bin/python3 run.py sync
/opt/perception/bin/python3 run.py train --gpu 0
```

`train` 先测指定卡的路由、数值、每帧单次图发射和 1.8× 双分位速度。全部通过后，才依次执行四卡 COCO 蒸馏 24 轮、DET 微调 24 轮和 VID 双模推理。只测门禁可用 `run.py gate --gpu 0`。预测包回传到工作站后运行 `run.py score` 取得官方分数。常规故障由接收方主动修复并告知用户，Gemini 固定会话为 `139f8150-3643-4790-b7b5-921c3f43bca6`。
