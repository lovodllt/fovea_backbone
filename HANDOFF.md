# V6 视频检测交接 · 2026-12-09

V6.0 已锁权并完成 VisDrone-VID val 官方评分。V6.1 在 2026-12-09 12:07 北京时间通过开训门禁，提交为 `0a1d842`。工作区以本机 Git 为源码主线，集群仅运行其固定部署副本。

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

## V6.1 实现与门禁

[v61_model.py](v6_snn_backbone/v61_model.py) 在冷帧用当前 C5 建立跨注意力记忆，二维位置编码采用物理网格中心坐标，C4/C5 暖态部署按活跃位使用 Triton 读取 halo 并原位写缓存。训练仍走可反传路径。最终版本在独占 RTX 5090 的 96×128 暖帧短测中更新 3 个活跃块、丢块 0；C4/C5 八个缓存和最终场景记忆与 FP64 常规实现的最大绝对差为 0。

修正本地 CUDA 库和 Python 调用的参数签名后，RTX 5090 上 8 个分桶探针全部通过。正式回放在全部 441 张暖帧上选中了最小可容纳桶，每帧一次 CUDA Graph 发射，丢块 0。真实双图梯度、视频数值对照和独立全幅 FP64 均通过。

全幅 FP32 的稠密和紧凑分块路径对三个 2×2 下采样使用同一 NCHW 布局。关闭 TF32 后，P3/P4/P5 的解码距离最大绝对差分别为 `1.907e-6 / 3.815e-6 / 7.629e-6`，原上限为 `1e-5`。部署路径将普通桶加密为每 64 槽一档，复用二维位置表，并对固定容量候选执行同一 NMS。

正式门禁在 `act-env2-6597596886-x7bvs` 的独占 RTX 5090 物理卡 3 完成。在 154 张 8%–20% 活跃的暖帧上，V6.1 的 P50/P95 为 6.89/8.14 ms，Full-high 为 13.30/14.96 ms，相对加速 1.93×/1.84×，通过双分位 1.8× 门槛。[门禁回执](results/incoming/v6_v61_gate.json) · [逐帧记录](results/incoming/v6_v61_stream.json)

本机在仓库根执行 `/home/galbot/anaconda3/envs/sam3/bin/python run.py check`，需要传代码或接结果时运行 `/home/galbot/anaconda3/envs/sam3/bin/python run.py receive`。在集群的固定代码目录执行：

```bash
cd /data1/Data2Server/llt/project/fovea_backbone
/opt/perception/bin/python3 run.py sync
/opt/perception/bin/python3 run.py train --gpu 3
```

`train` 先验证指定卡的路由、数值、每帧单次图发射和 1.8× 双分位速度。全部通过后，依次执行四卡 COCO 蒸馏 24 轮、DET 微调 24 轮和 VID 双模推理。单测门禁使用 `run.py gate --gpu 3`。预测包回传到工作站后运行 `run.py score` 取得官方分数。当前训练链位于 tmux `llt:v61-gate-0a1d842`，运行目录为 `/data1/Data2Server/llt/runs/fovea_backbone/v61_train`。常规故障由接收方主动修复并告知用户，Gemini 固定会话为 `139f8150-3643-4790-b7b5-921c3f43bca6`。

## 正式启动记录

北京时间 12:12:44 完成首个 COCO 优化器更新。四卡真实探针耗时 123.6 秒，完成 288 步、18,432 图，吞吐 149.1 图/秒，各卡峰值 reserved 显存 10.75 GiB。正式运行 E1 已从 1 步推进到 129 步。按 2.34 步/秒、每轮 1,849 步及验证和存盘余量，COCO E24 初估于 17:30–17:50 完成。[探针回执](results/incoming/v6_v61_pretrain_probe.json) · [启动进度](results/incoming/v6_v61_pretrain_progress.json)

COCO 蒸馏按 5,000 张 COCO val 的最低验证损失选择骨干 EMA，VisDrone-DET 微调按 548 张 val 的最高 AP 选择检测器 EMA。锁定后的检测器在 VisDrone-VID val 全部 7 段、2,846 帧做两种模式的官方评测。本机 `fovea-v61-official-score.service` 已按 [训练链身份](results/incoming/v6_v61_chain_identity.json) 启动，收到并核验对应预测包后生成 `results/v61_vid_official.json`。

## 14:04 回传告警

14:06 在原 tmux 窗口核实训练进程 `1191623` 和四个 worker 仍在运行，进度为 E9 第 257/1,849 批，共 15,049 步。E8 权重和曲线于 14:04 写入集群。本机 relay 始终监听。启动时只手动发送了进度，遗漏集群端的持续发送进程。

已从同一训练链补传 [进度](results/incoming/v6_v61_pretrain_progress.json) 和 [COCO 验证曲线](results/incoming/v6_v61_pretrain_curves.json)。持续发送进程位于 `llt:v61-transfer`，独立部署在运行目录的 `transfer/`，提交 `2a2fe7c`。它只发送已变更的回执，未收到 HTTP 200 时继续重试。两轮自动接收分别为 14:08:51 的 15,369 步和 14:09:53 的 15,497 步。原训练进程继续执行。

## 17:49 DET 探针恢复

COCO E24 于 17:47 完成 44,376 步，进程退出码 0，最佳验证损失 0.798462。E24 C3/C4/C5 验证余弦为 0.861694/0.685897/0.651351。集群与本机的骨干 EMA SHA-256 均为 `aa79482fb582f56b13625c7a821fc60515bdce4167ca1d9a047ea7fd2458670e`。[完成回执](results/incoming/v6_v61_pretrain_COMPLETE.json)

17:49 的 DET 探针因共享卡分配上限 12.05 GiB 在 rank 1 OOM。原始记录归档到集群运行目录 `job_attempts/finetune_probe_1749_oom/`。恢复提交 `2c4898a` 从每次准入实测的最小空闲显存扣除 3,072 MiB。GPU 0–2 和 GPU 3 的分配比例分别为 0.7907 和 0.8909。恢复入口 `run.py train --gpu 3 --det-only` 要求原门禁和 COCO 完成回执，校验后复用原骨干、链身份和评分等待程序。四卡探针保持每卡 B4、全局有效 16，120.04 秒完成 426 步，吞吐 56.8 图/秒，峰值预留显存 14.63 GiB。[DET 探针](results/incoming/v6_v61_finetune_probe_probe.json)

正式 DET 在 `llt:v61-det-2c4898a` 运行，PID `1195657`。E1 完成 6,471 图和 405 步，耗时 134.0 秒，训练损失 1.8940。18:19:04，`llt:v61-transfer` 自动送达 E2 第 128 步（累计 533 步）的进度与 E1 曲线。按首轮和探针的实测步速，计入每三轮一次的验证与存盘余量，预计 DET E24 于北京时间 19:07–19:20 完成。后续由原链运行两种 VID 模式，本机官方评分程序保持等待该链的预测包。[DET 进度](results/incoming/v6_v61_finetune_progress.json) · [DET 曲线](results/incoming/v6_v61_finetune_curves.json)
