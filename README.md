# 面向山西焦化园区的跨设备低浓度气体识别方法

本仓库仅保留最新研究路线：**跨设备低浓度气体识别**（基于分级幅值缩放增强与气敏阵列时序数据），以及对应的压力测试、论文初稿、图表和复现脚本。

> 原阶段 0—11（管廊联合预警、Bonn RGB-D、S1 仿真等）与 2026-10-20 混合气选源探索文件已从工作区移除，历史版本仍保留在 Git 提交记录中（如 `main` 分支与 `bb7b851`）。

## 目录结构

- `docs/`：最新论文初稿、投稿版 Word 及会议汇报稿
  - `面向山西焦化园区的跨设备低浓度气体识别方法_投稿初稿_2026-10-23.md`
  - `面向山西焦化园区的跨设备低浓度气体识别方法_投稿版_2026-10-24.docx`
  - `大创项目纯气体方向会议汇报稿_2026-10-24.docx`
- `experiments/uci361_low_concentration/`：UCI 361 主实验、对照实验、迭代收敛复核、UCI 487 跨传感器脚本与绘图代码
- `experiments/uci270_high_to_low_stress/`：UCI 270 长期漂移压力测试脚本与结果
- `results/uci487_cross_device_2026_10_23/`：UCI 487 跨传感器低浓度 CO 压力测试特征、预测与汇总结果
- `论文结果图_期刊重构版_2026-10-24/`：论文正文 4 张结果图（PNG / SVG / PDF）
- `data/`：公开数据集清单、校验与下载说明（详见 `data/README_public_datasets.md`；原始压缩包位于 `data/raw/`，不提交到 Git）
- `scripts/`：数据集下载、Word 排版与汇报稿生成脚本
- `deliverables/`：打包交付材料

## 快速复核

安装依赖：

```bash
python -m pip install -r requirements-eda.txt
```

直接复核主实验结果（无需重新下载原始压缩包）：

```bash
python experiments/uci361_low_concentration/paper_preflight_2026_10_22.py
```

如需下载并校验三套公开原始数据集（UCI 361 / 270 / 487，合计约 380 MB）：

```bash
python scripts/download_paper_datasets.py
```

更多复现步骤与数据集边界见 [data/README_public_datasets.md](data/README_public_datasets.md)。

## 研究边界

- 三套数据集（UCI 361、UCI 270、UCI 487）均独立评估，不拼接训练、不计算跨数据集总准确率。
- 三档幅值缩放因子（`0.50, 0.75, 1.00`）是在同一五台设备上的探索性对比后确定的回顾性结果，尚无完全未见过的独立设备。
- 研究仅针对公开受控气敏数据集，不代表已完成焦化园区现场试验或工业安全认证。
