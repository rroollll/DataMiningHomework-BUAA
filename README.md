# 数据挖掘导论 2026 课程大作业

石若霖（24373369，计算机学院）

- [代码仓库（GitHub）](https://github.com/rroollll/DataMiningHomework-BUAA)
- [实现报告 PDF](docs/数据挖掘导论课程报告.pdf)
- [小组分工说明 PDF](docs/小组分工说明.pdf)

## 环境配置

使用 Python 3.12、NumPy 2.3.5 和 Pillow 13.0.0。在 macOS 或 Linux 的终端执行以下命令。

```bash
git clone https://github.com/rroollll/DataMiningHomework-BUAA.git
cd DataMiningHomework-BUAA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

使用 Windows PowerShell 时，可用 `py -3.12 -m venv .venv` 创建环境，再用 `.venv\Scripts\python.exe` 执行安装依赖和运行实验的 Python 命令。

## 准备数据

从[课程数据集下载地址](https://bhpan.buaa.edu.cn/link/AA29E06E1DF21C419D9A1F56FFB409B665)获取 Cluster.zip、Image_Anomaly_Detection.zip、weather.csv 和 thyroid.zip。将压缩包解压，按以下结构放在仓库根目录下，保留标签文件和图像子目录。

```text
DM_2026_Dataset/
├── Cluster/
│   ├── cluster_labels.json
│   └── dataset/                 # 600 张 PNG 图像
├── Image_Anomaly_Detection/
│   ├── image_anomaly_labels.json
│   ├── hazelnut/                # train/good/、train/bad/、test/
│   └── zipper/                  # train/good/、train/bad/、test/
├── weather.csv
└── thyroid/
    ├── train-set.csv
    └── test-set.csv
```

## 运行方法

在仓库根目录执行以下命令。每项实验均可独立运行。

```bash
python 任务1_图像无监督聚类/run_clustering.py
python 任务2_图像异常检测/run_detection.py
python 任务3_时间序列预测/run_forecast.py
python 任务4_无监督疾病判断/run_detection.py
```

任务 1、2、4 支持 `--data-dir` 指定数据目录。任务 3 支持 `--data` 指定天气 CSV 的路径。

脚本默认将 `metrics.json` 和逐样本结果写到对应任务的 `results/`，将图表写到 `figures/`。任务 2、3、4 可用 `--output-dir` 指定其他输出目录。

## 实验结果

| 任务 | 方法与主要结果 |
| --- | --- |
| 1. 图像无监督聚类 | HOG、颜色直方图和 LBP 经 PCA 降维后运行 K-means。600 张图像的匹配准确率为 100%，ARI 和 NMI 均为 1.0000，轮廓系数为 0.6756。 |
| 2. 图像异常检测 | 验证集选出混合逻辑回归，榛子与拉链的测试 F1 分别为 0.5000 和 0.9333。榛子局部近邻对照的测试 F1 为 0.8276。 |
| 3. 时间序列预测 | 持久性基线测试 RMSE 为 3.5300 ppm，全指标线性岭回归为 3.4184 ppm，验证集选出的非线性岭回归为 3.7762 ppm。 |
| 4. 无监督疾病判断 | 15 近邻仅用正常样本拟合与校准，测试 AUROC 为 0.9789，检出 89/94 条患病记录，有 109 条误报。马氏距离对照的 F1 为 0.6667。 |
