# NSQE & A-NSQE: Natural Spectra Quality Evaluator

[English](#english) | [简体中文](#简体中文)

---

<a name="english"></a>

## Statistical Similarity Assessment of Simulated and Experimental Raman Spectra for Neural Network Training

**This repository provides the implementation accompanying our manuscript.**

### 1. Overview
**Natural Spectra Quality Evaluator (NSQE)** and its advanced variant (**A-NSQE**) provide a natural-scene-statistics-based pre-training evaluation framework for objectively quantifying the **statistical similarity** between simulated Raman spectra and experimental reference spectra.

- Extracts 1D natural spectral statistical (NSS) features from authentic reference spectra to construct a multivariate Gaussian (MVG) benchmark model:
  - **NSQE (6D)**: 1D MSCN intensity distribution (GGD) + adjacent MSCN pairwise products (AGGD).
  - **A-NSQE (16D)**: NSQE + second-order gradient magnitudes (Weibull) + 3-scale 1D Log-Gabor subband responses (GGD) + coefficients of variation (CV).
- Computes the single-point **Mahalanobis distance** between candidate simulated spectra and the experimental MVG reference.
- **Lower NSQE / A-NSQE scores** indicate closer statistical alignment with authentic experimental spectra, enabling rapid, low-cost screening of candidate training data sets prior to neural-network training.

### 2. Environment & Dependencies
- Python 3.8, TensorFlow 2.10 (CUDA 11.2 / cuDNN 8.1 recommended for GPU training and inference).
- Install Python dependencies:
```bash
pip install -r requirements.txt
```

### 3. Quick Start: Calculating NSQE and A-NSQE

#### Step 1. Prepare the data

Download the experimental and simulated Raman spectra from [ScienceDB](https://doi.org/10.57760/sciencedb.37554).

For a minimal example, download the following two files and place them in their corresponding directories:

| File | Description |
|---|---|
| `measured_dataset/baseline_data.npy` | Experimental Raman spectra for constructing the reference model |
| `simulated_dataset/simulated_dataset_1.npy` | Simulated Raman spectra to be evaluated |

Both files should contain two-dimensional NumPy arrays of shape `(N, L)`, where `N` is the number of spectra and `L` is the spectral length.

**No neural network training or pretrained model checkpoints are required for NSQE or A-NSQE evaluation.**

#### Step 2. Configure the evaluator

Open `NSQE.py` and specify the paths to the reference and simulated spectra:

```python
baseline_npy_path = r'.\measured_dataset\baseline_data.npy'
test_npy_path = r'.\simulated_dataset\simulated_dataset_1.npy'
```

Select the desired feature configuration using `current_config`:

```python
current_config = {
    'mscn': True,
    'mscn_pair': True,
    'gradient': True,
    'log_gabor': True,
    'dispersion': True
}
```

| Feature module | NSQE (6D) | A-NSQE (16D) |
|---|:---:|:---:|
| `mscn` | True | True |
| `mscn_pair` | True | True |
| `gradient` | False | True |
| `log_gabor` | False | True |
| `dispersion` | False | True |

A-NSQE is enabled by default.

#### Step 3. Run the evaluation

Execute the following command from the repository root:

```bash
python NSQE.py
```

The program reports the number of evaluated spectra, the mean quality score, the reference model construction time, and the evaluation time.

#### Step 4. Interpret the results

The data set score is calculated as the mean Mahalanobis distance of individual simulated spectral feature vectors from the experimental reference mean, using the reference covariance matrix.

**A lower score indicates greater statistical similarity between the simulated and experimental spectra in the selected feature space.**

To evaluate your own simulated Raman spectra, replace `test_npy_path` with the path to your data while keeping the experimental reference and feature configuration consistent across candidate data sets.

### 4. Directory Structure & Data Availability
- `measured_dataset/`: Experimental microplastic Raman spectral data sets (8 polymer types across 8 acquisition conditions, 19,200 spectra in total; `baseline_data.npy` contains the 3,840 reference spectra).
- `simulated_dataset/`: 73 simulated Raman spectral data sets (`0–72`):
  - `0`: Pristine Voigt spectra superimposed with experimentally measured sample-free instrumental noise;
  - `1–36`: Fixed peak/baseline settings with systematically varied Gaussian, Poisson, and spike noise parameters;
  - `37–48`: Randomized peak profiles and polynomial baselines under fixed noise settings;
  - `49–60`: Varying training sample sizes (`2,500`, `5,000`, `10,000`) across four representative fidelity tiers;
  - `61–72`: Noise-augmented experimental training sets for low-SNR microplastic classification.
- `run_reconstruction/`: Saved ResUNet checkpoints for spectral denoising and baseline correction.
- `run_classification/`: Saved 1D SE-ResNet checkpoints for microplastic spectral classification.
- `run/`: Pretrained 1D SE-ResNet feature extractor checkpoints for generative metric benchmarking.

**Data Availability**: Full experimental data sets, simulated data sets, and trained model checkpoints are publicly available via ScienceDB: https://doi.org/10.57760/sciencedb.37554 (V2 under review)

### 5. Core Scripts

#### Training & Downstream Evaluation
- `train_reconstruction.py`: Trains the 1D ResUNet for simultaneous Raman spectral denoising and baseline correction.
- `fit_reconstruction.py`: Evaluates trained reconstruction models on the standardized test set across 11 regression and similarity metrics.
- `predict_reconstruction.py`: Applies trained reconstruction models to experimental microplastic spectra and plots multi-condition comparisons.
- `train_classification.py`: Batch training script for 1D SE-ResNet microplastic classification models.
- `predict_classification.py`: Cross-evaluates trained classification models across experimental test sets (`Measured 2–8`) and computes metric-accuracy correlations.
- `SE_ResUNet.py`: Neural network definitions (1D ResUNet for reconstruction and 1D SE-ResNet for classification).
- `tools.py`: Shared data loading, preprocessing, and quantitative evaluation utilities.

#### Conventional 1D-Adapted Generative Metrics & Fourier Distance
- `fit_kld.py`: 1D Kullback–Leibler Divergence (`FEATURE_METHOD = 'PCA'` or `'ResNet'`) and Fourier Distance (`FEATURE_METHOD = 'FD'`, i.e., `KLD-FD`, computing the mean pairwise discrete KL divergence over full-length DFT magnitude probability distributions following Huang et al., *Anal. Chem.* **2025**, *97*, 27151–27159).
- `fit_fid.py`: 1D Fréchet Inception Distance (FID).
- `fit_kid.py`: 1D Kernel Inception Distance (KID).
- `fit_is.py`: 1D adapted Inception Score (IS) using an 8-component Gaussian Mixture Model (GMM).

### 6. Summary Tables
- `Batch_Evaluation_Results.xlsx`: Downstream spectral reconstruction performance (11 metrics, 5 random seeds per data set) for models trained on simulated data sets `Simulated_0` to `Simulated_60`.
- `NSQE_Correlation coefficient.xlsx`: SRCC, PLCC, and p-values between the 8 NSQE feature variants and 11 downstream reconstruction metrics across the 49 reconstruction training sets (`Simulated_0` to `Simulated_48`).
- `generative model assessment metrics.xlsx`: Evaluation scores (`NSQE`, `A-NSQE`, Fourier distance `KLD-FD`, and SE-ResNet/PCA-based `KLD`, `FID`, `KID`, `IS`) for the 12 classification augmentation data sets (`Simulated_61` to `Simulated_72`).

---

<a name="简体中文"></a>

## 面向神经网络训练的模拟拉曼光谱与实测光谱统计相似性评估

**本仓库为论文配套代码库。**

### 1. 简介
**自然光谱质量评价器（NSQE）** 及其增强版本（**A-NSQE**）是一种基于自然场景统计（NSS）的神经网络训练前数据集评估框架，用于客观量化模拟拉曼光谱与目标实验参考光谱之间的**统计分布相似性**。

- 从实测参考拉曼光谱中提取一维自然光谱统计特征，构建多元高斯（MVG）基准模型：
  - **NSQE（6 维）**：一维 MSCN 系数分布特征（GGD 拟合）+ 相邻 MSCN 系数乘积分布特征（AGGD 拟合）。
  - **A-NSQE（16 维）**：在 NSQE 基础上引入二阶梯度幅值特征（Weibull 拟合）、三尺度一维 Log-Gabor 频域子带特征（GGD 拟合）以及原始谱与一阶差分的变异系数（CV）。
- 计算待评估模拟光谱特征相对于实测 MVG 基准模型的单点**马氏距离（Mahalanobis distance）**。
- **评分越低**，表明模拟光谱在统计特征空间中与目标实测光谱越接近，可在神经网络训练前低成本快速筛选高质量候选训练集。

### 2. 运行环境
- Python 3.8，TensorFlow 2.10（GPU 训练与推理建议配置 CUDA 11.2 / cuDNN 8.1）。
- 安装依赖：
```bash
pip install -r requirements.txt
```

### 3. 快速计算 NSQE 与 A-NSQE
#### 步骤 1. 准备数据

从 [ScienceDB](https://doi.org/10.57760/sciencedb.37554) 下载实测与模拟拉曼光谱数据。

运行最小示例仅需下载以下两个文件，并将其放置于对应目录：

| 文件 | 说明 |
|---|---|
| `measured_dataset/baseline_data.npy` | 用于构建参考模型的实测拉曼光谱 |
| `simulated_dataset/simulated_dataset_1.npy` | 待评价的模拟拉曼光谱 |

两个文件均应为形状为 `(N, L)` 的二维 NumPy 数组，其中 `N` 为光谱数量，`L` 为单条光谱的采样点数。

**计算 NSQE 或 A-NSQE 无需训练神经网络，也无需下载预训练模型权重。**

#### 步骤 2. 配置评价器

打开 `NSQE.py`，指定实测参考光谱与待评价模拟光谱的文件路径：

```python
baseline_npy_path = r'.\measured_dataset\baseline_data.npy'
test_npy_path = r'.\simulated_dataset\simulated_dataset_1.npy'
```

通过 `current_config` 选择所需的特征配置：

```python
current_config = {
    'mscn': True,
    'mscn_pair': True,
    'gradient': True,
    'log_gabor': True,
    'dispersion': True
}
```

| 特征模块 | NSQE（6维） | A-NSQE（16维） |
|---|:---:|:---:|
| `mscn` | True | True |
| `mscn_pair` | True | True |
| `gradient` | False | True |
| `log_gabor` | False | True |
| `dispersion` | False | True |

默认启用 A-NSQE。

#### 步骤 3. 运行评价程序

在项目根目录下执行以下命令：

```bash
python NSQE.py
```

程序将输出待评价光谱数量、数据集平均评分、参考模型构建时间及评分计算时间。

#### 步骤 4. 结果解释

以实测参考光谱统计特征的均值向量和协方差矩阵为基准，计算各条模拟光谱特征向量的马氏距离，并以其平均值作为数据集评分。

**评分越低，表明模拟光谱与实测参考光谱在所选统计特征空间中的统计相似性越高。**

如需评价自行生成的模拟拉曼光谱，只需将 `test_npy_path` 替换为相应的数据文件路径，并在不同候选数据集之间保持实测参考数据及特征配置一致。

### 4. 目录结构与数据获取
- `measured_dataset/`：实测微塑料拉曼光谱数据集（8 种聚合物 × 8 种采集条件，共 19,200 条；`baseline_data.npy` 为构建参考模型的 3,840 条基准光谱）。
- `simulated_dataset/`：73 组模拟拉曼光谱数据集（`0–72`）：
  - `0`：叠加实测无样品仪器噪声的匹配基准数据集；
  - `1–36`：固定峰形与基线、系统改变高斯/泊松/尖峰噪声参数的模拟数据集；
  - `37–48`：固定噪声参数、随机改变峰形与多项式基线的对照数据集；
  - `49–60`：四个统计相似性等级下不同训练样本规模（`2,500`、`5,000`、`10,000`）的对照数据集；
  - `61–72`：面向低信噪比微塑料分类任务的参数化混合噪声增强训练集。
- `run_reconstruction/`：光谱重建（去噪与基线校正）模型的训练权重目录。
- `run_classification/`：微塑料光谱分类模型的训练权重目录。
- `run/`：用于计算传统生成指标的预训练 1D SE-ResNet 特征提取模型目录。

**数据获取**：本研究所用的实测数据集、模拟数据集及模型权重可通过 ScienceDB 获取：https://doi.org/10.57760/sciencedb.37554 (V2待审核)

### 5. 脚本说明

#### 模型训练与下游评估脚本
- `train_reconstruction.py`：一维 ResUNet 光谱去噪与基线校正模型训练脚本。
- `fit_reconstruction.py`：调用训练好的重建模型在标准化测试集上计算 11 项光谱重建评价指标。
- `predict_reconstruction.py`：调用重建模型处理实测微塑料光谱并绘制对比图、导出处理结果。
- `train_classification.py`：一维 SE-ResNet 微塑料光谱分类模型批量训练脚本。
- `predict_classification.py`：调用训练好的分类模型在实测测试集（`Measured 2–8`）上进行交叉测试与相关性分析。
- `SE_ResUNet.py`：定义项目中使用的神经网络架构（重建 ResUNet 与分类 SE-ResNet）。
- `tools.py`：数据读取、预处理与评价指标计算工具库。

#### 传统生成模型评价指标与傅里叶距离脚本
- `fit_kld.py`：一维 Kullback–Leibler 散度（`FEATURE_METHOD = 'PCA'` 或 `'ResNet'`）及傅里叶距离（`FEATURE_METHOD = 'FD'`，即 `KLD-FD`，基于全长离散傅里叶变换幅值归一化概率分布的成对离散 KL 散度均值，复现 Huang 等人 *Anal. Chem.* **2025**, *97*, 27151–27159 方法）计算脚本。
- `fit_fid.py`：一维 Fréchet Inception 距离（FID）计算脚本。
- `fit_kid.py`：一维核 Inception 距离（KID）计算脚本。
- `fit_is.py`：基于 8 组分高斯混合模型（GMM）的一维适配 Inception 评分（IS）计算脚本。

### 6. 表格
- `Batch_Evaluation_Results.xlsx`：模拟数据集 `Simulated_0` ~ `Simulated_60`（共 61 组，每组 5 个随机种子）训练的模型在标准化测试集上的 11 项重建性能汇总。
- `NSQE_Correlation coefficient.xlsx`：49 组重建模拟数据集（`Simulated_0` ~ `Simulated_48`）上 8 种 NSQE 特征变体与 11 项重建指标之间的 SRCC、PLCC 及显著性 p 值。
- `generative model assessment metrics.xlsx`：12 组分类增强数据集（`Simulated_61` ~ `Simulated_72`）的 `NSQE`、`A-NSQE`、傅里叶距离（`KLD-FD`）及 8 项传统生成指标评分。