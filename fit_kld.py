"""
fit_kld.py - 1D Kullback-Leibler Divergence (KLD) & Fourier Distance (KLD-FD) Evaluation

修改日志 (Changelog):
- 2026-12-31 09:51: 新增傅里叶距离 (KLD-FD, FEATURE_METHOD='FD') 计算逻辑（严格遵循 Huang et al., Anal. Chem. 2025, 97, 27151-27159 全长 DFT 幅值概率分布与成对离散 KL 散度均值）；同时兼容 baseline_data.npy 参考集与 simulated_dataset_0~72 数据集读取。
"""
import os
import random
import numpy as np
from sklearn.decomposition import PCA

try:
    import tensorflow as tf
except ImportError:
    tf = None

# Environment Configuration
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

if tf is not None:
    config = tf.compat.v1.ConfigProto()
    config.gpu_options.per_process_gpu_memory_fraction = 0.99
    config.gpu_options.allow_growth = True
    sess = tf.compat.v1.Session(config=config)

# ================= Configuration / 全局配置 =================
# Feature extraction method ('PCA', 'ResNet', or 'FD') / 特征提取与评估方法 ('PCA', 'ResNet' 或 'FD' 傅里叶距离 KLD-FD)
FEATURE_METHOD = 'FD'

# Absolute path to the pre-trained model / 预训练模型的绝对路径
PRETRAINED_MODEL_PATH = r'./run/ResNet_classifier/checkpoint/ResNet_classifier.h5'

# Target layer name for feature extraction / 提取特征的目标层名称
TARGET_LAYER_NAME = 'dense_9'

# Data directories / 数据目录
REAL_DATA_DIR = r'.\measured_dataset'
SIMULATED_DATA_DIR = r'.\simulated_dataset'
# ==============================================================

def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    if tf is not None:
        tf.random.set_seed(seed)
        tf.config.experimental.enable_op_determinism()

def calculate_kld(features_real, features_sim):
    eps = 1e-6
    mu1, sigma1 = features_real.mean(axis=0), np.cov(features_real, rowvar=False) + np.eye(features_real.shape[1]) * eps
    mu2, sigma2 = features_sim.mean(axis=0), np.cov(features_sim, rowvar=False) + np.eye(features_sim.shape[1]) * eps

    inv_sigma2 = np.linalg.inv(sigma2)
    diff = mu2 - mu1
    d = features_real.shape[1]

    sign1, logdet1 = np.linalg.slogdet(sigma1)
    sign2, logdet2 = np.linalg.slogdet(sigma2)

    kl = 0.5 * ((logdet2 - logdet1) - d + np.trace(np.dot(inv_sigma2, sigma1)) + np.dot(diff.T, np.dot(inv_sigma2, diff)))
    return float(kl)

def fft_prob_distribution(spectra, eps=1e-12):
    """
    计算光谱的全长离散傅里叶变换 (DFT) 幅值归一化概率分布 P(k)
    严格遵循 Huang et al. (Anal. Chem. 2025, 97, 27151-27159) Eq.(3)-(6)
    """
    spectra_2d = np.asarray(spectra, dtype=np.float64)
    if spectra_2d.ndim == 3:
        spectra_2d = spectra_2d.reshape(spectra_2d.shape[0], -1)
    if spectra_2d.ndim != 2:
        raise ValueError(f"Expected 2D array (n_spectra, n_points), got {spectra_2d.shape}")

    amp = np.abs(np.fft.fft(spectra_2d, axis=1))
    row_sums = np.sum(amp, axis=1, keepdims=True)
    prob = amp / np.maximum(row_sums, eps)
    if np.any(prob <= 0.0):
        prob = np.maximum(prob, eps)
        prob = prob / np.sum(prob, axis=1, keepdims=True)
    return prob

def calculate_kld_fd(prob_real, prob_sim, mean_log_prob_real=None):
    """
    计算傅里叶距离 (Fourier Distance, KLD-FD)：成对离散 KL 散度的全局均值
    严格遵循 Huang et al. (Anal. Chem. 2025, 97, 27151-27159) Eq.(7)-(9)：
        KLD-FD = (1 / (N * M)) * sum_i sum_j sum_k P_sim^(i)(k) * ln(P_sim^(i)(k) / P_real^(j)(k))
    采用代数恒等式向量化展开，与双层循环在 float64 机器精度 (~1e-15) 内完全等价。
    """
    if mean_log_prob_real is None:
        mean_log_prob_real = np.mean(np.log(prob_real), axis=0)
    term_self = float(np.mean(np.sum(prob_sim * np.log(prob_sim), axis=1)))
    term_cross = float(np.sum(np.mean(prob_sim, axis=0) * mean_log_prob_real))
    return term_self - term_cross

def load_reference_spectra(real_data_dir):
    """加载实测参考基准光谱：优先从 8 个实测 .mat 子文件切分合并，若不存在则回退读取 baseline_data.npy"""
    first_mat = os.path.join(real_data_dir, 'measured_dataset_1.mat')
    baseline_npy = os.path.join(real_data_dir, 'baseline_data.npy')
    if os.path.exists(first_mat):
        import tools
        real_parts = tools.load_and_merge_real_data(real_data_dir)
        return real_parts[0]
    if os.path.exists(baseline_npy):
        return np.load(baseline_npy, allow_pickle=True)
    raise FileNotFoundError(f"Neither measured_dataset_1.mat nor baseline_data.npy found in: {real_data_dir}")

def load_simulated_spectra(path):
    """从 .npy 或 .mat 数据集中提取模拟光谱二维矩阵"""
    ext = os.path.splitext(path)[-1].lower()
    if ext == '.npy':
        spectra = np.load(path, allow_pickle=True)
    else:
        import scipy.io as sio
        data_dict = sio.loadmat(path)
        for key in ('test_data', 'all_simulate_spectra', 'raw_spectra'):
            if key in data_dict:
                spectra = np.asarray(data_dict[key])
                break
        else:
            raise KeyError(f"No recognized spectra key found in {path}")
    if spectra.ndim == 3:
        spectra = spectra.reshape(spectra.shape[0], -1)
    return spectra

if __name__ == '__main__':
    set_seed()
    if FEATURE_METHOD not in ('PCA', 'ResNet', 'FD'):
        raise ValueError(f"Unsupported FEATURE_METHOD: {FEATURE_METHOD}. Choose from 'PCA', 'ResNet', or 'FD'.")
    print(f"\n>>> Current evaluation method: [{FEATURE_METHOD}]\n")

    # 1. Load Authentic Data Base
    real_raw = load_reference_spectra(REAL_DATA_DIR)
    real_base_data = real_raw.astype(np.float32)
    print(f">>> Authentic data loaded, shape: {real_base_data.shape}")

    # 2. Feature Extractor Setup
    if FEATURE_METHOD == 'PCA':
        pca = PCA(n_components=64, random_state=2026).fit(real_base_data)
        feat_real = pca.transform(real_base_data)

    elif FEATURE_METHOD == 'ResNet':
        if tf is None:
            raise ImportError("TensorFlow is required when FEATURE_METHOD='ResNet'.")
        print(f">>> Loading pre-trained model: {PRETRAINED_MODEL_PATH}")
        if not os.path.exists(PRETRAINED_MODEL_PATH):
            raise FileNotFoundError(f"Model file not found. Please check path: {PRETRAINED_MODEL_PATH}")

        import tools
        custom_objects = tools.load_custom_objects('SE_ResNet_classification')
        full_model = tf.keras.models.load_model(PRETRAINED_MODEL_PATH, custom_objects=custom_objects, compile=False)

        resnet_model = tf.keras.Model(
            inputs=full_model.input,
            outputs=full_model.get_layer(TARGET_LAYER_NAME).output,
            name='Pretrained_Feature_Extractor'
        )
        resnet_model.trainable = False
        print(f">>> Successfully extracted layer [{TARGET_LAYER_NAME}] as feature space")

        real_base_data_3d = np.expand_dims(real_base_data, axis=-1)
        feat_real = resnet_model.predict(real_base_data_3d, batch_size=256, verbose=0)

    elif FEATURE_METHOD == 'FD':
        prob_real_fd = fft_prob_distribution(real_raw)
        mean_log_prob_real_fd = np.mean(np.log(prob_real_fd), axis=0)

    # 3. Define Simulated Datasets Paths (scan 0..72, preferring .npy then .mat)
    datasets_paths = {}
    for i in range(0, 73):
        npy_p = os.path.join(SIMULATED_DATA_DIR, f'simulated_dataset_{i}.npy')
        mat_p = os.path.join(SIMULATED_DATA_DIR, f'simulated_dataset_{i}.mat')
        if os.path.exists(npy_p):
            datasets_paths[f'Simulated_{i}'] = npy_p
        elif os.path.exists(mat_p):
            datasets_paths[f'Simulated_{i}'] = mat_p

    metric_label = "KLD-FD Score" if FEATURE_METHOD == 'FD' else f"KLD ({FEATURE_METHOD}) Score"
    print("\n" + "=" * 55)
    print(f"=== {metric_label} Evaluation Results ===")
    print("=" * 55)

    if not datasets_paths:
        print(f"[Warning] No simulated_dataset_*.npy/.mat files found in: {SIMULATED_DATA_DIR}")

    for cat, path in datasets_paths.items():
        spectra_raw = load_simulated_spectra(path)

        if FEATURE_METHOD == 'PCA':
            feat_sim = pca.transform(spectra_raw.astype(np.float32))
            score = calculate_kld(feat_real, feat_sim)
        elif FEATURE_METHOD == 'ResNet':
            spectra_3d = np.expand_dims(spectra_raw.astype(np.float32), axis=-1)
            feat_sim = resnet_model.predict(spectra_3d, batch_size=256, verbose=0)
            score = calculate_kld(feat_real, feat_sim)
        elif FEATURE_METHOD == 'FD':
            prob_sim_fd = fft_prob_distribution(spectra_raw)
            score = calculate_kld_fd(prob_real_fd, prob_sim_fd, mean_log_prob_real_fd)

        print(f"[{cat}] {metric_label}: {score:.16f}")