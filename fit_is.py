"""
fit_is.py - 1D Inception Score (IS) Evaluation
"""
import os
import random
import numpy as np
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
import tensorflow as tf
import tools

# Environment Configuration
os.environ['TF_XLA_FLAGS'] = '--tf_xla_enable_xla_devices'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

config = tf.compat.v1.ConfigProto()
config.gpu_options.per_process_gpu_memory_fraction = 0.99
config.gpu_options.allow_growth = True
sess = tf.compat.v1.Session(config=config)

# ================= Configuration / 全局配置 =================
# Feature extraction method ('PCA' or 'ResNet') / 特征提取方法 ('PCA' 或 'ResNet')
FEATURE_METHOD = 'PCA'

# Absolute path to the pre-trained model / 预训练模型的绝对路径
PRETRAINED_MODEL_PATH = r'./run/ResNet_classifier/checkpoint/ResNet_classifier.h5'

# Target layer name for feature extraction / 提取特征的目标层名称
TARGET_LAYER_NAME = 'dense_9'

# Data directories / 数据目录
REAL_DATA_DIR = r'.\measured_dataset'
SIMULATED_DATA_DIR = r'E.\simulated_dataset'
# ==============================================================

def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.config.experimental.enable_op_determinism()

def calculate_is(features_sim, gmm_model):
    eps = 1e-12
    p_yx = gmm_model.predict_proba(features_sim)
    p_yx = np.clip(p_yx, eps, 1.0)

    p_y = p_yx.mean(axis=0)
    p_y = np.clip(p_y, eps, 1.0)

    kl_divs = []
    for i in range(p_yx.shape[0]):
        kl = np.sum(p_yx[i] * np.log(p_yx[i]) - p_yx[i] * np.log(p_y))
        kl_divs.append(kl)

    mean_kl = np.mean(kl_divs)
    MAX_KL = 700.0
    if mean_kl > MAX_KL:
        mean_kl = MAX_KL

    is_score = np.exp(mean_kl)
    return is_score

if __name__ == '__main__':
    set_seed()
    print(f"\n>>> Current feature extraction method: [{FEATURE_METHOD}]\n")

    # 1. Load Authentic Data Base
    real_parts = tools.load_and_merge_real_data(REAL_DATA_DIR)
    real_base_data = real_parts[0].astype(np.float32)
    print(f">>> Authentic data loaded, shape: {real_base_data.shape}")

    # 2. Feature Extractor Setup
    if FEATURE_METHOD == 'PCA':
        pca = PCA(n_components=64, random_state=2026).fit(real_base_data)
        feat_real = pca.transform(real_base_data)

    elif FEATURE_METHOD == 'ResNet':
        print(f">>> Loading pre-trained model: {PRETRAINED_MODEL_PATH}")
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

    # 3. Train a GMM as a mock classifier for IS
    print(">>> Training Gaussian Mixture Model (GMM) as a mock classifier...")
    gmm = GaussianMixture(n_components=8, covariance_type='diag', random_state=2026)
    gmm.fit(feat_real)

    # 4. Define Simulated Datasets Paths
    datasets_paths = {}

    for i in range(0, 13):
        datasets_paths[f'Simulated_{i}'] = os.path.join(
            SIMULATED_DATA_DIR, f'simulated_dataset_{i}.mat'
        )

    for i in range(61, 73):
        datasets_paths[f'Simulated_{i}'] = os.path.join(
            SIMULATED_DATA_DIR, f'simulated_dataset_{i}.mat'
        )

    print("\n" + "=" * 50)
    print("=== IS Evaluation Results ===")
    print("=" * 50)

    for cat, path in datasets_paths.items():
        if os.path.exists(path):
            data_dict = tools.load_data(path)
            spectra = data_dict.get(
                'all_simulate_spectra',
                data_dict.get('test_data', data_dict.get('raw_spectra'))
            ).astype(np.float32)

            if FEATURE_METHOD == 'PCA':
                feat_sim = pca.transform(spectra)
            elif FEATURE_METHOD == 'ResNet':
                spectra_3d = np.expand_dims(spectra, axis=-1)
                feat_sim = resnet_model.predict(spectra_3d, batch_size=256, verbose=0)

            score = calculate_is(feat_sim, gmm)
            print(f"[{cat}] IS Score: {score:.16f}")
        else:
            print(f"[Warning] File not found: {path}")