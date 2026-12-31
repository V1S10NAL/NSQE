"""
tSNE_FigS3.py
对 8 种微塑料实测拉曼光谱在原始光谱空间、MSCN 空间及 A-NSQE 特征空间中执行 t-SNE 降维可视化。

修改日志 (Changelog):
- 2026-12-25 12:58: 新增 compute_confidence_ellipse_points() 与 export_tsne_origin_excel()，
  导出 tSNE_FigS3_Origin.xlsx。
"""

import os
import time
from datetime import datetime
import numpy as np
import openpyxl
import scipy.io as sio
import matplotlib.pyplot as plt
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import matplotlib.colors as mcolors
from matplotlib.patches import Ellipse
from scipy.stats import chi2
import tools

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.size'] = 8
plt.rcParams['axes.titlesize'] = 8
plt.rcParams['axes.labelsize'] = 8
plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8
plt.rcParams['legend.fontsize'] = 8
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['axes.linewidth'] = 1
plt.rcParams['xtick.major.width'] = 1
plt.rcParams['ytick.major.width'] = 1
plt.rcParams['ytick.minor.width'] = 1
plt.rcParams['xtick.minor.width'] = 1
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

def fspecial_gaussian_1d(window_size, sigma):
    half_size = window_size // 2
    x = np.linspace(-half_size, half_size, window_size)
    gauss = np.exp(-x**2 / (2 * sigma**2))
    return gauss / gauss.sum()

def compute_1d_mscn(spectrum, window_size=7):
    spectrum = spectrum.astype(np.float64)
    sigma = 7.0 / 6.0
    window = fspecial_gaussian_1d(window_size, sigma)
    pad_len = window_size // 2
    padded = np.pad(spectrum, pad_len, mode='edge')
    mu = np.convolve(padded, window, mode='valid')
    mu_sq = mu * mu
    sigma_sq = np.convolve(padded ** 2, window, mode='valid') - mu_sq
    sigma_local = np.sqrt(np.maximum(sigma_sq, 0))
    mscn = (spectrum - mu) / (sigma_local + 1.0)
    return mscn, mu, sigma_local

def compute_mscn_matrix(X, window_size=7):
    X_mscn = np.zeros_like(X, dtype=np.float64)
    for i in range(X.shape[0]):
        X_mscn[i], _, _ = compute_1d_mscn(X[i], window_size)
    return X_mscn

def _extract_feature_wrapper(args):
    spectrum, config = args
    return tools.extract_enriched_features(spectrum.flatten(), config)

def compute_confidence_ellipse_points(x, y, confidence=0.95, n_points=200):
    """
    与 plot_confidence_ellipse() 严格一致的 95% 置信椭圆闭合边界采样点 (ex, ey)，
    可直接导入 Origin 叠加绘制并开启填充。
    """
    if len(x) < 2 or len(y) < 2:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    data = np.vstack((x, y)).T
    mu = np.mean(data, axis=0)
    cov = np.cov(data, rowvar=False)
    cov += np.eye(2) * 1e-8
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    theta = np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])
    chisquare_val = chi2.ppf(confidence, 2)
    a, b = np.sqrt(chisquare_val * eigenvalues)  # 半长轴与半短轴（与 width/2, height/2 严格一致）

    t = np.linspace(0.0, 2.0 * np.pi, n_points)
    cos_t, sin_t = np.cos(t), np.sin(t)
    cos_th, sin_th = np.cos(theta), np.sin(theta)
    ex = mu[0] + a * cos_t * cos_th - b * sin_t * sin_th
    ey = mu[1] + a * cos_t * sin_th + b * sin_t * cos_th
    return ex, ey


def _write_xy_pairs_sheet(wb, sheet_title, col_headers, col_arrays):
    """使用 write_only 流式按行写入 XY 对矩阵，短列下方留空 None，高速且零内存负担。"""
    ws = wb.create_sheet(title=sheet_title)
    ws.append(col_headers)
    max_len = max((len(arr) for arr in col_arrays), default=0)
    for r in range(max_len):
        ws.append([float(arr[r]) if r < len(arr) else None for arr in col_arrays])


def export_tsne_origin_excel(
    X_raw_tsne,
    X_mscn_tsne,
    X_feat_tsne,
    y_polymer,
    materials,
    output_path='tSNE_FigS3_Origin.xlsx',
    confidence=0.95,
    n_ellipse_pts=200,
):

    t0 = time.perf_counter()
    wb = openpyxl.Workbook(write_only=True)

    spaces = [
        ('Raw', X_raw_tsne),
        ('MSCN', X_mscn_tsne),
        ('ANSQE', X_feat_tsne),
    ]

    # 1. 写入 3 张散点 XY 对工作表
    for prefix, coords in spaces:
        headers, arrays = [], []
        for idx, mat_name in enumerate(materials):
            mask = (y_polymer == idx)
            headers.extend([f'{mat_name}_X', f'{mat_name}_Y'])
            arrays.extend([coords[mask, 0], coords[mask, 1]])
        _write_xy_pairs_sheet(wb, f'{prefix}_XY', headers, arrays)

    # 2. 写入 3 张 95% 置信椭圆闭合轮廓工作表
    for prefix, coords in spaces:
        headers, arrays = [], []
        for idx, mat_name in enumerate(materials):
            mask = (y_polymer == idx)
            ex, ey = compute_confidence_ellipse_points(
                coords[mask, 0], coords[mask, 1],
                confidence=confidence, n_points=n_ellipse_pts
            )
            headers.extend([f'{mat_name}_EX', f'{mat_name}_EY'])
            arrays.extend([ex, ey])
        _write_xy_pairs_sheet(wb, f'{prefix}_Ellipse95', headers, arrays)

    try:
        wb.save(output_path)
    except PermissionError:
        base, ext = os.path.splitext(output_path)
        output_path = f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
        wb.save(output_path)
        print(f"提示: 目标 Excel 正被占用，已自动另存为: {output_path}")

    print(f"[Export Origin] 已导出绘图数据 (6 Sheets): {output_path} (耗时 {time.perf_counter() - t0:.2f}s)")
    return output_path


def plot_confidence_ellipse(x, y, ax, confidence=0.95, **kwargs):
    if len(x) < 2 or len(y) < 2:
        return
    data = np.vstack((x, y)).T
    mu = np.mean(data, axis=0)
    cov = np.cov(data, rowvar=False)
    cov += np.eye(2) * 1e-8
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    theta = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))
    chisquare_val = chi2.ppf(confidence, 2)
    width, height = 2 * np.sqrt(chisquare_val * eigenvalues)
    ellipse = Ellipse(xy=mu, width=width, height=height, angle=theta, **kwargs)
    ax.add_patch(ellipse)

if __name__ == '__main__':
    multiprocessing.freeze_support()

    base_path = r'.\measured_dataset'
    materials = ['PC', 'PE', 'PET', 'PP', 'PS', 'PVC', 'PMMA', 'PTFE']
    file_prefix = 'measured_dataset_'

    X_raw_list = []
    y_polymer_list = []
    first_spectra_dict = {}

    for cond_idx in range(1, 9):
        file_path = os.path.join(base_path, f'{file_prefix}{cond_idx}.mat')
        if not os.path.exists(file_path):
            continue

        try:
            data_mat = sio.loadmat(file_path)
            for poly_idx, mat_name in enumerate(materials):
                var_name = f'{mat_name}'
                if var_name in data_mat:
                    data = data_mat[var_name]

                    if cond_idx == 4 and mat_name not in first_spectra_dict:
                        first_spectra_dict[mat_name] = data[0].copy()

                    np.random.seed(2026)
                    select_idx = np.random.choice(data.shape[0], min(2400, data.shape[0]), replace=False)
                    selected_data = data

                    X_raw_list.append(selected_data)
                    y_polymer_list.append(np.full(selected_data.shape[0], poly_idx))
        except Exception as e:
            print(f" {file_path} error: {e}")

    X_raw = np.vstack(X_raw_list)
    y_polymer = np.concatenate(y_polymer_list)
    print(f"sample: {X_raw.shape[0]}")


    X_mscn = compute_mscn_matrix(X_raw, window_size=7)

    feature_config_full = {
            'mscn': True,
            'mscn_pair': True,
            'gradient': True,
            'log_gabor': True,
            'dispersion': True
        }


    n_samples = X_raw.shape[0]
    max_workers = min(max(1, int(multiprocessing.cpu_count() * 0.7)), 12)
    task_args = ((X_raw[i], feature_config_full) for i in range(n_samples))
    chunk_size = max(1, n_samples // (max_workers * 4))

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        features_list = list(executor.map(_extract_feature_wrapper, task_args, chunksize=chunk_size))

    X_feat = np.nan_to_num(np.array(features_list))

    tsne_model = TSNE(n_components=2, init='pca', learning_rate='auto', random_state=2026, n_jobs=-1)

    X_raw_tsne = tsne_model.fit_transform(StandardScaler().fit_transform(X_raw))
    X_mscn_tsne = tsne_model.fit_transform(StandardScaler().fit_transform(X_mscn))
    X_feat_tsne = tsne_model.fit_transform(StandardScaler().fit_transform(X_feat))

    fig_tsne, axes_tsne = plt.subplots(2, 2, figsize=(6, 6), facecolor='white')
    axes_tsne = axes_tsne.flatten()

    custom_colors = ['#95003E', '#EB6046', '#F8D61D', '#57B1AB', '#73A7D3', '#2A7BBF', '#584A99', '#292247']
    cmap_polymer = mcolors.ListedColormap(custom_colors)

    plot_point_size = 1
    plot_alpha = 0.5
    scatter_edge_alpha = 0.8
    scatter_edge_linewidth = 0.3
    ellipse_alpha = 0.2
    ellipse_linewidth = 0.5

    for idx, mat_name in enumerate(materials):
        mask = (y_polymer == idx)
        x_pts, y_pts = X_raw_tsne[mask, 0], X_raw_tsne[mask, 1]
        color = cmap_polymer(idx)
        face_color = (color[0], color[1], color[2], plot_alpha)
        edge_color = (color[0], color[1], color[2], scatter_edge_alpha)

        axes_tsne[0].scatter(x_pts, y_pts, c=[face_color], edgecolors=[edge_color], linewidths=scatter_edge_linewidth, label=mat_name, s=plot_point_size)
        plot_confidence_ellipse(x_pts, y_pts, axes_tsne[0], confidence=0.95, edgecolor=color, facecolor=color, alpha=ellipse_alpha, linewidth=ellipse_linewidth, zorder=0)

    axes_tsne[0].text(0.04, 0.96, "(a)", transform=axes_tsne[0].transAxes, fontweight='bold', fontsize=8, va='top', ha='left')
    axes_tsne[0].set_xlabel("t-SNE Dimension 1")
    axes_tsne[0].set_ylabel("t-SNE Dimension 2")
    axes_tsne[0].set_box_aspect(1)

    for idx, mat_name in enumerate(materials):
        mask = (y_polymer == idx)
        x_pts, y_pts = X_mscn_tsne[mask, 0], X_mscn_tsne[mask, 1]
        color = cmap_polymer(idx)
        face_color = (color[0], color[1], color[2], plot_alpha)
        edge_color = (color[0], color[1], color[2], scatter_edge_alpha)

        axes_tsne[1].scatter(x_pts, y_pts, c=[face_color], edgecolors=[edge_color], linewidths=scatter_edge_linewidth, label=mat_name, s=plot_point_size)
        plot_confidence_ellipse(x_pts, y_pts, axes_tsne[1], confidence=0.95, edgecolor=color, facecolor=color, alpha=ellipse_alpha, linewidth=ellipse_linewidth, zorder=0)

    axes_tsne[1].text(0.04, 0.96, "(b)", transform=axes_tsne[1].transAxes, fontweight='bold', fontsize=8, va='top', ha='left')
    axes_tsne[1].set_xlabel("t-SNE Dimension 1")
    axes_tsne[1].set_ylabel("t-SNE Dimension 2")
    axes_tsne[1].set_box_aspect(1)

    for idx, mat_name in enumerate(materials):
        mask = (y_polymer == idx)
        x_pts, y_pts = X_feat_tsne[mask, 0], X_feat_tsne[mask, 1]
        color = cmap_polymer(idx)
        face_color = (color[0], color[1], color[2], plot_alpha)
        edge_color = (color[0], color[1], color[2], scatter_edge_alpha)

        axes_tsne[2].scatter(x_pts, y_pts, c=[face_color], edgecolors=[edge_color], linewidths=scatter_edge_linewidth, label=mat_name, s=plot_point_size)
        plot_confidence_ellipse(x_pts, y_pts, axes_tsne[2], confidence=0.95, edgecolor=color, facecolor=color, alpha=ellipse_alpha, linewidth=ellipse_linewidth, zorder=0)

    axes_tsne[2].text(0.04, 0.96, "(c)", transform=axes_tsne[2].transAxes, fontweight='bold', fontsize=8, va='top', ha='left')
    axes_tsne[2].set_xlabel("t-SNE Dimension 1")
    axes_tsne[2].set_ylabel("t-SNE Dimension 2")
    axes_tsne[2].set_box_aspect(1)

    handles, labels = axes_tsne[0].get_legend_handles_labels()
    axes_tsne[3].axis('off')
    axes_tsne[3].legend(handles, labels, loc='center', frameon=False, fontsize=8, ncol=2, markerscale=3.0)

    plt.tight_layout(w_pad=1.5, h_pad=1.5)
    tsne_filename_base = 'tSNE_FigS3'
    plt.savefig(f'{tsne_filename_base}.png', dpi=1200, bbox_inches='tight', facecolor='w', transparent=False)

    # 导出适配 Origin 重绘的多工作表 Excel（散点 XY 对 + 95% 置信椭圆闭合轮廓）
    export_tsne_origin_excel(
        X_raw_tsne=X_raw_tsne,
        X_mscn_tsne=X_mscn_tsne,
        X_feat_tsne=X_feat_tsne,
        y_polymer=y_polymer,
        materials=materials,
        output_path=f'{tsne_filename_base}_Origin.xlsx',
        confidence=0.95,
        n_ellipse_pts=200,
    )

    plt.show()