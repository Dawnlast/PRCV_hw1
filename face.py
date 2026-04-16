"""
习题 6.6: PCA + FLD 人脸识别
严格参照 OpenCV 官方 FaceRecognizer 教程实现
https://docs.opencv.org/2.4/modules/contrib/doc/facerec/facerec_tutorial.html

依赖: opencv-contrib-python, numpy, matplotlib, scikit-learn
"""

import cv2
import numpy as np
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import os
import sys
from sklearn.model_selection import train_test_split

# ============================================================
# Part 0: 工具函数（教程辅助函数）
# ============================================================

def read_images(csv_file, image_size=None):
    """
    按照 OpenCV 教程方式读取图像和标签
    csv_file: 每行格式为 "/path/to/img.pgm;label"
    """
    X, y = [], []
    with open(csv_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(";")
            if len(parts) < 2:
                continue
            img_path, label = parts[0], int(parts[1])
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"[警告] 无法读取: {img_path}")
                continue
            if image_size is not None:
                img = cv2.resize(img, image_size)
            X.append(np.array(img))
            y.append(label)
    return X, y


def normalize(X):
    """将图像归一化到 [0, 255] 用于可视化"""
    X = np.float64(X)
    min_val, max_val = X.min(), X.max()
    if max_val - min_val > 0:
        X = (X - min_val) / (max_val - min_val) * 255.0
    return np.uint8(X)


# ============================================================
# Part 1: Eigenfaces (PCA) —— 教程 Section 3
# ============================================================

def run_eigenfaces(X_train, y_train, X_test, y_test,
                   num_components=0, img_shape=(112, 92)):
    """
    使用 OpenCV FaceRecognizer 的 Eigenfaces 方法
    num_components=0 表示自动选择（保留所有非零主成分）
    """
    print("\n" + "="*50)
    print("  Eigenfaces (PCA) 实验")
    print("="*50)

    # --- 教程核心代码：创建识别器 ---
    # 对应教程: model = cv2.createEigenFaceRecognizer()
    model = cv2.face.EigenFaceRecognizer_create(num_components=num_components)

    # --- 训练 ---
    model.train(X_train, np.array(y_train))
    print(f"  训练完成，使用 {num_components if num_components > 0 else '全部'} 个主成分")

    # --- 测试 ---
    correct = 0
    for img, true_label in zip(X_test, y_test):
        predicted_label, confidence = model.predict(img)
        if predicted_label == true_label:
            correct += 1

    accuracy = correct / len(y_test)
    print(f"  测试集识别率: {accuracy*100:.2f}%  ({correct}/{len(y_test)})")

    return model, accuracy


def eigenfaces_vary_components(X_train, y_train, X_test, y_test,
                                component_list, img_shape=(112, 92)):
    """
    测试不同主成分数量对识别率的影响（教程 d 小问）
    """
    print("\n--- 不同主成分数量的识别率 ---")
    accs = []
    for k in component_list:
        model = cv2.face.EigenFaceRecognizer_create(num_components=k)
        model.train(X_train, np.array(y_train))
        correct = sum(
            1 for img, lbl in zip(X_test, y_test)
            if model.predict(img)[0] == lbl
        )
        acc = correct / len(y_test)
        accs.append(acc)
        print(f"  k={k:4d} 主成分  →  识别率 = {acc*100:.2f}%")
    return accs


# ============================================================
# Part 2: Fisherfaces (FLD) —— 教程 Section 4
# ============================================================

def run_fisherfaces(X_train, y_train, X_test, y_test,
                    num_components=0, img_shape=(112, 92)):
    """
    使用 OpenCV FaceRecognizer 的 Fisherfaces 方法
    num_components=0 表示自动选择（最多 C-1 个方向）
    """
    print("\n" + "="*50)
    print("  Fisherfaces (FLD) 实验")
    print("="*50)

    # --- 教程核心代码：创建识别器 ---
    # 对应教程: model = cv2.createFisherFaceRecognizer()
    model = cv2.face.FisherFaceRecognizer_create(num_components=num_components)

    # --- 训练 ---
    model.train(X_train, np.array(y_train))
    n_classes = len(set(y_train))
    actual_components = num_components if num_components > 0 else n_classes - 1
    print(f"  训练完成，判别方向数: {actual_components} (最多 C-1={n_classes-1})")

    # --- 测试 ---
    correct = 0
    for img, true_label in zip(X_test, y_test):
        predicted_label, confidence = model.predict(img)
        if predicted_label == true_label:
            correct += 1

    accuracy = correct / len(y_test)
    print(f"  测试集识别率: {accuracy*100:.2f}%  ({correct}/{len(y_test)})")

    return model, accuracy


# ============================================================
# Part 3: 可视化 Eigenfaces —— 教程 Visualization 部分
# ============================================================

def visualize_eigenfaces(model, img_shape=(112, 92), n_show=10):
    """
    可视化前 n_show 个特征脸（Eigenfaces）
    对应教程中的 eigenfaces 可视化代码
    """
    # 从模型中提取特征向量
    eigenvectors = model.getEigenVectors()  # shape: (D, n_components)
    print(f"\n  特征脸矩阵形状: {eigenvectors.shape}")

    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    fig.suptitle("前10个特征脸 (Eigenfaces)", fontsize=14, fontweight='bold')

    for i, ax in enumerate(axes.flat):
        if i < min(n_show, eigenvectors.shape[1]):
            # 取第 i 个特征向量并重塑为图像
            eigenface = eigenvectors[:, i].reshape(img_shape)
            eigenface_vis = normalize(eigenface)
            ax.imshow(eigenface_vis, cmap='gray')
            ax.set_title(f"Eigenface #{i+1}", fontsize=9)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig("eigenfaces_visualization.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("  特征脸图像已保存: eigenfaces_visualization.png")


# ============================================================
# Part 4: 重构实验 —— 教程 (d) 小问核心
# ============================================================

def visualize_reconstruction(X_train, y_train, img_shape=(112, 92),
                              k_list=[5, 20, 50, 100, 150, 200]):
    """
    使用不同数量的 Eigenfaces 重构人脸图像
    核心问题：需要多少个 Eigenfaces 才能与原图难以区分？
    """
    print("\n--- Eigenfaces 重构实验 ---")

    # 选取第一张图作为测试样本
    sample_img = X_train[0]
    sample_label = y_train[0]

    fig, axes = plt.subplots(1, len(k_list) + 1, figsize=(18, 3))
    fig.suptitle("Eigenfaces 重构效果（不同主成分数量 k）",
                 fontsize=13, fontweight='bold')

    # 原始图像
    axes[0].imshow(sample_img, cmap='gray')
    axes[0].set_title("原始图像\n(Person 1)", fontsize=9)
    axes[0].axis('off')

    # 计算均值脸和特征向量（手动PCA用于重构）
    X_flat = np.array([img.flatten().astype(np.float64) for img in X_train])
    mean_face = np.mean(X_flat, axis=0)
    X_centered = X_flat - mean_face

    # SVD 分解
    print("  正在计算 SVD（可能需要几秒）...")
    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    # Vt: (min(N,D), D)，每行是一个特征向量

    sample_flat = sample_img.flatten().astype(np.float64)

    for ax, k in zip(axes[1:], k_list):
        # 取前 k 个特征向量
        W_k = Vt[:k].T                          # (D, k)
        coeff = (sample_flat - mean_face) @ W_k  # 投影系数
        reconstructed = mean_face + coeff @ W_k.T
        reconstructed = np.clip(reconstructed, 0, 255).reshape(img_shape)

        # 计算重构误差
        mse = np.mean((sample_flat - reconstructed.flatten())**2)

        ax.imshow(reconstructed.astype(np.uint8), cmap='gray')
        ax.set_title(f"k={k}\nMSE={mse:.1f}", fontsize=9)
        ax.axis('off')
        print(f"  k={k:4d} 个特征脸 → 重构 MSE = {mse:.2f}")

    plt.tight_layout()
    plt.savefig("reconstruction_comparison.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("  重构对比图已保存: reconstruction_comparison.png")


# ============================================================
# Part 5: 综合对比图
# ============================================================

def plot_comparison(component_list, pca_accs, fld_acc):
    """绘制 PCA vs FLD 识别率对比图"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左图：PCA 识别率随 k 变化
    axes[0].plot(component_list, [a*100 for a in pca_accs],
                 'bo-', linewidth=2, markersize=8, label='Eigenfaces (PCA)')
    axes[0].axhline(y=fld_acc*100, color='tomato', linestyle='--',
                    linewidth=2.5, label=f'Fisherfaces (FLD) = {fld_acc*100:.1f}%')
    axes[0].fill_between(component_list, [a*100 for a in pca_accs],
                         alpha=0.15, color='steelblue')
    axes[0].set_xlabel("PCA 主成分数量 k", fontsize=12)
    axes[0].set_ylabel("识别率 (%)", fontsize=12)
    axes[0].set_title("识别率 vs 主成分数量", fontsize=13, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([50, 105])

    # 右图：最优 PCA vs FLD 柱状图
    best_pca = max(pca_accs) * 100
    bars = axes[1].bar(['Eigenfaces\n(最优PCA)', 'Fisherfaces\n(FLD)'],
                       [best_pca, fld_acc*100],
                       color=['steelblue', 'tomato'],
                       width=0.45, edgecolor='black', linewidth=0.8)
    axes[1].set_ylabel("识别率 (%)", fontsize=12)
    axes[1].set_title("最优识别率对比", fontsize=13, fontweight='bold')
    axes[1].set_ylim([0, 110])
    for bar, val in zip(bars, [best_pca, fld_acc*100]):
        axes[1].text(bar.get_x() + bar.get_width()/2,
                     val + 1.5, f"{val:.1f}%",
                     ha='center', va='bottom', fontsize=13, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("pca_vs_fld_comparison.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("\n  对比图已保存: pca_vs_fld_comparison.png")


# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 55)
    print("  习题 6.6: PCA + FLD 人脸识别（OpenCV 官方教程）")
    print("=" * 55)

    # ---------- Step 1: 生成 CSV ----------
    CSV_FILE  = "orl_faces.csv"
    DATA_PATH = "orl_faces"
    IMG_SHAPE = (112, 92)   # ORL 图像尺寸 (height, width)

    if not os.path.exists(CSV_FILE):
        print("\n[1] 生成 CSV 索引文件...")
        label = 0
        with open(CSV_FILE, "w") as f:
            for person_dir in sorted(os.listdir(DATA_PATH)):
                person_path = os.path.join(DATA_PATH, person_dir)
                if os.path.isdir(person_path):
                    for img_file in sorted(os.listdir(person_path)):
                        if img_file.endswith(".pgm"):
                            f.write(f"{os.path.join(person_path, img_file)};{label}\n")
                    label += 1
        print(f"    CSV 生成完毕，共 {label} 个类别")
    else:
        print(f"\n[1] 使用已有 CSV 文件: {CSV_FILE}")

    # ---------- Step 2: 读取数据 ----------
    print("\n[2] 读取图像数据...")
    X, y = read_images(CSV_FILE, image_size=(IMG_SHAPE[1], IMG_SHAPE[0]))
    print(f"    共读取 {len(X)} 张图像，{len(set(y))} 个类别")
    print(f"    图像尺寸: {X[0].shape}")

    # ---------- Step 3: 划分训练/测试集 ----------
    # 每人7张训练，3张测试（与教程一致）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"\n[3] 数据划分: 训练集 {len(X_train)} 张 / 测试集 {len(X_test)} 张")

    # ---------- Step 4: Eigenfaces ----------
    eigen_model, eigen_acc = run_eigenfaces(
        X_train, y_train, X_test, y_test, num_components=100
    )

    # 不同 k 值实验
    k_list = [10, 20, 30, 50, 80, 100, 150, 200]
    pca_accs = eigenfaces_vary_components(
        X_train, y_train, X_test, y_test, k_list
    )

    # ---------- Step 5: Fisherfaces ----------
    fisher_model, fisher_acc = run_fisherfaces(
        X_train, y_train, X_test, y_test, num_components=0
    )

    # ---------- Step 6: 可视化特征脸 ----------
    print("\n[6] 可视化特征脸...")
    visualize_eigenfaces(eigen_model, img_shape=IMG_SHAPE, n_show=10)

    # ---------- Step 7: 重构实验 (d) ----------
    print("\n[7] Eigenfaces 重构实验...")
    visualize_reconstruction(
        X_train, y_train,
        img_shape=IMG_SHAPE,
        k_list=[5, 20, 50, 100, 150, 200]
    )

    # ---------- Step 8: 综合对比图 ----------
    print("\n[8] 绘制综合对比图...")
    plot_comparison(k_list, pca_accs, fisher_acc)

    # ---------- 汇总结果 ----------
    print("\n" + "="*55)
    print("  实验结果汇总")
    print("="*55)
    print(f"  Eigenfaces (k=100):   {eigen_acc*100:.2f}%")
    print(f"  Eigenfaces (最优k):   {max(pca_accs)*100:.2f}%  "
          f"(k={k_list[pca_accs.index(max(pca_accs))]})")
    print(f"  Fisherfaces (C-1=39): {fisher_acc*100:.2f}%")
    print(f"\n  FLD 相对 PCA 提升:    "
          f"+{(fisher_acc - max(pca_accs))*100:.2f}%")
    print("="*55)


if __name__ == "__main__":
    main()
