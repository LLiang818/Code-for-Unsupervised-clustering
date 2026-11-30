# -*- coding: utf-8 -*-
"""
单数据集 + 人工参数 + 可选多种聚类算法
只输出：每个算法的聚类标签 + Silhouette / DBI / CHI
通过 ALGORITHMS_TO_RUN 控制跑哪些算法，其余算法无需注释任何代码。
"""

import os
import re
import warnings

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, DBSCAN, Birch, OPTICS
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score
)

warnings.filterwarnings("ignore")


# =========================================================
# 1. 路径与基本参数（按需修改）
# =========================================================

# ★ 一次只跑一个数据集
DATA_FILE = r"/data/home/fuzhongheng/LL/python/NEWTIPS/OPTICS_CLU/Dimen_fold/UMAP_2D.csv"

OUTPUT_FOLDER = r"/data/home/fuzhongheng/LL/python/NEWTIPS/OPTICS_CLU/UMAP2D"

RANDOM_STATE = 42


# =========================================================
# 2. 各算法的人工参数（★ 每次跑之前改这里）
# =========================================================

ALGORITHM_PARAMS = {
    "KMeans": {
        "n_clusters": 1279,
        "n_init": 20,
        "max_iter": 100,
    },
    "DBSCAN": {
        "eps": 0.1,
        "min_samples": 10,
    },
    "BIRCH": {
        "threshold": 0.2129626502249219,
        "branching_factor": 200,
        "n_clusters": None,
    },
    "OPTICS": {
        "min_samples": 10,
        "xi": 0.19993811211032836,
    },
}


# =========================================================
# 3. 选择本次要跑的算法（★ 唯一需要改动的地方）
#    注释掉不需要的即可，其余代码无需改动。
# =========================================================

ALGORITHMS_TO_RUN = [
  #  "KMeans",
  #  "DBSCAN",
  #  "BIRCH",
    "OPTICS",
]


# =========================================================
# 4. 数据读取
# =========================================================

def load_one_dataset(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"数据文件不存在:\n{path}")

    file_name = os.path.basename(path)

    match = re.search(r"([A-Za-z]+).*?(\d+)\s*D", file_name, re.IGNORECASE)
    if match is None:
        method = os.path.splitext(file_name)[0]
        dimension = -1
        print(f"[警告] 无法从文件名识别 method/dimension，使用 {method} / {dimension}")
    else:
        method = match.group(1).upper()
        dimension = int(match.group(2))

    df = pd.read_csv(path)
    if df.shape[1] < 2:
        raise ValueError(f"列数不足: {df.shape[1]}")

    names = df.iloc[:, 0].values
    X = df.iloc[:, 1:].values.astype(np.float32)

    valid_mask = np.isfinite(X).all(axis=1)
    removed = int(np.sum(~valid_mask))
    X = X[valid_mask]
    names = names[valid_mask]

    if len(X) < 10:
        raise ValueError(f"样本数过少: {len(X)}")

    print("=" * 100)
    print(f"文件: {file_name}")
    print(f"N = {len(X)}   D = {X.shape[1]}   过滤非有限值: {removed}")
    print(f"本次运行算法: {ALGORITHMS_TO_RUN}")
    print("=" * 100)

    return {
        "file": file_name,
        "method": method,
        "dimension": dimension,
        "names": names,
        "X": X,
    }


# =========================================================
# 5. 指标（剔除噪声点后计算）
# =========================================================

def compute_metrics(X, labels):
    labels = np.asarray(labels)
    mask = labels != -1
    valid_labels = labels[mask]
    X_valid = X[mask]

    if len(valid_labels) == 0 or len(np.unique(valid_labels)) < 2:
        return {"silhouette": np.nan, "dbi": np.nan, "chi": np.nan}

    try:
        sil = float(silhouette_score(X_valid, valid_labels))
    except Exception:
        sil = np.nan
    try:
        dbi = float(davies_bouldin_score(X_valid, valid_labels))
    except Exception:
        dbi = np.nan
    try:
        chi = float(calinski_harabasz_score(X_valid, valid_labels))
    except Exception:
        chi = np.nan

    return {"silhouette": sil, "dbi": dbi, "chi": chi}


# =========================================================
# 6. 构建模型
# =========================================================

def build_model(algorithm, params):
    if algorithm == "KMeans":
        return KMeans(**params)
    if algorithm == "DBSCAN":
        return DBSCAN(**params)
    if algorithm == "BIRCH":
        return Birch(**params)
    if algorithm == "OPTICS":
        return OPTICS(**params)
    raise ValueError(f"未知算法: {algorithm}")


# =========================================================
# 7. 主程序
# =========================================================

if __name__ == "__main__":
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    dataset = load_one_dataset(DATA_FILE)
    X = dataset["X"]

    labels_dict = {}
    metric_rows = []

    for algorithm in ALGORITHMS_TO_RUN:
        params = ALGORITHM_PARAMS[algorithm]
        try:
            model = build_model(algorithm, params)
            labels = model.fit_predict(X)
            labels_dict[algorithm] = labels
            m = compute_metrics(X, labels)
            print(f"[{algorithm}] 完成")
        except Exception as e:
            print(f"[{algorithm}] 失败: {e}")
            labels_dict[algorithm] = np.full(len(X), -1, dtype=int)
            m = {"silhouette": np.nan, "dbi": np.nan, "chi": np.nan}

        metric_rows.append({
            "Algorithm": algorithm,
            "Silhouette": m["silhouette"],
            "DBI": m["dbi"],
            "CHI": m["chi"],
        })

    # ---- 输出 1：聚类标签 ----
    labels_df = pd.DataFrame({"name": dataset["names"]})
    for algo in ALGORITHMS_TO_RUN:
        labels_df[algo] = labels_dict[algo]

    stem = os.path.splitext(dataset["file"])[0]
    labels_path = os.path.join(OUTPUT_FOLDER, f"{stem}_labels.csv")
    labels_df.to_csv(labels_path, index=False)

    # ---- 输出 2：三指标 ----
    metrics_df = pd.DataFrame(
        metric_rows, columns=["Algorithm", "Silhouette", "DBI", "CHI"]
    )
    metrics_path = os.path.join(OUTPUT_FOLDER, f"{stem}_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)

    # ---- 屏幕打印（仅指标）----
    print("\n" + "=" * 60)
    print(metrics_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("=" * 60)
    print(f"聚类标签: {labels_path}")
    print(f"指标文件: {metrics_path}")
