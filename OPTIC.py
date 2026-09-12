# -*- coding: utf-8 -*-

import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import (
    KMeans,
    DBSCAN,
    Birch,
    OPTICS,
    SpectralClustering
)

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

warnings.filterwarnings("ignore")


# =========================================================
# 1. 路径与基本参数
# =========================================================

DATA_FOLDER = (
    r"/data/home/fuzhongheng/LL/python/NEWTIPS/OPTIC"

)

OUTPUT_FOLDER = (
    r"/data/home/fuzhongheng/LL/python/NEWTIPS/OPTICA_clustering_analysis"

)

RANDOM_STATE = 42


# =========================================================
# 2. 聚类算法
# =========================================================

# 修改：只保留 OPTICS
ALGORITHMS = [
    "OPTICS"
]


# =========================================================
# 3. 手动设置聚类参数
# =========================================================
#
# 以后主要修改这里
#
# =========================================================


# ---------------------------------------------------------
# KMeans
# ---------------------------------------------------------

KMEANS_PARAMS = {
    "n_clusters": 1500,
    "n_init": 10,
    "max_iter": 300
}


# ---------------------------------------------------------
# DBSCAN
# ---------------------------------------------------------

DBSCAN_PARAMS = {
    "eps": 0.5,
    "min_samples": 5
}


# ---------------------------------------------------------
# BIRCH
# ---------------------------------------------------------

BIRCH_PARAMS = {
    "threshold": 0.5,
    "branching_factor": 50,

    # None:
    # BIRCH 自动确定最终簇数量
    #
    # 如果设置为整数，例如 10：
    # 最终强制得到 10 个簇
    "n_clusters": None
}


# ---------------------------------------------------------
# Spectral Clustering
# ---------------------------------------------------------

SPECTRAL_PARAMS = {
    "n_clusters": 1500,

    # 可选：
    # "nearest_neighbors"
    # "rbf"
    "affinity": "nearest_neighbors",

    "n_neighbors": 20,

    # 可选：
    # "kmeans"
    # "discretize"
    "assign_labels": "kmeans"
}


# ---------------------------------------------------------
# OPTICS
# ---------------------------------------------------------

# 修改：增加 eps 参数
OPTICS_PARAMS = {
    "min_samples": 5,

    # xi 越小，通常得到更多、更细的簇
    "xi": 0.05,

    "min_cluster_size": 10,

    "eps": 0.5
}


# =========================================================
# 4. 绘图参数
# =========================================================

# 每个评价指标单独生成一张图
METRICS_TO_PLOT = [
    "Silhouette",
    "DBI",
    "CHI",
    "Noise_Ratio",
    "Cluster_Balance"
]

# 图片大小
FIG_WIDTH = 16
FIG_HEIGHT = 11

# 图片 DPI
FIG_DPI = 1200


# =========================================================
# 5. 读取所有降维数据
# =========================================================

def load_all_data(folder):

    datasets = []

    if not os.path.exists(folder):

        raise FileNotFoundError(
            f"Data folder does not exist:\n{folder}"
        )

    files = [
        f
        for f in os.listdir(folder)
        if f.lower().endswith(".csv")
    ]

    print("=" * 100)
    print(f"Found {len(files)} CSV files")
    print("=" * 100)

    for file in sorted(files):

        path = os.path.join(
            folder,
            file
        )

        # -------------------------------------------------
        # 从文件名识别：
        #
        # PCA_2D.csv
        # PCA_10D.csv
        # UMAP_20D.csv
        # TSNE_3D.csv
        # -------------------------------------------------

        match = re.search(
            r"([A-Za-z]+).*?(\d+)\s*D",
            file,
            re.IGNORECASE
        )

        if match is None:

            print(
                f"Skip: cannot identify "
                f"method/dimension -> {file}"
            )

            continue

        method = match.group(1).upper()

        dimension = int(
            match.group(2)
        )

        try:

            df = pd.read_csv(
                path
            )

            if df.shape[1] < 2:

                print(
                    f"Skip: insufficient columns "
                    f"-> {file}"
                )

                continue

            # -------------------------------------------------
            # 第一列：
            # 分子名称
            # -------------------------------------------------

            names = df.iloc[:, 0].values

            # -------------------------------------------------
            # 后面的列：
            # 降维特征
            # -------------------------------------------------

            X = df.iloc[:, 1:].values.astype(
                np.float32
            )

            # -------------------------------------------------
            # 删除 NaN / inf
            # -------------------------------------------------

            valid_mask = np.isfinite(
                X
            ).all(
                axis=1
            )

            removed = np.sum(
                ~valid_mask
            )

            X = X[
                valid_mask
            ]

            names = names[
                valid_mask
            ]

            if len(X) < 10:

                print(
                    f"Skip: too few samples "
                    f"-> {file}"
                )

                continue

            datasets.append({

                "file": file,

                "path": path,

                "method": method,

                "dimension": dimension,

                "names": names,

                "X": X

            })

            print(
                f"Loaded: {file:<45} "
                f"N={len(X):>10} "
                f"D={X.shape[1]:>3} "
                f"Removed={removed}"
            )

        except Exception as e:

            print(
                f"ERROR reading {file}: {e}"
            )

    print("=" * 100)

    print(
        f"Successfully loaded "
        f"{len(datasets)} datasets"
    )

    print("=" * 100)

    return datasets


# =========================================================
# 6. 数据预处理
# =========================================================
#
# 注意：
#
# 这里已经取消 StandardScaler。
#
# X 会直接使用降维后的原始数值。
#
# =========================================================

def preprocess_X(X):

    X = np.asarray(
        X,
        dtype=np.float32
    )

    return X


# =========================================================
# 7. 创建聚类模型
# =========================================================

def create_model(algorithm):

    # -----------------------------------------------------
    # KMeans
    # -----------------------------------------------------

    if algorithm == "KMeans":

        return KMeans(

            n_clusters=KMEANS_PARAMS[
                "n_clusters"
            ],

            n_init=KMEANS_PARAMS[
                "n_init"
            ],

            max_iter=KMEANS_PARAMS[
                "max_iter"
            ],

            random_state=RANDOM_STATE

        )


    # -----------------------------------------------------
    # DBSCAN
    # -----------------------------------------------------

    elif algorithm == "DBSCAN":

        return DBSCAN(

            eps=DBSCAN_PARAMS[
                "eps"
            ],

            min_samples=DBSCAN_PARAMS[
                "min_samples"
            ]

        )


    # -----------------------------------------------------
    # BIRCH
    # -----------------------------------------------------

    elif algorithm == "BIRCH":

        return Birch(

            threshold=BIRCH_PARAMS[
                "threshold"
            ],

            branching_factor=BIRCH_PARAMS[
                "branching_factor"
            ],

            n_clusters=BIRCH_PARAMS[
                "n_clusters"
            ]

        )


    # -----------------------------------------------------
    # Spectral
    # -----------------------------------------------------

    elif algorithm == "Spectral":

        affinity = SPECTRAL_PARAMS[
            "affinity"
        ]

        if affinity == "nearest_neighbors":

            return SpectralClustering(

                n_clusters=SPECTRAL_PARAMS[
                    "n_clusters"
                ],

                affinity="nearest_neighbors",

                n_neighbors=SPECTRAL_PARAMS[
                    "n_neighbors"
                ],

                assign_labels=SPECTRAL_PARAMS[
                    "assign_labels"
                ],

                random_state=RANDOM_STATE

            )

        elif affinity == "rbf":

            return SpectralClustering(

                n_clusters=SPECTRAL_PARAMS[
                    "n_clusters"
                ],

                affinity="rbf",

                assign_labels=SPECTRAL_PARAMS[
                    "assign_labels"
                ],

                random_state=RANDOM_STATE

            )

        else:

            raise ValueError(
                f"Unsupported Spectral affinity: "
                f"{affinity}"
            )


    # -----------------------------------------------------
    # OPTICS
    # -----------------------------------------------------

    elif algorithm == "OPTICS":

        # 修改：传递 eps 参数
        return OPTICS(

            min_samples=OPTICS_PARAMS[
                "min_samples"
            ],

            xi=OPTICS_PARAMS[
                "xi"
            ],

            min_cluster_size=OPTICS_PARAMS[
                "min_cluster_size"
            ],

            eps=OPTICS_PARAMS[
                "eps"
            ]

        )


    else:

        raise ValueError(
            f"Unknown algorithm: {algorithm}"
        )


# =========================================================
# 8. 获取有效标签
# =========================================================

def get_valid_labels(labels):

    labels = np.asarray(
        labels
    )

    # -1 = noise
    mask = labels != -1

    return (
        labels[mask],
        mask
    )


# =========================================================
# 9. 计算聚类评价指标
# =========================================================

def calculate_metrics(
    X,
    labels
):

    labels = np.asarray(
        labels
    )

    # -----------------------------------------------------
    # 去除噪声
    # -----------------------------------------------------

    valid_labels, mask = get_valid_labels(
        labels
    )

    X_valid = X[
        mask
    ]

    # -----------------------------------------------------
    # Noise Ratio
    # -----------------------------------------------------

    noise_ratio = np.mean(
        labels == -1
    )

    # -----------------------------------------------------
    # 聚类数量
    # -----------------------------------------------------

    if len(valid_labels) == 0:

        return {

            "silhouette": -1.0,

            "dbi": np.inf,

            "chi": 0.0,

            "noise_ratio": 1.0,

            "cluster_balance": 0.0,

            "n_clusters": 0

        }

    unique, counts = np.unique(
        valid_labels,
        return_counts=True
    )

    n_clusters = len(
        unique
    )

    # -----------------------------------------------------
    # 少于两个簇
    # -----------------------------------------------------

    if n_clusters < 2:

        return {

            "silhouette": -1.0,

            "dbi": np.inf,

            "chi": 0.0,

            "noise_ratio": float(
                noise_ratio
            ),

            "cluster_balance": 0.0,

            "n_clusters": n_clusters

        }

    # -----------------------------------------------------
    # Silhouette
    # -----------------------------------------------------

    try:

        sil = silhouette_score(
            X_valid,
            valid_labels
        )

    except Exception:

        sil = -1.0

    # -----------------------------------------------------
    # DBI
    #
    # 越低越好
    # -----------------------------------------------------

    try:

        dbi = davies_bouldin_score(
            X_valid,
            valid_labels
        )

    except Exception:

        dbi = np.inf

    # -----------------------------------------------------
    # CHI
    #
    # 越高越好
    # -----------------------------------------------------

    try:

        chi = calinski_harabasz_score(
            X_valid,
            valid_labels
        )

    except Exception:

        chi = 0.0

    # -----------------------------------------------------
    # Cluster Balance
    #
    # 越接近 1 越均衡
    # -----------------------------------------------------

    cluster_mean = np.mean(
        counts
    )

    cluster_std = np.std(
        counts
    )

    if cluster_mean == 0:

        balance = 0.0

    else:

        balance = 1.0 / (
            1.0
            +
            cluster_std / cluster_mean
        )

    return {

        "silhouette": float(
            sil
        ),

        "dbi": float(
            dbi
        ),

        "chi": float(
            chi
        ),

        "noise_ratio": float(
            noise_ratio
        ),

        "cluster_balance": float(
            balance
        ),

        "n_clusters": int(
            n_clusters
        )

    }


# =========================================================
# 10. 保存聚类标签
# =========================================================

def save_cluster_result(
    dataset,
    algorithm,
    labels
):

    method = dataset[
        "method"
    ]

    dimension = dataset[
        "dimension"
    ]

    names = dataset[
        "names"
    ]

    X = dataset[
        "X"
    ]

    df = pd.DataFrame({

        "molecule": names,

        "cluster": labels

    })

    # -----------------------------------------------------
    # 保存原始降维坐标
    # -----------------------------------------------------

    for i in range(
        X.shape[1]
    ):

        df[
            f"dim_{i + 1}"
        ] = X[:, i]

    filename = (

        f"{method}_"
        f"{dimension}D_"
        f"{algorithm}_clusters.csv"

    )

    path = os.path.join(

        OUTPUT_FOLDER,

        "cluster_labels",

        filename

    )

    os.makedirs(

        os.path.dirname(
            path
        ),

        exist_ok=True

    )

    df.to_csv(

        path,

        index=False

    )


# =========================================================
# 11. 保存聚类统计
# =========================================================

def save_cluster_statistics(
    dataset,
    algorithm,
    labels
):

    valid_labels = labels[
        labels != -1
    ]

    if len(valid_labels) == 0:

        return

    unique, counts = np.unique(

        valid_labels,

        return_counts=True

    )

    df = pd.DataFrame({

        "cluster": unique,

        "count": counts,

        "fraction":
            counts / len(labels)

    })

    method = dataset[
        "method"
    ]

    dimension = dataset[
        "dimension"
    ]

    filename = (

        f"{method}_"
        f"{dimension}D_"
        f"{algorithm}_"
        f"cluster_statistics.csv"

    )

    path = os.path.join(

        OUTPUT_FOLDER,

        "cluster_statistics",

        filename

    )

    os.makedirs(

        os.path.dirname(
            path
        ),

        exist_ok=True

    )

    df.to_csv(

        path,

        index=False

    )


# =========================================================
# 12. 获取算法参数
# =========================================================

def get_algorithm_params(
    algorithm
):

    if algorithm == "KMeans":

        return KMEANS_PARAMS.copy()

    elif algorithm == "DBSCAN":

        return DBSCAN_PARAMS.copy()

    elif algorithm == "BIRCH":

        return BIRCH_PARAMS.copy()

    elif algorithm == "Spectral":

        return SPECTRAL_PARAMS.copy()

    elif algorithm == "OPTICS":

        return OPTICS_PARAMS.copy()

    return {}


# =========================================================
# 13. 检查算法是否可以运行
# =========================================================

def check_algorithm(
    X,
    algorithm
):

    n_samples = len(X)

    # -----------------------------------------------------
    # KMeans
    # -----------------------------------------------------

    if algorithm == "KMeans":

        n_clusters = KMEANS_PARAMS[
            "n_clusters"
        ]

        if n_clusters >= n_samples:

            raise RuntimeError(

                "KMeans n_clusters must be "
                "smaller than n_samples"

            )


    # -----------------------------------------------------
    # Spectral
    # -----------------------------------------------------

    if algorithm == "Spectral":

        # -------------------------------------------------
        # Spectral 对大数据非常耗内存
        # -------------------------------------------------

        if n_samples > 20000:

            raise RuntimeError(

                "Spectral Clustering skipped: "
                f"n_samples={n_samples} > 20000"

            )

        n_neighbors = SPECTRAL_PARAMS[
            "n_neighbors"
        ]

        if n_neighbors >= n_samples:

            raise RuntimeError(

                "Spectral n_neighbors must be "
                "smaller than n_samples"

            )

        n_clusters = SPECTRAL_PARAMS[
            "n_clusters"
        ]

        if n_clusters >= n_samples:

            raise RuntimeError(

                "Spectral n_clusters must be "
                "smaller than n_samples"

            )


    # -----------------------------------------------------
    # BIRCH
    # -----------------------------------------------------

    if algorithm == "BIRCH":

        n_clusters = BIRCH_PARAMS[
            "n_clusters"
        ]

        if (

            n_clusters is not None
            and
            n_clusters >= n_samples

        ):

            raise RuntimeError(

                "BIRCH n_clusters must be "
                "smaller than n_samples"

            )


    # -----------------------------------------------------
    # DBSCAN
    # -----------------------------------------------------

    if algorithm == "DBSCAN":

        min_samples = DBSCAN_PARAMS[
            "min_samples"
        ]

        if min_samples >= n_samples:

            raise RuntimeError(

                "DBSCAN min_samples must be "
                "smaller than n_samples"

            )


    # -----------------------------------------------------
    # OPTICS
    # -----------------------------------------------------

    if algorithm == "OPTICS":

        min_samples = OPTICS_PARAMS[
            "min_samples"
        ]

        if min_samples >= n_samples:

            raise RuntimeError(

                "OPTICS min_samples must be "
                "smaller than n_samples"

            )


# =========================================================
# 14. 单次聚类
# =========================================================

def run_clustering(
    X,
    algorithm
):

    # -----------------------------------------------------
    # 检查参数
    # -----------------------------------------------------

    check_algorithm(
        X,
        algorithm
    )

    # -----------------------------------------------------
    # 创建模型
    # -----------------------------------------------------

    model = create_model(
        algorithm
    )

    # -----------------------------------------------------
    # 执行聚类
    # -----------------------------------------------------

    labels = model.fit_predict(
        X
    )

    return labels


# =========================================================
# 15. 对所有数据进行聚类
# =========================================================

def run_all():

    datasets = load_all_data(
        DATA_FOLDER
    )

    results = []

    total = (
        len(datasets)
        *
        len(ALGORITHMS)
    )

    counter = 0

    for dataset in datasets:

        method = dataset[
            "method"
        ]

        dimension = dataset[
            "dimension"
        ]

        X_original = dataset[
            "X"
        ]

        print("\n")
        print("=" * 100)

        print(
            f"{method} {dimension}D"
            f" | N = {len(X_original)}"
            f" | D = {X_original.shape[1]}"
        )

        print("=" * 100)

        # -------------------------------------------------
        # 不进行标准化
        # -------------------------------------------------

        X = preprocess_X(
            X_original
        )

        for algorithm in ALGORITHMS:

            counter += 1

            print(
                f"\n[{counter}/{total}] "
                f"{algorithm}"
            )

            start = time.time()

            try:

                # -------------------------------------------------
                # 单次聚类
                # -------------------------------------------------

                labels = run_clustering(
                    X,
                    algorithm
                )

                # -------------------------------------------------
                # 计算指标
                # -------------------------------------------------

                metrics = calculate_metrics(
                    X,
                    labels
                )

                elapsed = (
                    time.time()
                    -
                    start
                )

                # -------------------------------------------------
                # 保存标签
                # -------------------------------------------------

                save_cluster_result(

                    dataset,

                    algorithm,

                    labels

                )

                # -------------------------------------------------
                # 保存簇统计
                # -------------------------------------------------

                save_cluster_statistics(

                    dataset,

                    algorithm,

                    labels

                )

                # -------------------------------------------------
                # 结果
                # -------------------------------------------------

                row = {

                    "File":
                        dataset[
                            "file"
                        ],

                    "Method":
                        method,

                    "Dimension":
                        dimension,

                    "Algorithm":
                        algorithm,

                    "Silhouette":
                        metrics[
                            "silhouette"
                        ],

                    "DBI":
                        metrics[
                            "dbi"
                        ],

                    "CHI":
                        metrics[
                            "chi"
                        ],

                    "Noise_Ratio":
                        metrics[
                            "noise_ratio"
                        ],

                    "Cluster_Balance":
                        metrics[
                            "cluster_balance"
                        ],

                    "N_Clusters":
                        metrics[
                            "n_clusters"
                        ],

                    "Time_sec":
                        elapsed

                }

                # -------------------------------------------------
                # 保存手动参数
                # -------------------------------------------------

                params = get_algorithm_params(
                    algorithm
                )

                for key, value in params.items():

                    row[
                        f"Param_{key}"
                    ] = value

                row[
                    "Status"
                ] = "Success"

                row[
                    "Error"
                ] = ""

                results.append(
                    row
                )

                # -------------------------------------------------
                # 输出
                # -------------------------------------------------

                print(
                    f"Silhouette = "
                    f"{metrics['silhouette']:.6f}"
                )

                print(
                    f"DBI        = "
                    f"{metrics['dbi']:.6f}"
                )

                print(
                    f"CHI        = "
                    f"{metrics['chi']:.6f}"
                )

                print(
                    f"Noise      = "
                    f"{metrics['noise_ratio']:.6f}"
                )

                print(
                    f"Balance    = "
                    f"{metrics['cluster_balance']:.6f}"
                )

                print(
                    f"Clusters   = "
                    f"{metrics['n_clusters']}"
                )

                print(
                    f"Time       = "
                    f"{elapsed:.2f} sec"
                )

            except Exception as e:

                elapsed = (
                    time.time()
                    -
                    start
                )

                print(
                    f"ERROR: {e}"
                )

                # -------------------------------------------------
                # 失败也记录
                # -------------------------------------------------

                row = {

                    "File":
                        dataset[
                            "file"
                        ],

                    "Method":
                        method,

                    "Dimension":
                        dimension,

                    "Algorithm":
                        algorithm,

                    "Silhouette":
                        np.nan,

                    "DBI":
                        np.nan,

                    "CHI":
                        np.nan,

                    "Noise_Ratio":
                        np.nan,

                    "Cluster_Balance":
                        np.nan,

                    "N_Clusters":
                        np.nan,

                    "Time_sec":
                        elapsed,

                    "Status":
                        "Failed",

                    "Error":
                        str(e)

                }

                params = get_algorithm_params(
                    algorithm
                )

                for key, value in params.items():

                    row[
                        f"Param_{key}"
                    ] = value

                results.append(
                    row
                )

    # =====================================================
    # 保存总结果
    # =====================================================

    results_df = pd.DataFrame(
        results
    )

    os.makedirs(

        OUTPUT_FOLDER,

        exist_ok=True

    )

    output_file = os.path.join(

        OUTPUT_FOLDER,

        "all_clustering_metrics.csv"

    )

    results_df.to_csv(

        output_file,

        index=False

    )

    print("\n")
    print("=" * 100)

    print(
        "ALL CLUSTERING RESULTS SAVED"
    )

    print(
        output_file
    )

    print("=" * 100)

    return results_df


# =========================================================
# 16. 绘制单个评价指标
# =========================================================
#
# 一个指标只生成一张总图。
#
# 图中：
#
# X轴 = Dimension
# Y轴 = 指标
#
# 不同 Method = 不同曲线
#
# 不同 Algorithm = 不同子图
#
# =========================================================

def plot_metric(
    results_df,
    metric
):

    plot_folder = os.path.join(

        OUTPUT_FOLDER,

        "metric_plots"

    )

    os.makedirs(
        plot_folder,
        exist_ok=True
    )

    # -----------------------------------------------------
    # 只保留成功结果
    # -----------------------------------------------------

    df = results_df[
        results_df[
            "Status"
        ] == "Success"
    ].copy()

    if df.empty:

        print(
            f"No successful results "
            f"for {metric}"
        )

        return

    # -----------------------------------------------------
    # 将无穷值转成 NaN
    # -----------------------------------------------------

    df[metric] = pd.to_numeric(
        df[metric],
        errors="coerce"
    )

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    df = df.dropna(
        subset=[metric]
    )

    if df.empty:

        print(
            f"No valid data for "
            f"{metric}"
        )

        return

    # -----------------------------------------------------
    # 获取算法
    # -----------------------------------------------------

    algorithms = [
        algorithm
        for algorithm in ALGORITHMS
        if algorithm in df[
            "Algorithm"
        ].unique()
    ]

    # -----------------------------------------------------
    # 获取降维方法
    # -----------------------------------------------------

    methods = sorted(
        df[
            "Method"
        ].unique()
    )

    # -----------------------------------------------------
    # 创建子图
    # -----------------------------------------------------

    n_algorithms = len(
        algorithms
    )

    n_cols = 2

    n_rows = int(
        np.ceil(
            n_algorithms / n_cols
        )
    )

    fig, axes = plt.subplots(

        n_rows,

        n_cols,

        figsize=(
            FIG_WIDTH,
            FIG_HEIGHT
        ),

        squeeze=False

    )

    axes = axes.flatten()

    # -----------------------------------------------------
    # 每一种聚类算法一个子图
    # -----------------------------------------------------

    for index, algorithm in enumerate(
        algorithms
    ):

        ax = axes[
            index
        ]

        algorithm_df = df[
            df[
                "Algorithm"
            ] == algorithm
        ]

        # -------------------------------------------------
        # 每一种降维方法画一条线
        # -------------------------------------------------

        for method in methods:

            method_df = algorithm_df[
                algorithm_df[
                    "Method"
                ] == method
            ].copy()

            if method_df.empty:

                continue

            method_df = method_df.sort_values(
                "Dimension"
            )

            ax.plot(

                method_df[
                    "Dimension"
                ],

                method_df[
                    metric
                ],

                marker="o",

                linewidth=2,

                markersize=5,

                label=method

            )

        # -------------------------------------------------
        # 标题
        # -------------------------------------------------

        ax.set_title(

            algorithm,

            fontsize=14,

            fontweight="bold"

        )

        # -------------------------------------------------
        # 坐标轴
        # -------------------------------------------------

        ax.set_xlabel(

            "Dimensionality",

            fontsize=12

        )

        ax.set_ylabel(

            metric,

            fontsize=12

        )

        # -------------------------------------------------
        # 网格
        # -------------------------------------------------

        ax.grid(

            True,

            linestyle="--",

            alpha=0.4

        )

        # -------------------------------------------------
        # X轴整数
        # -------------------------------------------------

        dimensions = sorted(
            algorithm_df[
                "Dimension"
            ].unique()
        )

        if len(dimensions) > 0:

            ax.set_xticks(
                dimensions
            )

        # -------------------------------------------------
        # 图例
        # -------------------------------------------------

        ax.legend(

            fontsize=10,

            loc="best"

        )

    # -----------------------------------------------------
    # 删除多余子图
    # -----------------------------------------------------

    for i in range(
        n_algorithms,
        len(axes)
    ):

        axes[
            i
        ].axis(
            "off"
        )

    # -----------------------------------------------------
    # 总标题
    # -----------------------------------------------------

    fig.suptitle(

        f"{metric}: Comparison across "
        f"dimensionality reduction methods "
        f"and dimensions",

        fontsize=17,

        fontweight="bold"

    )

    plt.tight_layout(
        rect=[
            0,
            0,
            1,
            0.95
        ]
    )

    # -----------------------------------------------------
    # 保存 PNG
    # -----------------------------------------------------

    png_file = os.path.join(

        plot_folder,

        f"{metric}_comparison.png"

    )

    plt.savefig(

        png_file,

        dpi=FIG_DPI,

        bbox_inches="tight"

    )

    # -----------------------------------------------------
    # 保存 PDF
    # -----------------------------------------------------

    pdf_file = os.path.join(

        plot_folder,

        f"{metric}_comparison.pdf"

    )

    plt.savefig(

        pdf_file,

        bbox_inches="tight"

    )

    plt.close()

    print(
        f"Plot saved: {png_file}"
    )

    print(
        f"Plot saved: {pdf_file}"
    )


# =========================================================
# 17. 绘制全部评价指标
# =========================================================

def plot_all_metrics(
    results_df
):

    print("\n")
    print("=" * 100)

    print(
        "GENERATING METRIC COMPARISON PLOTS"
    )

    print("=" * 100)

    for metric in METRICS_TO_PLOT:

        print(
            f"\nGenerating: {metric}"
        )

        plot_metric(

            results_df,

            metric

        )

    print("\n")
    print("=" * 100)

    print(
        "ALL METRIC PLOTS FINISHED"
    )

    print("=" * 100)


# =========================================================
# 18. 打印最终结果概况
# =========================================================

def print_summary(
    results_df
):

    print("\n")
    print("=" * 100)

    print(
        "CLUSTERING SUMMARY"
    )

    print("=" * 100)

    # -----------------------------------------------------
    # 总数据集
    # -----------------------------------------------------

    n_datasets = results_df[
        [
            "Method",
            "Dimension"
        ]
    ].drop_duplicates().shape[0]

    print(
        f"Number of datasets: "
        f"{n_datasets}"
    )

    # -----------------------------------------------------
    # 成功
    # -----------------------------------------------------

    success_count = np.sum(
        results_df[
            "Status"
        ] == "Success"
    )

    failed_count = np.sum(
        results_df[
            "Status"
        ] == "Failed"
    )

    print(
        f"Successful clustering: "
        f"{success_count}"
    )

    print(
        f"Failed / skipped: "
        f"{failed_count}"
    )

    # -----------------------------------------------------
    # 每种算法
    # -----------------------------------------------------

    print("\nResults by algorithm:")

    for algorithm in ALGORITHMS:

        sub = results_df[
            results_df[
                "Algorithm"
            ] == algorithm
        ]

        success = np.sum(
            sub[
                "Status"
            ] == "Success"
        )

        failed = np.sum(
            sub[
                "Status"
            ] == "Failed"
        )

        print(

            f"  {algorithm:<12} "
            f"Success={success:<4} "
            f"Failed={failed:<4}"

        )

    print("=" * 100)


# =========================================================
# 19. 主程序
# =========================================================

if __name__ == "__main__":

    total_start = time.time()

    # -----------------------------------------------------
    # 创建输出目录
    # -----------------------------------------------------

    os.makedirs(

        OUTPUT_FOLDER,

        exist_ok=True

    )

    # -----------------------------------------------------
    # 开始
    # -----------------------------------------------------

    print("\n")
    print("=" * 100)

    print(
        "MANUAL-PARAMETER CLUSTERING"
    )

    print("=" * 100)

    print(
        f"Data folder: "
        f"{DATA_FOLDER}"
    )

    print(
        f"Output folder: "
        f"{OUTPUT_FOLDER}"
    )

    print(
        "Standardization: OFF"
    )

    print(
        f"Algorithms: "
        f"{ALGORITHMS}"
    )

    print("=" * 100)

    # -----------------------------------------------------
    # 当前参数
    # -----------------------------------------------------

    print(
        "\nCurrent clustering parameters:"
    )

    print(
        "\nKMeans:"
    )

    print(
        KMEANS_PARAMS
    )

    print(
        "\nDBSCAN:"
    )

    print(
        DBSCAN_PARAMS
    )

    print(
        "\nBIRCH:"
    )

    print(
        BIRCH_PARAMS
    )

    print(
        "\nSpectral:"
    )

    print(
        SPECTRAL_PARAMS
    )

    print(
        "\nOPTICS:"
    )

    print(
        OPTICS_PARAMS
    )

    print("\n")

    # =====================================================
    # 运行聚类
    # =====================================================

    results_df = run_all()

    # =====================================================
    # 打印结果概况
    # =====================================================

    print_summary(
        results_df
    )

    # =====================================================
    # 生成评价指标对比图
    # =====================================================

    plot_all_metrics(
        results_df
    )

    # =====================================================
    # 完成
    # =====================================================

    total_time = (
        time.time()
        -
        total_start
    )

    print("\n")
    print("=" * 100)

    print(
        "ALL ANALYSIS FINISHED"
    )

    print("=" * 100)

    print(
        f"Total time: "
        f"{total_time:.2f} sec"
    )

    print(
        "\nOutput directory:"
    )

    print(
        os.path.abspath(
            OUTPUT_FOLDER
        )
    )

    print(
        "\nMain result:"
    )

    print(
        "all_clustering_metrics.csv"
    )

    print(
        "\nCluster labels:"
    )

    print(
        "cluster_labels/"
    )

    print(
        "\nCluster statistics:"
    )

    print(
        "cluster_statistics/"
    )

    print(
        "\nMetric comparison plots:"
    )

    print(
        "metric_plots/"
    )

    print("=" * 100)
