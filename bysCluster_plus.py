# -*- coding: utf-8 -*-
"""
Bayesian optimization with rank-based evaluation (full data, no Spectral).
- BIRCH: 不指定簇数量
- KMeans: 簇数范围 500–5000
只输出排名和数值 CSV，不生成图片。
"""

import os
import re
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, DBSCAN, Birch, OPTICS
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, calinski_harabasz_score
)
from sklearn.neighbors import NearestNeighbors

import optuna
from optuna.samplers import TPESampler

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# =========================================================
# 1. 路径与基本参数
# =========================================================

DATA_FOLDER = r"/data/home/fuzhongheng/LL/python/NEWTIPS/8Dimensionality_Reduction"
OUTPUT_FOLDER = r"/data/home/fuzhongheng/LL/python/NEWTIPS/Bayesian_clustering_rank"

RANDOM_STATE = 42


# =========================================================
# 2. 聚类算法
# =========================================================

ALGORITHMS = [
    "KMeans",
    "DBSCAN",
    "BIRCH",
    "OPTICS",
]


# =========================================================
# 3. 贝叶斯优化参数
# =========================================================

N_TRIALS = 100


# =========================================================
# 4. 创建输出目录
# =========================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
TRIALS_FOLDER = os.path.join(OUTPUT_FOLDER, "all_trials")
os.makedirs(TRIALS_FOLDER, exist_ok=True)


# =========================================================
# 5. 读取所有降维数据
# =========================================================

def load_all_data(folder):
    datasets = []
    if not os.path.exists(folder):
        raise FileNotFoundError(f"Data folder does not exist:\n{folder}")

    files = [f for f in os.listdir(folder) if f.lower().endswith(".csv")]

    print("=" * 100)
    print(f"Found {len(files)} CSV files")
    print("=" * 100)

    for file in sorted(files):
        path = os.path.join(folder, file)
        match = re.search(r"([A-Za-z]+).*?(\d+)\s*D", file, re.IGNORECASE)
        if match is None:
            print(f"Skip: cannot identify method/dimension -> {file}")
            continue

        method = match.group(1).upper()
        dimension = int(match.group(2))

        try:
            df = pd.read_csv(path)
            if df.shape[1] < 2:
                print(f"Skip: insufficient columns -> {file}")
                continue

            names = df.iloc[:, 0].values
            X = df.iloc[:, 1:].values.astype(np.float32)

            valid_mask = np.isfinite(X).all(axis=1)
            removed = int(np.sum(~valid_mask))
            X = X[valid_mask]
            names = names[valid_mask]

            if len(X) < 10:
                print(f"Skip: too few samples -> {file}")
                continue

            datasets.append({
                "file": file,
                "method": method,
                "dimension": dimension,
                "names": names,
                "X": X,
                "n_total": len(X),
            })

            print(f"Loaded: {file:<45} N={len(X):>10} D={X.shape[1]:>3} Removed={removed}")

        except Exception as e:
            print(f"ERROR reading {file}: {e}")

    print("=" * 100)
    print(f"Successfully loaded {len(datasets)} datasets")
    print("=" * 100)

    return datasets


# =========================================================
# 6. 数据预处理
# =========================================================

def preprocess_X(X):
    return np.asarray(X, dtype=np.float32)


# =========================================================
# 7. 聚类指标
# =========================================================

def compute_metrics(X, labels):
    labels = np.asarray(labels)
    mask = labels != -1
    valid_labels = labels[mask]
    X_valid = X[mask]

    noise_ratio = float(np.mean(labels == -1))

    if len(valid_labels) == 0 or len(np.unique(valid_labels)) < 2:
        return {
            "silhouette": np.nan,
            "dbi": np.nan,
            "chi": np.nan,
            "noise_ratio": noise_ratio,
            "n_clusters": 0,
        }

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

    return {
        "silhouette": sil,
        "dbi": dbi,
        "chi": chi,
        "noise_ratio": noise_ratio,
        "n_clusters": int(len(np.unique(valid_labels))),
    }


def proxy_score(m):
    """仅用于引导 Optuna 搜索的代理目标（等权归一化）。"""
    sil = m["silhouette"]
    dbi = m["dbi"]
    chi = m["chi"]

    if not np.isfinite(sil) or not np.isfinite(dbi) or not np.isfinite(chi):
        return -np.inf

    sil_norm = (sil + 1.0) / 2.0
    dbi_norm = 1.0 / (1.0 + max(dbi, 0.0))
    chi_norm = chi / (chi + 1000.0)

    return (sil_norm + dbi_norm + chi_norm) / 3.0


# =========================================================
# 8. 自适应 eps 范围（DBSCAN / OPTICS 用）
# =========================================================

def estimate_eps_range(X, k=5, low_pct=10, high_pct=90):
    n = X.shape[0]
    k_actual = min(k, n - 1)
    if k_actual < 1:
        return 0.01, 1.0

    nbrs = NearestNeighbors(n_neighbors=k_actual).fit(X)
    distances, _ = nbrs.kneighbors(X)
    k_dist = distances[:, -1]

    low = float(np.percentile(k_dist, low_pct))
    high = float(np.percentile(k_dist, high_pct))

    if low <= 0:
        low = max(1e-4, high * 0.01)
    if high <= low:
        high = low * 10.0
    return low, high


# =========================================================
# 9. 各算法的 Optuna 目标函数
# =========================================================

def build_objective_optics(X):
    eps_low, eps_high = estimate_eps_range(X)

    def objective(trial):
        min_samples = trial.suggest_int("min_samples", 3, 30)
        xi = trial.suggest_float("xi", 0.01, 0.2, log=True)
        min_cluster_size = trial.suggest_int("min_cluster_size", 5, 50)
        eps = trial.suggest_float("eps", eps_low, eps_high, log=True)

        try:
            labels = OPTICS(
                min_samples=min_samples,
                xi=xi,
                min_cluster_size=min_cluster_size,
                eps=eps,
            ).fit_predict(X)
        except Exception:
            return -np.inf

        m = compute_metrics(X, labels)

        trial.set_user_attr("silhouette", float(m["silhouette"]) if np.isfinite(m["silhouette"]) else np.nan)
        trial.set_user_attr("dbi", float(m["dbi"]) if np.isfinite(m["dbi"]) else np.nan)
        trial.set_user_attr("chi", float(m["chi"]) if np.isfinite(m["chi"]) else np.nan)
        trial.set_user_attr("n_clusters", int(m["n_clusters"]))
        trial.set_user_attr("noise_ratio", float(m["noise_ratio"]))

        return proxy_score(m)

    return objective


def build_objective_dbscan(X):
    eps_low, eps_high = estimate_eps_range(X)

    def objective(trial):
        eps = trial.suggest_float("eps", eps_low, eps_high, log=True)
        min_samples = trial.suggest_int("min_samples", 3, 30)

        try:
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        except Exception:
            return -np.inf

        m = compute_metrics(X, labels)

        trial.set_user_attr("silhouette", float(m["silhouette"]) if np.isfinite(m["silhouette"]) else np.nan)
        trial.set_user_attr("dbi", float(m["dbi"]) if np.isfinite(m["dbi"]) else np.nan)
        trial.set_user_attr("chi", float(m["chi"]) if np.isfinite(m["chi"]) else np.nan)
        trial.set_user_attr("n_clusters", int(m["n_clusters"]))
        trial.set_user_attr("noise_ratio", float(m["noise_ratio"]))

        return proxy_score(m)

    return objective


def build_objective_kmeans(X):
    n = X.shape[0]

    # ★ KMeans 簇数范围：500 到 5000
    min_k = 500
    max_k = 5000

    # 样本数不足以支持 500 个簇时，自动回退
    if n <= min_k + 1:
        min_k = 2
        max_k = max(2, min(max_k, n // 10))
    else:
        max_k = min(max_k, max(min_k + 1, n - 1))

    def objective(trial):
        n_clusters = trial.suggest_int("n_clusters", min_k, max_k, log=True)
        n_init = trial.suggest_categorical("n_init", [5, 10, 20])
        max_iter = trial.suggest_categorical("max_iter", [100, 300, 500])

        try:
            labels = KMeans(
                n_clusters=n_clusters,
                n_init=n_init,
                max_iter=max_iter,
                random_state=RANDOM_STATE,
            ).fit_predict(X)
        except Exception:
            return -np.inf

        m = compute_metrics(X, labels)

        trial.set_user_attr("silhouette", float(m["silhouette"]) if np.isfinite(m["silhouette"]) else np.nan)
        trial.set_user_attr("dbi", float(m["dbi"]) if np.isfinite(m["dbi"]) else np.nan)
        trial.set_user_attr("chi", float(m["chi"]) if np.isfinite(m["chi"]) else np.nan)
        trial.set_user_attr("n_clusters", int(m["n_clusters"]))
        trial.set_user_attr("noise_ratio", float(m["noise_ratio"]))

        return proxy_score(m)

    return objective


def build_objective_birch(X):
    def objective(trial):
        threshold = trial.suggest_float("threshold", 0.05, 2.0, log=True)
        branching_factor = trial.suggest_int("branching_factor", 10, 200)

        # ★ BIRCH 不指定簇数量，让算法自动决定
        try:
            labels = Birch(
                threshold=threshold,
                branching_factor=branching_factor,
                n_clusters=None,
            ).fit_predict(X)
        except Exception:
            return -np.inf

        m = compute_metrics(X, labels)

        trial.set_user_attr("silhouette", float(m["silhouette"]) if np.isfinite(m["silhouette"]) else np.nan)
        trial.set_user_attr("dbi", float(m["dbi"]) if np.isfinite(m["dbi"]) else np.nan)
        trial.set_user_attr("chi", float(m["chi"]) if np.isfinite(m["chi"]) else np.nan)
        trial.set_user_attr("n_clusters", int(m["n_clusters"]))
        trial.set_user_attr("noise_ratio", float(m["noise_ratio"]))

        return proxy_score(m)

    return objective


OBJECTIVE_BUILDERS = {
    "KMeans": build_objective_kmeans,
    "DBSCAN": build_objective_dbscan,
    "BIRCH": build_objective_birch,
    "OPTICS": build_objective_optics,
}


# =========================================================
# 10. 从最佳参数重建模型
# =========================================================

def build_model_from_params(algorithm, params):
    if algorithm == "KMeans":
        return KMeans(
            n_clusters=params["n_clusters"],
            n_init=params["n_init"],
            max_iter=params["max_iter"],
            random_state=RANDOM_STATE,
        )
    elif algorithm == "DBSCAN":
        return DBSCAN(
            eps=params["eps"],
            min_samples=params["min_samples"],
        )
    elif algorithm == "BIRCH":
        # ★ BIRCH 不指定簇数量
        return Birch(
            threshold=params["threshold"],
            branching_factor=params["branching_factor"],
            n_clusters=None,
        )
    elif algorithm == "OPTICS":
        return OPTICS(
            min_samples=params["min_samples"],
            xi=params["xi"],
            min_cluster_size=params["min_cluster_size"],
            eps=params["eps"],
        )
    raise ValueError(algorithm)


# =========================================================
# 11. 排名分析
# =========================================================
#
# 参数列加 Param_ 前缀，避免与指标列同名（例如 BIRCH 的
# n_clusters 参数 和 结果里的簇数量 n_clusters）。
# =========================================================

def analyze_trials(study):
    rows = []
    for t in study.trials:
        if t.value is None or not np.isfinite(t.value):
            continue

        row = {}
        # ★ 参数加前缀
        for k, v in t.params.items():
            row[f"Param_{k}"] = v

        # 指标列
        row["silhouette"] = t.user_attrs.get("silhouette", np.nan)
        row["dbi"] = t.user_attrs.get("dbi", np.nan)
        row["chi"] = t.user_attrs.get("chi", np.nan)
        row["n_clusters"] = t.user_attrs.get("n_clusters", np.nan)
        row["noise_ratio"] = t.user_attrs.get("noise_ratio", np.nan)
        row["proxy_score"] = float(t.value)
        row["trial_number"] = t.number
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df, None

    df = df.dropna(subset=["silhouette", "dbi", "chi"]).reset_index(drop=True)
    if df.empty:
        return df, None

    # 三指标排名（rank 1 = 最好）
    df["rank_sil"] = df["silhouette"].rank(ascending=False, method="min").astype(int)
    df["rank_dbi"] = df["dbi"].rank(ascending=True, method="min").astype(int)
    df["rank_chi"] = df["chi"].rank(ascending=False, method="min").astype(int)

    # 平均排名（越小越好）
    df["rank_avg"] = (df["rank_sil"] + df["rank_dbi"] + df["rank_chi"]) / 3.0
    df["rank_overall"] = df["rank_avg"].rank(method="min").astype(int)

    best_idx = df["rank_avg"].idxmin()
    best = df.loc[best_idx].to_dict()

    return df, best


# =========================================================
# 12. 单个 (数据集, 算法) 的贝叶斯优化 + 排名分析
# =========================================================

def optimize_one(dataset, algorithm, n_trials):
    X = dataset["X"]
    method = dataset["method"]
    dimension = dataset["dimension"]

    builder = OBJECTIVE_BUILDERS[algorithm]
    objective = builder(X)

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=RANDOM_STATE),
    )

    start = time.time()
    try:
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    except Exception as e:
        return None, {
            "Method": method,
            "Dimension": dimension,
            "Algorithm": algorithm,
            "Status": "Failed",
            "Error": str(e),
            "N_Samples": len(X),
        }
    elapsed = time.time() - start

    trials_df, best = analyze_trials(study)

    if trials_df.empty or best is None:
        return None, {
            "Method": method,
            "Dimension": dimension,
            "Algorithm": algorithm,
            "Status": "NoValidTrials",
            "Error": "所有 trial 都无效",
            "N_Samples": len(X),
        }

    # ★ 从 best 里提取参数（只取 Param_ 前缀的列）
    best_params = {
        k.replace("Param_", ""): v
        for k, v in best.items()
        if k.startswith("Param_")
    }

    # 用最佳参数在全量数据上重新跑一次
    try:
        model = build_model_from_params(algorithm, best_params)
        labels = model.fit_predict(X)
        final_m = compute_metrics(X, labels)
    except Exception:
        final_m = {"silhouette": np.nan, "dbi": np.nan, "chi": np.nan,
                   "noise_ratio": np.nan, "n_clusters": np.nan}

    row = {
        "Method": method,
        "Dimension": dimension,
        "Algorithm": algorithm,
        "Status": "Success",
        "Error": "",
        "N_Samples": len(X),
        "N_Trials": len(trials_df),
        "Time_sec": elapsed,
        "Best_Rank_Avg": float(best["rank_avg"]),
        "Best_Rank_Sil": int(best["rank_sil"]),
        "Best_Rank_DBI": int(best["rank_dbi"]),
        "Best_Rank_CHI": int(best["rank_chi"]),
        "Silhouette": final_m["silhouette"],
        "DBI": final_m["dbi"],
        "CHI": final_m["chi"],
        "N_Clusters": final_m["n_clusters"],
        "Noise_Ratio": final_m["noise_ratio"],
    }
    for k, v in best_params.items():
        row[f"Param_{k}"] = v

    return trials_df, row


# =========================================================
# 13. 主流程
# =========================================================

def run_all():
    datasets = load_all_data(DATA_FOLDER)

    processed = []
    for ds in datasets:
        new_ds = dict(ds)
        new_ds["X"] = preprocess_X(ds["X"])
        new_ds["n_used"] = len(new_ds["X"])
        processed.append(new_ds)

    total = len(processed) * len(ALGORITHMS)
    counter = 0
    summary_rows = []

    for ds in processed:
        method = ds["method"]
        dimension = ds["dimension"]

        print("\n" + "=" * 100)
        print(f"{method} {dimension}D | N={ds['n_used']} | D={ds['X'].shape[1]}")
        print("=" * 100)

        for algorithm in ALGORITHMS:
            counter += 1
            print(f"\n[{counter}/{total}] {algorithm}")

            trials_df, row = optimize_one(ds, algorithm, N_TRIALS)
            summary_rows.append(row)

            if trials_df is not None and not trials_df.empty:
                trials_file = os.path.join(
                    TRIALS_FOLDER,
                    f"{method}_{dimension}D_{algorithm}_trials.csv"
                )
                trials_df.to_csv(trials_file, index=False)
                print(f"  已保存所有 trial: {trials_file}")

            if row["Status"] == "Success":
                print(f"  最佳平均排名: {row['Best_Rank_Avg']:.2f}")
                print(f"  (rank_sil={row['Best_Rank_Sil']}, "
                      f"rank_dbi={row['Best_Rank_DBI']}, "
                      f"rank_chi={row['Best_Rank_CHI']})")
                print(f"  Silhouette: {row['Silhouette']:.4f}")
                print(f"  DBI:        {row['DBI']:.4f}")
                print(f"  CHI:        {row['CHI']:.2f}")
                print(f"  Clusters:   {row['N_Clusters']}")
                print(f"  Time:       {row['Time_sec']:.2f} sec")
                param_str = ", ".join(
                    f"{k.replace('Param_', '')}={v}"
                    for k, v in row.items() if k.startswith("Param_")
                )
                print(f"  Best params: {param_str}")
            else:
                print(f"  {row['Status']}: {row.get('Error', '')}")

    summary_df = pd.DataFrame(summary_rows)
    out = os.path.join(OUTPUT_FOLDER, "best_params_summary.csv")
    summary_df.to_csv(out, index=False)
    print("\n" + "=" * 100)
    print(f"汇总已保存: {out}")
    print("=" * 100)

    return summary_df


# =========================================================
# 14. 排名报告
# =========================================================

def generate_ranking_reports(summary_df, trials_folder, output_folder):
    """
    输出四份 CSV：
      1. best_params_with_ranks.csv           最佳参数 + 组内三指标排名
      2. per_dataset_algorithm_ranking.csv    跨算法三指标排名
      3. best_algorithm_per_dataset.csv       每个数据集最佳算法
      4. all_trials_combined.csv              所有 trial 展平
    """

    success = summary_df[summary_df["Status"] == "Success"].copy()

    # -----------------------------------------------------
    # 1. 最佳参数 + 组内三指标排名
    # -----------------------------------------------------

    if not success.empty:
        best_cols = [
            "Method", "Dimension", "Algorithm",
            "Best_Rank_Sil", "Best_Rank_DBI", "Best_Rank_CHI", "Best_Rank_Avg",
            "Silhouette", "DBI", "CHI", "N_Clusters", "Noise_Ratio",
            "N_Samples", "N_Trials", "Time_sec",
        ]
        best_cols = [c for c in best_cols if c in success.columns]
        param_cols = [c for c in success.columns if c.startswith("Param_")]

        best_df = success[best_cols + param_cols].copy()
        best_df = best_df.sort_values(
            ["Method", "Dimension", "Best_Rank_Avg"]
        )

        best_path = os.path.join(output_folder, "best_params_with_ranks.csv")
        best_df.to_csv(best_path, index=False)
        print(f"最佳参数+组内排名已保存: {best_path}")

    # -----------------------------------------------------
    # 2. 跨算法排名
    # -----------------------------------------------------

    if not success.empty:
        cross_rows = []
        for (method, dim), group in success.groupby(["Method", "Dimension"]):
            g = group.copy().reset_index(drop=True)

            g["Rank_Sil_AcrossAlgo"] = g["Silhouette"].rank(
                ascending=False, method="min"
            ).astype(int)
            g["Rank_DBI_AcrossAlgo"] = g["DBI"].rank(
                ascending=True, method="min"
            ).astype(int)
            g["Rank_CHI_AcrossAlgo"] = g["CHI"].rank(
                ascending=False, method="min"
            ).astype(int)

            g["Rank_Avg_AcrossAlgo"] = (
                g["Rank_Sil_AcrossAlgo"]
                + g["Rank_DBI_AcrossAlgo"]
                + g["Rank_CHI_AcrossAlgo"]
            ) / 3.0

            cross_rows.append(g)

        if cross_rows:
            cross_df = pd.concat(cross_rows, ignore_index=True)

            param_cols = [c for c in cross_df.columns if c.startswith("Param_")]
            base_cols = [
                "Method", "Dimension", "Algorithm",
                "Rank_Sil_AcrossAlgo", "Rank_DBI_AcrossAlgo",
                "Rank_CHI_AcrossAlgo", "Rank_Avg_AcrossAlgo",
                "Silhouette", "DBI", "CHI",
                "N_Clusters", "Noise_Ratio",
            ]
            ordered = [c for c in base_cols + param_cols if c in cross_df.columns]
            cross_df = cross_df[ordered].sort_values(
                ["Method", "Dimension", "Rank_Avg_AcrossAlgo"]
            )

            cross_path = os.path.join(output_folder, "per_dataset_algorithm_ranking.csv")
            cross_df.to_csv(cross_path, index=False)
            print(f"跨算法排名已保存: {cross_path}")

            # 每个数据集的最佳算法
            best_per_dataset = cross_df.loc[
                cross_df.groupby(["Method", "Dimension"])[
                    "Rank_Avg_AcrossAlgo"
                ].idxmin()
            ]
            best_path = os.path.join(output_folder, "best_algorithm_per_dataset.csv")
            best_per_dataset.to_csv(best_path, index=False)
            print(f"每个数据集最佳算法已保存: {best_path}")

    # -----------------------------------------------------
    # 3. 所有 trial 汇总
    # -----------------------------------------------------

    if not os.path.exists(trials_folder):
        return

    all_trials_rows = []
    for f in sorted(os.listdir(trials_folder)):
        if not f.endswith("_trials.csv"):
            continue
        path = os.path.join(trials_folder, f)
        try:
            df = pd.read_csv(path)
        except Exception:
            continue

        base = f.replace("_trials.csv", "")
        parts = base.split("_")
        if len(parts) < 3:
            continue
        method = parts[0]
        dim_str = parts[1].replace("D", "")
        try:
            dimension = int(dim_str)
        except Exception:
            continue
        algorithm = parts[2]

        df.insert(0, "Algorithm", algorithm)
        df.insert(0, "Dimension", dimension)
        df.insert(0, "Method", method)

        all_trials_rows.append(df)

    if all_trials_rows:
        combined = pd.concat(all_trials_rows, ignore_index=True)
        combined_path = os.path.join(output_folder, "all_trials_combined.csv")
        combined.to_csv(combined_path, index=False)
        print(f"所有 trial 汇总已保存: {combined_path}")


# =========================================================
# 15. 摘要
# =========================================================

def print_summary(summary_df):
    print("\n" + "=" * 100)
    print("SUMMARY (best by average rank)")
    print("=" * 100)

    success = summary_df[summary_df["Status"] == "Success"]
    print(f"Total combinations: {len(summary_df)}")
    print(f"Successful: {len(success)}")
    print(f"Failed/Skipped: {len(summary_df) - len(success)}")

    print("\nBest per algorithm (average rank):")
    for algo in ALGORITHMS:
        sub = success[success["Algorithm"] == algo]
        if sub.empty:
            print(f"  {algo:<12} (no success)")
            continue
        idx = sub["Best_Rank_Avg"].idxmin()
        b = sub.loc[idx]
        print(
            f"  {algo:<12} "
            f"Method={b['Method']} {int(b['Dimension'])}D, "
            f"rank_avg={b['Best_Rank_Avg']:.2f}, "
            f"Sil={b['Silhouette']:.3f}, "
            f"DBI={b['DBI']:.3f}, "
            f"CHI={b['CHI']:.1f}"
        )

    print("\nBest per dataset (average rank):")
    if not success.empty:
        for (method, dim), sub in success.groupby(["Method", "Dimension"]):
            idx = sub["Best_Rank_Avg"].idxmin()
            b = sub.loc[idx]
            print(
                f"  {method} {int(dim)}D: "
                f"{b['Algorithm']} "
                f"rank_avg={b['Best_Rank_Avg']:.2f}, "
                f"Sil={b['Silhouette']:.3f}, "
                f"DBI={b['DBI']:.3f}, "
                f"CHI={b['CHI']:.1f}"
            )

    print("=" * 100)


# =========================================================
# 16. 主程序
# =========================================================

if __name__ == "__main__":
    total_start = time.time()

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    print("\n" + "=" * 100)
    print("BAYESIAN OPTIMIZATION WITH RANK-BASED EVALUATION")
    print("=" * 100)
    print(f"Data folder: {DATA_FOLDER}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    print(f"Algorithms: {ALGORITHMS}")
    print(f"N_TRIALS per (dataset, algorithm): {N_TRIALS}")
    print(f"Sampling: OFF (full data)")
    print(f"Evaluation: rank-based (no weighting)")
    print(f"  rank_sil  : Silhouette descending (1 = highest)")
    print(f"  rank_dbi  : DBI ascending         (1 = lowest)")
    print(f"  rank_chi  : CHI descending        (1 = highest)")
    print(f"  rank_avg  : mean of three ranks   (minimize)")
    print(f"KMeans n_clusters range: 500 - 5000")
    print(f"BIRCH n_clusters: None (auto)")
    print("=" * 100)

    summary_df = run_all()

    print_summary(summary_df)

    generate_ranking_reports(summary_df, TRIALS_FOLDER, OUTPUT_FOLDER)

    total_time = time.time() - total_start
    print("\n" + "=" * 100)
    print("ALL DONE")
    print("=" * 100)
    print(f"Total time: {total_time:.2f} sec")
    print(f"Output: {os.path.abspath(OUTPUT_FOLDER)}")
    print("\n输出 CSV 文件:")
    print("  best_params_summary.csv             所有 (数据集, 算法) 汇总")
    print("  best_params_with_ranks.csv          最佳参数 + 组内三指标排名")
    print("  per_dataset_algorithm_ranking.csv   跨算法三指标排名")
    print("  best_algorithm_per_dataset.csv      每个数据集最佳算法")
    print("  all_trials_combined.csv             所有 trial 展平")
    print("  all_trials/                         每个组合的 100 个 trial 明细")
    print("=" * 100)