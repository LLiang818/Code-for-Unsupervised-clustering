# -*- coding: utf-8 -*-

import os
import json
import inspect

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE, trustworthiness

import umap.umap_ as umap


# ============================================================
# 1. 参数设置
# ============================================================

INPUT_FILE = r"/data/home/fuzhongheng/LL/python/NEWTIPS/Min-Maxdate.csv"
OUTPUT_DIR = r"/data/home/fuzhongheng/LL/python/NEWTIPS/Dimensionality_sens_Reduction_100"

# 抽样比例
# None 或 1.0 : 使用全部数据（13 万条 → trustworthiness 会 OOM）
# 0.5 / 0.2 / 0.1 / 0.05 : 分别对应约 6.7w / 2.7w / 1.3w / 6.7k
SAMPLE_RATIO = 1

SAMPLE_RANDOM_STATE = 42

# Trustworthiness 独立评估抽样：降维仍使用 X 全部样本，只有指标评估使用固定子集
TRUST_EVAL_MAX_SAMPLES = 10000
TRUST_EVAL_RANDOM_STATE = 42

RANDOM_STATE = 42

# Trustworthiness 独立评估抽样：降维仍使用 X 全部样本，只有指标评估使用固定子集
TRUST_EVAL_MAX_SAMPLES = 10000
TRUST_EVAL_RANDOM_STATE = 42


# ============================================================
# 2. t-SNE 基准参数（★ 与实际脚本完全一致 ★）
# ============================================================
#
# 你实际使用的降维脚本只显式设置了：
#   perplexity, max_iter, learning_rate, random_state
#
# 没有设置 init 和 metric，因此使用 sklearn 默认值。
#
# 为 100% 保证基准一致，本脚本也不显式指定 init 和 metric。
# 实际生效的默认值会在 JSON 配置中自动记录。
# ============================================================

TSNE_DIMS = [2, 3]

TSNE_PERPLEXITY = 30
TSNE_MAX_ITER = 1000
TSNE_LEARNING_RATE = 200
TSNE_RANDOM_STATE = 42

# Trustworthiness 独立评估抽样：降维仍使用 X 全部样本，只有指标评估使用固定子集
TRUST_EVAL_MAX_SAMPLES = 10000
TRUST_EVAL_RANDOM_STATE = 42


# ------------------------------------------------------------
# 自动探测 sklearn 的 TSNE 默认 init / metric
# ------------------------------------------------------------

_tsne_sig = inspect.signature(TSNE.__init__)

DEFAULT_TSNE_INIT = _tsne_sig.parameters["init"].default
DEFAULT_TSNE_METRIC = _tsne_sig.parameters["metric"].default

print("=" * 70)
print("sklearn TSNE 默认参数")
print("=" * 70)
print(f"  init   = {DEFAULT_TSNE_INIT}")
print(f"  metric = {DEFAULT_TSNE_METRIC}")
print("=" * 70)


# ============================================================
# 3. UMAP 基准参数（★ 与实际脚本完全一致 ★）
# ============================================================

UMAP_DIMS = [100, 150, 200]

UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_METRIC = "euclidean"
UMAP_RANDOM_STATE = 42

# Trustworthiness 独立评估抽样：降维仍使用 X 全部样本，只有指标评估使用固定子集
TRUST_EVAL_MAX_SAMPLES = 10000
TRUST_EVAL_RANDOM_STATE = 42


# ============================================================
# 4. 敏感性测试扫描范围
# ============================================================

# t-SNE
TSNE_PERPLEXITY_TEST = [5, 10, 30, 50, 100]
TSNE_LEARNING_RATE_TEST = [50, 100, 200, 500, 1000]
TSNE_MAX_ITER_TEST = [500, 1000, 2000, 3000]
TSNE_INIT_TEST = ["pca", "random"]
TSNE_METRIC_TEST = ["euclidean", "cosine", "manhattan"]
TSNE_SEED_TEST = [0, 21, 42, 77, 100]

# UMAP
UMAP_NEIGHBORS_TEST = [5, 15, 30, 50, 100]
UMAP_MIN_DIST_TEST = [0.0, 0.1, 0.3, 0.5]
UMAP_METRIC_TEST = ["euclidean", "cosine", "manhattan"]
UMAP_SEED_TEST = [0, 21, 42, 77, 100]

TRUST_K_VALUES = [5, 10, 15, 30]


# ============================================================
# 5. 创建输出目录
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

TSNE_SENS_DIR = os.path.join(OUTPUT_DIR, "TSNE_sensitivity")
UMAP_SENS_DIR = os.path.join(OUTPUT_DIR, "UMAP_sensitivity")
os.makedirs(TSNE_SENS_DIR, exist_ok=True)
os.makedirs(UMAP_SENS_DIR, exist_ok=True)


# ============================================================
# 6. 读取数据
# ============================================================

print("\n" + "=" * 70)
print("读取数据")
print("=" * 70)

df = pd.read_csv(INPUT_FILE)
print(f"原始数据大小: {df.shape}")


# ============================================================
# 7. 自动选择数值特征
# ============================================================

numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

if len(numeric_columns) == 0:
    raise ValueError("数据中没有找到数值型特征！")

print(f"数值特征数量: {len(numeric_columns)}")

X = df[numeric_columns].values.astype(np.float32)


# ============================================================
# 8. 删除 NaN / Inf
# ============================================================

valid_mask = np.isfinite(X).all(axis=1)

if not valid_mask.all():
    print(f"发现 {np.sum(~valid_mask)} 行包含 NaN 或 Inf，将自动删除。")
    df = df.loc[valid_mask].reset_index(drop=True)
    X = X[valid_mask]

print(f"清洗后数据大小: {X.shape}")


# ============================================================
# 9. 数据抽样
# ============================================================

n_total = len(X)

if SAMPLE_RATIO is not None and 0 < SAMPLE_RATIO < 1.0:

    n_sample = max(10, int(n_total * SAMPLE_RATIO))

    if n_sample < n_total:

        rng = np.random.default_rng(SAMPLE_RANDOM_STATE)

        sample_idx = rng.choice(
            n_total,
            size=n_sample,
            replace=False
        )
        sample_idx.sort()

        df = df.iloc[sample_idx].reset_index(drop=True)
        X = X[sample_idx]

        print(
            f"\n随机抽样: {n_sample} / {n_total} "
            f"({SAMPLE_RATIO:.1%})"
        )
        print(f"抽样后数据大小: {X.shape}")

    else:
        print(
            f"\n抽样比例 {SAMPLE_RATIO} 对应的样本数 "
            f"≥ 总样本数，使用全部数据。"
        )

else:
    print(
        f"\n不进行抽样（SAMPLE_RATIO={SAMPLE_RATIO}），"
        f"使用全部 {n_total} 条数据。"
    )


# ============================================================
# 9.1 固定 Trustworthiness 评估子集
# ============================================================

# 仅用于 Trustworthiness 评估，不改变 t-SNE / UMAP 的降维输入数据。
# 所有基准与敏感性测试都使用同一批评估样本，保证横向比较公平。
rng_eval = np.random.default_rng(TRUST_EVAL_RANDOM_STATE)
n_eval = min(TRUST_EVAL_MAX_SAMPLES, len(X))
TRUST_EVAL_IDX = np.sort(
    rng_eval.choice(len(X), size=n_eval, replace=False)
)
print(
    f"Trustworthiness 固定评估样本数: {n_eval} / {len(X)} "
    f"(random_state={TRUST_EVAL_RANDOM_STATE})",
    flush=True
)


# ============================================================
# 9.1 Trustworthiness 内存估算
# ============================================================

n_used = len(X)

# Trustworthiness 仅在固定评估子集上计算，估算对应评估规模的距离矩阵内存。
mem_estimate_gb = 2 * n_eval * n_eval * 8 / (1024 ** 3)

print("\n" + "-" * 70)
print("Trustworthiness 内存估算")
print("-" * 70)
print(f"降维使用的样本数: {n_used}")
print(f"Trustworthiness 评估样本数: {n_eval}")
print(f"预计内存峰值:   ~{mem_estimate_gb:.2f} GB")
if mem_estimate_gb > 16:
    print("⚠ 警告: 预计内存超过 16 GB，可能 OOM，建议调小 SAMPLE_RATIO。")
elif mem_estimate_gb > 8:
    print("注意: 预计内存较高，请确认机器可用内存充足。")
else:
    print("内存占用正常。")
print("-" * 70 + "\n")


# ============================================================
# 10. 安全性检查
# ============================================================

n_samples = X.shape[0]
max_k = max(TRUST_K_VALUES)

# sklearn 的 trustworthiness 要求 n_neighbors < n_samples / 2。
if n_eval <= 2 * max_k:
    raise ValueError(
        f"Trustworthiness 评估样本数 n_eval={n_eval} 不足；"
        f"最大 k={max_k} 时必须满足 n_eval > {2 * max_k}。"
    )

max_perplexity = max(TSNE_PERPLEXITY_TEST)
if n_samples <= max_perplexity:
    raise ValueError(
        f"样本数 {n_samples} 不足以支持最大 perplexity={max_perplexity}。"
    )

max_neighbors = max(UMAP_NEIGHBORS_TEST)
if n_samples <= max_neighbors:
    raise ValueError(
        f"样本数 {n_samples} 不足以支持最大 UMAP n_neighbors={max_neighbors}。"
    )


# ============================================================
# 11. 工具函数
# ============================================================

def compute_trustworthiness_multi_k(X_high, X_low, k_values):
    """
    在固定的 TRUST_EVAL_IDX 子集上计算 Trustworthiness。
    X_high / X_low 仍传入全量数据及其嵌入；仅指标评估使用子集。
    异常会打印出来，避免静默地把所有失败都变成 NaN。
    """
    scores = {}
    X_high_eval = np.asarray(X_high)[TRUST_EVAL_IDX]
    X_low_eval = np.asarray(X_low)[TRUST_EVAL_IDX]
    n_eval_local = len(X_high_eval)

    for k in k_values:
        try:
            if k <= 0 or k >= n_eval_local / 2:
                raise ValueError(
                    f"k={k} 不满足 Trustworthiness 要求："
                    f"0 < k < n_eval/2，当前 n_eval={n_eval_local}"
                )
            if not np.isfinite(X_high_eval).all():
                raise ValueError("高维评估数据包含 NaN 或 Inf")
            if not np.isfinite(X_low_eval).all():
                raise ValueError("低维嵌入评估数据包含 NaN 或 Inf")

            score = trustworthiness(
                X_high_eval, X_low_eval, n_neighbors=k
            )
            if not np.isfinite(score):
                raise ValueError(f"Trustworthiness 返回非有限值：{score}")
            scores[k] = float(score)

        except Exception as e:
            print(
                f"\n[Trustworthiness 计算失败] k={k}; "
                f"高维子集={X_high_eval.shape}; 低维子集={X_low_eval.shape}; "
                f"异常={type(e).__name__}: {e}",
                flush=True
            )
            scores[k] = np.nan

    return scores


# ============================================================
# 12. t-SNE 基准降维（★ 与实际脚本调用完全一致 ★）
# ============================================================

print("\n" + "=" * 70)
print("t-SNE 基准降维（基准 = 主稿实际使用参数）")
print("=" * 70)

print(
    f"基准参数: perplexity={TSNE_PERPLEXITY}, "
    f"max_iter={TSNE_MAX_ITER}, "
    f"learning_rate={TSNE_LEARNING_RATE}, "
    f"random_state={TSNE_RANDOM_STATE}"
)
print(
    f"init / metric 未显式指定，"
    f"实际生效: init={DEFAULT_TSNE_INIT}, metric={DEFAULT_TSNE_METRIC}"
)

tsne_baselines = {}

for dim in TSNE_DIMS:
    print(f"\nt-SNE → {dim}D")

    # ★ 不传 init 和 metric，与实际脚本调用完全一致
    model = TSNE(
        n_components=dim,
        perplexity=TSNE_PERPLEXITY,
        max_iter=TSNE_MAX_ITER,
        learning_rate=TSNE_LEARNING_RATE,
        random_state=TSNE_RANDOM_STATE,
        verbose=0,
    )
    X_emb = model.fit_transform(X)
    tsne_baselines[dim] = X_emb

    tsne_df = pd.DataFrame(
        X_emb,
        columns=[f"tSNE_{i+1}" for i in range(dim)]
    )
    tsne_df.to_csv(
        os.path.join(OUTPUT_DIR, f"tSNE_{dim}D.csv"),
        index=False
    )

    if dim == 2:
        plt.figure(figsize=(8, 7))
        plt.scatter(X_emb[:, 0], X_emb[:, 1], s=5, alpha=0.6)
        plt.xlabel("t-SNE 1")
        plt.ylabel("t-SNE 2")
        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR, "tSNE_2D.png"),
            dpi=1200
        )
        plt.close()

    base_scores = compute_trustworthiness_multi_k(X, X_emb, TRUST_K_VALUES)
    print(f"  ★ 基准 Trustworthiness: {base_scores}")


# ============================================================
# 13. t-SNE 参数敏感性测试
# ============================================================

print("\n" + "=" * 70)
print("t-SNE 参数敏感性测试（基准 = 主稿实际参数）")
print("=" * 70)

tsne_sensitivity_results = []


def run_tsne_and_score(dim, **kwargs):
    """
    基准：只传实际脚本用到的参数（不传 init / metric）。
    敏感性测试：通过 kwargs 覆盖某个参数。
    """
    params = dict(
        n_components=dim,
        perplexity=TSNE_PERPLEXITY,
        max_iter=TSNE_MAX_ITER,
        learning_rate=TSNE_LEARNING_RATE,
        random_state=TSNE_RANDOM_STATE,
        verbose=0,
    )
    # ★ 只有测试 init / metric 时才显式传入，其他测试不传
    params.update(kwargs)
    model = TSNE(**params)
    X_emb = model.fit_transform(X)
    return compute_trustworthiness_multi_k(X, X_emb, TRUST_K_VALUES)


def append_tsne_results(dim, param, value, scores):
    row = {"Dimension": dim, "Parameter": param, "Value": value}
    row.update({f"Trust_k{k}": scores[k] for k in TRUST_K_VALUES})
    tsne_sensitivity_results.append(row)


# ---- perplexity ----
for dim in TSNE_DIMS:
    for value in TSNE_PERPLEXITY_TEST:
        if value >= n_samples:
            print(f"  跳过 t-SNE perplexity={value}（样本数不足）")
            continue
        print(f"  t-SNE {dim}D perplexity={value}")
        scores = run_tsne_and_score(dim, perplexity=value)
        append_tsne_results(dim, "perplexity", value, scores)

# ---- learning_rate ----
for dim in TSNE_DIMS:
    for value in TSNE_LEARNING_RATE_TEST:
        print(f"  t-SNE {dim}D learning_rate={value}")
        scores = run_tsne_and_score(dim, learning_rate=value)
        append_tsne_results(dim, "learning_rate", value, scores)

# ---- max_iter ----
for dim in TSNE_DIMS:
    for value in TSNE_MAX_ITER_TEST:
        print(f"  t-SNE {dim}D max_iter={value}")
        scores = run_tsne_and_score(dim, max_iter=value)
        append_tsne_results(dim, "max_iter", value, scores)

# ---- init ----
# 注意：这里显式传入 init，其他参数保持基准
for dim in TSNE_DIMS:
    for value in TSNE_INIT_TEST:
        print(f"  t-SNE {dim}D init={value}")
        scores = run_tsne_and_score(dim, init=value)
        append_tsne_results(dim, "init", value, scores)

# ---- metric ----
for dim in TSNE_DIMS:
    for value in TSNE_METRIC_TEST:
        print(f"  t-SNE {dim}D metric={value}")
        scores = run_tsne_and_score(dim, metric=value)
        append_tsne_results(dim, "metric", value, scores)

# ---- random_state ----
for dim in TSNE_DIMS:
    for value in TSNE_SEED_TEST:
        print(f"  t-SNE {dim}D random_state={value}")
        scores = run_tsne_and_score(dim, random_state=value)
        append_tsne_results(dim, "random_state", value, scores)


tsne_sens_df = pd.DataFrame(tsne_sensitivity_results)
tsne_sens_df.to_csv(
    os.path.join(TSNE_SENS_DIR, "TSNE_sensitivity_trustworthiness.csv"),
    index=False
)

print("t-SNE 敏感性测试完成")


# ============================================================
# 14. t-SNE 敏感性可视化
# ============================================================

def plot_tsne_sensitivity(df_sens, param_name):
    subset = df_sens[df_sens["Parameter"] == param_name]
    if subset.empty:
        return

    for k in TRUST_K_VALUES:
        col = f"Trust_k{k}"
        plt.figure(figsize=(7, 5))
        for dim in TSNE_DIMS:
            sub_dim = subset[subset["Dimension"] == dim].copy()
            try:
                sub_dim = sub_dim.sort_values("Value")
            except TypeError:
                pass
            plt.plot(
                sub_dim["Value"].astype(str),
                sub_dim[col],
                marker="o",
                label=f"t-SNE {dim}D"
            )
        plt.xlabel(param_name)
        plt.ylabel(f"Trustworthiness (k={k})")
        plt.title(f"t-SNE sensitivity: {param_name}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            os.path.join(TSNE_SENS_DIR, f"tsne_sens_{param_name}_k{k}.png"),
            dpi=300
        )
        plt.close()


for param in ["perplexity", "learning_rate", "max_iter",
              "init", "metric", "random_state"]:
    plot_tsne_sensitivity(tsne_sens_df, param)


# ============================================================
# 15. UMAP 基准降维（★ 与实际脚本调用完全一致 ★）
# ============================================================

print("\n" + "=" * 70)
print("UMAP 基准降维（基准 = 主稿实际使用参数）")
print("=" * 70)

print(
    f"基准参数: n_neighbors={UMAP_N_NEIGHBORS}, "
    f"min_dist={UMAP_MIN_DIST}, "
    f"metric={UMAP_METRIC}, "
    f"random_state={UMAP_RANDOM_STATE}"
)

umap_baselines = {}

for dim in UMAP_DIMS:
    print(f"\nUMAP → {dim}D")
    reducer = umap.UMAP(
        n_components=dim,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=UMAP_RANDOM_STATE,
        verbose=False,
    )
    X_emb = reducer.fit_transform(X)
    umap_baselines[dim] = X_emb

    umap_df = pd.DataFrame(
        X_emb,
        columns=[f"UMAP_{i+1}" for i in range(dim)]
    )
    umap_df.to_csv(
        os.path.join(OUTPUT_DIR, f"UMAP_{dim}D.csv"),
        index=False
    )

    if dim == 2:
        plt.figure(figsize=(8, 7))
        plt.scatter(X_emb[:, 0], X_emb[:, 1], s=5, alpha=0.6)
        plt.xlabel("UMAP 1")
        plt.ylabel("UMAP 2")
        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR, "UMAP_2D.png"),
            dpi=1200
        )
        plt.close()

    base_scores = compute_trustworthiness_multi_k(X, X_emb, TRUST_K_VALUES)
    print(f"  ★ 基准 Trustworthiness: {base_scores}")


# ============================================================
# 16. UMAP 参数敏感性测试
# ============================================================

print("\n" + "=" * 70)
print("UMAP 参数敏感性测试（基准 = 主稿实际参数）")
print("=" * 70)

umap_sensitivity_results = []


def run_umap_and_score(dim, **kwargs):
    params = dict(
        n_components=dim,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=UMAP_RANDOM_STATE,
        verbose=False,
    )
    params.update(kwargs)
    reducer = umap.UMAP(**params)
    X_emb = reducer.fit_transform(X)
    return compute_trustworthiness_multi_k(X, X_emb, TRUST_K_VALUES)


def append_umap_results(dim, param, value, scores):
    row = {"Dimension": dim, "Parameter": param, "Value": value}
    row.update({f"Trust_k{k}": scores[k] for k in TRUST_K_VALUES})
    umap_sensitivity_results.append(row)


for dim in UMAP_DIMS:
    for value in UMAP_NEIGHBORS_TEST:
        if value >= n_samples:
            print(f"  跳过 UMAP n_neighbors={value}（样本数不足）")
            continue
        print(f"  UMAP {dim}D n_neighbors={value}")
        scores = run_umap_and_score(dim, n_neighbors=value)
        append_umap_results(dim, "n_neighbors", value, scores)

for dim in UMAP_DIMS:
    for value in UMAP_MIN_DIST_TEST:
        print(f"  UMAP {dim}D min_dist={value}")
        scores = run_umap_and_score(dim, min_dist=value)
        append_umap_results(dim, "min_dist", value, scores)

for dim in UMAP_DIMS:
    for value in UMAP_METRIC_TEST:
        print(f"  UMAP {dim}D metric={value}")
        scores = run_umap_and_score(dim, metric=value)
        append_umap_results(dim, "metric", value, scores)

for dim in UMAP_DIMS:
    for value in UMAP_SEED_TEST:
        print(f"  UMAP {dim}D random_state={value}")
        scores = run_umap_and_score(dim, random_state=value)
        append_umap_results(dim, "random_state", value, scores)


umap_sens_df = pd.DataFrame(umap_sensitivity_results)
umap_sens_df.to_csv(
    os.path.join(UMAP_SENS_DIR, "UMAP_sensitivity_trustworthiness.csv"),
    index=False
)

print("UMAP 敏感性测试完成")


# ============================================================
# 17. UMAP 敏感性可视化
# ============================================================

def plot_umap_sensitivity(df_sens, param_name):
    subset = df_sens[df_sens["Parameter"] == param_name]
    if subset.empty:
        return

    dims_to_plot = UMAP_DIMS

    for k in TRUST_K_VALUES:
        col = f"Trust_k{k}"
        plt.figure(figsize=(9, 6))
        for dim in dims_to_plot:
            sub_dim = subset[subset["Dimension"] == dim].copy()
            try:
                sub_dim = sub_dim.sort_values("Value")
            except TypeError:
                pass
            plt.plot(
                sub_dim["Value"].astype(str),
                sub_dim[col],
                marker="o",
                label=f"UMAP {dim}D"
            )
        plt.xlabel(param_name)
        plt.ylabel(f"Trustworthiness (k={k})")
        plt.title(f"UMAP sensitivity: {param_name}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            os.path.join(UMAP_SENS_DIR, f"umap_sens_{param_name}_k{k}.png"),
            dpi=300
        )
        plt.close()


for param in ["n_neighbors", "min_dist", "metric", "random_state"]:
    plot_umap_sensitivity(umap_sens_df, param)


# ============================================================
# 18. UMAP 维度敏感性
# ============================================================

print("\n" + "=" * 70)
print("UMAP 维度敏感性（Trustworthiness vs Dimension）")
print("=" * 70)

dimension_results = []
for dim in UMAP_DIMS:
    scores = compute_trustworthiness_multi_k(
        X, umap_baselines[dim], TRUST_K_VALUES
    )
    row = {"Dimension": dim}
    row.update({f"Trust_k{k}": scores[k] for k in TRUST_K_VALUES})
    dimension_results.append(row)

dimension_df = pd.DataFrame(dimension_results)
dimension_df.to_csv(
    os.path.join(OUTPUT_DIR, "UMAP_dimension_trustworthiness.csv"),
    index=False
)

for k in TRUST_K_VALUES:
    col = f"Trust_k{k}"
    plt.figure(figsize=(8, 5))
    plt.plot(
        dimension_df["Dimension"],
        dimension_df[col],
        marker="o"
    )
    plt.xlabel("UMAP Dimension")
    plt.ylabel(f"Trustworthiness (k={k})")
    plt.title(f"UMAP dimension sensitivity (Trustworthiness, k={k})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, f"UMAP_dimension_trust_k{k}.png"),
        dpi=300
    )
    plt.close()


# ============================================================
# 19. 汇总表
# ============================================================

def summarize_sensitivity(df_sens, method_name, out_path):
    rows = []
    for (dim, param), group in df_sens.groupby(["Dimension", "Parameter"]):
        for k in TRUST_K_VALUES:
            col = f"Trust_k{k}"
            vals = pd.to_numeric(group[col], errors="coerce").to_numpy(dtype=float)
            valid_vals = vals[np.isfinite(vals)]

            if len(valid_vals) == 0:
                mean = std = min_val = max_val = np.nan
                print(
                    f"[汇总警告] {method_name}, dim={dim}, "
                    f"parameter={param}, k={k} 全部为 NaN；"
                    f"请检查前面的 Trustworthiness 计算日志。",
                    flush=True
                )
            else:
                mean = float(np.mean(valid_vals))
                std = float(np.std(valid_vals))
                min_val = float(np.min(valid_vals))
                max_val = float(np.max(valid_vals))

            rows.append({
                "Method": method_name,
                "Dimension": dim,
                "Parameter": param,
                "k": k,
                "N_valid": int(len(valid_vals)),
                "Mean": mean,
                "Std": std,
                "Min": min_val,
                "Max": max_val,
            })
    pd.DataFrame(rows).to_csv(out_path, index=False)

summarize_sensitivity(
    tsne_sens_df, "t-SNE",
    os.path.join(TSNE_SENS_DIR, "TSNE_sensitivity_summary.csv")
)

summarize_sensitivity(
    umap_sens_df, "UMAP",
    os.path.join(UMAP_SENS_DIR, "UMAP_sensitivity_summary.csv")
)


# ============================================================
# 20. 保存参数配置（JSON）
# ============================================================

import sklearn
import umap as umap_pkg

config = {
    "sampling": {
        "sample_ratio": SAMPLE_RATIO,
        "sample_random_state": SAMPLE_RANDOM_STATE,
        "n_total": int(n_total),
        "n_used": int(n_used),
    },

    # ★ 基准 = 主稿实际使用的参数
    "tSNE_baseline": {
        "dims": TSNE_DIMS,
        "perplexity": TSNE_PERPLEXITY,
        "learning_rate": TSNE_LEARNING_RATE,
        "max_iter": TSNE_MAX_ITER,
        "init": DEFAULT_TSNE_INIT,       # ★ 实际生效值
        "metric": DEFAULT_TSNE_METRIC,   # ★ 实际生效值
        "random_state": TSNE_RANDOM_STATE,
        "note": (
            "init and metric were not explicitly set; "
            "the sklearn defaults were used to match "
            "the main analysis script exactly."
        ),
    },

    "UMAP_baseline": {
        "dims": UMAP_DIMS,
        "n_neighbors": UMAP_N_NEIGHBORS,
        "min_dist": UMAP_MIN_DIST,
        "metric": UMAP_METRIC,
        "random_state": UMAP_RANDOM_STATE,
    },

    "sensitivity_tests": {
        "tSNE": {
            "perplexity": TSNE_PERPLEXITY_TEST,
            "learning_rate": TSNE_LEARNING_RATE_TEST,
            "max_iter": TSNE_MAX_ITER_TEST,
            "init": TSNE_INIT_TEST,
            "metric": TSNE_METRIC_TEST,
            "random_state": TSNE_SEED_TEST,
        },
        "UMAP": {
            "n_neighbors": UMAP_NEIGHBORS_TEST,
            "min_dist": UMAP_MIN_DIST_TEST,
            "metric": UMAP_METRIC_TEST,
            "random_state": UMAP_SEED_TEST,
        },
    },

    "evaluation": {
        "metric": "Trustworthiness",
        "k_values": TRUST_K_VALUES,
        "evaluation_max_samples": TRUST_EVAL_MAX_SAMPLES,
        "evaluation_random_state": TRUST_EVAL_RANDOM_STATE,
        "actual_evaluation_samples": int(n_eval),
        "note": (
            "Dimensionality reduction uses the configured X dataset; "
            "Trustworthiness is evaluated on a fixed random subset shared "
            "by all baseline and sensitivity runs. Scores are subset-based."
        ),
    },

    "environment": {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "umap-learn": umap_pkg.__version__,
    },
}

with open(
    os.path.join(OUTPUT_DIR, "parameter_configuration.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(config, f, indent=4, ensure_ascii=False)


# ============================================================
# 21. 完成
# ============================================================

print("\n" + "=" * 70)
print("全部降维与敏感性测试完成！")
print("=" * 70)
print("结果保存目录:")
print(OUTPUT_DIR)