
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
计算多个聚类结果之间的 ARI（Adjusted Rand Index）。

输入 Excel：
    第一列：分子名称
    其余列：不同方法得到的聚类标签

输出两套独立结果：
    1. with_noise：包含噪声点（-1）
    2. without_noise：排除噪声点（两种聚类结果共同的非噪声样本）

输出内容：
    - ARI 矩阵 CSV
    - ARI 矩阵 XLSX
    - ARI 热力图 PNG
    - 相似度重排后的 ARI 矩阵
    - 两两比较的样本数量及噪声统计
    - 各聚类结果的簇数量统计
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import adjusted_rand_score


# =========================================================
# 0. 参数配置
# =========================================================

FILE_PATH = (
    r"/data/home/fuzhongheng/LL/python/NEWTIPS/OPTICS_CLU/ARI/聚类结果.xlsx"
)

OUT_DIR = (
    r"/data/home/fuzhongheng/LL/python/NEWTIPS/OPTICS_CLU/ARI/ARI_output"
)

OUT_PREFIX = "ARI"

# 是否按照 ARI 相似度进行层次聚类重排
SORT_BY_SIM = True

# 列数不超过该值时，在热力图上标注具体数值
ANNOT_MAX_COLS = 25

# 热力图参数
CMAP = "coolwarm"
FIGSIZE_BASE = (6, 5)
CELL_SIZE = (0.55, 0.45)

# 噪声标签
NOISE_LABEL = "-1"

# 是否导出两两比较的详细样本统计
EXPORT_PAIR_STATS = True

# 中文字体
plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "Arial Unicode MS"
]
plt.rcParams["axes.unicode_minus"] = False


# =========================================================
# 1. 读取 Excel 数据
# =========================================================

def load_data(path):

    df = pd.read_excel(path)

    if df.shape[1] < 2:
        raise ValueError(
            "Excel 至少需要两列：分子名称 + 聚类结果"
        )

    mol_names = (
        df.iloc[:, 0]
        .astype(str)
        .str.strip()
    )

    cluster_df = df.iloc[:, 1:].copy()

    col_names = list(cluster_df.columns)

    # 检查列名
    if len(set(col_names)) != len(col_names):
        raise ValueError("聚类结果存在重复列名")

    # 检查分子名称
    if (mol_names == "").any():
        raise ValueError("分子名称存在空字符串")

    if mol_names.duplicated().any():
        raise ValueError("分子名称存在重复，请检查 Excel")

    # 检查缺失值
    mask = ~cluster_df.isnull().any(axis=1)

    n_drop = int((~mask).sum())

    if n_drop > 0:
        print(
            f"[INFO] 删除存在缺失聚类标签的样本：{n_drop}"
        )

    cluster_df = (
        cluster_df.loc[mask]
        .reset_index(drop=True)
    )

    mol_names = (
        mol_names.loc[mask]
        .reset_index(drop=True)
    )

    if len(cluster_df) == 0:
        raise ValueError("删除缺失值后没有可用样本")

    print("=" * 60)
    print(f"[INFO] 有效样本数：{len(cluster_df)}")
    print(f"[INFO] 聚类结果数量：{len(col_names)}")
    print("=" * 60)

    return mol_names, cluster_df, col_names


# =========================================================
# 2. 统一聚类标签格式
# =========================================================

def canonical_label(x):

    """
    统一聚类标签。

    例如：
        -1、-1.0、'-1'、'-1.0' -> '-1'
        1、1.0、'1'            -> '1'

    非数值型标签保留其字符串形式。
    """

    if pd.isna(x):
        raise ValueError("发现缺失聚类标签")

    s = str(x).strip()

    if s == "":
        raise ValueError("发现空聚类标签")

    try:
        value = float(s)

        if not np.isfinite(value):
            raise ValueError(f"非法聚类标签：{x}")

        if not value.is_integer():
            raise ValueError(
                f"聚类标签不是整数：{x}"
            )

        return str(int(value))

    except ValueError:

        # 如果是非数值型标签，则保留原始字符串
        try:
            float(s)
            raise ValueError(f"非法聚类标签：{x}")
        except ValueError as e:

            if str(e).startswith("非法聚类标签"):
                raise

            return s


def encode_labels(cluster_df, col_names):

    """
    将各列聚类标签统一编码为整数。

    同时生成噪声点识别结果。
    """

    codes = {}
    noise_masks = {}

    for col in col_names:

        labels = cluster_df[col].map(canonical_label)

        # 识别噪声点
        noise_mask = (
            labels.to_numpy() == NOISE_LABEL
        )

        # 统一编码
        encoded = pd.factorize(labels)[0]

        codes[col] = encoded.astype(np.int32)

        noise_masks[col] = noise_mask

    return codes, noise_masks


# =========================================================
# 3. 聚类结果统计
# =========================================================

def cluster_summary(
    codes,
    noise_masks,
    col_names,
    n_samples
):

    records = []

    for col in col_names:

        labels = codes[col]
        noise_mask = noise_masks[col]

        n_noise = int(noise_mask.sum())

        n_non_noise = n_samples - n_noise

        n_clusters_total = len(
            np.unique(labels)
        )

        n_clusters_without_noise = len(
            np.unique(labels[~noise_mask])
        )

        records.append({

            "Clustering_method": col,

            "Total_samples": n_samples,

            "Noise_samples": n_noise,

            "Non_noise_samples": n_non_noise,

            "Noise_ratio": n_noise / n_samples,

            "Total_clusters_including_noise":
                n_clusters_total,

            "Clusters_excluding_noise":
                n_clusters_without_noise,

        })

    return pd.DataFrame(records)


# =========================================================
# 4. 计算包含噪声点的 ARI
# =========================================================

def compute_ari_with_noise(
    codes,
    col_names
):

    n = len(col_names)

    ari = np.eye(n, dtype=float)

    for i in range(n):

        ci = codes[col_names[i]]

        for j in range(i + 1, n):

            cj = codes[col_names[j]]

            score = adjusted_rand_score(ci, cj)

            ari[i, j] = score
            ari[j, i] = score

    return pd.DataFrame(
        ari,
        index=col_names,
        columns=col_names
    )


# =========================================================
# 5. 计算排除噪声点的 ARI
# =========================================================

def compute_ari_without_noise(
    codes,
    noise_masks,
    col_names
):

    """
    对于每一对聚类结果：

    仅保留两种方法均未识别为噪声点的分子。

    然后在相同的样本集合上计算 ARI。

    不同的聚类结果对可能具有不同的有效样本数量。
    """

    n = len(col_names)

    ari = np.full((n, n), np.nan)

    pair_records = []

    for i in range(n):

        ci_all = codes[col_names[i]]

        noise_i = noise_masks[col_names[i]]

        for j in range(i, n):

            cj_all = codes[col_names[j]]

            noise_j = noise_masks[col_names[j]]

            # 两种聚类结果共同的非噪声样本
            valid_mask = ~(noise_i | noise_j)

            n_total = len(valid_mask)

            n_valid = int(valid_mask.sum())

            n_noise_union = n_total - n_valid

            valid_ratio = (
                n_valid / n_total
                if n_total > 0 else np.nan
            )

            # 提取相同样本集合上的聚类标签
            ci = ci_all[valid_mask]

            cj = cj_all[valid_mask]

            # 样本数不足时不计算
            if n_valid == 0:

                score = np.nan

            else:

                score = adjusted_rand_score(ci, cj)

            ari[i, j] = score
            ari[j, i] = score

            pair_records.append({

                "Method_1": col_names[i],

                "Method_2": col_names[j],

                "Total_samples": n_total,

                "Valid_non_noise_samples": n_valid,

                "Excluded_samples": n_noise_union,

                "Valid_sample_ratio": valid_ratio,

                "Noise_samples_method_1":
                    int(noise_i.sum()),

                "Noise_samples_method_2":
                    int(noise_j.sum()),

                "ARI": score,

            })

    ari_df = pd.DataFrame(
        ari,
        index=col_names,
        columns=col_names
    )

    pair_stats = pd.DataFrame(pair_records)

    return ari_df, pair_stats


# =========================================================
# 6. 根据 ARI 相似度进行重排
# =========================================================

def reorder_by_similarity(ari_df):

    try:

        from scipy.cluster.hierarchy import (
            linkage,
            leaves_list
        )

        from scipy.spatial.distance import squareform

        values = ari_df.to_numpy(dtype=float)

        # 对不可计算的 ARI 使用 0 作为排序距离的参考值
        values = np.nan_to_num(
            values,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        dist = 1.0 - values

        np.fill_diagonal(dist, 0.0)

        dist = (dist + dist.T) / 2.0

        dist = np.maximum(dist, 0.0)

        condensed_dist = squareform(
            dist,
            checks=False
        )

        Z = linkage(
            condensed_dist,
            method="average"
        )

        order = leaves_list(Z)

        return ari_df.iloc[order, order]

    except Exception as e:

        print(f"[WARN] 相似度重排失败：{e}")

        return ari_df


# =========================================================
# 7. 绘制 ARI 热力图
# =========================================================

def plot_heatmap(
    ari_df,
    out_png,
    title
):

    n = ari_df.shape[0]

    w = max(
        FIGSIZE_BASE[0],
        CELL_SIZE[0] * n + 2
    )

    h = max(
        FIGSIZE_BASE[1],
        CELL_SIZE[1] * n + 2
    )

    annot = n <= ANNOT_MAX_COLS

    fig, ax = plt.subplots(
        figsize=(w, h)
    )

    sns.heatmap(

        ari_df,

        annot=annot,

        fmt=".3f",

        annot_kws={"size": 7},

        cmap=CMAP,

        vmin=-1.0,

        vmax=1.0,

        center=0,

        square=True,

        linewidths=0.5,

        mask=ari_df.isna(),

        cbar_kws={
            "label": "Adjusted Rand Index",
            "shrink": 0.8
        },

        ax=ax,

    )

    ax.set_title(
        title,
        fontsize=13
    )

    ax.set_xlabel("")
    ax.set_ylabel("")

    plt.xticks(
        rotation=45,
        ha="right",
        fontsize=9
    )

    plt.yticks(
        rotation=0,
        fontsize=9
    )

    plt.tight_layout()

    plt.savefig(
        out_png,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"[OK] 热力图已保存：{out_png}")


# =========================================================
# 8. 保存每套 ARI 分析结果
# =========================================================

def save_ari_results(
    ari_df,
    out_dir,
    prefix,
    title,
    pair_stats=None
):

    out_dir = Path(out_dir)

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 原始矩阵
    csv_path = out_dir / f"{prefix}_matrix.csv"

    xlsx_path = out_dir / f"{prefix}_matrix.xlsx"

    ari_df.round(6).to_csv(
        csv_path,
        encoding="utf-8-sig"
    )

    ari_df.round(6).to_excel(
        xlsx_path
    )

    print(f"[OK] ARI CSV：{csv_path}")
    print(f"[OK] ARI XLSX：{xlsx_path}")

    # 相似度排序
    if SORT_BY_SIM:

        ari_sorted = reorder_by_similarity(ari_df)

        sorted_path = (
            out_dir / f"{prefix}_matrix_sorted.csv"
        )

        sorted_xlsx_path = (
            out_dir / f"{prefix}_matrix_sorted.xlsx"
        )

        ari_sorted.round(6).to_csv(
            sorted_path,
            encoding="utf-8-sig"
        )

        ari_sorted.round(6).to_excel(
            sorted_xlsx_path
        )

        print(f"[OK] 排序矩阵：{sorted_path}")

    else:

        ari_sorted = ari_df

    # 热力图
    plot_heatmap(
        ari_sorted,
        out_dir / f"{prefix}_heatmap.png",
        title
    )

    # 两两样本统计
    if pair_stats is not None and EXPORT_PAIR_STATS:

        stats_path = (
            out_dir / f"{prefix}_pair_statistics.csv"
        )

        stats_xlsx_path = (
            out_dir / f"{prefix}_pair_statistics.xlsx"
        )

        pair_stats.to_csv(
            stats_path,
            index=False,
            encoding="utf-8-sig"
        )

        pair_stats.to_excel(
            stats_xlsx_path,
            index=False
        )

        print(f"[OK] 两两比较统计：{stats_path}")


# =========================================================
# 9. 主程序
# =========================================================

def main():

    out_dir = Path(OUT_DIR).expanduser().resolve()

    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)
    print("开始计算不同聚类结果之间的 ARI")
    print("=" * 60)

    # ---------------------------------
    # 1. 读取数据
    # ---------------------------------

    mol_names, cluster_df, col_names = load_data(
        FILE_PATH
    )

    n_samples = len(cluster_df)

    # ---------------------------------
    # 2. 标签编码与噪声识别
    # ---------------------------------

    print("\n[INFO] 统一聚类标签并识别噪声点...")

    codes, noise_masks = encode_labels(
        cluster_df,
        col_names
    )

    # ---------------------------------
    # 3. 输出簇数量与噪声统计
    # ---------------------------------

    summary = cluster_summary(
        codes,
        noise_masks,
        col_names,
        n_samples
    )

    summary_path = (
        out_dir / f"{OUT_PREFIX}_cluster_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    summary.to_excel(
        out_dir / f"{OUT_PREFIX}_cluster_summary.xlsx",
        index=False
    )

    print("\n[INFO] 聚类统计：")

    print(
        summary.to_string(index=False)
    )

    # ---------------------------------
    # 4. 包含噪声点的 ARI
    # ---------------------------------

    print("\n" + "=" * 60)
    print("第一套：包含噪声点的 ARI")
    print("=" * 60)

    ari_with_noise = compute_ari_with_noise(
        codes,
        col_names
    )

    save_ari_results(

        ari_df=ari_with_noise,

        out_dir=out_dir / "with_noise",

        prefix="ARI_with_noise",

        title="ARI Including Noise Points"

    )

    # ---------------------------------
    # 5. 排除噪声点的 ARI
    # ---------------------------------

    print("\n" + "=" * 60)
    print("第二套：排除噪声点的 ARI")
    print("=" * 60)

    ari_without_noise, pair_stats = (
        compute_ari_without_noise(
            codes,
            noise_masks,
            col_names
        )
    )

    save_ari_results(

        ari_df=ari_without_noise,

        out_dir=out_dir / "without_noise",

        prefix="ARI_without_noise",

        title="ARI Excluding Noise Points",

        pair_stats=pair_stats

    )

    # ---------------------------------
    # 6. 输出完成信息
    # ---------------------------------

    print("\n" + "=" * 60)
    print("全部计算完成！")
    print("=" * 60)

    print(f"\n输出目录：{out_dir}")

    print("\n输出文件夹：")

    print("1. with_noise/")
    print("   包含噪声点的 ARI 矩阵及热力图")

    print("2. without_noise/")
    print("   排除共同噪声点后的 ARI 矩阵及热力图")

    print("\n3. ARI_cluster_summary.csv")
    print("   各聚类方法的簇数量和噪声统计")


if __name__ == "__main__":

    main()
