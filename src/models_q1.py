"""Q1 assigned notebook: U1 unsupervised clustering (not early detection).
Uses the shared preprocessing outputs without altering them.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.base import clone
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             davies_bouldin_score, adjusted_rand_score)

FEATURES = ['Age', 'nWBV', 'MMSE', 'eTIV']
CDR_LEVELS = [0, 0.5, 1, 2]
SEED = 42  # Preserve the original U1 settings.
CDR_COLORS = ['#6495ED', '#F4A261', '#E76F51', '#9575CD']
CLUSTER_COLORS = ['#6495ED', '#F4A261', '#2A9D8F', '#9575CD']


def load_q1_data(project_root, processed_dir=None):
    """Read the common preprocessing outputs; never overwrite them."""
    folder = Path(processed_dir) if processed_dir is not None else Path(project_root) / 'data' / 'processed'
    frames = []
    for filename, age in [('clean_core.csv', 60), ('clean_core65.csv', 65)]:
        path = folder / filename
        if not path.is_file():
            raise FileNotFoundError(f'{path} not found. Run 02_preprocessing.ipynb first.')
        df = pd.read_csv(path)
        required = FEATURES + ['CDR', 'SubjectID']
        missing = set(required) - set(df.columns)
        if missing:
            raise ValueError(f'{filename}: missing columns {sorted(missing)}')
        if df[required].isna().any().any() or not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
            raise ValueError(f'{filename}: missing or invalid values; check shared preprocessing.')
        if df['SubjectID'].duplicated().any() or not df['Age'].ge(age).all():
            raise ValueError(f'{filename}: duplicate subjects or age below {age}.')
        if not df['CDR'].isin(CDR_LEVELS).all():
            raise ValueError(f'{filename}: unexpected CDR levels.')
        frames.append(df)
    return tuple(frames)


def standardize(df):
    X = df[FEATURES].copy()
    scaler = StandardScaler()
    scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURES, index=X.index)
    check = pd.DataFrame({'Mean': scaled.mean(), 'SD': scaled.std(ddof=0)})
    return X, scaled, check


def select_k(scaled):
    rows = []
    for k in range(1, 11):
        model = KMeans(n_clusters=k, random_state=SEED, n_init=20, max_iter=300)
        labels = model.fit_predict(scaled.to_numpy())
        score = silhouette_score(scaled, labels) if 2 <= len(np.unique(labels)) < len(scaled) else np.nan
        rows.append({'K': k, 'Inertia': model.inertia_, 'Silhouette': score})
    scores = pd.DataFrame(rows)
    best_k = int(scores.loc[scores['Silhouette'].idxmax(), 'K'])
    return scores, best_k


def fit_models(df, scaled, k):
    km = KMeans(n_clusters=k, init='k-means++', random_state=SEED, n_init=20, max_iter=300)
    gm = GaussianMixture(n_components=k, covariance_type='full', random_state=SEED,
                         n_init=20, max_iter=300, reg_covar=1e-6)
    return _fit(df, scaled, km, gm)


def _fit(df, scaled, km, gm):
    result = df.copy()
    result['KMeans_Cluster'] = km.fit_predict(scaled.to_numpy())
    result['GMM_Cluster'] = gm.fit_predict(scaled.to_numpy())
    return result, km, gm


def evaluate(scaled, result):
    rows = []
    for name, col in [('K-means', 'KMeans_Cluster'), ('GMM', 'GMM_Cluster')]:
        labels = result[col]
        rows.append({'Model': name, 'Silhouette Score': silhouette_score(scaled, labels),
                     'CH Index': calinski_harabasz_score(scaled, labels),
                     'DB Index': davies_bouldin_score(scaled, labels)})
    return pd.DataFrame(rows)


def cluster_summary(result, col):
    counts = result[col].value_counts().sort_index()
    return pd.DataFrame({'Count': counts, 'Percentage (%)': (counts / len(result) * 100).round(2)})


def cdr_summary(df):
    counts = df['CDR'].value_counts().sort_index()
    return pd.DataFrame({'人數': counts, '比例(%)': (counts / len(df) * 100).round(2)})


def pca_analysis(result, scaled):
    pca = PCA(n_components=2)
    coords = pca.fit_transform(scaled.to_numpy())
    result = result.copy()
    result[['PC1', 'PC2']] = coords
    components = pd.DataFrame(pca.components_.T, index=FEATURES, columns=['PC1', 'PC2'])
    return result, pca.explained_variance_ratio_, components


def profiles(result, scaled, col):
    return result.groupby(col)[FEATURES].mean(), scaled.groupby(result[col]).mean()


def cdr_by_cluster(result, col):
    counts = pd.crosstab(result[col], result['CDR']).reindex(columns=CDR_LEVELS, fill_value=0)
    return counts, counts.div(counts.sum(axis=1), axis=0) * 100


def sensitivity(df65, main_result, km, gm):
    _, scaled65, _ = standardize(df65)
    result65, _, _ = _fit(df65, scaled65, clone(km), clone(gm))
    evaluation65 = evaluate(scaled65, result65)
    common = main_result.merge(result65, on='SubjectID', suffixes=('_60', '_65'), validate='one_to_one')
    if common.empty:
        raise ValueError('No common subjects for sensitivity analysis.')
    ari = {col: adjusted_rand_score(common[col + '_60'], common[col + '_65'])
           for col in ['KMeans_Cluster', 'GMM_Cluster']}
    return result65, evaluation65, len(common), ari


def final_summary(df, df65, k, evaluation, variance, ari):
    scores = evaluation.set_index('Model')['Silhouette Score']
    return pd.DataFrame({'Item': ['Main Sample Size', 'Number of Features', 'Optimal K',
        'K-means Silhouette', 'GMM Silhouette', 'PCA Explained Variance (%)',
        'Sensitivity Sample Size', 'K-means ARI', 'GMM ARI'],
        'Result': [len(df), len(FEATURES), k, scores['K-means'], scores['GMM'],
                   variance.sum()*100, len(df65), ari['KMeans_Cluster'], ari['GMM_Cluster']]})


def plot_counts(counts, title, xlabel, colors):
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index.astype(str), counts.values, color=colors)
    ax.bar_label(bars)
    ax.set(xlabel=xlabel, ylabel='Number of Subjects', title=title, ylim=(0, counts.max()*1.2))
    fig.tight_layout()
    return fig


def plot_standardization(X, scaled):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(data=X, ax=axes[0], color='skyblue')
    axes[0].set(title='Before Standardization', ylabel='Original Values')
    sns.boxplot(data=scaled, ax=axes[1], color='lightgreen')
    axes[1].set(title='After Standardization', ylabel='Z-score')
    fig.tight_layout()
    return fig


def plot_k_selection(scores):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(scores['K'], scores['Inertia'], marker='o', color='steelblue')
    axes[0].set(title='Elbow Method', xlabel='Number of Clusters (K)', ylabel='Inertia', xticks=range(1, 11))
    valid = scores.dropna(subset=['Silhouette'])
    axes[1].plot(valid['K'], valid['Silhouette'], marker='o', color='seagreen')
    axes[1].set(title='Silhouette Score', xlabel='Number of Clusters (K)', ylabel='Silhouette Score', xticks=range(2, 11))
    for ax in axes: ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_evaluation(evaluation):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric in zip(axes, ['Silhouette Score', 'CH Index', 'DB Index']):
        bars = ax.bar(evaluation['Model'], evaluation[metric], color=['#6495ED', '#F4A261'])
        ax.bar_label(bars, fmt='%.3f')
        ax.set_title(metric)
    fig.tight_layout()
    return fig


def plot_pca(result, variance, k):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True, sharey=True)
    colors = CLUSTER_COLORS if k == 4 else sns.color_palette('husl', k)
    for ax, (col, title) in zip(axes, [('KMeans_Cluster', 'K-means Clustering'), ('GMM_Cluster', 'GMM Clustering')]):
        sns.scatterplot(data=result, x='PC1', y='PC2', hue=col, hue_order=list(range(k)),
                        palette=colors, s=65, alpha=0.8, ax=ax)
        ax.set(title=title, xlabel=f'PC1 ({variance[0]*100:.2f}%)', ylabel=f'PC2 ({variance[1]*100:.2f}%)')
        ax.legend(title='Cluster')
        ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def plot_profiles(km_z, gm_z):
    limit = max(km_z.abs().max().max(), gm_z.abs().max().max())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, data, title in [(axes[0], km_z, 'K-means Cluster Profile'), (axes[1], gm_z, 'GMM Cluster Profile')]:
        sns.heatmap(data, annot=True, fmt='.2f', cmap='RdBu_r', center=0, vmin=-limit, vmax=limit, ax=ax)
        ax.set(title=title, ylabel='Cluster', xlabel='Features')
    fig.tight_layout()
    return fig


def _cdr_plot(ax, data, title):
    data.plot(kind='bar', stacked=True, color=CDR_COLORS, width=0.7, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, labels=[f'{v:.1f}%' if v >= 8 else '' for v in container.datavalues],
                     label_type='center', fontsize=9)
    ax.set(title=title, xlabel='Cluster', ylabel='Percentage (%)', ylim=(0, 100))
    ax.tick_params(axis='x', rotation=0)
    ax.legend(title='CDR')


def plot_cdr(km_pct, gm_pct=None):
    if gm_pct is None:
        fig, ax = plt.subplots(figsize=(8, 5))
        _cdr_plot(ax, km_pct, 'K-means CDR Distribution (Age >= 65)')
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        _cdr_plot(axes[0], km_pct, 'K-means CDR Distribution')
        _cdr_plot(axes[1], gm_pct, 'GMM CDR Distribution')
    fig.tight_layout()
    return fig


def run_q1_clustering(project_root=None, *, show_results=True):
    """執行完整 U1 分群分析；使用共同前處理輸出，不修改資料或其他議題。"""
    from src.config import load_config
    from src.io_utils import resolve_path

    root, config = load_config(project_root)
    processed_dir = resolve_path(root, config["paths"]["processed_output"])
    if int(config.get("random_seed", SEED)) != SEED:
        print(f"注意：專案 random_seed={config['random_seed']}；為重現原 U1，分群仍使用 {SEED}。")

    df, df65 = load_q1_data(root, processed_dir)
    cdr = cdr_summary(df)
    X, scaled, check = standardize(df)
    scores, best_k = select_k(scaled)
    result, km, gm = fit_models(df, scaled, best_k)
    km_summary = cluster_summary(result, 'KMeans_Cluster')
    gm_summary = cluster_summary(result, 'GMM_Cluster')
    metrics = evaluate(scaled, result)
    result, variance, components = pca_analysis(result, scaled)
    km_profile, km_z = profiles(result, scaled, 'KMeans_Cluster')
    gm_profile, gm_z = profiles(result, scaled, 'GMM_Cluster')
    km_counts, km_pct = cdr_by_cluster(result, 'KMeans_Cluster')
    gm_counts, gm_pct = cdr_by_cluster(result, 'GMM_Cluster')
    result65, metrics65, n_common, ari = sensitivity(df65, result, km, gm)
    comparison = pd.concat([metrics.assign(Population='Age >= 60'),
                            metrics65.assign(Population='Age >= 65')], ignore_index=True)
    profile65 = result65.groupby('KMeans_Cluster')[FEATURES].mean()
    counts65, pct65 = cdr_by_cluster(result65, 'KMeans_Cluster')
    summary = final_summary(df, df65, best_k, metrics, variance, ari)
    if show_results:
        from IPython.display import display, Markdown

        def section(title, *tables, figure=None):
            display(Markdown('### ' + title))
            for table in tables:
                display(table.round(4))
            if figure is not None:
                display(figure)
                plt.close(figure)

        section('1. 資料讀取與品質檢查', df[FEATURES + ['CDR']].isna().sum(), df[FEATURES].describe())
        print(f'主分析人數：{len(df)}；敏感度分析人數：{len(df65)}；重複受試者：{df.SubjectID.duplicated().sum()}')
        section('2. 原始 CDR 分布', cdr, figure=plot_counts(cdr['人數'], 'CDR Distribution Before Clustering', 'CDR', CDR_COLORS))
        section('3. Z-score 標準化', check, figure=plot_standardization(X, scaled))
        section('4. 最佳 K 值評估', scores, figure=plot_k_selection(scores))
        print(f'最佳 K 值：{best_k}')
        section('5. K-means 分群', km_summary, figure=plot_counts(km_summary['Count'], 'K-means Cluster Distribution', 'Cluster', CLUSTER_COLORS))
        section('6. GMM 分群', gm_summary, figure=plot_counts(gm_summary['Count'], 'GMM Cluster Distribution', 'Cluster', CLUSTER_COLORS))
        print(f'GMM 收斂：{gm.converged_}；迭代次數：{gm.n_iter_}')
        section('7. 模型評估', metrics, figure=plot_evaluation(metrics))
        section('8. PCA 降維（僅供視覺化）', components, figure=plot_pca(result, variance, best_k))
        print(f'PCA 累計解釋變異：{variance.sum()*100:.2f}%')
        section('9. 各群特徵比較', km_profile, gm_profile, figure=plot_profiles(km_z, gm_z))
        section('10. 各群 CDR 分布（CDR 不參與模型訓練）', km_counts, km_pct, gm_counts, gm_pct, figure=plot_cdr(km_pct, gm_pct))
        section('11. 敏感度分析（Age >= 65）', comparison, profile65, pct65, figure=plot_cdr(pct65))
        print(f'共同受試者：{n_common}；K-means ARI：{ari["KMeans_Cluster"]:.4f}；GMM ARI：{ari["GMM_Cluster"]:.4f}')
        section('12. 綜合結果', summary)
    return {
        'data': result, 'data65': result65, 'best_k': best_k,
        'kmeans': km, 'gmm': gm, 'k_selection': scores, 'metrics': metrics,
        'metrics65': metrics65, 'sensitivity': comparison, 'n_common': n_common,
        'ari': ari, 'pca_variance': variance, 'pca_components': components,
        'kmeans_profile': km_profile, 'gmm_profile': gm_profile,
        'kmeans_cdr_counts': km_counts, 'gmm_cdr_counts': gm_counts,
        'kmeans_cdr_pct': km_pct, 'gmm_cdr_pct': gm_pct,
        'kmeans65_profile': profile65, 'kmeans65_cdr_pct': pct65,
        'summary': summary,
    }
