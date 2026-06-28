import os
import json
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns


def loadAllMonitoring(goldDir):
    files = sorted(glob.glob(os.path.join(goldDir, 'monitoring', '*.parquet')))
    files = [f for f in files if 'feature_psi' not in f]
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df['snapshot_date'] = pd.to_datetime(df['snapshot_date'])
    df = df.sort_values('snapshot_date')
    return df


def plotPerformanceOverTime(df, reportsDir):
    plotDf = df[df['auc_roc'].notna()].copy()
    if plotDf.empty:
        print("no performance data to plot yet")
        return

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(plotDf['snapshot_date'], plotDf['auc_roc'], marker='o', label='AUC-ROC', color='steelblue')
    ax.plot(plotDf['snapshot_date'], plotDf['gini'], marker='s', label='Gini', color='darkorange')
    ax.plot(plotDf['snapshot_date'], plotDf['ks_statistic'], marker='^', label='KS Statistic', color='green')

    ax.set_xlabel('Month')
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Over Time')
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)
    plt.tight_layout()

    outputPath = os.path.join(reportsDir, 'performance_over_time.png')
    plt.savefig(outputPath, dpi=150)
    plt.close()
    print(f"saved {outputPath}")


def plotScorePSIOverTime(df, reportsDir):
    plotDf = df[df['psi_score'].notna()].copy()
    if plotDf.empty:
        print("no PSI data to plot yet")
        return

    fig, ax = plt.subplots(figsize=(12, 5))

    colors = ['green' if v < 0.1 else 'orange' if v < 0.2 else 'red' for v in plotDf['psi_score']]
    ax.bar(plotDf['snapshot_date'], plotDf['psi_score'], color=colors, width=20)

    ax.axhline(0.1, color='orange', linestyle='--', linewidth=1, label='Moderate shift (0.1)')
    ax.axhline(0.2, color='red', linestyle='--', linewidth=1, label='Significant shift (0.2)')

    ax.set_xlabel('Month')
    ax.set_ylabel('PSI')
    ax.set_title('Score Distribution Stability (PSI) Over Time')
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=45)
    plt.tight_layout()

    outputPath = os.path.join(reportsDir, 'psi_score_over_time.png')
    plt.savefig(outputPath, dpi=150)
    plt.close()
    print(f"saved {outputPath}")


def plotFeatureDriftHeatmap(df, reportsDir):
    # unpack all per-month feature PSI JSON records into a flat list
    rows = []
    for _, row in df.iterrows():
        if row['top10_feature_psi'] is None:
            continue
        featurePsi = json.loads(row['top10_feature_psi'])
        for feat, psi in featurePsi.items():
            rows.append({'snapshot_date': row['snapshot_date'], 'feature': feat, 'psi': psi})

    if not rows:
        print("no feature PSI data to plot yet")
        return

    allDf = pd.DataFrame(rows)

    # pick global top-10 by mean PSI across all months the feature appeared
    globalMean = allDf.groupby('feature')['psi'].mean().sort_values(ascending=False)
    top10Features = globalMean.head(10).index.tolist()

    pivotDf = (
        allDf[allDf['feature'].isin(top10Features)]
        .pivot(index='feature', columns='snapshot_date', values='psi')
        .fillna(0)
        .loc[top10Features]   # order rows by global mean PSI descending
    )
    pivotDf.columns = [str(c.strftime('%Y-%m')) for c in pivotDf.columns]

    fig, ax = plt.subplots(figsize=(max(12, len(pivotDf.columns)), max(6, len(pivotDf) * 0.5)))
    sns.heatmap(
        pivotDf,
        ax=ax,
        cmap='YlOrRd',
        annot=False,
        linewidths=0.3,
        vmin=0,
        vmax=0.3,
        cbar_kws={'label': 'PSI'}
    )
    ax.set_title('Feature Drift Heatmap (PSI) - Top 10 Most Drifted Features')
    ax.set_xlabel('Month')
    ax.set_ylabel('Feature')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    outputPath = os.path.join(reportsDir, 'feature_drift_heatmap.png')
    plt.savefig(outputPath, dpi=150)
    plt.close()
    print(f"saved {outputPath}")


def runVisualisation(goldDir, reportsDir):
    os.makedirs(reportsDir, exist_ok=True)

    df = loadAllMonitoring(goldDir)
    if df.empty:
        print("no monitoring data found, skipping visualisation")
        return

    plotPerformanceOverTime(df, reportsDir)
    plotScorePSIOverTime(df, reportsDir)
    plotFeatureDriftHeatmap(df, reportsDir)

    print(f"all charts saved to {reportsDir}")
