import os
import json
import glob
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

# reference period used as the baseline for all PSI calculations
REFERENCE_DATE = '2023-01-01'

def computePSI(referenceVals, currentVals, bins=10):
    # uses reference distribution to define bins, then measures how much current drifts
    breakpoints = np.percentile(referenceVals, np.linspace(0, 100, bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    refCounts = np.histogram(referenceVals, bins=breakpoints)[0]
    curCounts = np.histogram(currentVals, bins=breakpoints)[0]

    refPct = refCounts / len(referenceVals)
    curPct = curCounts / len(currentVals)

    epsilon = 1e-6
    refPct = np.where(refPct== 0, epsilon, refPct)
    curPct = np.where(curPct== 0, epsilon, curPct)

    psi = float(np.sum((curPct - refPct) * np.log(curPct / refPct)))
    return round(psi, 4)


def computeScorePSI(goldDir, executionDate):
    refPartition = REFERENCE_DATE.replace('-', '_') + '.parquet'
    refPath = os.path.join(goldDir, 'predictions', refPartition)

    curPartition = executionDate.replace('-', '_') + '.parquet'
    curPath = os.path.join(goldDir, 'predictions', curPartition)

    if not os.path.exists(refPath) or not os.path.exists(curPath):
        return None

    try:
        refScores = pd.read_parquet(refPath)['score'].values
        curScores = pd.read_parquet(curPath)['score'].values
    except Exception as e:
        print(f"could not read predictions for PSI: {e}")
        return None

    if executionDate == REFERENCE_DATE:
        return 0.0

    return computePSI(refScores, curScores)


def computeFeaturePSI(goldDir, executionDate):
    refPartition = REFERENCE_DATE.replace('-', '_') + '.parquet'
    refPath = os.path.join(goldDir, 'feature_store', refPartition)

    curPartition = executionDate.replace('-', '_') + '.parquet'
    curPath = os.path.join(goldDir, 'feature_store', curPartition)
    
    # check if path does not exist. Does not break the pipeline and fails gracefully
    if not os.path.exists(refPath) or not os.path.exists(curPath):
        return None, None

    dropCols = ['customer_id', 'snapshot_date', 'label', 'loan_id', 'label_def']
    refDf = pd.read_parquet(refPath)
    curDf = pd.read_parquet(curPath)

    numericCols = [c for c in refDf.columns if c not in dropCols and refDf[c].dtype in ['float32', 'float64', 'int32', 'int64']]

    if executionDate == REFERENCE_DATE:
        return 0.0, {}

    featurePsiDict = {}
    for col in numericCols:
        refVals = refDf[col].fillna(0).values
        curVals = curDf[col].fillna(0).values
        # skip constant columns - PSI is meaningless there
        if refVals.std() == 0:
            continue
        try:
            psi = computePSI(refVals, curVals)
            featurePsiDict[col] = psi
        except Exception:
            continue

    if not featurePsiDict:
        return None, {}

    avgPSI = round(float(np.mean(list(featurePsiDict.values()))), 4)
    # keep only top 10 most drifted features for the monitoring table
    top10 = dict(sorted(featurePsiDict.items(), key=lambda x: x[1], reverse=True)[:10])

    return avgPSI, top10


def computePerformanceMetrics(goldDir, executionDate):
    curPartition = executionDate.replace('-', '_') + '.parquet'
    predPath = os.path.join(goldDir, 'predictions', curPartition)

    # labels are observed 6 months after origination (MOB=6 definition)
    labelDate = (pd.Timestamp(executionDate) + pd.DateOffset(months=6)).strftime('%Y-%m-%d')
    labelPartition = labelDate.replace('-', '_') + '.parquet'
    labelPath = os.path.join(goldDir, 'label_store', labelPartition)

    if not os.path.exists(predPath) or not os.path.exists(labelPath):
        return None, None, None, None, None

    predDf = pd.read_parquet(predPath)[['customer_id', 'score']]
    labelDf = pd.read_parquet(labelPath)[['customer_id', 'label']]

    joined = predDf.merge(labelDf, on='customer_id', how='inner')

    if len(joined) == 0 or joined['label'].nunique() < 2:
        # can't compute AUC/KS without both classes present
        nDefaults = int(joined['label'].sum()) if len(joined) > 0 else None
        defaultRate = round(float(joined['label'].mean()), 4) if len(joined) > 0 else None
        return None, None, None, nDefaults, defaultRate

    scores = joined['score'].values
    labels = joined['label'].values

    auc = round(float(roc_auc_score(labels, scores)), 4)
    gini = round(2 * auc - 1, 4)

    scoresDefault = scores[labels == 1]
    scoresNoDefault = scores[labels == 0]
    ksStatistic, _ = stats.ks_2samp(scoresDefault, scoresNoDefault)
    ksStatistic = round(float(ksStatistic), 4)

    nDefaults = int(labels.sum())
    defaultRate = round(float(labels.mean()), 4)

    return auc, gini, ksStatistic, nDefaults, defaultRate


def runMonitoring(goldDir, executionDate):
    monitoringDir = os.path.join(goldDir, 'monitoring')
    os.makedirs(monitoringDir, exist_ok=True)

    print(f"computing performance metrics for {executionDate}...")
    auc, gini, ks, nDefaults, defaultRate = computePerformanceMetrics(goldDir, executionDate)

    print(f"computing score PSI for {executionDate}...")
    scorePSI = computeScorePSI(goldDir, executionDate)

    print(f"computing feature PSI for {executionDate}...")
    avgFeaturePSI, top10FeaturePSI = computeFeaturePSI(goldDir, executionDate)

    # flag if score or feature distribution has shifted significantly
    requiresReview = False
    if scorePSI is not None and scorePSI > 0.2:
        requiresReview = True
    if avgFeaturePSI is not None and avgFeaturePSI > 0.2:
        requiresReview = True

    # count how many predictions exist for this month
    predPartition = executionDate.replace('-', '_') + '.parquet'
    predPath = os.path.join(goldDir, 'predictions', predPartition)
    nPredictions = len(pd.read_parquet(predPath)) if os.path.exists(predPath) else None

    record = {
        'snapshot_date': executionDate,
        'auc_roc': auc,
        'gini': gini,
        'ks_statistic': ks,
        'psi_score': scorePSI,
        'avg_feature_psi': avgFeaturePSI,
        'top10_feature_psi': json.dumps(top10FeaturePSI) if top10FeaturePSI else None,
        'requires_review': requiresReview,
        'n_predictions': nPredictions,
        'n_defaults': nDefaults,
        'default_rate': defaultRate
    }

    monitoringDf = pd.DataFrame([record])
    outputPath = os.path.join(monitoringDir, predPartition)
    monitoringDf.to_parquet(outputPath, index=False)

    print(f"auc={auc}, gini={gini}, ks={ks}, psi_score={scorePSI}, avg_feature_psi={avgFeaturePSI}, requires_review={requiresReview}")
    print(f"monitoring saved to {outputPath}")
    return monitoringDf
