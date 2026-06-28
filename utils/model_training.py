import os
import glob
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def readGoldData(goldDir):
    # read all available feature and label partitions and join them
    featureFiles = glob.glob(os.path.join(goldDir, 'feature_store', '*.parquet'))
    labelFiles = glob.glob(os.path.join(goldDir, 'label_store', '*.parquet'))

    if not featureFiles or not labelFiles:
        raise FileNotFoundError("no gold partitions found, run bronze/silver/gold first")

    featuresDf = pd.concat([pd.read_parquet(f) for f in featureFiles], ignore_index=True)
    labelsDf = pd.concat([pd.read_parquet(f) for f in labelFiles], ignore_index=True)

    labelsDf['snapshot_date'] = pd.to_datetime(labelsDf['snapshot_date'])

    # feature snapshot_date = origination month; label snapshot_date = origination+6 months
    # join on customer_id only, use label date for temporal ordering
    labelsDf = labelsDf[['customer_id', 'snapshot_date', 'label']]
    featuresDf = featuresDf.drop(columns=['snapshot_date'], errors='ignore')

    joinedDf = featuresDf.merge(labelsDf, on='customer_id', how='inner')

    return joinedDf


def temporalSplit(df, trainRatio=0.6, valRatio=0.1, testRatio=0.1):
    # split by date: train → val (model selection) → test (unbiased estimate) → OOT (reporting only)
    sortedDates = sorted(df['snapshot_date'].unique())
    n = len(sortedDates)
    trainEnd = int(n * trainRatio)
    valEnd   = int(n * (trainRatio + valRatio))
    testEnd  = int(n * (trainRatio + valRatio + testRatio))

    if trainEnd == 0:
        empty = pd.DataFrame(columns=df.columns)
        return df, empty, empty, empty

    def _slice(lo, hi):
        if hi <= lo:
            return pd.DataFrame(columns=df.columns)
        lo_date = sortedDates[lo]
        hi_date = sortedDates[hi] if hi < n else None
        if hi_date is None:
            return df[df['snapshot_date'] >= lo_date]
        return df[(df['snapshot_date'] >= lo_date) & (df['snapshot_date'] < hi_date)]

    trainDf = df[df['snapshot_date'] < sortedDates[trainEnd]]
    valDf   = _slice(trainEnd, valEnd)
    testDf  = _slice(valEnd, testEnd)
    ootDf   = _slice(testEnd, n)

    return trainDf, valDf, testDf, ootDf


def getFeatureColumns(df):
    dropCols = ['customer_id', 'snapshot_date', 'label', 'loan_id', 'label_def']
    featureCols = [c for c in df.columns if c not in dropCols]
    return featureCols


def trainAllModels(xTrain, yTrain, xVal, yVal, xTest, yTest, xOot, yOot):
    negCount = int((yTrain == 0).sum())
    posCount = int((yTrain == 1).sum())
    spw = negCount / posCount if posCount > 0 else 1.0

    models = {
        'logistic_regression': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(C=0.1, max_iter=1000, class_weight='balanced', random_state=42))
        ]),
        'random_forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=20,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        ),
        'xgboost': XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            scale_pos_weight=spw,
            random_state=42,
            eval_metric='logloss',
            verbosity=0
        )
    }

    results = {}

    for name, model in models.items():
        model.fit(xTrain, yTrain)

        def _auc(X, y):
            return roc_auc_score(y, model.predict_proba(X)[:, 1]) if len(X) > 0 and y.nunique() > 1 else None

        trainAuc = roc_auc_score(yTrain, model.predict_proba(xTrain)[:, 1])
        valAuc   = _auc(xVal, yVal)
        testAuc  = _auc(xTest, yTest)
        ootAuc   = _auc(xOot, yOot)

        results[name] = {
            'model':     model,
            'train_auc': round(trainAuc, 4),
            'val_auc':   round(valAuc, 4)  if valAuc  is not None else None,
            'test_auc':  round(testAuc, 4) if testAuc is not None else None,
            'oot_auc':   round(ootAuc, 4)  if ootAuc  is not None else None,
            'gini':      round(2 * ootAuc - 1, 4) if ootAuc is not None else None,
        }

        print(f"{name}: train={trainAuc:.4f}, val={valAuc}, test={testAuc}, oot={ootAuc}")

    return results


def pickBestModel(results):
    # rank by test_auc, fall back to train_auc if no test set
    bestName = None
    bestScore = -1

    for name, info in results.items():
        score = info['val_auc'] if info['val_auc'] is not None else info['train_auc']
        if score > bestScore:
            bestScore = score
            bestName = name

    return bestName


def runModelTraining(goldDir, modelDir, executionDate):
    print(f"reading gold data for training run: {executionDate}")
    joinedDf = readGoldData(goldDir)

    featureCols = getFeatureColumns(joinedDf)
    trainDf, valDf, testDf, ootDf = temporalSplit(joinedDf, trainRatio=0.6, valRatio=0.1, testRatio=0.1)

    def _X(df): return df[featureCols].fillna(0) if len(df) > 0 else pd.DataFrame()
    def _y(df): return df['label'] if len(df) > 0 else pd.Series(dtype=int)

    xTrain, yTrain = _X(trainDf), _y(trainDf)
    xVal,   yVal   = _X(valDf),   _y(valDf)
    xTest,  yTest  = _X(testDf),  _y(testDf)
    xOot,   yOot   = _X(ootDf),   _y(ootDf)

    print(f"train: {len(xTrain)}, val: {len(xVal)}, test: {len(xTest)}, oot: {len(xOot)}")
    print(f"default rate in train: {yTrain.mean():.3f}")

    results = trainAllModels(xTrain, yTrain, xVal, yVal, xTest, yTest, xOot, yOot)

    bestName = pickBestModel(results)
    print(f"best model: {bestName} (val={results[bestName]['val_auc']}, test={results[bestName]['test_auc']}, oot={results[bestName]['oot_auc']})")

    # save to model_store/<execution_date>/
    runDir = os.path.join(modelDir, executionDate.replace('-', '_'))
    os.makedirs(runDir, exist_ok=True)

    bestModelPath = os.path.join(runDir, 'best_model.joblib')
    joblib.dump(results[bestName]['model'], bestModelPath)

    rawValScores = results[bestName]['model'].predict_proba(xVal)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(rawValScores, yVal)
    calibratorPath = os.path.join(runDir, 'calibrator.joblib')
    joblib.dump(calibrator, calibratorPath)
    print(f"saved calibrator to {calibratorPath}")

    metrics = {
        name: {k: v for k, v in info.items() if k != 'model'}
        for name, info in results.items()
    }
    metrics['best_model'] = bestName

    metricsPath = os.path.join(runDir, 'metrics.json')
    with open(metricsPath, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"saved best model to {bestModelPath}")
    print(f"saved metrics to {metricsPath}")

    return results, bestName
