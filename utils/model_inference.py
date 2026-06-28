import os
import json
import joblib
import pandas as pd


def getFeatureColumns(df):
    dropCols = ['customer_id', 'snapshot_date', 'label', 'loan_id', 'label_def']
    return [c for c in df.columns if c not in dropCols]


def runInference(goldDir, modelDir, executionDate, modelDate=None):
    partitionName = executionDate.replace('-', '_') + '.parquet'

    # modelDate lets one trained model score all months; defaults to executionDate
    modelRunDir = os.path.join(modelDir, (modelDate or executionDate).replace('-', '_'))
    modelPath = os.path.join(modelRunDir, 'best_model.joblib')
    metricsPath = os.path.join(modelRunDir, 'metrics.json')

    if not os.path.exists(modelPath):
        print(f"no model found at {modelPath}, skipping inference for {executionDate}")
        return None

    model = joblib.load(modelPath)

    with open(metricsPath) as f:
        metrics = json.load(f)
    bestModelName = metrics['best_model']

    featurePath = os.path.join(goldDir, 'feature_store', partitionName)
    if not os.path.exists(featurePath):
        raise FileNotFoundError(f"feature store partition not found: {featurePath}")

    featuresDf = pd.read_parquet(featurePath)
    featureCols = getFeatureColumns(featuresDf)

    # use model's own feature order to avoid OHE column ordering mismatch across partitions
    if hasattr(model, 'feature_names_in_'):
        featureCols = list(model.feature_names_in_)

    X = featuresDf[featureCols].fillna(0)
    scores = model.predict_proba(X)[:, 1]
    predictedLabels = (scores >= 0.5).astype(int)

    modelVersion = f"{bestModelName}_{executionDate.replace('-', '_')}"

    resultDf = featuresDf[['customer_id', 'snapshot_date']].copy()
    resultDf['score'] = scores
    resultDf['predicted_label'] = predictedLabels
    resultDf['model_version'] = modelVersion

    predictionsDir = os.path.join(goldDir, 'predictions')
    os.makedirs(predictionsDir, exist_ok=True)

    outputPath = os.path.join(predictionsDir, partitionName)
    resultDf.to_parquet(outputPath, index=False)

    print(f"scored {len(resultDf)} customers, saved to {outputPath}")
    return resultDf


def runCalibratedInference(goldDir, modelDir, executionDate, modelDate=None):
    partitionName = executionDate.replace('-', '_') + '.parquet'

    modelRunDir = os.path.join(modelDir, (modelDate or executionDate).replace('-', '_'))
    modelPath = os.path.join(modelRunDir, 'best_model.joblib')
    calibratorPath = os.path.join(modelRunDir, 'calibrator.joblib')
    metricsPath = os.path.join(modelRunDir, 'metrics.json')

    if not os.path.exists(calibratorPath):
        print(f"no calibrator found at {calibratorPath}, skipping for {executionDate}")
        return None

    model = joblib.load(modelPath)
    calibrator = joblib.load(calibratorPath)

    with open(metricsPath) as f:
        metrics = json.load(f)
    bestModelName = metrics['best_model']

    featurePath = os.path.join(goldDir, 'feature_store', partitionName)
    if not os.path.exists(featurePath):
        raise FileNotFoundError(f"feature store partition not found: {featurePath}")

    featuresDf = pd.read_parquet(featurePath)
    featureCols = getFeatureColumns(featuresDf)

    if hasattr(model, 'feature_names_in_'):
        featureCols = list(model.feature_names_in_)

    X = featuresDf[featureCols].fillna(0)
    rawScores = model.predict_proba(X)[:, 1]
    calibratedScores = calibrator.predict(rawScores)

    modelVersion = f"{bestModelName}_{executionDate.replace('-', '_')}"

    resultDf = featuresDf[['customer_id', 'snapshot_date']].copy()
    resultDf['calibrated_score'] = calibratedScores
    resultDf['model_version'] = modelVersion

    outputDir = os.path.join(goldDir, 'post_processed_scores')
    os.makedirs(outputDir, exist_ok=True)

    outputPath = os.path.join(outputDir, partitionName)
    resultDf.to_parquet(outputPath, index=False)

    print(f"calibrated scores for {len(resultDf)} customers, saved to {outputPath}")
    return resultDf
