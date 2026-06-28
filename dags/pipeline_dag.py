import os
import sys
import glob
from datetime import datetime, timezone

from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sensors.external_task import ExternalTaskSensor

sys.path.insert(0, '/app')

from utils.data_processing_bronze_table import process_bronze_table
from utils.data_processing_silver_table import process_silver_table
from utils.data_processing_gold_table import process_gold_table
from utils.model_training import runModelTraining
from utils.model_inference import runInference, runCalibratedInference
from utils.model_monitoring import runMonitoring
from utils.model_visualisation import runVisualisation

MODEL_DATE = '2024-12-01'  # the single training run date


def getSpark():
    import pyspark
    spark = pyspark.sql.SparkSession.builder \
        .appName("loan_pipeline") \
        .master("local[*]") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def runBronze(tableName, csvPath, **context):
    ds = context['ds']
    bronzeDir = "/app/datamart/bronze"
    os.makedirs(bronzeDir, exist_ok=True)
    spark = getSpark()
    process_bronze_table(tableName, csvPath, bronzeDir, ds, spark)
    spark.stop()


def runSilver(tableName, **context):
    ds = context['ds']
    bronzeDir = "/app/datamart/bronze"
    silverDir = "/app/datamart/silver"
    os.makedirs(silverDir, exist_ok=True)
    spark = getSpark()
    process_silver_table(tableName, bronzeDir, silverDir, ds, spark)
    spark.stop()


def runGold(**context):
    ds = context['ds']
    silverDir = "/app/datamart/silver"
    goldDir = "/app/datamart/gold"
    os.makedirs(goldDir, exist_ok=True)
    spark = getSpark()
    process_gold_table(silverDir, goldDir, [ds], spark)
    spark.stop()

def runTraining(**context):
    goldDir = "/app/datamart/gold"
    modelDir = "/app/model_store"
    os.makedirs(modelDir, exist_ok=True)
    runModelTraining(goldDir, modelDir, MODEL_DATE)


def runAllInference(**context):
    goldDir = "/app/datamart/gold"
    modelDir = "/app/model_store"
    featureFiles = sorted(glob.glob(os.path.join(goldDir, 'feature_store', '*.parquet')))
    for f in featureFiles:
        # filename is e.g. 2023_01_01.parquet -> date string 2023-01-01
        dateStr = os.path.basename(f).replace('.parquet', '').replace('_', '-')
        print(f"running inference for {dateStr}")
        runInference(goldDir, modelDir, dateStr, modelDate=MODEL_DATE)


def runAllCalibratedInference(**context):
    goldDir = "/app/datamart/gold"
    modelDir = "/app/model_store"
    featureFiles = sorted(glob.glob(os.path.join(goldDir, 'feature_store', '*.parquet')))
    for f in featureFiles:
        dateStr = os.path.basename(f).replace('.parquet', '').replace('_', '-')
        print(f"running calibrated inference for {dateStr}")
        runCalibratedInference(goldDir, modelDir, dateStr, modelDate=MODEL_DATE)


def runAllMonitoring(**context):
    goldDir = "/app/datamart/gold"
    predFiles = sorted(glob.glob(os.path.join(goldDir, 'predictions', '*.parquet')))
    for f in predFiles:
        dateStr = os.path.basename(f).replace('.parquet', '').replace('_', '-')
        print(f"running monitoring for {dateStr}")
        runMonitoring(goldDir, dateStr)


def runVisualisationTask(**context):
    goldDir = "/app/datamart/gold"
    reportsDir = "/app/reports"
    runVisualisation(goldDir, reportsDir)


# DAG 1: data pipeline — bronze → silver → gold for all 24 months
with DAG(
    dag_id='loan_data_pipeline',
    start_date=datetime(2023, 1, 1),
    end_date=datetime(2024, 12, 1),
    schedule_interval='@monthly',
    catchup=True,
    max_active_runs=1,
    default_args={'retries': 1}
) as data_dag:
    #specify all the operators. Note that we also specify the csv paths and they are hardcoded
    bronzeClickstream = PythonOperator(
        task_id='bronze_clickstream',
        python_callable=runBronze,
        op_kwargs={'tableName': 'clickstream', 'csvPath': '/app/data/feature_clickstream.csv'}
    )
    bronzeAttributes = PythonOperator(
        task_id='bronze_attributes',
        python_callable=runBronze,
        op_kwargs={'tableName': 'attributes', 'csvPath': '/app/data/features_attributes.csv'}
    )
    bronzeFinancials = PythonOperator(
        task_id='bronze_financials',
        python_callable=runBronze,
        op_kwargs={'tableName': 'financials', 'csvPath': '/app/data/features_financials.csv'}
    )
    bronzeLms = PythonOperator(
        task_id='bronze_lms',
        python_callable=runBronze,
        op_kwargs={'tableName': 'lms', 'csvPath': '/app/data/lms_loan_daily.csv'}
    )
    silverClickstream = PythonOperator(
        task_id='silver_clickstream',
        python_callable=runSilver,
        op_kwargs={'tableName': 'clickstream'}
    )
    silverAttributes = PythonOperator(
        task_id='silver_attributes',
        python_callable=runSilver,
        op_kwargs={'tableName': 'attributes'}
    )
    silverFinancials = PythonOperator(
        task_id='silver_financials',
        python_callable=runSilver,
        op_kwargs={'tableName': 'financials'}
    )
    silverLms = PythonOperator(
        task_id='silver_lms',
        python_callable=runSilver,
        op_kwargs={'tableName': 'lms'}
    )
    goldTables = PythonOperator(
        task_id='gold_tables',
        python_callable=runGold
    )

    # only trigger the ML pipeline on the last data partition
    isLastRun = ShortCircuitOperator(
        task_id='is_last_run',
        python_callable=lambda ds, **_: ds == '2024-12-01',
        provide_context=True,
    )

    triggerMlPipeline = TriggerDagRunOperator(
        task_id='trigger_ml_pipeline',
        trigger_dag_id='loan_ml_pipeline',
        wait_for_completion=False,
    )

    bronzeClickstream >> silverClickstream
    bronzeAttributes >> silverAttributes
    bronzeFinancials >> silverFinancials
    bronzeLms >> silverLms
    [silverClickstream, silverAttributes, silverFinancials, silverLms] >> goldTables
    goldTables >> isLastRun >> triggerMlPipeline


# DAG 2: ML pipeline: runs ONCE after all gold is complete
with DAG(
    dag_id='loan_ml_pipeline',
    start_date=datetime(2024, 12, 1),
    schedule_interval='@once',
    catchup=False,
    default_args={'retries': 1}
) as ml_dag:

    # blocks until Dec 2024 gold completes, guaranteeing all 24 months of gold exist
    waitForAllGold = ExternalTaskSensor(
        task_id='wait_for_all_gold',
        external_dag_id='loan_data_pipeline',
        external_task_id='gold_tables',
        execution_date_fn=lambda dt: datetime(2024, 12, 1, tzinfo=timezone.utc),
        mode='reschedule',
        poke_interval=60,
        timeout=86400,
    )

    trainModels = PythonOperator(
        task_id='train_models',
        python_callable=runTraining
    )

    inferenceAll = PythonOperator(
        task_id='inference_all',
        python_callable=runAllInference
    )

    calibratedInferenceAll = PythonOperator(
        task_id='calibrated_inference_all',
        python_callable=runAllCalibratedInference
    )

    monitoringAll = PythonOperator(
        task_id='monitoring_all',
        python_callable=runAllMonitoring
    )

    visualise = PythonOperator(
        task_id='visualise',
        python_callable=runVisualisationTask
    )

    waitForAllGold >> trainModels >> inferenceAll >> [monitoringAll, calibratedInferenceAll]
    monitoringAll >> visualise