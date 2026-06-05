from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import subprocess

def ingestion():
    subprocess.run(["python", "src/data_ingestion.py"])

def preprocessing():
    subprocess.run(["python", "src/preprocessing.py"])

def training():
    subprocess.run(["python", "src/train.py"])

def evaluation():
    subprocess.run(["python", "src/evaluate.py"])

with DAG(
    dag_id="churn_ml_pipeline",
    start_date=datetime(2024,1,1),
    schedule_interval=None,
    catchup=False
) as dag:

    task1 = PythonOperator(task_id="data_ingestion", python_callable=ingestion)
    task2 = PythonOperator(task_id="preprocessing", python_callable=preprocessing)
    task3 = PythonOperator(task_id="training", python_callable=training)
    task4 = PythonOperator(task_id="evaluation", python_callable=evaluation)

    task1 >> task2 >> task3 >> task4