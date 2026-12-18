import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param


REPO = Path(__file__).resolve().parents[1]

with DAG(
    dag_id="return_risk_release",
    description="Evaluate, gate and package the return risk model",
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    params={
        "work_id": Param("defense-v1", type="string", pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"),
        "target": Param("baseline", enum=["baseline", "candidate"]),
        "data_path": Param(os.getenv("RETURN_RISK_DATA") or ".local/input/orders_train.txt", type="string"),
    },
) as dag:
    previous = None
    for step in ("prepare", "evaluate", "validate", "publish"):
        task = BashOperator(
            task_id=step,
            bash_command=f'exec "$PIPELINE_PYTHON" -m return_risk.pipeline {step} --run-id "$WORK_ID" --target "$TARGET"',
            cwd=str(REPO),
            env={
                "PIPELINE_PYTHON": os.getenv("PIPELINE_PYTHON", str(REPO / ".venv/bin/python")),
                "WORK_ID": "{{ params.work_id }}",
                "TARGET": "{{ params.target }}",
                "RETURN_RISK_DATA": "{{ params.data_path }}",
            },
            append_env=True,
            do_xcom_push=False,
            skip_on_exit_code=None,
            retries=0 if step == "validate" else 1,
            retry_delay=timedelta(seconds=10),
        )
        if previous is not None:
            previous >> task
        previous = task
