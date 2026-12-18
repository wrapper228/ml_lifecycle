# Сервис оценки риска возврата товара

Команда рекомендаций маркетплейса получает оценку вероятности возврата одной позиции заказа. Сервис можно применять как дополнительный сигнал при ранжировании. Вариант В задания, небольшая CPU-модель на scikit-learn.

## Ориентиры по качеству

| Модель | F1 класса «возврат» |
| --- | ---: |
| Логистическая регрессия | 0,723843 |
| MLP | 0,741720 |

[Ноутбук с результатами](https://github.com/wrapper228/mds_course_project/blob/c538cfee3425b7681d780f3b064b560c4e282a2c/stage3_return_model/analyze_best_return_model.ipynb) · [Значения F1](artifacts/reference_metrics.json)

```mermaid
flowchart LR
    source[orders_train.txt] --> prep[prepare]
    prep --> eval[evaluate]
    eval --> tracking[MLflow runs]
    eval --> gate[validate]
    gate -->|Пройден| release[publish]
    gate -->|Заблокирован| stop[Отчёт о причинах]
    release --> registry[Model Registry]
    release --> api[FastAPI в Docker]
    api --> logs[Журнал запросов JSONL]
```

## Окружение и данные

Команды ниже рассчитаны на Bash в Linux или WSL 2. Понадобятся Python 3.12, Git, а для контейнерного smoke-test — Docker. Для обучения и инференса выделяется один CPU-поток. MLflow и Airflow можно запускать отдельно от контейнера.

```bash
git clone https://github.com/wrapper228/ml_lifecycle.git
cd ml_lifecycle
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt -r requirements-test.txt
mkdir -p .local/input .local/mlflow .local/evidence
```

Из архива Kaggle возьмите `orders_train.txt` и разместите по пути `.local/input/orders_train.txt`. Другой путь можно указать через `RETURN_RISK_DATA` или `--data`. Формат исходника — текст с заголовком и разделителем `;`. [Источник данных Kaggle](https://www.kaggle.com/datasets/oscarm524/predicting-returns-of-discounted-articles-sales)

Поместите нужные значения из `.env.example` в окружение shell. Для запуска в Bash можно выполнить `cp .env.example .env`, отредактировать локальный файл и загрузить его через `set -a; source .env; set +a`. URL MLflow по умолчанию — `http://127.0.0.1:5000`.

## Проверки и оценка

API-тесты используют подставную модель. Два файла для проверки gate содержат условные числа, чтобы проверить успешный и заблокированный сценарии.

```bash
python -m pytest -q
python -m return_risk.pipeline gate --report tests/fixtures/gate-pass.json
python -m return_risk.pipeline gate --report tests/fixtures/gate-block.json
```

Последняя команда должна вернуть код `3` и причину блокировки. В GitHub Actions выберите **Service and quality gate → Run workflow** на основной ветке. В CI достаточно `requirements-test.txt`.

В отдельном терминале из корня проекта запустите MLflow. SQLite хранит метаданные запусков и Registry. Каталог артефактов остаётся локальным.

```bash
.venv/bin/mlflow server --host 127.0.0.1 --port 5000 \
  --backend-store-uri sqlite:///.local/mlflow/tracking.db --serve-artifacts \
  --artifacts-destination "$PWD/.local/mlflow/artifacts"
```

Запустите вручную все шаги одной командой или последовательно. Для повторного запуска используйте тот же `--run-id` и те же входы. Для изменённых данных, окружения или кода задайте новый `--run-id`.

```bash
python -m return_risk.pipeline run --run-id defense-v1 --target baseline
python -m return_risk.pipeline validate --run-id defense-v1 --target candidate
python -m return_risk.pipeline publish --run-id defense-v1 --target candidate
```

Финальную команду выполняйте после успешной валидации кандидата. Сам `publish` проверяет целостность отчёта и применяет порог повторно. При блокировке доступный baseline остаётся прежним. Первый запуск с `--target candidate` также публикует прошедший baseline перед кандидатом, чтобы сразу был доступен откат.

| Шаг | Вход | Выход в `.local/runs/<run-id>/` |
| --- | --- | --- |
| `prepare` | Исходный файл CSV, параметры выборки | `prepared.json` с обезличенными строками и версиями входов |
| `evaluate` | `prepared.json`, версия признаков и API-кейсы | Два MLflow run, модель и отчёт каждой версии, общий `evaluation.json` |
| `validate` | `evaluation.json`, целевая роль и политика выпуска | `validation-<role>.json` с порогами, статусом и хешем отчёта |
| `publish` | Успешное решение, связанный отчёт и модель | Номер версии в Registry, `releases/<role>/release.json` и `model.pkl` |

Главная метрика — F1 класса возврата, порог превращения вероятности в класс — `0.5`. Минимальный F1 для выпуска `≥ 0.70` соответствует ориентиру константного baseline. Для замены рабочей версии нужен прирост F1 не менее `0.01`. При нулевой цене, неизвестных категориях и других допустимых границах действует та же схема для обеих моделей. [Правила оценки](eval/README.md)

## DAG и сценарий защиты

Установите Airflow отдельно от приложения. В терминале из корня проекта:

```bash
python3.12 -m venv .venv-airflow
.venv-airflow/bin/python -m pip install 'apache-airflow==3.1.8' \
  'apache-airflow-providers-standard==1.12.0' \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-3.1.8/constraints-3.12.txt
export AIRFLOW_HOME="$PWD/.local/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export PIPELINE_PYTHON="$PWD/.venv/bin/python"
.venv-airflow/bin/airflow standalone
```

При запуске CLI Airflow из другого терминала задайте тот же `AIRFLOW_HOME` и `AIRFLOW__CORE__DAGS_FOLDER`. В UI на `http://localhost:8080` откройте `return_risk_release` и снимите паузу. Параметр `work_id` определяет каталог пайплайна, Airflow создаёт отдельный DAG run для каждого запуска.

```bash
.venv-airflow/bin/airflow dags trigger return_risk_release \
  --conf '{"work_id":"defense-v1","target":"baseline"}'
```

1. Сохраните граф DAG и статус выполнения. Если этот `work_id` уже проходил CLI, DAG проверит входы и переиспользует готовые артефакты. Для демонстрации чистого прохождения начните с DAG или возьмите новый `work_id` и используйте его в дальнейших командах.
2. Повторите запуск с тем же `work_id`. Проверьте сообщения `reused`, неизменные MLflow run ID и версию Registry. После сбоя в середине пайплайн может создать новый незавершённый или повторный MLflow run с тем же `pipeline_run_id` в тегах. Выпуск привязан к завершённой локальной оценке.
3. Покажите неуспешный шаг и отсутствие выпуска, передав отдельный `work_id` и несуществующий путь. `prepare` повторится один раз. Для отдельной проверки порога используйте `gate-block.json` или реальное решение по кандидату, если оно отрицательное.

```bash
.venv-airflow/bin/airflow dags trigger return_risk_release \
  --conf '{"work_id":"defense-missing","target":"candidate","data_path":".local/input/missing.txt"}'
```

Сохраните DAG run ID и логи задач. При блокировке по F1 откройте `validation-<role>.json` и разберите причины. Если baseline не прошёл, сервису потребуется прошедший проверку выпуск. Проверка порога на условных примерах по-прежнему доступна независимо от результата обучения.

## Сервис, образ и откат

Локальный запуск использует опубликованный каталог. Для демонстрации кандидата замените `baseline` на `candidate` после его выпуска.

```bash
export MODEL_RELEASE_DIR="$PWD/.local/runs/defense-v1/releases/baseline"
python -m uvicorn return_risk.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

| Маршрут | Результат |
| --- | --- |
| `GET /health` | `200 ready` с загруженной моделью, `503 unavailable` при недоступной версии |
| `GET /version` | Версия модели, номер в Registry, MLflow run ID и версия признаков. До загрузки модели возвращается `null` |
| `POST /predict` | Вероятность `return_probability`, бинарный `predicted_return`, `model_version`, `request_id` |

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/version
curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"price":29.99,"rrp":49.99,"color_code":"1000","size_code":"40","product_group":"3.0"}'
```

`price`, `color_code` и `size_code` обязательны. `rrp` и `product_group` допускают `null`. Числа должны быть конечными и лежать в диапазоне от 0 до 10 000. Коды ограничены 32 символами и набором букв, цифр и разделителей. Пустой запрос, недопустимое поле и ошибки схемы возвращают `422`, тело больше 4096 байт — `413`, недоступный inference — `503`. `X-Request-ID` связывает ответ с записью журнала. Интерактивная схема API доступна по `/docs`.

Для Docker остановите локальный процесс и выполните из корня репозитория:

```bash
set -o pipefail
IMAGE_TAG="return-risk:$(git rev-parse --short HEAD)"
RELEASE_DIR="$PWD/.local/runs/defense-v1/releases/baseline"
RELEASE_VERSION="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["model_version"])' "$RELEASE_DIR/release.json")"
docker build -t "$IMAGE_TAG" .
docker run -d --name return-risk --cpus=1 -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$RELEASE_DIR,target=/model,readonly" "$IMAGE_TAG"
python -m return_risk.diagnostics smoke --expect-version "$RELEASE_VERSION" \
  | tee .local/evidence/baseline-smoke.json
docker logs return-risk > .local/evidence/baseline-requests.log
python -m return_risk.diagnostics summarize --log .local/evidence/baseline-requests.log \
  | tee .local/evidence/baseline-monitoring.json
```

Дождитесь ответа `/health` перед smoke-test. Сценарий проверяет версию, три запроса на предсказание и отказ на пустом объекте. В архив доказательств положите полученные smoke-отчёт, журнал и сводку. Порт контейнера привязан к `127.0.0.1`.

Журнал выбранного выпуска можно привязать к его MLflow run. После smoke-test baseline:

```bash
RUN_ID="$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["run_id"])' "$RELEASE_DIR/release.json")"
MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}" \
  .venv/bin/mlflow artifacts log-artifact --run-id "$RUN_ID" \
  --local-file .local/evidence/baseline-requests.log --artifact-path serving
```

Для выпуска кандидата остановите контейнер (`docker stop return-risk && docker rm return-risk`), выполните тот же блок с `RELEASE_DIR`, указывающим на `releases/candidate`, и сохраните результаты с именами `candidate-*`. Для отката повторите блок с исходным `releases/baseline`, проверьте тот же номер версии и запишите результаты с именами `rollback-*`. Каталог версии подключается только для чтения. Загружайте только артефакты своего пайплайна из доверенного каталога, поскольку pickle выполняется при загрузке.

## Диагностика

- **Airflow видит DAG, но задачи не стартуют.** Проверьте паузу DAG, абсолютный `PIPELINE_PYTHON` и доступность MLflow из окружения планировщика.
- **Отчёт блокирует выпуск.** Сравните F1, матрицы ошибок и разбор по случаям в `evaluation.json`. Код выхода `3` означает отрицательное решение gate. Код `2` указывает на ошибку входов или состояния пайплайна.
- **Сервис выдаёт `503`.** Проверьте права на каталог, пару `release.json` и `model.pkl`, а также соответствие хеша и версии признаков. При утере локальной базы MLflow восстановите её вместе с каталогом артефактов или выполните новый `work_id`.
- **Просела эксплуатация.** Сводка группирует последние 100 запросов по версии. При p95 выше 100 мс или доле `5xx` выше 1% проверьте ошибки по `request_id`, CPU и версию и при необходимости откатитесь. Для оценки качества после выпуска сопоставьте запросы и завершённые возвраты в защищённой витрине после закрытия окна возврата. Сохраняйте этот идентификатор в витрине, а журнал сервиса оставляйте обезличенным. Если зрелый F1 ниже `0.70`, разберите ошибки и вернитесь к прошедшей версии при подтверждённой деградации.

[Паспорт проекта и перечень материалов защиты](project_passport.md)
