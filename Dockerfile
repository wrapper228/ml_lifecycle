FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MODEL_RELEASE_DIR=/model OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY return_risk ./return_risk
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "return_risk.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
