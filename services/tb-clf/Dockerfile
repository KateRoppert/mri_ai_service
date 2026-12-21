FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
# Веса приезжают томом. Сборка и старт ничего не скачивают.
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
ENV HF_HOME=/app/weights

WORKDIR /app

COPY tb-clf/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cpu

COPY common/ /app/common/
COPY tb-clf/manifest.yaml /app/manifest.yaml
COPY tb-clf/src/dicom_image.py /app/src/dicom_image.py
COPY tb-clf/src/service_server.py /app/src/service_server.py

ENV PYTHONPATH=/app
EXPOSE 5002

CMD ["python3", "src/service_server.py"]
