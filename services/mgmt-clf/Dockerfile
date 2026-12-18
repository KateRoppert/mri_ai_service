FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app
WORKDIR /app

# Install the CUDA wheel explicitly. The model weights arrive by volume.
COPY mgmt-clf/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir 'torch==2.5.1' --index-url https://download.pytorch.org/whl/cu121 \
    && pip install --no-cache-dir -r /tmp/requirements.txt

COPY common/ /app/common/
COPY mgmt-clf/manifest.yaml /app/manifest.yaml
COPY mgmt-clf/vendor/ /app/vendor/
COPY mgmt-clf/src/n4_threads.py /app/src/n4_threads.py
COPY mgmt-clf/src/service_server.py /app/src/service_server.py

EXPOSE 5003
CMD ["python", "src/service_server.py"]
