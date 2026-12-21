FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app
WORKDIR /app

# Install the CUDA wheel explicitly. The model weights arrive by volume.
# The PyTorch index hands some nvidia-* wheels off to pypi.nvidia.com, where a
# multi-hundred-megabyte download outlives pip's 15 s default read timeout and
# aborts the whole build. The flags only affect download resilience: versions
# stay pinned, so the numerical result is untouched.
COPY mgmt-clf/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 120 \
        'torch==2.5.1' --index-url https://download.pytorch.org/whl/cu121 \
    && pip install --no-cache-dir --retries 10 --timeout 120 -r /tmp/requirements.txt

COPY common/ /app/common/
COPY mgmt-clf/manifest.yaml /app/manifest.yaml
COPY mgmt-clf/vendor/ /app/vendor/
COPY mgmt-clf/src/n4_threads.py /app/src/n4_threads.py
COPY mgmt-clf/src/service_server.py /app/src/service_server.py

EXPOSE 5003
CMD ["python", "src/service_server.py"]
