FROM python:3.12-slim-bookworm

WORKDIR /app
COPY services/sigma-dashboard/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Правила подсчёта общие с бэкендом: панель и свод, уходящий в СИГМУ,
# обязаны показывать одни и те же числа.
COPY backend/sigma_aggregate.py ./
COPY services/sigma-dashboard/summary.py services/sigma-dashboard/render.py \
     services/sigma-dashboard/app.py ./

# Пояс отображения совпадает с остальным стеком; без tzdata TZ молча
# откатывается на UTC (см. KNOWN_ISSUES про время в контейнерах).
RUN apt-get update && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

ENV SIGMA_DASHBOARD_DB=/data/brain_lesion.db
EXPOSE 5004

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "5004"]
