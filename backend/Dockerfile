FROM python:3.14.3-slim

WORKDIR /

# Системные зависимости для psycopg2 и pandas
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    python3-dev \
    libpq-dev \
    # netcat-openbsd \
    && rm -rf /var/lib/apt/lists/*

COPY requirements_prod.txt .
RUN pip install --no-cache-dir -r requirements_prod.txt
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY . ./backend/

# Запуск от непривилегированного пользователя
USER nobody
EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]