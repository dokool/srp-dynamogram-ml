FROM python:3.14.3-slim

WORKDIR /

# Создаём пользователя с домашней директорией
RUN useradd -m -u 1000 streamlit

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . ./frontend

# Меняем владельца на streamlit
RUN chown -R streamlit:streamlit /frontend

# Переключаемся на пользователя streamlit
USER streamlit
EXPOSE 8501

CMD ["streamlit", "run", "frontend/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]