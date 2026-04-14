import requests
import streamlit as st

API_URL = "http://localhost:8000/api/analyze"  # локально
# API_URL = "https://domain.com/api/analyze"  # на VPS

st.set_page_config(page_title="Анализ динамограмм", page_icon="📊")
st.title("📊 Анализатор динамограмм")
st.markdown("Загрузите данные (массив нагрузок) для анализа методом машинного обучения.")

uploaded = st.file_uploader("📁 Выберите файл", type=["csv"])

if uploaded and st.button("🔍 Проанализировать"):
    with st.spinner("⏳ Обрабатываю..."):
        try:
            response = requests.post(API_URL, files={"file": uploaded.getvalue()}, timeout=60)
            response.raise_for_status()
            result = response.json()

            st.success("✅ Анализ завершён!")
            st.metric("Статус", result["status"])
            st.metric("Уверенность", f"{result['confidence']*100:.1f}%")
            st.info(f"💡 {result['details']}")

        except requests.exceptions.ConnectionError:
            st.error("❌ Не удалось подключиться к серверу. Проверьте, запущен ли бэкенд.")
        except Exception as e:
            st.error(f"❌ Ошибка: {e}")

st.markdown("---")
st.caption("Дипломный проект • Муратов В.А. • БПИз-21-01 • 2026")
