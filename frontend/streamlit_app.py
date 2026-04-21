import hashlib

from loguru import logger
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# Константы и конфигурация
API_BASE = "http://localhost:8000/api"
TOP_N = 3
PAGE_NOT_FOUND = 404

CLASS_NAMES = [
    "gas", "low_inflow", "normal", "paraffin", "plunger_exit",
    "plunger_jam_end", "plunger_jam_nmt", "plunger_jam_vmt",
    "plunger_stick", "rod_break", "valve_late_drop",
    "valve_leak_discharge", "valve_leak_suction",
]
CLASS_DISPLAY = {
    "valve_leak_discharge": "Утечки в нагнетательном клапане",
    "valve_leak_suction": "Утечки во всасывающем клапане",
    "gas": "Влияние газа",
    "rod_break": "Возможен обрыв штанг, либо фонтанирование",
    "plunger_jam_vmt": "Высокая посадка, либо заедание плунжера в ВМТ",
    "plunger_exit": "Выход плунжера из насоса",
    "plunger_jam_end": "Заедание плунжера в конце хода",
    "low_inflow": "Недостаточный приток",
    "plunger_jam_nmt": "Низкая посадка, либо заедание плунжера в НМТ",
    "normal": "Норма",
    "paraffin": "Отложения парафина",
    "valve_late_drop": "Поздний спад нагнетательного клапана",
    "plunger_stick": "Прихват плунжера",
}

# Инициализация страницы
st.set_page_config(page_title="🛢️ Анализатор динамограмм ГШН", page_icon="📊", layout="wide")
st.title("📊 Анализатор динамограмм ГШН")
st.markdown("*Система классификации режимов работы скважин средствами машинного обучения*")

# Инициализация session_state только если ключей ещё нет
def init_session_state() -> None:
    defaults = {
        "prediction_id": None,
        "probabilities": None,
        "analysis_done": False,
        "raw_loads": None,
        "current_file_hash": None,
        "feedback_sent": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# Боковая панель
with st.sidebar:
    st.header("⚙️ Настройки")
    model = st.radio(
        "Модель для анализа",
        options=["cnn", "svm"],
        format_func=lambda x: "1D-CNN (Глубокое обучение)" if x == "cnn"
            else "SVM (Классический ML)",
        key="model_selector",
    )

# Загрузка и предпросмотр данных
uploaded = st.file_uploader(
    "📁 Загрузите CSV с нагрузками",
    type=["csv"],
    help="Один столбец/строка, числовые значения (float)",
    key="file_uploader",
)

if uploaded is not None:
    # Вычисляем хэш файла для детекта изменений
    file_hash = hashlib.md5(uploaded.getvalue()).hexdigest()  # noqa: S324

    # Сбрасываем результаты только если файл действительно новый
    if st.session_state.current_file_hash != file_hash:
        try:
            sample = pd.read_csv(uploaded, header=None)
            if sample.shape[1] != 1:
                if sample.shape[0] != 1:
                    st.error(
                        "❌ Файл должен содержать ровно один столбец или одну строку с данными.",
                    )
                    st.stop()
                else:
                    sample = sample.T

            sample.columns = ["load"]
            sample["load"] = pd.to_numeric(sample["load"], errors="coerce").dropna()

            # Обновляем состояние для НОВОГО файла
            st.session_state.raw_loads = sample["load"].to_numpy()
            st.session_state.analysis_done = False
            st.session_state.prediction_id = None
            st.session_state.probabilities = None
            st.session_state.feedback_sent = False
            st.session_state.current_file_hash = file_hash

            # Показываем график исходных данных
            fig_raw = go.Figure(go.Scatter(y=sample["load"].values, mode="lines", name="Нагрузка"))
            fig_raw.update_layout(
                title="📈 Динамограмма",
                xaxis_title="Время",
                yaxis_title="Нагрузка",
                height=600,
            )
            st.plotly_chart(fig_raw, width="stretch")
            st.caption(f"📊 Точек в файле: {len(sample)}")

        except Exception as e:  # noqa: BLE001
            st.error(f"❌ Ошибка чтения CSV: {e}")
            logger.error(f"CSV read error: {e}")
            st.stop()

    elif st.session_state.raw_loads is not None:
        sample = pd.DataFrame({"load": st.session_state.raw_loads})
        fig_raw = go.Figure(go.Scatter(y=sample["load"].values, mode="lines", name="Нагрузка"))
        fig_raw.update_layout(
            title="📈 Динамограмма",
            xaxis_title="Время",
            yaxis_title="Нагрузка",
            height=600,
        )
        st.plotly_chart(fig_raw, width="stretch")
        st.caption(f"📊 Точек в файле: {len(sample)}")

# Запуск анализа
if st.session_state.raw_loads is not None and st.button(
    "🔍 Запустить анализ",
    type="primary",
    width="stretch",
    key="analyze_button",
):
    with st.spinner("⏳ Отправка на сервер, интерполяция и инференс..."):
        try:
            files = {"file": uploaded.getvalue()}
            data = {"model": model}

            response = requests.post(f"{API_BASE}/analyze", files=files, data=data, timeout=60)
            response.raise_for_status()
            result = response.json()

            st.session_state.prediction_id = result["prediction_id"]
            st.session_state.probabilities = result["probabilities"]
            st.session_state.analysis_done = True
            st.session_state.feedback_sent = False
            logger.success(f"Analysis OK | ID: {result["prediction_id"]}")

        except requests.exceptions.ConnectionError:
            st.error("❌ Нет соединения с сервером.")
            logger.error("ConnectionError: Backend unreachable")
        except requests.exceptions.Timeout:
            st.error("⏱️ Превышено время ожидания ответа.")
            logger.warning("Request timeout")
        except Exception as e:  # noqa: BLE001
            st.error(f"❌ Ошибка запроса: {type(e).__name__}")
            logger.exception("Unexpected error during analysis")

# Отображение результатов
if (st.session_state.analysis_done and st.session_state.prediction_id
        and st.session_state.probabilities):
    st.success("✅ Анализ завершён!")

    probs = st.session_state.probabilities
    paired = list(zip(CLASS_NAMES, probs))
    sorted_preds = sorted(paired, key=lambda x: x[1], reverse=True)

    st.subheader(f"🎯 Топ-{TOP_N} предсказаний")
    for cls, prob in sorted_preds[:TOP_N]:
        display_name = CLASS_DISPLAY.get(cls, cls)
        st.markdown(f"**{display_name}** — `{prob*100:.2f}%`")
        st.progress(prob)

    with st.expander("📋 Все вероятности", expanded=False):
        st.dataframe(
            pd.DataFrame({
                "Класс": [CLASS_DISPLAY.get(c, c) for c, _ in sorted_preds],
                "Вероятность (%)": [p*100 for _, p in sorted_preds],
            }),
            hide_index=True,
            width="stretch",
        )

# Форма обратной связи
if st.session_state.prediction_id and st.session_state.analysis_done:
    st.divider()
    st.subheader("💬 Обратная связь")
    st.caption("Оцените результат, чтобы улучшить модель при дообучении.")

    with st.form("feedback_form", clear_on_submit=True):
        col1, col2 = st.columns([1, 2])
        with col1:
            rating = st.radio(
                "Оценка",
                ["like", "dislike"],
                format_func=lambda x: "👍 Верно" if x == "like" else "👎 Неверно",
                horizontal=True,
                key="feedback_radio",
            )
        with col2:
            comment = st.text_input("Комментарий (опционально)", key="feedback_comment")

        submitted = st.form_submit_button("📨 Отправить оценку", type="primary")

        if submitted:
            try:
                feedback = {
                    "prediction_id": str(st.session_state.prediction_id),
                    "like": 1 if rating == "like" else 0,
                    "comment": comment.strip() if comment else None,
                }
                fb_resp = requests.post(f"{API_BASE}/feedback", json=feedback, timeout=10)
                fb_resp.raise_for_status()

                st.success("✅ Оценка сохранена. Спасибо за помощь в обучении модели!")
                logger.info(f"Feedback sent | ID: {feedback["prediction_id"]} |\
                    like={feedback["like"]}")

                st.session_state.feedback_sent = True

            except requests.exceptions.HTTPError as e:
                if e.response.status_code == PAGE_NOT_FOUND:
                    st.warning("⚠️ Страница не найдена.")
                else:
                    st.warning(f"⚠️ Ошибка сервера: {e.response.status_code}")
                logger.warning(f"HTTP error: {e}")
            except Exception as e:  # noqa: BLE001
                logger.error(f"Feedback error: {e}")
                st.warning(f"⚠️ Не удалось отправить оценку: {type(e).__name__}")

# Футер
st.markdown("---")
st.caption("Дипломный проект • Муратов В.А. • БПИз-21-01 • 2026")
