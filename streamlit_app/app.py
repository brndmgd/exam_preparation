"""

Назначение:
    1. Страница «О данных и модели» — показывает описание задачи,
       используемые признаки, выбранную модель и её метрики на тесте.
    2. Страница «Прогнозирование» — принимает CSV-файл с данными, прогоняет его через обученный Pipeline и позволяет
       скачать готовое заключение в формате CSV

Запуск из корня проекта:
    streamlit run streamlit_app/app.py
"""

# Стандартные библиотеки: работа с JSON и путями к файлам
import json
from pathlib import Path

# Сторонние библиотеки: загрузка модели, таблицы и веб-интерфейс
import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Базовая настройка страницы Streamlit (вызывается самой первой)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Название",   # Заголовок вкладки браузера
    page_icon="",                     # Иконка вкладки
    layout="wide",                      # Широкий режим (на всю ширину экрана)
)

# ---------------------------------------------------------------------------
# 2. Определение папки с артефактами модели
# ---------------------------------------------------------------------------
# BASE_DIR — папка, в которой лежит этот файл app.py
BASE_DIR = Path(__file__).resolve().parent

# Если модель лежит рядом с app.py (как в streamlit_app/) — берём оттуда.
# Иначе ищем в соседней папке output/module_b (на случай запуска из другого места).
MODEL_DIR = (
    BASE_DIR
    if (BASE_DIR / "best_model.joblib").exists()
    else BASE_DIR.parent / "module_b"
)


# ---------------------------------------------------------------------------
# 3. Вспомогательные функции
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    """
    Загружает модель, кодировщик меток и метаданные один раз за сессию.

    Декоратор @st.cache_resource кэширует тяжёлые объекты (модель ML),
    чтобы Streamlit не перечитывал их с диска при каждом клике пользователя.
    """
    model = joblib.load(MODEL_DIR / "best_model.joblib")        # Обученный Pipeline (препроцессор + модель)
    le = joblib.load(MODEL_DIR / "label_encoder.joblib")        # LabelEncoder (код -> название класса)
    with open(MODEL_DIR / "model_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)                                     # Название модели, признаки, метрики
    return model, le, meta


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """
    Читает загруженный пользователем CSV-файл.

    Исходный data.csv в экзамене использует разделитель '$', а data_prep.csv — ','.
    Если при обычном чтении получился 1 столбец с символом '$' в названии,
    перематываем файл в начало (seek(0)) и перечитываем с sep='$'.
    """
    df = pd.read_csv(uploaded_file)
    if df.shape[1] == 1 and "$" in str(df.columns[0]):
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, sep="$")
    return df


# ---------------------------------------------------------------------------
# 4. Загрузка модели и настройка бокового меню (навигации)
# ---------------------------------------------------------------------------
model, le, meta = load_artifacts()
feature_cols = meta["feature_columns"]  # Список входных признаков, которые ждёт модель

# Боковая панель слева для переключения между двумя страницами
st.sidebar.title("Навигация")
page = st.sidebar.radio(
    "Выберите страницу:",
    ["О данных и модели", "Прогнозирование профиля"],
)

# ---------------------------------------------------------------------------
# 5. СТРАНИЦА 1 — Приветственный экран «О данных и модели»
# ---------------------------------------------------------------------------
if page == "О данных и модели":
    # Главный заголовок и краткое описание системы
    st.title("Название системы")
    st.markdown(
        """
        Описание системы
        """
    )

    # 4 карточки с ключевыми метриками лучшей модели (в одну строку)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Модель", meta["best_model_name"])
    col2.metric("F1-weighted (test)", f"{meta['metrics_test']['f1_weighted']:.3f}")
    col3.metric("Balanced Accuracy", f"{meta['metrics_test']['balanced_accuracy']:.3f}")
    col4.metric("Macro ROC-AUC", f"{meta['metrics_test']['macro_roc_auc']:.3f}")

    # Список классов, которые умеет предсказывать модель
    st.subheader("Распознаваемые классы")
    st.write(meta["classes"])

    # Краткое объяснение логики работы пайплайна (для защиты проекта)
    st.subheader("Механизм работы выбранной модели")
    st.markdown(
        """
        Краткое описание пайплайна по пунктам
        """
    )

    # Раскрывающийся блок со списком всех входных столбцов модели
    with st.expander("Список входных признаков модели"):
        st.write(feature_cols)

# ---------------------------------------------------------------------------
# 6. СТРАНИЦА 2 — Загрузка CSV и получение прогноза
# ---------------------------------------------------------------------------
else:
    st.title("Прогнозирование")
    st.markdown(
        "Загрузите `.csv`-файл с данными (поддерживаются разделители `,` и `$`). "
        "В файле должны присутствовать..."
    )

    # Виджет загрузки файла с компьютера пользователя
    uploaded = st.file_uploader("Выберите CSV-файл", type=["csv"])

    # Дальше код выполняется только после того, как файл действительно загружен
    if uploaded is not None:
        # 6.1. Чтение файла и показ первых 10 строк для проверки
        df_in = read_uploaded_csv(uploaded)
        st.subheader("Предпросмотр загруженных данных")
        st.dataframe(df_in.head(10), use_container_width=True)

        # 6.2. Валидация: проверяем, что есть все признаки модели
        required = feature_cols
        missing_cols = [c for c in required if c not in df_in.columns]

        if missing_cols:
            # Если каких-то столбцов не хватает — показываем понятную ошибку
            st.error(f"В файле отсутствуют обязательные столбцы: {missing_cols}")
        else:
            # 6.3. Инференс (предсказание)
            # model.predict() возвращает числовые коды классов
            preds_code = model.predict(df_in[feature_cols])
            # le.inverse_transform() переводит коды обратно в названия классов
            preds_label = le.inverse_transform(preds_code)

            # 6.4. Формирование итоговой таблицы строго заданной сигнатуры: predict
            result_df = pd.DataFrame({
                "predict": preds_label,
            })

            st.success(f"Готово! Сформировано записей: {len(result_df)}")

            # 6.5. Визуализация
            st.subheader("Распределение предсказанных типов")
            st.bar_chart(result_df["predict"].value_counts())

            # 6.6. Предпросмотр готового заключения
            st.subheader("Предпросмотр заключения")
            st.dataframe(result_df.head(15), use_container_width=True)

            # 6.7. Кнопка скачивания заключения в формате CSV (в кодировке UTF-8)
            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Скачать заключение (prediction.csv)",
                data=csv_bytes,
                file_name="prediction.csv",
                mime="text/csv",
            )
