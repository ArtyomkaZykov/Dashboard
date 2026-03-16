import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import warnings
import os
from datetime import datetime

warnings.filterwarnings('ignore')

# ========== НЕЙРОСЕТЬ (LSTM) ==========
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow as tf

# Настройка для воспроизводимости
tf.random.set_seed(42)
np.random.seed(42)

# ========== НАСТРОЙКА СТРАНИЦЫ ==========
st.set_page_config(
    page_title="ИИ и рынок труда | Прогноз до 2030",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========== ЗАГОЛОВОК ==========
st.title("🤖 Влияние искусственного интеллекта на рынок труда")
st.markdown("#### Прогноз до 2030 года: какие профессии вымрут, а какие останутся")

# ========== КОНСТАНТЫ ==========
AVG_RUSSIAN_SALARY = 70000  # Средняя зарплата по России для нормализации
DATA_DIR = "data"  # Папка для сохранения CSV-файлов
CURRENT_YEAR = datetime.now().year  # Текущий год (2026, 2027, ...)
FORECAST_END_YEAR = CURRENT_YEAR + 5  # Прогноз на 5 лет вперёд

# Создаём папку для данных, если её нет
os.makedirs(DATA_DIR, exist_ok=True)


# ========== ФУНКЦИЯ ДЛЯ ПОЛУЧЕНИЯ ИМЕНИ ФАЙЛА С ТЕКУЩЕЙ ДАТОЙ ==========
def get_daily_data_path():
    """Возвращает путь к файлу с данными за сегодняшнюю дату."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    return os.path.join(DATA_DIR, f"professions_data_{today_str}.csv")


# ========== ЗАГРУЗКА ДАННЫХ С ПАРСИНГОМ И СОХРАНЕНИЕМ В CSV ==========
@st.cache_data(ttl=3600)  # Обновляем каждый час, но внутри уже проверка файла
def load_real_data_with_regions():
    """
    Загружает реальные данные с парсингом hh.ru.
    Если сегодня уже был сохранён CSV, читает его.
    Иначе парсит, сохраняет в новый CSV и возвращает DataFrame.
    """
    daily_file = get_daily_data_path()

    # Если файл за сегодня уже существует — загружаем из него
    if os.path.exists(daily_file):
        st.sidebar.info(f"📁 Загружены данные за {datetime.now().strftime('%d.%m.%Y')} из локального файла")
        return pd.read_csv(daily_file)

    # Иначе выполняем парсинг
    from data_loader import (
        parse_hh_salaries,
        get_expert_data,
        get_regional_data,
        get_backup_salaries
    )

    # 1. Получаем список профессий из экспертных данных
    expert_df = get_expert_data()
    professions_list = expert_df['profession'].tolist()

    # 2. Парсим реальные зарплаты с hh.ru
    try:
        with st.spinner("🔄 Парсим актуальные зарплаты с hh.ru (30-60 секунд)..."):
            salary_df = parse_hh_salaries(professions_list)
        st.sidebar.success("✅ Данные hh.ru обновлены")
    except Exception as e:
        st.sidebar.error(f"❌ Ошибка парсинга hh.ru: {e}")
        st.sidebar.warning("🔄 Использую резервные данные")
        salary_df = get_backup_salaries()

    # 3. Объединяем с экспертными данными
    merged_df = expert_df.merge(salary_df, on='profession', how='left')

    # Проверка на пустые данные
    if merged_df.empty:
        st.error("❌ Не удалось загрузить данные. Проверьте подключение к интернету.")
        st.stop()

    # 4. Региональные данные
    regions = get_regional_data()

    # 5. Генерируем исторические данные с использованием CURRENT_YEAR
    data = []
    np.random.seed(42)

    for _, row in merged_df.iterrows():
        prof = row['profession']
        category = row['category']
        ai_impact = row['ai_impact']
        trend = row['trend']
        verdict = row['verdict']
        base_salary = row.get('salary_mean', AVG_RUSSIAN_SALARY)

        for year in range(2015, CURRENT_YEAR + 1):
            # Расчет по годам с учётом CURRENT_YEAR как базового
            if trend == 'growing':
                salary_year = base_salary / (1 + 0.08 * (CURRENT_YEAR - year))
                demand_year = 1000 * (1 - 0.02 * (CURRENT_YEAR - year))
            elif trend == 'declining':
                salary_year = base_salary * (1 + 0.05 * (CURRENT_YEAR - year))
                demand_year = 1000 * (1 + 0.10 * (CURRENT_YEAR - year))
            else:  # stable
                salary_year = base_salary * (1 + 0.03 * (CURRENT_YEAR - year))
                demand_year = 1000 * (1 + 0.01 * (CURRENT_YEAR - year))

            # Уровень автоматизации растёт с годами
            automation = ai_impact * (0.5 + 0.04 * (year - 2015))
            automation = min(automation, 0.95)

            # По всем регионам
            for region, reg_data in regions.items():
                region_factor = reg_data['salary'] / AVG_RUSSIAN_SALARY
                auto_factor = reg_data.get('auto_factor', 0.9)
                demand_factor = 1.5 if region in ['Москва', 'Санкт-Петербург'] else 1.0

                data.append({
                    'profession': prof,
                    'category': category,
                    'region': region,
                    'latitude': reg_data['lat'],
                    'longitude': reg_data['lon'],
                    'year': year,
                    'salary': round(salary_year * region_factor),
                    'demand': round(max(demand_year * demand_factor, 10)),
                    'automation_level': round(min(automation * auto_factor, 0.95), 3),
                    'verdict': verdict,
                    'trend': trend
                })

    df = pd.DataFrame(data)

    # Сохраняем в CSV с сегодняшней датой
    df.to_csv(daily_file, index=False)
    st.sidebar.success(f"💾 Данные сохранены в файл {os.path.basename(daily_file)}")

    return df


# Загружаем данные (теперь с дисковым кэшированием по дате)
df = load_real_data_with_regions()


# ========== ФУНКЦИЯ ДЛЯ LSTM-ПРОГНОЗА ==========
@st.cache_resource
def create_lstm_model():
    """Создает и компилирует модель LSTM"""
    model = Sequential([
        LSTM(50, activation='relu', return_sequences=True, input_shape=(3, 1)),
        Dropout(0.2),
        LSTM(50, activation='relu'),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def prepare_lstm_data(series, n_steps=3):
    """Подготавливает данные для LSTM"""
    X, y = [], []
    for i in range(len(series) - n_steps):
        X.append(series[i:i + n_steps])
        y.append(series[i + n_steps])
    return np.array(X), np.array(y)


def forecast_lstm(series, n_steps=3, n_forecast=5):
    """Прогнозирует с помощью LSTM"""
    if len(series) < n_steps + 2:
        # Если данных мало, возвращаем последнее значение для всех прогнозных лет
        return np.full(n_forecast, series[-1])

    # Нормализация данных
    scaler = MinMaxScaler()
    series_scaled = scaler.fit_transform(series.reshape(-1, 1)).flatten()

    # Подготовка данных
    X, y = prepare_lstm_data(series_scaled, n_steps)

    if len(X) < 2:
        return np.full(n_forecast, series[-1])

    # Изменение формы для LSTM (samples, timesteps, features)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    # Создание и обучение модели
    model = create_lstm_model()
    early_stop = EarlyStopping(monitor='loss', patience=5, verbose=0)
    model.fit(X, y, epochs=100, batch_size=4, verbose=0, callbacks=[early_stop])

    # Прогнозирование
    forecasts = []
    last_sequence = series_scaled[-n_steps:].reshape((1, n_steps, 1))

    for _ in range(n_forecast):
        next_pred = model.predict(last_sequence, verbose=0)[0, 0]
        forecasts.append(next_pred)
        # Обновляем последовательность
        last_sequence = np.roll(last_sequence, -1, axis=1)
        last_sequence[0, -1, 0] = next_pred

    # Обратное масштабирование
    forecasts = scaler.inverse_transform(np.array(forecasts).reshape(-1, 1)).flatten()

    return forecasts


# ========== БОКОВАЯ ПАНЕЛЬ (ФИЛЬТРЫ) ==========
st.sidebar.header("🔍 Фильтры")

# Фильтр по категориям
categories = ['Все'] + sorted(df['category'].unique().tolist())
selected_category = st.sidebar.selectbox(
    "Категория профессий:",
    categories
)

# Фильтр по профессиям
if selected_category == 'Все':
    available_professions = sorted(df['profession'].unique())
else:
    available_professions = sorted(df[df['category'] == selected_category]['profession'].unique())

selected_professions = st.sidebar.multiselect(
    "Профессии:",
    available_professions,
    default=available_professions[:5] if len(available_professions) > 5 else available_professions
)

# Фильтр по регионам
regions = ['Все'] + sorted(df['region'].unique().tolist())
selected_region = st.sidebar.selectbox(
    "Регион:",
    regions
)

# Фильтр по годам
min_year = int(df['year'].min())
max_year = int(df['year'].max())
selected_years = st.sidebar.slider(
    "Диапазон лет:",
    min_year, max_year,
    (min_year, max_year)
)

# Выбор модели прогноза (теперь только линейная и LSTM)
st.sidebar.markdown("---")
st.sidebar.subheader("🤖 Модель прогнозирования")
forecast_model = st.sidebar.radio(
    "Выберите модель:",
    ["Линейная регрессия", "LSTM (нейросеть)"]
)

# ========== ФИЛЬТРАЦИЯ ДАННЫХ ==========
filtered_df = df[
    (df['profession'].isin(selected_professions)) &
    (df['year'].between(selected_years[0], selected_years[1]))
    ]

if selected_category != 'Все':
    filtered_df = filtered_df[filtered_df['category'] == selected_category]

if selected_region != 'Все':
    filtered_df = filtered_df[filtered_df['region'] == selected_region]

# ========== КЛЮЧЕВЫЕ МЕТРИКИ ==========
st.header("📊 Ключевые показатели")

# Метрики в четыре колонки
col1, col2, col3, col4 = st.columns(4)

latest_data = filtered_df[filtered_df['year'] == filtered_df['year'].max()]

with col1:
    avg_automation = latest_data['automation_level'].mean() if not latest_data.empty else 0
    st.metric(
        "Средний уровень автоматизации",
        f"{avg_automation:.1%}"
    )

with col2:
    avg_salary = latest_data['salary'].mean() if not latest_data.empty else 0
    st.metric(
        "Средняя зарплата",
        f"{avg_salary:,.0f} ₽".replace(',', ' ')
    )

with col3:
    high_risk = len(
        latest_data[latest_data['automation_level'] > 0.7]['profession'].unique()) if not latest_data.empty else 0
    st.metric(
        "Профессий под угрозой (>70%)",
        high_risk
    )

with col4:
    st.metric(
        f"Навыков трансформируется к {CURRENT_YEAR+5}",
        "41%"
    )

# ========== КАРТА ПРОФЕССИЙ ==========
st.header("🗺️ Географическое распределение профессий")

# Данные для карты (последний год)
map_data = filtered_df[filtered_df['year'] == filtered_df['year'].max()].copy()

if not map_data.empty:
    fig_map = px.scatter_mapbox(
        map_data,
        lat='latitude',
        lon='longitude',
        size='demand',
        color='automation_level',
        hover_name='profession',
        hover_data={
            'region': True,
            'salary': ':.0f',
            'automation_level': ':.1%',
            'demand': True,
            'latitude': False,
            'longitude': False
        },
        color_continuous_scale='RdYlGn_r',
        size_max=50,
        zoom=2,
        title=f"Распределение профессий по регионам (данные за {map_data['year'].iloc[0]} год)",
        labels={
            'automation_level': 'Уровень автоматизации',
            'salary': 'Зарплата (₽)',
            'demand': 'Спрос'
        }
    )

    fig_map.update_layout(
        mapbox_style="carto-positron",
        mapbox_center={"lat": 60, "lon": 90},
        margin={"r": 0, "t": 40, "l": 0, "b": 0}
    )

    st.plotly_chart(fig_map, use_container_width=True)

    # Информация о разрыве зарплат
    st.info("💰 **Разрыв между регионами:** от 223 тыс. ₽ на Чукотке до 39,6 тыс. ₽ в Ингушетии")
else:
    st.warning("Нет данных для отображения на карте")

# ========== ДИНАМИЧЕСКАЯ КЛАССИФИКАЦИЯ ПО ОТНОШЕНИЮ К ИИ ==========
st.header("🏷️ Классификация профессий по отношению к ИИ")

# Используем последние данные для группировки по вердикту
last_year_data = df[df['year'] == df['year'].max()]
verdict_groups = last_year_data.groupby('verdict')['profession'].unique().to_dict()

# Создаём три колонки
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🔴 Под угрозой замены")
    # Из датасета берём профессии с вердиктом 'вымрет' или 'под угрозой'
    risky_professions = []
    for v in ['вымрет', 'под угрозой']:
        if v in verdict_groups:
            risky_professions.extend(verdict_groups[v])
    risky_professions = list(set(risky_professions))
    st.markdown(", ".join(risky_professions) if risky_professions else "Нет данных")
    st.markdown("Дарио Амодеи (Anthropic): до **50% офисных профессий** будут заменены")

with col2:
    st.markdown("### 🟢 Вне опасности")
    safe_professions = []
    for v in ['останется']:
        if v in verdict_groups:
            safe_professions.extend(verdict_groups[v])
    safe_professions = list(set(safe_professions))
    st.markdown(", ".join(safe_professions) if safe_professions else "Нет данных")
    st.markdown("Ян ЛеКун: LLM **не взаимодействуют с реальностью**")

with col3:
    st.markdown("### 🟡 ИИ — помощник")
    transforming_professions = []
    for v in ['трансформируется']:
        if v in verdict_groups:
            transforming_professions.extend(verdict_groups[v])
    transforming_professions = list(set(transforming_professions))
    st.markdown(", ".join(transforming_professions) if transforming_professions else "Нет данных")
    st.markdown("Парадокс: **30% времени** уходит на исправление ошибок ИИ")

# ========== АНАЛИЗ ПО РЕГИОНАМ (исправлено на последний год) ==========
st.header("📈 Региональный анализ")

# Используем данные последнего года
last_hist_year = filtered_df['year'].max()
last_hist_data_reg = filtered_df[filtered_df['year'] == last_hist_year]

col1, col2 = st.columns(2)

with col1:
    # Топ-5 регионов по уровню автоматизации (последний год)
    region_auto = last_hist_data_reg.groupby('region')['automation_level'].mean().sort_values(ascending=False).head()
    if not region_auto.empty:
        fig_region_auto = px.bar(
            x=region_auto.values,
            y=region_auto.index,
            orientation='h',
            title=f"Регионы с наибольшим уровнем автоматизации ({last_hist_year})",
            labels={'x': 'Уровень автоматизации', 'y': ''},
            text_auto='.1%',
            color_discrete_sequence=['#ff6b6b']
        )
        st.plotly_chart(fig_region_auto, use_container_width=True)

with col2:
    # Топ-5 регионов по зарплатам (последний год)
    region_salary = last_hist_data_reg.groupby('region')['salary'].mean().sort_values(ascending=False).head()
    if not region_salary.empty:
        fig_region_salary = px.bar(
            x=region_salary.values,
            y=region_salary.index,
            orientation='h',
            title=f"Регионы с наибольшими зарплатами ({last_hist_year})",
            labels={'x': 'Средняя зарплата (₽)', 'y': ''},
            text_auto='.0f',
            color_discrete_sequence=['#51cf66']
        )
        st.plotly_chart(fig_region_salary, use_container_width=True)

# ========== ПРОФЕССИИ ПОД УГРОЗОЙ VS БЕЗОПАСНЫЕ ==========
st.header("📈 Сравнение профессий")

# Данные за последний год (усредняем по регионам)
latest_all = df[df['year'] == df['year'].max()].groupby('profession').agg({
    'automation_level': 'mean',
    'salary': 'mean',
    'category': 'first',
    'verdict': 'first'
}).reset_index()

top_risky = latest_all.nlargest(10, 'automation_level')[['profession', 'automation_level', 'category']]
top_safe = latest_all.nsmallest(10, 'automation_level')[['profession', 'automation_level', 'category']]

col1, col2 = st.columns(2)

with col1:
    if not top_risky.empty:
        fig_risky = px.bar(
            top_risky,
            x='automation_level',
            y='profession',
            orientation='h',
            title="🔴 Топ-10 профессий под угрозой",
            labels={'automation_level': 'Уровень автоматизации', 'profession': ''},
            text_auto='.0%',
            color='category',
            color_discrete_sequence=['#ff6b6b', '#ff922b', '#fcc419']
        )
        st.plotly_chart(fig_risky, use_container_width=True)

with col2:
    if not top_safe.empty:
        fig_safe = px.bar(
            top_safe,
            x='automation_level',
            y='profession',
            orientation='h',
            title="🟢 Топ-10 безопасных профессий",
            labels={'automation_level': 'Уровень автоматизации', 'profession': ''},
            text_auto='.0%',
            color='category',
            color_discrete_sequence=['#51cf66', '#20c997', '#339af0']
        )
        st.plotly_chart(fig_safe, use_container_width=True)

# ========== ПРОГНОЗ ДЛЯ IT-ПРОФЕССИЙ (без полиномиальной регрессии) ==========
st.header("🔮 Прогноз до 2030 года для IT-профессий")

it_professions = df[df['category'] == 'it']['profession'].unique()
default_it = [p for p in ['Senior-разработчик', 'ML-инженер', 'Golang-разработчик']
              if p in it_professions]

selected_it = st.multiselect(
    "Выберите IT-профессии для прогноза:",
    sorted(it_professions),
    default=default_it if default_it else list(it_professions[:3])
)

if len(selected_it) > 0:
    # Выбор модели для прогноза IT (теперь только линейная и LSTM)
    it_forecast_model = st.radio(
        "Модель для прогноза IT-профессий:",
        ["Линейная регрессия", "LSTM (нейросеть)"],
        horizontal=True
    )

    forecast_data = []

    for prof in selected_it:
        prof_data = df[df['profession'] == prof].groupby('year').agg({
            'salary': 'mean',
            'automation_level': 'mean'
        }).reset_index().sort_values('year')

        if len(prof_data) >= 3:
            y_salary = prof_data['salary'].values
            y_automation = prof_data['automation_level'].values

            if it_forecast_model == "Линейная регрессия":
                X = prof_data['year'].values.reshape(-1, 1)
                lr_salary = LinearRegression()
                lr_salary.fit(X, y_salary)
                pred_salary = lr_salary.predict(np.array(range(CURRENT_YEAR + 1, CURRENT_YEAR + 6)).reshape(-1, 1))

                lr_automation = LinearRegression()
                lr_automation.fit(X, y_automation)
                pred_automation = lr_automation.predict(np.array(range(CURRENT_YEAR + 1, CURRENT_YEAR + 6)).reshape(-1, 1))

            else:  # LSTM
                pred_salary = forecast_lstm(y_salary, n_steps=3, n_forecast=5)
                pred_automation = forecast_lstm(y_automation, n_steps=3, n_forecast=5)

            future_years = np.array(range(CURRENT_YEAR + 1, CURRENT_YEAR + 6))

            # Исторические данные
            for j, year in enumerate(prof_data['year']):
                forecast_data.append({
                    'profession': prof,
                    'year': year,
                    'salary': prof_data['salary'].iloc[j],
                    'automation': prof_data['automation_level'].iloc[j],
                    'type': 'Факт'
                })

            # Прогноз
            for j, year in enumerate(future_years):
                forecast_data.append({
                    'profession': prof,
                    'year': year,
                    'salary': pred_salary[j],
                    'automation': pred_automation[j],
                    'type': 'Прогноз'
                })

    if forecast_data:
        forecast_df = pd.DataFrame(forecast_data)

        col1, col2 = st.columns(2)

        with col1:
            fig_salary = px.line(
                forecast_df,
                x='year',
                y='salary',
                color='profession',
                line_dash='type',
                title=f"Прогноз зарплат IT-специалистов ({it_forecast_model})",
                labels={'year': 'Год', 'salary': 'Зарплата (₽)', 'profession': 'Профессия'},
                markers=True
            )
            st.plotly_chart(fig_salary, use_container_width=True)

        with col2:
            fig_automation = px.line(
                forecast_df,
                x='year',
                y='automation',
                color='profession',
                line_dash='type',
                title=f"Прогноз уровня автоматизации ({it_forecast_model})",
                labels={'year': 'Год', 'automation': 'Уровень автоматизации', 'profession': 'Профессия'},
                markers=True
            )
            st.plotly_chart(fig_automation, use_container_width=True)

        # ========== ДИНАМИЧЕСКИЙ ИТОГОВЫЙ ПРОГНОЗ ==========
        if not forecast_df.empty:
            last_forecast_year = forecast_df['year'].max()
            st.subheader(f"📋 Прогноз на {last_forecast_year} год")

            forecast_last = forecast_df[forecast_df['year'] == last_forecast_year].copy()

            # Добавляем вердикты из исходных данных
            verdict_map = df[['profession', 'verdict']].drop_duplicates().set_index('profession')['verdict'].to_dict()
            forecast_last['verdict'] = forecast_last['profession'].map(verdict_map)

            # Для профессий, которых нет в verdict_map (на всякий случай)
            default_verdicts = {
                'Junior-разработчик': '🔴 Под угрозой',
                'Middle-разработчик': '🟡 Трансформируется',
                'Senior-разработчик': '🟢 Останется',
                'ML-инженер': '🟢 Останется',
                'Data Scientist': '🟢 Останется',
                'Специалист по кибербезопасности': '🟢 Останется',
                'DevOps-инженер': '🟢 Останется',
                'Product-менеджер': '🟢 Останется',
                'Golang-разработчик': '🟢 Останется'
            }

            forecast_last['verdict'] = forecast_last.apply(
                lambda row: default_verdicts.get(row['profession'], row['verdict'])
                if pd.isna(row['verdict']) else row['verdict'],
                axis=1
            )

            # Сортируем по зарплате
            forecast_last = forecast_last.sort_values('salary', ascending=False)

            for _, row in forecast_last.iterrows():
                st.markdown(
                    f"**{row['profession']}**: {row['verdict']} — зарплата {row['salary']:,.0f} ₽, автоматизация {row['automation']:.1%}"
                )

# ========== ТОП ЗАРПЛАТ ==========
st.header(f"💰 Самые высокооплачиваемые профессии {CURRENT_YEAR}")

# Берем реальные данные из df за последний год
latest_salaries = df[df['year'] == df['year'].max()].groupby('profession')['salary'].mean().reset_index()
top_salaries = latest_salaries.nlargest(8, 'salary')

# Добавляем категории
categories_map = df[['profession', 'category']].drop_duplicates().set_index('profession')['category'].to_dict()
top_salaries['category'] = top_salaries['profession'].map(categories_map)

fig_salary = px.bar(
    top_salaries,
    x='salary',
    y='profession',
    color='category',
    orientation='h',
    title=f"Топ высокооплачиваемых профессий {CURRENT_YEAR} (данные hh.ru)",
    labels={'salary': 'Зарплата (₽)', 'profession': ''},
    text_auto='.0f'
)
st.plotly_chart(fig_salary, use_container_width=True)

# ========== ИНТЕРЕСНЫЕ ВЫВОДЫ НА ОСНОВЕ ДАННЫХ ==========
st.header("🔍 Интересные выводы из данных")

if not filtered_df.empty:
    # Данные за последний исторический год
    last_hist_year = filtered_df['year'].max()
    last_hist_data = filtered_df[filtered_df['year'] == last_hist_year]

    # Средние значения по профессиям (усредняем по регионам)
    prof_avg = last_hist_data.groupby('profession').agg({
        'salary': 'mean',
        'automation_level': 'mean',
        'category': 'first'
    }).reset_index()

    col1, col2 = st.columns(2)

    with col1:
        # Профессия с самой высокой средней зарплатой
        if not prof_avg.empty:
            top_salary_prof = prof_avg.loc[prof_avg['salary'].idxmax()]
            st.metric(
                "💰 Самая высокая средняя зарплата",
                f"{top_salary_prof['profession']} — {top_salary_prof['salary']:,.0f} ₽",
                help=f"Категория: {top_salary_prof['category']}"
            )

            # Профессия с самой низкой средней зарплатой
            bottom_salary_prof = prof_avg.loc[prof_avg['salary'].idxmin()]
            st.metric(
                "📉 Самая низкая средняя зарплата",
                f"{bottom_salary_prof['profession']} — {bottom_salary_prof['salary']:,.0f} ₽",
                help=f"Категория: {bottom_salary_prof['category']}"
            )

    with col2:
        # Профессия с максимальной средней автоматизацией
        if not prof_avg.empty:
            max_auto_prof = prof_avg.loc[prof_avg['automation_level'].idxmax()]
            st.metric(
                "🤖 Максимальная средняя автоматизация",
                f"{max_auto_prof['profession']} — {max_auto_prof['automation_level']:.1%}",
                help=f"Категория: {max_auto_prof['category']}"
            )

            # Профессия с минимальной средней автоматизацией
            min_auto_prof = prof_avg.loc[prof_avg['automation_level'].idxmin()]
            st.metric(
                "🛠️ Минимальная средняя автоматизация",
                f"{min_auto_prof['profession']} — {min_auto_prof['automation_level']:.1%}",
                help=f"Категория: {min_auto_prof['category']}"
            )

    # Регион с самой высокой средней зарплатой (среднее по профессиям в регионе)
    region_salary = last_hist_data.groupby('region')['salary'].mean().sort_values(ascending=False)
    if not region_salary.empty:
        top_region = region_salary.index[0]
        st.metric(
            "🏙️ Регион-лидер по средним зарплатам",
            f"{top_region} — {region_salary.iloc[0]:,.0f} ₽ в среднем"
        )

    # Категория с наибольшим ростом зарплаты за 5 лет
    five_years_ago = last_hist_year - 5
    if five_years_ago >= filtered_df['year'].min():
        old_data = filtered_df[filtered_df['year'] == five_years_ago]
        if not old_data.empty:
            current_cat_salary = last_hist_data.groupby('category')['salary'].mean()
            old_cat_salary = old_data.groupby('category')['salary'].mean()
            common_cats = current_cat_salary.index.intersection(old_cat_salary.index)
            if len(common_cats) > 0:
                growth = current_cat_salary[common_cats] - old_cat_salary[common_cats]
                top_growth_cat = growth.idxmax()
                st.metric(
                    "📈 Категория с наибольшим ростом зарплаты за 5 лет",
                    f"{top_growth_cat} — {growth.max():,.0f} ₽"
                )

    # Если есть прогнозные данные, добавим выводы по ним
    if 'forecast_df' in locals() and not forecast_df.empty:
        st.markdown("---")
        st.subheader("Прогнозные тренды")

        forecast_end = forecast_df[forecast_df['year'] == forecast_df['year'].max()]
        forecast_start = forecast_df[forecast_df['year'] == forecast_df['year'].min()]
        if not forecast_end.empty and not forecast_start.empty:
            comp = forecast_end.merge(forecast_start, on='profession', suffixes=('_end', '_start'))
            comp['growth'] = comp['salary_end'] - comp['salary_start']
            if not comp.empty:
                top_growth_prof = comp.loc[comp['growth'].idxmax()]
                st.metric(
                    "🚀 Самый быстрорастущий прогноз (зарплата)",
                    f"{top_growth_prof['profession']} — +{top_growth_prof['growth']:,.0f} ₽"
                )

            comp_auto = forecast_end.merge(forecast_start, on='profession', suffixes=('_end', '_start'))
            comp_auto['auto_growth'] = comp_auto['automation_end'] - comp_auto['automation_start']
            if not comp_auto.empty:
                top_auto_growth = comp_auto.loc[comp_auto['auto_growth'].idxmax()]
                st.metric(
                    "⚡ Самый быстрорастущий уровень автоматизации",
                    f"{top_auto_growth['profession']} — +{top_auto_growth['auto_growth']:.1%}"
                )
else:
    st.warning("Нет данных для анализа. Измените фильтры.")

# ========== ДИНАМИЧЕСКИЕ КЛЮЧЕВЫЕ ТРЕНДЫ РЫНКА ТРУДА ==========
st.header(f"📌 Ключевые тренды рынка труда {CURRENT_YEAR}")

# Анализируем тренды на основе данных
last_year_data = df[df['year'] == df['year'].max()]
prev_year_data = df[df['year'] == df['year'].max() - 1]

# Изменение спроса по категориям
if not prev_year_data.empty and not last_year_data.empty:
    demand_change = (last_year_data.groupby('category')['demand'].mean() / 
                     prev_year_data.groupby('category')['demand'].mean() - 1) * 100

    # Категории с падением спроса
    declining_cats = demand_change[demand_change < -5].sort_values().index.tolist()
    # Категории с ростом спроса
    growing_cats = demand_change[demand_change > 5].sort_values(ascending=False).index.tolist()

    # Профессии под угрозой (автоматизация > 0.7)
    risky_profs = last_year_data[last_year_data['automation_level'] > 0.7]['profession'].unique()
    # Безопасные профессии (автоматизация < 0.3)
    safe_profs = last_year_data[last_year_data['automation_level'] < 0.3]['profession'].unique()

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 📉 Снижение спроса")
    if not prev_year_data.empty and not last_year_data.empty:
        st.markdown(f"**Категории с падением спроса:** {', '.join(declining_cats) if declining_cats else 'Нет'}")
        st.markdown(f"**Примеры профессий под угрозой:** {', '.join(risky_profs[:5]) if len(risky_profs)>0 else 'Нет'}")
    st.markdown("Дарио Амодеи (Anthropic): до **50% офисных профессий** будут заменены")

with col2:
    st.markdown("### 📈 Рост спроса")
    if not prev_year_data.empty and not last_year_data.empty:
        st.markdown(f"**Категории с ростом спроса:** {', '.join(growing_cats) if growing_cats else 'Нет'}")
        st.markdown(f"**Примеры безопасных профессий:** {', '.join(safe_profs[:5]) if len(safe_profs)>0 else 'Нет'}")
    st.markdown("Ян ЛеКун: LLM **не взаимодействуют с реальностью**")

# ========== ИНФОРМАЦИЯ ОБ ИСТОЧНИКАХ ==========
st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 Источники данных")

st.sidebar.info(
    """
    **📊 Автоматический парсинг:**
    - hh.ru (зарплаты по профессиям, 2025)

    **📈 Экспертные оценки:**
    - ВЭФ (прогноз до 2030)
    - Anthropic, OpenAI (влияние ИИ)

    **🗺️ Региональные данные:**
    - Росстат (зарплаты по регионам, 2025)
    """
)

# ========== ДАННЫЕ (ТАБЛИЦА) ==========
with st.expander("📋 Исходные данные"):
    st.dataframe(filtered_df, use_container_width=True)
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label="📥 Скачать данные как CSV",
        data=csv,
        file_name='professions_real_data.csv',
        mime='text/csv'
    )