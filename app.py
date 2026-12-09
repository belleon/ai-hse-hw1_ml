"""Запуск: streamlit run app.py"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title='Цена автомобиля', layout='wide')
st.title('Сколько может стоить автомобиль')
st.caption('Учебная модель по историческим объявлениям. Цены приведены в единицах исходного датасета.')

@st.cache_resource
def load_model():
    with open(BASE / 'model.pickle', 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv(BASE / 'data/cars_train.csv')

bundle = load_model()
RAW_FEATURES = bundle['raw_features']
data = load_data()
predict_tab, eda_tab, weight_tab = st.tabs(['Прогноз', 'Данные', 'Коэффициенты'])
with predict_tab:
    st.write('Загрузите CSV с несколькими автомобилями или заполните карточку одной машины.')
    mode = st.radio('Способ ввода', ['Одна машина', 'CSV'], horizontal=True)
    if mode == 'CSV':
        st.download_button('Скачать пример CSV', data[RAW_FEATURES].head(5).to_csv(index=False).encode('utf-8'), 'example_input.csv', 'text/csv')
        st.caption('Нужные столбцы: ' + ', '.join(RAW_FEATURES))
        upload = st.file_uploader('CSV в кодировке UTF-8', type=['csv'])
        if upload is not None:
            try:
                frame = pd.read_csv(upload)
                if frame.empty:
                    st.warning('В файле нет строк с автомобилями.')
                else:
                    pred = bundle['pipeline'].predict(frame)
                    if not np.isfinite(pred).all():
                        raise ValueError('Получены некорректные прогнозы. Проверьте числа в CSV.')
                    out = frame.copy()
                    out['predicted_price'] = pred.round(0)
                    st.dataframe(out, width='stretch')
                    if (pred < 0).any():
                        st.warning('Для части машин линейная модель дала отрицательную цену. Такие прогнозы нельзя использовать как оценку стоимости.')
                    st.download_button('Скачать результат', out.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv')
            except Exception as exc:
                st.error(f'Не удалось обработать файл: {exc}')
    else:
        with st.form('car'):
            left, right = st.columns(2)
            with left:
                name = st.text_input('Марка и модель', 'Maruti Swift Dzire VDI')
                year = st.number_input('Год выпуска', 1980, 2020, 2015)
                km = st.number_input('Пробег, км', 0, 2000000, 60000, step=1000)
                fuel = st.selectbox('Топливо', sorted(data.fuel.dropna().unique()))
                transmission = st.selectbox('Коробка передач', ['Manual', 'Automatic'])
                engine = st.number_input('Объём двигателя, см³', 100, 10000, 1248)
            with right:
                seller = st.selectbox('Продавец', sorted(data.seller_type.dropna().unique()))
                owner = st.selectbox('Владельцы', sorted(data.owner.dropna().unique()))
                mileage = st.number_input('Экономичность, км/л (для газа — км/кг)', 0.1, 100., 23.4)
                power = st.number_input('Мощность, bhp', 1., 1500., 74.)
                torque = st.number_input('Крутящий момент, Н·м', 1., 3000., 190.)
                rpm = st.number_input('Обороты максимального момента, об/мин', 100, 15000, 2000)
                seats = st.selectbox('Количество мест', sorted(data.seats.dropna().astype(int).unique().tolist()), index=sorted(data.seats.dropna().astype(int).unique().tolist()).index(5))
            submit = st.form_submit_button('Рассчитать цену')
        if submit:
            frame = pd.DataFrame([{'name': name, 'year': year, 'km_driven': km, 'fuel': fuel,
                'seller_type': seller, 'transmission': transmission, 'owner': owner,
                'mileage': str(mileage), 'engine': str(engine), 'max_power': str(power),
                'torque': f'{torque}Nm@ {rpm}rpm', 'seats': seats}])
            try:
                price = float(bundle['pipeline'].predict(frame)[0])
                if price < 0:
                    st.warning('Модель дала отрицательную цену. Для этого сочетания признаков оценка непригодна.')
                else:
                    st.metric('Оценка стоимости, ед.', f'{price:,.0f}')
                    st.caption('Это точечный прогноз, а не гарантированная цена сделки. Современный рынок может заметно отличаться от учебных данных.')
            except Exception as exc:
                st.error(f'Не удалось рассчитать цену: {exc}')
with eda_tab:
    st.write('Обзор исходного train до удаления повторов. Графики описывают объявления, а не весь автомобильный рынок.')
    a, b = st.columns(2)
    with a:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(data.selling_price, bins=60)
        ax.set(xlabel='Цена, ед.', ylabel='Число объявлений', title='Распределение цен')
        st.pyplot(fig); plt.close(fig)
    with b:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(data.year, data.selling_price, s=6, alpha=.25)
        ax.set(xlabel='Год выпуска', ylabel='Цена, ед.', title='Цена и год выпуска', yscale='log')
        st.pyplot(fig); plt.close(fig)
    missing = data.isna().sum().sort_values(ascending=False)
    st.bar_chart(missing[missing > 0])
    st.caption('Число пропусков в технических характеристиках.')
with weight_tab:
    st.write('Коэффициенты выбранной по кросс-валидации модели: ' + bundle['model_name'])
    st.caption('Числовые признаки стандартизованы, OHE-признаки имеют значения 0/1. Их коэффициенты нельзя напрямую трактовать как единый рейтинг важности.')
    if bundle['log_target']:
        st.info('Модель обучена на log(1 + цена). Коэффициенты относятся к логарифмической шкале.')
    weights = pd.Series(bundle['coefficients'], index=bundle['feature_names'])
    count = st.slider('Сколько коэффициентов показать', 5, min(50, len(weights)), min(20, len(weights)))
    chosen = weights.loc[weights.abs().nlargest(count).index].sort_values()
    fig, ax = plt.subplots(figsize=(9, max(4, count * .28)))
    chosen.plot.barh(ax=ax)
    ax.set_xlabel('Коэффициент регрессии')
    fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    st.dataframe(weights.rename('coefficient').to_frame(), width='stretch')
