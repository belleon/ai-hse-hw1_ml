"""Общая обработка признаков для ноутбука и приложения."""
import re
import numpy as np
import pandas as pd

RAW_FEATURES = ['name', 'year', 'km_driven', 'fuel', 'seller_type', 'transmission',
                'owner', 'mileage', 'engine', 'max_power', 'torque', 'seats']
NUMERIC = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'seats']
CATEGORICAL = ['name', 'fuel', 'seller_type', 'transmission', 'owner', 'seats']

def number(value):
    if pd.isna(value):
        return np.nan
    match = re.search(r'[-+]?\d*\.?\d+', str(value).replace(',', ''))
    return float(match.group()) if match else np.nan

def parse_torque(value):
    if pd.isna(value):
        return np.nan, np.nan
    value = str(value).lower().replace(',', '')
    # Сначала отделяем значение момента от оборотов. Встречаются двойные
    # единицы: 380Nm(38.7kgm)@ 2500rpm — первое число уже дано в Н·м.
    first = re.search(r'(\d*\.?\d+)\s*([a-z]*)', value)
    if first is None:
        return np.nan, np.nan
    torque = float(first.group(1))
    unit = first.group(2)
    if unit == 'kgm' or (unit != 'nm' and 'kgm' in value):
        torque *= 9.80665
    if '@' in value:
        rpm_text = value.split('@', 1)[1]
    elif re.search(r'\bat\b', value):
        rpm_text = re.split(r'\bat\b', value, maxsplit=1)[1]
    elif '/' in value:
        rpm_text = value.split('/', 1)[1]
    else:
        rpm_text = ''
    rpm_nums = re.findall(r'\d*\.?\d+', rpm_text)
    if not rpm_nums:
        rpm = np.nan
    elif '+/-' in rpm_text:
        rpm = float(rpm_nums[0])  # центр диапазона 4000 +/- 500
    else:
        rpm = float(np.mean([float(x) for x in rpm_nums]))
    return torque, rpm

def parse_frame(frame):
    out = frame.copy()
    for col in ['mileage', 'engine', 'max_power']:
        out[col] = out[col].map(number).astype(float)
    out[['torque', 'max_torque_rpm']] = pd.DataFrame(
        out['torque'].map(parse_torque).tolist(), index=out.index)
    for col in ['year', 'km_driven', 'seats']:
        out[col] = pd.to_numeric(out[col], errors='coerce')
    return out

def categorical_frame(frame):
    out = frame.copy()
    out['name'] = out['name'].str.split().str[0].str.lower()
    # seats остаётся числом: ColumnTransformer направит его в OHE.
    return out

def engineered_frame(frame):
    out = categorical_frame(frame)
    full_name = frame['name'].fillna('').str.lower()
    out['model'] = full_name.str.split().str[:2].str.join(' ')
    # 2020 — фиксированная опорная дата для исторического набора, не текущий год.
    out['age'] = 2020 - out['year']
    out['age_squared'] = out['age'] ** 2
    out['power_per_liter'] = out['max_power'] / (out['engine'].replace(0, np.nan) / 1000)
    out['log_km'] = np.log1p(out['km_driven'].clip(lower=0))
    out['km_per_year'] = out['km_driven'] / (out['age'].clip(lower=0) + 1)
    for col in ['mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'seats']:
        out[col + '_missing'] = out[col].isna().astype(int)
    return out

def prepare_raw(frame):
    missing = set(RAW_FEATURES) - set(frame.columns)
    if missing:
        raise ValueError('Не хватает колонок: ' + ', '.join(sorted(missing)))
    return parse_frame(frame[RAW_FEATURES])
