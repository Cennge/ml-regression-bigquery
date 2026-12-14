"""Спільні функції: підключення до BigQuery та лінійна/поліноміальна регресія.

Ключ сервісного акаунта в репозиторій НЕ входить. Шлях до нього береться
зі змінної середовища GOOGLE_APPLICATION_CREDENTIALS.
"""
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")

PROJECT = "itstep-382618"
POLY_DEGREE = 3  # степінь поліному


def client():
    from google.cloud import bigquery
    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        raise SystemExit("Задайте GOOGLE_APPLICATION_CREDENTIALS = шлях до json-ключа")
    return bigquery.Client(project=PROJECT)


def query(sql: str):
    """Виконує SELECT і повертає pandas.DataFrame."""
    return client().query(sql).to_dataframe()


def r_squared(y, y_hat) -> float:
    """Коефіцієнт детермінації R² (0..1). Якщо y константа, повертає 0."""
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 0.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot


def fit(x, y, degree: int):
    """Повертає (коефіцієнти, функція-модель, R²) для полінома заданого степеня."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    # центруємо x для числової стабільності (для R² це не впливає)
    mu = x.mean()
    coef = np.polyfit(x - mu, y, degree)
    model = lambda v: np.polyval(coef, np.asarray(v, dtype=float) - mu)
    return coef, model, r_squared(y, model(x))
