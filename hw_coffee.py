"""Д.З. (Python Basic, 10.11.2026).

Зробіть запит до бази: `itstep-382618`.shopsales.sales_coffee
та після цього потрібно побудувати лінійну та поліноміальну регресію для
отриманих результатів, показати відсотки та відобразити графік.

1й запит. Групування по monthsort та сумою money за 2024 рік.
2й запит. Групування по weekdaysort та сумою money за 2025 рік.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bq_common import POLY_DEGREE, fit, query

TABLE = "`itstep-382618.shopsales.sales_coffee`"

QUERIES = [
    dict(
        key="2024_monthsort",
        title="Сума money по місяцях (monthsort), 2024 рік",
        xlabel="monthsort (номер місяця)",
        sql=f"""SELECT Monthsort AS x, ROUND(SUM(money), 2) AS total
                FROM {TABLE}
                WHERE EXTRACT(YEAR FROM Date) = 2024
                GROUP BY Monthsort ORDER BY Monthsort""",
    ),
    dict(
        key="2025_weekdaysort",
        title="Сума money по днях тижня (weekdaysort), 2025 рік",
        xlabel="weekdaysort (1 = Пн ... 7 = Нд)",
        sql=f"""SELECT Weekdaysort AS x, ROUND(SUM(money), 2) AS total
                FROM {TABLE}
                WHERE EXTRACT(YEAR FROM Date) = 2025
                GROUP BY Weekdaysort ORDER BY Weekdaysort""",
    ),
]


def run(q):
    df = query(q["sql"])
    x, y = df["x"].to_numpy(float), df["total"].to_numpy(float)
    share = y / y.sum() * 100  # частка кожної групи в загальній сумі, %

    _, lin, r2_lin = fit(x, y, 1)
    _, poly, r2_poly = fit(x, y, POLY_DEGREE)

    print("=" * 70)
    print(q["title"])
    print(q["sql"].replace("\n", " ").replace("  ", ""))
    print(f"{'x':>3} {'SUM(money)':>12} {'частка, %':>10} {'лінійна':>10} {'поліном':>10}")
    for xi, yi, si in zip(x, y, share):
        print(f"{xi:>3.0f} {yi:>12.2f} {si:>9.2f}% {lin(xi):>10.1f} {poly(xi):>10.1f}")
    print(f"Лінійна регресія:                R² = {r2_lin * 100:6.2f} %")
    print(f"Поліноміальна регресія (ст. {POLY_DEGREE}):  R² = {r2_poly * 100:6.2f} %")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.scatter(x, y, s=55, color="#2b6cb0", zorder=3, label="Дані (SUM money)")
    for xi, yi, si in zip(x, y, share):
        ax.annotate(f"{si:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=8, color="#444")
    xs = np.linspace(x.min(), x.max(), 200)
    ax.plot(xs, lin(xs), "--", color="#e53e3e", lw=2,
            label=f"Лінійна регресія, R² = {r2_lin * 100:.1f}%")
    ax.plot(xs, poly(xs), "-", color="#38a169", lw=2,
            label=f"Поліноміальна (ст. {POLY_DEGREE}), R² = {r2_poly * 100:.1f}%")
    ax.set_title(q["title"] + "\n(підписи біля точок — частка в загальній сумі, %)")
    ax.set_xlabel(q["xlabel"])
    ax.set_ylabel("SUM(money)")
    ax.margins(y=0.12)
    ax.set_xticks(x)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = f"coffee_{q['key']}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("Графік:", out)


if __name__ == "__main__":
    for q in QUERIES:
        run(q)
