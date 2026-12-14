"""Д.З. (Python Basic., 17.11.2026).

Зробіть запит до бази: `itstep-382618`.airlines.airline_test та після цього
потрібно побудувати лінійну та поліноміальну регресію для отриманих результатів,
показати відсотки та відобразити графік.

Потрібно взяти всі колонки з бази даних і виконати лінійну та поліноміальну
регресію за всіма показниками відносно віку. Тобто необхідно визначити, чи
існує кореляція між віком та всіма іншими значеннями.

Рішення: Age — аргумент x, кожна інша колонка по черзі — y.
Текстові колонки кодуємо числами (див. ENCODING). Відсотки — це R² * 100
(яку частку розкиду y пояснює модель) та коефіцієнт кореляції Пірсона r.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bq_common import POLY_DEGREE, fit, query

TABLE = "`itstep-382618.airlines.airline_test`"

# Кодування текстових колонок у числа
ENCODING = {
    "Gender": {"Male": 0, "Female": 1},
    "Customer Type": {"disloyal Customer": 0, "Loyal Customer": 1},
    "Type of Travel": {"Personal Travel": 0, "Business travel": 1},
    "Class": {"Eco": 0, "Eco Plus": 1, "Business": 2},  # порядкова шкала
    "satisfaction": {"neutral or dissatisfied": 0, "satisfied": 1},
}


def main():
    df = query(f"SELECT * FROM {TABLE}")
    print(f"Запит: SELECT * FROM {TABLE}  ->  {len(df)} рядків, {df.shape[1]} колонок")

    for col, mapping in ENCODING.items():
        df[col] = df[col].map(mapping)

    age = df["Age"].to_numpy(float)
    rows = []
    for col in df.columns:
        if col == "Age":
            continue
        d = df[["Age", col]].dropna()  # Arrival Delay має пропуски
        x, y = d["Age"].to_numpy(float), d[col].to_numpy(float)
        r = float(np.corrcoef(x, y)[0, 1]) if y.std() > 0 else 0.0
        _, lin, r2_lin = fit(x, y, 1)
        _, poly, r2_poly = fit(x, y, POLY_DEGREE)
        rows.append(dict(col=col, n=len(d), r=r, r2_lin=r2_lin, r2_poly=r2_poly,
                         x=x, y=y, lin=lin, poly=poly))

    def strength(r2):
        return "немає" if r2 < 0.01 else "дуже слабка" if r2 < 0.05 else "слабка" if r2 < 0.25 else "помірна"

    print()
    print(f"{'колонка':<36}{'n':>7}{'r':>9}{'R² лін.,%':>11}{f'R² пол.{POLY_DEGREE},%':>11}  кореляція з віком")
    for t in sorted(rows, key=lambda t: -t["r2_poly"]):
        print(f"{t['col']:<36}{t['n']:>7}{t['r']:>9.3f}{t['r2_lin'] * 100:>11.2f}"
              f"{t['r2_poly'] * 100:>11.2f}  {strength(t['r2_poly'])}")

    # ---- Графік 1: зведений (% R² лінійної та поліноміальної по всіх колонках) ----
    s = sorted(rows, key=lambda t: t["r2_poly"])
    fig, ax = plt.subplots(figsize=(11, 9))
    pos = np.arange(len(s))
    ax.barh(pos + 0.2, [t["r2_lin"] * 100 for t in s], 0.4, color="#e53e3e", label="Лінійна, R² %")
    ax.barh(pos - 0.2, [t["r2_poly"] * 100 for t in s], 0.4, color="#38a169",
            label=f"Поліноміальна (ст. {POLY_DEGREE}), R² %")
    ax.set_yticks(pos)
    ax.set_yticklabels([t["col"] for t in s])
    ax.set_xlabel("R², % (яку частку розкиду показника пояснює вік)")
    ax.set_title("Кореляція віку (Age) з усіма іншими колонками airline_test")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig("airline_summary.png", dpi=130)
    plt.close(fig)

    # ---- Графік 2: сітка графіків регресії для кожної колонки ----
    ncols = 4
    nrows = int(np.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 3.6 * nrows))
    xs = np.linspace(age.min(), age.max(), 200)
    for ax, t in zip(axes.ravel(), rows):
        g = {}  # середнє y для кожного віку (точки, щоб не малювати 26 тис. маркерів)
        for xi, yi in zip(t["x"], t["y"]):
            g.setdefault(xi, []).append(yi)
        gx = np.array(sorted(g))
        gy = np.array([np.mean(g[k]) for k in gx])
        ax.scatter(gx, gy, s=9, color="#2b6cb0", alpha=0.7)
        ax.plot(xs, t["lin"](xs), "--", color="#e53e3e", lw=1.8)
        ax.plot(xs, t["poly"](xs), "-", color="#38a169", lw=1.8)
        ax.set_title(f"{t['col']}\nлін. {t['r2_lin'] * 100:.2f}%  пол. {t['r2_poly'] * 100:.2f}%  r={t['r']:.2f}",
                     fontsize=9)
        ax.set_xlabel("Age", fontsize=8)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(rows):]:
        ax.axis("off")
    fig.suptitle("Регресія показників відносно віку: точки — середнє за віком, "
                 "червоний пунктир — лінійна, зелена — поліноміальна", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig("airline_regressions.png", dpi=110)
    plt.close(fig)
    print("\nГрафіки: airline_summary.png, airline_regressions.png")


if __name__ == "__main__":
    main()
