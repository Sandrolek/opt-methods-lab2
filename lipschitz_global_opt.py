# lipschitz_global_opt.py
# ---------------------------------------------
# Глобальная минимизация липшицевой 1D-функции на отрезке методом Пиявского–Шуберта
# с визуализацией функции и вспомогательной ломаной (нижней оценкой).

import numpy as np
import math
import time
import textwrap
import argparse
import matplotlib.pyplot as plt

# Парсер
def make_function(expr: str):
    """
    Преобразует безопасное выражение (строка) с переменной x в векторизованную функцию f(x).
    """
    allowed = {
        # Константы
        "pi": math.pi,
        "e": math.e,
        # numpy
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "log": np.log,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "arcsin": np.arcsin,
        "arccos": np.arccos,
        "arctan": np.arctan,
        "sinh": np.sinh,
        "cosh": np.cosh,
        "tanh": np.tanh,
        "floor": np.floor,
        "ceil": np.ceil,
        "sign": np.sign,
        # алиасы
        "np": np,
        "math": math,
    }

    expr = expr.strip()
    for prefix in ["f(x)=", "f(x) =", "y=", "y ="]:
        if expr.replace(" ", "").startswith(prefix.replace(" ", "")):
            expr = expr.split("=", 1)[1].strip()
            break

    def f(x):
        local = {"x": np.asarray(x)}
        return eval(expr, {"__builtins__": {}}, {**allowed, **local})

    return f


# Алгоритм Пиявского–Шуберта
def piyavskii_shubert(
    f, a, b, eps=1e-2, max_iters=10000, L=None, r=1.1, min_samples=3, track_history=True
):
    """
    Глобальная минимизация липшицевой функции f на [a,b].
    """
    t0 = time.time()

    xs = np.linspace(a, b, min_samples)
    ys = np.array([float(f(x)) for x in xs])

    def estimate_L(xv, yv):
        diffs = np.abs(np.diff(yv)) / np.maximum(1e-15, np.diff(xv))
        m = np.max(diffs) if diffs.size else 1.0
        return max(1.0, m)

    if L is None:
        L = estimate_L(xs, ys) * r
    else:
        L = float(L)

    history = []
    it = 0

    def sorted_xy(xv, yv):
        idx = np.argsort(xv)
        return xv[idx], yv[idx]

    xs, ys = sorted_xy(xs, ys)

    def interval_stats(xv, yv, Lval):
        # Для каждого интервала [x_i, x_{i+1}] вычисляем:
        # x_hat_i: точка минимума нижней оценки на интервале
        # R_i: значение нижней оценки на x_hat_i
        dx = np.diff(xv)
        dy = np.diff(yv)
        x_hat = 0.5 * (xv[:-1] + xv[1:]) - dy / (2.0 * Lval)
        R = 0.5 * (yv[:-1] + yv[1:] - Lval * dx)
        return x_hat, R

    def global_lower_bound(xv, yv, Lval):
        _, R = interval_stats(xv, yv, Lval)
        return np.min(R)

    while it < max_iters:
        it += 1

        # Обновляем оценку L
        L = max(L, estimate_L(xs, ys) * r)

        x_hat, R = interval_stats(xs, ys, L)
        j = int(np.argmin(R))
        x_new = float(x_hat[j])
        y_new = float(f(x_new))

        xs = np.append(xs, x_new)
        ys = np.append(ys, y_new)
        xs, ys = sorted_xy(xs, ys)

        best_idx = int(np.argmin(ys))
        best_x = float(xs[best_idx])
        best_y = float(ys[best_idx])
        glb = float(global_lower_bound(xs, ys, L))

        if track_history:
            history.append((it, x_new, y_new, float(L), best_x, best_y, glb))

        if best_y - glb <= eps:
            break

    elapsed = time.time() - t0
    x_hat, R = interval_stats(xs, ys, L)

    return {
        "x_best": best_x,
        "f_best": best_y,
        "iterations": it,
        "elapsed_sec": elapsed,
        "L": float(L),
        "xs": xs,
        "ys": ys,
        "x_hat": x_hat,
        "R": R,
        "history": history,
        "a": float(a),
        "b": float(b),
        "eps": float(eps),
    }


# Визуализация
def visualize_result(f, result, file_basename="figure"):
    import numpy as np
    import textwrap
    import matplotlib.pyplot as plt

    a = result["a"]
    b = result["b"]
    xs = result["xs"]
    ys = result["ys"]
    L = result["L"]
    x_best = result["x_best"]
    f_best = result["f_best"]
    x_hat = result["x_hat"]     # точки пересечений конусов на интервалах
    R = result["R"]             # нижняя оценка на этих точках
    glb = float(np.min(R))      # глобальная нижняя оценка
    gap = f_best - glb          # гарантир. глобальный зазор

    # Плотная сетка ТОЛЬКО для отрисовки кривой функции (не для оптимизации)
    grid = np.linspace(a, b, 2000)
    fgrid = f(grid)

    plt.figure(figsize=(10, 6), dpi=140)

    # Исходная функция
    plt.plot(grid, fgrid, label="f(x)")

    # Кусочно-линейная нижняя оценка (ломаная) по соседним точкам
    for i in range(len(xs) - 1):
        x_left, x_right = xs[i], xs[i + 1]
        y_left, y_right = ys[i], ys[i + 1]
        seg = np.linspace(x_left, x_right, 60)
        lower = np.maximum(
            y_left - L * np.abs(seg - x_left),
            y_right - L * np.abs(x_right - seg),
        )
        plt.plot(seg, lower, linewidth=1.0)

    # Точки выборки алгоритма
    plt.scatter(xs, ys, s=18, label="samples")

    # Точки пересечения конусов (x_hat_i, R_i)
    if len(x_hat) > 0:
        plt.scatter(x_hat, R, s=26, marker="^", label="intersection points (x̂_i, R_i)")

    # Текущая верхняя оценка (лучшее найденное значение)
    plt.axhline(f_best, linestyle="--", linewidth=1.0, label="current upper bound f*")

    # Отметка лучшей точки (аргминимум)
    plt.axvline(x_best, linestyle="--", linewidth=1.0, label="argmin (approx)")
    plt.scatter([x_best], [f_best], s=40, marker="x")

    title = "Piyavskii–Shubert global search (Lipschitz)"
    plt.title(title)

    textbox = textwrap.dedent(
        f"""
        interval: [{a:.6g}, {b:.6g}]
        eps (target gap): {result['eps']}
        L (used): {L:.6g}
        lower bound (global): {glb:.10g}
        best f(x): {f_best:.10g}
        guaranteed gap: {gap:.6g}
        argmin ≈ {x_best:.10g}
        iterations: {result['iterations']}
        time: {result['elapsed_sec']:.4f} s
        """
    ).strip()
    ylim = plt.ylim()
    y_text = ylim[0] + 0.05 * (ylim[1] - ylim[0])
    x_text = a + 0.01 * (b - a)
    plt.text(x_text, y_text, textbox, fontsize=9, bbox=dict(boxstyle="round", alpha=0.1))

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()

    png_path = f"{file_basename}.png"
    pdf_path = f"{file_basename}.pdf"
    plt.tight_layout()
    plt.savefig(png_path)
    plt.savefig(pdf_path)
    plt.show()
    plt.close()

    return png_path, pdf_path


# Запуск оптимизации и построение графиков
def run_demo(expr: str, a: float, b: float, eps: float = 1e-2,
             max_iters: int = 20000, L=None, r=1.1, file_basename="demo"):
    """
    Быстрый запуск оптимизации и построение графиков.
    Возвращает dict с результатами и путями к файлам PNG/PDF.
    """
    f = make_function(expr)
    res = piyavskii_shubert(f, a, b, eps=eps, max_iters=max_iters, L=L, r=r)
    png, pdf = visualize_result(f, res, file_basename=file_basename)

    print("=== RESULTS ===")
    print(f"Function: f(x) = {expr}")
    print(f"Interval: [{a}, {b}]")
    print(f"eps (global gap): {eps}")
    print(f"L (used): {res['L']:.6g}")
    print(f"argmin ≈ {res['x_best']:.12g}")
    print(f"f(argmin) ≈ {res['f_best']:.12g}")
    print(f"iterations: {res['iterations']}")
    print(f"time: {res['elapsed_sec']:.4f} s")
    print(f"Samples used: {len(res['xs'])}")
    print(f"Figure saved to:\n  PNG: {png}\n  PDF: {pdf}")

    return {"result": res, "png": png, "pdf": pdf}


# Запуск из консоли
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Global 1D optimization (Piyavskii–Shubert) with visualization."
    )
    parser.add_argument("--expr", type=str, required=True,
                        help='Строка выражения, например: "10 + x**2 - 10*cos(2*pi*x)"')
    parser.add_argument("--a", type=float, required=True, help="Левая граница отрезка")
    parser.add_argument("--b", type=float, required=True, help="Правая граница отрезка")
    parser.add_argument("--eps", type=float, default=1e-2, help="Точность по глобальному зазору")
    parser.add_argument("--L", type=float, default=None, help="Константа Липшица (опционально)")
    parser.add_argument("--r", type=float, default=1.1, help="Множитель для оценки L (>1)")
    parser.add_argument("--max-iters", type=int, default=20000, help="Ограничение итераций")
    parser.add_argument("--file", type=str, default="demo", help="Базовое имя файлов вывода (PNG/PDF)")
    args = parser.parse_args()

    run_demo(
        expr=args.expr, a=args.a, b=args.b, eps=args.eps,
        max_iters=args.max_iters, L=args.L, r=args.r,
        file_basename=args.file
    )