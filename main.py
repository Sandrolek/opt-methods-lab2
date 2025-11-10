from lipschitz_global_opt import run_demo

if __name__ == "__main__":
    # 1D Растригин
    expr = "10 + x**2 - 10*cos(2*pi*x)"
    a, b = -5.12, 5.12
    eps = 0.01

    file_basename = "rastrigin_demo"

    run_demo(expr=expr, a=a, b=b, eps=eps, file_basename=file_basename)

    # run_demo(
    #     expr="x + sin(pi*x)",
    #     a=-6,
    #     b=6,
    #     eps=0.01,
    #     file_basename="x_plus_sin_demo"
    # )