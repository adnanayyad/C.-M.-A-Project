
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt


# =====================================
# 1. COMMON EQUATION
# =====================================

x = sp.Symbol('x')

expression = "x**3 - x - 2"

f_symbolic = sp.sympify(expression, locals={"x": x})

f = sp.lambdify(x, f_symbolic, 'numpy')

df = sp.lambdify(
    x, sp.diff(f_symbolic, x), 'numpy'
)

d2f = sp.lambdify(
    x, sp.diff(f_symbolic, x, 2), 'numpy'
)


# =====================================
# 2. GENERAL SETTINGS
# =====================================

tol = 0.000001
max_iter = 100


# =====================================
# 3. HALLEY'S METHOD
# =====================================

def halley(x0, tol, max_iter):

    history = []
    x = x0

    for i in range(max_iter):

        fx = float(f(x))
        dfx = float(df(x))
        d2fx = float(d2f(x))

        denominator = 2 * dfx**2 - fx * d2fx

        if abs(denominator) < 1e-15:
            break

        x_new = x - (2 * fx * dfx) / denominator

        error = abs(x_new - x)
        fx_new = float(f(x_new))

        history.append([i + 1, x_new, fx_new, error])

        if abs(fx_new) < tol:
            return x_new, history, True

        x = x_new

    return x, history, False


# =====================================
# 4. REGULA FALSI METHOD
# =====================================

def regula_falsi(a, b, tol, max_iter):

    history = []

    fa = float(f(a))
    fb = float(f(b))

    if fa * fb > 0:
        raise ValueError("Endpoints must have opposite signs.")

    if abs(fa) < tol:
        return a, history, True

    if abs(fb) < tol:
        return b, history, True

    previous = None

    for i in range(max_iter):

        denominator = fb - fa

        if abs(denominator) < 1e-15:
            break

        c = (a * fb - b * fa) / denominator

        fc = float(f(c))

        error = abs(c - previous) if previous is not None else abs(b - a)

        history.append([i + 1, c, fc, error])

        if abs(fc) < tol:
            return c, history, True

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

        previous = c

    return c, history, False


# =====================================
# 5. STEFFENSEN'S METHOD
# =====================================

def steffensen(x0, tol, max_iter):

    history = []
    x = x0

    for i in range(max_iter):

        fx = float(f(x))
        shifted = float(f(x + fx))

        denominator = shifted - fx

        if abs(denominator) < 1e-15:
            break

        x_new = x - (fx**2 / denominator)

        error = abs(x_new - x)
        fx_new = float(f(x_new))

        history.append([i + 1, x_new, fx_new, error])

        if abs(fx_new) < tol:
            return x_new, history, True

        x = x_new

    return x, history, False


# =====================================
# 6. EXECUTE ALL THREE METHODS
# =====================================

# Same equation and same tolerance

h_root, h_history, h_success = halley(
    1.5, tol, max_iter
)

r_root, r_history, r_success = regula_falsi(
    1, 2, tol, max_iter
)

s_root, s_history, s_success = steffensen(
    1.5, tol, max_iter
)


# =====================================
# 7. DISPLAY COMPARISON
# =====================================

results = [
    ("Halley", h_root, h_history, h_success),
    ("Regula Falsi", r_root, r_history, r_success),
    ("Steffensen", s_root, s_history, s_success)
]

print("\n==========================================")
print("       NUMERICAL ROOT FINDER")
print("==========================================")

print("Equation:", expression)
print("Tolerance:", tol)
print("Maximum Iterations:", max_iter)

print("\nMETHOD COMPARISON")
print("-" * 85)

print(
    f"{'Method':<18}"
    f"{'Root':<22}"
    f"{'Iterations':<15}"
    f"{'Status':<15}"
)

print("-" * 85)

for name, root, history, success in results:

    print(
        f"{name:<18}"
        f"{root:<22.10f}"
        f"{len(history):<15}"
        f"{'Success' if success else 'Failed':<15}"
    )


# =====================================
# 8. DISPLAY ITERATION HISTORY
# =====================================

for name, root, history, success in results:

    print(f"\n{name} - ITERATION HISTORY")
    print("-" * 65)

    print(
        f"{'Iter':<8}"
        f"{'x':<20}"
        f"{'f(x)':<18}"
        f"{'Error':<18}"
    )

    for row in history:

        print(
            f"{row[0]:<8}"
            f"{row[1]:<20.10f}"
            f"{row[2]:<18.10f}"
            f"{row[3]:<18.10f}"
        )


# =====================================
# 9. FUNCTION GRAPH
# =====================================

values = np.linspace(0, 3, 500)

y_values = f(values)

plt.figure(figsize=(9, 5))

plt.plot(values, y_values, label="f(x)")

plt.axhline(0, color="black", linewidth=0.8)

plt.scatter(
    [h_root, r_root, s_root],
    [0, 0, 0],
    label="Approximate Roots",
    color="red"
)

plt.title("Function: " + expression)
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid()
plt.legend()
plt.show()


# =====================================
# 10. CONVERGENCE COMPARISON
# =====================================

plt.figure(figsize=(9, 5))

for name, root, history, success in results:

    if history:

        iterations = [row[0] for row in history]

        errors = [
            max(row[3], 1e-16)
            for row in history
        ]

        plt.semilogy(
            iterations,
            errors,
            marker='o',
            label=name
        )

plt.title("Convergence Comparison")
plt.xlabel("Iteration")
plt.ylabel("Absolute Error (Log Scale)")
plt.grid()
plt.legend()
plt.show()
