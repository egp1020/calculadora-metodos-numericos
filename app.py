import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.differentiate import derivative

# Métodos numéricos --------------------------

def metodo_biseccion(f, a, b, tol, max_iter=100):
    if f(a) * f(b) >= 0:
        st.error("La función no cambia de signo en el intervalo.")
        return pd.DataFrame()

    data = []
    n = 0
    x_anterior = None
    
    while (b - a)/2 > tol and n < max_iter:
        mid = (a + b)/2
        
        error = abs(mid - x_anterior) if x_anterior is not None else None
        
        row = {
            "n": n,
            "xl": a,
            "xu": b,
            "xr": mid,
            "f(xl)": f(a),
            "f(xu)": f(b),
            "f(xr)": f(mid),
            "Error": error,
        }
        data.append(row)
        
        if f(mid) == 0:
            break
        elif f(a) * f(mid) < 0:
            b = mid
        else:
            a = mid
        
        x_anterior = mid
        n += 1
    
    return pd.DataFrame(data)

def metodo_falsa_posicion(f, a, b, tol, max_iter=100):
    if f(a) * f(b) >= 0:
        st.error("La función no cambia de signo en el intervalo.")
        return pd.DataFrame()

    data = []
    xr = a

    for n in range(max_iter):
        xr_new = b - f(b) * (a - b) / (f(a) - f(b))

        error = abs(xr_new - xr) if n > 0 else None

        row = {
            "n": n,
            "xl": a,
            "xu": b,
            "xr": xr_new,
            "f(xl)": f(a),
            "f(xu)": f(b),
            "f(xr)": f(xr_new),
            "Error": error
        }
        data.append(row)

        if abs(f(xr_new)) < tol:
            break
        if f(a) * f(xr_new) < 0:
            b = xr_new
        else:
            a = xr_new
        xr = xr_new

    return pd.DataFrame(data)

def golden_section_search(f, a, b, tol, max_iter=100, mode="min"):
    phi = (np.sqrt(5) - 1) / 2
    x1 = b - phi*(b - a)
    x2 = a + phi*(b - a)
    f1 = f(x1)
    f2 = f(x2)

    data = []

    for i in range(max_iter):
        error = abs(b - a)

        data.append({
            "n": i,
            "a": a,
            "b": b,
            "x1": x1,
            "x2": x2,
            "f(x1)": f1,
            "f(x2)": f2,
            "Error": error
        })

        if abs(b - a) < tol:
            break

        if (f1 < f2 and mode == "min") or (f1 > f2 and mode == "max"):
            b = x2
            x2 = x1
            f2 = f1
            x1 = b - phi * (b - a)
            f1 = f(x1)
        else:
            a = x1
            x1 = x2
            f1 = f2
            x2 = a + phi * (b - a)
            f2 = f(x2)

    return pd.DataFrame(data), (x1 + x2) / 2

def interpolacion_cuadratica(f, a, b, tol, mode="min", max_iter=100):
    x0, x1, x2 = a, 0.5*(a+b), b
    data = []
    
    for n in range(max_iter):
        f0, f1, f2 = f(x0), f(x1), f(x2)

        numerator = f0*(x1**2 - x2**2) + f1*(x2**2 - x0**2) + f2*(x0**2 - x1**2)
        denominator = 2*(f0*(x1 - x2) + f1*(x2 - x0) + f2*(x0 - x1))

        if abs(denominator) < 1e-14:
            st.warning("⚠️ División por cero detectada, terminando iteraciones.")
            break

        x3 = numerator / denominator
        f3 = f(x3)

        row = {
            "n": n,
            "x0": x0,
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "f(x0)": f0,
            "f(x1)": f1,
            "f(x2)": f2,
            "f(x3)": f3,
            "Error": abs(x3 - x1)
        }
        data.append(row)

        if abs(x3 - x1) < tol:
            break

        puntos = [(x0, f0), (x1, f1), (x2, f2), (x3, f3)]
        if mode == "min":
            puntos.sort(key=lambda p: p[1])
        elif mode == "max":
            puntos.sort(key=lambda p: p[1], reverse=True)
        else:
            raise ValueError("El modo debe ser 'min' o 'max'.")

        x0, x1, x2 = puntos[0][0], puntos[1][0], puntos[2][0]

    return pd.DataFrame(data), x3

def metodo_newton_raphson_raices(f, x0, tol, max_iter=100):
    data = []
    x = x0
    x_anterior = None

    for i in range(max_iter):
        fx = f(x)
        try:
            res1 = derivative(f, float(x), order=8)
            if not res1.success:
                st.error(f"Error calculando f'(x) en iteración {i}.")
                break
            dfx = res1.df
        except Exception as e:
            st.error(f"Error calculando f'(x): {str(e)}")
            break

        if not np.isfinite(dfx) or abs(dfx) < 1e-14:
            st.error("Derivada f'(x) ≈ 0 o no finita. No se puede continuar.")
            break

        x_new = x - fx / dfx
        error = abs(x_new - x_anterior) if x_anterior is not None else None

        data.append({
            "n": i,
            "x": x,
            "f(x)": fx,
            "f'(x)": dfx,
            "x_new": x_new,
            "Residual": abs(fx),
            "Error": error
        })

        if (error is not None and error < tol) or abs(f(x_new)) < tol:
            x = x_new
            break

        x_anterior = x
        x = x_new

    return pd.DataFrame(data), x

def metodo_newton_optimizacion(f, x0, tol, mode="min", max_iter=100):
    data = []
    x = x0

    for n in range(max_iter):
        res1 = derivative(f, x, order=8)
        if not res1.success:
            print(f"Error calculando f'(x) en iteración {n}: {res1.status}")
            break
        f_prime = res1.df

        res2 = derivative(lambda x: derivative(f, x, order=8).df, x, order=8)
        if not res2.success:
            print(f"Error calculando f''(x) en iteración {n}: {res2.status}")
            break
        f_double_prime = res2.df

        if abs(f_double_prime) < 1e-12:
            print(f"Segunda derivada muy pequeña en iteración {n}. Deteniendo.")
            break

        x_new = x - f_prime / f_double_prime

        row = {
            "n": n,
            "x": x,
            "f(x)": f(x),
            "f'(x)": f_prime,
            "f''(x)": f_double_prime,
            "x_new": x_new,
            "Error": abs(x_new - x)
        }
        data.append(row)

        if abs(x_new - x) < tol:
            break

        x = x_new

    return pd.DataFrame(data), x



def calcular_segunda_derivada(f, x, h=1e-5):
    try:
        res = derivative(lambda x: derivative(f, x, order=8).df, x, order=8)
        if res.success:
            return res.df
        else:
            return 0.0
    except:
        return 0.0

def busqueda_aleatoria(f, a, b, num_iter, mode="min", tol=1e-8):
    best_x = None
    best_f = None
    prev_best_x = None
    rows = []
    for n in range(num_iter):
        x = np.random.uniform(a, b)
        fx = f(x)
        improved = False
        if best_x is None:
            best_x = x
            best_f = fx
            improved = True
        else:
            if (mode == "min" and fx < best_f) or (mode == "max" and fx > best_f):
                prev_best_x = best_x
                best_x = x
                best_f = fx
                improved = True
        if n == 0:
            error = None
        else:
            if improved and prev_best_x is not None:
                error = abs(best_x - prev_best_x)
            else:
                error = rows[-1]["Error"]
        rows.append({
            "n": n,
            "x_rand": x,
            "f(x_rand)": fx,
            "best_x": best_x,
            "best_f": best_f,
            "Error": error
        })
        if error is not None and error < tol:
            break
    return pd.DataFrame(rows), best_x

def crear_funcion_nd(funcion_str, dim):
    def f_vec(vec):
        env = {"np": np}
        if dim == 1:
            env["x"] = vec[0]
        elif dim == 2:
            env["x"], env["y"] = vec[0], vec[1]
        elif dim == 3:
            env["x"], env["y"], env["z"] = vec[0], vec[1], vec[2]
        else:
            for i,v in enumerate(vec):
                env[f"x{i+1}"] = v
        return eval(funcion_str, {"np": np, "__builtins__": {}}, env)
    return f_vec

def busqueda_aleatoria_nd(f_vec, bounds, num_iter, mode="min", tol=1e-8):
    best_x = None
    best_f = None
    prev = None
    data = []
    d = len(bounds)
    for n in range(num_iter):
        x = np.array([np.random.uniform(lo, hi) for (lo, hi) in bounds])
        fx = f_vec(x)
        improved = False
        if best_x is None:
            best_x = x.copy(); best_f = fx; improved = True
        else:
            cond = fx < best_f if mode == "min" else fx > best_f
            if cond:
                prev = best_x.copy()
                best_x = x.copy(); best_f = fx; improved = True
        if n == 0:
            error = None
        else:
            if improved and prev is not None:
                error = np.linalg.norm(best_x - prev)
            else:
                error = data[-1]["Error"]
        row = {"n": n}
        for i,val in enumerate(x):
            row[f"x{i+1}"] = val
        row["f(x)"] = fx
        for i,val in enumerate(best_x):
            row[f"best_x{i+1}"] = val
        row["best_f"] = best_f
        row["Error"] = error
        data.append(row)
        if error is not None and error < tol:
            break
    return pd.DataFrame(data), best_x, best_f

def graficar_mapa_puntos_2d(df, bounds, best_x_vec):
    if 'x1' not in df.columns or 'x2' not in df.columns:
        return None
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Puntos evaluados
    x_vals = df['x1'].values
    y_vals = df['x2'].values
    f_vals = df['f(x)'].values
    
    scatter = ax.scatter(x_vals, y_vals, c=f_vals, cmap='viridis', alpha=0.6, s=10)
    plt.colorbar(scatter, label='f(x,y)')
    
    # Mejor punto encontrado
    ax.scatter([best_x_vec[0]], [best_x_vec[1]], color='red', s=100,
               marker='*', label='Mejor punto encontrado', edgecolor='black')
    
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('Distribución de puntos evaluados')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Establecer límites basados en bounds
    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    
    plt.tight_layout()
    return fig

def graficar_mapa_puntos_3d(df, bounds, best_x_vec):
    if 'x1' not in df.columns or 'x2' not in df.columns or 'x3' not in df.columns:
        return None
    
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')
    
    x_vals = df['x1'].values
    y_vals = df['x2'].values
    z_vals = df['x3'].values
    f_vals = df['f(x)'].values
    
    scatter = ax.scatter(x_vals, y_vals, z_vals, c=f_vals, cmap='viridis', alpha=0.6, s=10)
    plt.colorbar(scatter, label='f(x,y,z)')
    
    # Mejor punto encontrado
    ax.scatter([best_x_vec[0]], [best_x_vec[1]], [best_x_vec[2]], color='red', s=100,
               marker='*', label='Mejor punto encontrado', edgecolor='black')
    
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title('Distribución de puntos evaluados (3D)')
    ax.legend()
    
    # Establecer límites basados en bounds
    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    ax.set_zlim(bounds[2])
    
    plt.tight_layout()
    return fig

def graficar_superficie_2d(f_vec, funcion_str, bounds, df):
    (xlo, xhi), (ylo, yhi) = bounds[0], bounds[1]
    xs = np.linspace(xlo, xhi, 60)
    ys = np.linspace(ylo, yhi, 60)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i,j] = f_vec([X[i,j], Y[i,j]])
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    fig = plt.figure(figsize=(10,7))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.6, linewidth=0, antialiased=True)
    if not df.empty:
        xs_s = df[[c for c in df.columns if c.startswith('x') and len(c)==2 and c[1].isdigit() and not c.startswith('best')]].iloc[:,0].values
        ys_s = df[[c for c in df.columns if c.startswith('x') and len(c)==2 and c[1].isdigit() and not c.startswith('best')]].iloc[:,1].values if df.shape[1] > 3 else None
    if not df.empty:
        xs_pts = df[[c for c in df.columns if c.startswith('x') and not c.startswith('best')]].filter(regex='^x1$').values.flatten()
        if 'x2' in df.columns:
            ys_pts = df['x2'].values
            zs_pts = df['f(x)'].values
            ax.scatter(xs_pts, ys_pts, zs_pts, color='black', s=20)
        if 'best_x1' in df.columns and 'best_x2' in df.columns:
            ax.scatter(df['best_x1'].iloc[-1], df['best_x2'].iloc[-1], df['best_f'].iloc[-1], color='red', s=100)
    ax.set_title(f"Superficie f(x,y) = {funcion_str}")
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('f(x,y)')
    plt.tight_layout()
    return fig

def graficar_convergencia(df, metodo_nombre, tol=1e-8):
    if "N-D" in metodo_nombre:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        if 'best_f' in df.columns:
            ax.plot(df.index, df['best_f'], 'o-', color='red', markersize=4)
            ax.set_xlabel('Número de muestras', fontsize=12)
            ax.set_ylabel('Mejor valor encontrado', fontsize=12)
            ax.set_title('Convergencia de la búsqueda aleatoria N-D', fontsize=14)
            ax.grid(True, alpha=0.3)
        return fig
    
    ncols = 2 if 'Residual' in df.columns else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6*ncols, 5))

    if ncols == 1:
        axes = [axes]

    if 'Error' in df.columns:
        y = df['Error'].dropna()
        if len(y) > 0:
            axes[0].plot(y.index, y, 'o-', color='blue', markersize=6)
            axes[0].set_yscale('log')  # Escala logarítmica
            axes[0].set_title(f'{metodo_nombre} - Convergencia', fontsize=14)
            axes[0].set_xlabel('Iteración', fontsize=12)
            axes[0].set_ylabel('Error |xᵢ₊₁ - xᵢ|', fontsize=12)
            axes[0].grid(True, which='both', alpha=0.3)

            if len(y) > 1:
                min_err = y.min()
                if min_err > 0:
                    axes[0].axhline(y=tol, color='r', linestyle='--', 
                                   label=f'Tolerancia: {tol:.1e}')
                    axes[0].legend()

    if ncols == 2:
        y = df['Residual'].dropna()
        if len(y) > 0:
            axes[1].plot(y.index, y, 'o-', color='red', markersize=6)
            axes[1].set_yscale('log')  # Escala logarítmica
            axes[1].set_title(f'{metodo_nombre} - Residual', fontsize=14)
            axes[1].set_xlabel('Iteración', fontsize=12)
            
            if "raíces" in metodo_nombre.lower():
                axes[1].set_ylabel('|f(x)|', fontsize=12)
            else:
                axes[1].set_ylabel('|f\'(x)|', fontsize=12)
                
            axes[1].grid(True, which='both', alpha=0.3)

            if len(y) > 1:
                min_res = y.min()
                if min_res > 0:
                    axes[1].axhline(y=tol, color='r', linestyle='--', 
                                   label=f'Tolerancia: {tol:.1e}')
                    axes[1].legend()

    plt.tight_layout()
    return fig

def graficar_funcion(f, funcion_str, metodo, a=None, b=None, x0=None, resultado=None, df=None):
    if metodo in metodos_intervalo:
        rango_base = abs(b-a)
        margen = max(rango_base * 3, 20)
        x_min, x_max = a - margen, b + margen
    else:
        if resultado is not None:
            centro = resultado
        else:
            centro = x0
        margen = 25.0
        x_min, x_max = centro - margen, centro + margen

    x_vals = np.linspace(x_min, x_max, 1000)
    try:
        y_vals = [f(x) for x in x_vals]

        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(x_vals, y_vals, label=f"f(x) = {funcion_str}", linewidth=2, color='blue')
        ax.axhline(0, color='black', linestyle='-', alpha=0.3, linewidth=0.8)
        ax.axvline(0, color='black', linestyle='-', alpha=0.3, linewidth=0.8)
        ax.grid(True, alpha=0.3)

        if metodo in metodos_intervalo:
            ax.axvline(a, color='red', linestyle='--', label=f"a = {a}", alpha=0.8, linewidth=2)
            ax.axvline(b, color='green', linestyle='--', label=f"b = {b}", alpha=0.8, linewidth=2)

            y_min, y_max = min(y_vals), max(y_vals)
            ax.fill_betweenx([y_min, y_max], a, b, alpha=0.15, color='yellow',
                           label='Intervalo de búsqueda')

        if metodo in metodos_newton:
            ax.axvline(x0, color='orange', linestyle='--', label=f"x₀ = {x0}", alpha=0.8, linewidth=2)
            ax.scatter([x0], [f(x0)], color='orange', s=100, zorder=5, 
                     label=f"Punto inicial: ({x0:.4f}, {f(x0):.4f})")

        if resultado is not None:
            if "raíces" in metodo.lower():
                ax.scatter([resultado], [f(resultado)], color='green', s=120, zorder=6, 
                         label=f"Raíz: x = {resultado:.6f}")

                ax.plot([resultado, resultado], [0, f(resultado)], 'g--', alpha=0.7, linewidth=2)
                ax.plot([x_min, resultado], [f(resultado), f(resultado)], 'g--', alpha=0.5, linewidth=1)
            else:
                punto_tipo = "Mínimo" if "mínimo" in metodo else "Máximo"
                color_punto = 'red' if "mínimo" in metodo else 'purple'
                ax.scatter([resultado], [f(resultado)], color=color_punto, s=120, zorder=6,
                         label=f"{punto_tipo}: ({resultado:.6f}, {f(resultado):.6f})")

                if "Newton" in metodo and df is not None and not df.empty:
                    derivada = df.iloc[-1].get("f'(x)", None)
                    if derivada is not None:
                        offset_x = (x_max - x_min) * 0.1
                        offset_y = (max(y_vals) - min(y_vals)) * 0.1
                        ax.annotate(f"f'(x) = {derivada:.2e}", 
                                   xy=(resultado, f(resultado)),
                                   xytext=(resultado + offset_x, f(resultado) + offset_y),
                                   arrowprops=dict(arrowstyle="->", color="gray", alpha=0.7),
                                   fontsize=10, bbox=dict(boxstyle="round,pad=0.3",
                                                         facecolor="white", alpha=0.8))

        ax.text(0.02, 0.98, f"Rango: [{x_min:.1f}, {x_max:.1f}]",
                transform=ax.transAxes, fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7),
                verticalalignment='top')

        ax.set_title(f"Gráfica de f(x) = {funcion_str}", fontsize=16, fontweight='bold')
        ax.set_xlabel("x", fontsize=14)
        ax.set_ylabel("f(x)", fontsize=14)
        ax.legend(fontsize=11, loc='best')

        plt.tight_layout()
        return fig

    except Exception as e:
        st.error(f"Error al graficar: {str(e)}")
        return None


st.title("🧮 Calculadora de Métodos Numéricos")

funcion_str = st.text_input("Función f(x):", value="3*x**2 - 120*x + 100")
metodos_disponibles = [
    "Bisección",
    "Falsa Posición",
    "Sección Dorada (mínimo)",
    "Sección Dorada (máximo)",
    "Interpolación Cuadrática (mínimo)",
    "Interpolación Cuadrática (máximo)",
    "Newton-Raphson (raíces)",
    "Newton (mínimo)",
    "Newton (máximo)",
    "Búsqueda Aleatoria (mínimo)",
    "Búsqueda Aleatoria (máximo)",
    "Búsqueda Aleatoria N-D (mínimo)",
    "Búsqueda Aleatoria N-D (máximo)"
]

metodo = st.selectbox("Método:", metodos_disponibles)
tol = st.number_input("Tolerancia:", value=1e-8, format="%.1e")
metodos_intervalo = ["Bisección", "Falsa Posición", "Sección Dorada (mínimo)",
                    "Sección Dorada (máximo)", "Interpolación Cuadrática (mínimo)",
                    "Interpolación Cuadrática (máximo)",
                    "Búsqueda Aleatoria (mínimo)",
                    "Búsqueda Aleatoria (máximo)",
                    "Búsqueda Aleatoria N-D (mínimo)",
                    "Búsqueda Aleatoria N-D (máximo)"]

metodos_newton = ["Newton-Raphson (raíces)", "Newton (mínimo)", "Newton (máximo)"]

if metodo in metodos_intervalo:
    st.subheader("📊 Parámetros del Intervalo")
    if "N-D" in metodo:
        dim = st.number_input("Dimensión (n)", min_value=2, max_value=6, value=2, step=1)
        bounds = []
        for i in range(dim):
            c1, c2 = st.columns(2)
            with c1:
                lo = st.number_input(f"Límite inferior x{i+1}", key=f"lo_{i}", value=-10.0)
            with c2:
                hi = st.number_input(f"Límite superior x{i+1}", key=f"hi_{i}", value=10.0)
            if lo >= hi:
                st.warning(f"x{i+1}: inferior debe ser < superior")
            bounds.append((lo, hi))
        num_iter_random = st.number_input("Número máximo de muestras", min_value=1, value=500, step=50)
    else:
        col1, col2 = st.columns(2)
        with col1:
            a = st.number_input("Límite inferior (a):", value=35.0)
        with col2:
            b = st.number_input("Límite superior (b):", value=45.0)
        if a >= b:
            st.warning("⚠️ El límite inferior debe ser menor que el superior")
        if "Búsqueda Aleatoria" in metodo:
            num_iter_random = st.number_input("Número máximo de muestras aleatorias", min_value=1, value=200, step=10)
if metodo in metodos_newton:
    st.subheader("🎯 Punto Inicial")
    x0 = st.number_input("Punto inicial (x₀):", value=40.0)
    st.info("💡 Tip: Elija un punto inicial cercano a la solución esperada para mejor convergencia")

valida = True
if "N-D" in metodo:
    # Intentar evaluar con variables dummy
    try:
        dim_prueba = 2
        env = {"x": 1.0, "y": 2.0, "np": np}
        eval(funcion_str, {"np": np, "__builtins__": {}}, env)
    except Exception as e:
        valida = False
else:
    try:
        f = lambda x: eval(funcion_str)
        f(1)
    except:
        valida = False
if not valida:
    st.error("❌ Error en la función. Asegúrate de usar * para multiplicar y variables x,y,z o x1,x2,...")
    st.stop()
else:
    st.success("✅ Función válida")

if metodo in metodos_intervalo:
    if metodo in ["Bisección", "Falsa Posición"]:
        try:
            if f(a) * f(b) >= 0:
                st.error("❌ La función debe cambiar de signo en el intervalo [a,b] para métodos de raíces.")
                st.write(f"f({a}) = {f(a):.6f}")
                st.write(f"f({b}) = {f(b):.6f}")
                st.write(f"f(a) × f(b) = {f(a) * f(b):.6f}")
            else:
                st.success("✅ Cambio de signo detectado en el intervalo")
        except:
            st.error("No se puede evaluar la función en los extremos del intervalo")

if st.button("🚀 Calcular", type="primary"):
    if metodo == "Bisección":
        df = metodo_biseccion(f, a, b, tol)
        if not df.empty:
            st.success(f"🎯 Raíz encontrada: x = {df.iloc[-1]['xr']:.8f}")

    elif metodo == "Falsa Posición":
        df = metodo_falsa_posicion(f, a, b, tol)
        if not df.empty:
            st.success(f"🎯 Raíz encontrada: x = {df.iloc[-1]['xr']:.8f}")

    elif "Sección Dorada" in metodo:
        modo = "min" if "mínimo" in metodo else "max"
        df, opt = golden_section_search(f, a, b, tol, mode=modo)
        tipo_emoji = "📉" if modo == "min" else "📈"
        st.success(f"{tipo_emoji} Óptimo encontrado: x = {opt:.8f}, f(x) = {f(opt):.8f}")

    elif "Interpolación Cuadrática" in metodo:
        modo = "min" if "mínimo" in metodo else "max"
        df, opt = interpolacion_cuadratica(f, a, b, tol, mode=modo)
        tipo_emoji = "📉" if modo == "min" else "📈"
        st.success(f"{tipo_emoji} Óptimo encontrado: x = {opt:.8f}, f(x) = {f(opt):.8f}")

    elif metodo == "Newton-Raphson (raíces)":
        df, raiz = metodo_newton_raphson_raices(f, x0, tol)
        if not df.empty:
            st.success(f"🎯 Raíz encontrada: x = {raiz:.8f}, f(x) = {f(raiz):.8f}")

    elif "Newton (" in metodo:
        modo = "min" if "mínimo" in metodo else "max"
        df, opt = metodo_newton_optimizacion(f, x0, tol, mode=modo)
        if not df.empty:
            tipo_emoji = "📉" if modo == "min" else "📈"
            st.success(f"{tipo_emoji} Óptimo encontrado: x = {opt:.8f}, f(x) = {f(opt):.8f}")
            d2f = calcular_segunda_derivada(f, opt)
            if abs(d2f) < 1e-10:
                st.warning("⚠️ Punto de inflexión - no es extremo (f''(x) ≈ 0)")
            elif d2f > 0:
                st.info("✅ Confirmado: Es un mínimo local (f''(x) > 0)")
            elif d2f < 0:
                st.info("✅ Confirmado: Es un máximo local (f''(x) < 0)")

    elif "Búsqueda Aleatoria" in metodo:
        modo = "min" if "mínimo" in metodo else "max"
        if "N-D" in metodo:
            dim_actual = len(bounds)
            f_vec = crear_funcion_nd(funcion_str, dim_actual)
            df, best_x_vec, best_f_val = busqueda_aleatoria_nd(f_vec, bounds, num_iter_random, mode=modo, tol=tol)
            tipo_emoji = "📉" if modo == "min" else "📈"
            st.success(f"{tipo_emoji} Mejor vector: {best_x_vec}, f = {best_f_val:.8f}")
            opt = best_x_vec
        else:
            df, opt = busqueda_aleatoria(f, a, b, num_iter_random, mode=modo, tol=tol)
            tipo_emoji = "📉" if modo == "min" else "📈"
            st.success(f"{tipo_emoji} Mejor valor encontrado: x = {opt:.8f}, f(x) = {f(opt):.8f}")

    if 'df' in locals() and not df.empty:
        st.subheader("📋 Tabla de Iteraciones")
        st.dataframe(df, use_container_width=True)

        num_iteraciones = len(df)
        last_error = df["Error"].dropna().iloc[-1] if "Error" in df.columns and not df["Error"].dropna().empty else None
    
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Número de iteraciones", num_iteraciones)
        with col2:
            if last_error is not None:
                st.metric("Error final", f"{last_error:.2e}")

        st.subheader("📈 Convergencia del Método")
        fig_conv = graficar_convergencia(df, metodo, tol)
        st.pyplot(fig_conv)

    st.subheader("📊 Gráfica de la Función")

    resultado = None
    if metodo in ["Bisección", "Falsa Posición"]:
        if 'df' in locals() and not df.empty:
            resultado = df.iloc[-1]['xr']
    elif metodo == "Newton-Raphson (raíces)":
        resultado = raiz if 'raiz' in locals() else None
    elif "Newton (" in metodo or "Sección Dorada" in metodo or "Interpolación Cuadrática" in metodo:
        resultado = opt if 'opt' in locals() else None
    elif "Búsqueda Aleatoria" in metodo:
        if "N-D" in metodo:
            resultado = None
        else:
            resultado = opt if 'opt' in locals() else None

    if metodo in metodos_intervalo and "N-D" not in metodo:
        rango_base = abs(b-a)
        margen = max(rango_base * 3, 20)
        x_min, x_max = a - margen, b + margen
    else:
        if "N-D" in metodo:
            if 'bounds' in locals():
                x_min, x_max = bounds[0]
            else:
                x_min, x_max = -10, 10
        else:
            if resultado is not None:
                centro = resultado
            else:
                centro = x0
            margen = 25.0
            x_min, x_max = centro - margen, centro + margen

    if "N-D" in metodo:
        dim_plot = len(bounds)
        if dim_plot == 2:
            # Gráfica de superficie 3D
            f_vec = crear_funcion_nd(funcion_str, 2)
            fig3d = graficar_superficie_2d(f_vec, funcion_str, bounds, df)
            st.pyplot(fig3d)
            
            # Mapa de puntos evaluados
            if 'opt' in locals():
                fig_mapa = graficar_mapa_puntos_2d(df, bounds, opt)
                if fig_mapa:
                    st.subheader("🗺️ Mapa de Puntos Evaluados")
                    st.pyplot(fig_mapa)
        elif dim_plot == 3:
            # Mapa de puntos evaluados en 3D
            if 'opt' in locals():
                fig_mapa_3d = graficar_mapa_puntos_3d(df, bounds, opt)
                if fig_mapa_3d:
                    st.subheader("🗺️ Mapa de Puntos Evaluados (3D)")
                    st.pyplot(fig_mapa_3d)
        else:
            st.info("Gráficas disponibles solo para dim 2 (superficie + mapa 2D) y 3 (mapa 3D). Para dim > 3, no se grafica la distribución.")
    else:
        x_vals = np.linspace(x_min, x_max, 1000)
        try:
            y_vals = [f(x) for x in x_vals]
            fig, ax = plt.subplots(figsize=(12, 7))
            ax.plot(x_vals, y_vals, label=f"f(x) = {funcion_str}", linewidth=2, color='blue')
            ax.axhline(0, color='black', linestyle='-', alpha=0.3, linewidth=0.8)
            ax.axvline(0, color='black', linestyle='-', alpha=0.3, linewidth=0.8)
            ax.grid(True, alpha=0.3)

            if metodo in metodos_intervalo:
                ax.axvline(a, color='red', linestyle='--', label=f"a = {a}", alpha=0.8, linewidth=2)
                ax.axvline(b, color='green', linestyle='--', label=f"b = {b}", alpha=0.8, linewidth=2)

                y_min, y_max = min(y_vals), max(y_vals)
                ax.fill_betweenx([y_min, y_max], a, b, alpha=0.15, color='yellow', 
                            label='Intervalo de búsqueda')

            if metodo in metodos_newton:
                ax.axvline(x0, color='orange', linestyle='--', label=f"x₀ = {x0}", alpha=0.8, linewidth=2)
                ax.scatter([x0], [f(x0)], color='orange', s=100, zorder=5, 
                        label=f"Punto inicial: ({x0:.4f}, {f(x0):.4f})")

            if resultado is not None:
                if "raíces" in metodo.lower():
                    ax.scatter([resultado], [f(resultado)], color='green', s=120, zorder=6, 
                            label=f"Raíz: x = {resultado:.6f}")

                    ax.plot([resultado, resultado], [0, f(resultado)], 'g--', alpha=0.7, linewidth=2)
                    ax.plot([x_min, resultado], [f(resultado), f(resultado)], 'g--', alpha=0.5, linewidth=1)
                else:
                    punto_tipo = "Mínimo" if "mínimo" in metodo else "Máximo"
                    color_punto = 'red' if "mínimo" in metodo else 'purple'
                    ax.scatter([resultado], [f(resultado)], color=color_punto, s=120, zorder=6,
                            label=f"{punto_tipo}: ({resultado:.6f}, {f(resultado):.6f})")

                    if "Newton" in metodo and 'df' in locals() and not df.empty:
                        derivada = df.iloc[-1].get("f'(x)", None)
                        if derivada is not None:
                            offset_x = (x_max - x_min) * 0.1
                            offset_y = (max(y_vals) - min(y_vals)) * 0.1
                            ax.annotate(f"f'(x) = {derivada:.2e}", 
                                    xy=(resultado, f(resultado)),
                                    xytext=(resultado + offset_x, f(resultado) + offset_y),
                                    arrowprops=dict(arrowstyle="->", color="gray", alpha=0.7),
                                    fontsize=10, bbox=dict(boxstyle="round,pad=0.3", 
                                                            facecolor="white", alpha=0.8))

            ax.text(0.02, 0.98, f"Rango: [{x_min:.1f}, {x_max:.1f}]", 
                    transform=ax.transAxes, fontsize=10, 
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7),
                    verticalalignment='top')

            ax.set_title(f"Gráfica de f(x) = {funcion_str}", fontsize=16, fontweight='bold')
            ax.set_xlabel("x", fontsize=14)
            ax.set_ylabel("f(x)", fontsize=14)
            ax.legend(fontsize=11, loc='best')

            plt.tight_layout()
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Error al graficar: {str(e)}")