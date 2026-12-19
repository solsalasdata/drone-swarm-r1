"""Gráficos de la segunda etapa, con intervalos de confianza del 95%.

    python figuras_mejoras.py

Lee results/mejoras, results/fisica3d y results/ablacion; escribe results/figures/*.png.
- Éxito: intervalo de Wilson. Colisiones y tiempo: media ± 1,96·σ/√n.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swarm.utils import RESULTS_DIR

FIG = os.path.join(RESULTS_DIR, "figures")
COLORS = {"mappo_mapa": "#257de0", "mappo_mapa_tiempo": "#6a4ce2", "mappo_mapa_com_tiempo": "#ee7fac",
          "mappo_mapa_com_tiempo_largo": "#8a8a8a", "mappo_mapa_curriculum": "#c7a1f0",
          "mappo_mapa_tiempo05": "#f2a600", "mappo_mapa_tiempo10": "#3a2a8c", "mappo_mapa_com": "#8fb8ee",
          "mappo_mapa_tiempo_curriculum": "#c7a1f0", "astar": "#f47230", "astar_fijo": "#00b894",
          "ppo_mapa": "#257de0", "ppo": "#8fb8ee"}
LABELS = {"mappo_mapa": "MAPPO + mapa (etapa 1)", "mappo_mapa_tiempo": "+ tiempo (paso −0,3)",
          "mappo_mapa_tiempo05": "+ tiempo (paso −0,5)", "mappo_mapa_tiempo10": "+ tiempo (paso −1,0)",
          "mappo_mapa_com_tiempo": "+ comunicación + tiempo (−0,3)", "mappo_mapa_com_tiempo_largo": "+ com. + tiempo, 3M pasos",
          "mappo_mapa_curriculum": "+ currículum", "mappo_mapa_com": "+ comunicación",
          "mappo_mapa_tiempo_curriculum": "+ tiempo + currículum",
          "astar": "A* reactivo", "astar_fijo": "A* plan fijo", "ppo_mapa": "PPO + mapa", "ppo": "PPO"}


def style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#444444",
                         "ytick.color": "#444444"})


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, min(p, c - h), max(p, c + h)


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def bars(ax, groups, methods, df, col, kind, scale=1.0):
    x = np.arange(len(groups))
    w = 0.82 / len(methods)
    for j, m in enumerate(methods):
        means, lo, hi = [], [], []
        for g in groups:
            d = df[(df.escenario == g) & (df.metodo == m)][col]
            if d.empty:
                means.append(np.nan)
                lo.append(0)
                hi.append(0)
                continue
            if kind == "exito":
                p, a, b = wilson(d.sum(), len(d))
                means.append(100 * p)
                lo.append(100 * (p - a))
                hi.append(100 * (b - p))
            else:
                mu, h = ci(d)
                means.append(mu * scale)
                lo.append(h * scale)
                hi.append(h * scale)
        ax.bar(x + (j - (len(methods) - 1) / 2) * w, means, w * 0.9, yerr=[lo, hi], color=COLORS[m], label=LABELS[m],
               error_kw={"elinewidth": 1, "ecolor": "#555555", "capsize": 2})
    ax.set_xticks(x, groups)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_h2():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "mejoras", "episodios.csv"))
    groups = ["colaborativo", "show_luces", "no_visto_enjambre"]
    methods = [m for m in ["mappo_mapa", "mappo_mapa_tiempo", "mappo_mapa_tiempo05", "mappo_mapa_tiempo10",
                           "mappo_mapa_com_tiempo", "astar", "astar_fijo"] if m in set(df.metodo)]
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 8.6), sharex=True)
    bars(axes[0], groups, methods, df, "exito", "exito")
    axes[0].set_ylabel("Éxito (%)")
    axes[0].axhline(80, color="#999999", lw=1, ls="--")
    axes[0].text(len(groups) - 0.5, 81, "80% (H4)", ha="right", va="bottom", fontsize=8, color="#555555")
    bars(axes[1], groups, methods, df[df.metodo != "astar_fijo"], "colisiones", "media")
    axes[1].set_ylabel("Colisiones por episodio")
    axes[1].text(0.99, 0.95, "A* plan fijo: 48 a 63 (fuera de escala)", transform=axes[1].transAxes, ha="right", va="top", fontsize=8, color="#555555")
    bars(axes[2], groups, methods, df, "tiempo_mision", "media")
    axes[2].set_ylabel("Tiempo de misión (pasos)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(FIG, "mejoras_enjambre.png"), dpi=160)
    plt.close(fig)


def fig_escala():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "mejoras", "episodios.csv"))
    scs = [("colaborativo", 4), ("escala_8", 8), ("escala_16", 16)]
    methods = [m for m in ["mappo_mapa", "mappo_mapa_tiempo", "mappo_mapa_tiempo10", "astar", "astar_fijo"] if m in set(df.metodo)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for m in methods:
        xs, ys = [], {"e": [], "c": [], "t": []}
        for sc, n in scs:
            d = df[(df.escenario == sc) & (df.metodo == m)]
            if d.empty:
                continue
            xs.append(n)
            p, a, b = wilson(d.exito.sum(), len(d))
            ys["e"].append((100 * p, 100 * (p - a), 100 * (b - p)))
            ys["c"].append((*ci(d.colisiones),))
            ys["t"].append((*ci(d.tiempo_mision),))
        if not xs:
            continue
        kw = dict(color=COLORS[m], marker="o", ms=6, lw=2, capsize=3, label=LABELS[m])
        e = np.array(ys["e"])
        axes[0].errorbar(xs, e[:, 0], yerr=[e[:, 1], e[:, 2]], **kw)
        if m != "astar_fijo":
            c = np.array(ys["c"])
            axes[1].errorbar(xs, c[:, 0], yerr=c[:, 1], **kw)
        t = np.array(ys["t"])
        axes[2].errorbar(xs, t[:, 0], yerr=t[:, 1], **kw)
    for ax, lab in zip(axes, ["Éxito (%)", "Colisiones por episodio", "Tiempo de misión (pasos)"], strict=True):
        ax.set_xticks([4, 8, 16])
        ax.set_xlabel("Drones")
        ax.set_ylabel(lab)
        ax.grid(color="#e5e5e5", linewidth=0.8)
    axes[1].text(0.02, 0.97, "A* plan fijo fuera de escala", transform=axes[1].transAxes, va="top", fontsize=8, color="#555555")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(methods), frameon=False, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(FIG, "escalado_enjambre.png"), dpi=160)
    plt.close(fig)


def fig_3d():
    path = os.path.join(RESULTS_DIR, "fisica3d", "episodios.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    scs = [s for s in ["dinamico", "colaborativo", "show_luces"] if s in set(df.escenario)]
    fig, axes = plt.subplots(3, len(scs), figsize=(4.2 * len(scs), 8.4), squeeze=False)
    for j, sc in enumerate(scs):
        g = df[df.escenario == sc]
        winds = sorted(g.viento.unique())
        for m in [m for m in COLORS if m in set(g.metodo) and m != "mappo_mapa_com_tiempo"]:
            d = g[g.metodo == m]
            kw = dict(color=COLORS[m], marker="o", ms=5, lw=2, capsize=3, label=LABELS[m])
            e = np.array([wilson(d[d.viento == w].exito.sum(), (d.viento == w).sum()) for w in winds])
            axes[0, j].errorbar(winds, 100 * e[:, 0], yerr=[100 * (e[:, 0] - e[:, 1]), 100 * (e[:, 2] - e[:, 0])], **kw)
            if m != "astar_fijo" or sc == "dinamico":
                c = np.array([ci(d[d.viento == w].colisiones) for w in winds])
                axes[1, j].errorbar(winds, c[:, 0], yerr=c[:, 1], **kw)
            t = np.array([ci(d[d.viento == w].tiempo_s) for w in winds])
            axes[2, j].errorbar(winds, t[:, 0], yerr=t[:, 1], **kw)
        axes[0, j].set_title(sc, fontsize=11)
        axes[2, j].set_xlabel("Intensidad del viento σ (m/s²)")
        for i in range(3):
            axes[i, j].set_xticks(winds)
            axes[i, j].grid(color="#e5e5e5", linewidth=0.8)
        axes[0, j].legend(frameon=False, fontsize=7.5)
    axes[0, 0].set_ylabel("Éxito (%)")
    axes[1, 0].set_ylabel("Colisiones físicas por episodio")
    axes[2, 0].set_ylabel("Tiempo de misión (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fisica3d.png"), dpi=160)
    plt.close(fig)


def fig_ablacion():
    path = os.path.join(RESULTS_DIR, "ablacion", "por_semilla.csv")
    if not os.path.exists(path):
        return
    ps = pd.read_csv(path)
    names = {"pista_mapa_1dron": "Pista del mapa (1 dron)", "pista_mapa_enjambre": "Pista del mapa (enjambre)",
             "critico_central": "Crítico centralizado", "memoria_1dron": "Memoria de visitas (1 dron)",
             "memoria_enjambre": "Memoria de visitas (enjambre)", "kalman": "Filtro de Kalman",
             "comunicacion": "Comunicación (con recompensa por tiempo)", "recompensa_tiempo": "Recompensa por tiempo (−0,3)",
             "recompensa_tiempo_fuerte": "Recompensa por tiempo (−1,0)"}
    rows = []
    for (comp, sc), g in ps.groupby(["componente", "escenario"], sort=False):
        a = g[g.variante == "completo"].set_index("semilla").exito
        b = g[g.variante == "sin_componente"].set_index("semilla").exito
        diff = 100 * (a - b).dropna()
        rows.append((f"{names.get(comp, comp)} · {sc}", diff.values))
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(rows) + 1.2))
    for k, (_lab, d) in enumerate(rows):
        y = len(rows) - 1 - k
        ax.scatter(d, [y] * len(d), color="#257de0", s=22, alpha=0.75, zorder=3)
        ax.plot([d.mean()], [y], marker="D", color="#191919", ms=6, zorder=4)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=8.5)
    ax.set_xlabel("Aporte al éxito, en puntos porcentuales (modelo completo − modelo sin el componente)")
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax.set_title("Puntos: cada semilla de entrenamiento · rombo: media", fontsize=9, loc="left", color="#444444")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ablacion.png"), dpi=160)
    plt.close(fig)


def main():
    style()
    os.makedirs(FIG, exist_ok=True)
    fig_h2()
    fig_escala()
    fig_3d()
    fig_ablacion()
    print(f"Figuras en {FIG}")


if __name__ == "__main__":
    main()
