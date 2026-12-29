"""Генератор научных графиков для главы 4 ВКР (matplotlib, высокое разрешение 300 DPI).

Читает реальные результаты из CSV/JSON файлов в backend/benchmarks/:
- lexical_index_benchmark.json
- statistical_corpora_results.json
- hybrid_ablation_pareto.json

Сохраняет графики в backend/figures/.
"""

from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_DIR = os.path.join(BACKEND_DIR, "benchmarks")
FIG_DIR = os.path.join(BACKEND_DIR, "figures")


def setup_style():
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["axes.edgecolor"] = "#CCCCCC"


def plot_fig1_index_benchmark():
    path = os.path.join(BENCH_DIR, "lexical_index_benchmark.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    labels = [
        "Вагнер-Фишер\n(1.54M слов)",
        "BK-Tree\n(100k слов)",
        "SymSpell\n(100k слов)",
        "SymSpell\n(1.47M слов)",
    ]
    speeds = [r["avg_ms_per_word"] for r in data]
    accs = [r["top1_acc"] * 100 for r in data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = ["#8E9AAF", "#F4A261", "#2A9D8F", "#1E3A63"]

    bars1 = ax1.bar(labels, speeds, color=colors)
    ax1.set_yscale("log")
    ax1.set_ylabel("Среднее время поиска, мс/слово (лог. шкала)")
    ax1.set_title("Скорость поиска кандидатов (меньше — лучше)")
    for b, v in zip(bars1, speeds):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.1f} мс", ha="center", va="bottom", fontsize=9)
    ax1.set_ylim(top=max(speeds) * 3.0)

    bars2 = ax2.bar(labels, accs, color=colors)
    ax2.set_ylabel("Точность Top-1, %")
    ax2.set_title("Точность исправления Top-1 (выше — лучше)")
    ax2.set_ylim(75, 106)
    for b, v in zip(bars2, accs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Сравнение алгоритмов и структур поиска кандидатов", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig1_index_speed_vs_accuracy.png")
    plt.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


def plot_fig2_corpora_f05():
    path = os.path.join(BENCH_DIR, "statistical_corpora_results.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    # Группируем по базовому названию датасета (убираем '(n=100)')
    ds_order = [
        "MultidomainGold_Strategic",
        "MultidomainGold_News",
        "RUSpellRU_500",
        "SynTagRus_Synthetic_200",
    ]
    ds_titles = [
        "Стратег.\nдокументы",
        "Новости\n(Multidomain)",
        "RUSpellRU\n(реал. опечатки)",
        "SynTagRus\n(синт. + грамм.)",
    ]
    modes = [
        "Baseline (Wagner-Fischer)",
        "Fast (SymSpell + Weighted DL)",
        "Stats (SymSpell + Kneser-Ney + pymorphy3)",
    ]
    mode_colors = ["#8E9AAF", "#2A9D8F", "#1E3A63"]

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    width = 0.25
    x = list(range(len(ds_order)))

    for m_idx, (m_name, col) in enumerate(zip(modes, mode_colors)):
        vals = []
        for ds in ds_order:
            match = [r for r in data if r["mode"] == m_name and r["dataset"].startswith(ds)]
            vals.append(match[0]["f0_5"] * 100 if match else 0.0)
        xs = [xi + (m_idx - 1) * width for xi in x]
        bars = ax.bar(xs, vals, width=width, label=m_name, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(ds_titles)
    ax.set_ylabel("Метрика F₀.₅, %")
    ax.set_ylim(0, 102)
    ax.set_title("Качество статистических режимов (F₀.₅) на реальных и синтетических корпусах")
    ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig2_corpora_f05_comparison.png")
    plt.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


def plot_fig3_pareto_and_fig4_ablation():
    path = os.path.join(BENCH_DIR, "hybrid_ablation_pareto.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    # Fig 3: Парето-фронт (F0.5 vs Latency ms/1k words)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))

    hybrids = [r for r in data if r["system"].startswith("Hybrid (")]
    hybrids_sorted = sorted(hybrids, key=lambda r: r["ms_per_1k_words"])

    if hybrids_sorted:
        xs_h = [r["ms_per_1k_words"] for r in hybrids_sorted]
        ys_h = [r["f0_5"] * 100 for r in hybrids_sorted]
        ax.plot(xs_h, ys_h, "-o", color="#1E3A63", linewidth=2, markersize=7, label="Гибридный маршрутизатор (свип порога τ)")
        offsets = {
            "tau=99.0": (-14, -34),
            "tau=2.0": (-20, 12),
            "tau=1.4": (8, 10),
            "tau=1.0": (-68, -28),
            "tau=0.75": (8, 10),
            "tau=0.6": (-56, -28),
            "tau=0.4": (12, 10),
            "tau=0.0": (-28, -30),
        }
        for r in hybrids_sorted:
            tau_lbl = r["system"].replace("Hybrid (", "").replace(")", "")
            dx, dy = offsets.get(tau_lbl, (6, 6))
            ax.annotate(
                f"{tau_lbl}\n({r['routed_pct']}% LLM)",
                (r["ms_per_1k_words"], r["f0_5"] * 100),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=7.8,
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6),
            )

    specials = [
        ("Baseline (Wagner-Fischer)", "#8E9AAF", "s"),
        ("Fast (SymSpell + Weighted DL)", "#2A9D8F", "^"),
        ("Stats (SymSpell + KN + pymorphy3)", "#E9C46A", "D"),
        ("Pure LLM (+ Diff-барьер)", "#E76F51", "P"),
    ]
    for sys_name, col, marker in specials:
        m = [r for r in data if r["system"] == sys_name]
        if m:
            r = m[0]
            ax.scatter([r["ms_per_1k_words"]], [r["f0_5"] * 100], color=col, marker=marker, s=110, zorder=5, label=sys_name)

    ax.set_xscale("log")
    ax.set_xlim(1100, 520000)
    ax.set_ylim(24, 83)
    ax.set_xlabel("Время обработки на 1000 слов, мс (лог. шкала)")
    ax.set_ylabel("Итоговое качество F₀.₅, %")
    ax.set_title("Парето-оптимизация гибридного маршрутизатора на Gramota-Eval-80")
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.95)
    plt.tight_layout()
    out3 = os.path.join(FIG_DIR, "fig3_pareto_frontier.png")
    plt.savefig(out3, dpi=300)
    plt.close(fig)
    print("Saved:", out3)

    # Fig 4: Ablation P / R / F0.5 (особенно роль Diff-барьера)
    ablation_systems = [
        ("Baseline (Wagner-Fischer)", "Базовый\nВагнер-Фишер"),
        ("Fast (SymSpell + Weighted DL)", "Fast\n(SymSpell)"),
        ("Stats (SymSpell + KN + pymorphy3)", "Stats\n(+KN+Morph)"),
        ("Pure LLM (без Diff-барьера)", "Pure LLM\n(без Diff)"),
        ("Pure LLM (мягкий Diff)", "Pure LLM\n(мягк. Diff)"),
        ("Pure LLM (+ Diff-барьер)", "Pure LLM\n(строг. Diff)"),
        ("Hybrid (tau=0.75)", "Гибрид\n(τ=0.75)"),
        ("Hybrid (tau=2.0)", "Гибрид\n(τ=2.0)"),
    ]
    present = [(s, lbl) for s, lbl in ablation_systems if any(r["system"] == s for r in data)]
    if present:
        fig, ax = plt.subplots(figsize=(10.5, 5.0))
        x = list(range(len(present)))
        w = 0.25
        p_vals = [next(r for r in data if r["system"] == s)["precision"] * 100 for s, _ in present]
        r_vals = [next(r for r in data if r["system"] == s)["recall"] * 100 for s, _ in present]
        f_vals = [next(r for r in data if r["system"] == s)["f0_5"] * 100 for s, _ in present]

        b1 = ax.bar([xi - w for xi in x], p_vals, width=w, label="Precision (%)", color="#2A9D8F")
        b2 = ax.bar(x, r_vals, width=w, label="Recall (%)", color="#F4A261")
        b3 = ax.bar([xi + w for xi in x], f_vals, width=w, label="F₀.₅ (%)", color="#1E3A63")

        for bars in (b1, b2, b3):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in present])
        ax.set_ylim(0, 108)
        ax.set_ylabel("Значение метрики, %")
        ax.set_title("Ablation Study на Gramota-Eval-80 и вклад анти-галлюцинационного Diff-барьера")
        ax.legend(loc="upper right")
        plt.tight_layout()
        out4 = os.path.join(FIG_DIR, "fig4_guardrails_ablation.png")
        plt.savefig(out4, dpi=300)
        plt.close(fig)
        print("Saved:", out4)


def plot_fig5_multimodel_comparison():
    import json
    import numpy as np
    import matplotlib.pyplot as plt

    json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "multimodel_study_results.json")
    if not os.path.exists(json_path):
        print(f"Пропуск fig5: не найден {json_path}")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        rows = json.load(f)

    by_sys = {r["system"]: r for r in rows}
    stats_row = next((r for r in rows if r["family"] == "statistical"), None)
    models = [
        ("sage-fredt5-95m", "SAGE FredT5\n(95M CPU)", "#0f766e", "o"),
        ("qwen2.5:1.5b", "Qwen 2.5\n(1.5B)", "#2563eb", "s"),
        ("gemma2:2b", "Gemma 2\n(2B)", "#9333ea", "^"),
        ("qwen2.5:3b", "Qwen 2.5\n(3B)", "#d97706", "D"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=220)
    fig.patch.set_facecolor("white")

    # (a) Raw vs Diff vs Hybrid (tau=0.75) grouped bar chart
    x = np.arange(len(models))
    width = 0.25
    raw_vals = [by_sys[f"Raw {m}"]["f0_5"] for m, _, _, _ in models]
    diff_vals = [by_sys[f"Diff {m}"]["f0_5"] for m, _, _, _ in models]
    hyb_vals = [by_sys[f"Hybrid+{m} (tau=0.75)"]["f0_5"] for m, _, _, _ in models]

    b1 = ax1.bar(x - width, raw_vals, width, label="Без Diff-барьера (Raw)", color="#dc2626", alpha=0.85)
    b2 = ax1.bar(x, diff_vals, width, label="+ Строгий Diff-барьер", color="#f59e0b", alpha=0.9)
    b3 = ax1.bar(x + width, hyb_vals, width, label="Гибрид (Stats v2 + модель, τ=0.75)", color="#16a34a", alpha=0.92)

    if stats_row:
        ax1.axhline(
            stats_row["f0_5"],
            color="#334155",
            linestyle="--",
            linewidth=1.5,
            label=f"Только статистика v2 (F0.5 = {stats_row['f0_5']:.3f})",
        )

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#1e293b",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _, _ in models], fontsize=9)
    ax1.set_ylim(0, 0.98)
    ax1.set_ylabel("F0.5-мера (Gramota-Eval-80)")
    ax1.set_title("(а) Влияние Diff-барьера и гибридизации", fontsize=10.5, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True)

    # (b) Speed vs F0.5 Pareto curves across tau thresholds (log x axis)
    taus = ["0.0", "0.75", "1.4", "2.0"]
    for m, short_lbl, color, marker in models:
        xs = [by_sys[f"Hybrid+{m} (tau={t})"]["ms_per_1k_words"] / 1000.0 for t in taus]
        ys = [by_sys[f"Hybrid+{m} (tau={t})"]["f0_5"] for t in taus]
        clean_lbl = short_lbl.replace("\n", " ")
        ax2.plot(xs, ys, marker=marker, color=color, linewidth=1.9, markersize=6.5, label=clean_lbl)

    if stats_row:
        sx = stats_row["ms_per_1k_words"] / 1000.0
        sy = stats_row["f0_5"]
        ax2.scatter([sx], [sy], color="#0f172a", marker="*", s=160, zorder=6, label="Stats v2 (без нейросети)")
        ax2.annotate(
            f"Stats v2\n({sx:.2f} с, {sy:.3f})",
            xy=(sx, sy),
            xytext=(10, -24),
            textcoords="offset points",
            fontsize=8.0,
            color="#0f172a",
            fontweight="bold",
        )

    # Annotate key points for SAGE clearly without crowding
    sage_075 = by_sys["Hybrid+sage-fredt5-95m (tau=0.75)"]
    ax2.annotate(
        f"SAGE τ=0.75\n({sage_075['ms_per_1k_words']/1000:.1f} с, {sage_075['f0_5']:.3f})",
        xy=(sage_075["ms_per_1k_words"] / 1000.0, sage_075["f0_5"]),
        xytext=(-10, 14),
        textcoords="offset points",
        fontsize=8.0,
        color="#0f766e",
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#0f766e", lw=0.8),
    )

    sage_00 = by_sys["Hybrid+sage-fredt5-95m (tau=0.0)"]
    ax2.annotate(
        f"SAGE τ=0\n({sage_00['ms_per_1k_words']/1000:.1f} с, {sage_00['f0_5']:.3f})",
        xy=(sage_00["ms_per_1k_words"] / 1000.0, sage_00["f0_5"]),
        xytext=(12, 8),
        textcoords="offset points",
        fontsize=7.8,
        color="#0f766e",
        arrowprops=dict(arrowstyle="-", color="#0f766e", lw=0.8),
    )

    ax2.set_xscale("log")
    ax2.set_xlabel("Время обработки 1000 слов, с (лог. шкала)")
    ax2.set_ylabel("F0.5-мера")
    ax2.set_ylim(0.62, 0.785)
    ax2.set_xlim(0.7, 700)
    ax2.set_title("(б) Компромисс «скорость — F0.5» (пороги τ ∈ {2.0, 1.4, 0.75, 0})", fontsize=10.5, fontweight="bold", pad=10)
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True)

    fig.tight_layout(pad=1.6)
    out_path = os.path.join(FIG_DIR, "fig5_multimodel_comparison.png")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено: {out_path}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_style()
    plot_fig1_index_benchmark()
    plot_fig2_corpora_f05()
    plot_fig3_pareto_and_fig4_ablation()
    plot_fig5_multimodel_comparison()


if __name__ == "__main__":
    main()
