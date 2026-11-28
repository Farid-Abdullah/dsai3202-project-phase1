"""Builds the README figures from saved evidence only (no Azure access needed).

    python3 docs/make_figures.py

Phase-1 figures redrawn after the instructor's feedback: labelled y-axes, sorted category bars, conversion axes
from zero, 14-16 Nov marked. Phase-2 figures come from evidence/phase2/training/.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
GAP = ("2019-11-14", "2019-11-17")   # shaded: 14, 15, 16 Nov (end exclusive)
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left"})
eda = json.loads((ROOT / "evidence/eda/eda_summary.json").read_text())


def shade_gap(ax, label=True):
    ax.axvspan(pd.Timestamp(GAP[0]), pd.Timestamp(GAP[1]), color="#f2a600", alpha=0.18, lw=0)
    if label:
        ax.text(pd.Timestamp("2019-11-15 12:00"), ax.get_ylim()[1] * 0.97, "14-16 Nov:\npurchases\nnot logged",
                ha="center", va="top", fontsize=8, color=INK2)


def date_axis(ax):
    ticks = [pd.Timestamp(f"2019-11-{d:02d}") for d in (1, 8, 15, 22, 29)]
    ax.set_xticks(ticks); ax.set_xticklabels([t.strftime("%d Nov") for t in ticks])
    ax.set_xlim(pd.Timestamp("2019-10-31 12:00"), pd.Timestamp("2019-11-30 12:00"))


# ---- 1. daily events: three panels, one y-scale each (no dual axis) -------------------------
d = pd.DataFrame(eda["daily"]); d["event_date"] = pd.to_datetime(d["event_date"])
fig, axes = plt.subplots(3, 1, figsize=(9, 6.6), sharex=True)
for ax, col, color, unit in zip(axes, ["view", "cart", "purchase"], [BLUE, ORANGE, AQUA],
                                ["millions", "thousands", "thousands"]):
    scale = 1e6 if unit == "millions" else 1e3
    ax.plot(d["event_date"], d[col] / scale, color=color, lw=2, marker="o", ms=3)
    ax.set_ylim(0, (d[col] / scale).max() * 1.15)
    ax.set_ylabel(f"{col} events\n({unit} per day)")
    shade_gap(ax, label=(col == "purchase"))
axes[0].set_title("Daily events, November 2019 (published silver, 67.4M events)")
axes[1].annotate("cart logging steps up on 8 Nov", xy=(pd.Timestamp("2019-11-08"), d.set_index("event_date").loc["2019-11-08", "cart"] / 1e3),
                 xytext=(pd.Timestamp("2019-11-02"), 220), fontsize=8, color=INK2, arrowprops=dict(arrowstyle="->", color=GREY))
date_axis(axes[-1]); axes[-1].set_xlabel("event date (UTC)")
fig.tight_layout(); fig.savefig(OUT / "daily_events.png", dpi=150); plt.close(fig)

# ---- 2. conversion breakdowns: four panels, all from zero ---------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
c = pd.DataFrame(eda["conv_by_category"]).sort_values("conv_rate")
ax = axes[0, 0]
ax.barh(c["category_l1"], c["conv_rate"], color=BLUE, height=0.7)
for y, (v, n) in enumerate(zip(c["conv_rate"], c["rows"])):
    ax.text(v + 0.005, y, f"{v:.2f}  (n={n:,})", va="center", fontsize=7.5, color=INK2)
ax.set_xlim(0, 0.6); ax.set_xlabel("cart-to-purchase rate"); ax.set_title("By top-level category (sorted)")
ax.grid(axis="y", visible=False)
h = pd.DataFrame(eda["conv_by_hour_utc"]); ax = axes[0, 1]
ax.plot(h["hour_utc"], h["conv_rate"], color=BLUE, lw=2, marker="o", ms=4)
ax.set_ylim(0, 0.5); ax.set_xticks(range(0, 24, 3)); ax.set_xlabel("hour of cart (UTC)")
ax.set_ylabel("cart-to-purchase rate"); ax.set_title("By hour of day")
dd = pd.DataFrame(eda["conv_by_day"]); dd["cart_date"] = pd.to_datetime(dd["cart_date"]); ax = axes[1, 0]
ax.plot(dd["cart_date"], dd["conv_rate"], color=BLUE, lw=2, marker="o", ms=3)
ax.set_ylim(0, 0.65); ax.set_ylabel("cart-to-purchase rate"); ax.set_title("By cart date")
shade_gap(ax); date_axis(ax); ax.set_xlabel("cart date (UTC)")
v = pd.DataFrame(eda["conv_by_views_before"]); ax = axes[1, 1]
ax.plot(v["views_before_capped_20"], v["conv_rate"], color=BLUE, lw=2, marker="o", ms=4)
ax.set_ylim(0, 0.5); ax.set_xticks(range(0, 21, 2)); ax.set_xlabel("views earlier in the session (20 = 20 or more)")
ax.set_ylabel("cart-to-purchase rate"); ax.set_title("By views before the cart")
fig.suptitle(f"Target: purchase after the first cart (2,053,770 rows, {eda['target']['positive_rate']:.1%} purchased)",
             x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "conversion_breakdowns.png", dpi=150); plt.close(fig)

# ---- 3. Phase 2: model comparison on the untouched test days ------------------------------
m = json.loads((ROOT / "evidence/phase2/training/metrics.json").read_text())["results"]
names = [("majority_class", "Majority class"), ("baseline_product_rate", "Baseline: product rate (Phase 0)"),
         ("logistic_regression", "Logistic regression (reference)"), ("xgboost", "XGBoost (selected)")]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True)
for ax, metric, title in zip(axes, ["roc_auc", "pr_auc"], ["ROC-AUC", "PR-AUC"]):
    vals = [m[k]["test"][metric] for k, _ in names]
    colors = [GREY, ORANGE, GREY, BLUE]
    ax.barh([n for _, n in names], vals, color=colors, height=0.62)
    for y, val in enumerate(vals):
        ax.text(val + 0.01, y, f"{val:.3f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1); ax.set_xlabel(f"test {title} (25-30 Nov, 318,147 carts)"); ax.set_title(title)
    ax.grid(axis="y", visible=False)
axes[1].axvline(m["xgboost"]["test"]["positive_rate"], color=GREY, ls=":", lw=1)
axes[1].text(m["xgboost"]["test"]["positive_rate"] + 0.01, -0.45, "share purchased", fontsize=7.5, color=INK2)
fig.tight_layout(); fig.savefig(OUT / "test_model_comparison.png", dpi=150); plt.close(fig)

# ---- 4. Phase 2: per test day ---------------------------------------------------------------
p = pd.read_csv(ROOT / "evidence/phase2/training/per_day_test.csv"); p["cart_date"] = pd.to_datetime(p["cart_date"])
fig, ax = plt.subplots(figsize=(9, 3.6))
x = range(len(p)); w = 0.38
ax.bar([i - w / 2 for i in x], p["baseline_auc"], w - 0.02, color=ORANGE, label="Baseline: product rate")
ax.bar([i + w / 2 for i in x], p["xgb_auc"], w - 0.02, color=BLUE, label="XGBoost")
for i, r in p.iterrows():
    ax.text(i + w / 2, r["xgb_auc"] + 0.012, f"+{r['auc_gain']:.3f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(list(x)); ax.set_xticklabels([d.strftime("%a %d Nov") + ("\nBlack Friday" if d.day == 29 else "") for d in p["cart_date"]])
ax.set_ylim(0, 0.9); ax.set_ylabel("test ROC-AUC"); ax.axhline(0.5, color=GREY, ls=":", lw=1)
ax.text(-0.6, 0.51, "chance", fontsize=7.5, color=INK2, ha="left")
ax.set_title("Gain over the baseline on every test day (label = AUC gain)"); ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=8.5, bbox_to_anchor=(0, 1.0))
fig.tight_layout(); fig.savefig(OUT / "test_auc_by_day.png", dpi=150); plt.close(fig)

# ---- 5. Phase 2: error slices ----------------------------------------------------------------
s = pd.read_csv(ROOT / "evidence/phase2/training/slices_test.csv")
s["label"] = s["slice"].str.replace(r" \(.*\)", "", regex=True).str.replace("_", " ") + s["rows"].map(lambda n: f"  (n={n:,})")
s = s.iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.hlines(s["label"], s["baseline_auc"], s["xgb_auc"], color="#dddddd", lw=2)
ax.scatter(s["baseline_auc"], s["label"], color=ORANGE, s=42, zorder=3, label="Baseline: product rate", edgecolor="white", linewidth=1.5)
ax.scatter(s["xgb_auc"], s["label"], color=BLUE, s=42, zorder=3, label="XGBoost", edgecolor="white", linewidth=1.5)
ax.set_xlim(0.45, 0.9); ax.set_xlabel("test ROC-AUC within the slice (axis starts at 0.45)")
ax.axvline(0.5, color=GREY, ls=":", lw=1)
ax.set_title("Error slices on the test days: new users are the weak spot"); ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "test_slices.png", dpi=150); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
