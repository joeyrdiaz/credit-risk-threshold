import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _bins(y, p, n=10):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    xs, ys = [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            xs.append(p[m].mean()); ys.append(y[m].mean())
    return xs, ys


def plot_calibration(y, probs, path):
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=150)
    mx = max(float(np.quantile(p, 0.995)) for p in probs.values())
    ax.plot([0, mx], [0, mx], "--", color="grey", lw=1, label="perfect")
    for name, p in probs.items():
        xs, ys = _bins(np.asarray(y), np.asarray(p))
        ax.plot(xs, ys, "o-", ms=4, label=name)
    ax.set_xlabel("Predicted default probability (decile mean)")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration on 2015 test loans")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_cost_curve(sweep, t_star, t_theory, approve_all_value, path):
    fig, ax1 = plt.subplots(figsize=(7, 5), dpi=150)
    ax1.plot(sweep["threshold"], sweep["net_value"] / 1e6, color="tab:blue", label="net value of approved book")
    ax1.axhline(approve_all_value / 1e6, color="tab:blue", ls=":", lw=1, label="approve everyone")
    ax1.axvline(t_star, color="tab:red", lw=1.2, label=f"chosen threshold {t_star:.3f}")
    ax1.axvline(t_theory, color="tab:orange", ls="--", lw=1, label=f"break even {t_theory:.3f}")
    ax1.set_xlabel("Decline if predicted default probability is at or above")
    ax1.set_ylabel("Net value, $ millions (stated LGD and margin)")
    ax2 = ax1.twinx()
    ax2.plot(sweep["threshold"], sweep["approval_rate"], color="tab:green", alpha=0.7, label="approval rate")
    ax2.set_ylabel("Approval rate"); ax2.set_ylim(0, 1.02)
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right")
    ax1.set_title("Cost versus threshold on 2015 test loans")
    ax1.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
