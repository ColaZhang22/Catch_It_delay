"""Plot test metrics vs. observation delay steps (n)."""
import matplotlib.pyplot as plt

n = [0, 3, 5, 8, 10]
mean_rewards = [492.9375, 388.734, 196.7181, 156.3615, 86.0764]
mean_lengths = [59.2, 54.083, 47.4479, 44.0245, 37.7360]
mean_success = [0.7625, 0.61418, 0.34765, 0.27944, 0.08151]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

panels = [
    (axes[0], mean_rewards, "Mean Rewards", "tab:blue"),
    (axes[1], mean_lengths, "Mean Lengths", "tab:green"),
    (axes[2], mean_success, "Mean Success Rate", "tab:red"),
]

for ax, y, title, color in panels:
    ax.plot(n, y, "o-", color=color, linewidth=2, markersize=7)
    for xi, yi in zip(n, y):
        ax.annotate(f"{yi:.3g}", (xi, yi), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xlabel("Observation Delay Steps (n)")
    ax.set_ylabel(title)
    ax.set_title(f"{title} vs. Delay")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(n)

fig.suptitle("Catching Performance Degradation under Observation Delay",
             fontsize=14, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.96])

out_path = "delay_results.png"
fig.savefig(out_path, dpi=150)
print(f"Saved figure to {out_path}")
