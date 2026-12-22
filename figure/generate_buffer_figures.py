"""Draw the per-rank compute views for one projection in the README."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path


INK = "#17283D"
MUTED = "#526279"
# Fill, outline and emphasis colors for each part of the compute view.
OWNER = ("#E0F3ED", "#83B9AC", "#06634F")
POOL = ("#EEF2FF", "#ADBAE5", "#314DA6")

# Five experts on two ranks. Rank 1 owns expert 2 and rank 0 needs a replica.
EXPERTS, RANKS = 5, 2
SLOTS = (EXPERTS + RANKS - 1) // RANKS
REPLICA = 2
LEFT, WIDTH, HEIGHT = 190, 158, 68
TOP, BOTTOM = 176, 328


def draw_rank(ax, rank, gradients):
    first = rank * EXPERTS // RANKS
    last = (rank + 1) * EXPERTS // RANKS
    local = last - first
    y = TOP if rank == 0 else BOTTOM
    label_y = y + (-56 if rank == 0 else 56)
    ax.text(32, y - 13, f"Rank {rank}", size=15, weight="bold", color=INK, va="center")
    ax.text(32, y + 15, f"{local + SLOTS} rows", size=12, color=MUTED, va="center")

    owner_label = "Local FP32 gradients" if gradients else "Local weights"
    ax.text(LEFT + local * WIDTH / 2, label_y, f"{owner_label}  (L = {local})",
            ha="center", va="center", size=12, weight="bold", color=OWNER[2])
    ax.text(LEFT + (local + SLOTS / 2) * WIDTH, label_y, f"pool.local  (epn = {SLOTS})",
            ha="center", va="center", size=12, weight="bold", color=POOL[2])

    replicas = [None] * SLOTS
    if rank == 0:
        replicas[0] = REPLICA
    for i, expert in enumerate([*range(first, last), *replicas]):
        is_pool = i >= local
        fill, edge, accent = POOL if is_pool else OWNER
        x = LEFT + i * WIDTH
        if expert == REPLICA:
            fill = edge = accent
            accent = "white"
            endpoint = (x + WIDTH / 2, y + (HEIGHT / 2 if rank == 0 else -HEIGHT / 2))
        ax.add_patch(Rectangle((x, y - HEIGHT / 2), WIDTH, HEIGHT,
                               facecolor=fill, edgecolor=edge, linewidth=1.1))
        if expert is None:
            ax.text(x + WIDTH / 2, y, "unused", ha="center", va="center", size=12, color=MUTED)
        else:
            symbol = "W" if not gradients else (r"\Delta g" if is_pool else "g")
            ax.text(x + WIDTH / 2, y, f"${symbol}_{{{expert}}}$",
                    ha="center", va="center", size=17, color=accent)
    return endpoint


def buffer_figure(path, *, gradients):
    fig = plt.figure(figsize=(12, 5.1), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1200), ylim=(510, 0))
    ax.axis("off")

    title = "Gradient reduction" if gradients else "Weight prefetch"
    api = "Buffer.reduce_grad" if gradients else "Buffer.prefetch_weight"
    ax.text(32, 35, title, va="center", size=20, color=INK, weight="bold")
    ax.text(1168, 35, api, va="center", ha="right", family="monospace", size=13, color=MUTED)
    ax.text(32, 76, f"One projection   ·   E = {EXPERTS} experts   ·   R = {RANKS} ranks   ·   "
            f"epn = ceil(E / R) = {SLOTS} replica slots per rank", va="center", size=13, color=INK)

    replica = draw_rank(ax, 0, gradients)
    owner = draw_rank(ax, 1, gradients)
    start, end = (replica, owner) if gradients else (owner, replica)
    middle = (TOP + BOTTOM) / 2
    route = Path([start, (start[0], middle), (end[0], middle), end])
    ax.add_patch(FancyArrowPatch(path=route, arrowstyle="-|>", mutation_scale=17,
                                 linewidth=2, color=INK, zorder=3))
    action = (r"Rank 1 adds $\Delta g_2$ to its local gradient $g_2$." if gradients
              else r"Rank 0 receives a copy of $W_2$ from rank 1.")
    ax.text(replica[0] + 38, middle, action, va="center", size=13, color=INK)

    ax.plot([32, 1168], [420, 420], color="#CFD8E6", linewidth=1)
    ax.text(32, 449, "Each rank registers its own ExpertPool as a symmetric NCCL window. "
            "The compute view has L + epn rows.", va="center", size=12, color=INK)
    reuse = ("Reduction clears the consumed replica slots so the next layer can reuse the pool."
             if gradients else
             "Layers can reuse the same pool once all readers have finished using the current replicas.")
    ax.text(32, 480, reuse, va="center", size=12, color=INK)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def weight_buffer_figure(path):
    buffer_figure(path, gradients=False)


def grad_buffer_figure(path):
    buffer_figure(path, gradients=True)


if __name__ == "__main__":
    weight_buffer_figure("figure/weight_buffer.png")
    grad_buffer_figure("figure/grad_buffer.png")
