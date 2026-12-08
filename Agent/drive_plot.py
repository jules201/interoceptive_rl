"""
Drive function of homeostatic RL:  D(h) = (|h* - h|^n)^(1/m)
Reward for one stat:               r_t = D(h_t) - D(h_{t+1})

Two example steps are drawn:
  * h_t -> h_{t+1} towards h*     : drive goes DOWN, so r > 0 (reward)
  * h_t -> h_{t+1} away from h*   : drive goes UP,   so r < 0 (punishment)
"""
import numpy as np
import matplotlib.pyplot as plt

# ---- parameters (change these freely) ----
H_STAR = 1.0        # set point h*
N_EXP = 4           # exponent n inside the deviation
M_ROOT = 2          # root m
H_MIN, H_MAX = -1.4, 3.0
STEP_REWARD = (-0.3, 0.5)    # (h_t, h_{t+1}): moves towards h*
STEP_PUNISH = (1.5, 2.3)     # (h_t, h_{t+1}): moves away from h*

# ---- colours ----
BG = "#F8F6F2"      # background
#PLOT = "#7D3928"    # line, axes, text, arrows
#STAR = "#6B7F3A"    # marking of h* on the x axis

PLOT = "#6B7F3A"    # line, axes, text, arrows
STAR = "#7D3928"    # marking of h* on the x axis

def drive(h, h_star=H_STAR, n=N_EXP, m=M_ROOT):
    """D(h) = (|h* - h|^n)^(1/m)"""
    return (np.abs(h_star - h) ** n) ** (1.0 / m)


def draw_step(ax, h0, h1, bracket_x, label, rad, text_xy, step_label):
    """Draw one example step h0 -> h1 with its drive change and reward sign."""
    d0, d1 = drive(h0), drive(h1)
    guide = dict(color=PLOT, lw=1.2, ls=":", alpha=0.7, zorder=1)
    for h, d in ((h0, d0), (h1, d1)):
        ax.plot([h, h], [0, d], **guide)                    # down to the x axis
        ax.plot([h, bracket_x], [d, d], **guide)            # across to the bracket
        ax.annotate(rf"$h_{{t}}$" if h == h0 else rf"$h_{{t+1}}$", (h, 0), xytext=(0, -24),
                    textcoords="offset points", ha="center", color=PLOT, fontsize=14)
    ax.plot([h0, h1], [d0, d1], marker="o", ms=9, ls="none", color=PLOT, zorder=6)

    # arrow along the step
    ax.annotate("", xy=(h1, d1), xytext=(h0, d0),
                arrowprops=dict(arrowstyle="-|>", color=PLOT, lw=2.5, shrinkA=8, shrinkB=10,
                                mutation_scale=22, connectionstyle=f"arc3,rad={rad}"), zorder=6)
    ax.text(*text_xy, step_label, color=PLOT, fontsize=12, style="italic", ha="center", va="bottom")

    # bracket: points in the direction the drive changes (down = reduction, up = increase)
    ax.annotate("", xy=(bracket_x, d1), xytext=(bracket_x, d0),
                arrowprops=dict(arrowstyle="-|>", color=PLOT, lw=2.2, shrinkA=0, shrinkB=0,
                                mutation_scale=18), zorder=6)
    side = -1 if bracket_x < h0 and bracket_x < h1 else 1
    ax.text(bracket_x + side * 0.1, (d0 + d1) / 2, label, color=PLOT, fontsize=15,
            ha="right" if side < 0 else "left", va="center")


h = np.linspace(H_MIN, H_MAX, 500)
fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=BG)
ax.set_facecolor(BG)

# drive curve
ax.plot(h, drive(h), color=PLOT, lw=3, zorder=3)

# ---- h* on the x axis ----
ax.axvline(H_STAR, ymax=0.5, color=STAR, lw=1.5, ls="--", zorder=1)
ax.plot([H_STAR], [0], marker="o", ms=11, color=STAR, clip_on=False, zorder=5)
ax.annotate(r"$h^*$", (H_STAR, 0), xytext=(0, -24), textcoords="offset points",
            ha="center", color=STAR, fontsize=15, fontweight="bold")

# ---- the two example steps ----
h0, h1 = STEP_REWARD
draw_step(ax, h0, h1, bracket_x=h0 - 0.25, label=r"$r>0$", rad=-0.3,
          text_xy=(0.2, 1.4), step_label="eating")
#h0, h1 = STEP_PUNISH
#draw_step(ax, h0, h1, bracket_x=h1 + 0.3, label=r"$r<0$", rad=0.3,
  #        text_xy=(1.55, 1.55), step_label="overeating")

# reward formula in the empty area above the curve
ax.text(0.8, 3.5, r"$r_t = D(h_t) - D(h_{t+1})$", color=PLOT, fontsize=15,
        ha="center", va="center")

# ---- axes ----
ax.set_xlabel("Internal state  $h$", color=PLOT, fontsize=13, labelpad=40)
ax.set_ylabel("Drive  $D(h)$", color=PLOT, fontsize=13)
ax.set_title(rf"$D(h) = \sqrt[{M_ROOT}]{{|h^* - h|^{{{N_EXP}}}}}$", color=PLOT, fontsize=15, pad=18)
ax.set_xlim(H_MIN, H_MAX)
ax.set_ylim(0, 4.4)
ax.set_xticks([])     # no values on the axes
ax.set_yticks([])

for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(PLOT)
    ax.spines[side].set_linewidth(1.5)

# arrowheads at the ends of the axes
ax.plot(1, 0, ">", color=PLOT, ms=11, transform=ax.transAxes, clip_on=False, zorder=7)
ax.plot(0, 1, "^", color=PLOT, ms=11, transform=ax.transAxes, clip_on=False, zorder=7)

fig.tight_layout()
fig.savefig("drive_plot.png", dpi=250, facecolor=BG, bbox_inches="tight")
fig.savefig("drive_plot.pdf", facecolor=BG, bbox_inches="tight")  # vector version for LaTeX
plt.show()



# ---- reward plot ----

h = np.linspace(H_MIN, H_MAX, 500)

# Example transition sizes
REPLENISH = 0.4
DEPLETION = 0.02

# Calculate rewards for each starting internal state
r_replenish = drive(h) - drive(h + REPLENISH)
r_depletion = drive(h) - drive(h - DEPLETION)

fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=BG)
ax.set_facecolor(BG)

# Reward curves
ax.plot(h, r_replenish, color=PLOT, lw=3,
        label="Replenishment")

ax.plot(h, r_depletion, color=STAR, lw=3,
        label="Depletion")

# Zero reward line
ax.axhline(0, color="grey", lw=1.2, ls="--")

# Set point
ax.axvline(H_STAR, color="grey", lw=1.2, ls=":")

ax.text(H_STAR + 0.05, ax.get_ylim()[0] if False else 0.05,
        r"$h^*$", color=STAR, fontsize=13)

ax.set_xlabel("Internal state before transition  $h_t$",
              color=PLOT, fontsize=13)

ax.set_ylabel("Reward  $r_t$", color=PLOT, fontsize=13)

ax.set_title("Reward as a function of internal state",
             color=PLOT, fontsize=15, pad=18)

ax.set_xlim(H_MIN, H_MAX)
ax.legend(frameon=False)

for side in ("top", "right"):
    ax.spines[side].set_visible(False)

for side in ("left", "bottom"):
    ax.spines[side].set_color(PLOT)

ax.tick_params(colors=PLOT)
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig("reward_plot.png", dpi=250, facecolor=BG, bbox_inches="tight")
plt.show()
