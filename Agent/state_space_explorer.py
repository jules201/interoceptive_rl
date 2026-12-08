"""
Interactive state-space explorer for a modular homeostatic RL agent.

Requirements:
    pip install matplotlib numpy

Run:
    python state_space_explorer.py

The action values are illustrative placeholders, NOT values from a trained agent.
The sliders select the two internal-state bins; clicking a grid cell selects (x, y).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

# ---------------------------
# Configuration
# ---------------------------
GRID_SIZE = 5
N_BINS = 20
INITIAL_H1 = 5
INITIAL_H2 = 14
INITIAL_X = 2
INITIAL_Y = 2

# Colors
INK = "#243247"
MUTED = "#64748b"
BLUE = "#3976a8"
BLUE_LIGHT = "#eaf2f8"
GREEN = "#4b8b72"
GREEN_LIGHT = "#eaf4ef"
GOLD = "#c18a32"
GOLD_LIGHT = "#fbf3e3"
GRID_LINE = "#cbd5e1"
PANEL = "#f6f8fb"


class StateSpaceExplorer:
    def __init__(self):
        self.x = INITIAL_X
        self.y = INITIAL_Y
        self.h1 = INITIAL_H1
        self.h2 = INITIAL_H2

        self.fig = plt.figure(figsize=(12, 7.2), facecolor="white")
        self.fig.suptitle(
            "Exploring the state space",
            x=0.07, y=0.97, ha="left",
            fontsize=19, fontweight="bold", color=INK
        )
        self.fig.text(
            0.07, 0.925,
            "Change the internal-state bins and select a location to inspect a state.",
            fontsize=11, color=MUTED
        )

        # Main layout
        self.ax_grid = self.fig.add_axes([0.08, 0.27, 0.39, 0.57])
        self.ax_info = self.fig.add_axes([0.54, 0.40, 0.39, 0.44])
        self.ax_info.axis("off")

        # Sliders
        ax_h1 = self.fig.add_axes([0.15, 0.16, 0.28, 0.035])
        ax_h2 = self.fig.add_axes([0.15, 0.095, 0.28, 0.035])
        self.slider_h1 = Slider(
            ax_h1, r"$h_1$ bin", 0, N_BINS - 1,
            valinit=self.h1, valstep=1, color=BLUE
        )
        self.slider_h2 = Slider(
            ax_h2, r"$h_2$ bin", 0, N_BINS - 1,
            valinit=self.h2, valstep=1, color=GREEN
        )
        self.slider_h1.on_changed(self.on_slider_change)
        self.slider_h2.on_changed(self.on_slider_change)

        # Reset button
        ax_reset = self.fig.add_axes([0.54, 0.15, 0.12, 0.055])
        self.reset_button = Button(
            ax_reset, "Reset", color="#edf1f5", hovercolor="#dce5ed"
        )
        self.reset_button.on_clicked(self.reset)

        self.action_names = ["Up", "Down", "Left", "Right", "Wait"]

        self.draw_grid()
        self.draw_info()

        self.fig.text(
            0.07, 0.035,
            r"Per sub-agent: $Q_i(x,y,h_1,h_2,a)$"
            r"     |     State count:  $5\times5\times20\times20=10{,}000$",
            fontsize=11, color=INK
        )
        self.fig.text(
            0.93, 0.035, "Illustrative action values",
            fontsize=8.5, color=MUTED, ha="right"
        )

        self.fig.canvas.mpl_connect("button_press_event", self.on_grid_click)

    def illustrative_action_values(self):
        """Deterministic example values, solely to demonstrate the display."""
        values = []
        for i in range(5):
            v = (
                0.10
                + 0.65 * np.sin(
                    (self.x + 1) * 1.3
                    + (self.y + 1) * 0.7
                    + (self.h1 + 1) * 0.23
                    + (self.h2 + 1) * 0.31
                    + i * 1.17
                )
            )
            values.append(v)
        return np.asarray(values)

    def draw_grid(self):
        self.ax_grid.clear()
        ax = self.ax_grid
        ax.set_xlim(-0.5, GRID_SIZE - 0.5)
        ax.set_ylim(GRID_SIZE - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.set_xticks(range(GRID_SIZE))
        ax.set_yticks(range(GRID_SIZE))
        ax.set_xlabel("x (horizontal position)", color=MUTED, labelpad=8)
        ax.set_ylabel("y (vertical position)", color=MUTED, labelpad=8)
        ax.set_title(
            f"Location slice at  h₁ = {self.h1},  h₂ = {self.h2}",
            loc="left", fontsize=12, color=INK, fontweight="bold", pad=12
        )
        ax.tick_params(colors=MUTED)
        ax.set_xticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, GRID_SIZE, 1), minor=True)
        ax.grid(which="minor", color=GRID_LINE, linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for yy in range(GRID_SIZE):
            for xx in range(GRID_SIZE):
                if (xx, yy) == (self.x, self.y):
                    face, edge, lw = BLUE_LIGHT, BLUE, 2.8
                elif (xx, yy) == (0, 0):
                    face, edge, lw = GREEN_LIGHT, GREEN, 1.8
                elif (xx, yy) == (GRID_SIZE - 1, GRID_SIZE - 1):
                    face, edge, lw = GOLD_LIGHT, GOLD, 1.8
                else:
                    face, edge, lw = "white", GRID_LINE, 0.8

                rect = plt.Rectangle(
                    (xx - 0.5, yy - 0.5), 1, 1,
                    facecolor=face, edgecolor=edge, linewidth=lw,
                    zorder=2
                )
                ax.add_patch(rect)

                if (xx, yy) == (0, 0):
                    label, color = "◆", GREEN
                elif (xx, yy) == (GRID_SIZE - 1, GRID_SIZE - 1):
                    label, color = "●", GOLD
                elif (xx, yy) == (self.x, self.y):
                    label, color = "●", BLUE
                else:
                    label, color = "", MUTED

                if label:
                    ax.text(xx, yy, label, ha="center", va="center",
                            fontsize=17, color=color, zorder=3)

        ax.text(
            0.0, -0.13,
            "◆ Resource 1     ● Resource 2     Blue outline = selected location",
            transform=ax.transAxes, fontsize=8.5, color=MUTED,
            va="top"
        )
        self.fig.canvas.draw_idle()

    def draw_info(self):
        ax = self.ax_info
        ax.clear()
        ax.axis("off")

        ax.text(0.0, 0.98, "SELECTED STATE", fontsize=11,
                fontweight="bold", color=INK, va="top")
        ax.text(0.0, 0.84, r"$s_t = (x,y,h_1,h_2)$",
                fontsize=17, color=INK, va="top")
        ax.text(
            0.0, 0.70,
            rf"$s_t = ({self.x},{self.y},{self.h1},{self.h2})$",
            fontsize=17, color=BLUE, va="top"
        )
        ax.text(0.0, 0.54, "Action values", fontsize=11,
                fontweight="bold", color=INK, va="top")

        vals = self.illustrative_action_values()
        y_positions = np.linspace(0.42, 0.08, 5)
        for name, value, yy in zip(self.action_names, vals, y_positions):
            ax.text(0.0, yy, name, fontsize=10, color=MUTED, va="center")
            # Map values to a visible bar length; this is only a display scale.
            width = np.clip((value + 0.6) / 1.4, 0.02, 1.0)
            ax.barh(
                yy, width, left=0.30, height=0.045,
                color=BLUE, alpha=0.85, transform=ax.transAxes
            )
            ax.text(0.30 + width + 0.025, yy, f"{value:.2f}",
                    fontsize=9, color=INK, va="center",
                    transform=ax.transAxes)

        ax.text(
            0.0, -0.03,
            "Values are generated examples, not learned Q-values.",
            fontsize=8.5, color=MUTED, va="top"
        )
        self.fig.canvas.draw_idle()

    def on_slider_change(self, _):
        self.h1 = int(self.slider_h1.val)
        self.h2 = int(self.slider_h2.val)
        self.draw_grid()
        self.draw_info()

    def on_grid_click(self, event):
        if event.inaxes is not self.ax_grid:
            return
        if event.xdata is None or event.ydata is None:
            return
        xx = int(round(event.xdata))
        yy = int(round(event.ydata))
        if 0 <= xx < GRID_SIZE and 0 <= yy < GRID_SIZE:
            self.x, self.y = xx, yy
            self.draw_grid()
            self.draw_info()

    def reset(self, _):
        self.x, self.y = INITIAL_X, INITIAL_Y
        self.slider_h1.reset()
        self.slider_h2.reset()
        self.h1, self.h2 = INITIAL_H1, INITIAL_H2
        self.draw_grid()
        self.draw_info()

    def show(self):
        plt.show()


if __name__ == "__main__":
    explorer = StateSpaceExplorer()
    explorer.show()
