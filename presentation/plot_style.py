"""Typography, prediction-time colors and SVG export for presentation graphics."""

import matplotlib.pyplot as plt

PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "text.color": "#23373b",
    "axes.labelcolor": "#23373b",
    "xtick.color": "#23373b",
    "ytick.color": "#23373b",
    "figure.facecolor": "#fafafa",
    "axes.facecolor": "#fafafa",
    "svg.fonttype": "none",
}

ENROLLMENT = "#6a45a0"
FIRST_SEMESTER = "#00685d"


def save_slide_svg(figure, path):
    with plt.rc_context({"svg.hashsalt": path.stem}):
        figure.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
