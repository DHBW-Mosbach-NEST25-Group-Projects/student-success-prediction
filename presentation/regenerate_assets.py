"""Regenerate the presentation SVGs from frozen data and results."""

from pathlib import Path

import matplotlib


def main():
    matplotlib.use("Agg")

    from . import (
        plot_class_weighting,
        plot_confusion,
        plot_fixed_recall,
        plot_generalization,
        plot_model_comparison,
        plot_outcomes,
    )

    assets = Path(__file__).resolve().parent / "assets"
    assets.mkdir(exist_ok=True)
    plot_outcomes.write_assets(assets)
    plot_generalization.write_assets(assets)
    plot_model_comparison.write_assets(assets)
    plot_confusion.write_assets(assets)
    plot_class_weighting.write_assets(assets)
    plot_fixed_recall.write_assets(assets)


if __name__ == "__main__":
    main()
