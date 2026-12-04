"""Regenerate the presentation-specific SVGs from frozen data and results."""

import matplotlib


def main():
    matplotlib.use("Agg")

    from . import (
        plot_class_weighting,
        plot_fixed_recall,
        plot_generalization,
        plot_model_comparison,
        plot_outcomes,
    )

    plot_outcomes.main()
    plot_generalization.main()
    plot_model_comparison.main()
    plot_class_weighting.main()
    plot_fixed_recall.main()


if __name__ == "__main__":
    main()
