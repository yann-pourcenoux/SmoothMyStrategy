"""Module that contains the entrypoints to the training and testing."""

import os

from data.download import main as run_download_main
from evaluation.compare import main as compare_configs
from evaluation.run_evaluation import main as run_evaluation
from rl.run_training import main as run_training


def format():
    """Format the code using ruff."""
    os.system(
        """
        uv run ruff check --fix .
        uv run ruff format .
        uv run isort .
        uv run docformatter --black -i -r .
        """
    )


def run_test():
    """Run the tests."""
    os.system("pytest -n auto src")


def run_visualization():
    """Launch the Streamlit visualization app."""
    os.system("streamlit run src/visualization/visualize.py")


def run_download():
    """Run data download from Yahoo Finance."""
    run_download_main()


__all__ = [
    "compare_configs",
    "format",
    "run_evaluation",
    "run_training",
    "run_visualization",
    "run_test",
    "run_download",
]
