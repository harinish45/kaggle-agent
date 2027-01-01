"""kaggle-agent: Self-improving, TokenGuard-enforced Kaggle ML agent engine."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("kaggle-agent")
except PackageNotFoundError:
    __version__ = "0.5.2"
