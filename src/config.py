"""Central configuration, filesystem paths, and visual identity for FRAUDGUARD AI."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Immutable directory layout for the FRAUDGUARD AI workspace."""

    root: Path = Path(__file__).resolve().parent.parent
    dataset: Path = root / "dataset"
    notebooks: Path = root / "notebooks"
    models: Path = root / "models"
    src: Path = root / "src"
    dashboard: Path = root / "dashboard"
    outputs: Path = root / "outputs"
    charts: Path = outputs / "charts"
    reports: Path = outputs / "reports"
    tests: Path = root / "tests"

    def all_directories(self) -> tuple[Path, ...]:
        """Return all managed project directories."""
        return (
            self.dataset,
            self.notebooks,
            self.models,
            self.src,
            self.dashboard,
            self.outputs,
            self.charts,
            self.reports,
            self.tests,
        )


@dataclass(frozen=True)
class ColorPalette:
    """Official FRAUDGUARD AI color system."""

    deep_navy: str = "#080D1B"
    midnight_blue: str = "#101A30"
    electric_blue: str = "#3B82F6"
    cyan: str = "#22D3EE"
    success_green: str = "#10B981"
    alert_red: str = "#EF4444"
    soft_white: str = "#F8FAFC"


@dataclass(frozen=True)
class BrandIdentity:
    """Brand metadata and visual positioning for FRAUDGUARD AI."""

    name: str = "FRAUDGUARD AI"
    subtitle: str = "Intelligent Credit Card Fraud Detection System"
    personality: tuple[str, ...] = (
        "Intelligent",
        "Secure",
        "Premium",
        "Futuristic",
        "Professional",
    )
    palette: ColorPalette = ColorPalette()


PATHS = ProjectPaths()
BRAND = BrandIdentity()
