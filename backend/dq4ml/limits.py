"""Resource limits. The browser engine uses smaller limits than the server."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    max_upload_bytes: int = 50 * 1024 * 1024
    max_rows: int = 200_000
    max_columns: int = 300
    max_classes: int = 50
    max_repeats: int = 10
    max_shap_rows: int = 500
    max_kernel_samples: int = 4096
    max_cells_for_experiment: int = 5_000_000


SERVER_LIMITS = Limits()
BROWSER_LIMITS = Limits(
    max_upload_bytes=25 * 1024 * 1024,
    max_rows=100_000,
    max_columns=200,
    max_repeats=10,
    max_shap_rows=300,
    max_kernel_samples=2048,
    max_cells_for_experiment=2_000_000,
)
