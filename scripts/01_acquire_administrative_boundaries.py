"""Acquire Aceh Utara and Bener Meriah administrative boundaries."""

from pocut.core.config import ProjectConfig
from pocut.gee.administrative_boundaries import (
    AdministrativeBoundaryAcquisition,
)
from pocut.gee.gee_initializer import GEEInitializer


def main() -> None:
    """Run administrative boundary acquisition."""
    config = ProjectConfig.load()

    gee_initializer = GEEInitializer(config)

    acquisition = AdministrativeBoundaryAcquisition(
        config=config,
        gee_initializer=gee_initializer,
    )

    results = acquisition.run()

    print("\nAdministrative boundary acquisition completed.")

    for region, path in results.items():
        print(f"  {region}: {path}")


if __name__ == "__main__":
    main()
