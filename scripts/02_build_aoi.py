"""Build the Pocut area of interest."""

from pocut.aoi.aoi_builder import AOIBuilder
from pocut.core.config import ProjectConfig


def main() -> None:
    """Execute the AOI construction workflow."""
    config = ProjectConfig.load()

    builder = AOIBuilder(
        config=config,
        buffer_distance=1000.0,
    )

    result = builder.run()

    print("\nAOI construction completed.")

    print("\nValidation:")
    for key, value in result["validation"].items():
        print(f"  {key}: {value}")

    print("\nOutput files:")
    for name, path in result["outputs"].items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
