"""Inspect the configured annual land-cover source."""

import json

from pocut.core.config import ProjectConfig
from pocut.landcover.landcover_source_inspector import (
    LandCoverSourceInspector,
)


def main() -> None:
    """Run land-cover source inspection."""
    config = ProjectConfig.load()
    inspector = LandCoverSourceInspector(config)

    result = inspector.run()

    print(
        json.dumps(
            {
                "report_path": result["report_path"],
                "inspection": result["inspection"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
