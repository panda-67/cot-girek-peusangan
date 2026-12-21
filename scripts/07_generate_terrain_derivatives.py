"""Generate terrain predictors."""

import json

from pocut.core.config import ProjectConfig
from pocut.terrain.terrain_derivatives import TerrainDerivatives


def main() -> None:
    config = ProjectConfig.load()
    workflow = TerrainDerivatives(config)

    result = workflow.run()

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
