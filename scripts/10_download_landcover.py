"""Download Esri annual land-cover raster."""

import json

from pocut.core.config import ProjectConfig
from pocut.landcover.landcover_downloader import LandCoverDownloader


def main() -> None:
    config = ProjectConfig.load()
    result = LandCoverDownloader(config).run()

    print(json.dumps(result, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
