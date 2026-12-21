import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, ClassVar

import rasterio

from pocut.core.config import ProjectConfig
from pocut.core.paths import PathManager


class LandCoverSymbology:
    """Generate QGIS categorized symbology for Esri land cover."""

    RASTER_FILENAME: ClassVar[str] = "landcover_esri_2025.tif"
    QML_FILENAME: ClassVar[str] = "landcover_esri_2025.qml"
    REPORT_FILENAME: ClassVar[str] = "landcover_validation.json"

    PALETTE: ClassVar[dict[int, dict[str, str]]] = {
        1: {
            "name": "Water",
            "color": "#1A5BAB",
        },
        2: {
            "name": "Trees",
            "color": "#397D49",
        },
        4: {
            "name": "Flooded vegetation",
            "color": "#7A87C6",
        },
        5: {
            "name": "Crops",
            "color": "#E6A534",
        },
        7: {
            "name": "Built area",
            "color": "#C4281B",
        },
        8: {
            "name": "Bare ground",
            "color": "#A59B8F",
        },
        9: {
            "name": "Snow/ice",
            "color": "#B9D8E8",
        },
        11: {
            "name": "Rangeland",
            "color": "#DFC35A",
        },
    }

    QGIS_VERSION: ClassVar[str] = "3.40.0"

    def __init__(
        self,
        config: ProjectConfig | None = None,
    ) -> None:
        self.config = config or ProjectConfig.load()
        self.paths = PathManager(self.config)

        self.output_dir = self.paths.get("predictors") / "landcover"

        self.raster_path = self.output_dir / self.RASTER_FILENAME
        self.qml_path = self.output_dir / self.QML_FILENAME

        self.report_path = (
            self.paths.get("interim") / "landcover" / self.REPORT_FILENAME
        )

    def generate(self) -> Path:
        """Generate a QGIS QML categorized raster style."""

        self._validate_inputs()

        root = ET.Element(
            "qgis",
            {
                "version": self.QGIS_VERSION,
                "styleCategories": "Symbology",
            },
        )

        pipe = ET.SubElement(root, "pipe")

        renderer = ET.SubElement(
            pipe,
            "rasterrenderer",
            {
                "type": "paletted",
                "band": "1",
                "opacity": "1",
                "alphaBand": "-1",
                "classificationMin": "1",
                "classificationMax": "11",
            },
        )

        ET.SubElement(renderer, "rasterTransparency")
        palette = ET.SubElement(renderer, "colorPalette")

        for class_code, category in self.PALETTE.items():
            ET.SubElement(
                palette,
                "paletteEntry",
                {
                    "value": str(class_code),
                    "color": category["color"],
                    "alpha": "255",
                    "label": category["name"],
                },
            )

        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")

        temporary_path = self.qml_path.with_suffix(".qml.tmp")

        try:
            tree.write(
                temporary_path,
                encoding="UTF-8",
                xml_declaration=True,
            )

            temporary_path.replace(self.qml_path)

        except OSError:
            if temporary_path.exists():
                temporary_path.unlink()
            raise

        return self.qml_path

    def _validate_inputs(self) -> None:
        """Verify raster and validation report before styling."""

        if not self.raster_path.is_file():
            raise FileNotFoundError(f"Land-cover raster not found: {self.raster_path}")

        if not self.report_path.is_file():
            raise FileNotFoundError(f"Validation report not found: {self.report_path}")

        try:
            with self.report_path.open(encoding="utf-8") as file:
                report: dict[str, Any] = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to read validation report: {exc}") from exc

        if report.get("status") != "PASS" or not report.get("is_valid"):
            raise ValueError(
                "Land-cover validation has not passed. Symbology generation is blocked."
            )

        metadata = report.get("details", {}).get("raster_metadata", {})

        reported_path = metadata.get("path")

        if not reported_path:
            raise ValueError(
                "Validation report does not identify the validated raster."
            )

        if Path(reported_path).resolve() != self.raster_path.resolve():
            raise ValueError("Validation report belongs to a different raster.")

        with rasterio.open(self.raster_path) as dataset:
            if dataset.count != 1:
                raise ValueError(f"Expected one raster band, found {dataset.count}.")

            if dataset.nodata is None:
                raise ValueError("Raster NoData is not defined.")

            if dataset.dtypes[0] != "float32":
                raise ValueError(f"Unexpected raster data type: {dataset.dtypes[0]}.")

    @staticmethod
    def _hex_to_rgb(color: str) -> tuple[int, int, int]:
        """Convert hexadecimal color to RGB components."""

        normalized = color.lstrip("#")

        if len(normalized) != 6:
            raise ValueError(f"Invalid hexadecimal color: {color}")

        red = int(normalized[0:2], 16)
        green = int(normalized[2:4], 16)
        blue = int(normalized[4:6], 16)

        return red, green, blue
