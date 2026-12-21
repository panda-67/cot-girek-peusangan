"""Inspect Esri annual land-cover source metadata and spatial coverage."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import ee
import geopandas as gpd

from pocut.core.config import ProjectConfig
from pocut.core.spatial import SpatialConfig
from pocut.gee.gee_initializer import GEEInitializer


class LandCoverSourceInspector:
    """Inspect an annual land-cover ImageCollection against the primary AOI."""

    AOI_RELATIVE_PATH: ClassVar[Path] = Path("data/processed/aoi/aoi_focus.geojson")

    DEFAULT_OUTPUT_PATH: ClassVar[Path] = Path(
        "data/interim/landcover/landcover_source_inspection.json"
    )

    SUPPORTED_ASSET_TYPE: ClassVar[str] = "IMAGE_COLLECTION"
    DEFAULT_MAX_ERROR: ClassVar[float] = 1.0

    CLASS_LEGEND: ClassVar[dict[int, str]] = {
        1: "Water",
        2: "Trees",
        4: "Flooded vegetation",
        5: "Crops",
        7: "Built area",
        8: "Bare ground",
        9: "Snow/ice",
        10: "Clouds",
        11: "Rangeland",
    }

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.spatial = SpatialConfig.from_project_config(config.spatial)

        self.ee = GEEInitializer(config).initialize()
        self.aoi = self._load_aoi()

    def _load_aoi(self) -> ee.Geometry:
        """Load the primary AOI and convert it to an EE geometry."""
        aoi_path = self.config.resolve_path(self.AOI_RELATIVE_PATH)

        if not aoi_path.is_file():
            raise FileNotFoundError(f"Primary AOI not found: {aoi_path}")

        gdf = gpd.read_file(aoi_path)

        if gdf.empty:
            raise ValueError("Primary AOI is empty.")

        if gdf.crs is None:
            raise ValueError("Primary AOI has no CRS.")

        if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
            raise ValueError("Primary AOI contains null or empty geometries.")

        if not gdf.geometry.is_valid.all():
            raise ValueError("Primary AOI contains invalid geometries.")

        gdf = gdf.to_crs("EPSG:4326")
        geometry = gdf.geometry.union_all()

        if geometry.is_empty or not geometry.is_valid:
            raise ValueError("Primary AOI geometry is invalid.")

        return self.ee.Geometry(json.loads(json.dumps(geometry.__geo_interface__)))

    @staticmethod
    def _to_iso_datetime(timestamp: Any) -> str | None:
        """Convert an Earth Engine millisecond timestamp to ISO 8601."""
        if not isinstance(timestamp, (int, float)):
            return None

        return datetime.fromtimestamp(
            timestamp / 1000,
            tz=UTC,
        ).isoformat()

    def _get_source_config(self) -> dict[str, Any]:
        """Retrieve and validate the land-cover source configuration."""
        source_config = self.config.landcover

        asset_id = source_config.get("asset_id")
        year = source_config.get("year")

        if not isinstance(asset_id, str) or not asset_id.strip():
            raise ValueError("A valid landcover asset_id must be configured.")

        if not isinstance(year, int) or year < 2017:
            raise ValueError("A valid land-cover year must be configured.")

        band = source_config.get("band")

        if band is not None and (not isinstance(band, str) or not band.strip()):
            raise ValueError("Configured land-cover band must be a string or null.")

        return source_config

    def _inspect_images(
        self,
        collection: ee.ImageCollection,
        image_count: int,
    ) -> list[dict[str, Any]]:
        """Inspect metadata for every image intersecting the AOI."""
        image_list = collection.toList(image_count)

        metadata_features = []

        for index in range(image_count):
            image = self.ee.Image(image_list.get(index))

            band_names = image.bandNames().getInfo()

            if not band_names:
                raise ValueError(
                    f"Image at collection index {index} contains no bands."
                )

            first_band = image.select(band_names[0])
            projection = first_band.projection().getInfo()
            nominal_scale = first_band.projection().nominalScale().getInfo()

            properties = image.toDictionary(
                ["system:index", "system:time_start"]
            ).getInfo()

            metadata_features.append(
                {
                    "collection_index": index,
                    "system_index": properties.get("system:index"),
                    "system_time_start": properties.get("system:time_start"),
                    "acquisition_date": self._to_iso_datetime(
                        properties.get("system:time_start")
                    ),
                    "bands": band_names,
                    "native_crs": projection.get("crs"),
                    "native_transform": projection.get("transform"),
                    "nominal_scale_m": nominal_scale,
                }
            )

        return metadata_features

    def _inspect_class_distribution(
        self,
        image: Any,
        band_name: str,
    ) -> dict[str, Any]:
        """Inspect categorical class distribution within the study AOI."""

        selected_image = image.select(band_name)

        # Inspect band data type.
        band_types = selected_image.bandTypes().getInfo()

        if not isinstance(band_types, dict) or band_name not in band_types:
            raise ValueError(f"Unable to retrieve data type for band '{band_name}'.")

        band_type = band_types[band_name]
        pixel_type = band_type.get("precision")

        if pixel_type not in {"int", "float", "double"}:
            raise ValueError(
                f"Unsupported pixel type for land-cover band: {pixel_type}"
            )

        # Calculate class frequency histogram within the AOI.
        histogram_result = selected_image.reduceRegion(
            reducer=self.ee.Reducer.frequencyHistogram(),
            geometry=self.aoi,
            scale=10,
            maxPixels=1e13,
            tileScale=4,
        ).getInfo()

        histogram = histogram_result.get(band_name)

        if not isinstance(histogram, dict) or not histogram:
            raise ValueError("Land-cover class histogram is empty or unavailable.")

        # Normalize histogram values and validate integer class codes.
        class_counts: dict[str, int] = {}

        for value, count in histogram.items():
            numeric_value = float(value)
            numeric_count = int(count)

            if not numeric_value.is_integer():
                raise ValueError(f"Non-integer land-cover class detected: {value}")

            if numeric_count < 0:
                raise ValueError(f"Negative pixel count detected for class {value}.")

            class_code = str(int(numeric_value))

            class_counts[class_code] = class_counts.get(class_code, 0) + numeric_count

        total_valid_pixels = sum(class_counts.values())

        if total_valid_pixels <= 0:
            raise ValueError("No valid land-cover pixels found within the AOI.")

        # Generate class-level statistics.
        class_statistics: dict[str, Any] = {}

        for class_code, pixel_count in sorted(
            class_counts.items(),
            key=lambda item: int(item[0]),
        ):
            code = int(class_code)

            class_statistics[class_code] = {
                "name": self.CLASS_LEGEND.get(code, "Unknown"),
                "pixel_count": pixel_count,
                "percentage": round(
                    pixel_count / total_valid_pixels * 100,
                    4,
                ),
            }

        # Identify unknown class codes.
        unknown_classes = sorted(
            int(class_code)
            for class_code in class_counts
            if int(class_code) not in self.CLASS_LEGEND
        )

        # Inspect cloud class distribution.
        cloud_class = int(self.config.landcover.get("cloud_class", 10))

        cloud_pixels = class_counts.get(str(cloud_class), 0)

        cloud_percentage = cloud_pixels / total_valid_pixels * 100

        return {
            "band_name": band_name,
            "band_type": band_type,
            "total_valid_pixels": total_valid_pixels,
            "class_count": len(class_counts),
            "classes": class_statistics,
            "cloud_class": cloud_class,
            "cloud_pixels": cloud_pixels,
            "cloud_percentage": round(cloud_percentage, 4),
            "unknown_classes": unknown_classes,
            "all_classes_known": not unknown_classes,
        }

    def inspect_source(self) -> dict[str, Any]:
        """Inspect the configured annual land-cover ImageCollection."""
        source_config = self._get_source_config()

        asset_id = source_config["asset_id"]
        year = source_config["year"]
        configured_band = source_config.get("band")

        asset = self.ee.data.getAsset(asset_id)
        asset_type = asset.get("type")

        if asset_type != self.SUPPORTED_ASSET_TYPE:
            raise TypeError(
                f"Expected {self.SUPPORTED_ASSET_TYPE} for land cover; "
                f"received {asset_type}."
            )

        start_date = f"{year}-01-01"
        end_date = f"{year + 1}-01-01"

        collection = (
            self.ee.ImageCollection(asset_id)
            .filterDate(start_date, end_date)
            .filterBounds(self.aoi)
        )

        image_count = int(collection.size().getInfo())

        if image_count == 0:
            raise ValueError(
                f"No land-cover images intersect the AOI for {year}: {asset_id}"
            )

        images = self._inspect_images(collection, image_count)

        band_sets = [tuple(image["bands"]) for image in images]
        consistent_bands = all(bands == band_sets[0] for bands in band_sets)

        if not consistent_bands:
            raise ValueError(
                "Land-cover images have inconsistent band names. "
                "A common band cannot be selected safely."
            )

        available_bands = list(band_sets[0])

        selected_band = configured_band or available_bands[0]

        if selected_band not in available_bands:
            raise ValueError(
                f"Band '{selected_band}' not found. Available bands: {available_bands}"
            )

        collection_footprint = collection.geometry(self.DEFAULT_MAX_ERROR)

        aoi_area = self.aoi.area(self.DEFAULT_MAX_ERROR)

        coverage_area = self.aoi.intersection(
            collection_footprint,
            self.DEFAULT_MAX_ERROR,
        ).area(self.DEFAULT_MAX_ERROR)

        image = collection.mosaic()

        class_distribution = self._inspect_class_distribution(
            image=image,
            band_name=selected_band,
        )

        coverage = self.ee.Dictionary(
            {
                "aoi_area_m2": aoi_area,
                "coverage_area_m2": coverage_area,
            }
        ).getInfo()

        aoi_area_m2 = float(coverage["aoi_area_m2"])
        coverage_area_m2 = float(coverage["coverage_area_m2"])

        coverage_percent = (
            coverage_area_m2 / aoi_area_m2 * 100 if aoi_area_m2 > 0 else 0.0
        )

        native_projections = {
            (
                image["native_crs"],
                tuple(image["native_transform"] or []),
                image["nominal_scale_m"],
            )
            for image in images
        }

        return {
            "name": source_config.get("name", "Esri Annual Land Cover"),
            "provider": source_config.get("provider"),
            "catalog_provider": source_config.get("catalog_provider"),
            "asset_id": asset_id,
            "asset_type": asset_type,
            "year": year,
            "date_filter": {
                "start_inclusive": start_date,
                "end_exclusive": end_date,
            },
            "image_count": image_count,
            "available_bands": available_bands,
            "selected_band": selected_band,
            "consistent_bands": consistent_bands,
            "consistent_native_projection": len(native_projections) == 1,
            "images": images,
            "aoi_area_km2": aoi_area_m2 / 1_000_000,
            "coverage_area_km2": coverage_area_m2 / 1_000_000,
            "coverage_percent": coverage_percent,
            "covers_entire_aoi": coverage_percent >= 99.99,
            "coverage_interpretation": (
                "Geometric footprint coverage only; "
                "does not represent valid classified pixel coverage."
            ),
            "class_legend": {
                str(code): label for code, label in self.CLASS_LEGEND.items()
            },
            "class_distribution": class_distribution,
            "cloud_class": source_config.get("cloud_class", 10),
            "mosaic_strategy_determined": False,
        }

    def save_report(self, report: dict[str, Any]) -> Path:
        """Save the inspection report as JSON."""
        output_path = self.config.resolve_path(self.DEFAULT_OUTPUT_PATH)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = output_path.with_suffix(".json.tmp")

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )

        temporary_path.replace(output_path)

        return output_path

    def run(self) -> dict[str, Any]:
        """Execute source inspection and save the metadata report."""
        report = self.inspect_source()
        output_path = self.save_report(report)

        return {
            "inspection": report,
            "report_path": str(output_path),
        }
