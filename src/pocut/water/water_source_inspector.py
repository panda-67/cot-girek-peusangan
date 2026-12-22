"""Inspect water-feature sources exposed through ArcGIS REST services."""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import geopandas as gpd
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

from pocut.core.config import ProjectConfig


class WaterSourceInspector:
    """Inspect configured ArcGIS REST water-feature services against the AOI."""

    AOI_RELATIVE_PATH: ClassVar[Path] = Path("data/processed/aoi/aoi_focus.geojson")
    DEFAULT_OUTPUT_PATH: ClassVar[Path] = Path(
        "data/interim/water/water_source_inspection.json"
    )

    DEFAULT_TIMEOUT: ClassVar[int] = 60
    DEFAULT_MAX_ERROR: ClassVar[float] = 1.0

    REQUIRED_CATEGORY_FIELDS: ClassVar[tuple[str, ...]] = (
        "KODE_UNSUR",
        "NAMA_UNSUR",
    )

    def __init__(
        self,
        config: ProjectConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

        self.aoi_geometry, self.aoi_metadata = self._load_aoi()

    def _load_aoi(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Load, validate, and convert the primary AOI to ArcGIS polygon JSON."""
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

        source_crs = str(gdf.crs)

        projected_gdf = gdf.to_crs("EPSG:32647")

        projected_geometry = projected_gdf.geometry.union_all()

        area_km2 = float(projected_geometry.area) / 1_000_000

        gdf = gdf.to_crs("EPSG:4326")

        geometry = gdf.geometry.union_all()

        if geometry.is_empty or not geometry.is_valid:
            raise ValueError("Dissolved primary AOI geometry is invalid.")

        polygons = self._extract_polygons(geometry)

        if not polygons:
            raise ValueError("Primary AOI does not contain polygon geometry.")

        rings: list[list[list[float]]] = []

        for polygon in polygons:
            rings.append([[float(x), float(y)] for x, y in polygon.exterior.coords])

            for interior in polygon.interiors:
                rings.append([[float(x), float(y)] for x, y in interior.coords])

        arcgis_geometry = {
            "rings": rings,
            "spatialReference": {"wkid": 4326},
        }

        metadata = {
            "path": str(aoi_path),
            "feature_count": len(gdf),
            "source_crs": source_crs,
            "query_crs": "EPSG:4326",
            "analysis_crs": "EPSG:32647",
            "geometry_type": geometry.geom_type,
            "area_km2": area_km2,
        }

        return arcgis_geometry, metadata

    @classmethod
    def _extract_polygons(
        cls,
        geometry: Any,
    ) -> list[Polygon]:
        """Extract polygon components from a Shapely geometry."""
        if isinstance(geometry, Polygon):
            return [geometry]

        if isinstance(geometry, MultiPolygon):
            return list(geometry.geoms)

        if isinstance(geometry, GeometryCollection):
            polygons: list[Polygon] = []

            for component in geometry.geoms:
                polygons.extend(cls._extract_polygons(component))

            return polygons

        raise TypeError(f"Unsupported AOI geometry type: {geometry.geom_type}")

    def _get_source_config(self) -> dict[str, Any]:
        """Retrieve and validate water-feature source configuration."""
        water_config = self.config.water_features

        if not isinstance(water_config, dict):
            raise TypeError("water_features configuration must be a dictionary.")

        sources = water_config.get("sources")

        if not isinstance(sources, dict) or not sources:
            raise ValueError("water_features.sources must contain at least one source.")

        return water_config

    @staticmethod
    def _normalize_layer_config(
        layer_name: str,
        layer_config: Any,
    ) -> int:
        """Normalize a layer definition to its ArcGIS layer ID."""
        if isinstance(layer_config, int) and not isinstance(layer_config, bool):
            layer_id = layer_config

        elif isinstance(layer_config, dict):
            layer_id = layer_config.get("layer_id")

        else:
            raise TypeError(f"Invalid configuration for layer '{layer_name}'.")

        if not isinstance(layer_id, int) or isinstance(layer_id, bool):
            raise ValueError(f"Layer '{layer_name}' must have an integer layer_id.")

        if layer_id < 0:
            raise ValueError(
                f"Layer '{layer_name}' has an invalid layer ID: {layer_id}"
            )

        return layer_id

    def _request_json(
        self,
        url: str,
        parameters: dict[str, Any] | None = None,
        method: str = "GET",
    ) -> dict[str, Any]:
        """Send an ArcGIS REST request and return its JSON response."""
        parameters = parameters or {}

        if method == "GET":
            query_string = urlencode(parameters)
            request_url = f"{url}?{query_string}" if query_string else url

            request = Request(
                request_url,
                headers={"User-Agent": "PocutConnectivity/1.0"},
            )

        elif method == "POST":
            encoded_data = urlencode(parameters).encode("utf-8")

            request = Request(
                url,
                data=encoded_data,
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "User-Agent": "PocutConnectivity/1.0",
                },
                method="POST",
            )

        else:
            raise ValueError(f"Unsupported HTTP method: {method}")

        try:
            with urlopen(request, timeout=self.DEFAULT_TIMEOUT) as response:
                result = json.loads(response.read().decode("utf-8"))

        except HTTPError as error:
            raise RuntimeError(
                f"ArcGIS REST HTTP error {error.code}: {error.reason}"
            ) from error

        except URLError as error:
            raise RuntimeError(
                f"Unable to connect to ArcGIS REST service: {error.reason}"
            ) from error

        except json.JSONDecodeError as error:
            raise ValueError("ArcGIS REST returned invalid JSON.") from error

        if not isinstance(result, dict):
            raise TypeError("ArcGIS REST response must be a JSON object.")

        if "error" in result:
            error = result["error"]

            raise RuntimeError(
                f"ArcGIS REST error: {error.get('code')} - {error.get('message')}"
            )

        return result

    def _inspect_service(
        self,
        service_url: str,
    ) -> dict[str, Any]:
        """Retrieve ArcGIS MapServer metadata."""
        url = service_url.rstrip("/")

        metadata = self._request_json(
            url,
            {"f": "pjson"},
        )

        service_layers = metadata.get("layers", [])

        if not isinstance(service_layers, list):
            raise ValueError("ArcGIS service layer metadata is invalid.")

        return {
            "name": metadata.get("mapName"),
            "description": metadata.get("description"),
            "service_description": metadata.get("serviceDescription"),
            "service_item_id": metadata.get("serviceItemId"),
            "spatial_reference": metadata.get("spatialReference"),
            "initial_extent": metadata.get("initialExtent"),
            "full_extent": metadata.get("fullExtent"),
            "max_record_count": metadata.get("maxRecordCount"),
            "supported_query_formats": metadata.get("supportedQueryFormats"),
            "layers": [
                {
                    "id": layer.get("id"),
                    "name": layer.get("name"),
                    "parent_layer_id": layer.get("parentLayerId"),
                    "sub_layer_ids": layer.get("subLayerIds"),
                }
                for layer in service_layers
            ],
        }

    def _inspect_layer(
        self,
        service_url: str,
        layer_name: str,
        layer_id: int,
    ) -> dict[str, Any]:
        """Inspect layer metadata and query its AOI intersection."""
        layer_url = f"{service_url.rstrip('/')}/{layer_id}"

        metadata = self._request_json(
            layer_url,
            {"f": "pjson"},
        )

        fields = metadata.get("fields", [])

        if not isinstance(fields, list):
            raise ValueError(f"Invalid field metadata for layer '{layer_name}'.")

        fields = [field for field in fields if isinstance(field, dict)]

        field_names = {
            field.get("name") for field in fields if isinstance(field.get("name"), str)
        }

        category_fields = [
            field for field in self.REQUIRED_CATEGORY_FIELDS if field in field_names
        ]

        # Identify the ObjectID field.
        object_id_field = metadata.get("objectIdField")

        if not object_id_field:
            object_id_field = next(
                (
                    field["name"]
                    for field in fields
                    if field.get("type") == "esriFieldTypeOID"
                ),
                None,
            )

        # Build coded-value domain mappings.
        category_domains = {}

        for field in fields:
            domain = field.get("domain") or {}

            if domain.get("type") != "codedValue":
                continue

            category_domains[field["name"]] = {
                str(item["code"]): item["name"]
                for item in domain.get("codedValues", [])
            }

        # Select the category field used for grouping.
        category_field = (
            "KODE_UNSUR"
            if "KODE_UNSUR" in category_fields
            else category_fields[0]
            if category_fields
            else None
        )

        code_to_name = category_domains.get("NAMA_UNSUR", {})

        layer_result: dict[str, Any] = {
            "configured_name": layer_name,
            "layer_id": layer_id,
            "name": metadata.get("name"),
            "type": metadata.get("type"),
            "geometry_type": metadata.get("geometryType"),
            "spatial_reference": metadata.get("extent", {}).get("spatialReference"),
            "extent": metadata.get("extent"),
            "object_id_field": object_id_field,
            "max_record_count": metadata.get("maxRecordCount"),
            "supports_statistics": metadata.get("advancedQueryCapabilities", {}).get(
                "supportsStatistics"
            ),
            "fields": fields,
            "category_fields_available": category_fields,
            "missing_category_fields": [
                field
                for field in self.REQUIRED_CATEGORY_FIELDS
                if field not in category_fields
            ],
            "category_query_succeeded": False,
            "category_distribution": [],
        }

        query_url = f"{layer_url}/query"

        query_parameters = {
            "f": "json",
            "where": "1=1",
            "geometry": json.dumps(self.aoi_geometry),
            "geometryType": "esriGeometryPolygon",
            "inSR": 4326,
            "spatialRel": "esriSpatialRelIntersects",
            "returnGeometry": "false",
        }

        # Count features intersecting the AOI.
        count_result = self._request_json(
            query_url,
            {
                **query_parameters,
                "returnCountOnly": "true",
            },
            method="POST",
        )

        feature_count = count_result.get("count")

        if not isinstance(feature_count, int):
            raise ValueError(
                f"Invalid feature count returned for layer '{layer_name}'."
            )

        layer_result["aoi_intersection_count"] = feature_count

        # Query category distribution.
        if (
            feature_count > 0
            and category_field is not None
            and len(category_fields) == len(self.REQUIRED_CATEGORY_FIELDS)
            and isinstance(object_id_field, str)
        ):
            statistics = [
                {
                    "statisticType": "count",
                    "onStatisticField": object_id_field,
                    "outStatisticFieldName": "feature_count",
                }
            ]

            statistics_result = self._request_json(
                query_url,
                {
                    **query_parameters,
                    "outStatistics": json.dumps(statistics),
                    "groupByFieldsForStatistics": ",".join(category_fields),
                    "orderByFields": category_field,
                },
                method="POST",
            )

            features = statistics_result.get("features", [])

            category_distribution = []

            for feature in features:
                attributes = feature.get("attributes", {})

                code = attributes.get(category_field)

                category_distribution.append(
                    {
                        "code": code,
                        "name": code_to_name.get(
                            str(code),
                            "Unknown",
                        ),
                        "feature_count": attributes.get(
                            "feature_count",
                            0,
                        ),
                    }
                )

            layer_result["category_distribution"] = category_distribution

            layer_result["category_query_succeeded"] = True

        return layer_result

    def _inspect_source(
        self,
        source_key: str,
        source_config: dict[str, Any],
    ) -> dict[str, Any]:
        """Inspect one configured ArcGIS REST source."""
        service_url = source_config.get("service_url")
        layers_config = source_config.get("layers")

        if not isinstance(service_url, str) or not service_url.strip():
            raise ValueError(f"Source '{source_key}' has no valid service_url.")

        if not isinstance(layers_config, dict) or not layers_config:
            raise ValueError(f"Source '{source_key}' has no configured layers.")

        service_url = service_url.rstrip("/")

        service_metadata = self._inspect_service(service_url)

        available_layer_ids = {layer.get("id") for layer in service_metadata["layers"]}

        layer_results = []

        for layer_name, layer_config in layers_config.items():
            layer_id = self._normalize_layer_config(
                layer_name,
                layer_config,
            )

            if layer_id not in available_layer_ids:
                raise ValueError(
                    f"Layer ID {layer_id} is not available in source '{source_key}'."
                )

            layer_results.append(
                self._inspect_layer(
                    service_url=service_url,
                    layer_name=layer_name,
                    layer_id=layer_id,
                )
            )

        return {
            "name": source_config.get("name", source_key),
            "provider": source_config.get("provider"),
            "source_type": source_config.get("source_type"),
            "service_url": service_url,
            "status": "INSPECTED",
            "service_metadata": service_metadata,
            "layers": layer_results,
        }

    def inspect_source(self) -> dict[str, Any]:
        """Inspect all enabled water-feature sources."""
        water_config = self._get_source_config()
        sources_config = water_config["sources"]

        sources: dict[str, Any] = {}

        for source_key, source_config in sources_config.items():
            if not isinstance(source_config, dict):
                raise TypeError(
                    f"Source '{source_key}' configuration must be a dictionary."
                )

            if not source_config.get("enabled", True):
                sources[source_key] = {
                    "status": "DISABLED",
                    "name": source_config.get("name", source_key),
                }
                continue

            try:
                sources[source_key] = self._inspect_source(
                    source_key,
                    source_config,
                )

            except (RuntimeError, ValueError, TypeError, KeyError) as error:
                self.logger.exception(
                    "Water source inspection failed: %s",
                    source_key,
                )

                sources[source_key] = {
                    "name": source_config.get("name", source_key),
                    "service_url": source_config.get("service_url"),
                    "status": "FAILED",
                    "error": str(error),
                }

        successful_sources = sum(
            source.get("status") == "INSPECTED" for source in sources.values()
        )

        failed_sources = sum(
            source.get("status") == "FAILED" for source in sources.values()
        )

        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "aoi": self.aoi_metadata,
            "configuration": {
                "include_all_identified_potential_sources": water_config.get(
                    "include_all_identified_potential_sources"
                ),
                "excluded_categories": water_config.get("exclude", []),
            },
            "summary": {
                "configured_sources": len(sources_config),
                "successful_sources": successful_sources,
                "failed_sources": failed_sources,
            },
            "sources": sources,
        }

    def save_report(self, report: dict[str, Any]) -> Path:
        """Save the source inspection report as JSON."""
        output_path = self.config.resolve_path(self.DEFAULT_OUTPUT_PATH)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = output_path.with_suffix(".json.tmp")

        try:
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump(
                    report,
                    file,
                    indent=2,
                    ensure_ascii=False,
                )

            temporary_path.replace(output_path)

        except OSError:
            if temporary_path.exists():
                temporary_path.unlink()

            raise

        return output_path

    def run(self) -> dict[str, Any]:
        """Inspect configured water sources and save the report."""
        report = self.inspect_source()
        output_path = self.save_report(report)

        return {
            "inspection": report,
            "report_path": str(output_path),
        }
