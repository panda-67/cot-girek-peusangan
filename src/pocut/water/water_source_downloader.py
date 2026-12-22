"""Download water features from configured ArcGIS REST services."""

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import geopandas as gpd
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, shape

from pocut.core.config import ProjectConfig


class WaterSourceDownloader:
    """Download all AOI-intersecting features from configured ArcGIS services."""

    AOI_RELATIVE_PATH: ClassVar[Path] = Path("data/processed/aoi/aoi_focus.geojson")
    OUTPUT_DIRECTORY: ClassVar[Path] = Path("data/raw/water")
    DEFAULT_METADATA_PATH: ClassVar[Path] = Path(
        "data/interim/water/water_source_download.json"
    )

    DEFAULT_TIMEOUT: ClassVar[int] = 120
    DEFAULT_MAX_BATCH_SIZE: ClassVar[int] = 1000
    QUERY_SPATIAL_RELATION: ClassVar[str] = "esriSpatialRelIntersects"
    OUTPUT_CRS: ClassVar[str] = "EPSG:4326"

    def __init__(
        self,
        config: ProjectConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger(__name__)

        self.aoi_geometry, self.aoi_metadata = self._load_aoi()

    def _load_aoi(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Load and validate the primary AOI."""
        aoi_path = self.config.resolve_path(self.AOI_RELATIVE_PATH)

        if not aoi_path.is_file():
            raise FileNotFoundError(f"Primary AOI not found: {aoi_path}")

        gdf = gpd.read_file(aoi_path)

        if gdf.empty:
            raise ValueError("Primary AOI is empty.")

        if gdf.crs is None:
            raise ValueError("Primary AOI has no CRS.")

        if (
            gdf.geometry.isna().any()
            or gdf.geometry.is_empty.any()
            or not gdf.geometry.is_valid.all()
        ):
            raise ValueError("Primary AOI contains invalid geometries.")

        source_crs = str(gdf.crs)
        projected = gdf.to_crs("EPSG:32647")
        projected_geometry = projected.geometry.union_all()

        if projected_geometry.is_empty or not projected_geometry.is_valid:
            raise ValueError("Projected AOI geometry is invalid.")

        area_km2 = float(projected_geometry.area) / 1_000_000

        geographic = gdf.to_crs(self.OUTPUT_CRS)
        geometry = geographic.geometry.union_all()

        polygons = self._extract_polygons(geometry)

        if not polygons:
            raise ValueError("AOI does not contain polygon geometry.")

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
            "query_crs": self.OUTPUT_CRS,
            "analysis_crs": "EPSG:32647",
            "geometry_type": geometry.geom_type,
            "area_km2": area_km2,
        }

        return arcgis_geometry, metadata

    @classmethod
    def _extract_polygons(cls, geometry: Any) -> list[Polygon]:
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

    def _get_water_config(self) -> dict[str, Any]:
        """Retrieve and validate water-feature configuration."""
        water_config = self.config.water_features

        if not isinstance(water_config, dict):
            raise TypeError("water_features configuration must be a dictionary.")

        sources = water_config.get("sources")

        if not isinstance(sources, dict) or not sources:
            raise ValueError("water_features.sources must contain at least one source.")

        return water_config

    @staticmethod
    def _normalize_layer_id(layer_name: str, layer_config: Any) -> int:
        """Normalize a layer definition to an integer ArcGIS layer ID."""
        if isinstance(layer_config, int) and not isinstance(layer_config, bool):
            layer_id = layer_config
        elif isinstance(layer_config, dict):
            layer_id = layer_config.get("layer_id")
        else:
            raise TypeError(f"Invalid configuration for layer '{layer_name}'.")

        if not isinstance(layer_id, int) or isinstance(layer_id, bool) or layer_id < 0:
            raise ValueError(
                f"Layer '{layer_name}' must have a non-negative integer layer_id."
            )

        return layer_id

    def _request_json(
        self,
        url: str,
        parameters: dict[str, Any],
        method: str = "GET",
    ) -> dict[str, Any]:
        """Send an HTTP GET or POST request and return its JSON response."""
        if method == "GET":
            request_url = f"{url}?{urlencode(parameters)}"
            request = Request(
                request_url,
                headers={"User-Agent": "PocutConnectivity/1.0"},
            )

        elif method == "POST":
            request = Request(
                url,
                data=urlencode(parameters).encode("utf-8"),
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

    def _base_query_parameters(self) -> dict[str, Any]:
        """Build common AOI intersection query parameters."""
        return {
            "where": "1=1",
            "geometry": json.dumps(self.aoi_geometry),
            "geometryType": "esriGeometryPolygon",
            "inSR": 4326,
            "spatialRel": self.QUERY_SPATIAL_RELATION,
        }

    def _get_layer_metadata(self, layer_url: str) -> dict[str, Any]:
        """Retrieve layer metadata and identify its ObjectID field."""
        metadata = self._request_json(layer_url, {"f": "json"})

        fields = metadata.get("fields", [])

        if not isinstance(fields, list):
            raise ValueError("ArcGIS layer field metadata is invalid.")

        object_id_field = metadata.get("objectIdField")

        if not object_id_field:
            object_id_field = next(
                (
                    field.get("name")
                    for field in fields
                    if isinstance(field, dict)
                    and field.get("type") == "esriFieldTypeOID"
                ),
                None,
            )

        if not isinstance(object_id_field, str) or not object_id_field:
            raise ValueError(f"Unable to identify ObjectID field for {layer_url}.")

        max_record_count = metadata.get("maxRecordCount")

        if not isinstance(max_record_count, int) or max_record_count <= 0:
            max_record_count = self.DEFAULT_MAX_BATCH_SIZE

        return {
            "name": metadata.get("name"),
            "geometry_type": metadata.get("geometryType"),
            "object_id_field": object_id_field,
            "max_record_count": max_record_count,
            "fields": [
                field.get("name") for field in fields if isinstance(field, dict)
            ],
        }

    def _get_object_ids(self, query_url: str) -> list[int]:
        """Retrieve all ObjectIDs intersecting the AOI."""
        result = self._request_json(
            query_url,
            {
                **self._base_query_parameters(),
                "returnIdsOnly": "true",
                "returnGeometry": "false",
                "f": "json",
            },
        )

        object_ids = result.get("objectIds")

        if object_ids is None:
            return []

        if not isinstance(object_ids, list):
            raise ValueError("ArcGIS returned an invalid ObjectID list.")

        if any(
            not isinstance(object_id, int) or isinstance(object_id, bool)
            for object_id in object_ids
        ):
            raise ValueError("ArcGIS returned non-integer ObjectIDs.")

        if len(object_ids) != len(set(object_ids)):
            raise ValueError("ArcGIS returned duplicate ObjectIDs.")

        return sorted(object_ids)

    def _download_batches(
        self,
        query_url: str,
        object_ids: list[int],
        batch_size: int,
    ) -> list[dict[str, Any]]:
        """Download GeoJSON features in ObjectID batches."""
        features: list[dict[str, Any]] = []

        for start in range(0, len(object_ids), batch_size):
            batch_ids = object_ids[start : start + batch_size]

            result = self._request_json(
                query_url,
                {
                    "objectIds": ",".join(map(str, batch_ids)),
                    "outFields": "*",
                    "returnGeometry": "true",
                    "outSR": 4326,
                    "f": "geojson",
                },
                method="POST",
            )

            batch_features = result.get("features")

            if not isinstance(batch_features, list):
                raise ValueError(f"Invalid GeoJSON feature response at batch {start}.")

            if result.get("exceededTransferLimit") is True:
                raise RuntimeError(
                    "ArcGIS exceeded the transfer limit despite ObjectID batching."
                )

            features.extend(batch_features)

            self.logger.info(
                "Downloaded %s/%s features.",
                len(features),
                len(object_ids),
            )

        return features

    @classmethod
    def _normalize_coordinates(cls, coordinates: Any) -> Any:
        """Normalize GeoJSON coordinates to finite 2D positions."""
        if not isinstance(coordinates, (list, tuple)) or not coordinates:
            raise ValueError("GeoJSON contains empty or invalid coordinates.")

        # A position is a sequence whose first two values are scalars.
        if not isinstance(coordinates[0], (list, tuple)):
            if len(coordinates) < 2:
                raise ValueError("GeoJSON position has fewer than two ordinates.")

            x, y = coordinates[0], coordinates[1]

            if (
                not isinstance(x, (int, float))
                or isinstance(x, bool)
                or not isinstance(y, (int, float))
                or isinstance(y, bool)
            ):
                raise ValueError(
                    f"GeoJSON position has invalid X/Y ordinates: {coordinates}"
                )

            import math

            if not math.isfinite(float(x)) or not math.isfinite(float(y)):
                raise ValueError(
                    f"GeoJSON position has non-finite X/Y ordinates: {coordinates}"
                )

            # The water-distance analysis uses a 2D horizontal coordinate system.
            # Drop Z/M ordinates, including null values.
            return [float(x), float(y)]

        return [cls._normalize_coordinates(item) for item in coordinates]

    @classmethod
    def _normalize_geojson_geometry(
        cls,
        geometry: dict[str, Any],
    ) -> dict[str, Any]:
        """Convert GeoJSON geometry to valid 2D coordinate structure."""
        geometry_type = geometry.get("type")

        if geometry_type == "GeometryCollection":
            geometries = geometry.get("geometries")

            if not isinstance(geometries, list):
                raise ValueError("Invalid GeoJSON GeometryCollection.")

            return {
                "type": "GeometryCollection",
                "geometries": [
                    cls._normalize_geojson_geometry(item) for item in geometries
                ],
            }

        if geometry_type not in {
            "Point",
            "MultiPoint",
            "LineString",
            "MultiLineString",
            "Polygon",
            "MultiPolygon",
        }:
            raise ValueError(f"Unsupported GeoJSON geometry type: {geometry_type}")

        coordinates = geometry.get("coordinates")

        return {
            "type": geometry_type,
            "coordinates": cls._normalize_coordinates(coordinates),
        }

    def _build_geodataframe(
        self,
        features: list[dict[str, Any]],
    ) -> gpd.GeoDataFrame:
        """Convert downloaded GeoJSON features to a validated GeoDataFrame."""
        if not features:
            return gpd.GeoDataFrame(
                {"geometry": []},
                geometry="geometry",
                crs=self.OUTPUT_CRS,
            )

        records: list[dict[str, Any]] = []

        for index, feature in enumerate(features):
            if not isinstance(feature, dict):
                raise TypeError(f"Invalid GeoJSON feature at index {index}.")

            properties = feature.get("properties") or {}

            if not isinstance(properties, dict):
                raise TypeError(f"Invalid properties at feature index {index}.")

            object_id = properties.get("OBJECTID")
            geometry = feature.get("geometry")

            object_id = properties.get("OBJECTID")

            if not isinstance(properties, dict):
                raise TypeError(f"Invalid properties at feature index {index}.")

            if not isinstance(geometry, dict):
                raise ValueError(f"Feature {object_id or index} has no valid geometry.")

            try:
                normalized_geometry = self._normalize_geojson_geometry(geometry)
                shapely_geometry = shape(normalized_geometry)

            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid geometry in feature {object_id or index}: {error}"
                ) from error

            if shapely_geometry.is_empty:
                raise ValueError(f"Feature {object_id or index} has empty geometry.")

            if not shapely_geometry.is_valid:
                raise ValueError(f"Feature {object_id or index} has invalid geometry.")

            records.append(
                {
                    **properties,
                    "geometry": shapely_geometry,
                }
            )

        gdf = gpd.GeoDataFrame(
            records,
            geometry="geometry",
            crs=self.OUTPUT_CRS,
        )

        if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
            raise ValueError("Downloaded data contains null or empty geometry.")

        if not gdf.geometry.is_valid.all():
            invalid_count = int((~gdf.geometry.is_valid).sum())
            raise ValueError(
                f"Downloaded data contains {invalid_count} invalid geometries."
            )

        return gdf

    def _save_geodataframe(
        self,
        gdf: gpd.GeoDataFrame,
        output_path: Path,
    ) -> Path:
        """Write a GeoJSON file atomically and verify the saved feature count."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = output_path.with_name(f".{output_path.stem}.tmp.geojson")

        try:
            gdf.to_file(
                temporary_path,
                driver="GeoJSON",
                index=False,
            )

            saved = gpd.read_file(temporary_path)

            if len(saved) != len(gdf):
                raise RuntimeError(
                    "Saved GeoJSON feature count does not match source data."
                )

            if saved.crs is None or saved.crs.to_epsg() != 4326:
                raise RuntimeError("Saved GeoJSON CRS is not EPSG:4326.")

            temporary_path.replace(output_path)

        except Exception:
            if temporary_path.exists():
                temporary_path.unlink()
            raise

        return output_path

    def _download_layer(
        self,
        source_key: str,
        service_url: str,
        layer_name: str,
        layer_id: int,
    ) -> dict[str, Any]:
        """Download and validate one configured ArcGIS layer."""
        layer_url = f"{service_url.rstrip('/')}/{layer_id}"
        query_url = f"{layer_url}/query"

        layer_metadata = self._get_layer_metadata(layer_url)
        object_id_field = layer_metadata["object_id_field"]

        object_ids = self._get_object_ids(query_url)

        if not object_ids:
            return {
                "status": "EMPTY",
                "source_key": source_key,
                "layer_name": layer_name,
                "layer_id": layer_id,
                "object_id_field": object_id_field,
                "feature_count": 0,
                "output_path": None,
                "metadata": layer_metadata,
            }

        batch_size = min(
            layer_metadata["max_record_count"],
            self.DEFAULT_MAX_BATCH_SIZE,
        )

        features = self._download_batches(
            query_url=query_url,
            object_ids=object_ids,
            batch_size=batch_size,
        )

        if len(features) != len(object_ids):
            raise RuntimeError(
                f"Feature count mismatch for {source_key}/{layer_name}: "
                f"{len(features)} features downloaded, "
                f"{len(object_ids)} ObjectIDs returned."
            )

        gdf = self._build_geodataframe(features)

        if object_id_field not in gdf.columns:
            raise ValueError(
                f"Downloaded data is missing ObjectID field '{object_id_field}'."
            )

        downloaded_ids = gdf[object_id_field].tolist()

        if len(downloaded_ids) != len(set(downloaded_ids)):
            raise ValueError(f"Duplicate ObjectIDs found in {source_key}/{layer_name}.")

        if set(downloaded_ids) != set(object_ids):
            raise RuntimeError(
                f"Downloaded ObjectIDs do not match queried ObjectIDs "
                f"for {source_key}/{layer_name}."
            )

        output_path = self.config.resolve_path(
            self.OUTPUT_DIRECTORY / f"{source_key}_{layer_name}.geojson"
        )

        saved_path = self._save_geodataframe(gdf, output_path)

        return {
            "status": "SUCCESS",
            "source_key": source_key,
            "layer_name": layer_name,
            "layer_id": layer_id,
            "object_id_field": object_id_field,
            "feature_count": len(gdf),
            "batch_size": batch_size,
            "batch_count": (len(object_ids) + batch_size - 1) // batch_size,
            "geometry_type": layer_metadata["geometry_type"],
            "crs": self.OUTPUT_CRS,
            "output_path": str(saved_path),
            "metadata": layer_metadata,
        }

    def download_source(
        self,
        source_key: str,
        source_config: dict[str, Any],
    ) -> dict[str, Any]:
        """Download all configured layers from one source."""
        service_url = source_config.get("service_url")
        layers_config = source_config.get("layers")

        if not isinstance(service_url, str) or not service_url.strip():
            raise ValueError(f"Source '{source_key}' has no valid service_url.")

        if not isinstance(layers_config, dict) or not layers_config:
            raise ValueError(f"Source '{source_key}' has no configured layers.")

        layer_results: dict[str, Any] = {}

        for layer_name, layer_config in layers_config.items():
            layer_id = self._normalize_layer_id(
                layer_name,
                layer_config,
            )

            try:
                layer_results[layer_name] = self._download_layer(
                    source_key=source_key,
                    service_url=service_url,
                    layer_name=layer_name,
                    layer_id=layer_id,
                )

            except (RuntimeError, ValueError, TypeError, KeyError) as error:
                self.logger.exception(
                    "Water layer download failed: %s/%s",
                    source_key,
                    layer_name,
                )

                layer_results[layer_name] = {
                    "status": "FAILED",
                    "source_key": source_key,
                    "layer_name": layer_name,
                    "layer_id": layer_id,
                    "error": str(error),
                }

        return {
            "name": source_config.get("name", source_key),
            "provider": source_config.get("provider"),
            "service_url": service_url,
            "layers": layer_results,
        }

    def download_sources(self) -> dict[str, Any]:
        """Download all enabled configured water sources."""
        water_config = self._get_water_config()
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

            sources[source_key] = self.download_source(
                source_key,
                source_config,
            )

        layer_results = [
            layer
            for source in sources.values()
            for layer in source.get("layers", {}).values()
        ]

        successful_layers = sum(
            layer.get("status") == "SUCCESS" for layer in layer_results
        )
        empty_layers = sum(layer.get("status") == "EMPTY" for layer in layer_results)
        failed_layers = sum(layer.get("status") == "FAILED" for layer in layer_results)
        total_features = sum(layer.get("feature_count", 0) for layer in layer_results)

        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "aoi": self.aoi_metadata,
            "configuration": {
                "include_all_identified_potential_sources": water_config.get(
                    "include_all_identified_potential_sources"
                ),
                "excluded_categories": water_config.get("exclude", []),
                "category_filter_applied": False,
            },
            "summary": {
                "configured_sources": len(sources_config),
                "successful_layers": successful_layers,
                "empty_layers": empty_layers,
                "failed_layers": failed_layers,
                "total_features_downloaded": total_features,
            },
            "sources": sources,
        }

    def save_report(self, report: dict[str, Any]) -> Path:
        """Save download metadata as JSON."""
        output_path = self.config.resolve_path(self.DEFAULT_METADATA_PATH)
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
        """Download configured water sources and save the metadata report."""
        report = self.download_sources()
        report_path = self.save_report(report)

        return {
            "download": report,
            "report_path": str(report_path),
        }
