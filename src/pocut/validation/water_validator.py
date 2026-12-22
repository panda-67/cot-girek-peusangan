import json
import logging
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import geopandas as gpd
import pandas as pd
from shapely import union_all
from shapely.geometry import GeometryCollection, LinearRing, LineString, MultiLineString
from shapely.geometry.base import BaseGeometry

from pocut.core.config import ProjectConfig
from pocut.core.paths import PathManager
from pocut.core.spatial import SpatialConfig
from pocut.validation.spatial_validator import ValidationResult
from pocut.validation.vector_validator import VectorValidator


class WaterValidator:
    """Validate and diagnose RBI BIG hydrographic vector datasets."""

    AOI_RELATIVE_PATH: ClassVar[Path] = Path("data/processed/aoi/aoi_focus.geojson")
    REPORT_RELATIVE_PATH: ClassVar[Path] = Path(
        "data/interim/water/water_validation.json"
    )

    SOURCE_FILENAME_TEMPLATE: ClassVar[str] = "{source_key}_water_lines.geojson"

    REQUIRED_FIELDS: ClassVar[tuple[str, ...]] = (
        "OBJECTID",
        "KODE_UNSUR",
        "NAMA_UNSUR",
    )

    EXPECTED_GEOMETRY_TYPES: ClassVar[set[str]] = {
        "LineString",
        "MultiLineString",
    }

    OVERLAP_TOLERANCE_M: ClassVar[float] = 0.01

    KNOWN_CATEGORY_CODES: ClassVar[set[str]] = {
        "60000",
        "60100",
        "60101",
        "60102",
        "60103",
        "60104",
        "60105",
        "60106",
        "60108",
        "60110",
        "60114",
        "60116",
        "60118",
        "60120",
        "60122",
        "60124",
        "60128",
        "60130",
        "60200",
        "60202",
        "60204",
        "60206",
        "60208",
        "60210",
        "60212",
    }

    def __init__(
        self,
        config: ProjectConfig,
        spatial_config: SpatialConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.spatial_config = spatial_config or SpatialConfig(
            crs=config.spatial["crs"],
            nodata=config.spatial["nodata"],
            resolution=config.spatial.get("resolution"),
        )

        self.paths = PathManager(config)
        self.vector_validator = VectorValidator(self.spatial_config)
        self.logger = logger or logging.getLogger(__name__)

        self.analysis_crs = self.spatial_config.crs
        self._aoi_geometry: BaseGeometry | None = None
        self._source_frames: dict[str, gpd.GeoDataFrame] = {}

    def validate(self) -> dict[str, Any]:
        """Validate all enabled water-line sources and export diagnostics."""

        self.logger.info("Starting water source validation.")

        self._source_frames.clear()
        self._load_aoi()

        aoi_geometry = self._aoi_geometry
        if aoi_geometry is None:
            raise RuntimeError("AOI geometry was not initialized.")

        water_config = self.config.water_features
        sources = water_config.get("sources", {})

        if not isinstance(sources, dict):
            raise TypeError("Water source configuration must be a dictionary.")

        enabled_sources: dict[str, dict[str, Any]] = {
            key: value
            for key, value in sources.items()
            if isinstance(value, dict)
            and value.get("enabled", False)
            and isinstance(value.get("layers"), dict)
            and "water_lines" in value["layers"]
        }

        if not enabled_sources:
            raise ValueError("No enabled water-line sources were configured.")

        source_reports: dict[str, Any] = {}

        for source_key, source_config in enabled_sources.items():
            self.logger.info(
                "Validating water source: %s",
                source_key,
            )

            source_reports[source_key] = self._validate_source(
                source_key=source_key,
                source_config=source_config,
            )

        cross_source_diagnostics = self._analyze_cross_source_overlaps()

        report: dict[str, Any] = {
            "project": self.config.project.get(
                "name",
                "Pocut Connectivity",
            ),
            "generated_at": datetime.now(UTC).isoformat(),
            "analysis_crs": self.analysis_crs,
            "aoi": {
                "path": str(self.config.resolve_path(self.AOI_RELATIVE_PATH)),
                "area_km2": round(
                    aoi_geometry.area / 1_000_000,
                    3,
                ),
            },
            "configuration": {
                "include_all_identified_potential_sources": (
                    water_config.get(
                        "include_all_identified_potential_sources",
                        False,
                    )
                ),
                "excluded_categories": water_config.get(
                    "exclude",
                    [],
                ),
                "category_filter_applied": False,
            },
            "summary": self._build_summary(source_reports),
            "cross_source_diagnostics": cross_source_diagnostics,
            "sources": source_reports,
        }

        self._export_report(report)

        self.logger.info(
            "Water validation completed: %s/%s valid sources.",
            report["summary"]["valid_sources"],
            report["summary"]["total_sources"],
        )

        return report

    def _load_aoi(self) -> None:
        """Load and project the analysis AOI."""

        aoi_path = self.config.resolve_path(self.AOI_RELATIVE_PATH)

        if not aoi_path.is_file():
            raise FileNotFoundError(f"AOI file does not exist: {aoi_path}")

        aoi: gpd.GeoDataFrame = gpd.GeoDataFrame(gpd.read_file(aoi_path))

        if aoi.empty:
            raise ValueError("AOI dataset contains no features.")

        if aoi.crs is None:
            raise ValueError("AOI CRS is undefined.")

        aoi = aoi.to_crs(self.analysis_crs)

        geometries = gpd.GeoSeries(aoi["geometry"], crs=aoi.crs)

        valid_geometries = geometries[
            geometries.notna() & ~geometries.is_empty & geometries.is_valid
        ]

        if len(valid_geometries) == 0:
            raise ValueError("AOI contains no valid geometries.")

        aoi_geometry = union_all(list(valid_geometries))

        if aoi_geometry.is_empty:
            raise ValueError("AOI union geometry is empty.")

        self._aoi_geometry = aoi_geometry

        self.logger.info(
            "AOI loaded: %.3f km² in %s.",
            aoi_geometry.area / 1_000_000,
            self.analysis_crs,
        )

    def _validate_source(
        self,
        source_key: str,
        source_config: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate and analyze one water-line source."""

        filename = self.SOURCE_FILENAME_TEMPLATE.format(
            source_key=source_key,
        )

        source_path = self.paths.get("raw_water") / filename

        if not source_path.is_file():
            return self._failed_source_report(
                source_key=source_key,
                source_config=source_config,
                message=f"Source file does not exist: {source_path}",
            )

        metadata, vector_result = self.vector_validator.inspect(source_path)

        if metadata is None:
            return {
                "name": source_config.get("name", source_key),
                "provider": source_config.get("provider"),
                "status": "FAILED",
                "feature_count": 0,
                "is_valid": False,
                "errors": vector_result.errors,
                "warnings": vector_result.warnings,
                "diagnostics": {},
            }

        result = ValidationResult()

        for error in vector_result.errors:
            result.add_error(error)

        for warning in vector_result.warnings:
            result.add_warning(warning)

        try:
            gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(gpd.read_file(source_path))

            if gdf.crs is None:
                result.add_error("Source CRS is undefined.")

                return self._source_report(
                    source_key,
                    source_config,
                    len(gdf),
                    result,
                    {},
                )

            self._validate_attributes(gdf, result)
            self._validate_geometries(gdf, result)

            missing_fields = [
                field for field in self.REQUIRED_FIELDS if field not in gdf.columns
            ]

            if missing_fields:
                return self._source_report(
                    source_key,
                    source_config,
                    len(gdf),
                    result,
                    {
                        "analysis_skipped": ("Required attributes are unavailable."),
                        "missing_fields": missing_fields,
                    },
                )

            analysis_gdf = gdf.to_crs(self.analysis_crs)

            valid_analysis_gdf = self._get_valid_analysis_frame(analysis_gdf)

            self._source_frames[source_key] = valid_analysis_gdf

            diagnostics = self._analyze_dataset(
                analysis_gdf=analysis_gdf,
            )

            return self._source_report(
                source_key=source_key,
                source_config=source_config,
                feature_count=len(gdf),
                result=result,
                diagnostics=diagnostics,
            )

        except Exception as exc:
            self.logger.exception(
                "Failed to validate water source %s.",
                source_key,
            )

            result.add_error(f"Water source validation failed: {exc}")

            return self._source_report(
                source_key=source_key,
                source_config=source_config,
                feature_count=metadata.feature_count,
                result=result,
                diagnostics={},
            )

    @staticmethod
    def _failed_source_report(
        source_key: str,
        source_config: dict[str, Any],
        message: str,
    ) -> dict[str, Any]:
        """Build a failed source report."""

        return {
            "name": source_config.get(
                "name",
                source_key,
            ),
            "provider": source_config.get("provider"),
            "status": "FAILED",
            "feature_count": 0,
            "is_valid": False,
            "errors": [message],
            "warnings": [],
            "diagnostics": {},
        }

    def _validate_attributes(
        self,
        gdf: gpd.GeoDataFrame,
        result: ValidationResult,
    ) -> None:
        """Validate required attributes and OBJECTID uniqueness."""

        missing_fields = [
            field for field in self.REQUIRED_FIELDS if field not in gdf.columns
        ]

        if missing_fields:
            result.add_error(f"Missing required attributes: {missing_fields}")

        for field in self.REQUIRED_FIELDS:
            if field not in gdf.columns:
                continue

            null_count = len(gdf[field][gdf[field].isna()])

            if null_count > 0:
                result.add_error(
                    f"Attribute {field} contains {null_count} null values."
                )

        if "OBJECTID" not in gdf.columns:
            return

        object_ids = gdf["OBJECTID"].dropna()
        duplicate_count = int(object_ids.duplicated(keep=False).sum())

        if duplicate_count:
            result.add_error(
                f"Found {duplicate_count} records with duplicated OBJECTID values."
            )

    def _validate_geometries(
        self,
        gdf: gpd.GeoDataFrame,
        result: ValidationResult,
    ) -> None:
        """Validate geometry integrity and expected geometry types."""

        geometry = gdf.geometry

        if geometry is None:
            result.add_error("Source geometry column is unavailable.")
            return

        null_count = int(geometry.isna().sum())
        empty_count = int(geometry.is_empty.sum())

        invalid_mask = geometry.notna() & ~geometry.is_empty & ~geometry.is_valid

        invalid_count = int(invalid_mask.sum())

        if null_count:
            result.add_error(f"Found {null_count} features with null geometry.")

        if empty_count:
            result.add_error(f"Found {empty_count} features with empty geometry.")

        if invalid_count:
            result.add_error(f"Found {invalid_count} features with invalid geometry.")

        geometry_types = set(geometry.dropna().geom_type.unique())

        unexpected_types = geometry_types - self.EXPECTED_GEOMETRY_TYPES

        if unexpected_types:
            result.add_error(f"Unexpected geometry types: {sorted(unexpected_types)}.")

    @staticmethod
    def _get_valid_analysis_frame(
        gdf: gpd.GeoDataFrame,
    ) -> gpd.GeoDataFrame:
        """Return valid non-empty geometries for spatial analysis."""

        geometry = gdf.geometry

        if geometry is None:
            return gdf.iloc[0:0].copy()

        valid_mask = geometry.notna() & ~geometry.is_empty & geometry.is_valid

        return gdf.loc[valid_mask].copy()

    def _analyze_dataset(
        self,
        analysis_gdf: gpd.GeoDataFrame,
    ) -> dict[str, Any]:
        """Run category, duplicate, overlap, and length diagnostics."""

        valid_gdf = self._get_valid_analysis_frame(analysis_gdf)

        return {
            "category_distribution": self._analyze_categories(valid_gdf),
            "duplicate_geometry": self._analyze_duplicates(valid_gdf),
            "spatial_overlap": self._analyze_overlaps(valid_gdf),
            "length_statistics": self._calculate_lengths(valid_gdf),
            "geometry_diagnostics": {
                "valid_geometry_count": len(valid_gdf),
                "excluded_geometry_count": (len(analysis_gdf) - len(valid_gdf)),
            },
        }

    def _analyze_categories(
        self,
        gdf: gpd.GeoDataFrame,
    ) -> dict[str, Any]:
        """Summarize category counts and unknown category codes."""

        category_counts: Counter[tuple[str | None, str | None]] = Counter()
        unknown_codes: set[str] = set()

        for code, name in gdf[["KODE_UNSUR", "NAMA_UNSUR"]].itertuples(
            index=False, name=None
        ):
            code_label = str(code) if pd.notna(code) else None
            name_label = str(name) if pd.notna(name) else None

            category_counts[(code_label, name_label)] += 1

            if code_label is not None and code_label not in self.KNOWN_CATEGORY_CODES:
                unknown_codes.add(code_label)

        categories = [
            {
                "code": code,
                "name": name,
                "feature_count": count,
            }
            for (code, name), count in sorted(
                category_counts.items(),
                key=lambda item: (
                    item[0][0] or "",
                    item[0][1] or "",
                ),
            )
        ]

        return {
            "categories": categories,
            "category_count": len(categories),
            "unknown_category_codes": sorted(unknown_codes),
        }

    @staticmethod
    def _normalized_geometry_key(
        geometry: BaseGeometry,
    ) -> bytes:
        """Return normalized WKB for exact geometry comparison."""

        return geometry.normalize().wkb

    def _analyze_duplicates(
        self,
        gdf: gpd.GeoDataFrame,
    ) -> dict[str, Any]:
        """Identify exact duplicate geometries."""

        geometry_groups: dict[bytes, list[int]] = defaultdict(list)

        for index, geometry in enumerate(gdf.geometry):
            if geometry is None or geometry.is_empty:
                continue

            key = self._normalized_geometry_key(geometry)
            geometry_groups[key].append(index)

        duplicate_groups = [
            indices for indices in geometry_groups.values() if len(indices) > 1
        ]

        duplicate_feature_count = sum(len(indices) - 1 for indices in duplicate_groups)

        return {
            "unique_geometry_count": len(geometry_groups),
            "duplicate_group_count": len(duplicate_groups),
            "duplicate_feature_count": duplicate_feature_count,
        }

    def _analyze_overlaps(
        self,
        gdf: gpd.GeoDataFrame,
    ) -> dict[str, Any]:
        """Identify overlapping line features within one source."""

        return self._calculate_pairwise_overlaps(
            gdf,
            compare_sources=False,
        )

    def _analyze_cross_source_overlaps(
        self,
    ) -> dict[str, Any]:
        """Identify overlapping line features across different sources."""

        if len(self._source_frames) < 2:
            return {
                "status": "INSUFFICIENT_SOURCES",
                "overlap_pair_count": 0,
                "overlap_length_m": 0.0,
                "source_pair_statistics": [],
            }

        frames: list[gpd.GeoDataFrame] = []

        for source_key, frame in self._source_frames.items():
            if frame.empty:
                continue

            source_frame = frame.copy()
            source_frame["_source_key"] = source_key
            frames.append(source_frame)

        if len(frames) < 2:
            return {
                "status": "INSUFFICIENT_DATA",
                "overlap_pair_count": 0,
                "overlap_length_m": 0.0,
                "source_pair_statistics": [],
            }

        combined: gpd.GeoDataFrame = gpd.GeoDataFrame(
            pd.concat(
                frames,
                ignore_index=True,
            ),
            geometry="geometry",
            crs=self.analysis_crs,
        )

        statistics = self._calculate_pairwise_overlaps(
            combined,
            compare_sources=True,
        )

        statistics["status"] = "COMPLETED"

        return statistics

    def _calculate_pairwise_overlaps(
        self,
        gdf: gpd.GeoDataFrame,
        compare_sources: bool,
    ) -> dict[str, Any]:
        """Calculate pairwise line overlap using a spatial index."""

        if len(gdf) < 2:
            return {
                "overlap_pair_count": 0,
                "overlap_length_m": 0.0,
                "overlap_tolerance_m": self.OVERLAP_TOLERANCE_M,
                "category_pair_statistics": [],
            }

        if compare_sources and "_source_key" not in gdf.columns:
            raise ValueError(
                "Source identifiers are required for cross-source analysis."
            )

        spatial_index = gdf.sindex

        geometries = gdf.geometry.to_list()
        codes = gdf["KODE_UNSUR"].to_list()
        names = gdf["NAMA_UNSUR"].to_list()

        source_keys: list[str] | None = None

        if compare_sources:
            source_keys = gdf["_source_key"].to_list()

        pair_counts: Counter[tuple[str, ...]] = Counter()
        pair_lengths: defaultdict[tuple[str, ...], float] = defaultdict(float)

        overlap_pair_count = 0
        total_overlap_length = 0.0

        for first_index, first_geometry in enumerate(geometries):
            if first_geometry is None or first_geometry.is_empty:
                continue

            candidate_indices = spatial_index.query(first_geometry)

            for candidate_index in candidate_indices:
                second_index = int(candidate_index)

                if second_index <= first_index:
                    continue

                if (
                    source_keys is not None
                    and source_keys[first_index] == source_keys[second_index]
                ):
                    continue

                second_geometry = geometries[second_index]

                if second_geometry is None or second_geometry.is_empty:
                    continue

                if not first_geometry.intersects(second_geometry):
                    continue

                intersection = first_geometry.intersection(second_geometry)

                overlap_length = self._extract_line_length(intersection)

                if overlap_length <= self.OVERLAP_TOLERANCE_M:
                    continue

                first_category = self._category_label(
                    codes[first_index],
                    names[first_index],
                )

                second_category = self._category_label(
                    codes[second_index],
                    names[second_index],
                )

                category_pair = tuple(
                    sorted(
                        (
                            first_category,
                            second_category,
                        )
                    )
                )

                if source_keys is not None:
                    source_pair = tuple(
                        sorted(
                            (
                                source_keys[first_index],
                                source_keys[second_index],
                            )
                        )
                    )

                    key = (
                        source_pair[0],
                        source_pair[1],
                        category_pair[0],
                        category_pair[1],
                    )
                else:
                    key = category_pair

                overlap_pair_count += 1
                total_overlap_length += overlap_length

                pair_counts[key] += 1
                pair_lengths[key] += overlap_length

        if compare_sources:
            category_statistics = [
                {
                    "source_a": key[0],
                    "source_b": key[1],
                    "category_a": key[2],
                    "category_b": key[3],
                    "overlap_pair_count": pair_counts[key],
                    "pairwise_overlap_length_m": round(
                        pair_lengths[key],
                        3,
                    ),
                }
                for key in sorted(pair_counts)
            ]
        else:
            category_statistics = [
                {
                    "category_a": key[0],
                    "category_b": key[1],
                    "overlap_pair_count": pair_counts[key],
                    "pairwise_overlap_length_m": round(
                        pair_lengths[key],
                        3,
                    ),
                }
                for key in sorted(pair_counts)
            ]

        return {
            "overlap_pair_count": overlap_pair_count,
            "overlap_length_m": round(
                total_overlap_length,
                3,
            ),
            "overlap_tolerance_m": self.OVERLAP_TOLERANCE_M,
            "length_interpretation": (
                "Sum of pairwise line-intersection lengths. "
                "Not a unique network length."
            ),
            "category_pair_statistics": category_statistics,
        }

    @staticmethod
    def _extract_line_length(
        geometry: BaseGeometry,
    ) -> float:
        """Extract line length from an intersection geometry."""

        if geometry.is_empty:
            return 0.0

        if isinstance(
            geometry,
            (LineString, LinearRing, MultiLineString),
        ):
            return float(geometry.length)

        if isinstance(geometry, GeometryCollection):
            return sum(
                WaterValidator._extract_line_length(part) for part in geometry.geoms
            )

        return 0.0

    @staticmethod
    def _category_label(
        code: Any,
        name: Any,
    ) -> str:
        """Build a stable category label."""

        code_label = str(code) if pd.notna(code) else "NULL"
        name_label = str(name) if pd.notna(name) else "NULL"

        return f"{code_label} - {name_label}"

    def _calculate_lengths(
        self,
        gdf: gpd.GeoDataFrame,
    ) -> dict[str, Any]:
        """Calculate line lengths by category inside and outside AOI."""

        aoi_geometry = self._aoi_geometry

        if aoi_geometry is None:
            raise RuntimeError("AOI has not been loaded.")

        total_lengths: defaultdict[str, float] = defaultdict(float)
        inside_lengths: defaultdict[str, float] = defaultdict(float)

        feature_counts: Counter[str] = Counter()
        intersecting_counts: Counter[str] = Counter()

        for _, row in gdf.iterrows():
            geometry = row.geometry

            if geometry is None or geometry.is_empty:
                continue

            category = self._category_label(
                row["KODE_UNSUR"],
                row["NAMA_UNSUR"],
            )

            total_lengths[category] += float(geometry.length)
            feature_counts[category] += 1

            if not geometry.intersects(aoi_geometry):
                continue

            intersection = geometry.intersection(aoi_geometry)

            inside_length = self._extract_line_length(intersection)

            inside_lengths[category] += inside_length
            intersecting_counts[category] += 1

        categories = sorted(set(total_lengths) | set(inside_lengths))

        category_statistics = [
            {
                "category": category,
                "feature_count": feature_counts[category],
                "intersecting_feature_count": (intersecting_counts[category]),
                "total_length_km": round(
                    total_lengths[category] / 1000,
                    3,
                ),
                "length_within_aoi_km": round(
                    inside_lengths[category] / 1000,
                    3,
                ),
            }
            for category in categories
        ]

        return {
            "total_length_km": round(
                sum(total_lengths.values()) / 1000,
                3,
            ),
            "length_within_aoi_km": round(
                sum(inside_lengths.values()) / 1000,
                3,
            ),
            "length_interpretation": (
                "Record-based sum. Overlapping and duplicate features "
                "are not dissolved before length calculation."
            ),
            "categories": category_statistics,
            "measurement_crs": self.analysis_crs,
        }

    @staticmethod
    def _source_report(
        source_key: str,
        source_config: dict[str, Any],
        feature_count: int,
        result: ValidationResult,
        diagnostics: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a report record for one source."""

        return {
            "name": source_config.get(
                "name",
                source_key,
            ),
            "provider": source_config.get("provider"),
            "status": ("SUCCESS" if result.is_valid else "FAILED"),
            "feature_count": feature_count,
            "is_valid": result.is_valid,
            "errors": result.errors,
            "warnings": result.warnings,
            "diagnostics": diagnostics,
        }

    @staticmethod
    def _build_summary(
        source_reports: dict[str, Any],
    ) -> dict[str, Any]:
        """Aggregate validation status and feature counts."""

        total_sources = len(source_reports)

        valid_sources = sum(
            bool(report.get("is_valid", False)) for report in source_reports.values()
        )

        total_features = sum(
            int(report.get("feature_count", 0)) for report in source_reports.values()
        )

        total_errors = sum(
            len(report.get("errors", [])) for report in source_reports.values()
        )

        total_warnings = sum(
            len(report.get("warnings", [])) for report in source_reports.values()
        )

        return {
            "total_sources": total_sources,
            "valid_sources": valid_sources,
            "invalid_sources": total_sources - valid_sources,
            "total_features": total_features,
            "total_errors": total_errors,
            "total_warnings": total_warnings,
        }

    def _export_report(
        self,
        report: dict[str, Any],
    ) -> Path:
        """Export validation report as JSON."""

        output_path = self.config.resolve_path(self.REPORT_RELATIVE_PATH)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

        self.logger.info(
            "Water validation report saved: %s",
            output_path,
        )

        return output_path
