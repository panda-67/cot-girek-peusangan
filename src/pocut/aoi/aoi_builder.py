"""Build the Pocut regional and elephant-track AOIs."""

from pathlib import Path
from typing import Any, ClassVar

import geopandas as gpd
from shapely.geometry.base import BaseGeometry

from pocut.core.config import ProjectConfig


class AOIBuilder:
    """Build AOIs from administrative boundaries and elephant evidence points."""

    WORKING_CRS: ClassVar[str] = "EPSG:32647"
    OUTPUT_CRS: ClassVar[str] = "EPSG:4326"

    BUFFER_DISTANCE: ClassVar[float] = 1000.0
    MINIMUM_POINT_COUNT: ClassVar[int] = 3

    BOUNDARY_FILES: ClassVar[dict[str, Path]] = {
        "aceh_utara": Path("data/raw/boundaries/aceh_utara.geojson"),
        "bener_meriah": Path("data/raw/boundaries/bener_meriah.geojson"),
    }

    POINTS_FILE: ClassVar[Path] = Path(
        "data/raw/elephant_evidence/elephant_track_points.geojson"
    )

    DEFAULT_OUTPUT_DIR: ClassVar[Path] = Path("data/processed/aoi")

    def __init__(
        self,
        config: ProjectConfig,
        buffer_distance: float = BUFFER_DISTANCE,
        output_dir: Path | str | None = None,
    ) -> None:
        if buffer_distance <= 0:
            raise ValueError("Buffer distance must be greater than zero.")

        if config.spatial.get("crs") != self.WORKING_CRS:
            raise ValueError(f"AOI working CRS must be {self.WORKING_CRS}.")

        self.config = config
        self.buffer_distance = float(buffer_distance)

        self.output_dir = (
            config.resolve_path(output_dir)
            if output_dir is not None
            else config.resolve_path(self.DEFAULT_OUTPUT_DIR)
        )

        self.regional_aoi: BaseGeometry | None = None
        self.convex_hull: BaseGeometry | None = None
        self.buffered_aoi: BaseGeometry | None = None
        self.points: gpd.GeoDataFrame | None = None
        self.clipped_aoi: BaseGeometry | None = None

    def _load_vector(self, path: Path) -> gpd.GeoDataFrame:
        """Read a vector file and validate its CRS and geometries."""
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")

        gdf = gpd.read_file(path)

        if gdf.empty:
            raise ValueError(f"Input dataset is empty: {path}")

        if gdf.crs is None:
            raise ValueError(f"Input dataset has no CRS: {path}")

        if gdf.geometry.isna().any():
            raise ValueError(f"Null geometries found in: {path}")

        if gdf.geometry.is_empty.any():
            raise ValueError(f"Empty geometries found in: {path}")

        if not gdf.geometry.is_valid.all():
            raise ValueError(f"Invalid geometries found in: {path}")

        return gdf.to_crs(self.WORKING_CRS)

    def load_boundaries(self) -> list[gpd.GeoDataFrame]:
        """Load and reproject the two administrative boundaries."""
        boundaries = []

        for region, relative_path in self.BOUNDARY_FILES.items():
            path = self.config.resolve_path(relative_path)
            gdf = self._load_vector(path)

            if len(gdf) != 1:
                raise ValueError(
                    f"Expected one feature for {region}; found {len(gdf)}."
                )

            if not gdf.geom_type.isin(["Polygon", "MultiPolygon"]).all():
                raise TypeError(f"Boundary geometry for {region} must be polygonal.")

            boundaries.append(gdf)

        return boundaries

    def load_elephant_points(self) -> gpd.GeoDataFrame:
        """Load and validate elephant evidence points."""
        path = self.config.resolve_path(self.POINTS_FILE)
        points = self._load_vector(path)

        if not points.geom_type.eq("Point").all():
            raise TypeError("All elephant evidence geometries must be Points.")

        if len(points) < self.MINIMUM_POINT_COUNT:
            raise ValueError(
                f"At least {self.MINIMUM_POINT_COUNT} points are required "
                f"to build a convex hull; found {len(points)}."
            )

        self.points = points
        return points

    def build_regional_aoi(
        self,
        boundaries: list[gpd.GeoDataFrame],
    ) -> BaseGeometry:
        """Union Aceh Utara and Bener Meriah administrative boundaries."""
        if not boundaries:
            raise ValueError("No administrative boundaries were provided.")

        geometries = [
            geometry for boundary in boundaries for geometry in boundary.geometry
        ]

        regional = gpd.GeoSeries(
            geometries,
            crs=self.WORKING_CRS,
        ).union_all()

        if regional.is_empty or not regional.is_valid:
            raise ValueError("Regional AOI is empty or invalid.")

        self.regional_aoi = regional
        return regional

    def build_convex_hull(
        self,
        points: gpd.GeoDataFrame,
    ) -> BaseGeometry:
        """Build one convex hull around all elephant evidence points."""
        if points.empty:
            raise ValueError("Cannot build a convex hull from empty points.")

        hull = points.geometry.union_all().convex_hull

        if hull.is_empty or not hull.is_valid:
            raise ValueError("Convex hull is empty or invalid.")

        self.convex_hull = hull
        return hull

    def build_buffered_aoi(
        self,
        convex_hull: BaseGeometry,
    ) -> BaseGeometry:
        """Buffer the convex hull outward without administrative clipping."""
        buffered = convex_hull.buffer(self.buffer_distance)

        if buffered.is_empty or not buffered.is_valid:
            raise ValueError("Buffered AOI is empty or invalid.")

        if buffered.geom_type not in ("Polygon", "MultiPolygon"):
            raise TypeError(f"Unexpected buffered geometry type: {buffered.geom_type}")

        self.buffered_aoi = buffered
        return buffered

    def build_clipped_aoi(self) -> BaseGeometry:
        """Clip the buffered AOI to the regional administrative boundary."""
        if self.buffered_aoi is None:
            raise RuntimeError("Buffered AOI has not been built.")

        if self.regional_aoi is None:
            raise RuntimeError("Regional AOI has not been built.")

        clipped = self.buffered_aoi.intersection(self.regional_aoi)

        if clipped.is_empty or not clipped.is_valid:
            raise ValueError("Clipped AOI is empty or invalid.")

        if clipped.geom_type not in ("Polygon", "MultiPolygon"):
            raise TypeError(f"Unexpected clipped AOI geometry: {clipped.geom_type}")

        self.clipped_aoi = clipped
        return clipped

    def validate_aoi(
        self,
        buffered_aoi: BaseGeometry,
        points: gpd.GeoDataFrame,
    ) -> dict[str, Any]:
        """Validate final AOI geometry and evidence-point coverage."""
        point_union = points.geometry.union_all()

        if not buffered_aoi.covers(point_union):
            raise ValueError(
                "The buffered AOI does not cover all elephant evidence points."
            )

        outside_regional = None
        if self.regional_aoi is not None:
            outside_regional = buffered_aoi.difference(self.regional_aoi)

        return {
            "geometry_type": buffered_aoi.geom_type,
            "is_valid": buffered_aoi.is_valid,
            "area_km2": buffered_aoi.area / 1_000_000,
            "point_count": len(points),
            "all_points_covered": True,
            "outside_regional_area_km2": (
                outside_regional.area / 1_000_000
                if outside_regional is not None
                else None
            ),
        }

    def _save_geojson(
        self,
        geometry: BaseGeometry,
        filename: str,
        properties: dict[str, Any],
    ) -> Path:
        """Save a geometry as a WGS84 GeoJSON FeatureCollection."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        gdf = gpd.GeoDataFrame(
            [properties],
            geometry=[geometry],
            crs=self.WORKING_CRS,
        ).to_crs(self.OUTPUT_CRS)

        output_path = self.output_dir / filename
        temporary_path = output_path.with_suffix(".geojson.tmp")

        gdf.to_file(
            temporary_path,
            driver="GeoJSON",
            index=False,
        )

        temporary_path.replace(output_path)

        return output_path

    def save_outputs(self) -> dict[str, Path]:
        """Save regional, buffered-track, and final focus AOIs."""
        if self.regional_aoi is None or self.buffered_aoi is None:
            raise RuntimeError("AOI geometries are not available. Call run() first.")

        if self.clipped_aoi is None:
            raise RuntimeError("Clipped AOI has not been built.")

        clipped_path = self._save_geojson(
            self.clipped_aoi,
            "aoi_focus_clipped.geojson",
            {
                "name": "Pocut Focus AOI Clipped",
                "method": "ConvexHull + Buffer + Administrative Intersection",
                "buffer_m": self.buffer_distance,
                "administrative_clipping": True,
            },
        )

        regional_path = self._save_geojson(
            self.regional_aoi,
            "aoi_regional.geojson",
            {"name": "Regional AOI", "source": "FAO GAUL 2025 Level 2"},
        )

        buffered_path = self._save_geojson(
            self.buffered_aoi,
            "aoi_buffered_tracks.geojson",
            {
                "name": "Buffered Elephant Tracks",
                "method": "ConvexHull + Buffer",
                "buffer_m": self.buffer_distance,
            },
        )

        focus_path = self._save_geojson(
            self.buffered_aoi,
            "aoi_focus.geojson",
            {
                "name": "Pocut Focus AOI",
                "method": "ConvexHull + Buffer",
                "buffer_m": self.buffer_distance,
                "administrative_clipping": False,
            },
        )

        return {
            "regional": regional_path,
            "buffered_tracks": buffered_path,
            "focus": focus_path,
            "focus_clipped": clipped_path,
        }

    def run(self) -> dict[str, Any]:
        """Execute the complete AOI construction workflow."""
        boundaries = self.load_boundaries()
        points = self.load_elephant_points()

        regional = self.build_regional_aoi(boundaries)
        hull = self.build_convex_hull(points)
        buffered = self.build_buffered_aoi(hull)
        clipped = self.build_clipped_aoi()

        validation = self.validate_aoi(buffered, points)
        outputs = self.save_outputs()

        return {
            "validation": validation,
            "outputs": outputs,
        }
