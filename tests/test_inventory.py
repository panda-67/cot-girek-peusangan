import json

import rasterio
from rasterio.transform import from_origin

from pocut.core.inventory import DataInventory


def test_scan_empty_directories(tmp_path):
    (tmp_path / "data/raw").mkdir(parents=True)
    (tmp_path / "data/interim").mkdir(parents=True)
    (tmp_path / "data/processed").mkdir(parents=True)

    inventory = DataInventory(tmp_path)
    records = inventory.scan()

    assert records == []


def test_inspect_unsupported_file(tmp_path):
    file_path = tmp_path / "data/raw/example.txt"
    file_path.parent.mkdir(parents=True)
    file_path.write_text("Pocut inventory test.")

    inventory = DataInventory(tmp_path)
    record = inventory.inspect(file_path)

    assert record["category"] == "unknown"
    assert record["status"] == "unsupported"


def test_inspect_raster(tmp_path):
    raster_path = tmp_path / "data/raw/test.tif"
    raster_path.parent.mkdir(parents=True)

    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=1,
        dtype="uint8",
        crs="EPSG:32647",
        transform=from_origin(500000, 600000, 10, 10),
        nodata=255,
    ) as dataset:
        dataset.write(__import__("numpy").zeros((1, 10, 10), dtype="uint8"))

    inventory = DataInventory(tmp_path)
    record = inventory.inspect(raster_path)

    assert record["status"] == "success"
    assert record["category"] == "raster"
    assert record["metadata"]["crs"] == "EPSG:32647"
    assert record["metadata"]["width"] == 10
    assert record["metadata"]["height"] == 10
    assert record["metadata"]["nodata"] == 255


def test_export_inventory_json(tmp_path):
    file_path = tmp_path / "data/raw/example.txt"
    file_path.parent.mkdir(parents=True)
    file_path.write_text("Test inventory.")

    inventory = DataInventory(tmp_path)
    inventory.scan()

    output_path = inventory.export_json("data/outputs/reports/inventory.json")

    assert output_path.is_file()

    report = json.loads(output_path.read_text(encoding="utf-8"))

    assert report["file_count"] == 1
    assert report["unsupported"] == 1
