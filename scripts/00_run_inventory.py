from pocut.core.config import ProjectConfig
from pocut.core.inventory import DataInventory
from pocut.core.logger import PocutLogger
from pocut.core.paths import PathManager


def main() -> None:
    config = ProjectConfig.load()
    paths = PathManager(config)

    logger = PocutLogger.get_logger(paths.get("logs"))

    inventory = DataInventory(config.project_root)

    logger.info("Starting Pocut data inventory.")

    records = inventory.scan()

    report_path = inventory.export_json(paths.get("reports") / "data_inventory.json")

    logger.info("Inventory completed.")
    logger.info("Files inspected: %s", len(records))
    logger.info("Inventory report: %s", report_path)


if __name__ == "__main__":
    main()
