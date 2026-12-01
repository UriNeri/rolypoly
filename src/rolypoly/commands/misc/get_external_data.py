import os
from pathlib import Path as pt

from rich.console import Console
from rich_click import command, option

from rolypoly.utils.various import extract

console = Console()
global tools
tools = []

# The release date is recorded inside the bundle README. Keep the public
# archive name stable at all mirrors. Zenodo is authoritative: the concept ID
# below resolves to the newest published bundle version, so a release does not
# need to change when a new bundle is published. ZENODO_DATA_URL pins the
# version that was current at release time and is used if that lookup fails.
# NERSC is retained as the last-resort mirror.
NERSC_DATA_URL = (
    "https://portal.nersc.gov/dna/microbial/prokpubs/rolypoly/data/data.tar.gz"
)
ZENODO_CONCEPT_ID = "21639933"
ZENODO_LATEST_RECORD_API = (
    f"https://zenodo.org/api/records/{ZENODO_CONCEPT_ID}/versions/latest"
)
ZENODO_DATA_URL = (
    "https://zenodo.org/records/24709156/files/data.tar.gz?download=1"
)
DATA_ARCHIVE_NAME = "data.tar.gz"


def latest_zenodo_data_url(logger=None) -> str | None:
    """Return the download URL of the newest published bundle, or None if the lookup fails."""
    import requests

    try:
        response = requests.get(ZENODO_LATEST_RECORD_API, timeout=(10, 30))
        response.raise_for_status()
        record = response.json()
        url = next(
            entry["links"]["self"]
            for entry in record["files"]
            if entry["key"] == DATA_ARCHIVE_NAME
        )
    except (OSError, requests.RequestException, KeyError, StopIteration, ValueError) as e:
        if logger:
            logger.warning(f"Could not resolve the latest Zenodo bundle: {e}")
        return None
    if logger:
        version = record.get("metadata", {}).get("version", "unknown")
        logger.info(f"Latest Zenodo bundle: record {record.get('id')}, version {version}")
    return url


def data_source_urls(latest_url: str | None = None) -> tuple[str, ...]:
    """Ordered download sources: latest Zenodo version, pinned Zenodo version, NERSC mirror."""
    ordered = [latest_url, ZENODO_DATA_URL, NERSC_DATA_URL]
    return tuple(dict.fromkeys(url for url in ordered if url))


@command(name="get-data")
@option(
    "--info",
    is_flag=True,
    default=False,
    help="Display current RolyPoly version, installation type, and configuration paths",
)
@option(
    "-rd",
    "--rolypoly-data", # fail-safe 
    "--data-dir",
    required=False,
    help="If you do not want to download the the data to same location as the rolypoly code, specify an alternative path. TODO: remind user to provide such alt path in other scripts? envirometnal variable maybe",
)
def get_data(info, rolypoly_data, log_file, log_level):
    """Download pre-built external data required for RolyPoly.

    This command downloads pre-built databases and reference data from
    a public repository. Reproducible builders are maintained in UriNeri/rolypoly-db.

    Args:
        info (bool): If True, display version and configuration information and exit.
        rolypoly_data (str, optional): Alternative directory to store data. If None,
            uses the default RolyPoly data directory.
        log_file (str, optional): Path to write log messages. Defaults to
            "./get_external_data_logfile.txt".

    """
    import json
    from importlib import resources

    import requests

    from rolypoly.utils.logging.loggit import get_version_info, setup_logging

    logger = setup_logging(log_file, log_level)

    # probably a good time to verify java is present
    from bbmapy.update import ensure_java_availability

    ensure_java_availability()

    # Load configuration first
    config_path = str(resources.files("rolypoly") / "rpconfig.json")

    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)
    else:
        config = {"ROLYPOLY_DATA": ""}

    # Handle --info flag
    if info:
        version_info = get_version_info()
        for key, value in version_info.items():
            logger.info(f"{key}: {value}")
        return 0

    if rolypoly_data is None:
        ROLYPOLY_DATA = pt(str(resources.files("rolypoly"))) / "data"
    else:
        ROLYPOLY_DATA = pt(os.path.abspath(rolypoly_data))

    config["ROLYPOLY_DATA"] = str(ROLYPOLY_DATA)
    os.environ["ROLYPOLY_DATA"] = str(ROLYPOLY_DATA)
    print(os.environ["ROLYPOLY_DATA"])
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

    logger.info(f"Starting data preparation to : {ROLYPOLY_DATA}")

    ROLYPOLY_DATA.mkdir(parents=True, exist_ok=True)

    # Download the tarball.  The archive's release timestamp/name is not used
    # locally: every source is saved as data.tar.gz before extraction.
    logger.info("Downloading data tarball...")
    tar_path = ROLYPOLY_DATA / "data.tar.gz"
    downloaded = False
    for url in data_source_urls(latest_zenodo_data_url(logger)):
        try:
            logger.info(f"Trying data source: {url}")
            with requests.get(url, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                with tar_path.open("wb") as archive:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            archive.write(chunk)
            downloaded = True
            break
        except (OSError, requests.RequestException) as e:
            tar_path.unlink(missing_ok=True)
            logger.warning(f"Failed to download from {url}: {e}")
    if not downloaded:
        logger.error("All configured data sources failed. Aborting.")
        return 1

    logger.info("Extracting data tarball...")
    # Extract directly to ROLYPOLY_DATA
    # The tarball is created with relative paths (README.md, contam/, profiles/, etc.)
    # so it will extract directly to the target directory without wrapper folders
    extract(archive_path=str(tar_path), extract_to=str(ROLYPOLY_DATA))

    # Clean up the tarball
    tar_path.unlink()

    logger.info(f"Finished fetching and extracting data to : {ROLYPOLY_DATA}")
    return 0
