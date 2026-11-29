import os
import shutil
from logging import Logger
from math import floor
from pathlib import Path
from typing import Dict, List, Optional, Union

import polars as pl

from rolypoly.utils.logging.loggit import (
    get_logger,  # TODO: check if this can work with get_logger(None) so I don't need to have all the if logger is none then...
)

logger = get_logger()



# Cache temporary installations for prediction and provenance within this process.
_ORFFINDER_PATH = None
_ORFFINDER_URL = "https://ftp.ncbi.nlm.nih.gov/genomes/TOOLS/ORFfinder/linux-i64/ORFfinder.gz"


def ensure_orffinder(logger=None, *, allow_download=True, temp_dir=None) -> Path:
    """Locate NCBI ORFfinder or download its supported native binary.

    Search PATH, active Pixi/conda prefixes and the current conda interpreter.
    Install atomically in an environment bin directory when writable, otherwise
    in a private executable temporary directory. Never substitute another ORF
    predictor: its results may differ from NCBI ORFfinder.
    """
    import atexit
    import gzip
    import platform
    import subprocess
    import sys
    import tempfile
    import urllib.request

    global _ORFFINDER_PATH
    log = get_logger(logger)
    prefixes = []
    for value in (os.environ.get("PIXI_ENVIRONMENT_PREFIX"),
                  os.environ.get("CONDA_PREFIX"),
                  sys.prefix if (Path(sys.prefix) / "conda-meta").is_dir() else None):
        if value and Path(value) not in prefixes:
            prefixes.append(Path(value))
    candidates = [shutil.which("ORFfinder")]
    candidates.extend(prefix / "bin" / "ORFfinder" for prefix in prefixes)
    candidates.append(_ORFFINDER_PATH)

    def verify(path):
        result = subprocess.run([str(path), "-version"], capture_output=True,
                                text=True, check=True, timeout=15)
        if "orffinder" not in (result.stdout + result.stderr).lower():
            raise RuntimeError(f"{path} did not identify itself as NCBI ORFfinder")

    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            try:
                verify(candidate)
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                log.warning("Cannot run ORFfinder at %s: %s", candidate, exc)
            else:
                _ORFFINDER_PATH = Path(candidate).absolute()
                log.info("Using NCBI ORFfinder at %s", _ORFFINDER_PATH)
                return _ORFFINDER_PATH
    if not allow_download:
        raise RuntimeError("NCBI ORFfinder is unavailable; install its executable on PATH.")
    system, machine = platform.system(), platform.machine().lower()
    # NCBI's distribution directory currently only supplies linux-i64.
    if system != "Linux" or machine not in {"x86_64", "amd64"}:
        raise RuntimeError(
            f"No supported NCBI ORFfinder download for {system}/{machine}. "
            "Provide a compatible ORFfinder on PATH or explicitly choose "
            "--gene-prediction-tool pyrodigal or six-frame (different predictors)."
        )

    errors = []
    destinations = [(prefix / "bin", False) for prefix in prefixes]
    # Executing the actual binary detects noexec mounts; writable alone is not enough.
    temp_roots = [temp_dir, tempfile.gettempdir(), "/var/tmp"]
    for root in dict.fromkeys(str(root) for root in temp_roots if root):
        destinations.append((Path(root), True))
    for directory, temporary in destinations:
        staging = None
        private = None
        try:
            if temporary:
                private = Path(tempfile.mkdtemp(prefix="rolypoly-orffinder-", dir=directory)).resolve()
                directory = private
            else:
                directory.mkdir(parents=True, exist_ok=True)
            # NCBI derives its version label from argv[0]; a leading dot
            # makes that label empty, so stage under a non-hidden basename.
            fd, staging_name = tempfile.mkstemp(prefix="ORFfinder-download-", dir=directory)
            staging = Path(staging_name)
            os.close(fd)
            destination = directory / "ORFfinder"
            log.info("Downloading NCBI ORFfinder from %s to %s", _ORFFINDER_URL, destination)
            with urllib.request.urlopen(_ORFFINDER_URL, timeout=60) as response:
                with gzip.GzipFile(fileobj=response) as compressed, staging.open("wb") as output:
                    shutil.copyfileobj(compressed, output)
            staging.chmod(0o755)
            verify(staging)
            os.replace(staging, destination)
            if private:
                atexit.register(shutil.rmtree, private, ignore_errors=True)
            _ORFFINDER_PATH = destination.absolute()
            return _ORFFINDER_PATH
        except (OSError, EOFError, subprocess.SubprocessError, RuntimeError) as exc:
            errors.append(f"{directory}: {exc}")
            log.warning("ORFfinder installation failed at %s: %s", directory, exc)
        finally:
            if staging:
                staging.unlink(missing_ok=True)
            if private and _ORFFINDER_PATH != private / "ORFfinder":
                shutil.rmtree(private, ignore_errors=True)
    raise RuntimeError("Unable to install executable NCBI ORFfinder. " + "; ".join(errors))


def extract(
    archive_path: Union[str, Path],
    extract_to: Optional[Union[str, Path]] = None,
) -> None:
    """Extract compressed and/or archived files"""
    import bz2
    import gzip
    import lzma
    import shutil
    import subprocess
    import tarfile
    import zipfile

    archive_path = Path(archive_path)
    if not archive_path.is_file():
        logger.warning(f"'{archive_path}' is not a valid file!")
        return

    extract_to = Path(extract_to) if extract_to else archive_path.parent
    extract_to.mkdir(parents=True, exist_ok=True)

    try:
        # First handle compression (if any)
        decompressed_path = archive_path
        is_compressed = False
        # Check for .tar.gz, .tar.bz2, .tar.xz files specifically
        is_tarred = archive_path.suffix in [
            ".tar",
            ".tgz",
        ] or archive_path.name.endswith((".tar.gz", ".tar.bz2", ".tar.xz"))

        # Check for compression type
        if archive_path.suffix in [".bz2", ".gz", ".xz", ".Z", ".tgz"]:
            is_compressed = True
            compression_type = archive_path.suffix[1:]  # Remove the dot
            decompressed_path = extract_to / archive_path.stem

            if compression_type == "Z":
                subprocess.run(
                    ["uncompress", "-c", str(archive_path)],
                    stdout=open(decompressed_path, "wb"),
                    check=True,
                )
            else:
                open_func = {
                    "bz2": bz2.open,
                    "gz": gzip.open,
                    "xz": lzma.open,
                    "tgz": gzip.open,
                }[compression_type]

                with (
                    open_func(archive_path, "rb") as source,
                    open(decompressed_path, "wb") as dest,
                ):
                    shutil.copyfileobj(source, dest)

        # Then handle archive format (if any)
        # final_path = decompressed_path
        if is_tarred:
            with tarfile.open(decompressed_path, "r:*") as tar:
                tar.extractall(path=extract_to, filter="data")
            if is_compressed:
                decompressed_path.unlink()  # Remove intermediate decompressed file
        elif not is_compressed and archive_path.suffix == ".zip":
            with zipfile.ZipFile(archive_path, "r") as zip_ref:
                zip_ref.extractall(extract_to)

        logger.info(
            f"Successfully decompressed '{archive_path}' to '{extract_to}'"
        )

    except Exception as e:
        logger.warning(f"Error processing '{archive_path}': {str(e)}")
        if is_compressed and decompressed_path.exists():
            decompressed_path.unlink()  # Cleanup on error


def fetch_and_extract(
    url: str,
    fetched_to: Optional[str] = None,
    extract_to: Optional[Union[str, Path]] = None,
    expected_file: Optional[str] = None,
    logger: Optional[Logger] = None,
    overwrite: bool = True,
    extract: bool = True,
    rename_extracted: Optional[str] = None,
    debug: bool = False,
) -> Path:
    """Fetch a file from a URL and optionally extract it with robust file handling.

    Args:
        url: URL to download from
        fetched_to: Local path to save downloaded file. If None, uses basename of URL
        extract_to: Directory to extract to. If None, uses parent of fetched_to
        expected_file: Expected filename after extraction (helps locate extracted files)
        logger: Logger for messages (fallback to console if not provided)
        overwrite: Whether to overwrite existing files/directories. - NOTE NOTE NOTE NOT IMPLEMENTED YET.
        extract: Whether to extract the downloaded file if it's compressed/archived
        rename_extracted: If provided, rename the final extracted file/directory to this name
        debug: Enable debug prints for troubleshooting

    Returns:
        Path to the final extracted file or downloaded file if extract=False

    Note:
        This function handles various archive formats by detecting file signatures.
        If rename_extracted is provided, it will rename the final result to that path.
        The extract_to parameter is always treated as a directory path.
    """
    import shutil
    from urllib.parse import urlparse

    if logger is None:
        logger = get_logger()

    if debug:
        print(
            f"DEBUG: fetch_and_extract called with url={url}, fetched_to={fetched_to}, extract_to={extract_to}, expected_file={expected_file}, extract={extract}"
        )

    # Determine download path
    if fetched_to is None:
        parsed_url = urlparse(url)
        fetched_to = Path(parsed_url.path).name
        if (
            not fetched_to
        ):  # Handle cases where URL doesn't have a clear filename
            fetched_to = "downloaded_file"

    if debug:
        print(f"DEBUG: Determined fetched_to={fetched_to}")

    # Download the file using simple_fetch
    fetched_path = simple_fetch(url, fetched_to, logger, overwrite)

    if debug:
        print(
            f"DEBUG: Downloaded to {fetched_path}, exists: {fetched_path.exists()}, size: {fetched_path.stat().st_size if fetched_path.exists() else 'N/A'}"
        )

    # If extraction is disabled, handle renaming and return
    if not extract:
        if debug:
            print("DEBUG: Extraction disabled")
        if rename_extracted:
            final_path = Path(rename_extracted)
            final_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(fetched_path), str(final_path))
            return final_path
        return fetched_path

    # Determine extraction directory - always treat extract_to as directory
    if extract_to is None:
        extract_dir = fetched_path.parent
    else:
        extract_dir = Path(extract_to)
    extract_dir.mkdir(parents=True, exist_ok=True)

    if debug:
        print(
            f"DEBUG: Extract dir: {extract_dir}, exists: {extract_dir.exists()}"
        )

    # Check if extraction is needed using file signatures
    extracted_path = extract_with_signature_detection(
        fetched_path, extract_dir, expected_file, logger, debug
    )

    if debug:
        print(
            f"DEBUG: Extracted path: {extracted_path}, exists: {extracted_path.exists()}"
        )
        if extracted_path.exists():
            print(
                f"DEBUG: Extracted file size: {extracted_path.stat().st_size}"
            )
            # Check if it's still compressed
            with open(extracted_path, "rb") as f:
                sig = f.read(16)
            is_compressed = is_archive_by_signature(sig)
            print(
                f"DEBUG: Extracted file signature: {sig[:4]}, is still compressed: {is_compressed}"
            )

    # Handle renaming of final result if requested
    if rename_extracted and extracted_path != fetched_path:
        final_path = Path(rename_extracted)
        final_path.parent.mkdir(parents=True, exist_ok=True)

        # If extracted_path is a directory, move the entire directory
        # If it's a file, move just the file
        if extracted_path.is_dir():
            if final_path.exists():
                shutil.rmtree(final_path)
            shutil.move(str(extracted_path), str(final_path))
        else:
            shutil.move(str(extracted_path), str(final_path))

        if debug:
            print(f"DEBUG: Renamed to {final_path}")

        return final_path

    return extracted_path


def simple_fetch(
    url: str,
    output_path: Union[str, Path],
    logger: Optional[Logger] = None,
    overwrite: bool = True,
) -> Path:
    """Simple file download without any extraction.

    Args:
        url: URL to download from
        output_path: Local path to save the file
        logger: Logger for messages
        overwrite: Whether to overwrite existing files

    Returns:
        Path to the downloaded file
    """
    import shutil

    import requests

    if logger is None:
        logger = get_logger()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Download the file
    logger.info(f"Downloading {url} to {output_path}")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(output_path, "wb") as file:
            shutil.copyfileobj(response.raw, file)
        logger.info(f"Successfully downloaded to {output_path}")
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        raise

    return output_path


def extract_with_signature_detection(
    archive_path: Path,
    extract_dir: Path,
    expected_file: Optional[str] = None,
    logger: Optional[Logger] = None,
    debug: bool = False,
) -> Path:
    """Extract archive using magic number detection for robust format identification."""

    if logger is None:
        logger = get_logger()

    if debug:
        print(
            f"DEBUG: _extract_with_signature_detection called for {archive_path}"
        )

    # Read file signature to determine format
    try:
        with open(archive_path, "rb") as f:
            signature = f.read(16)
    except Exception as e:
        logger.error(f"Could not read file signature from {archive_path}: {e}")
        return archive_path

    if debug:
        print(
            f"DEBUG: File signature: {signature}, is_archive: {is_archive_by_signature(signature)}"
        )

    # No extraction needed for regular files
    if not is_archive_by_signature(signature):
        logger.info(
            f"File {archive_path} is not compressed/archived - no extraction needed"
        )
        if debug:
            print("DEBUG: No extraction needed")
        return archive_path

    logger.info(f"Extracting {archive_path} to {extract_dir}")

    try:
        # Handle different formats based on signature
        if signature.startswith(b"\x1f\x8b"):  # gzip
            if debug:
                print("DEBUG: Detected gzip, calling _extract_gzip")
            extracted_path = extract_gzip(
                archive_path, extract_dir, expected_file, logger, debug
            )
        elif signature.startswith(b"BZ"):  # bzip2
            if debug:
                print("DEBUG: Detected bzip2")
            extracted_path = extract_bzip2(
                archive_path, extract_dir, expected_file, logger
            )
        elif signature.startswith(
            (b"\xfd7zXZ", b"\xff\x06\x00\x00sNaPpY")
        ):  # xz/lzma
            if debug:
                print("DEBUG: Detected xz/lzma")
            extracted_path = extract_xz(
                archive_path, extract_dir, expected_file, logger
            )
        elif signature.startswith(b"PK"):  # zip
            if debug:
                print("DEBUG: Detected zip")
            extracted_path = extract_zip_archive(
                archive_path, extract_dir, logger
            )
        elif (
            b"ustar" in signature
            or signature.startswith((b"\x1f\x8b", b"BZ"))
            and is_tar_content(archive_path)
        ):
            if debug:
                print("DEBUG: Detected tar")
            extracted_path = extract_tar(archive_path, extract_dir, logger)
        else:
            logger.warning(
                f"Unknown archive format for {archive_path}, copying as-is"
            )
            if debug:
                print("DEBUG: Unknown format, copying as-is")
            extracted_path = extract_dir / archive_path.name
            shutil.copy2(archive_path, extracted_path)

        logger.info(f"Successfully extracted to {extracted_path}")
        if debug:
            print(f"DEBUG: Extraction successful, path: {extracted_path}")
        return extracted_path

    except Exception as e:
        logger.error(f"Extraction failed for {archive_path}: {e}")
        # Return original file if extraction fails
        if debug:
            print(f"DEBUG: Extraction failed: {e}")
        return archive_path


def is_archive_by_signature(signature: bytes) -> bool:
    """Check if file is an archive based on magic numbers."""
    return (
        signature.startswith(b"\x1f\x8b")  # gzip
        or signature.startswith(b"BZ")  # bzip2
        or signature.startswith(
            (b"\xfd7zXZ", b"\xff\x06\x00\x00sNaPpY")
        )  # xz/lzma
        or signature.startswith(b"PK")  # zip
        or b"ustar" in signature  # tar
    )


def is_tar_content(file_path: Path) -> bool:
    """Check if a potentially compressed file contains tar content."""
    import tarfile

    try:
        with tarfile.open(file_path, "r:*") as tar:
            tar.getnames()  # Try to read tar structure
            return True
    except:
        return False


def extract_gzip(
    archive_path: Path,
    extract_dir: Path,
    expected_file: Optional[str],
    logger,
    debug: bool = False,
) -> Path:
    """Extract gzip files, handling both standalone .gz and .tar.gz files."""
    import gzip

    if debug:
        print(
            f"DEBUG: _extract_gzip called for {archive_path}, expected_file={expected_file}"
        )

    # First check if it's a tar.gz
    is_tar = is_tar_content(archive_path)
    if debug:
        print(f"DEBUG: Is tar content: {is_tar}")
    if is_tar:
        if debug:
            print("DEBUG: Treating as tar.gz")
        return extract_tar(archive_path, extract_dir, logger)

    # Handle standalone gzip
    if expected_file:
        output_path = extract_dir / expected_file
    else:
        # Remove .gz extension for output name
        output_name = archive_path.stem
        output_path = extract_dir / output_name

    if debug:
        print(f"DEBUG: Output path: {output_path}")

    with (
        gzip.open(archive_path, "rb") as gz_file,
        open(output_path, "wb") as out_file,
    ):
        shutil.copyfileobj(gz_file, out_file)

    if debug:
        print(
            f"DEBUG: Gzip extraction complete, output exists: {output_path.exists()}"
        )

    # Check if the output is still compressed (double gzip???)
    if output_path.exists():
        with open(output_path, "rb") as f:
            sig = f.read(4)
        if sig.startswith(b"\x1f\x8b"):
            if debug:
                print("DEBUG: Output is still gzipped, extracting again")
            # Extract again
            temp_path = output_path.with_suffix(output_path.suffix + ".temp")
            with (
                gzip.open(output_path, "rb") as gz_file,
                open(temp_path, "wb") as out_file,
            ):
                shutil.copyfileobj(gz_file, out_file)
            # Replace the output
            temp_path.replace(output_path)
            if debug:
                print("DEBUG: Second extraction complete")

    return output_path


def extract_bzip2(
    archive_path: Path, extract_dir: Path, expected_file: Optional[str], logger
) -> Path:
    """Extract bzip2 files."""
    import bz2

    if expected_file:
        output_path = extract_dir / expected_file
    else:
        output_name = archive_path.stem
        output_path = extract_dir / output_name

    with (
        bz2.open(archive_path, "rb") as bz_file,
        open(output_path, "wb") as out_file,
    ):
        shutil.copyfileobj(bz_file, out_file)

    return output_path


def extract_xz(
    archive_path: Path, extract_dir: Path, expected_file: Optional[str], logger
) -> Path:
    """Extract xz/lzma files."""
    import lzma

    if expected_file:
        output_path = extract_dir / expected_file
    else:
        output_name = archive_path.stem
        output_path = extract_dir / output_name

    with (
        lzma.open(archive_path, "rb") as xz_file,
        open(output_path, "wb") as out_file,
    ):
        shutil.copyfileobj(xz_file, out_file)

    return output_path


def extract_tar(archive_path: Path, extract_dir: Path, logger) -> Path:
    """Extract tar archives (including compressed tar files)."""
    import tarfile

    with tarfile.open(archive_path, "r:*") as tar:
        tar.extractall(path=extract_dir, filter="data")

    return extract_dir


def extract_zip_archive(archive_path: Path, extract_dir: Path, logger) -> Path:
    """Extract zip archives."""
    import zipfile

    with zipfile.ZipFile(archive_path, "r") as zip_file:
        zip_file.extractall(extract_dir)

    return extract_dir


def parse_memory(mem_str) -> int:
    """Convert a memory string with units to bytes"""
    import re

    units = {
        "b": 1,
        "kb": 1024,
        "mb": 1024**2,
        "gb": 1024**3,
        "tb": 1024**4,
        "": 1,
        "k": 1024,
        "m": 1024**2,
        "g": 1024**3,
        "t": 1024**4,
    }

    if isinstance(mem_str, dict):
        return parse_memory(mem_str.get("bytes"))
    elif isinstance(mem_str, int):
        return mem_str

    mem_str = mem_str.lower().strip()
    match = re.match(r"(\d+(?:\.\d+)?)([kmgt]?b?)", mem_str)

    if not match:
        raise ValueError(f"Invalid memory format: {mem_str}")

    value, unit = match.groups()
    return int(float(value) * units[unit])


def convert_bytes_to_units(byte_size: int) -> Dict[str, str]:
    """Convert bytes to various units"""
    return {
        "bytes": f"{byte_size}b",
        "kilobytes": f"{byte_size / 1024:.2f}kb",
        "megabytes": f"{byte_size / 1024**2:.2f}mb",
        "gigabytes": f"{byte_size / 1024**3:.2f}gb",
        "kilo": f"{byte_size / 1024:.0f}k",
        "mega": f"{byte_size / 1024**2:.0f}m",
        "giga": f"{byte_size / 1024**3:.0f}g",
    }


def ensure_memory(
    memory: Union[str, int, dict], file_path: Optional[str] = None
) -> Dict[str, str]:
    """Check if requested memory is available and appropriate"""
    import psutil

    requested_memory_bytes = parse_memory(memory)
    available_memory_bytes = psutil.virtual_memory().total

    if requested_memory_bytes > available_memory_bytes:
        logger.warning(
            f"Requested memory ({memory}) exceeds available system memory ({convert_bytes_to_units(available_memory_bytes)['giga']})."
        )

    if file_path and Path(file_path).is_file():
        file_size_bytes = Path(file_path).stat().st_size
        if requested_memory_bytes <= file_size_bytes:
            logger.warning(
                f"Requested memory ({memory}) is less than or equal to the file size ({convert_bytes_to_units(file_size_bytes)['giga']})."
            )

    return convert_bytes_to_units(requested_memory_bytes)


def get_reduced_memory(config_memory_dict: dict, percentage: int = 85) -> str:
    """Calculate reduced memory to a percentage of config memory.

    Args:
        config_memory_dict: The config.memory dictionary with "bytes" key
        percentage: The percentage to use (default 85)

    Returns:
        Memory string in megabytes format (e.g., 10g will become 8500m)

    Note:
        This is because the JVM (used by bbtools --> bbmapy -->rolypoly) can be very memory hungry, and carry its own overhead. For most bbtools commands we use setting the Xmx flag to the max of system memory didn't break anything, but for clumpify (with dedupe) it did.
    """
    # Get the bytes value from the dict
    bytes_str = config_memory_dict.get("bytes", "0b")
    # Parse to get numeric value in bytes
    total_bytes = parse_memory(bytes_str)
    # Calculate percentage
    reduced_bytes = int(total_bytes * (percentage / 100))
    # Convert to gigabytes with 2 decimal places
    mega_value = floor(reduced_bytes // (1024**2))

    return f"{mega_value}m"


def create_bash_script(command: List[str], script_name: str) -> None:
    """Create a bash script with the given command"""
    with open(script_name, "w") as f:
        f.write("#!/bin/bash\n")
        f.write(f"{' '.join(command)}\n")
    os.chmod(script_name, 0o755)


def run_bash_script_with_time(script_name: str) -> Dict[str, str]:
    import subprocess

    time_command = [
        "/usr/bin/time",
        "-v",
        "-o",
        f"{script_name}.time",
        "bash",
        script_name,
    ]
    process = subprocess.Popen(time_command)
    process.wait()
    time_info = {}
    with open(f"{script_name}.time", "r") as f:
        for line in f:
            if ":" in line:
                key, value = line.split(":", 1)
                time_info[key.strip()] = value.strip()
    return time_info


def parse_filter(filter_str):
    """Convert a filter string into parsed conditions and operators.

    Takes a filter string in the format "[column operator value & column operator value]"
    and parses it into a list of conditions and logical operators.

    Args:
        filter_str (str): Filter string to parse. Format examples:
            - "[qlen >= 100 & alnlen < 50]"
            - "alnlen >= 120 & pident >= 75"
            - "length > 1000 | width < 50"

    Returns:
        tuple: A tuple containing:
            - list of tuples: [(column, operator, value),     ] where:
                - column (str): Column name to filter on
                - operator (str): Comparison operator (>=, <=, >, <, ==, !=)
                - value (int/float): Numeric value to compare against
            - list of str: List of logical operators ('&' or '|') connecting conditions

    Raises:
        ValueError: If any condition in the filter string is invalid

    Examples:
             parse_filter("[qlen >= 100 & alnlen < 50]")
        (
            [('qlen', '>=', 100), ('alnlen', '<', 50)],
            ['&']
        )
    """
    import re

    # Remove any surrounding brackets
    filter_str = filter_str.strip("[]")
    # Add space around operators and after each variable/condition name
    # filter_str="alnlen >= 120 & pident>=75"
    modified_str = re.sub(
        r"([><=!]=|[><])", r" \1 ", filter_str
    )  # Space around comparison operators
    modified_str = re.sub(
        r"([&|])", r" \1 ", modified_str
    )  # Space around logical operators
    modified_str = re.sub(
        r"  ", r" ", modified_str
    )  # Remove duplicated spaces - TODO: this but smartly.

    # Split the string into individual conditions
    conditions = re.split(r"\s+(\&|\|)\s+", modified_str)
    parsed_conditions = []
    operators = []

    for i, condition in enumerate(conditions):
        if condition.lower() in ["&", "|"]:
            operators.append(condition.lower())
        else:
            # Split the condition into column, operator, and value
            match = re.match(r"(\w+)\s*([<>=!]+)\s*([\d.]+)", condition.strip())
            if match:
                col, op, val = match.groups()
                # Convert value to appropriate type
                val = float(val) if "." in val else int(val)
                parsed_conditions.append((col, op, val))
            else:
                raise ValueError(f"Invalid condition: {condition}")

    return parsed_conditions, operators


def infer_separator(input_path: Path, separator: str) -> str:
    """Infer separator from file extension when requested."""
    if separator != "auto":
        return separator
    suffix = input_path.suffix.lower()
    if suffix in {".tsv", ".tab", ".txt"}:
        return "\t"
    return ","


def apply_filter(df, filter_str):
    import polars as pl

    conditions, operators = parse_filter(filter_str)
    if not conditions:
        return df

    expr = None
    for i, (col, op, val) in enumerate(conditions):
        condition = None
        if op == ">=":
            condition = pl.col(col) >= val
        elif op == "<=":
            condition = pl.col(col) <= val
        elif op == ">":
            condition = pl.col(col) > val
        elif op == "<":
            condition = pl.col(col) < val
        elif op == "==":
            condition = pl.col(col) == val
        elif op == "!=":
            condition = pl.col(col) != val

        if expr is None:
            expr = condition
        elif i - 1 < len(operators):
            if operators[i - 1] == "&":
                expr = expr & condition
            elif operators[i - 1] == "|":
                expr = expr | condition

    return df.filter(expr)


def find_most_recent_folder(path):
    """Find the deepest most-recently-modified folder in a directory tree.

    This is useful after extracting tar files that may have intermediate
    wrapper folders. It recursively traverses down the directory tree to find
    the deepest folder that was recently modified (i.e., the actual extracted content).

    Args:
        path: Root directory path to search in

    Returns:
        Path to the deepest most-recent folder, or None if no folders found
    """
    import glob
    import os

    # Get a list of all directories in the specified path
    folders = [
        f for f in glob.glob(os.path.join(path, "*")) if os.path.isdir(f)
    ]
    # Return None if no folders found
    if not folders:
        return None

    # Find the most recent folder based on modification time
    most_recent_folder = max(folders, key=os.path.getmtime)

    # Recursively check if the most recent folder contains subdirectories
    # If it does, go deeper to find the actual data folder
    sub_folders = [
        f
        for f in glob.glob(os.path.join(most_recent_folder, "*"))
        if os.path.isdir(f)
    ]

    # If the most recent folder has exactly one subfolder (common with tar extraction),
    # recursively search that subfolder to find the actual data directory
    if len(sub_folders) == 1:
        deeper_result = find_most_recent_folder(most_recent_folder)
        if deeper_result and deeper_result != most_recent_folder:
            return deeper_result

    return most_recent_folder


def move_contents_to_parent(folder, overwrite=True):
    import shutil

    parent_dir = os.path.dirname(folder)
    for item in os.listdir(folder):
        s = os.path.join(folder, item)
        d = os.path.join(parent_dir, item)
        if overwrite:
            if os.path.exists(d):
                if os.path.isfile(d):
                    os.remove(d)
                elif os.path.isdir(d):
                    shutil.rmtree(d)
            shutil.move(s, d)
        else:
            if not os.path.exists(d):
                shutil.move(s, d)
            else:
                logger.warning(f"File {d} already exists! Skipping")
    #  remove the now empty folder
    os.rmdir(folder)  # only works on empty dir


def check_file_exists(file_path):
    if not Path(file_path).exists():
        logger.warning(f"File not found: {file_path} Tüdelü!")
        raise FileNotFoundError(f"File not found: {file_path}")


def check_file_size(file_path):
    file_size = Path(file_path).stat().st_size
    if file_size == 0:
        logger.warning(f"File '{file_path}' is empty")
    else:
        logger.info(f"File '{file_path}' size is {file_size}")


def is_file_empty(file_path, size_threshold=28):
    if not Path(file_path).exists():
        logger.warning(f"File '{file_path}' does not exist.")
        return True
    file_size = Path(file_path).stat().st_size
    return (
        file_size < size_threshold
    )  # 28b is around the size of an empty <long-name>fastq.gz file


def flat_dict(
    d: dict[str, str],
    sep: str = ",",
    prefix: str = "",
    suffix: str = "",
    join_with: str = ": ",
) -> str:
    """convert a dict to a string"""
    return (
        f"{prefix}{join_with}{sep}".join(
            [f"{k}{join_with}{v}" for k, v in d.items()]
        )
        + f"{suffix}"
    )


def flat_list(
    somelist: list[str],
    sep: str = ",",
    prefix: str = "",
    suffix: str = "",
    join_with: str = ": ",
) -> str:
    """convert a list to a string"""
    return f"{prefix}{join_with}{sep}".join(somelist) + f"{suffix}"


def flat_nested(
    ld: Union[dict, list],
    sep: str = ",",
    prefix: str = "",
    suffix: str = "",
    join_with: str = ": ",
) -> str:
    """convert a list or dict to string"""
    if isinstance(ld, dict):
        return flat_dict(ld, sep, prefix, suffix, join_with)
    elif isinstance(ld, list):
        return flat_list(ld, sep, prefix, suffix, join_with)
    else:
        raise Warning(f"Input must be a dictionary or list, got {type(ld)}")


def flat_df_cols(
    df,
    sep: str = ",",
    prefix: str = "",
    suffix: str = "",
    join_with: str = ": ",
):
    """convert all columns that are pl.List and pl.Struct into string columns"""
    import polars as pl

    return df.with_columns(
        pl.all().map_elements(lambda x: flat_nested(x), return_dtype=pl.Utf8)
    )


def flatten_struct(
    df: Union[pl.DataFrame, pl.LazyFrame],
    struct_columns: Union[str, List[str]],
    separator: str = ":",
    drop_original_struct: bool = True,
    recursive: bool = False,
    limit: Optional[int] = None,
) -> pl.DataFrame:
    """
    Takes a PolarsFrame and flattens specified struct columns into
    separate columns using a specified separator,
    with options to control recursion and limit the number
    of flattening levels.

    :param df: A PolarsFrame, either a LazyFrame or DataFrame.
    :type df: PolarsFrame
    :param struct_columns: The column or columns in the PolarsFrame that contain struct data.
    This function is designed to flatten the struct data into separate columns based on the fields within the struct.
    :type struct_columns: Union[str, List[str]]
    :param separator: Specifies the character or string that will be used to separate the original
    column name from the nested field names when flattening a nested struct column.
    :type separator: str (optional)
    :param drop_original_struct: Determines whether the original struct columns should be dropped after flattening or not,
    defaults to True.
    :type drop_original_struct: bool (optional)
    :param recursive: Determines whether the flattening process should be applied recursively to
    all levels of nested structures within the specified struct columns, defaults to False.
    :type recursive: bool (optional)
    :param limit: Determines the maximum number of levels to flatten the struct columns.
    If `limit` is set to a positive integer, the function will flatten the struct columns up to that specified level.
    If `limit` is set to `None`, there is no limit.
    :type limit: int
    :return: returns a pl.DataFrame.
    :note: inspired by https://github.com/TomBurdge/harley
    """
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    ldf = df.lazy()
    if isinstance(struct_columns, str):
        struct_columns = [struct_columns]
    if not recursive:
        limit = 1
    if limit is not None and not isinstance(limit, int):
        raise ValueError("limit must be a positive integer or None")
    if limit is not None and limit < 0:
        raise ValueError("limit must be a positive integer or None")
    if limit == 0:
        print("limit of 0 will result in no transformations")
        return df
    ldf = df.lazy()  # noop if df is LazyFrame
    all_column_names = ldf.collect_schema().names()
    if any(separator in (witness := column) for column in all_column_names):
        print(
            f'separator "{separator}" found in column names, e.g. "{witness}". '
            "If columns would be repeated, this function will error"
        )
    non_struct_columns = list(
        set(ldf.collect_schema().names()) - set(struct_columns)
    )
    struct_schema = ldf.select(*struct_columns).collect_schema()
    col_dtype_expr_names = [
        (struct_schema[c], pl.col(c), c) for c in struct_columns
    ]
    result_names: Dict[str, pl.Expr] = {}
    level = 0
    while (limit is None and col_dtype_expr_names) or (
        limit is not None and level < limit
    ):
        level += 1
        new_col_dtype_exprs = []
        for dtype, col_expr, name in col_dtype_expr_names:
            if not isinstance(dtype, pl.Struct):
                if name in result_names:
                    raise ValueError(
                        f"Column name {name} would be created at least twice after flatten_struct"
                    )
                result_names[name] = col_expr
                continue
            if any(
                separator in (witness := field.name) for field in dtype.fields
            ):
                print(
                    f'separator "{separator}" found in field names, e.g. "{witness}" in {name}. '
                    "If columns would be repeated, this function will error"
                )
            new_col_dtype_exprs += [
                (
                    field.dtype,
                    col_expr.struct.field(field.name),
                    name + separator + field.name,
                )
                for field in dtype.fields
            ]
            if not drop_original_struct:
                ldf = ldf.with_columns(
                    col_expr.struct.field(field.name).alias(
                        name + separator + field.name
                    )
                    for field in dtype.fields
                )
        col_dtype_expr_names = new_col_dtype_exprs
    if drop_original_struct and level == limit and col_dtype_expr_names:
        for _, col_expr, name in col_dtype_expr_names:
            result_names[name] = col_expr
    if any(
        (witness := column) in non_struct_columns for column in result_names
    ):
        raise ValueError(
            f"Column name {witness} would be created after flatten_struct, but it's already a non-struct column"
        )
    if drop_original_struct:
        ldf = ldf.select(
            [pl.col(c) for c in non_struct_columns]
            + [col_expr.alias(name) for name, col_expr in result_names.items()]
        )

    return ldf.collect()


def flatten_all_structs(
    df: Union[pl.DataFrame, pl.LazyFrame],
    separator: str = ",",
    drop_original_struct: bool = True,
    recursive: bool = True,
    limit: Optional[int] = None,
) -> pl.DataFrame:
    """Flatten all struct columns in a dataframe"""
    struct_cols = [
        col for col, dtype in df.schema.items() if dtype == pl.Struct
    ]
    return flatten_struct(
        df,
        struct_cols,
        separator=separator,
        drop_original_struct=drop_original_struct,
        recursive=recursive,
        limit=limit,
    )


def convert_nested_cols(
    df: Union[pl.DataFrame, pl.LazyFrame],
    separator: str = ",",
    drop_original_struct: bool = True,
    recursive: bool = True,
    limit: Optional[int] = None,
) -> pl.DataFrame:
    """Converts nested columns  by the dtype. Structs are flattened, while lists, arrays and objects are converted to strings."""
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    list_cols = [col for col, dtype in df.schema.items() if dtype == pl.List]
    # print(f"list_cols: {list_cols}")
    array_cols = [col for col, dtype in df.schema.items() if dtype == pl.Array]
    # print(f"array_cols: {array_cols}")
    object_cols = [
        col for col, dtype in df.schema.items() if dtype == pl.Object
    ]
    # print(f"object_cols: {object_cols}")
    struct_cols = [
        col for col, dtype in df.schema.items() if dtype == pl.Struct
    ]
    # print(f"struct_cols: {struct_cols}")
    for col in struct_cols:
        df = flatten_struct(
            df,
            col,
            separator=separator,
            drop_original_struct=drop_original_struct,
            recursive=recursive,
            limit=limit,
        )
    for col in set(list_cols + array_cols + object_cols):
        # Convert list elements to strings and join them
        df = df.with_columns(
            pl.col(col)
            .list.eval(pl.element().cast(pl.Utf8, strict=False))
            .list.join(separator)
            .alias(col)
        )
    return df


def find_files_by_extension(
    input_path: Union[str, Path],
    extensions: List[str],
    file_type: str = "files",
    logger: Optional[Logger] = None,
) -> List[Path]:
    """Find all files matching specified extensions in a directory or return single file.

    This is for convenience, not sure if actually reduces nmber oflines.

    Args:
        input_path: Path to directory or file
        extensions: List of glob patterns to look for (e.g., ["*.fa", "*.fasta"])
        file_type: Human-readable description of file type for logging
        logger: Logger instance

    Returns:
        List of matching file paths
    """
    logger = get_logger(logger)
    input_path = Path(input_path)

    found_files = []

    if input_path.is_file():
        # Check if single file matches any extension
        for ext in extensions:
            if input_path.match(ext):
                found_files = [input_path]
                break
        if not found_files:
            logger.warning(
                f"Single file {input_path} doesn't match expected {file_type} extensions: {extensions}"
            )
    elif input_path.is_dir():
        for ext in extensions:
            found_files.extend(input_path.glob(ext))
        found_files = sorted(set(found_files))  # Remove duplicates and sort
    else:
        logger.warning(f"Input path does not exist: {input_path}")

    logger.debug(f"Found {len(found_files)} {file_type} in {input_path}")
    return found_files


def is_gzipped(file_path: Union[str, Path]) -> bool:
    """Check if a file is gzip compressed.

    Args:
        file_path: Path to the file to check

    Returns:
        True if file is gzip compressed, False otherwise
    """
    try:
        with open(file_path, "rb") as test_f:
            return test_f.read(2).startswith(b"\x1f\x8b")
    except (OSError, IOError):
        return False


def check_file_exist_isempty(file_path):
    check_file_exists(file_path)
    if is_file_empty(file_path):
        logger.warning(f"File {file_path} exists, but is empty.")
        return False
    else:
        logger.info(
            f"File '{file_path}' size is {Path(file_path).stat().st_size} bytes (not empty)."
        )
        return True


def infer_columns_from_ruler(header_line, dash_runs, widths):
    """Infer column names from a tblout-style header + dashed ruler.

    The dash-runs of the ruler give each column's span; slicing the header line
    at those spans recovers labels that may themselves contain spaces (e.g.
    "seq from", "description of target"). The final label usually overflows its
    dash-run, so it is read to end of line. Repeated labels (tblout has two
    "accession" columns) are de-duplicated as name, name_2, ...
    """
    import re

    if header_line is not None and dash_runs is not None:
        columns, seen = [], {}
        for i, (start, length) in enumerate(dash_runs):
            raw = header_line[start:] if i == len(dash_runs) - 1 else header_line[start:start + length]
            name = re.sub(r"\s+", "_", raw.strip()) or f"column_{i + 1}"
            if name in seen:
                seen[name] += 1
                name = f"{name}_{seen[name]}"
            else:
                seen[name] = 1
            columns.append(name)
        return columns

    n_cols = len(widths) if widths is not None else (len(dash_runs) if dash_runs else None)
    if n_cols is None:
        raise ValueError("Cannot infer columns: pass `columns`, `widths`, or a file with a ruler line.")
    return [f"column_{i + 1}" for i in range(n_cols)]


def read_fwf(filename, widths=None, columns=None, dtypes=None, comment_prefix="#", peek_lines=100, **kwargs):
    """Read a column-aligned text table into a Polars DataFrame.

    Uses a lightweight three-step, memory-conscious workflow:

    1. *Peek*: read only the first ``peek_lines`` lines (never the whole file)
       to locate the dashed ruler and learn the column layout.
    2. *Stream*: hand the file straight to ``polars.read_csv``, which loads the
       body as a single string column, skipping the header rows and dropping
       comment lines without ever materialising a big Python list.
    3. *Split*: carve that one column into the real columns with native Polars
       string expressions (vectorised and memory efficient).

    Two splitting modes:

    - whitespace mode (``widths=None``, the default): fields are split on runs
      of whitespace and the last column soaks up the remainder of the line. This
      is the robust choice for Infernal/HMMER ``--tblout`` output (cmscan,
      cmsearch, hmmsearch, ...), which only *looks* fixed-width: columns shift as
      soon as a value is wider than its header, and the trailing
      "description of target" field carries spaces of its own.
    - fixed-width mode (``widths`` given): each column is sliced by an explicit
      ``(start, length)`` tuple. Use only when the layout is genuinely fixed.

    The header line(s) and the dashed ruler are skipped automatically, so
    ``rrna_matches.txt`` and friends read cleanly.

    Args:
        filename (str): path to the table (transparently handles gzip).
        widths (list, optional): (start, length) tuples for fixed-width slicing.
        columns (list, optional): column names. If omitted, they are inferred
            from the header line above the ruler (or column_1..n as a fallback).
        dtypes (list, optional): Polars dtypes to cast each column to. Casting is
            non-strict, so unparseable values become null rather than raising.
        comment_prefix (str, optional): lines starting with this are dropped
            (defaults to "#", matching tblout ruler/footer comment lines).
        peek_lines (int, optional): how many leading lines to sniff for the
            layout. Defaults to 100 (tblout headers are only 1-2 lines).
        **kwargs: forwarded to ``polars.read_csv``.

    Returns:
        polars.DataFrame: the parsed table.
    """
    import gzip
    import itertools
    import re

    import polars as pl

    # a tblout ruler is a line of dash-runs, optionally prefixed with '#'
    ruler_re = re.compile(r"^#?\s*-{2,}(?:\s+-+)*\s*$")

    # --- 1. peek: sniff only the first `peek_lines` lines for the layout ---
    opener = gzip.open if is_gzipped(filename) else open
    with opener(filename, "rt") as fh:
        head = [ln.rstrip("\n") for ln in itertools.islice(fh, peek_lines)]

    ruler_idx = next((i for i, ln in enumerate(head) if ruler_re.match(ln)), None)
    dash_runs = None
    header_line = None
    if ruler_idx is not None:
        ruler = head[ruler_idx]
        header_line = head[ruler_idx - 1] if ruler_idx > 0 else None
        header_region = head[:ruler_idx + 1]
        # the ruler is usually comment-prefixed ('#---') while the header line
        # above it is not; drop that leading '#' so the dash offsets line up
        # with the header labels for name inference
        if (comment_prefix and ruler.startswith(comment_prefix)
                and header_line is not None and not header_line.startswith(comment_prefix)):
            ruler = ruler[len(comment_prefix):]
        dash_runs = [(m.start(), m.end() - m.start()) for m in re.finditer(r"-+", ruler)]
    else:
        # no ruler: treat the first line as a header unless the caller gave the layout
        header_region = head[:1] if (columns is None and widths is None) else []
        header_line = header_region[0] if header_region else None

    # polars applies `comment_prefix` filtering *before* `skip_rows`, so we skip
    # only the non-comment header lines; the comment ruler and any footer '#'
    # lines fall out on their own. (Without a comment prefix, use a raw count.)
    if comment_prefix:
        skip_rows = sum(1 for ln in header_region if not ln.startswith(comment_prefix))
    else:
        skip_rows = len(header_region)

    # --- 2. infer column names from the peeked header/ruler if not given ---
    if columns is None:
        columns = infer_columns_from_ruler(header_line, dash_runs, widths)

    # --- 3. stream the body into one string column, then split natively ---
    # separator="\x01" is a byte that won't occur in these text tables, so each
    # whole line lands in a single "line" column; splitting happens vectorised
    # in Polars rather than in a Python loop.
    raw = pl.read_csv(
        filename,
        separator="\x01",
        has_header=False,
        skip_rows=skip_rows,
        comment_prefix=comment_prefix,
        new_columns=["line"],
        quote_char=None,
        truncate_ragged_lines=True,
        **kwargs,
    )

    if widths is not None:
        out = raw.select(
            pl.col("line").str.slice(start, length).str.strip_chars().alias(name)
            for (start, length), name in zip(widths, columns)
        )
    else:
        # collapse whitespace runs, then split into exactly len(columns) fields;
        # splitn keeps everything after the last split in the final field, so a
        # free-text trailing column (e.g. description) survives its own spaces. 
        # This is a bit assumptive, but it works for the cmscan tblout output easy enough
        # Hopfully, pyinfernal from the mastero will soon be mature enough and can be used to 
        # run a python binded cmscan and have the output directly in python.
        out = (
            raw.select(
                pl.col("line")
                .str.replace_all(r"\s+", " ")
                .str.strip_chars()
                .str.splitn(" ", len(columns))
                .alias("fields")
            )
            .unnest("fields")
        )
        out.columns = columns

    if dtypes is not None:
        out = out.with_columns(
            pl.col(name).cast(dt, strict=False) for name, dt in zip(columns, dtypes)
        )
    return out


def read_cmscan_tblout(filename, **kwargs):
    """Read an Infernal cmscan/cmsearch ``--tblout`` (format 1) file into Polars.

    Thin wrapper over `read_fwf` that supplies the standard 18 columns and sane
    dtypes, so numeric fields come back as integers/floats and the description
    stays as text.
    """
    import polars as pl

    columns = [
        "target_name", "target_accession", "query_name", "query_accession",
        "mdl", "mdl_from", "mdl_to", "seq_from", "seq_to", "strand",
        "trunc", "pass", "gc", "bias", "score", "e_value", "inc", "description",
    ]
    dtypes = [
        pl.Utf8, pl.Utf8, pl.Utf8, pl.Utf8, pl.Utf8, pl.Int64, pl.Int64,
        pl.Int64, pl.Int64, pl.Utf8, pl.Utf8, pl.Int64, pl.Float64, pl.Float64,
        pl.Float64, pl.Float64, pl.Utf8, pl.Utf8,
    ]
    # A scan without hits has only comment lines, which read_fwf cannot parse.
    with open(filename) as handle:
        if not any(line.strip() and not line.startswith("#") for line in handle):
            return pl.DataFrame(schema=dict(zip(columns, dtypes)))
    return read_fwf(filename, columns=columns, dtypes=dtypes, **kwargs)


def run_cmscan_chunked(
    cm_db,
    fasta,
    tblout,
    threads,
    logger=None,
    params=None,
    min_sequences=2000,
    max_chunks=16,
):
    """Run ``cmscan`` over a FASTA split into per-process chunks and merge the ``--tblout`` tables.

    ``cmscan --cpu N`` parallelizes over the models for one query sequence at a time, so it keeps
    most workers idle on large inputs (hours for ~380k contigs against 14 rRNA models).
    Sequences are independent, so chunks run as separate single-CPU processes instead.
    Statistics are unchanged: cmscan computes E-values per query sequence (do not pass ``-Z``
    unless it is the same for every chunk). Each process loads the model index first
    (~30 s, ~0.4 GB for Rfam), so small inputs, below ``min_sequences``, run as one process.

    Args:
        cm_db: pressed CM database (e.g. Rfam.cm; the ``.i1*`` files must exist).
        fasta: nucleotide FASTA (plain or gzip).
        tblout: output ``--tblout`` path; ends with a ``# [ok]`` footer once complete.
        threads: CPUs to use (also the number of chunks, up to ``max_chunks``).
        params: extra cmscan options, e.g. ``{"cut_ga": True}``.

    Returns:
        bool: True if all cmscan runs succeeded.
    """
    import gzip
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    params = {"noali": True, **(params or {})}
    tblout = Path(tblout)
    fasta = Path(fasta)
    opener = gzip.open if fasta.suffix == ".gz" else open
    with opener(fasta, "rt") as handle:
        n_sequences = sum(1 for line in handle if line.startswith(">"))
    chunks_n = min(threads, max_chunks)
    if chunks_n < 2 or n_sequences < min_sequences:
        return run_command_comp(
            base_cmd="cmscan",
            positional_args=[str(cm_db), str(fasta)],
            params={"cpu": threads, "tblout": str(tblout), "o": os.devnull, **params},
            check_output=False,
            logger=logger,
        )

    chunk_dir = tblout.with_suffix(".chunks")
    shutil.rmtree(chunk_dir, ignore_errors=True)
    if not run_command_comp(
        base_cmd="seqkit split2",
        positional_args=[str(fasta)],
        params={"p": chunks_n, "O": str(chunk_dir), "j": chunks_n},
        check_output=False,
        logger=logger,
    ):
        return False
    chunks = sorted(chunk_dir.glob("*.part_*"))

    def scan(chunk):
        return run_command_comp(
            base_cmd="cmscan",
            positional_args=[str(cm_db), str(chunk)],
            params={"cpu": 1, "tblout": f"{chunk}.tab", "o": os.devnull, **params},
            check_output=False,
            logger=logger,
        )

    with ThreadPoolExecutor(max_workers=chunks_n) as pool:
        if not all(pool.map(scan, chunks)):
            return False
    partial = tblout.with_name(f"{tblout.name}.part")
    with partial.open("w", encoding="utf-8") as merged:
        for index, chunk in enumerate(chunks):
            with open(f"{chunk}.tab", encoding="utf-8") as table:
                for line_number, line in enumerate(table):
                    # Keep the column header once; per-chunk comment footers are dropped.
                    if (index == 0 and line_number < 2) or not line.startswith("#"):
                        merged.write(line)
        merged.write("# [ok]\n")
    partial.replace(tblout)
    shutil.rmtree(chunk_dir)
    return True


def get_file_type(filename: str) -> str:
    """Determine the type of a file based on its extension."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".gz":
        ext = os.path.splitext(filename[:-3])[1].lower() + ".gz"

    file_types = {
        ".fq": "fastq",
        ".fastq": "fastq",
        ".fq.gz": "fastq_gzipped",
        ".fastq.gz": "fastq_gzipped",
        ".fa": "fasta",
        ".fasta": "fasta",
        ".fa.gz": "fasta_gzipped",
        ".fasta.gz": "fasta_gzipped",
        ".txt": "text",
        ".txt.gz": "text_gzipped",
    }

    return file_types.get(ext, "unknown")


def order_columns_to_match(df1_to_order, df2_to_match):
    """Order columns of df1 to match df2"""
    return df1_to_order[df2_to_match.columns]


def cast_cols_to_match(df1_to_cast, df2_to_match):
    """Cast columns of one DataFrame to match the data types of another DataFrame."""
    import polars as pl

    for col in df2_to_match.columns:
        if col in df1_to_cast.columns:
            target_type = df2_to_match.schema[col]
            source_type = df1_to_cast.schema[col]

            # Skip casting if target type is null or if types are already compatible
            if target_type == pl.Null or source_type == target_type:
                continue

            # Skip casting if source has null and target is string
            if source_type == pl.Null and target_type in [pl.Utf8, pl.String]:
                continue

            try:
                df1_to_cast = df1_to_cast.with_columns(
                    pl.col(col).cast(target_type)
                )
            except pl.exceptions.InvalidOperationError:
                # If casting fails, keep the original column
                continue
    return df1_to_cast


def vstack_easy(df1_to_stack, df2_to_stack):
    """Stack two DataFrames vertically after matching their column types and order."""
    # import polars as pl

    # # Get common columns between both DataFrames
    # common_columns = [col for col in df1_to_stack.columns if col in df2_to_stack.columns]

    # if not common_columns:
    #     # If no common columns, return the first DataFrame as is
    #     return df1_to_stack

    # # Filter both DataFrames to only common columns
    # df1_filtered = df1_to_stack.select(common_columns)
    # df2_filtered = df2_to_stack.select(common_columns)

    # # Cast columns to match types
    # df2_filtered = cast_cols_to_match(df2_filtered, df1_filtered)

    # return df1_filtered.vstack(df2_filtered)
    df2_to_stack = cast_cols_to_match(df2_to_stack, df1_to_stack)
    df2_to_stack = order_columns_to_match(df2_to_stack, df1_to_stack)
    return df1_to_stack.vstack(df2_to_stack)


def run_command_comp(
    base_cmd: str,
    positional_args: list[str] = [],
    positional_args_location: str = "end",
    params: dict = {},
    logger=None,
    output_file: str = "",
    skip_existing: bool = False,
    check_status: bool = True,
    check_output: bool = True,
    prefix_style: str = "auto",
    param_sep: str = " ",
    assign_operator: str = " ",
    resource_monitoring: bool = False,
    return_final_cmd: bool = False,
) -> Union[bool, str]:
    """Run a command with mixed parameter styles, with resource monitoring, and output verification. comp is abbrev for comprehensive,complex,complicated,complicated-ass, compounding.

    Args:
        base_cmd (str): Base command name (e.g., "samtools", "minimap2")
        positional_args (list[str], optional): List of positional arguments
        positional_args_location (str, optional): Where to place positional args ('start' or 'end').
        params (dict, optional): Named parameters and their values
        logger (Logger, optional): Logger for output messages
        output_file (str, optional): Expected output file to verify
        skip_existing (bool, optional): Skip if output exists.
        check_status (bool, optional): Verify command exit status.
        check_output (bool, optional): Verify output file exists.
        prefix_style (str, optional): How to prefix parameters:
            - 'auto': Guess based on length (- or --)
            - 'single': Always use single dash
            - 'double': Always use double dash
            - 'none': No prefix
        param_sep (str, optional): Parameter separator.
        assign_operator (str, optional): Parameter assignment operator.
        resource_monitoring (bool, optional): Monitor CPU and memory usage.

    Returns:
        bool: True if command succeeded and output verification passed
        str: The final command that was run (if return_final_cmd is True)
    """
    import subprocess
    import sys
    from logging import INFO, Logger, StreamHandler
    from pathlib import Path
    from time import sleep, time

    from psutil import NoSuchProcess, Process

    if logger is None:
        logger = Logger(__name__, level=INFO)
        logger.addHandler(StreamHandler(sys.stdout))

    if output_file != "":
        if (
            skip_existing
            and Path(output_file).exists()
            and Path(output_file).stat().st_size > 28
        ):
            logger.info(
                f"{output_file} exists and isn't empty, skipping due to --skip-existing flag"
            )
            return True

    cmd = [base_cmd]
    flag_str = ""
    reg_param_str = ""

    for param, value in params.items():
        if prefix_style == "auto":
            prefix = "-" if len(param) == 1 else "--"
        elif prefix_style == "single":
            prefix = "-"
        elif prefix_style == "double":
            prefix = "--"
        else:  # 'none'
            prefix = ""

        if value is True:
            flag_str += f"{param_sep}{prefix}{param}"
            continue

        reg_param_str += f"{param_sep}{prefix}{param}{assign_operator}{value}"

    cmd.append(reg_param_str)
    cmd.append(flag_str)
    positional_args_str = param_sep.join(positional_args)

    if positional_args_location == "end":
        cmd.extend([positional_args_str])
    elif positional_args_location == "start":
        cmd.insert(1, positional_args_str)
    else:
        raise ValueError(
            f"Invalid positional_args_location: {positional_args_location}"
        )

    cmd_str = " ".join(cmd)

    logger.info(f"Running command: {cmd_str}")
    import threading
    from collections import deque

    tail: deque = deque(maxlen=20)
    start_time = time()
    try:
        # stderr is merged into stdout so lines are logged live, in order
        process = subprocess.Popen(
            cmd_str,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
        logger.info(f"Command started (PID {process.pid})")

        def _pump() -> None:
            for line in process.stdout:  # type: ignore[union-attr]
                line = line.rstrip()
                if line:
                    tail.append(line)
                    logger.info(f"[{base_cmd}] {line}")

        reader = threading.Thread(target=_pump, daemon=True)
        reader.start()
        if resource_monitoring:
            while process.poll() is None:
                try:
                    proc = Process(process.pid)
                    cpu = proc.cpu_percent()
                    mem = proc.memory_info().rss + sum(
                        child.memory_info().rss
                        for child in proc.children(recursive=True)
                    )
                    logger.info(f"Current CPU Usage: {cpu}%")
                    logger.info(f"Current Memory Usage: {mem / 1024:.2f} KB")
                except NoSuchProcess:
                    break
                sleep(1)
        process.wait()
        reader.join()
        elapsed = time() - start_time
        rc = process.returncode
        logger.info(f"Command finished in {elapsed:.2f}s with exit code {rc}")
        if rc != 0:
            sig = ""
            if rc < 0:
                sig = f" (terminated by signal {-rc})"
            elif rc > 128:
                sig = f" (possibly signal {rc - 128}; 137 = SIGKILL, often OOM)"
            logger.error(
                f"Command failed with exit code {rc}{sig} after {elapsed:.2f}s: {cmd_str}\n"
                "Last output lines:\n" + "\n".join(tail)
            )
            if check_status:
                raise subprocess.CalledProcessError(rc, cmd_str)
    except subprocess.CalledProcessError as e:
        logger.warning(f"Error: {e}")
        return False
    if check_output:
        if output_file == "":
            logger.warning(
                "Output file check requested but no output_file provided, assuming success."
            )
            return True
        return check_file_exist_isempty(output_file)
    if return_final_cmd:
        return cmd_str
    else:
        return True
