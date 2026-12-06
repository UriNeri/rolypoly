"""Verified reuse of pre-resolution HMM searches between pipeline stages.

HMMER's inferred Z/domZ depend on the query protein population. Consequently
subset reuse requires explicit, identical Z and domZ; otherwise only identical
protein populations are eligible, even if their nucleotide input is a subset.

Cache layout under ``<bundle>/search_cache``: ``<database sha256>/manifest.json``
(small header) and ``hits.parquet``, plus one ``proteins_<fasta sha256>.parquet``
fingerprint table shared by all databases. An identical input and protein file
reads only the header; subsets read the tables lazily.
"""
import json
import shutil
from pathlib import Path

import polars as pl

from rolypoly.utils.bio.translation import (
    fingerprint_frame,
    read_translation_inputs,
    translation_file_digest,
    write_fingerprint_table,
)

CACHE_SCHEMA_VERSION = 2



def hmm_signature(database, parameters):
    from importlib.metadata import version

    return {
        "tool": "pyhmmer.hmmsearch",
        "version": version("pyhmmer"),
        "database_sha256": translation_file_digest(database),
        "parameters": parameters,
    }


def save_hmm_search(bundle, database, output, parameters, fields):
    """Persist raw results and their search/translation provenance before filtering."""
    bundle = Path(bundle)
    manifest_path = bundle / "translation_manifest.json"
    translation = json.loads(manifest_path.read_text())
    signature = hmm_signature(database, parameters)
    cache = bundle / "search_cache" / signature["database_sha256"]
    cache.mkdir(parents=True, exist_ok=True)
    # All-string columns keep the raw text exactly (e.g. zero-padded profile names).
    pl.scan_csv(output, separator="\t", infer_schema=False).sink_parquet(
        cache / "hits.parquet", compression="zstd"
    )

    faa_digest = translation["files"]["predicted_orfs.faa"]
    proteins = bundle / "search_cache" / f"proteins_{faa_digest}.parquet"
    if not proteins.exists():
        write_fingerprint_table(bundle / "predicted_orfs.faa", proteins)
    manifest = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "signature": signature,
        "translation": translation,
        "translation_manifest_sha256": translation_file_digest(manifest_path),
        "proteins_file": proteins.name,
        "proteins_rows": pl.scan_parquet(proteins).select(pl.len()).collect().item(),
        "fields": fields,
        "result_sha256": translation_file_digest(cache / "hits.parquet"),
    }
    (cache / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def reuse_hmm_search(source, destination_bundle, database, output, parameters, fields, logger):
    """Return True only after a verified result is written; mismatches rerun normally."""
    if not source:
        return False
    source, destination_bundle = Path(source), Path(destination_bundle)
    try:
        signature = hmm_signature(database, parameters)
        cache = source / "search_cache" / signature["database_sha256"]
        manifest = json.loads((cache / "manifest.json").read_text())
        current = json.loads((destination_bundle / "translation_manifest.json").read_text())
        previous = manifest["translation"]
        if manifest["schema_version"] != CACHE_SCHEMA_VERSION or manifest["signature"] != signature:
            raise ValueError("search settings or tool version differ")
        if current["signature"] != previous["signature"] or current["signature"]["versions"] is None:
            raise ValueError("translation settings or version differ")
        if translation_file_digest(source / "translation_manifest.json") != manifest["translation_manifest_sha256"]:
            raise ValueError("source translation manifest changed since the search was cached")
        if not set(fields).issubset(manifest["fields"]):
            raise ValueError("cached search lacks requested alignment fields")
        if translation_file_digest(cache / "hits.parquet") != manifest["result_sha256"]:
            raise ValueError("cached results changed")

        # Identical input and protein file: nothing to compare per sequence.
        exact = (
            current["input_quick_digest"] == previous["input_quick_digest"]
            and current["files"]["predicted_orfs.faa"] == previous["files"]["predicted_orfs.faa"]
        )
        hits = pl.scan_parquet(cache / "hits.parquet")
        if not exact:
            current_inputs = read_translation_inputs(destination_bundle, current)
            source_manifest = json.loads((source / "translation_manifest.json").read_text())
            previous_inputs = read_translation_inputs(source, source_manifest, ids=current_inputs)
            if not all(previous_inputs.get(k) == v for k, v in current_inputs.items()):
                raise ValueError("input is not an identical subset of the original input")
            proteins = fingerprint_frame(destination_bundle / "predicted_orfs.faa")
            cached = pl.scan_parquet(source / "search_cache" / manifest["proteins_file"])
            matched = proteins.lazy().join(cached, on=["id", "header", "sha256"], how="semi").select(pl.len()).collect().item()
            if matched != proteins.height:
                raise ValueError("translated IDs or sequences differ")
            if proteins.height != manifest["proteins_rows"] and not all(parameters.get(k) is not None for k in ("Z", "domZ")):
                raise ValueError("protein subset changes HMMER's inferred Z/domZ; a fresh search is required")
            hits = (
                hits.with_columns(pl.col("query_full_name").str.extract(r"^(\S+)").alias("protein_id"))
                .join(proteins.lazy().select(pl.col("id").alias("protein_id")), on="protein_id", how="semi")
                .drop("protein_id")
            )
        hits.sink_csv(output, separator="\t")
    except (OSError, ValueError, KeyError, TypeError, pl.exceptions.PolarsError) as error:
        logger.info("Search reuse unavailable for %s: %s", database, error)
        Path(output).unlink(missing_ok=True)
        return False
    Path(str(output) + ".reuse.json").write_text(json.dumps({
        "source": str(cache.resolve()), "signature": signature,
        "result_sha256": translation_file_digest(output),
    }, indent=2) + "\n")
    logger.info("Reused verified raw marker search from %s", cache)
    return True
