"""For large six-frame nucleotide inputs, translation metadata and GFF output are
written in bounded batches and marker-hit coordinates are joined lazily. This
avoids materializing a Python dictionary for every translated frame. `--memory`
is not a hard process RAM cap; allow additional memory for the search backend,
reference database, and concurrent jobs. Six-frame output can be several times
larger than the nucleotide input on disk."""
import json
from pathlib import Path

import polars as pl

from rolypoly.utils.bio.polars_fastx import enrich_protein_coordinates
from rolypoly.utils.bio.translation import (
    CANONICAL_SIX_FRAME_DEFLINE,
    normalize_six_frame_output_streaming,
    normalize_translation_output,
    translate_6frx_numpy,
)


PARAMETERS = {
    "minimum_length": 0,
    "stops_as_x": True,
    "defline_template": CANONICAL_SIX_FRAME_DEFLINE,
}


def make_six_frame_fixture(tmp_path: Path):
    source = tmp_path / "input.fasta"
    native = tmp_path / "native.faa"
    source.write_text(
        ">contig:1 original description\nACGTACGTACGTACGTACGTACGTACGTACGT\n"
        ">other\nTTTACGTACGTACGTACGTACGTACGTACG\n"
    )
    translate_6frx_numpy(
        source, native, defline_template=CANONICAL_SIX_FRAME_DEFLINE
    )
    return source, native


def test_streaming_six_frame_bundle_matches_eager_outputs(tmp_path):
    source, native = make_six_frame_fixture(tmp_path)
    eager_dir = tmp_path / "eager"
    streaming_dir = tmp_path / "streaming"
    eager = normalize_translation_output(
        source, native, eager_dir, "six_frame", PARAMETERS
    )
    streamed = normalize_six_frame_output_streaming(
        source, native, streaming_dir, PARAMETERS, batch_size=2
    )

    assert isinstance(streamed, pl.LazyFrame)
    assert streamed.collect().to_dicts() == eager.to_dicts()
    for name in (
        "predicted_orfs.faa",
        "predicted_orfs.gff",
        "tool_outputs/predicted_orfs.faa",
    ):
        assert (streaming_dir / name).read_bytes() == (eager_dir / name).read_bytes()
    # The eager and streaming writers encode Parquet differently; compare contents.
    assert pl.read_parquet(streaming_dir / "translation_metadata.parquet").equals(
        pl.read_parquet(eager_dir / "translation_metadata.parquet")
    )
    manifests = [
        json.loads((directory / "translation_manifest.json").read_text())
        for directory in (streaming_dir, eager_dir)
    ]
    for manifest in manifests:
        manifest["files"].pop("translation_metadata.parquet")
    assert manifests[0] == manifests[1]
    assert manifests[0]["signature"]["method"] == "six-frame"


def test_large_six_frame_normalization_selects_streaming_path(tmp_path, monkeypatch):
    source, native = make_six_frame_fixture(tmp_path)
    monkeypatch.setattr(
        "rolypoly.utils.bio.translation.LARGE_SIX_FRAME_STREAMING_THRESHOLD",
        0,
    )
    result = normalize_translation_output(
        source, native, tmp_path / "bundle", "six_frame", PARAMETERS
    )
    assert isinstance(result, pl.LazyFrame)
    assert result.collect().height == 12


def test_lazy_coordinate_enrichment_matches_eager_for_both_strands(tmp_path):
    source, native = make_six_frame_fixture(tmp_path)
    metadata = normalize_six_frame_output_streaming(
        source, native, tmp_path / "bundle", PARAMETERS
    )
    ids = metadata.select("translation_id").head(2).collect()["translation_id"].to_list()
    reverse_id = metadata.filter(pl.col("frame_id") == -1).select(
        "translation_id"
    ).head(1).collect()["translation_id"][0]
    hits = pl.DataFrame(
        {"query_full_name": [ids[0], reverse_id], "q1": [1, 2], "q2": [3, 4]}
    )

    lazy_result = enrich_protein_coordinates(hits, metadata)
    eager_result = enrich_protein_coordinates(hits, metadata.collect())
    assert lazy_result.to_dicts() == eager_result.to_dicts()
    assert lazy_result["nt_start"].to_list() == [1, 21]
    assert lazy_result["nt_end"].to_list() == [9, 29]


def test_lazy_coordinate_enrichment_rejects_missing_or_invalid_hits(tmp_path):
    source, native = make_six_frame_fixture(tmp_path)
    metadata = normalize_six_frame_output_streaming(
        source, native, tmp_path / "bundle", PARAMETERS
    )
    hits = pl.DataFrame({"query_full_name": ["missing"], "q1": [1], "q2": [2]})
    try:
        enrich_protein_coordinates(hits, metadata)
    except ValueError as error:
        assert "Missing translation metadata" in str(error)
    else:
        raise AssertionError("Missing metadata should be rejected")
