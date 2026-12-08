"""Interactive, self-contained genome/marker maps for RolyPoly.

Builds a single standalone HTML report (no CDN / internet needed) from RolyPoly
annotation outputs. Rendering uses vanilla JS + inline SVG embedded in the page;
data is embedded as JSON. No plotting library or browser bundler is used.

The report is organised into tabs, each shown only when the corresponding data is
available (and arbitrary extra tabs can be supplied, e.g. predicted taxonomy):

* **Table** / **Genome maps** -- per-contig protein-domain maps (annotate-protein
  ``combined_annotations.tsv``, hmmsearch or mmseqs2/diamond) with an all-hits vs
  best-only toggle and a selectable "best" criterion, plus an RNA track
  (annotate-rna: discrete features classified into rRNA / tRNA / IRES / ribozyme /
  riboswitch / frameshift / UTR / CRE / motif, and a base-pairing-density strip for
  full-length dot-bracket structures) and a nucleic track (per-contig alignments to
  reference viruses).
* **Nucleic hits** -- the nucleic-search (``results_vs_*.tab``) table.
* **Run stats** -- reads filtering and assembly statistics.
* **Extra tabs** -- any additional tabular layers passed by the caller.

Best-hit resolution collapses partial and nested overlaps and sources RolyPoly's
own ``consolidate_hits`` (rolypoly.utils.bio.interval_ops), with a native polars
fallback. Protein and RNA hits are resolved separately. The "source" best-criterion
uses a *precedence* order (RVMT > NVPC > Pfam > genomad > VFAM by default): a hit
from a lower-priority source is only superseded where a higher-priority hit
overlaps it -- lower-priority sources are never globally excluded.

Conventions: polars only (no pandas), native header parsing (no biopython),
generic column mapping via the *Spec dataclasses.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import polars as pl
from needletail import parse_fastx_file

from rolypoly.utils.bio.motif_features import merge_short_motifs
from rolypoly.utils.bio.polars_fastx import RNA_FEATURE_TYPES, classify_rfam_feature

try:
    from rolypoly.utils.logging.loggit import get_logger

    logger = get_logger()
except Exception:
    import logging

    logger = logging.getLogger("rolypoly.utils.viz.genome_maps")
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO)


__all__ = [
    "MarkerTableSpec", "load_marker_table", "tag_best_hits", "build_contig_models",
    "infer_marker_spec", "normalize_hit_columns",
    "RnaFeatureSpec", "load_rna_features", "build_rna_by_contig", "attach_rna",
    "classify_rna_feature",
    "NucleicSpec", "build_nucleic_by_contig", "attach_nucleic", "find_nucleic_tables",
    "MotifSpec", "build_motifs_by_contig", "attach_motifs", "find_motif_tables",
    "load_run_stats", "parse_rrna_reference",
    "table_to_tab", "render_html", "write_genome_maps", "build_palette",
    "find_annotation_tables", "write_report_for_dir", "load_contig_lengths",
    "DEFAULT_PALETTE", "BEST_CRITERIA", "DEFAULT_SOURCE_PRIORITY",
]

BASE_COLORS = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]
DEFAULT_PALETTE: dict[str, str] = {
    "rvmt": "#C44E52", "nvpc": "#DD8452", "pfam": "#4C72B0",
    "genomad": "#55A868", "vfam": "#8172B3",
}
RNA_TYPE_COLORS: dict[str, str] = {
    "rRNA": "#C44E52", "Host match": "#C44E52", "tRNA": "#1F77B4", "IRES": "#9467BD",
    "ribozyme": "#D62728", "riboswitch": "#E377C2", "frameshift": "#BCBD22",
    "UTR": "#17BECF", "CRE": "#FF7F0E", "motif": "#8C564B",
    "structure": "#9aa2b1", "ncRNA": "#8C564B", "other": "#7F7F7F",
}
NUCLEIC_COLORS: dict[str, str] = {
    "rvmt": "#C44E52", "ncbi_ribovirus": "#3d6fb4", "other": "#6b7280",
}
# RdRp catalytic motifs A-G (A/B/C are the canonical core; D-G seen in some clades).
MOTIF_COLORS: dict[str, str] = {
    "A": "#C44E52", "B": "#4C72B0", "C": "#55A868", "D": "#8172B3",
    "E": "#DD8452", "F": "#17BECF", "G": "#DA8BC3", "other": "#7F7F7F",
}
BEST_CRITERIA: dict[str, str] = {
    "score": "highest score",
    "evalue": "lowest E-value",
    "longest": "longest",
    "source": "source priority",
}
# Precedence order for the "source" criterion: RVMT first, then NVPC, Pfam,
# genomad, VFAM. Lower-priority sources are NOT excluded -- they win wherever no
# higher-priority hit overlaps them.
DEFAULT_SOURCE_PRIORITY = ["rvmt", "nvpc", "pfam", "genomad", "vfam"]
DEFAULT_RNA_SOURCE_PRIORITY = ["Infernal", "Rfam", "tRNAscan-SE", "Aragorn", "IRESfinder", "RNAMotif"]
PAIRED_SYMBOLS = set("()[]{}<>AaBbCcDd")


def build_palette(sources, overrides=None):
    """Return a {source: hex} palette honouring DEFAULT_PALETTE and user overrides,
    assigning distinct fallback colours to any unknown source."""
    palette: dict[str, str] = {}
    used = set(DEFAULT_PALETTE.values())
    fallback = iter(BASE_COLORS)
    for source in sources:
        if overrides and source in overrides:
            palette[source] = overrides[source]
        elif source in DEFAULT_PALETTE:
            palette[source] = DEFAULT_PALETTE[source]
        else:
            colour = next((c for c in fallback if c not in used), None)
            if colour is None:
                colour = BASE_COLORS[abs(hash(source)) % len(BASE_COLORS)]
            palette[source] = colour
            used.add(colour)
    return palette


def parse_orf_header(query):
    """Parse a pyrodigal/Prodigal-style ORF header into gene coordinates.
    Returns keys orf_id, contig, g_start, g_end, strand, contig_len."""
    parts = [p.strip() for p in str(query).split(" # ")]
    orf_id = parts[0]
    g_start = g_end = strand = None
    if len(parts) >= 4:
        try:
            g_start, g_end, strand = int(parts[1]), int(parts[2]), int(parts[3])
        except ValueError:
            pass
    contig = re.sub(r"_\d+$", "", orf_id) if re.search(r"_\d+$", orf_id) else orf_id
    length_match = re.search(r"length_(\d+)", orf_id)
    contig_len = int(length_match.group(1)) if length_match else None
    return {"orf_id": orf_id, "contig": contig, "g_start": g_start,
            "g_end": g_end, "strand": strand, "contig_len": contig_len}


def read_hit_table(path):
    """Read a TSV / CSV / Parquet table by extension into a polars DataFrame.
    Text formats are read as all-Utf8 so mixed/empty cells never break typing."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pl.read_parquet(path)
    separator = "\t" if suffix in (".tsv", ".tab", ".txt") else ","
    return pl.read_csv(path, separator=separator, infer_schema_length=0,
                       null_values=["", "NA", "nan", "NaN"], quote_char='"')


def nonempty(value):
    """Return a stripped string if ``value`` carries real content, else None.
    Treats '', whitespace, and literal quote-only strings ('""', "''") as empty."""
    if value is None:
        return None
    text = str(value).strip()
    if text in ("", '""', "''", "NA", "nan", "NaN", "None", "."):
        return None
    return text


# MARKERS (annotate-protein / marker-search)
@dataclass
class MarkerTableSpec:
    """Maps logical fields to columns in a hit table. Defaults = annotate-protein
    / marker-search hmmsearch schema."""

    query: str = "query_full_name"
    profile: str = "hmm_full_name"
    source: str = "source"

    env_from: str = "env_from"
    env_to: str = "env_to"
    qlen: str = "qlen"

    hmm_from: str = "hmm_from"
    hmm_to: str = "hmm_to"
    hmm_len: str = "hmm_len"

    evalue: str = "full_hmm_evalue"
    score: str = "full_hmm_score"
    coverage: str = "hmm_cov"
    ali_len: str = "ali_len"

    accession: str | None = "profile_accession"
    aligned_seq: str | None = "identity_str"
    description_cols: tuple = (
        "dom_desc", "nvpc_meta_Description",
        "genomad_meta_ANNOTATION_DESCRIPTION",
        "vfam_meta_ConsensusFunctionalDescription",
        "uniref50_meta_Cluster Name",
    )

    q1: str = "q1"
    q2: str = "q2"

    contig: str | None = None
    contig_len: str | None = None
    nt_from: str | None = None
    nt_to: str | None = None
    g_start: str | None = None
    g_end: str | None = None
    strand: str | None = None

    query_parser: Callable[[str], dict] = field(default=parse_orf_header)
    max_desc_len: int = 260


def normalize_hit_columns(df):
    """Canonicalise column-name variants by sourcing RolyPoly's
    ``normalize_column_names`` (rolypoly.utils.bio.polars_fastx); falls back to the
    same mapping if the import is unavailable. Safe/idempotent on hmmsearch tables."""
    try:
        from rolypoly.utils.bio.polars_fastx import normalize_column_names
        return normalize_column_names(df)
    except Exception:
        mapping = {
            "begin": "start", "from": "start", "seq_from": "start",
            "query_start": "start", "qstart": "start",
            "to": "end", "seq_to": "end", "query_end": "end", "qend": "end",
            "qseqid": "sequence_id", "sequence_ID": "sequence_id",
            "contig_id": "sequence_id", "contig": "sequence_id",
            "query": "sequence_id", "id": "sequence_id", "name": "sequence_id",
            "bitscore": "score", "bit_score": "score", "bits": "score",
            "e_value": "evalue", "tool": "source", "method": "source",
            "db": "source", "database": "source",
            "feature": "type", "annotation": "type", "category": "type",
        }
        rename = {k: v for k, v in mapping.items() if k in df.columns}
        return df.rename(rename) if rename else df


def infer_marker_spec(df):
    """Return a MarkerTableSpec auto-configured for the table's schema (hmmsearch
    vs normalised mmseqs2/diamond BLAST tab-6)."""
    cols = set(df.columns)
    if {"query_full_name", "hmm_full_name"}.issubset(cols):
        return MarkerTableSpec(source="source" if "source" in cols else "database_id")

    def first(cands, default=None):
        return next((c for c in cands if c in cols), default)

    pos_from = first(["q1", "qstart", "start", "env_from"], "start")
    pos_to = first(["q2", "qend", "end", "env_to"], "end")
    return MarkerTableSpec(
        query=first(["query_full_name", "qseqid", "query", "sequence_id"], "sequence_id"),
        profile=first(["hmm_full_name", "sseqid", "target", "theader", "profile_name"], "sseqid"),
        source=first(["source", "database", "db"], "source"),
        env_from=pos_from, env_to=pos_to, q1=pos_from, q2=pos_to,
        qlen=first(["qlen", "query_length"], "qlen"),
        hmm_from=first(["hmm_from", "sstart"], "sstart"),
        hmm_to=first(["hmm_to", "send"], "send"),
        hmm_len=first(["hmm_len", "slen", "tlen"], "slen"),
        evalue=first(["full_hmm_evalue", "evalue", "e_value"], "evalue"),
        score=first(["full_hmm_score", "score", "bitscore", "bits"], "score"),
        coverage=first(["hmm_cov", "coverage"], "hmm_cov"),
        ali_len=first(["ali_len", "length", "alnlen"], "length"),
        accession=first(["profile_accession", "target_accession", "accession"], "profile_accession"),
        aligned_seq=first(["identity_str", "aligned_region"], None),
        description_cols=(
            "dom_desc", "nvpc_meta_Description",
            "genomad_meta_ANNOTATION_DESCRIPTION",
            "vfam_meta_ConsensusFunctionalDescription", "uniref50_meta_Cluster Name", "stitle", "salltitles",
        ),
    )


def load_marker_table(data, spec=None, min_score=None, max_evalue=None):
    """Load and normalise a protein/marker hit table into a canonical schema.
    If ``spec`` is None the schema is auto-detected. Adds a stable ``rp_row_uid``."""
    df = data.clone() if isinstance(data, pl.DataFrame) else read_hit_table(data)
    if spec is None:
        df = normalize_hit_columns(df)
        spec = infer_marker_spec(df)
    # Prefer explicit genomic provenance produced by coordinate enrichment.
    if "translation_id" in df.columns:
        from dataclasses import replace
        df = df.with_columns(pl.col("translation_id").alias(spec.query))
        spec = replace(spec, contig="source_seq_id", contig_len="contig_length",
                       g_start="translation_nt_start", g_end="translation_nt_end",
                       strand="strand", nt_from="nt_start", nt_to="nt_end",
                       env_from="aa_start", env_to="aa_end")
    df = df.with_row_index("rp_row_uid")

    # Sequence-search tables retain only the ORF ID, whereas HMM tables carry
    # the full Prodigal header. Recover coordinates from the companion FASTA.
    orf_headers = {}
    if not isinstance(data, pl.DataFrame):
        orf_fasta = Path(data).parent / "predicted_orfs.faa"
        if orf_fasta.is_file():
            with orf_fasta.open() as handle:
                for line in handle:
                    if line.startswith(">"):
                        header = line[1:].strip()
                        orf_headers[header.split()[0]] = header
    queries = df[spec.query].to_list()
    parsed = pl.DataFrame([
        spec.query_parser(orf_headers.get(str(q), q)) for q in queries
    ])

    def take(colname, key, dtype):
        if colname and colname in df.columns:
            return pl.col(colname).cast(dtype, strict=False)
        return pl.Series(key, parsed[key]).cast(dtype, strict=False)

    df = df.with_columns(orf_id=parsed["orf_id"]).with_columns([
        take(spec.contig, "contig", pl.Utf8).alias("contig"),
        take(spec.contig_len, "contig_len", pl.Float64).alias("contig_len"),
        take(spec.g_start, "g_start", pl.Float64).alias("g_start"),
        take(spec.g_end, "g_end", pl.Float64).alias("g_end"),
        take(spec.strand, "strand", pl.Float64).alias("strand"),
    ])

    def numcol(name):
        return (pl.col(name).cast(pl.Float64, strict=False) if name in df.columns
                else pl.lit(None, dtype=pl.Float64))

    df = df.with_columns([
        pl.col(spec.env_from).cast(pl.Float64, strict=False).alias("aa_from"),
        pl.col(spec.env_to).cast(pl.Float64, strict=False).alias("aa_to"),
        numcol(spec.qlen).alias("qlen_n"),
        numcol(spec.hmm_from).alias("hmm_from_n"),
        numcol(spec.hmm_to).alias("hmm_to_n"),
        numcol(spec.hmm_len).alias("hmm_len_n"),
        numcol(spec.evalue).alias("evalue"),
        numcol(spec.score).alias("score"),
        numcol(spec.coverage).alias("coverage"),
        numcol(spec.ali_len).alias("ali_len_n"),
        pl.col(spec.profile).cast(pl.Utf8).alias("profile"),
        pl.col(spec.source).cast(pl.Utf8).alias("source_n"),
    ])

    df = df.with_columns(
        (pl.col(spec.accession).cast(pl.Utf8) if spec.accession in df.columns
         else pl.lit(None, dtype=pl.Utf8)).alias("accession"),
        (pl.col(spec.aligned_seq).cast(pl.Utf8)
         if (spec.aligned_seq and spec.aligned_seq in df.columns)
         else pl.lit(None, dtype=pl.Utf8)).alias("aligned_seq"),
    )

    desc_present = [c for c in spec.description_cols if c in df.columns]
    desc_expr = (pl.coalesce([
        pl.when(pl.col(c).cast(pl.Utf8).str.strip_chars().str.len_chars() > 0)
        .then(pl.col(c).cast(pl.Utf8)).otherwise(None) for c in desc_present
    ]) if desc_present else pl.lit(None, dtype=pl.Utf8))
    df = df.with_columns(desc_expr.alias("description"))

    df = df.with_columns([
        pl.col("strand").fill_null(1).alias("strand"),
        pl.col("g_start").fill_null(1).alias("g_start"),
        pl.when(pl.col("g_end").is_null())
        .then(pl.when(pl.col("qlen_n").is_not_null() & (pl.col("qlen_n") > 0))
              .then(pl.col("qlen_n") * 3).otherwise(pl.col("aa_to") * 3))
        .otherwise(pl.col("g_end")).alias("g_end"),
    ])

    if (spec.nt_from and spec.nt_from in df.columns
            and spec.nt_to and spec.nt_to in df.columns):
        df = df.with_columns([
            pl.col(spec.nt_from).cast(pl.Float64, strict=False).alias("nt_from"),
            pl.col(spec.nt_to).cast(pl.Float64, strict=False).alias("nt_to"),
        ])
    else:
        nt_a = (pl.when(pl.col("strand") == -1)
                .then(pl.col("g_end") - (pl.col("aa_from") - 1) * 3)
                .otherwise(pl.col("g_start") + (pl.col("aa_from") - 1) * 3))
        nt_b = (pl.when(pl.col("strand") == -1)
                .then(pl.col("g_end") - pl.col("aa_to") * 3 + 1)
                .otherwise(pl.col("g_start") + pl.col("aa_to") * 3 - 1))
        df = df.with_columns([pl.min_horizontal(nt_a, nt_b).alias("nt_from"),
                              pl.max_horizontal(nt_a, nt_b).alias("nt_to")])

    df = df.with_columns(
        pl.when(pl.col("contig_len").is_null() | (pl.col("contig_len") <= 0))
        .then(pl.max_horizontal(pl.col("nt_to"), pl.col("g_end")).max().over("contig"))
        .otherwise(pl.col("contig_len")).alias("contig_len")
    )

    if min_score is not None:
        df = df.filter(pl.col("score") >= min_score)
    if max_evalue is not None:
        df = df.filter(pl.col("evalue") <= max_evalue)

    logger.info("genome_maps: loaded %d protein hits / %d contigs / %d ORFs / %d source(s)",
                df.height, df["contig"].n_unique(), df["orf_id"].n_unique(),
                df["source_n"].n_unique())
    return df


def rank_columns_for_criterion(criterion, spec, columns):
    """Build a consolidate_hits rank string for a criterion from available columns."""
    have = columns.__contains__
    if criterion == "evalue":
        tokens = ([f"+{spec.evalue}"] if have(spec.evalue) else []) + \
                 ([f"-{spec.score}"] if have(spec.score) else [])
    elif criterion == "longest":
        tokens = ["-rp_width"] + ([f"-{spec.score}"] if have(spec.score) else [])
    elif criterion == "source":
        tokens = ["+rp_src_rank"] + ([f"-{spec.score}"] if have(spec.score) else [])
    else:
        tokens = ([f"-{spec.score}"] if have(spec.score) else []) + \
                 ([f"+{spec.evalue}"] if have(spec.evalue) else [])
    return ",".join(tokens) or "-rp_width"


def native_best_per_range(slim, spec, criterion, min_overlap_positions):
    """Dependency-free per-query greedy resolution mirroring one_per_range."""
    if criterion == "evalue":
        by, descending = ["rp_ev", "rp_sc"], [False, True]
    elif criterion == "longest":
        by, descending = ["rp_width", "rp_sc"], [True, True]
    elif criterion == "source":
        by, descending = ["rp_src_rank", "rp_sc"], [False, True]
    else:
        by, descending = ["rp_sc", "rp_ev"], [True, False]
    work = slim.sort(by, descending=descending, nulls_last=True)
    keep: set[int] = set()
    for _, sub in work.group_by(spec.query, maintain_order=True):
        placed: list[tuple[int, int]] = []
        for row in sub.iter_rows(named=True):
            start, end = int(min(row["rp_q1"], row["rp_q2"])), int(max(row["rp_q1"], row["rp_q2"]))
            if all(min(end, pe) - max(start, ps) < min_overlap_positions for ps, pe in placed):
                keep.add(int(row["rp_row_uid"]))
                placed.append((start, end))
    return keep


def tag_best_hits(df, spec=None, criteria=tuple(BEST_CRITERIA),
                  min_overlap_positions=1, source_priority=None):
    """Add one boolean ``is_best_<criterion>`` column per criterion (score / evalue
    / longest / source). Sources RolyPoly's ``consolidate_hits`` when importable,
    else a native fallback.

    The "source" criterion applies ``source_priority`` as a *precedence* order (via
    ``rp_src_rank``, tie-broken by score): a hit is kept unless a higher-priority
    source overlaps it. Unlisted sources sort last but are still eligible -- i.e. a
    source lower in the list (e.g. VFAM) still wins any locus that no
    higher-priority hit covers; it is never globally excluded.
    """
    spec = spec or MarkerTableSpec()
    source_priority = list(source_priority or DEFAULT_SOURCE_PRIORITY)
    columns = set(df.columns)
    have_pos = spec.q1 in columns and spec.q2 in columns
    priority_map = {s: i for i, s in enumerate(source_priority)}

    df = df.with_columns([
        (pl.col(spec.q2).cast(pl.Int64, strict=False)
         - pl.col(spec.q1).cast(pl.Int64, strict=False)).abs().alias("rp_width")
        if have_pos else (pl.col("aa_to") - pl.col("aa_from")).abs().alias("rp_width"),
        pl.col("source_n").replace_strict(priority_map, default=len(source_priority))
          .cast(pl.Int64).alias("rp_src_rank"),
    ])

    slim_native = df.select([
        pl.col("rp_row_uid"), pl.col(spec.query).alias(spec.query),
        (pl.col(spec.q1).cast(pl.Int64, strict=False) if have_pos
         else pl.col("aa_from").cast(pl.Int64)).alias("rp_q1"),
        (pl.col(spec.q2).cast(pl.Int64, strict=False) if have_pos
         else pl.col("aa_to").cast(pl.Int64)).alias("rp_q2"),
        pl.col("score").alias("rp_sc"), pl.col("evalue").alias("rp_ev"),
        pl.col("rp_width"), pl.col("rp_src_rank"),
    ])

    consolidate = None
    if have_pos:
        try:
            from rolypoly.utils.bio.interval_ops import consolidate_hits
            consolidate = consolidate_hits
        except Exception as exc:
            logger.info("genome_maps: consolidate_hits unavailable (%s); native fallback", exc)

    for criterion in criteria:
        if consolidate is not None:
            slim = df.select([
                c for c in {"rp_row_uid", spec.query, spec.profile, spec.q1, spec.q2,
                            spec.score, spec.evalue, "rp_width", "rp_src_rank"}
                if c in df.columns
            ]).with_columns([
                pl.col(spec.score).cast(pl.Float64, strict=False),
                pl.col(spec.evalue).cast(pl.Float64, strict=False),
            ])
            rank_columns = rank_columns_for_criterion(criterion, spec, set(slim.columns))
            try:
                resolved = consolidate(
                    input=slim, one_per_range=True,
                    column_specs=f"{spec.query},{spec.profile}",
                    rank_columns=rank_columns,
                    min_overlap_positions=min_overlap_positions,
                )
                best_uids = set(resolved["rp_row_uid"].to_list())
            except Exception as exc:
                logger.info("genome_maps: consolidate_hits failed for '%s' (%s); native", criterion, exc)
                best_uids = native_best_per_range(slim_native, spec, criterion, min_overlap_positions)
        else:
            best_uids = native_best_per_range(slim_native, spec, criterion, min_overlap_positions)

        df = df.with_columns(pl.col("rp_row_uid").is_in(list(best_uids)).alias(f"is_best_{criterion}"))
        logger.info("genome_maps: best[%s] kept %d/%d", criterion, len(best_uids), df.height)

    return df


def clean_value(value, kind="str"):
    """Coerce a polars cell to a JSON-safe python scalar (dropping NaN)."""
    if value is None:
        return None
    if kind == "int":
        return None if (isinstance(value, float) and math.isnan(value)) else int(value)
    if kind == "float":
        return None if (isinstance(value, float) and math.isnan(value)) else float(value)
    return value


def build_contig_models(df, spec=None, criteria=tuple(BEST_CRITERIA)):
    """Turn a normalised protein frame into JSON-ready per-contig dicts, sorted by
    best score. Each hit carries a ``best`` map {criterion: bool}."""
    spec = spec or MarkerTableSpec()
    for criterion in criteria:
        column = f"is_best_{criterion}"
        if column not in df.columns:
            df = df.with_columns(pl.lit(True).alias(column))
    contigs: list[dict] = []

    for contig, contig_df in df.group_by("contig", maintain_order=True):
        contig = contig[0] if isinstance(contig, tuple) else contig
        contig_len = int(contig_df["contig_len"].max() or contig_df["nt_to"].max() or 1)
        orfs = []
        for orf_id, orf_df in contig_df.group_by("orf_id", maintain_order=True):
            orf_id = orf_id[0] if isinstance(orf_id, tuple) else orf_id
            first = orf_df.row(0, named=True)
            hits = []
            for row in orf_df.iter_rows(named=True):
                desc = row["description"] or ""
                if len(desc) > spec.max_desc_len:
                    desc = desc[: spec.max_desc_len - 3] + "..."
                aligned = row.get("aligned_seq") or ""
                if len(aligned) > 400:
                    aligned = aligned[:397] + "..."
                hits.append({
                    "source": row["source_n"], "profile": str(row["profile"]),
                    "acc": row["accession"] or "",
                    "evalue": clean_value(row["evalue"], "float"),
                    "score": None if row["score"] is None else round(row["score"], 1),
                    "cov": None if row["coverage"] is None else round(row["coverage"], 3),
                    "ali_len": clean_value(row["ali_len_n"], "int"),
                    "aa_from": clean_value(row["aa_from"], "int"),
                    "aa_to": clean_value(row["aa_to"], "int"),
                    "hmm_from": clean_value(row["hmm_from_n"], "int"),
                    "hmm_to": clean_value(row["hmm_to_n"], "int"),
                    "hmm_len": clean_value(row["hmm_len_n"], "int"),
                    "nt_from": clean_value(row["nt_from"], "int"),
                    "nt_to": clean_value(row["nt_to"], "int"),
                    "aln": aligned, "desc": desc,
                    "matched_sequence": row.get("matched_sequence"),
                    "best": {c: bool(row[f"is_best_{c}"]) for c in criteria},
                })
            hits.sort(key=lambda h: (h["nt_from"] or 0, h["nt_to"] or 0))
            orfs.append({
                "orf_id": orf_id, "start": clean_value(first["g_start"], "int"),
                "end": clean_value(first["g_end"], "int"),
                "strand": clean_value(first["strand"], "int") or 1,
                "qlen": clean_value(first["qlen_n"], "int"), "hits": hits,
                "translation_method": first.get("translation_method"),
                "label": orf_id,
                "original_header": first.get("original_header") or orf_id,
                "frame": clean_value(first.get("frame_id"), "int"),
            })

        if all(o.get("translation_method") in ("six-frame", "six_frame") for o in orfs):
            orfs.sort(key=lambda o: (o["frame"] < 0, abs(o["frame"])))
        else:
            orfs.sort(key=lambda o: (o["start"], o["end"], o["orf_id"]))
        all_hits = [h for orf in orfs for h in orf["hits"]]
        best_score = max((h["score"] or 0) for h in all_hits)
        sources = sorted({h["source"] for h in all_hits})
        top = max(all_hits, key=lambda h: (h["score"] or 0))
        name_match = re.match(r"(.+?)_length_(\d+)", contig)
        short = f"{name_match.group(1)} ({int(name_match.group(2))} bp)" if name_match else contig
        n_best = {c: sum(1 for h in all_hits if h["best"][c]) for c in criteria}
        contigs.append({
            "contig": contig, "short": short, "length": contig_len, "orfs": orfs,
            "n_orfs": len(orfs), "n_hits": len(all_hits), "n_best": n_best,
            "query_label": "translated frames" if all(o.get("translation_method") in ("six-frame", "six_frame") for o in orfs) else "ORFs",
            "n_source": len(sources), "sources": sources,
            "best_score": round(best_score, 1), "top_profile": top["profile"],
            "rna": None, "nucleic": None, "motifs": None,
        })

    contigs.sort(key=lambda c: -c["best_score"])
    return contigs


def attach_marker_evidence(contigs, tables, extra_tabs, contig_lengths=None):
    """Append marker queries independently of annotation ORFs, without rescoring."""
    from rolypoly.utils.bio.interval_ops import amino_to_nucleotide

    by_contig = {c["contig"]: c for c in contigs}
    lengths = dict(contig_lengths or {})
    lengths.update({c["contig"]: c["length"] for c in contigs})
    for index, table in enumerate(tables or []):
        raw = read_hit_table(table)
        if raw.is_empty():
            continue
        # Older six-frame marker tables retain a signed frame and parent ID.
        # Recover only this unambiguous format; never guess gene coordinates.
        from rolypoly.utils.bio.translation import translation_records
        fasta = Path(table).parent / "predicted_orfs.faa"
        proteins = {header.split()[0]: seq for header, seq in translation_records(fasta)} if fasta.exists() else {}
        rows, unplaced = [], []
        for row in raw.iter_rows(named=True):
            if row.get("nt_start") is None:
                query = str(row.get("query_full_name", "")).split()[0]
                match = re.fullmatch(r"(.+)_frame=([+-]?[123])", query)
                parent = row.get("source_seq_id")
                length = lengths.get(parent)
                if not match or match[1] != parent or not length:
                    unplaced.append(row)
                    continue
                frame = int(match[2])
                lo = abs(frame) if frame > 0 else 1 + (length - abs(frame) + 1) % 3
                hi = lo + ((length - abs(frame) + 1) // 3) * 3 - 1
                start, end = amino_to_nucleotide(row["q1"], row["q2"], lo, hi, 1 if frame > 0 else -1)
                row.update(translation_id=query, contig_length=length,
                           translation_nt_start=lo, translation_nt_end=hi,
                           nt_start=start, nt_end=end, aa_start=row["q1"], aa_end=row["q2"],
                           strand=1 if frame > 0 else -1, translation_method="six-frame", frame_id=frame)
            query_id = row.get("translation_id") or str(row.get("query_full_name", "")).split()[0]
            if not row.get("translation_id") and row.get("source_seq_id") and row.get("translation_nt_start") is not None:
                row.update(translation_id=query_id, aa_start=row.get("q1"), aa_end=row.get("q2"))
            protein = proteins.get(query_id) or row.get("full_qseq")
            a, b = row.get("aa_start"), row.get("aa_end")
            try:
                aa_start = int(float(a)) if a not in (None, "") else None
                aa_end = int(float(b)) if b not in (None, "") else None
            except (TypeError, ValueError, OverflowError):
                aa_start = aa_end = None
            row["matched_sequence"] = (
                protein[aa_start - 1:aa_end]
                if protein and aa_start is not None and aa_end is not None
                and 1 <= aa_start <= aa_end
                else row.get("aligned_region")
            )
            if row["matched_sequence"]:
                row["matched_sequence"] = row["matched_sequence"].replace("-", "").replace(".", "").upper()
            rows.append(row)
        if unplaced:
            extra_tabs.append(table_to_tab(pl.DataFrame(unplaced),
                "Marker hits without genomic mapping", f"unplaced_markers_{index}"))
        if not rows:
            continue
        df = load_marker_table(pl.DataFrame(rows, infer_schema_length=None))
        for model in build_contig_models(df):
            for orf in model["orfs"]:
                orf["evidence_stage"] = "marker-search"
                for hit in orf["hits"]:
                    hit.update(evidence_stage="marker-search", translation_method=orf["translation_method"],
                               evidence_file=str(table), strand=orf["strand"], frame=orf["frame"])
            parent = model["contig"]
            if parent not in by_contig:
                by_contig[parent] = model
                contigs.append(model)
            else:
                c = by_contig[parent]
                c["orfs"].extend(model["orfs"])
                c["length"] = max(c["length"], model["length"])
                c["n_orfs"] += model["n_orfs"]
                c["n_hits"] += model["n_hits"]
                for criterion, count in model["n_best"].items():
                    c["n_best"][criterion] += count
                c["sources"] = sorted(set(c["sources"]) | set(model["sources"]))
                c["n_source"] = len(c["sources"])
                if model["best_score"] > c["best_score"]:
                    c["best_score"], c["top_profile"] = model["best_score"], model["top_profile"]
            by_contig[parent]["query_label"] = "translated queries"
    mark_supporting_marker_hits(contigs)
    return contigs


def mark_supporting_marker_hits(contigs):
    """Group covered marker evidence without merging coordinates or search scores."""
    for contig in contigs:
        for orf in contig["orfs"]:
            for hit in orf["hits"]:
                hit.pop("marker_support", None)
                hit.pop("supporting_annotation", None)
        annotations = [(o, h) for o in contig["orfs"] if not o.get("evidence_stage") for h in o["hits"]]
        for orf in contig["orfs"]:
            if orf.get("evidence_stage") != "marker-search":
                continue
            for hit in orf["hits"]:
                for other, reference in annotations:
                    if (hit["source"].lower(), hit["profile"], orf["strand"]) != (reference["source"].lower(), reference["profile"], other["strand"]):
                        continue
                    keys = ("nt_from", "nt_to", "hmm_from", "hmm_to")
                    if any(hit.get(k) is None or reference.get(k) is None for k in keys):
                        continue
                    if ((hit["nt_from"] - reference["nt_from"]) % 3 == 0
                        and reference["nt_from"] <= hit["nt_from"] <= hit["nt_to"] <= reference["nt_to"]
                        and reference["hmm_from"] <= hit["hmm_from"] <= hit["hmm_to"] <= reference["hmm_to"]):
                        hit["supporting_annotation"] = other["orf_id"]
                        reference.setdefault("marker_support", []).append(orf["orf_id"])
                        break


# RNA (annotate-rna output)
@dataclass
class RnaFeatureSpec:
    """Column mapping for a RolyPoly annotate-rna GFF-like table."""

    seq_id: str = "sequence_id"
    type: str = "type"
    start: str = "start"
    end: str = "end"
    score: str = "score"
    source: str = "source"
    strand: str = "strand"
    profile: str = "profile_name"
    rfam_id: str = "rfam_id"
    rfam_type: str = "rfam_type"
    rna_class: str = "rna_class"
    evalue: str = "evalue"
    ribozyme_desc: str = "ribozyme_description"
    trna_type: str = "tRNA_type"
    anticodon: str = "anticodon"
    motif_type: str = "motif_type"
    structure: str = "structure"
    sequence: str = "sequence"
    structure_type: str = "RNA_secondary_structure"
    max_seq_preview: int = 60


def classify_rna_feature(
    rtype: str, profile: str = "", descr: str = "", motif: str = "",
    accession: str = "", family_type: str = "", rna_class: str = "",
) -> str:
    """Use exported SO types or shared curated Rfam typing, never substring guesses."""
    rtype = (rtype or "").strip()
    if rtype == "RNA_secondary_structure":
        return "structure"
    if rna_class and rtype in RNA_FEATURE_TYPES:
        return rna_class
    if accession or family_type or rtype == "ribozyme" and not rna_class:
        return classify_rfam_feature(accession, profile, family_type)[1]
    if rtype in RNA_FEATURE_TYPES:
        return rna_class or RNA_FEATURE_TYPES[rtype][1]
    return {
        "IRES": "IRES", "RNA_motif": "motif", "RNA_element": "CRE",
    }.get(rtype, "other")


def rna_feature_note(klass, spec, row, get):
    """Build a concise, informative note for a discrete RNA feature.

    Uses only meaningful fields: the human description (ribozyme_description) for
    all classes, tRNA type + anticodon *only* for tRNA features, and motif type
    *only* for motif features. Empty/placeholder values are dropped, so we never
    emit noise like ``tRNA: "" \xb7 anticodon: "" \xb7 motif: ""``.
    """
    notes = []
    descr = nonempty(get(row, spec.ribozyme_desc))
    if descr:
        notes.append(descr)
    if klass == "tRNA":
        trna = nonempty(get(row, spec.trna_type))
        anti = nonempty(get(row, spec.anticodon))
        if trna:
            notes.append(f"tRNA-{trna}")
        if anti:
            notes.append(f"anticodon {anti}")
    if klass == "motif":
        motif = nonempty(get(row, spec.motif_type))
        if motif:
            notes.append(f"motif {motif}")
    return " · ".join(notes)


def pairing_density_profile(dbn, nbins):
    """Return (windowed paired fraction, overall paired fraction) for a DBN string."""
    length = len(dbn)
    if length == 0:
        return [], 0.0
    bin_size = max(1, math.ceil(length / nbins))
    density = []
    for start in range(0, length, bin_size):
        segment = dbn[start:start + bin_size]
        paired = sum(1 for c in segment if c in PAIRED_SYMBOLS)
        density.append(round(paired / len(segment), 3))
    overall = round(sum(1 for c in dbn if c in PAIRED_SYMBOLS) / length, 3)
    return density, overall


def gc_fraction(seq):
    """Return GC fraction over ACGT/U, or None for empty/non-nucleotide input."""
    if not seq:
        return None
    seq = seq.upper()
    gc = sum(1 for c in seq if c in "GC")
    total = sum(1 for c in seq if c in "ACGTU")
    return round(gc / total, 3) if total else None


def to_float(value, default):
    """Best-effort float conversion with a fallback default."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def resolve_rna_feature_best(features, criteria, source_priority, min_overlap_positions=1):
    """Tag each discrete RNA feature in-place with best[criterion]=bool, resolved
    separately from protein hits (native greedy one-per-range, per contig)."""
    priority = {s: i for i, s in enumerate(source_priority)}

    def sort_key(criterion):
        if criterion == "evalue":
            return lambda f: (to_float(f["evalue"], math.inf), -(f["score"] or -math.inf))
        if criterion == "longest":
            return lambda f: (-(((f["end"] or 0) - (f["start"] or 0))), -(f["score"] or -math.inf))
        if criterion == "source":
            return lambda f: (priority.get(f["source"], len(priority)), -(f["score"] or -math.inf))
        return lambda f: (-(f["score"] or -math.inf), to_float(f["evalue"], math.inf))

    for criterion in criteria:
        placed: list[tuple[int, int]] = []
        best_ids = set()
        for feature in sorted(features, key=sort_key(criterion)):
            if feature["start"] is None or feature["end"] is None:
                continue
            start, end = min(feature["start"], feature["end"]), max(feature["start"], feature["end"])
            if all(min(end, pe) - max(start, ps) < min_overlap_positions for ps, pe in placed):
                best_ids.add(id(feature))
                placed.append((start, end))
        for feature in features:
            feature.setdefault("best", {})[criterion] = id(feature) in best_ids


def load_rna_features(data, spec=None):
    """Read an annotate-rna table (TSV/CSV/Parquet or DataFrame) as-is."""
    spec = spec or RnaFeatureSpec()
    return data.clone() if isinstance(data, pl.DataFrame) else read_hit_table(data)


def build_rna_by_contig(data, spec=None, nbins=150, criteria=tuple(BEST_CRITERIA),
                        source_priority=None):
    """Group annotate-rna rows by contig into
    {contig: {"features": [...], "structure": {...} | None}}. Discrete features are
    classified (``klass``) and carry their own best[criterion] flags; full-length
    DBN rows become a base-pairing-density profile."""
    spec = spec or RnaFeatureSpec()
    source_priority = list(source_priority or DEFAULT_RNA_SOURCE_PRIORITY)
    df = load_rna_features(data, spec)
    columns = set(df.columns)

    def get(row, key, default=None):
        return row.get(key, default) if key in columns else default

    out: dict[str, dict] = {}
    for row in df.iter_rows(named=True):
        contig = str(row[spec.seq_id])   # sequence_id IS the contig id (no ORF suffix)
        entry = out.setdefault(contig, {"features": [], "structure": None})
        rtype = (get(row, spec.type) or "").strip()
        structure = get(row, spec.structure) or ""
        sequence = get(row, spec.sequence) or ""
        try:
            start = int(float(get(row, spec.start))) if get(row, spec.start) not in (None, "") else None
            end = int(float(get(row, spec.end))) if get(row, spec.end) not in (None, "") else None
        except (TypeError, ValueError):
            start = end = None
        score = get(row, spec.score)
        try:
            score = float(score) if score not in (None, "") else None
        except (TypeError, ValueError):
            score = None

        is_structure = (rtype == spec.structure_type) or (structure and rtype in ("", spec.structure_type))
        if is_structure and structure:
            density, overall = pairing_density_profile(structure, nbins)
            length = len(structure)
            entry["structure"] = {
                "start": start or 1, "end": end or length, "len": length,
                "source": get(row, spec.source) or "", "mfe": score,
                "paired_fraction": overall, "gc": gc_fraction(sequence),
                "nbins": len(density), "density": density,
            }
        else:
            profile = nonempty(get(row, spec.profile)) or ""
            descr = nonempty(get(row, spec.ribozyme_desc)) or ""
            motif = nonempty(get(row, spec.motif_type)) or ""
            klass = classify_rna_feature(
                rtype, profile, descr, motif,
                accession=nonempty(get(row, spec.rfam_id)) or "",
                family_type=nonempty(get(row, spec.rfam_type)) or "",
                rna_class=nonempty(get(row, spec.rna_class)) or "",
            )
            preview = sequence[: spec.max_seq_preview] + ("…" if len(sequence) > spec.max_seq_preview else "")
            entry["features"].append({
                "type": rtype or "other", "klass": klass, "start": start, "end": end,
                "score": None if score is None else round(score, 1),
                "source": get(row, spec.source) or "", "strand": get(row, spec.strand) or "",
                "profile": profile, "evalue": get(row, spec.evalue) or "",
                "note": rna_feature_note(klass, spec, row, get),
                "dbn": structure[:120], "seq": preview,
            })

    for entry in out.values():
        if entry["features"]:
            resolve_rna_feature_best(entry["features"], criteria, source_priority)
    return out


def attach_rna(contigs, rna_by_contig, criteria=tuple(BEST_CRITERIA)):
    """Attach RNA data onto matching contig models and append structure-only
    contigs (no protein hits) so nothing is lost."""
    present = {c["contig"] for c in contigs}
    for contig in contigs:
        if contig["contig"] in rna_by_contig:
            contig["rna"] = rna_by_contig[contig["contig"]]
    for contig_id, rna in rna_by_contig.items():
        if contig_id in present:
            continue
        if not rna.get("structure") and not rna.get("features"):
            continue
        length = (rna["structure"]["len"] if rna.get("structure")
                  else max((f["end"] or 0) for f in rna["features"]) or 1)
        name_match = re.match(r"(.+?)_length_(\d+)", contig_id)
        short = f"{name_match.group(1)} ({int(name_match.group(2))} bp)" if name_match else contig_id
        contigs.append({
            "contig": contig_id, "short": short, "length": length, "orfs": [],
            "n_orfs": 0, "n_hits": 0, "n_best": {c: 0 for c in criteria},
            "n_source": 0, "sources": [], "best_score": 0.0,
            "top_profile": "(RNA only)", "rna": rna, "nucleic": None, "motifs": None,
        })
    return contigs


def attach_filter_warnings(contigs, tables):
    """Add retained filter evidence without resurrecting removed contigs.

    Matching rRNA model/strand intervals share one display feature while the
    original coordinates, scores and sources remain in its evidence list.
    """
    lookup = {c["contig"]: c for c in contigs}
    standalone = not contigs
    for table in tables or []:
        if standalone:
            from rolypoly.utils.bio.translation import translation_records
            output_fasta = Path(str(table).removesuffix(".filter_hits.tsv"))
            kept = {h.split()[0]: len(seq) for h, seq in translation_records(output_fasta)} if output_fasta.exists() else {}
            for row in read_hit_table(table).iter_rows(named=True):
                parent = row["contig_id"]
                if row["action"] != "removed" and parent in kept and parent not in lookup:
                    contig = dict(contig=parent, short=parent, length=kept[parent], orfs=[],
                        n_orfs=0, n_hits=0, n_best={key:0 for key in BEST_CRITERIA},
                        n_source=0, sources=[], best_score=0, top_profile="(QC warning)",
                        rna=None, nucleic=None, motifs=None)
                    contigs.append(contig)
                    lookup[parent] = contig
        for row in read_hit_table(table).iter_rows(named=True):
            if row["action"] == "removed" or row["contig_id"] not in lookup:
                continue
            contig = lookup[row["contig_id"]]
            if contig.get("rna") is None:
                contig["rna"] = {"structure": None, "features": []}
            features = contig["rna"]["features"]
            kind = "rRNA" if row["kind"] == "rRNA" else "Host match"
            matches = [f for f in features if f["klass"] == kind
                       and f["profile"] in (row["profile"], row["accession"])
                       and str(f["strand"]) == row["strand"]
                       and f["start"] <= int(row["start"]) and int(row["end"]) <= f["end"]]
            note = f"filter-contigs: {row['source']}; {row['rule']}; {row['action']}"
            if matches:
                feature = matches[0]
                feature.setdefault("filter_evidence", []).append(row)
                if note not in feature["note"]:
                    feature["note"] += " · " + note
            else:
                features.append(dict(type=kind, klass=kind, start=int(row["start"]), end=int(row["end"]),
                    strand=row["strand"], profile=row["profile"], source=row["source"],
                    score=clean_value(row["score"], "float"), evalue=row["evalue"],
                    note=note+" · "+(row["description"] or ""), dbn="", seq="",
                    filter_evidence=[row], best={key: True for key in BEST_CRITERIA}))
    for contig in contigs:
        rrna = [f for f in (contig.get("rna") or {}).get("features", []) if f["klass"] == "rRNA"]
        marker_hits = [h for o in contig["orfs"] if o.get("evidence_stage") == "marker-search" for h in o["hits"]]
        for feature in rrna:
            if marker_hits:
                overlaps = any(h["nt_from"] <= feature["end"] and feature["start"] <= h["nt_to"] for h in marker_hits)
                message = ("Viral-marker evidence overlaps this rRNA region" if overlaps else
                           "Viral-marker evidence occurs elsewhere on this contig; possible chimera, review required")
                if message not in feature["note"]:
                    feature["note"] += " · " + message
    return contigs


# NUCLEIC search (results_vs_*.tab)
@dataclass
class NucleicSpec:
    """Column mapping for nucleic-search MMseqs2 output."""

    query: str = "qheader"
    target: str = "theader"
    qlen: str = "qlen"
    tlen: str = "tlen"
    qstart: str = "qstart"
    qend: str = "qend"
    tstart: str = "tstart"
    tend: str = "tend"
    alnlen: str = "alnlen"
    pident: str = "pident"
    score: str = "bits"
    evalue: str = "evalue"
    qcov: str = "qcov"
    tcov: str = "tcov"
    strand: str = "strand"


def find_nucleic_tables(output_dir):
    """Return a list of (source_label, path) for nucleic-search result tables
    (``*_vs_*.tab`` / ``results.tab``) found recursively under a directory."""
    output_dir = Path(output_dir)
    found = []
    for path in sorted(output_dir.glob("**/*_vs_*.tab")):
        label = path.stem.split("_vs_")[-1] or "nucleic"
        found.append((label, path))
    if not found:
        for path in sorted(output_dir.glob("**/nucleic_search*/**/*.tab")):
            found.append((path.stem, path))
    return found


def build_nucleic_by_contig(tables, spec=None):
    """Build {contig: [hit, ...]} (+ ``__all__`` flat list) from nucleic-search
    table(s). ``tables`` may be a path/DataFrame or a list of (label, path|df)."""
    spec = spec or NucleicSpec()
    if not isinstance(tables, list):
        tables = [(None, tables)]

    out: dict[str, list] = {}
    flat: list[dict] = []
    for label, data in tables:
        df = data if isinstance(data, pl.DataFrame) else read_hit_table(data)
        cols = set(df.columns)

        def g(row, key, default=None):
            return row.get(key, default) if key in cols else default

        for row in df.iter_rows(named=True):
            contig = str(g(row, spec.query, ""))
            if not contig:
                continue
            hit = {
                "source": label or (g(row, "source") or "nucleic"),
                "target": g(row, spec.target, ""),
                "qstart": int(to_float(g(row, spec.qstart), 0)),
                "qend": int(to_float(g(row, spec.qend), 0)),
                "tstart": int(to_float(g(row, spec.tstart), 0)),
                "tend": int(to_float(g(row, spec.tend), 0)),
                "qlen": int(to_float(g(row, spec.qlen), 0)),
                "tlen": int(to_float(g(row, spec.tlen), 0)),
                "pident": round(to_float(g(row, spec.pident), 0.0), 1),
                "score": round(to_float(g(row, spec.score), 0.0), 1),
                "evalue": g(row, spec.evalue, ""),
                "qcov": round(to_float(g(row, spec.qcov), 0.0), 3),
                "tcov": round(to_float(g(row, spec.tcov), 0.0), 3),
                "strand": g(row, spec.strand, ""),
                "contig": contig,
            }
            out.setdefault(contig, []).append(hit)
            flat.append(hit)
    for contig in out:
        out[contig].sort(key=lambda h: -(h["score"] or 0))
    out["__all__"] = sorted(flat, key=lambda h: -(h["score"] or 0))
    logger.info("genome_maps: loaded %d nucleic hits across %d contigs",
                len(flat), len([k for k in out if k != "__all__"]))
    return out


def attach_nucleic(contigs, nucleic_by_contig):
    """Attach nucleic hit lists onto matching contig models by contig id."""
    for contig in contigs:
        hits = nucleic_by_contig.get(contig["contig"])
        if hits:
            contig["nucleic"] = hits
    return contigs


# RdRp motifs (rdrp-motif-search output)
@dataclass
class MotifSpec:
    """Column mapping for a rdrp-motif-search results table."""

    seq_id: str = "sequence_id"
    seq_length: str = "sequence_length"
    conformation: str = "motif_conformation"
    total: str = "total_motifs"
    details: str = "motif_details"


def parse_frame_header(seq_id):
    """Split a rdrp-motif ``sequence_id`` like ``CID_001_frame=2`` into
    (contig_id, frame). Frame is +1..+3 (forward) or -1..-3 (reverse); returns
    (contig, 1) when no frame tag is present."""
    text = str(seq_id).strip()
    frame = 1
    match = re.search(r"_frame=(-?\d+)\s*$", text)
    if match:
        frame = int(match.group(1))
        text = text[: match.start()]
    return text, frame


def find_motif_tables(output_dir):
    """Return rdrp-motif-search result tables (``*rdrp_motif*results.tsv``) found
    recursively under a directory."""
    output_dir = Path(output_dir)
    return sorted(output_dir.glob("**/*rdrp_motif*results.tsv"))


def build_motifs_by_contig(tables, spec=None):
    """Parse rdrp-motif-search table(s) into {contig: {"conformation", "motifs"}}.

    Each motif carries its letter (A/B/C/D), amino-acid span within the frame, the
    frame, and profile / score / evalue / alignment. Nucleotide coordinates are
    left to :func:`attach_motifs`, which knows each contig's length.
    """
    spec = spec or MotifSpec()
    if not isinstance(tables, list):
        tables = [tables]

    out: dict[str, dict] = {}
    for data in tables:
        df = data if isinstance(data, pl.DataFrame) else read_hit_table(data)
        cols = set(df.columns)
        if spec.seq_id not in cols or (
            spec.details not in cols and "motif_a_start" not in cols
        ):
            continue
        for row in df.iter_rows(named=True):
            contig, frame = parse_frame_header(row[spec.seq_id])
            raw = row.get(spec.details) or ""
            if spec.details not in cols:
                details = {}
                for letter in "ABCD":
                    prefix = f"motif_{letter.lower()}_"
                    if row.get(prefix + "start") is not None:
                        details[letter] = [{
                            field: row.get(prefix + field)
                            for field in ("start", "end", "score", "evalue", "profile",
                                          "alignment", "feature_from", "feature_to",
                                          "projected_positions", "projected_residues",
                                          "projection_status")
                        }]
            else:
                try:
                    details = json.loads(raw) if raw else {}
                except (TypeError, ValueError):
                    text = str(raw).strip()
                    if text.startswith('"') and text.endswith('"'):
                        text = text[1:-1]
                    text = text.replace('""', '"')
                    try:
                        details = json.loads(text)
                    except (TypeError, ValueError):
                        logger.warning("Cannot parse motif details for %s", row[spec.seq_id])
                        continue
            motifs = []
            for letter, hits in details.items():
                for hit in hits if isinstance(hits, list) else [hits]:
                    motifs.append({
                        "letter": letter,
                        "aa_from": int(to_float(hit.get("start"), 0)),
                        "aa_to": int(to_float(hit.get("end"), 0)),
                        "frame": frame,
                        "source": "short motif",
                        "score": round(to_float(hit.get("score"), 0.0), 1),
                        "evalue": hit.get("evalue", ""),
                        "profile": hit.get("profile", ""),
                        "alignment": hit.get("alignment", ""),
                        "feature_from": hit.get("feature_from"),
                        "feature_to": hit.get("feature_to"),
                        "projected_positions": hit.get("projected_positions"),
                        "projected_residues": hit.get("projected_residues"),
                        "projection_status": hit.get("projection_status", "unavailable"),
                    })
            if not motifs:
                continue
            entry = out.setdefault(contig, {"conformation": "", "motifs": []})
            # Prefer the richest conformation string seen for a contig.
            conf = row.get(spec.conformation) or ""
            if len(str(conf)) > len(entry["conformation"]):
                entry["conformation"] = str(conf)
            entry["motifs"].extend(motifs)
    return out


def attach_motifs(contigs, motifs_by_contig):
    """Attach RdRp motifs to contig models, converting each motif's amino-acid
    span within its reading frame to nucleotide coordinates on the contig.

    Frame f>0 reads the forward strand at offset ``f-1``; f<0 reads the reverse
    strand at offset ``|f|-1``. Coordinates are clamped to the contig length.
    """
    for contig in contigs:
        entry = motifs_by_contig.get(contig["contig"])
        if not entry:
            continue
        length = contig.get("length") or 0
        placed = []
        for motif in entry["motifs"]:
            frame = motif["frame"]
            offset = abs(frame) - 1
            aa_from, aa_to = motif["aa_from"], motif["aa_to"]
            if frame >= 0:
                nt_from = offset + (aa_from - 1) * 3 + 1
                nt_to = offset + aa_to * 3
            else:
                nt_to = length - offset - (aa_from - 1) * 3
                nt_from = length - offset - aa_to * 3 + 1
            context_nt_from, context_nt_to = nt_from, nt_to
            if motif.get("feature_from") is not None and motif.get("feature_to") is not None:
                feature_from, feature_to = int(motif["feature_from"]), int(motif["feature_to"])
                if frame >= 0:
                    nt_from = offset + (feature_from - 1) * 3 + 1
                    nt_to = offset + feature_to * 3
                else:
                    nt_to = length - offset - (feature_from - 1) * 3
                    nt_from = length - offset - feature_to * 3 + 1
            nt_from = max(1, min(nt_from, length or nt_from))
            nt_to = max(1, min(nt_to, length or nt_to))
            has_core = motif.get("feature_from") is not None and motif.get("feature_to") is not None
            span_seq = re.sub(r"[-.\s]", "", str(motif.get("alignment") or ""))
            core_text = str(motif.get("projected_residues") or "").split(";")[0].upper()
            core_at = span_seq.upper().find(core_text) if core_text and has_core else -1
            placed.append({**motif,
                           "frame": frame,
                           "span_nt_from": int(min(context_nt_from, context_nt_to)),
                           "span_nt_to": int(max(context_nt_from, context_nt_to)),
                           "core_nt_ranges": [[int(min(nt_from, nt_to)), int(max(nt_from, nt_to))]] if has_core else [],
                           "span_seq": span_seq,
                           "core_idx": [[core_at, core_at + len(core_text)]] if core_at >= 0 else [],
                           "support_count": 1,
                           "aa_from": int(motif["feature_from"]) if motif.get("feature_from") is not None else aa_from,
                           "aa_to": int(motif["feature_to"]) if motif.get("feature_to") is not None else aa_to,
                           "context_aa_from": aa_from, "context_aa_to": aa_to,
                           "context_nt_from": context_nt_from,
                           "context_nt_to": context_nt_to,
                           "nt_from": int(min(nt_from, nt_to)),
                           "nt_to": int(max(nt_from, nt_to))})
        placed.sort(key=lambda m: m["nt_from"])
        contig["motifs"] = {"conformation": entry["conformation"], "motifs": placed}
    return contigs


def attach_projected_marker_motifs(contigs, marker_tables):
    """Attach projected marker features using their original translated query."""
    from rolypoly.utils.bio.motif_features import select_motif_projections
    from rolypoly.utils.bio.interval_ops import amino_to_nucleotide, nucleotide_frame

    by_contig = {contig["contig"]: contig for contig in contigs}
    for marker_path in marker_tables or []:
        marker_path = Path(marker_path)
        feature_path = marker_path.parent / "marker_evidence.tsv"
        if not feature_path.exists():
            continue
        features = read_hit_table(feature_path)
        placed_columns = {
            "source_seq_id", "translation_nt_start", "translation_nt_end",
            "strand", "nt_start", "nt_end",
        }
        if placed_columns.issubset(features.columns):
            # Evidence carries its own coordinates: use every qualifying hit.
            rows = select_motif_projections(features).iter_rows(named=True)
        else:
            markers = read_hit_table(marker_path)
            required_marker = {
                "marker_path_id", "source_seq_id", "translation_nt_start",
                "translation_nt_end", "strand", "nt_start", "nt_end",
            }
            required_feature = {
                "marker_path_id", "canonical_term_id", "projected_query_positions_1based",
                "projected_query_residues", "projection_status",
            }
            if not required_marker.issubset(markers.columns) or not required_feature.issubset(features.columns):
                logger.warning("Cannot place projected marker features from %s: missing coordinate columns", feature_path)
                continue
            markers = markers.with_columns(pl.col("marker_path_id").cast(pl.String))
            features = features.with_columns(pl.col("marker_path_id").cast(pl.String))
            if markers["marker_path_id"].n_unique() != markers.height:
                raise ValueError(f"Duplicate marker_path_id in {marker_path}")
            rows = features.join(markers, on="marker_path_id", how="inner", suffix="_marker").iter_rows(named=True)
        for row in rows:
            if "marker_path_id_marker" in row or "q1_marker" in row:
                for identity in ("query_full_name", "hmm_full_name", "database_id"):
                    left, right = row.get(identity), row.get(f"{identity}_marker")
                    if left is not None and right is not None and str(left).strip().lower() != str(right).strip().lower():
                        raise ValueError(
                            f"Marker feature {row['marker_path_id']} disagrees with {identity} in {marker_path}"
                        )
                changed_span = any(
                    row.get(key) not in (None, "") and row.get(f"{key}_marker") not in (None, "")
                    and int(float(row[key])) != int(float(row[f"{key}_marker"]))
                    for key in ("q1", "q2", "hmm_from", "hmm_to")
                )
                if changed_span:
                    logger.warning(
                        "Skipping marker feature %s: retained hit coordinates differ from the projected alignment",
                        row["marker_path_id"],
                    )
                    continue
            term = str(row.get("canonical_term_id") or "")
            match = re.fullmatch(r"modern_structural:([A-G])", term)
            positions = str(row.get("projected_query_positions_1based") or "")
            if not match or not positions or row.get("projection_status") not in {"complete", "partial"}:
                continue
            parent = row.get("source_seq_id")
            contig = by_contig.get(parent)
            if contig is None:
                continue
            try:
                query_positions = [int(value) for value in positions.split(";")]
                aa_from = int(row.get("feature_query_start_1based") or min(query_positions))
                aa_to = int(row.get("feature_query_end_1based") or max(query_positions))
                aa_from, aa_to = min(aa_from, min(query_positions)), max(aa_to, max(query_positions))
                nt_from, nt_to = amino_to_nucleotide(
                    aa_from, aa_to, row["translation_nt_start"],
                    row["translation_nt_end"], row["strand"],
                )
                core_nt_from, core_nt_to = amino_to_nucleotide(
                    min(query_positions), max(query_positions), row["translation_nt_start"],
                    row["translation_nt_end"], row["strand"],
                )
            except (TypeError, ValueError, KeyError) as exc:
                logger.warning("Cannot place marker feature %s: %s", row.get("marker_path_id"), exc)
                continue
            kept_positions = sorted(query_positions)
            core_ranges, run_start = [], kept_positions[0]
            for previous, current in zip(kept_positions, kept_positions[1:] + [None]):
                if current is None or current != previous + 1:
                    core_ranges.append((run_start, previous))
                    run_start = current
            core_nt_ranges = [
                amino_to_nucleotide(a, b, row["translation_nt_start"], row["translation_nt_end"], row["strand"])
                for a, b in core_ranges
            ]
            motif = {
                "letter": match.group(1), "source": "marker projection",
                "frame": nucleotide_frame(nt_from, nt_to, row["strand"], contig.get("length") or 0),
                "strand": int(row["strand"]),
                "aa_from": aa_from, "aa_to": aa_to, "nt_from": nt_from, "nt_to": nt_to,
                "core_nt_from": core_nt_from, "core_nt_to": core_nt_to,
                "core_nt_ranges": [list(r) for r in core_nt_ranges],
                "span_nt_from": nt_from, "span_nt_to": nt_to,
                "span_seq": row.get("span_residues") or "",
                "span_aa_from": int(row.get("span_query_start") or aa_from),
                "core_idx": [[a - aa_from, b - aa_from + 1] for a, b in core_ranges],
                "support_count": int(row.get("support_count") or 1),
                "context_nt_from": int(row["nt_start"]), "context_nt_to": int(row["nt_end"]),
                "context_aa_from": row.get("q1_marker", row.get("q1")),
                "context_aa_to": row.get("q2_marker", row.get("q2")),
                "score": to_float(row.get("full_hmm_score"), None),
                "evalue": to_float(row.get("full_hmm_evalue"), None),
                "profile": row.get("hmm_full_name"), "database": row.get("database_id"),
                "alignment": row.get("aligned_region_marker") or row.get("aligned_region") or "",
                "projected_positions": positions,
                "projected_residues": row.get("projected_query_residues") or "",
                "profile_states": row.get("profile_states_1based"),
                "unresolved_positions": row.get("unresolved_query_positions_1based"),
                "deleted_states": row.get("deleted_profile_states_1based"),
                "out_of_span_states": row.get("out_of_span_profile_states_1based"),
                "insertion_positions": row.get("insertion_query_positions_1based"),
                "projection_status": row.get("projection_status"),
                "projection_reason": row.get("projection_reason"),
                "feature_id": row.get("feature_id"),
                "source_label": row.get("raw_source_label"),
                "query_id": row.get("query_full_name"),
                "supporting_profiles": row.get("supporting_profiles"),
            }
            entry = contig.setdefault("motifs", None)
            if entry is None:
                entry = contig["motifs"] = {"conformation": "", "motifs": []}
            entry["motifs"].append(motif)
    for contig in contigs:
        entry = contig.get("motifs")
        if entry:
            entry["motifs"].sort(key=lambda m: (m.get("source") != "marker projection", m["nt_from"]))
            entry["conformation"] = ",".join(sorted({m["letter"] for m in entry["motifs"]}))
    return contigs


# RUN STATS (filter-reads + assembly)
def compute_n50(lengths):
    """Return the N50 of a list of contig lengths (0 if empty)."""
    lengths = sorted((int(x) for x in lengths if x), reverse=True)
    if not lengths:
        return 0
    half = sum(lengths) / 2
    cumulative = 0
    for length in lengths:
        cumulative += length
        if cumulative >= half:
            return length
    return lengths[-1]


def summarize_lengths(lengths: list[int]) -> dict[str, int | float | None]:
    """Return a small stats dict (n_contigs, total_bp, max, min, mean, n50) for a
    list of contig lengths. Empty populations have undefined length metrics."""
    lengths = [int(x) for x in lengths if x]
    if not lengths:
        return {"n_contigs": 0, "total_bp": 0, "max": None, "min": None,
                "mean": None, "n50": None}
    return {
        "n_contigs": len(lengths),
        "total_bp": sum(lengths),
        "max": max(lengths),
        "min": min(lengths),
        "mean": round(sum(lengths) / len(lengths), 1),
        "n50": compute_n50(lengths),
    }


def fasta_lengths(path):
    """Stream a FASTA and return sequence lengths without loading all records."""
    lengths = []
    try:
        if Path(path).stat().st_size == 0:
            return lengths
        for record in parse_fastx_file(path):
            lengths.append(len(record.seq))
    except Exception as exc:
        logger.warning("genome_maps: could not read FASTA lengths from %s (%s)", path, exc)
        return None
    return lengths


def parse_rrna_reference(name):
    """Parse a RolyPoly rRNA reference id into structured fields.

    RolyPoly's rRNA decontamination DB (a SILVA + NCBI merge) uses ``@``-delimited
    ids: ``<taxid>@<source>@<rrna_type>@<hash>`` (e.g.
    ``152268@NCBI@LSU_prokaryote_rRNA@a6685...``). Returns a dict with:
    taxid (int|None), source, rrna_type (raw token), subunit (SSU/LSU/5S/other) and
    domain (prokaryotic/eukaryotic/unknown), inferred from the token.
    """
    parts = str(name).split("@")
    taxid = None
    if parts and parts[0].isdigit():
        taxid = int(parts[0])
    source = parts[1] if len(parts) > 1 else ""
    rrna_type = parts[2] if len(parts) > 2 else (parts[0] if not taxid else "")
    token = rrna_type.lower()

    if any(k in token for k in ("ssu", "16s", "18s")):
        subunit = "SSU"
    elif any(k in token for k in ("lsu", "23s", "25s", "28s")):
        subunit = "LSU"
    elif "5.8s" in token or re.search(r"\b5s\b", token):
        subunit = "5S"
    else:
        subunit = "other"

    if any(k in token for k in ("prokaryot", "bacteria", "archaea",
                                "16s_ribosomal", "23s")):
        domain = "prokaryotic"
    elif any(k in token for k in ("eukaryot", "eukarya", "fungal",
                                  "18s", "28s", "5.8s")):
        domain = "eukaryotic"
    else:
        domain = "unknown"
    return {"taxid": taxid, "source": source, "rrna_type": rrna_type,
            "subunit": subunit, "domain": domain}


def enrich_rrna_with_mapping(rows, mapping_path):
    """Optionally join rRNA rows (each with a ``taxid``) against RolyPoly's
    ``rrna_to_genome_mapping.parquet`` to add reference organism info. No-op if the
    file is missing/unreadable. Adds keys: query_name, query_rank, relationship,
    assembly_level, genome_size."""
    if not mapping_path or not Path(mapping_path).exists():
        return rows
    try:
        mapping = pl.read_parquet(mapping_path)
    except Exception as exc:
        logger.info("genome_maps: could not read rRNA mapping (%s)", exc)
        return rows
    taxids = [r["taxid"] for r in rows if r.get("taxid") is not None]
    if not taxids:
        return rows
    sub = mapping.filter(pl.col("query_tax_id").is_in(taxids))
    by_taxid = {row["query_tax_id"]: row for row in sub.iter_rows(named=True)}
    for r in rows:
        m = by_taxid.get(r.get("taxid"))
        if m:
            r["query_name"] = m.get("query_name")
            r["query_rank"] = m.get("query_rank")
            r["relationship"] = m.get("relationship")
            r["assembly_level"] = m.get("assembly_level")
            r["genome_size"] = m.get("genome_size")
    return rows


def load_run_stats(
    output_dir: str | Path, rrna_mapping_path: str | Path | None = None,
) -> dict | None:
    """Collect optional reads-filtering and assembly statistics from a roll/annotate
    output directory. Returns a dict with keys ``reads``, ``rrna_top``,
    ``rrna_domain`` (total euk/prok/unknown %), ``assembly``, ``assembly_sources``,
    ``files`` (any may be empty), or None if nothing is found. Assembly sources
    are independent populations, sorted by descending contig count, then source.
    Missing stages are omitted; unreadable artifacts are marked unavailable.

    ``rrna_mapping_path`` (or the env var ``ROLYPOLY_DATA`` ->
    ``contam/rrna/rrna_to_genome_mapping.parquet``) optionally enriches the top
    rRNA matches with reference organism names.

    Assembly-map lengths must all be positive integers. Invalid maps are warned
    about and omitted from aggregate statistics; a readable final FASTA remains
    authoritative even when the map is invalid.

    Falco's single- and multiple-input filenames are supported. Malformed BBDuk
    or Falco statistics are warned about and omitted without losing other files.
    Invalid rRNA percentages omit that file's rRNA breakdown, retaining its read
    counts. Tracker CSV quoting is respected; invalid trackers warn and allow
    another tracker to be tried without publishing partial rows.
    """
    output_dir = Path(output_dir)
    stats: dict = {"reads": [], "rrna_top": [], "rrna_domain": {},
                   "assembly": {}, "assembly_sources": [], "files": [], "falco": [], "merge": {},
                   "adapters": []}

    if rrna_mapping_path is None:
        data_dir = os.environ.get("ROLYPOLY_DATA", "")
        if data_dir:
            candidate = Path(data_dir) / "contam/rrna/rrna_to_genome_mapping.parquet"
            if candidate.exists():
                rrna_mapping_path = str(candidate)

    # --- reads: bbduk stats_*.txt (dedup overlapping globs by resolved path) ---
    seen_stats = set()
    for path in sorted(set(output_dir.glob("**/stats_*.txt")), key=str):
        resolved = Path(path).resolve()
        if resolved in seen_stats:
            continue
        seen_stats.add(resolved)
        total = matched = None
        pct = ""
        rows = []
        try:
            for line in Path(path).read_text().splitlines():
                if line.partition("\t")[0] == "#Total":
                    total = int(line.partition("\t")[2])
                elif line.partition("\t")[0] == "#Matched":
                    cells = line.split("\t")
                    matched = int(cells[1] if len(cells) > 1 else "")
                    pct = cells[2].strip() if len(cells) > 2 else ""
                elif line and not line.startswith("#"):
                    cells = line.split("\t")
                    rows.append((cells[0], cells[1] if len(cells) > 1 else "",
                                 cells[2].strip() if len(cells) > 2 else ""))
            if total is None or matched is None or not 0 <= matched <= total:
                raise ValueError("expected #Total and #Matched with 0 <= matched <= total")
        except (OSError, ValueError) as exc:
            logger.warning("genome_maps: could not read BBDuk statistics from %s (%s)", path, exc)
            continue
        step = Path(path).name.replace("stats_", "", 1)[:-4]
        # bbduk #Matched = reads matching the reference; for decontamination /
        # host / adapter filtering that is the *removed* count, so the reads kept
        # after the step is total - matched. Surface both for a clear progression.
        kept = (total - matched) if (total is not None and matched is not None) else None
        kept_pct = (round(100.0 * kept / total, 3) if kept is not None and total else None)
        stats["reads"].append({"step": step, "total": total, "matched": matched,
                               "pct": pct, "kept": kept, "kept_pct": kept_pct})
        # rRNA decontamination stats -> structured top table + domain totals.
        if "rrna" in Path(path).name.lower() and rows:
            try:
                percentages = [float(pct_str.removesuffix("%")) for _, _, pct_str in rows]
                if any(not 0 <= value <= 100 for value in percentages):
                    raise ValueError("rRNA percentages must be between 0 and 100")
            except ValueError as exc:
                logger.warning(
                    "genome_maps: could not read rRNA percentages from %s (%s)", path, exc
                )
                continue
            top = []
            euk = prok = unk = 0.0
            for (name, reads, pct_str), pct_val in zip(rows, percentages):
                info = parse_rrna_reference(name)
                if info["domain"] == "eukaryotic":
                    euk += pct_val
                elif info["domain"] == "prokaryotic":
                    prok += pct_val
                else:
                    unk += pct_val
                if len(top) < 12:
                    top.append({"taxid": info["taxid"], "source": info["source"],
                                "subunit": info["subunit"], "domain": info["domain"],
                                "rrna_type": info["rrna_type"],
                                "reads": reads, "pct": pct_str})
            stats["rrna_top"] = enrich_rrna_with_mapping(top, rrna_mapping_path)
            stats["rrna_domain"] = {"eukaryotic": round(euk, 3),
                                    "prokaryotic": round(prok, 3),
                                    "unknown": round(unk, 3)}

    # --- files: output_tracker.csv ---
    for path in sorted(output_dir.glob("**/output_tracker.csv")):
        try:
            # OutputTracker.to_csv uses standard CSV quoting, including commas
            # and newlines in filenames/commands. The hit-table reader does not.
            tracker = pl.read_csv(path, infer_schema_length=0).select(
                "command_name", "file_type", pl.col("file_size").cast(pl.Int64), "is_merged"
            )
            sizes = tracker.get_column("file_size")
            if sizes.null_count() or (sizes < 0).any():
                raise ValueError("file sizes must be non-null non-negative integers")
            files = []
            for row in tracker.iter_rows(named=True):
                files.append({
                    "step": row.get("command_name", ""),
                    "type": row.get("file_type", ""),
                    "size": row["file_size"],
                    "merged": str(row.get("is_merged", "")).lower() in ("true", "1"),
                })
        except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
            logger.warning("genome_maps: could not read output tracker from %s (%s)", path, exc)
            continue
        stats["files"] = files
        break

    fasta_specs = (
        ("all_contigs.fasta", "Combined raw assembly"),
        ("all_contigs_renamed.fasta", "Combined raw assembly (renamed IDs)"),
        ("dereplicated_contigs.fasta", "Dereplicated assembly"),
        ("final_assembly.fasta", "Assembly command endpoint / supplied assembly"),
        ("filtered_assembly.fasta", "Contig-filter output"),
        ("clustered_assembly.fasta", "Clustering output"),
        ("length_filtered.fasta", "Length-filtered assembly"),
        ("all_matched_contigs.fasta", "Workflow-selected viral candidates (not confirmed)"),
        ("marker_search_matched_input_seqs.fna", "Marker-matched nucleotide inputs"),
        ("megahit_custom_out/final.contigs.fa", "Assembler: megahit (raw)"),
        ("spades_*_output/scaffolds.fasta", "Assembler: SPAdes scaffolds (raw)"),
        ("spades_*_output/transcripts.fasta", "Assembler: SPAdes transcripts (raw)"),
        ("penguin_Fguided_1_nuclassemble_c0.fasta", "Assembler: penguin (raw)"),
    )
    fasta_rows = {}
    lengths_by_path = {}
    for pattern, name in fasta_specs:
        for path in sorted(output_dir.glob(f"**/{pattern}")):
            if path in fasta_rows or not (path.is_file() or path.is_symlink()):
                continue
            resolved = path.resolve()
            if resolved not in lengths_by_path:
                lengths_by_path[resolved] = fasta_lengths(path)
            lengths = lengths_by_path[resolved]
            row = {"name": name, "source": path.relative_to(output_dir).as_posix(),
                   "state": "available" if lengths is not None else "unavailable"}
            if lengths is not None:
                row.update(summarize_lengths(lengths))
            else:
                row["note"] = "Unavailable: source could not be read; see report-generation log."
            if path.parent.name.startswith("spades_"):
                row["name"] = f"Assembler: {path.parent.name} (raw {path.stem})"
            if path.is_symlink():
                row["note"] = (
                    row.get("note", "") + " Alias of "
                    + os.path.relpath(path.resolve(), output_dir)
                    + "; this artifact does not establish that the stage changed the population."
                ).strip()
            fasta_rows[path] = row
            stats["assembly_sources"].append(row)

    # ID maps retain raw lengths even after assembler FASTAs have been pruned.
    # Keep the legacy endpoint summary for callers, but the UI uses all sources.
    for path in sorted(output_dir.glob("**/contigs_id_map.tsv")):
        assembly_dir = path.parent
        assembly = {}
        raw_lengths = None
        # Validate once before using the map for totals or assembler breakdowns.
        # Dropping malformed lengths would make partial totals look complete.
        try:
            amap = read_hit_table(path)
            length_column = amap.get_column("length").cast(pl.Int64)
            if length_column.null_count() or (length_column <= 0).any():
                raise ValueError("contig lengths must be non-null positive integers")
        except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
            logger.warning(
                "genome_maps: could not read assembly lengths from %s (%s)", path, exc
            )
            stats["assembly_sources"].append({
                "name": "Raw assembly lengths (ID map)",
                "source": path.relative_to(output_dir).as_posix(),
                "state": "unavailable",
                "note": "Unavailable: invalid or unreadable ID-map lengths; see report-generation log.",
            })
        else:
            raw_lengths = length_column.to_list()
            if "assembler" in amap.columns and set(amap["assembler"].to_list()) == {"input"}:
                if "new_id" in amap.columns:
                    if amap.height and amap.group_by("new_id").agg(pl.col("length").n_unique())["length"].max() > 1:
                        logger.warning("genome_maps: conflicting input lengths in %s; omitting map statistics", path)
                        continue
                    amap = amap.unique("new_id", maintain_order=True)
                    raw_lengths = amap["length"].cast(pl.Int64).to_list()
            source = path.relative_to(output_dir).as_posix()
            if not any(
                (assembly_dir / name) in fasta_rows
                and fasta_rows[assembly_dir / name]["state"] == "available"
                for name in ("all_contigs.fasta", "all_contigs_renamed.fasta")
            ):
                supplied = "assembler" in amap.columns and set(amap["assembler"].to_list()) == {"input"}
                stats["assembly_sources"].append(dict(
                    name="User-supplied assembly (ID map)" if supplied else "Combined raw assembly (ID map)",
                    source=source, state="available", **summarize_lengths(raw_lengths),
                ))
            # Per-assembler stats describe raw, pre-dereplication contigs.
            if "assembler" in amap.columns:
                assemblers = amap["assembler"].to_list()
                per = {}
                for asm, length in zip(assemblers, raw_lengths):
                    per.setdefault(asm or "unknown", []).append(length)
                for asm, vals in sorted(per.items()):
                    if asm == "input":
                        continue
                    raw_fasta = (
                        assembly_dir / "megahit_custom_out/final.contigs.fa" if asm == "megahit"
                        else assembly_dir / "penguin_Fguided_1_nuclassemble_c0.fasta" if asm == "penguin"
                        else None
                    )
                    spades_present = asm.startswith("spades") and any(
                        p.parent.parent == assembly_dir
                        and p.parent.name.startswith("spades_")
                        and (p.parent.name == "spades_rnaviral_output") == (asm == "spades_rnaviral")
                        and fasta_rows[p]["state"] == "available"
                        for p in fasta_rows
                    )
                    if spades_present or (
                        raw_fasta in fasta_rows and fasta_rows[raw_fasta]["state"] == "available"
                    ):
                        continue
                    stats["assembly_sources"].append(dict(
                        name=f"Assembler: {asm} (raw, ID map)", source=source,
                        state="available", **summarize_lengths(vals),
                    ))
                if len(per) > 1:
                    assembly["assemblers"] = [
                        dict(name=asm, **summarize_lengths(vals))
                        for asm, vals in sorted(per.items())
                    ]
        # Headline = the final assembly endpoint FASTA if we can find one, else the
        # raw id-map totals.
        final_fasta = next(
            (assembly_dir / name for name in (
                "length_filtered.fasta", "clustered_assembly.fasta",
                "final_assembly.fasta", "dereplicated_contigs.fasta")
             if (assembly_dir / name).exists()),
            None,
        )
        if final_fasta is not None:
            final_row = fasta_rows.get(final_fasta)
            if final_row and final_row["state"] == "available":
                assembly.update({key: final_row[key] for key in (
                    "n_contigs", "total_bp", "max", "min", "mean", "n50")})
                assembly["source"] = final_fasta.name
        if "source" not in assembly and raw_lengths is not None:
            # No readable endpoint FASTA found: use only a fully validated map.
            assembly.update(summarize_lengths(raw_lengths))
            assembly["source"] = "contigs_id_map.tsv"
        if "source" in assembly and not stats["assembly"]:
            stats["assembly"] = assembly

    stats["assembly_sources"].sort(key=lambda row: (
        row.get("n_contigs") is None, -row.get("n_contigs", 0),
        row["source"], row["name"],
    ))

    # Falco uses bare FastQC-compatible filenames for one input, and prefixes
    # each filename with <input>_ for multiple inputs in the same output folder.
    falco_data = sorted(
        set(output_dir.glob("**/fastqc_data.txt"))
        | set(output_dir.glob("**/*_fastqc_data.txt")), key=str
    )
    for path in falco_data:
        basic = {}
        try:
            in_basic = complete_basic = False
            for line in Path(path).read_text().splitlines():
                if line.partition("\t")[0] == ">>Basic Statistics":
                    in_basic = True
                    continue
                if in_basic:
                    if line == ">>END_MODULE":
                        complete_basic = True
                        break
                    if line.startswith("#") or not line:
                        continue
                    if "\t" not in line or line.startswith(">>"):
                        raise ValueError("malformed Basic Statistics row")
                    key, _, val = line.partition("\t")
                    basic[key.strip()] = val.strip()
            if not complete_basic or "Total Sequences" not in basic:
                raise ValueError("missing or incomplete Basic Statistics module")
            total_sequences = int(basic["Total Sequences"])
            if total_sequences < 0:
                raise ValueError("Total Sequences must be a non-negative integer")
            gc = float(basic["%GC"]) if "%GC" in basic else None
            if gc is not None and not 0 <= gc <= 100:
                raise ValueError("%GC must be between 0 and 100")
        except (OSError, ValueError) as exc:
            logger.warning("genome_maps: could not read Falco statistics from %s (%s)", path, exc)
            continue
        prefix = path.name.removesuffix("fastqc_data.txt")
        # Matching PASS/WARN/FAIL module flags from the sibling summary.
        modules = {}
        summary = path.with_name(f"{prefix}summary.txt")
        if summary.exists():
            try:
                for line in summary.read_text().splitlines():
                    if not line.strip():
                        continue
                    cells = line.split("\t")
                    if len(cells) < 2 or cells[0] not in {"PASS", "WARN", "FAIL"} or not cells[1].strip():
                        raise ValueError("expected a PASS/WARN/FAIL flag and module name")
                    modules[cells[1]] = cells[0]
                if not modules:
                    raise ValueError("empty module summary")
            except (OSError, ValueError) as exc:
                modules = {}
                logger.warning("genome_maps: could not read Falco summary from %s (%s)", summary, exc)
        # Embed the Falco HTML report itself (if present) so the user can
        # see the full per-module plots inside an iframe, not just a flag summary.
        report_html = ""
        report = path.with_name(f"{prefix}fastqc_report.html")
        if report.exists():
            try:
                report_html = report.read_text()
            except (OSError, UnicodeError) as exc:
                logger.warning("genome_maps: could not read Falco HTML from %s (%s)", report, exc)
        stats["falco"].append({
            "file": basic.get("Filename", Path(path).name),
            "total_sequences": total_sequences,
            "total_bases": basic.get("Total Bases", ""),
            "gc": gc,
            "length": basic.get("Sequence length", ""),
            "flags": modules,
            "report_html": report_html,
        })

    # Discovered adapter sequences from bbmerge (validated file preferred). A
    # single "N" means no adapter was found, so those are skipped.
    adapter_files = sorted(output_dir.glob("**/validated_bbmerge_discovered_*.fa")) or \
        sorted(output_dir.glob("**/bbmerge_discovered_*.fa"))
    for adapter_path in adapter_files[:1]:
        try:
            name = None
            seq_parts = []
            entries = []
            for line in Path(adapter_path).read_text().splitlines():
                if line.startswith(">"):
                    if name is not None:
                        entries.append((name, "".join(seq_parts)))
                    name = line[1:].strip()
                    seq_parts = []
                else:
                    seq_parts.append(line.strip())
            if name is not None:
                entries.append((name, "".join(seq_parts)))
            for entry_name, seq in entries:
                if seq and set(seq.upper()) - {"N"}:  # skip empty / all-N
                    stats["adapters"].append({"name": entry_name, "sequence": seq})
        except Exception:
            pass

    # --- bbmerge % merged: parse "Joined:\t<n>\t<pct>%" from the pipeline log ---
    # bbmerge prints the join rate to the log; it is the most reliable source of a
    # true "% merged" (the output_tracker only records an is_merged flag/size).
    for log_path in sorted(output_dir.glob("**/*_pipeline.log")) + \
            sorted(output_dir.glob("**/*.log")):
        try:
            text = Path(log_path).read_text()
        except Exception:
            continue
        pairs = joined = None
        pct = None
        for line in text.splitlines():
            m = re.match(r"\s*Pairs:\s*\t?\s*([\d,]+)", line)
            if m:
                pairs = int(m.group(1).replace(",", ""))
            m = re.match(r"\s*Joined:\s*\t?\s*([\d,]+)\s*\t?\s*([\d.]+)\s*%", line)
            if m:
                joined = int(m.group(1).replace(",", ""))
                pct = float(m.group(2))
        if joined is not None:
            stats["merge"] = {"pairs": pairs, "joined": joined, "pct": pct}
            break

    if not (stats["reads"] or stats["assembly_sources"] or stats["files"] or stats["falco"]):
        return None
    return stats


# GENERIC EXTRA TABS
def table_to_tab(data, label, tab_id=None, columns=None, max_rows=5000):
    """Turn any tabular data into a generic extra-tab payload for the report.

    This is the extension point for future information layers (e.g. predicted
    taxonomy, host prediction, coverage): pass a path/DataFrame and it becomes a
    sortable/filterable table tab. Returns a dict {id, label, columns, rows}.
    """
    df = data if isinstance(data, pl.DataFrame) else read_hit_table(data)
    if columns:
        columns = [c for c in columns if c in df.columns]
        df = df.select(columns)
    else:
        columns = list(df.columns)
    if df.height > max_rows:
        df = df.head(max_rows)
    rows = [[("" if v is None else str(v)) for v in row] for row in df.iter_rows()]
    tab_id = tab_id or re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or "extra"
    return {"id": tab_id, "label": label, "columns": columns, "rows": rows}


TAXONOMY_REPORT_SUBRANK_COLUMNS = {
    rank
    for subrank in (
        "subrealm",
        "subkingdom",
        "subphylum",
        "subclass",
        "suborder",
        "subfamily",
        "subgenus",
    )
    for rank in (subrank, f"{subrank}_support")
}


def taxonomy_to_tab(data, label="Taxonomy", tab_id="taxonomy", max_rows=5000):
    """Build a taxonomy table tab with a family-composition chart payload."""
    df = data if isinstance(data, pl.DataFrame) else read_hit_table(data)
    report_columns = [
        column
        for column in df.columns
        if column not in TAXONOMY_REPORT_SUBRANK_COLUMNS
    ]
    payload = table_to_tab(
        df.select(report_columns), label, tab_id=tab_id, max_rows=max_rows
    )
    composition_column = next(
        (column for column in ("family", "taxon_name", "realm") if column in df.columns),
        None,
    )
    if composition_column:
        composition = (
            df.with_columns(
                pl.col(composition_column).cast(pl.String).fill_null("Unclassified")
                .replace("", "Unclassified")
            )
            .group_by(composition_column)
            .len(name="count")
            .sort("count", descending=True)
        )
        payload["composition_label"] = composition_column
        payload["composition"] = [
            {"label": str(name), "count": int(count)}
            for name, count in composition.iter_rows()
        ]
    return payload


def load_original_contig_ids(path):
    """Return a ``new_id -> original assembler/input ID`` mapping."""
    mapping = read_hit_table(path)
    if not {"new_id", "old_id"}.issubset(mapping.columns):
        return {}
    original_ids: dict[str, list[str]] = {}
    for new_id, old_id in mapping.select("new_id", "old_id").iter_rows():
        new_key, old_value = str(new_id), str(old_id)
        if old_value not in original_ids.setdefault(new_key, []):
            original_ids[new_key].append(old_value)
    return {
        key: "; ".join(values)
        for key, values in original_ids.items()
        if any(value != key for value in values)
    }


def load_contig_lengths(path):
    """Return authoritative ``new_id -> sequence length`` values from an ID map."""
    mapping = read_hit_table(path)
    if not {"new_id", "length"}.issubset(mapping.columns):
        return {}
    rows = (
        mapping.select(
            pl.col("new_id").cast(pl.String),
            pl.col("length").cast(pl.Int64, strict=False),
        )
        .filter(pl.col("length").is_not_null() & (pl.col("length") > 0))
    )
    lengths: dict[str, int] = {}
    for new_id, length in rows.iter_rows():
        key, value = str(new_id), int(length)
        if key in lengths and lengths[key] != value:
            logger.warning(
                "genome_maps: conflicting lengths for %s in %s (%d and %d); "
                "keeping the first",
                key, path, lengths[key], value,
            )
            continue
        lengths[key] = value
    return lengths


def apply_contig_metadata(contigs, original_ids=None, contig_lengths=None):
    """Attach ID-map provenance and authoritative lengths to contig models."""
    for contig in contigs:
        contig_id = contig["contig"]
        if original_ids:
            contig["raw_id"] = original_ids.get(contig_id)
        if contig_lengths and contig_id in contig_lengths:
            contig["length"] = contig_lengths[contig_id]
    return contigs


def find_report_log(output_dir):
    """Find and read the primary pipeline log for embedding in a report."""
    output_dir = Path(output_dir)
    candidates = [output_dir / "rolypoly_pipeline.log"]
    candidates.extend(sorted(output_dir.glob("*_pipeline.log")))
    candidates.extend(sorted(output_dir.glob("*.log")))
    candidates.extend(sorted(output_dir.glob("**/*.log")))
    for path in candidates:
        if path.is_file():
            try:
                return path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
    return None


def build_report_file_catalog(
    output_dir,
    report_output,
    *,
    marker_table=None,
    rna_table=None,
    nucleic_tables=None,
    motif_tables=None,
    taxonomy_path=None,
):
    """Build relative links to original tables and external FASTA files.

    Sequences remain outside the HTML. Browsers can download these files
    directly, or load a FASTA on demand for individual sequence display/export.
    """
    output_dir, report_output = Path(output_dir), Path(report_output)
    report_parent = report_output.parent.resolve()

    def entry(path, label, kind):
        if path is None or not Path(path).is_file():
            return None
        relative = os.path.relpath(Path(path).resolve(), report_parent)
        return {"label": label, "kind": kind, "path": Path(relative).as_posix()}

    tables = []
    table_specs = [
        (marker_table, "Original protein-hit table", "protein"),
        (rna_table, "Original RNA table", "rna"),
        (taxonomy_path, "Original taxonomy table", "taxonomy"),
    ]
    for nucleic_table in nucleic_tables or []:
        if isinstance(nucleic_table, tuple):
            source_label, path = nucleic_table
        else:
            path = nucleic_table
            source_label = Path(path).stem
        table_specs.append(
            (path, f"Original nucleic-hit table — {source_label}", "nucleic")
        )
    table_specs.extend(
        (path, f"Original RdRp-motif table — {Path(path).stem}", "motif")
        for path in (motif_tables or [])
    )
    if marker_table is not None:
        table_specs.append((Path(marker_table).parent / "translation_metadata.parquet", "Translation ID mapping", "protein"))
    seen = set()
    for path, label, kind in table_specs:
        item = entry(path, label, kind)
        if item and item["path"] not in seen:
            seen.add(item["path"])
            tables.append(item)

    fasta_candidates = [
        ("all_matched_contigs.fasta", "Matched contigs", "contigs"),
        ("predicted_orfs.faa", "Translated proteins", "orfs"),
        ("marker_search_matched_regions.faa", "Marker-matched amino-acid regions", "regions"),
        ("marker_search_matched_input_seqs.fna", "Marker-matched nucleotide inputs", "contigs"),
        ("marker_search_matched_input_seqs.faa", "Marker-matched protein inputs", "orfs"),
    ]
    fastas = []
    seen.clear()
    for filename, label, kind in fasta_candidates:
        for path in sorted(output_dir.glob(f"**/{filename}")):
            file_label = "Original tool proteins" if "tool_outputs" in path.parts else label
            item = entry(path, file_label, kind)
            if item and item["path"] not in seen:
                seen.add(item["path"])
                fastas.append(item)
    if not any(item["kind"] == "contigs" for item in fastas):
        for filename in ("length_filtered.fasta", "clustered_assembly.fasta", "final_assembly.fasta"):
            path = next(iter(sorted(output_dir.glob(f"**/{filename}"))), None)
            item = entry(path, f"Contigs — {filename}", "contigs")
            if item:
                fastas.append(item)
                break
    return {"tables": tables, "fastas": fastas}


# RENDER
def render_html(contigs, palette=None, title="RolyPoly — Genome / marker maps",
                subtitle=None, criteria=tuple(BEST_CRITERIA),
                initial_mode="all", initial_criterion=None, initial_tab="table",
                nucleic=None, run_stats=None, extra_tabs=None,
                command_line=None, log_text=None, source_files=None, predicted_orf_counts=None):
    """Return a full, standalone HTML document string for the given contig models
    and optional nucleic-hits / run-stats / extra-tab payloads."""
    for contig in contigs:
        contig["predicted_orf_count"] = (predicted_orf_counts or {}).get(contig["contig"])
    all_sources = sorted({s for c in contigs for s in c.get("sources", [])})
    palette = dict(palette) if palette else build_palette(all_sources)
    for source in all_sources:
        palette.setdefault(source, build_palette([source])[source])

    n_hits = sum(c["n_hits"] for c in contigs)
    n_orfs = sum(c["n_orfs"] for c in contigs)
    n_rna = sum(1 for c in contigs if c.get("rna"))
    n_motif = sum(1 for c in contigs if c.get("motifs"))
    nucleic_flat = (nucleic or {}).get("__all__", []) if nucleic else []
    if subtitle is None:
        bits = [f"{n_hits:,} protein hits", f"{n_orfs} translated queries", f"{len(contigs)} contigs",
                f"{len(all_sources)} source(s)"]
        if n_rna:
            bits.append(f"RNA on {n_rna}")
        if n_motif:
            bits.append(f"RdRp motifs on {n_motif}")
        if nucleic_flat:
            bits.append(f"{len(nucleic_flat)} nucleic hits")
        subtitle = " · ".join(bits)

    payload = {
        "contigs": contigs, "colors": palette, "rna_colors": RNA_TYPE_COLORS,
        "nucleic_colors": NUCLEIC_COLORS, "motif_colors": MOTIF_COLORS,
        "criteria": {c: BEST_CRITERIA.get(c, c) for c in criteria},
        "summary": {"n_contigs": len(contigs), "n_orfs": n_orfs, "n_hits": n_hits},
        "title": title, "subtitle": subtitle,
        "initial_mode": ("best" if initial_mode == "best" else "all"),
        "initial_criterion": (initial_criterion if initial_criterion in criteria
                              else next(iter(criteria))),
        "initial_tab": initial_tab,
        "nucleic": nucleic_flat,
        "stats": run_stats or None,
        "extra_tabs": extra_tabs or [],
        "command_line": command_line or None,
        "log_text": log_text or None,
        "source_files": source_files or {"tables": [], "fastas": []},
    }
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return HTML_TEMPLATE.replace("/*__DATA__*/", data_json)


def write_genome_maps(data, output, spec=None, palette=None,
                      title="RolyPoly — Genome / marker maps",
                      min_score=None, max_evalue=None, mark_best=True,
                      min_overlap_positions=1, source_priority=None,
                      rna=None, rna_spec=None, rna_bins=150,
                      nucleic=None, nucleic_spec=None, motifs=None, motif_spec=None,
                      run_stats=None, extra_tabs=None,
                      initial_mode="all", initial_criterion=None, initial_tab="table",
                      original_ids=None, contig_lengths=None,
                      command_line=None, log_text=None,
                      source_files=None, marker_evidence=None, predicted_orf_counts=None, filter_warning_tables=None,
                      marker_feature_tables=None):
    """Read a protein table (+ optional annotate-rna, nucleic-search, rdrp-motif
    tables, a run-stats dict, and extra tabs) and write a standalone interactive
    HTML report. Returns Path."""
    raw = data.clone() if isinstance(data, pl.DataFrame) else read_hit_table(data)
    extra_tabs = list(extra_tabs or [])
    if "nt_start" in raw.columns and raw["nt_start"].null_count():
        unplaced = raw.filter(pl.col("nt_start").is_null())
        extra_tabs.append(table_to_tab(unplaced, "Protein hits without genomic mapping", "unplaced_proteins"))
        raw = raw.filter(pl.col("nt_start").is_not_null())
        data = raw
    contigs = []
    if not raw.is_empty():
        df = load_marker_table(data, spec, min_score=min_score, max_evalue=max_evalue)
        if spec is None:
            spec = infer_marker_spec(df)
        if mark_best:
            df = tag_best_hits(df, spec, min_overlap_positions=min_overlap_positions,
                               source_priority=source_priority)
        contigs = build_contig_models(df, spec)
    contigs = attach_marker_evidence(contigs, marker_evidence, extra_tabs, contig_lengths)
    if rna is not None:
        contigs = attach_rna(contigs, build_rna_by_contig(rna, rna_spec, nbins=rna_bins))
    nucleic_map = None
    if nucleic is not None:
        nucleic_map = build_nucleic_by_contig(nucleic, nucleic_spec)
        contigs = attach_nucleic(contigs, nucleic_map)
    if motifs is not None:
        contigs = attach_motifs(contigs, build_motifs_by_contig(motifs, motif_spec))
    contigs = merge_short_motifs(attach_projected_marker_motifs(contigs, marker_feature_tables))
    contigs = attach_filter_warnings(contigs, filter_warning_tables)
    apply_contig_metadata(contigs, original_ids, contig_lengths)
    contigs.sort(key=lambda c: -c["best_score"])
    html = render_html(contigs, palette, title=title, initial_mode=initial_mode,
                       initial_criterion=initial_criterion, initial_tab=initial_tab,
                       nucleic=nucleic_map, run_stats=run_stats, extra_tabs=extra_tabs,
                       command_line=command_line, log_text=log_text,
                       source_files=source_files, predicted_orf_counts=predicted_orf_counts)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    if any(c.get("motifs") for c in contigs):
        from rolypoly.utils.bio.motif_features import write_motif_gff
        write_motif_gff(contigs, output.with_name(f"{output.stem}_motifs.gff3"))
    logger.info("genome_maps: wrote %s (%.0f KB, %d contigs)",
                output, output.stat().st_size / 1024, len(contigs))
    return output


def find_annotation_tables(output_dir):
    """Locate the protein/marker table and the annotate-rna table under an output
    directory, by header. Returns (marker_table_path | None, rna_table_path | None)."""
    output_dir = Path(output_dir)

    def header_of(path):
        try:
            return set(read_hit_table(path).head(0).columns)
        except Exception:
            return set()

    def looks_like_markers(cols):
        if {"query_full_name", "hmm_full_name"}.issubset(cols):
            return True
        has_query = bool({"qseqid", "query", "sequence_id"} & cols)
        has_target = bool({"sseqid", "target", "theader", "profile_name"} & cols)
        return has_query and has_target and "structure" not in cols

    candidates, seen = [], set()
    for pattern in ("combined_annotations.tsv", "combined_annotations.csv",
                    "combined_annotations.parquet"):
        for path in sorted(output_dir.glob(f"**/{pattern}")):
            if path not in seen:
                seen.add(path)
                candidates.append(path)

    marker_table = next((p for p in candidates if looks_like_markers(header_of(p))), None)
    rna_table = next((p for p in candidates if "structure" in header_of(p)), None)
    return marker_table, rna_table


def write_report_for_dir(output_dir, output=None, *, title="RolyPoly — Genome / marker maps",
                         marker_table=None, rna_table=None, nucleic_tables=None,
                         motif_tables=None, with_stats=True, rrna_mapping_path=None,
                         extra_tabs=None, command_line=None, log_file=None,
                         contig_id_map=None, **kwargs):
    """Discover annotation / nucleic / motif / stats data under ``output_dir`` (by
    header / path) and write the HTML report. Shared by ``report``, the
    ``annotate*`` commands, and ``roll``. Explicit tables override discovery. Extra
    kwargs go to :func:`write_genome_maps`. Returns the report Path, or None."""
    output_dir = Path(output_dir)
    if marker_table is None or rna_table is None:
        found_marker, found_rna = find_annotation_tables(output_dir)
        marker_table = marker_table or found_marker
        rna_table = rna_table or found_rna
    filter_warning_tables = sorted(output_dir.glob("**/*.filter_hits.tsv"))
    marker_evidence = sorted(output_dir.glob("**/marker_search_results.tsv"))
    marker_evidence = [p for p in marker_evidence if marker_table is None or p.resolve() != Path(marker_table).resolve()]
    marker_feature_tables = list(marker_evidence)
    if marker_table is not None and Path(marker_table).name == "marker_search_results.tsv":
        marker_feature_tables.append(Path(marker_table))
    if nucleic_tables is None:
        nucleic_tables = find_nucleic_tables(output_dir) or None
    if motif_tables is None:
        motif_tables = find_motif_tables(output_dir) or None
    extra_tabs = list(extra_tabs or [])
    taxonomy_path = next(iter(sorted(output_dir.glob("**/mmtax.tsv"))), None)
    if taxonomy_path is not None and not any(
        tab.get("id") == "taxonomy" for tab in extra_tabs
    ):
        extra_tabs.append(taxonomy_to_tab(taxonomy_path))
    run_stats = load_run_stats(output_dir, rrna_mapping_path) if with_stats else None
    id_map_path = Path(contig_id_map) if contig_id_map else next(
        iter(sorted(output_dir.glob("**/contigs_id_map.tsv"))), None
    )
    original_ids = load_original_contig_ids(id_map_path) if id_map_path else None
    contig_lengths = load_contig_lengths(id_map_path) if id_map_path else None
    if log_file:
        log_path = Path(log_file)
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else None
    else:
        log_text = find_report_log(output_dir)
    output = Path(output) if output else (output_dir / "genome_maps.html")
    source_files = build_report_file_catalog(
        output_dir,
        output,
        marker_table=marker_table,
        rna_table=rna_table,
        nucleic_tables=nucleic_tables,
        motif_tables=motif_tables,
        taxonomy_path=taxonomy_path,
    )

    for path in [*marker_evidence, *filter_warning_tables]:
        import os
        source_files["tables"].append({"label": "Contig filter evidence" if path in filter_warning_tables else "Original marker-search hits", "kind": "rna" if path in filter_warning_tables else "protein",
            "path": os.path.relpath(path.resolve(), output.parent.resolve())})
    for path in marker_feature_tables:
        feature_path = Path(path).parent / "marker_evidence.tsv"
        if feature_path.exists():
            source_files["tables"].append({
                "label": "Projected marker feature evidence", "kind": "motif",
                "path": os.path.relpath(feature_path.resolve(), output.parent.resolve()),
            })

    predicted_orf_counts = None
    if marker_table is not None:
        metadata_path = Path(marker_table).parent / "translation_metadata.parquet"
        if metadata_path.exists():
            # Only three columns are needed; the table has one row per translated query.
            metadata = pl.scan_parquet(metadata_path)
            if {"orf_nt_start", "source_seq_id", "translation_id"}.issubset(metadata.collect_schema().names()):
                predicted_orf_counts = dict.fromkeys(
                    metadata.select("source_seq_id").unique().collect()["source_seq_id"].to_list(), 0
                )
                orf_counts = (
                    metadata.filter(pl.col("orf_nt_start").is_not_null())
                    .select("source_seq_id", "translation_id")
                    .unique("translation_id")
                    .group_by("source_seq_id").len()
                    .collect()
                )
                for row in orf_counts.iter_rows(named=True):
                    predicted_orf_counts[row["source_seq_id"]] = row["len"]

    if marker_table is None:
        if rna_table is None and not nucleic_tables and not extra_tabs and not marker_evidence and not filter_warning_tables and not run_stats:
            logger.warning("genome_maps: no annotation tables under %s; skipping report", output_dir)
            return None
        contigs = attach_marker_evidence([], marker_evidence, extra_tabs, contig_lengths)
        if rna_table is not None:
            contigs = attach_rna(contigs, build_rna_by_contig(rna_table))
        nucleic_map = build_nucleic_by_contig(nucleic_tables) if nucleic_tables else None
        if nucleic_map:
            contigs = attach_nucleic(contigs, nucleic_map)
        if motif_tables:
            contigs = attach_motifs(contigs, build_motifs_by_contig(list(motif_tables)))
        contigs = merge_short_motifs(attach_projected_marker_motifs(contigs, marker_feature_tables))
        contigs = attach_filter_warnings(contigs, filter_warning_tables)
        apply_contig_metadata(contigs, original_ids, contig_lengths)
        contigs.sort(key=lambda c: -c["length"])
        html = render_html(contigs, kwargs.get("palette"), title=title,
                           initial_tab=kwargs.get("initial_tab", "table"),
                           nucleic=nucleic_map, run_stats=run_stats, extra_tabs=extra_tabs,
                           command_line=command_line, log_text=log_text,
                           source_files=source_files, predicted_orf_counts=predicted_orf_counts)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(html, encoding="utf-8")
        if any(c.get("motifs") for c in contigs):
            from rolypoly.utils.bio.motif_features import write_motif_gff
            write_motif_gff(contigs, output.with_name(f"{output.stem}_motifs.gff3"))
        logger.info("genome_maps: wrote %s (no protein table; %d contigs)", output, len(contigs))
        return output

    return write_genome_maps(
        str(marker_table), output, title=title, marker_evidence=marker_evidence,
        marker_feature_tables=marker_feature_tables,
        predicted_orf_counts=predicted_orf_counts, filter_warning_tables=filter_warning_tables,
        rna=str(rna_table) if rna_table else None,
        nucleic=nucleic_tables,
        motifs=list(motif_tables) if motif_tables else None,
        run_stats=run_stats, extra_tabs=extra_tabs, original_ids=original_ids,
        contig_lengths=contig_lengths,
        command_line=command_line, log_text=log_text, source_files=source_files,
        **kwargs,
    )


# The browser engine. Data injected at /*__DATA__*/.
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>RolyPoly — Genome maps</title>
<style>
 :root{--bg:#f6f7f9;--panel:#fff;--ink:#1f2430;--mut:#6b7280;--line:#e5e7eb;--accent:#33507e;}
 *{box-sizing:border-box}
 body{margin:0;font-family:'Segoe UI',system-ui,-apple-system,Arial,sans-serif;background:var(--bg);color:var(--ink)}
 header{background:linear-gradient(120deg,#1f2a44,#33507e);color:#fff;padding:14px 26px}
 header h1{margin:0;font-size:19px;font-weight:700}
 header p{margin:5px 0 0;font-size:13px;color:#cdd6e6}
 .commandline{display:none;padding:7px 26px;background:#e5e7eb;color:#6b7280;border-bottom:1px solid #d1d5db;font:11px ui-monospace,Consolas,monospace;white-space:nowrap;overflow-x:auto}
 .tabs{display:flex;gap:2px;background:#26324d;padding:0 20px;flex-wrap:wrap}
 .tabs button{background:transparent;border:0;color:#c8d3e6;font-size:14px;font-weight:600;padding:11px 16px;cursor:pointer;border-bottom:3px solid transparent}
 .tabs button.on{color:#fff;border-bottom-color:#7fa8e6}
 .toolbar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;padding:10px 20px;background:#eef1f6;border-bottom:1px solid var(--line);font-size:13px}
 .toolbar .grp{display:flex;align-items:center;gap:6px}
 .seg{display:flex}
 .seg button{padding:6px 12px;border:1px solid var(--line);background:#fff;cursor:pointer;font-size:13px}
 .seg button:first-child{border-radius:8px 0 0 8px}
 .seg button:last-child{border-radius:0 8px 8px 0;border-left:0}
 .seg button.on{background:var(--accent);color:#fff;border-color:var(--accent)}
 select,input[type=text],input[type=number]{padding:7px 9px;border:1px solid var(--line);border-radius:8px;font-size:13px;background:#fff;color:var(--ink)}
 .chk{display:flex;align-items:center;gap:6px;cursor:pointer}
 .wrap{display:flex;gap:16px;padding:16px 20px;align-items:flex-start}
 .side{flex:0 0 300px;position:sticky;top:16px}
 .main{flex:1 1 auto;min-width:0}
 .pane{display:none} .pane.on{display:block}
 .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:14px;box-shadow:0 1px 3px rgba(0,0,0,.04)}
 .card h2{margin:0 0 10px;font-size:13px;letter-spacing:.04em;text-transform:uppercase;color:var(--mut)}
 .side select,.side input[type=text]{width:100%}
 .row{display:flex;justify-content:space-between;font-size:13px;padding:4px 0;border-bottom:1px dashed var(--line)}
 .row:last-child{border-bottom:0}
 .dbtoggle{display:flex;align-items:center;gap:8px;font-size:13px;padding:5px 0;cursor:pointer}
 .sw{width:14px;height:14px;border-radius:3px;display:inline-block}
 .nav{display:flex;gap:8px;margin-top:10px}
 .nav button{flex:1;padding:8px;border:1px solid var(--line);background:#fff;border-radius:8px;cursor:pointer;font-size:13px}
 .nav button:hover{background:#eef2f8}
 .fbar{display:flex;gap:8px;margin-top:8px}
 .fbar label{flex:1;font-size:12px;color:var(--mut)}
 .fbar input{width:100%}
 #maptitle{font-size:17px;font-weight:700;margin:2px 0;word-break:break-all}
 #mapsub{font-size:13px;color:var(--mut);margin-bottom:10px}
 svg{width:100%;display:block}
 .tip{position:fixed;pointer-events:none;z-index:99;background:#111826;color:#eef;font-size:12px;line-height:1.5;padding:9px 11px;border-radius:8px;max-width:400px;box-shadow:0 6px 20px rgba(0,0,0,.3);opacity:0;transition:opacity .08s}
 .tip b{color:#fff}.tip .k{color:#9fb3d1}
 .mseq{font-family:ui-monospace,Consolas,monospace;font-size:11px;word-break:break-all}
 .mseq b{background:#4ade80;color:#052e16;font-weight:800;padding:0 1px;border-radius:2px}
 .tip .mseq{display:block;margin-top:3px;color:#cbd5e1}
 .tip .aln{font-family:ui-monospace,Consolas,monospace;font-size:10.5px;color:#bfe3c0;word-break:break-all;display:block;margin-top:4px}
 .legend-note{font-size:12px;color:var(--mut);margin-top:6px}
 table{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:4px}
 th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
 th{color:var(--mut);font-weight:600;text-transform:uppercase;font-size:11px;letter-spacing:.03em}
 tr:hover td{background:#f2f6fc}
 .pill{display:inline-block;padding:1px 8px;border-radius:20px;color:#fff;font-size:11px;font-weight:600}
 .mono{font-family:ui-monospace,Consolas,monospace}
 .cid{color:#2456a6;cursor:pointer;font-weight:600}
 .cid:hover{text-decoration:underline}
 .statcards{display:flex;flex-wrap:wrap;gap:12px}
 .statcard{flex:1 1 150px;background:#f2f6fc;border:1px solid var(--line);border-radius:10px;padding:12px 14px}
 .statcard .v{font-size:20px;font-weight:700}
 .statcard .l{font-size:12px;color:var(--mut);text-transform:uppercase;letter-spacing:.03em}
 #exp{margin-top:8px;width:100%;padding:8px;border:1px solid var(--line);background:#fff;border-radius:8px;cursor:pointer;font-size:13px}
 #exp:hover{background:#eef2f8}
 #logtext{margin:0;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.45 ui-monospace,Consolas,monospace;color:#374151}
 .exportbar{display:flex;flex-wrap:wrap;gap:7px;align-items:center;margin:0 0 10px}
 .btn,.exportbar button,.exportbar a{display:inline-block;padding:6px 10px;border:1px solid var(--line);border-radius:7px;background:#fff;color:#334155;text-decoration:none;cursor:pointer;font-size:12px}
 .btn:hover,.exportbar button:hover,.exportbar a:hover{background:#eef2f8}
 #seqtext{max-height:360px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font:11px/1.4 ui-monospace,Consolas,monospace;color:#26324d}
#tablebox:not(.expanded-columns) > table:first-of-type :is(th,td):is(:nth-child(3),:nth-child(8),:nth-child(9),:nth-child(10),:nth-child(11),:nth-child(12)){display:none}
summary{cursor:pointer;font-weight:600;margin-bottom:8px}
</style></head>
<body>
<header><h1 id="hdrtitle"></h1><p id="hdrsub"></p></header>
<div class="commandline" id="commandline"></div>
<div class="tabs" id="tabs"></div>
<div class="toolbar" id="toolbar">
  <div class="grp"><span>Show</span>
    <div class="seg" id="modeSeg">
      <button data-mode="all" class="on">All hits</button>
      <button data-mode="best">Best only</button>
    </div>
  </div>
  <div class="grp"><span>Best by</span><select id="critSel" title="Criterion used to select non-overlapping best hits; this is not a confidence threshold"></select></div>
  <label class="chk"><input type="checkbox" id="rnaToggle" checked> RNA track</label>
  <label class="chk"><input type="checkbox" id="nucToggle" checked> Nucleic track</label>
  <label class="chk"><input type="checkbox" id="motifToggle" checked> RdRp motifs</label>
  <div class="grp legend-note" id="tbmeta"></div>
</div>

<div id="pane-table" class="pane on">
  <div class="wrap"><div class="main" style="flex:1 1 100%">
    <div class="card">
      <div class="grp" style="display:flex;gap:0;margin-bottom:10px">
        <div class="seg" id="tblSeg">
          <button data-view="contigs" class="on">Contigs</button>
          <button data-view="hits">All hits</button>
        </div>
        <input type="text" id="tblSearch" placeholder="Filter…" style="margin-left:10px;flex:1">
        <label class="chk raw-id-control" style="margin-left:12px;display:none"><input type="checkbox" class="raw-id-toggle"> Show original contig IDs</label>
      </div>
      <div class="exportbar"><button onclick="exportCurrentTable()">Export shown TSV</button><span id="tableOriginalLinks"></span></div>
      <div id="bigtable"></div>
    </div>
  </div></div>
</div>

<div id="pane-maps" class="pane">
  <div class="wrap">
    <div class="side">
      <div class="card">
        <h2>Select genome / contig</h2>
        <input type="text" id="search" placeholder="Filter contigs…"/>
        <select id="picker" style="margin-top:8px" size="1"></select>
        <div class="nav"><button id="prev">&larr; Prev</button><button id="next">Next &rarr;</button></div>
        <div class="fbar">
          <label>min score<input type="number" id="fscore" title="Hide protein hits below this score; 0 disables this filter" value="0" step="1" min="0"></label>
          <label>max E (10^)<input type="number" id="fevalue" title="E-value exponent: -5 means 10^-5; 0 disables this filter" value="0" step="1"></label>
        </div>
        <label class="chk raw-id-control" style="margin:8px 0 0;display:none"><input type="checkbox" class="raw-id-toggle"> Show original contig IDs</label>
        <button id="exp">⬇ Export current map as SVG</button>
      </div>
      <details class="card"><summary>Sequence files</summary>
        <div id="fastaLinks" class="exportbar"></div>
        <button class="btn" id="loadFastas">Load referenced FASTA</button>
        <button class="btn" onclick="if(contigs[idx])showContigSequence(contigs[idx].contig)">Show current contig</button>
        <label class="btn" style="margin-left:4px">Choose FASTA…<input id="fastaPicker" type="file" accept=".fa,.faa,.fna,.fasta" multiple hidden></label>
        <div class="legend-note" id="fastaStatus">Load full sequences here; available marker-hit sequences are included directly.</div>
      </details>
      <div class="card"><h2>Contig details</h2><div id="details"></div></div>
      <details class="card"><summary>Protein sources</summary><div id="dbtoggles"></div>
        <div class="legend-note">Click to show / hide a source.</div></details>
    </div>
    <div class="main">
      <div class="card"><div id="maptitle"></div><div id="mapsub"></div><div id="mapholder"></div></div>
      <div class="card" id="seqcard" style="display:none"><div class="exportbar"><h2 id="seqtitle" style="margin:0;flex:1"></h2><button id="seqexport">Export FASTA</button><button onclick="document.getElementById('seqcard').style.display='none'">Close</button></div><pre id="seqtext"></pre></div>
      <div class="card"><h2>Hits in this contig</h2><label class="chk"><input type="checkbox" onchange="document.getElementById('tablebox').classList.toggle('expanded-columns',this.checked)"> Alignment details</label><div id="tablebox"></div></div>
    </div>
  </div>
</div>

<div id="pane-nucleic" class="pane">
  <div class="wrap"><div class="main" style="flex:1 1 100%">
    <div class="card">
      <div class="exportbar"><button onclick="exportNucleicTable()">Export shown TSV</button><span id="nucOriginalLinks"></span><label class="chk raw-id-control" style="margin-left:auto;display:none"><input type="checkbox" class="raw-id-toggle"> Show original contig IDs</label></div>
      <input type="text" id="nucSearch" placeholder="Filter nucleic hits…" style="width:100%;margin-bottom:10px">
      <div id="nuctable"></div>
    </div>
  </div></div>
</div>

<div id="pane-stats" class="pane">
  <div class="wrap"><div class="main" style="flex:1 1 100%"><div id="statsbox"></div></div></div>
</div>

<div id="pane-log" class="pane">
  <div class="wrap"><div class="main" style="flex:1 1 100%"><div class="card"><pre id="logtext"></pre></div></div></div>
</div>

<div id="pane-help" class="pane">
 <div class="wrap"><div class="main" style="max-width:960px"><div class="card">
  <h2>Reading the genome map</h2>
  <p>The horizontal axis shows nucleotide positions on the contig. Rows such as <code>rf+2</code> and <code>rf-2</code> group features by reading frame. Negative frames are measured from the reverse-complement sequence.</p>
  <p>Grey arrows represent predicted ORFs and point in their translation direction. Coloured blocks are protein/profile hits, coloured by source database. Overlapping hits occupy separate lanes within the same frame. Six-frame hits appear without synthetic gene arrows, including where gene prediction found no ORF.</p>
  <p>Hover over a hit for its coordinates and search details. ORF/query IDs retain their original case and punctuation so you can copy them into a file search.</p>
  <p><a href="https://urineri.github.io/rolypoly/commands/report/#reading-the-genome-map" target="_blank" rel="noopener noreferrer">Genome-map documentation ↗</a></p>
  <h2>Filters and supporting evidence</h2>
  <p><b>Best only</b> selects hits using the chosen overlap-resolution criterion; it is not a confidence threshold. <b>All hits</b> still groups covered marker evidence. Expand <b>Supporting evidence</b> below the hit table to see those original hits and their sequences. A <b>+ marker</b> label identifies an annotation with marker support.</p>
  <p>Grouping requires the same source/profile, strand and reading phase, with the marker interval contained in the annotation in both nucleotide and profile coordinates. Hits that add coverage remain visible. Scores and E-values retain their original search meaning; grouping does not recompute or combine them.</p>
  <p>Use <b>Protein sources</b> to filter databases. The RNA, nucleic and RdRp-motif checkboxes control their map tracks. In the map filters, <b>max E (10^)</b> takes an exponent: −5 means 10⁻⁵; 0 disables that filter.</p>
  <p><a href="https://urineri.github.io/rolypoly/commands/report/#filters-and-supporting-evidence" target="_blank" rel="noopener noreferrer">Filtering and evidence documentation ↗</a></p>
  <h2>Tables, sequences and exports</h2>
  <p><b>Alignment details</b> reveals translation method, coverage, amino-acid span and reference span. A partial reference alignment does not by itself establish an incomplete ORF. Predicted-ORF counts come from prediction metadata; a dash means that count is unavailable.</p>
  <p><b>Export shown hits TSV</b> exports the currently displayed primary hits. Supporting evidence remains available in its expandable section and the original tables. <b>Original files</b> links to pipeline outputs; keep the report with its output directory to preserve those links.</p>
  <p><b>RdRp motifs:</b> only motifs A, B and C are usually conserved enough for a sequence-only alignment to place them reliably; D to G, and the narrow cores inside A to C, are weaker evidence. <a href="https://urineri.github.io/rolypoly/commands/report/#motif-placement-beyond-a-b-and-c" target="_blank" rel="noopener noreferrer">Caveat ↗</a></p>
  <p>The Contig Table summarizes contigs and protein hits; Nucleic hits lists nucleotide matches. Run stats, taxonomy and other tabs appear when their data is available.</p>
  <p><a href="https://urineri.github.io/rolypoly/commands/report/#sequences-and-exports" target="_blank" rel="noopener noreferrer">Sequence and export documentation ↗</a> · <a href="https://urineri.github.io/rolypoly/commands/annotate_prot/" target="_blank" rel="noopener noreferrer">Protein annotation documentation ↗</a></p>
  <h2>Red RNA/QC warnings</h2>
  <p>Red rRNA features come from annotate-rna or optional early <code>filter-contigs --rrna</code> screening. Red <b>Host match</b> features record host nucleotide/protein matches retained with <code>--flag-only</code>. They identify regions for review, not confirmed chimeras. Covered rRNA features retain evidence from both stages; hits adding coverage remain separate. Hover for the original source, score, coordinates and filtering rule. These warnings remain visible in best-only mode while the RNA track is enabled.</p>
  <p><a href="https://urineri.github.io/rolypoly/commands/filter_contigs/#evidence-and-reports" target="_blank" rel="noopener noreferrer">Contig-QC evidence documentation ↗</a></p>
  <h2>Caveats and known bugs</h2>
  <p>Nucleic hits may end at about 10 kbp because MMseqs2 internally splits long sequences. This is not evidence of a biological boundary; see the <a href="https://urineri.github.io/rolypoly/commands/report/#known-bugs" target="_blank" rel="noopener noreferrer">known display limitation</a>.</p>
  <p>The taxonomy pie chart counts represented contigs, not absolute or relative abundance. Marker selection is primarily RdRp-focused, and missing genome segments or other undetected contigs are not represented. Taxonomy assignments are similarity-based hypotheses: mmtax does not enforce rank- or taxon-specific demarcation criteria. See <a href="https://urineri.github.io/rolypoly/commands/mmtax/#caveats" target="_blank" rel="noopener noreferrer">taxonomy caveats and defaults</a>.</p>
  <p class="legend-note">This guide is included in the HTML and works offline. Documentation links open the online manual, which may describe a newer release.</p>
 </div></div></div>
</div>
<div id="extra-panes"></div>

<div class="tip" id="tip"></div>
<script>
const DATA=/*__DATA__*/;
const SVGNS="http://www.w3.org/2000/svg";
const colors=DATA.colors, rnaColors=DATA.rna_colors||{}, nucColors=DATA.nucleic_colors||{}, motifColors=DATA.motif_colors||{}, contigs=DATA.contigs;
const CRIT=DATA.criteria;
const NUCLEIC=DATA.nucleic||[], STATS=DATA.stats||null, EXTRA=DATA.extra_tabs||[];
const FILES=DATA.source_files||{tables:[],fastas:[]};
const hasMaps=contigs.length>0, hasNucleic=NUCLEIC.length>0, hasStats=!!STATS, hasLog=!!DATA.log_text;
const contigById=new Map(contigs.map(c=>[String(c.contig),c]));
const RAW_ID_COLUMNS=new Set(['contig','contig_id','sequence_id','query','qheader','qseqid']);
const hasOriginalIds=contigs.some(c=>c.raw_id);
let active=new Set(Object.keys(colors)), idx=0, mode=DATA.initial_mode||"all", showRNA=true, showNuc=true, showMotif=true;
let crit=DATA.initial_criterion||Object.keys(CRIT)[0]||"score", minScore=0, maxEexp=0, showRawIds=false;
let currentTableExport={columns:[],rows:[],name:'contigs.tsv'},currentNucleicExport={columns:[],rows:[]};
let currentMapExport={columns:[],rows:[],name:'contig_hits.tsv'};
const sequenceCache=new Map();let displayedSequence=null;

document.getElementById('hdrtitle').textContent=DATA.title;
document.getElementById('hdrsub').textContent=DATA.subtitle;
if(DATA.command_line){const command=document.getElementById('commandline');command.textContent='Command called: '+DATA.command_line;command.style.display='block';}
if(hasLog)document.getElementById('logtext').textContent=DATA.log_text;

// Create panes for extra tabs.
const extraPanes=document.getElementById('extra-panes');
EXTRA.forEach(t=>{const d=document.createElement('div');d.className='pane';d.id='pane-'+t.id;
  d.innerHTML=`<div class="wrap"><div class="main" style="flex:1 1 100%"><div class="card">`+
    `<div id="xchart-${t.id}"></div>`+
    `<div class="exportbar"><button onclick="exportExtraTable('${t.id}')">Export shown TSV</button><span id="xoriginal-${t.id}"></span>`+
    `${tabHasContigColumn(t)?'<label class="chk raw-id-control" style="margin-left:auto;display:none"><input type="checkbox" class="raw-id-toggle"> Show original contig IDs</label>':''}</div>`+
    `<input type="text" class="xsearch" data-for="${t.id}" placeholder="Filter ${t.label}…" style="width:100%;margin-bottom:10px">`+
    `<div id="xtable-${t.id}"></div></div></div></div>`;
  extraPanes.appendChild(d);});

// Build the tab bar from available data (+ extra tabs).
const TABS=[];
if(hasMaps){TABS.push(["table","▤ Contig Table"]);TABS.push(["maps","🧬 Genome maps"]);}
if(hasNucleic)TABS.push(["nucleic","🧷 Nucleic hits"]);
if(hasStats)TABS.push(["stats","📊 Run stats"]);
if(hasLog)TABS.push(["log","▧ Log"]);
EXTRA.forEach(t=>TABS.push([t.id, t.label]));
TABS.push(["help", "Help"]);
const tabsEl=document.getElementById('tabs');
TABS.forEach(([id,label])=>{const b=document.createElement('button');b.dataset.tab=id;b.textContent=label;
  b.onclick=()=>showTab(id);tabsEl.appendChild(b);});
const BUILTIN=new Set(["table","maps","nucleic","stats","log","help"]);
function showTab(name){
  document.querySelectorAll('.tabs button').forEach(x=>x.classList.toggle('on',x.dataset.tab===name));
  document.querySelectorAll('.pane').forEach(p=>p.classList.remove('on'));
  const el=document.getElementById('pane-'+name); if(el)el.classList.add('on');
  document.getElementById('toolbar').style.display=name==='maps'?'flex':'none';
  if(name==='table')renderTable(); else if(name==='maps')render();
  else if(name==='nucleic')renderNucleic(); else if(name==='stats')renderStats();
  else if(!BUILTIN.has(name))renderExtra(name);
}

const critSel=document.getElementById('critSel');
Object.entries(CRIT).forEach(([k,v])=>{const o=document.createElement('option');o.value=k;o.textContent=v;critSel.appendChild(o);});
critSel.value=crit; critSel.onchange=()=>{crit=critSel.value;renderAll();};
document.querySelectorAll('#modeSeg button').forEach(x=>x.classList.toggle('on',x.dataset.mode===mode));
document.querySelectorAll('#modeSeg button').forEach(b=>{b.onclick=()=>{mode=b.dataset.mode;
  document.querySelectorAll('#modeSeg button').forEach(x=>x.classList.toggle('on',x===b));renderAll();};});
document.getElementById('rnaToggle').onchange=e=>{showRNA=e.target.checked;render();};
document.getElementById('nucToggle').onchange=e=>{showNuc=e.target.checked;render();};
document.getElementById('motifToggle').onchange=e=>{showMotif=e.target.checked;render();};

const dbBox=document.getElementById('dbtoggles');
Object.keys(colors).forEach(db=>{const d=document.createElement('div');d.className='dbtoggle';
 d.innerHTML=`<span class="sw" style="background:${colors[db]}"></span><span style="flex:1">${db}</span><span id="cnt_${db}" style="color:#6b7280"></span>`;
 d.onclick=()=>{active.has(db)?active.delete(db):active.add(db);d.style.opacity=active.has(db)?1:.35;renderAll();};dbBox.appendChild(d);});

const picker=document.getElementById('picker');
function fillPicker(f=''){picker.innerHTML='';f=f.toLowerCase();
 contigs.forEach((c,i)=>{const hay=(c.short+' '+c.top_profile+' '+c.contig).toLowerCase();
  if(f&&!hay.includes(f))return;const o=document.createElement('option');o.value=i;
  o.textContent=`${showRawIds&&c.raw_id?c.raw_id:c.short} · ${c.top_profile} · score ${c.best_score}`;picker.appendChild(o);});}
if(hasMaps){fillPicker();picker.value=0;}
picker.onchange=()=>{idx=+picker.value;render();};
document.getElementById('search').oninput=e=>{fillPicker(e.target.value);if(picker.options.length){idx=+picker.options[0].value;picker.value=idx;render();}};
document.getElementById('prev').onclick=()=>{if(idx>0){idx--;picker.value=idx;render();}};
document.getElementById('next').onclick=()=>{if(idx<contigs.length-1){idx++;picker.value=idx;render();}};
document.getElementById('fscore').oninput=e=>{minScore=+e.target.value||0;render();};
document.getElementById('fevalue').oninput=e=>{maxEexp=+e.target.value||0;render();};
document.getElementById('exp').onclick=()=>{const svg=document.querySelector('#mapholder svg');if(!svg)return;
 const blob=new Blob([svg.outerHTML],{type:'image/svg+xml'});const a=document.createElement('a');
 a.href=URL.createObjectURL(blob);a.download=contigs[idx].contig+'_map.svg';a.click();};

let tblView="contigs";
document.querySelectorAll('.raw-id-control').forEach(control=>control.style.display=hasOriginalIds?'flex':'none');
document.querySelectorAll('.raw-id-toggle').forEach(toggle=>toggle.onchange=e=>{
  showRawIds=e.target.checked;
  document.querySelectorAll('.raw-id-toggle').forEach(other=>other.checked=showRawIds);
  renderTable();renderNucleic();EXTRA.forEach(t=>renderExtra(t.id));
  if(hasMaps){fillPicker(document.getElementById('search').value);picker.value=idx;render();}
});
document.querySelectorAll('#tblSeg button').forEach(b=>{b.onclick=()=>{tblView=b.dataset.view;
  document.querySelectorAll('#tblSeg button').forEach(x=>x.classList.toggle('on',x===b));renderTable();};});
document.getElementById('tblSearch').oninput=renderTable;
document.getElementById('nucSearch').oninput=renderNucleic;
document.querySelectorAll('.xsearch').forEach(inp=>inp.oninput=()=>renderExtra(inp.dataset.for));

function openContig(cid){const i=contigs.findIndex(c=>c.contig===cid);if(i<0)return;idx=i;picker.value=i;showTab('maps');}
window.openContig=openContig;

const tip=document.getElementById('tip');
function showTip(h,x,y){tip.innerHTML=h;tip.style.opacity=1;let tx=x+14;if(tx+410>innerWidth)tx=x-410;tip.style.left=tx+'px';tip.style.top=(y+14)+'px';}
function hideTip(){tip.style.opacity=0;}
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function safeName(s){return String(s||'export').replace(/[^A-Za-z0-9._-]+/g,'_');}
function downloadText(name,text,type='text/plain'){
 const blob=new Blob([text],{type:type+';charset=utf-8'}),a=document.createElement('a');
 a.href=URL.createObjectURL(blob);a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
function tsvCell(v){const s=String(v??'');return /[\t\n\r"]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;}
function downloadTsv(name,columns,rows){const text=[columns,...rows].map(r=>r.map(tsvCell).join('\t')).join('\n')+'\n';downloadText(name,text,'text/tab-separated-values');}
function exportCurrentTable(){downloadTsv(currentTableExport.name,currentTableExport.columns,currentTableExport.rows);}
function exportNucleicTable(){downloadTsv('nucleic_hits_shown.tsv',currentNucleicExport.columns,currentNucleicExport.rows);}
function exportMapTable(){downloadTsv(currentMapExport.name,currentMapExport.columns,currentMapExport.rows);}
function normalizeColumnName(name){return String(name||'').trim().toLowerCase().replace(/[ -]+/g,'_');}
function isContigColumn(name){return RAW_ID_COLUMNS.has(normalizeColumnName(name));}
function tabHasContigColumn(tab){return (tab.columns||[]).some(isContigColumn);}
function contigForCell(column,value){return isContigColumn(column)?contigById.get(String(value))||null:null;}
function displayContigCell(column,value){const c=contigForCell(column,value);return showRawIds&&c&&c.raw_id?c.raw_id:value;}
function rowSearchText(tab,row){return row.map((value,i)=>{const c=contigForCell(tab.columns[i],value);return c&&c.raw_id?value+' '+c.raw_id:value;}).join(' ').toLowerCase();}
function renderExtraCell(column,value){const c=contigForCell(column,value),display=displayContigCell(column,value);return c&&hasMaps?`<span class="cid" onclick="openContig('${c.contig}')">${esc(display)}</span>`:esc(display);}
function exportExtraTable(id){const t=EXTRA.find(x=>x.id===id);if(!t)return;const inp=document.querySelector('.xsearch[data-for="'+id+'"]'),f=(inp&&inp.value||'').toLowerCase();downloadTsv(safeName(t.label)+'_shown.tsv',t.columns,t.rows.filter(r=>!f||rowSearchText(t,r).includes(f)));}
function sourceLinks(kind){return FILES.tables.filter(f=>f.kind===kind).map(f=>`<a href="${encodeURI(f.path)}" download title="Untouched pipeline output">${esc(f.label)}</a>`).join(' ');}
document.getElementById('tableOriginalLinks').innerHTML=[sourceLinks('protein'),sourceLinks('rna')].filter(Boolean).join(' ');
document.getElementById('nucOriginalLinks').innerHTML=sourceLinks('nucleic');
EXTRA.forEach(t=>{const box=document.getElementById('xoriginal-'+t.id);if(box)box.innerHTML=sourceLinks(t.id);});
document.getElementById('fastaLinks').innerHTML=FILES.fastas.map(f=>`<a href="${encodeURI(f.path)}" download>${esc(f.label)}</a>`).join(' ');

function parseFasta(text,source){let header=null,parts=[],count=0;const save=()=>{if(!header)return;const seq=parts.join('').replace(/\s+/g,'');if(!seq)return;const id=header.split(/\s+/)[0];const record={id,header,seq,source};sequenceCache.set(id,record);sequenceCache.set(header,record);count++;};
 text.split(/\r?\n/).forEach(line=>{if(line.startsWith('>')){save();header=line.slice(1).trim();parts=[];}else if(header)parts.push(line.trim());});save();return count;}
async function loadReferencedFastas(kinds=null){const status=document.getElementById('fastaStatus');let loaded=0,failed=0;status.textContent='Loading referenced FASTA files…';
 const selected=kinds?FILES.fastas.filter(f=>kinds.includes(f.kind)):FILES.fastas;
 for(const f of selected){try{const response=await fetch(f.path);if(!response.ok)throw new Error(response.statusText);loaded+=parseFasta(await response.text(),f.label);}catch(e){failed++;}}
 status.textContent=loaded?`Loaded ${loaded.toLocaleString()} sequences${failed?' · '+failed+' file(s) require manual selection':''}.`:'Browser access to local FASTA files was blocked. Use “Choose FASTA…” to authorize them.';return loaded;}
document.getElementById('loadFastas').onclick=()=>loadReferencedFastas();
document.getElementById('fastaPicker').onchange=async e=>{let loaded=0;for(const file of e.target.files)loaded+=parseFasta(await file.text(),file.name);document.getElementById('fastaStatus').textContent=`Loaded ${loaded.toLocaleString()} sequences from ${e.target.files.length} selected file(s).`;};
function findSequence(ids){for(const id of ids.filter(Boolean)){if(sequenceCache.has(id))return sequenceCache.get(id);}return null;}
async function showSequence(ids,title,kind,range=null){let record=findSequence(ids);if(!record){await loadReferencedFastas([kind]);record=findSequence(ids);}if(!record){document.getElementById('fastaStatus').textContent=`Sequence ${ids.filter(Boolean).join(' / ')} is not loaded. Choose the matching FASTA file.`;return;}
 if(range){const start=Math.max(1,Math.min(range[0],range[1])),end=Math.min(record.seq.length,Math.max(range[0],range[1]));record={id:record.id+'_'+start+'-'+end,header:record.id+'|coords='+start+'-'+end,seq:record.seq.slice(start-1,end),source:record.source};}
 displayedSequence=record;document.getElementById('seqtitle').textContent=title+' · '+record.id;document.getElementById('seqtext').textContent='>'+record.header+'\n'+record.seq.match(/.{1,80}/g).join('\n');document.getElementById('seqcard').style.display='block';document.getElementById('seqcard').scrollIntoView({behavior:'smooth',block:'start'});}
function focusSequencePane(cid){const i=contigs.findIndex(c=>c.contig===cid);if(i>=0){idx=i;picker.value=i;}showTab('maps');}
function showContigSequence(cid){const c=contigs.find(x=>x.contig===cid);focusSequencePane(cid);showSequence([cid,c&&c.raw_id], 'Contig sequence','contigs');}
function showOrfSequence(orfId){const c=contigs.find(c=>c.orfs.some(o=>o.orf_id===orfId));if(c)focusSequencePane(c.contig);showSequence([orfId], 'ORF amino-acid sequence','orfs');}
function markerSequenceButton(c,o,h){return h.matched_sequence?`<button class="btn" onclick="showMarkerSequence(${contigs.indexOf(c)},${c.orfs.indexOf(o)},${o.hits.indexOf(h)})">Show hit</button>`:'Sequence unavailable';}
function showMarkerSequence(ci,oi,hi){const c=contigs[ci],o=c.orfs[oi],h=o.hits[hi];focusSequencePane(c.contig);
 const id=o.orf_id+'|aa='+h.aa_from+'-'+h.aa_to;
 displayedSequence={id,header:id,seq:h.matched_sequence};
 document.getElementById('seqtitle').textContent='Marker-matched amino-acid sequence · '+o.orf_id;
 document.getElementById('seqtext').textContent='>'+id+'\n'+h.matched_sequence.match(/.{1,80}/g).join('\n');
 document.getElementById('seqcard').style.display='block';document.getElementById('seqcard').scrollIntoView({behavior:'smooth',block:'start'});}
function showOrfHit(orfId,start,end){const c=contigs.find(c=>c.orfs.some(o=>o.orf_id===orfId));if(c)focusSequencePane(c.contig);showSequence([orfId], 'Matched amino-acid region','orfs',[start,end]);}
document.getElementById('seqexport').onclick=()=>{if(displayedSequence)downloadText(safeName(displayedSequence.id)+'.fasta','>'+displayedSequence.header+'\n'+displayedSequence.seq.match(/.{1,80}/g).join('\n')+'\n','text/x-fasta');};
function fmtE(e){if(e===null||e===undefined||e==='')return'–';const n=+e;if(!isFinite(n))return e;if(n===0)return'0';return n.toExponential(1).replace('e+','e');}
function fmtScore(v){return v==null||v===''||!isFinite(+v)?'–':(+v).toFixed(2);}
function fmtFrame(f){return f==null?'–':'rf'+(f>0?'+':'')+f;}
function fmtNt(a,b){return (a||0).toLocaleString()+'–'+(b||0).toLocaleString();}
function motifSeqHtml(m){const seq=String(m.span_seq||''),core=m.core_idx||[];if(!seq)return'';let out='',i=0;
  while(i<seq.length){const inCore=core.some(r=>i>=r[0]&&i<r[1]);let k=i;while(k<seq.length&&core.some(r=>k>=r[0]&&k<r[1])===inCore)k++;
   const part=seq.slice(i,k);out+=inCore?'<b>'+esc(part.toUpperCase())+'</b>':esc(part.toLowerCase());i=k;}
  return out;}
function motifCoreText(m){const r=m.core_nt_ranges||[];return r.length?r.map(x=>fmtNt(x[0],x[1])).join(', '):'';}
function motifSpan(m){return m.span_nt_from!=null?[m.span_nt_from,m.span_nt_to]:[m.nt_from,m.nt_to];}
function motifPopup(m){const sp=motifSpan(m);
  let h=`<b>RdRp motif ${esc(m.letter)}</b> <span class="k">${fmtFrame(m.frame)}</span>`+
   `<br><span class="k">nt</span> ${fmtNt(sp[0],sp[1])}`;
  const core=motifCoreText(m);if(core)h+=` · <span class="k">core</span> ${core}`;
  h+=`<br>${esc(m.profile||'')} · <span class="k">score</span> ${fmtScore(m.score)} · <span class="k">E</span> ${fmtE(m.evalue)}`;
  if(m.narrow_profiles&&m.narrow_profiles.length)h+=`<br><span class="k">core profile</span> ${esc(m.narrow_profiles[0])}${m.narrow_score!=null?' · '+fmtScore(m.narrow_score)+' · '+fmtE(m.narrow_evalue):''}`;
  const seq=motifSeqHtml(m);if(seq)h+=`<span class="mseq">${seq}</span>`;
  (m.hidden_conflicts||[]).forEach(x=>{h+=`<br><span class="k">also detected</span> motif ${esc(x.letter)} (${esc(x.profile||'')} · ${fmtScore(x.score)} · ${fmtE(x.evalue)}), weaker, hidden`;});
  const nProf=(m.support_count||1)+((m.narrow_profiles||[]).length);h+=`<br><span class="k">supported by ${nProf} profile${nProf>1?'s':''}</span>`;
  return h;}
function escAttr(s){return esc(s).replace(/"/g,'&quot;').replace(/'/g,'&#39;');}
function referenceSpan(h){return h.hmm_from!=null&&h.hmm_to!=null&&h.hmm_len!=null?`${h.hmm_from}–${h.hmm_to} / ${h.hmm_len}`:'–';}
function referenceStatus(h){
 if(h.hmm_from==null||h.hmm_to==null||!h.hmm_len)return 'Reference extent unavailable';
 const missing=[];if(h.hmm_from>1)missing.push('N-terminal');if(h.hmm_to<h.hmm_len)missing.push('C-terminal');
 return missing.length?'Unaligned reference ends: '+missing.join(' and ')+'. This does not establish ORF completeness.':'Alignment spans the complete reference.';
}
function fmtBytes(n){if(!n)return'–';const u=['B','KB','MB','GB'];let i=0;while(n>=1024&&i<u.length-1){n/=1024;i++;}return n.toFixed(1)+u[i];}
function isBest(h){return h.best&&h.best[crit];}
function isSixFrame(o){return ['six-frame','six_frame'].includes(o.translation_method);}
function hitVisible(h){if(h.supporting_annotation)return false;if(!active.has(h.source))return false;if(mode==='best'&&!isBest(h))return false;
  if(minScore>0&&(h.score||0)<minScore)return false;if(maxEexp!==0&&h.evalue!==null&&h.evalue>Math.pow(10,maxEexp))return false;return true;}
function featVisible(f){if(f.klass==='rRNA'||f.klass==='Host match')return true;if(mode==='best'&&f.best&&!f.best[crit])return false;return true;}
function packLanes(hits){
 const spans=hits.map(h=>{const a=h.nt_from??h.qstart,b=h.nt_to??h.qend;
  return {h,start:Math.min(a,b),end:Math.max(a,b)};}).sort((a,b)=>a.start-b.start||a.end-b.end);
 const lanes=[],out=[];
 spans.forEach(({h,start,end})=>{let lane=lanes.findIndex(last=>start>last+18);
  if(lane<0)lane=lanes.length;
  lanes[lane]=end;out.push({h,lane});});
 return {rows:out,nlanes:Math.max(1,lanes.length)};
}
function densColor(v){const t=Math.max(0,Math.min(1,v));const r=Math.round(245-165*t),g=Math.round(245-70*t),b=Math.round(245-100*t);return`rgb(${r},${g},${b})`;}

function renderAll(){if(document.getElementById('pane-table').classList.contains('on'))renderTable();
  if(document.getElementById('pane-maps').classList.contains('on'))render();}

function renderExtra(id){
  const t=EXTRA.find(x=>x.id===id); if(!t)return;
  const inp=document.querySelector('.xsearch[data-for="'+id+'"]');
  const f=(inp&&inp.value||'').toLowerCase();
  let html=`<table><thead><tr>`+t.columns.map(c=>`<th>${esc(c)}</th>`).join('')+`</tr></thead><tbody>`;
  t.rows.forEach(r=>{if(f&&!rowSearchText(t,r).includes(f))return;
    html+=`<tr>`+r.map((v,i)=>`<td>${renderExtraCell(t.columns[i],v)}</td>`).join('')+`</tr>`;});
  html+=`</tbody></table>`;
  document.getElementById('xtable-'+id).innerHTML=html;
  renderComposition(t);
}

function renderComposition(t){
  const box=document.getElementById('xchart-'+t.id);if(!box||!t.composition||!t.composition.length)return;
  const entries=t.composition,total=entries.reduce((sum,x)=>sum+x.count,0),W=760,H=260,cx=135,cy=125,r=92;
  const palette=['#33507e','#2e8b57','#c65d21','#7b5ea7','#d19a00','#208a9b','#ad3d66','#6b7280'];
  let angle=-Math.PI/2,svg=`<div class="legend-note" style="margin-bottom:6px">Contig distribution by ${esc(t.composition_label)} — counts, not abundance</div><p class="legend-note">Only contigs represented in the taxonomy table are counted. Marker selection is primarily RdRp-focused; missing segments and other undetected contigs are not included. <a href="https://urineri.github.io/rolypoly/commands/report/#caveats" target="_blank" rel="noopener noreferrer">Interpretation caveats</a></p>`+
    `<svg viewBox="0 0 ${W} ${H}" style="max-width:760px" xmlns="${SVGNS}">`;
  entries.forEach((entry,i)=>{const frac=entry.count/total,next=angle+frac*Math.PI*2,x1=cx+r*Math.cos(angle),y1=cy+r*Math.sin(angle),x2=cx+r*Math.cos(next),y2=cy+r*Math.sin(next),large=frac>.5?1:0,col=palette[i%palette.length];
    if(frac>=.999999)svg+=`<circle cx="${cx}" cy="${cy}" r="${r}" fill="${col}"/>`;
    else svg+=`<path d="M${cx},${cy} L${x1},${y1} A${r},${r} 0 ${large},1 ${x2},${y2} Z" fill="${col}"/>`;
    const ly=20+i*22;svg+=`<rect x="270" y="${ly-11}" width="12" height="12" rx="2" fill="${col}"/>`+
      `<text x="290" y="${ly}" font-size="12" fill="#374151">${esc(entry.label)} — ${entry.count} (${(frac*100).toFixed(1)}%)</text>`;angle=next;});
  svg+=`<circle cx="${cx}" cy="${cy}" r="48" fill="#fff"/><text x="${cx}" y="${cy+5}" text-anchor="middle" font-size="16" font-weight="700">${total}</text></svg>`;
  box.innerHTML=svg;
}

function renderTable(){
  const f=(document.getElementById('tblSearch').value||'').toLowerCase();let html;const exportRows=[];
  if(tblView==='contigs'){
    const columns=['contig','raw_contig_id','length','orfs','hits','best','sources','top_score','top_profile','rna','nucleic_hits'];
    html=`<table><thead><tr><th>Contig</th><th>Len</th><th>ORFs</th><th>Hits</th><th>Best (${CRIT[crit]})</th><th>Sources</th><th>Top score</th><th>Top profile</th><th>RNA</th><th>Nucl.</th><th>Sequence</th></tr></thead><tbody>`;
    contigs.forEach((c)=>{if(f&&!(c.contig+' '+(c.raw_id||'')+' '+c.top_profile).toLowerCase().includes(f))return;
      const nb=(c.n_best&&c.n_best[crit]!=null)?c.n_best[crit]:'';
      const displayId=showRawIds&&c.raw_id?c.raw_id:c.short;
      exportRows.push([c.contig,c.raw_id||'',c.length,c.n_orfs,c.n_hits,nb,c.sources.join(';'),c.best_score,c.top_profile,c.rna?'true':'false',c.nucleic?c.nucleic.length:0]);
      html+=`<tr><td><span class="cid" onclick="openContig('${c.contig}')">${esc(displayId)}</span></td>`+
        `<td>${c.length.toLocaleString()}</td><td>${c.n_orfs}</td><td>${c.n_hits}</td><td>${nb}</td>`+
        `<td>${c.sources.map(s=>`<span class="pill" style="background:${colors[s]||'#888'}">${s}</span>`).join(' ')}</td>`+
        `<td>${c.best_score}</td><td class="mono">${c.top_profile}</td><td>${c.rna?'✓':''}</td><td>${c.nucleic?c.nucleic.length:''}</td>`+
        `<td><button class="btn" onclick="showContigSequence('${c.contig}')">Show</button></td></tr>`;});
    html+=`</tbody></table>`;
    currentTableExport={columns,rows:exportRows,name:'contigs_shown.tsv'};
  }else{
    const columns=['contig','raw_contig_id','orf','source','profile','score','evalue','coverage','aa_from','aa_to','best','stage','translation_method'];
    html=`<table><thead><tr><th>Contig</th><th>ORF</th><th>Stage</th><th>Translation</th><th>Source</th><th>Profile</th><th>Score</th><th>E-value</th><th>Cov</th><th>aa span</th><th>Best</th></tr></thead><tbody>`;
    contigs.forEach((c)=>c.orfs.forEach(o=>o.hits.forEach(h=>{
      if(h.supporting_annotation)return;
      if(mode==='best'&&!isBest(h))return; if(!active.has(h.source))return;
      const hay=(c.contig+' '+h.profile+' '+h.source).toLowerCase(); if(f&&!hay.includes(f))return;
      const displayId=showRawIds&&c.raw_id?c.raw_id:c.short;
      exportRows.push([c.contig,c.raw_id||'',o.orf_id,h.source,h.profile,h.score,h.evalue,h.cov,h.aa_from,h.aa_to,isBest(h)?'true':'false',o.evidence_stage||'annotation',o.translation_method]);
      html+=`<tr><td><span class="cid" onclick="openContig('${c.contig}')">${esc(displayId)}</span></td>`+
        `<td class="mono" style="font-size:11px">${esc(o.label||o.orf_id)}</td><td>${o.evidence_stage||'annotation'}</td><td>${esc(o.translation_method||'unknown')}</td>`+
        `<td><span class="pill" style="background:${colors[h.source]||'#888'}">${h.source}</span></td>`+
        `<td class="mono">${h.profile}${h.marker_support?.length?' <small title="Also supported by marker-search">+ marker</small>':''}</td><td>${h.score}</td><td class="mono">${fmtE(h.evalue)}</td>`+
        `<td>${h.cov??'–'}</td><td class="mono">${h.aa_from}–${h.aa_to}</td><td>${isBest(h)?'✓':''}</td></tr>`;})));
    html+=`</tbody></table>`;
    currentTableExport={columns,rows:exportRows,name:'protein_hits_shown.tsv'};
  }
  document.getElementById('bigtable').innerHTML=html;
  document.getElementById('tbmeta').textContent=`${contigs.length} contigs · criterion: ${CRIT[crit]} · mode: ${mode==='best'?'best only':'all hits'}`;
}

function render(){
  const c=contigs[idx];if(!c)return;
  const hasRNA=!!c.rna, rnaOn=hasRNA&&showRNA;
  const cnuc=c.nucleic||[], nucOn=cnuc.length>0&&showNuc;
  const cmot=(c.motifs&&c.motifs.motifs)||[], motOn=cmot.length>0&&showMotif;
  document.getElementById('maptitle').textContent=showRawIds&&c.raw_id?c.raw_id:c.contig;
  const nb=(c.n_best&&c.n_best[crit]!=null)?c.n_best[crit]:0;
  let sub=`${c.length.toLocaleString()} bp · ${c.n_orfs} ${c.query_label||'ORFs'} · ${c.n_hits} hits (best ${nb}) · ${c.n_source} source(s)`;
  if(hasRNA)sub+=` · RNA ✓`; if(cnuc.length)sub+=` · ${cnuc.length} nucleic`;
  if(cmot.length)sub+=` · RdRp ${c.motifs.conformation||cmot.length}`;
  document.getElementById('mapsub').textContent=sub;

  const markerHits=c.orfs.filter(o=>o.evidence_stage==='marker-search').flatMap(o=>o.hits);
  const topMarker=markerHits.reduce((best,h)=>!best||(h.score??-Infinity)>(best.score??-Infinity)?h:best,null);
  const det=document.getElementById('details');
  let dh=`<div class="row"><span>Length</span><b>${c.length.toLocaleString()} bp</b></div>`+
   `<div class="row"><span># of predicted ORFs</span><b>${c.predicted_orf_count??'–'}</b></div>`+
   `<div class="row"><span>Top marker profile</span><b>${esc(topMarker?.profile||'–')}</b></div>`;
  if(hasRNA&&c.rna.structure){const s=c.rna.structure;
   dh+=`<div class="row"><span>RNA MFE</span><b>${s.mfe??'–'}</b></div>`+
       `<div class="row"><span>Paired</span><b>${s.paired_fraction!=null?(s.paired_fraction*100).toFixed(0)+'%':'–'}</b></div>`+
       `<div class="row"><span>GC</span><b>${s.gc!=null?(s.gc*100).toFixed(0)+'%':'–'}</b></div>`;}
  if(hasRNA&&c.rna.features.length)dh+=`<div class="row"><span>RNA features</span><b>${c.rna.features.length}</b></div>`;
  if(cnuc.length)dh+=`<div class="row"><span>Nucleic hits</span><b>${cnuc.length}</b></div>`;
  if(cmot.length)dh+=`<div class="row"><span>RdRp motifs</span><b>${c.motifs.conformation||cmot.length}</b></div>`;
  det.innerHTML=dh;

  const cnt={};Object.keys(colors).forEach(d=>cnt[d]=0);
  c.orfs.forEach(o=>o.hits.forEach(h=>{if(cnt[h.source]!==undefined&&hitVisible(h))cnt[h.source]++;}));
  Object.keys(colors).forEach(d=>{const el=document.getElementById('cnt_'+d);if(el)el.textContent=cnt[d]||'';});

  const W=Math.max(900,document.getElementById('mapholder').clientWidth||960);
  const padL=60,padR=30,padT=26,plotW=W-padL-padR,L=c.length;const x=nt=>padL+plotW*(nt/L);
  let y=padT;const bands=[];
  const frames=new Map();
  c.orfs.forEach(o=>{
   const hits=o.hits.filter(hitVisible);if(!hits.length)return;
   const frame=o.frame||((o.strand===-1)?-((L-o.end)%3+1):((o.start-1)%3+1));
   if(!frames.has(frame))frames.set(frame,{frame,orfs:[],hits:[]});
   const group=frames.get(frame);
   if(!isSixFrame(o)&&o.translation_method!=='input_protein'&&!group.orfs.some(g=>g.orf_id===o.orf_id&&g.start===o.start&&g.end===o.end))group.orfs.push(o);
   group.hits.push(...hits.map(h=>({...h,query_id:o.orf_id,frame})));
  });
  [...frames.values()].sort((a,b)=>(a.frame<0)-(b.frame<0)||Math.abs(a.frame)-Math.abs(b.frame)).forEach(group=>{
   const genes=packLanes(group.orfs.map(o=>({...o,nt_from:o.start,nt_to:o.end})));
   const domains=packLanes(group.hits);
   const geneH=group.orfs.length?genes.nlanes*26:0;
   bands.push({...group,genes,rows:domains.rows,y0:y,geneH,laneH:18});
   y+=20+geneH+domains.nlanes*18+18;
  });
  let rnaY=y,rnaH=0;
  if(rnaOn){const hs=!!c.rna.structure,hf=c.rna.features.length>0;rnaH=18+(hs?20:0)+(hf?packLanes(c.rna.features.filter(featVisible).map(f=>({...f,nt_from:f.start,nt_to:f.end}))).nlanes*18:0);y+=rnaH+16;}
  let nucY=y;
  if(nucOn){const {nlanes}=packLanes(cnuc);y+=18+nlanes*16+16;}
  let motY=y;
  if(motOn){const {nlanes}=packLanes(cmot);y+=18+nlanes*15+16;}
  const H=y+20;
  let s=`<svg viewBox="0 0 ${W} ${H}" xmlns="${SVGNS}"><rect width="${W}" height="${H}" fill="#fff"/>`;
  s+=`<line x1="${padL}" y1="16" x2="${padL+plotW}" y2="16" stroke="#c9ced8"/>`;
  for(let i=0;i<=8;i++){const p=Math.round(L*i/8),px=x(p);
   s+=`<line x1="${px}" y1="12" x2="${px}" y2="16" stroke="#9aa2b1"/>`;
   s+=`<text x="${px}" y="9" font-size="9" fill="#8a92a3" text-anchor="middle">${p.toLocaleString()}</text>`;}
  bands.forEach(b=>{
   const label='rf'+(b.frame>0?'+':'')+b.frame;
   s+=`<line x1="${padL}" y1="${b.y0}" x2="${padL+plotW}" y2="${b.y0}" stroke="#e5e7eb"/>`;
   s+=`<text x="8" y="${b.y0+14}" font-size="12" font-weight="600" fill="#4a5266"><title>Reading frame</title>${label}</text>`;
   b.genes.rows.forEach(({h:o,lane})=>{
    const ay=b.y0+18+lane*26,xa=x(o.start),xb=x(o.end),hh=20;let path;
    if(o.strand===-1){const t=Math.min(xb,xa+10);path=`M${xb},${ay} L${t},${ay} L${xa},${ay+hh/2} L${t},${ay+hh} L${xb},${ay+hh} Z`;}
    else{const t=Math.max(xa,xb-10);path=`M${xa},${ay} L${t},${ay} L${xb},${ay+hh/2} L${t},${ay+hh} L${xa},${ay+hh} Z`;}
    s+=`<path class="gene" d="${path}" fill="#dfe4ec" stroke="#aeb6c4"><title>${esc(o.orf_id)} — ${esc(o.original_header||o.orf_id)}</title></path>`;
    s+=`<text x="${(xa+xb)/2}" y="${ay+14}" font-size="10" fill="#4a5266" text-anchor="middle">${esc(o.label||o.orf_id)} · ${o.qlen||'?'} aa</text>`;
   });
   b.rows.forEach(({h,lane})=>{const dy=b.y0+18+b.geneH+lane*b.laneH,xf=x(h.nt_from),xt=x(h.nt_to),w=Math.max(3,xt-xf),col=colors[h.source]||'#888';
    const meta=JSON.stringify(h).replace(/"/g,'&quot;');const op=(mode==='all'&&!isBest(h))?0.4:0.9;
    s+=`<rect class="dom" data-m="${meta}" x="${xf}" y="${dy}" width="${w}" height="14" rx="2" fill="${col}" fill-opacity="${op}" stroke="${col}"/>`;
    if(w>44){const mx=Math.floor(w/6);const lbl=h.profile.length>mx?h.profile.slice(0,mx)+'…':h.profile;
     s+=`<text x="${xf+4}" y="${dy+10}" font-size="9.5" fill="#fff" pointer-events="none">${esc(lbl)}</text>`;}
   });
  });
  if(rnaOn){let ry=rnaY;
   s+=`<line x1="${padL}" y1="${ry}" x2="${padL+plotW}" y2="${ry}" stroke="#e5e7eb"/>`;
   s+=`<text x="${padL}" y="${ry+13}" font-size="10.5" fill="#6b7280" font-weight="600">RNA / QC warnings</text>`;ry+=18;
   const R=c.rna;
   if(R.structure){const st=R.structure,bins=st.density;const spanFrom=x(st.start||1),spanTo=x(st.end||L),spanW=Math.max(1,spanTo-spanFrom),cw=spanW/bins.length;
    for(let i=0;i<bins.length;i++){const meta=JSON.stringify({kind:'dens',v:bins[i],
      nt_from:Math.round((st.start||1)+st.len*i/bins.length),nt_to:Math.round((st.start||1)+st.len*(i+1)/bins.length),
      mfe:st.mfe,pf:st.paired_fraction,gc:st.gc,src:st.source}).replace(/"/g,'&quot;');
     s+=`<rect class="dens" data-m="${meta}" x="${spanFrom+i*cw}" y="${ry}" width="${Math.ceil(cw)}" height="14" fill="${densColor(bins[i])}"/>`;}
    s+=`<rect x="${spanFrom}" y="${ry}" width="${spanW}" height="14" fill="none" stroke="#cfd6e0"/>`;
    s+=`<text x="${Math.min(spanTo+4,W-70)}" y="${ry+11}" font-size="9" fill="#8a92a3">pairing density</text>`;ry+=20;}
   if(R.features.length){packLanes(R.features.filter(featVisible).map(fe=>({...fe,nt_from:fe.start,nt_to:fe.end}))).rows.forEach(({h:fe,lane})=>{if(fe.start==null||fe.end==null)return;const fy=ry+lane*18;
     const xf=x(fe.start),xt=x(fe.end),w=Math.max(4,xt-xf),col=rnaColors[fe.klass]||rnaColors.other||'#7F7F7F';
     const meta=JSON.stringify(Object.assign({kind:'feat'},fe)).replace(/"/g,'&quot;');
     const op=(mode==='all'&&fe.best&&!fe.best[crit])?0.4:0.9;
     s+=`<rect class="rnafeat" data-m="${meta}" x="${xf}" y="${fy}" width="${w}" height="13" rx="3" fill="${col}" fill-opacity="${op}" stroke="${col}"/>`;
     if(w>40)s+=`<text x="${xf+3}" y="${fy+10}" font-size="9" fill="#fff" pointer-events="none">${fe.klass}</text>`;});}
  }
  if(nucOn){let ny=nucY;
   s+=`<line x1="${padL}" y1="${ny}" x2="${padL+plotW}" y2="${ny}" stroke="#e5e7eb"/>`;
   s+=`<text x="${padL}" y="${ny+13}" font-size="10.5" fill="#6b7280" font-weight="600">Nucleic</text>`;ny+=18;
   const {rows}=packLanes(cnuc);
   rows.forEach(({h,lane})=>{const dy=ny+lane*16,xf=x(Math.min(h.qstart,h.qend)),xt=x(Math.max(h.qstart,h.qend)),w=Math.max(4,xt-xf),col=nucColors[h.source]||nucColors.other||'#6b7280';
     const meta=JSON.stringify(Object.assign({kind:'nuc'},h)).replace(/"/g,'&quot;');
     s+=`<rect class="nuc" data-m="${meta}" x="${xf}" y="${dy}" width="${w}" height="12" rx="2" fill="${col}" fill-opacity="0.85" stroke="${col}"/>`;
     if(w>60){const lbl=(h.target||'').slice(0,Math.floor(w/6));s+=`<text x="${xf+3}" y="${dy+9}" font-size="8.5" fill="#fff" pointer-events="none">${esc(lbl)}</text>`;}});
  }
  if(motOn){let my=motY;
   s+=`<line x1="${padL}" y1="${my}" x2="${padL+plotW}" y2="${my}" stroke="#e5e7eb"/>`;
   s+=`<text x="${padL}" y="${my+13}" font-size="10.5" fill="#6b7280" font-weight="600">RdRp motifs</text>`;my+=18;
   // Small blocks per catalytic motif (A/B/C/D...), coloured by letter; motifs are
   // short so we widen them a touch to stay clickable/labelled.
   const {rows}=packLanes(cmot.filter(m=>!m.nested).map(m=>Object.assign({},m,{nt_from:motifSpan(m)[0],nt_to:motifSpan(m)[1],_m:m})));
   rows.forEach(({h,lane})=>{const m=h._m,dy=my+lane*15,xf=x(h.nt_from),xt=x(h.nt_to),w=Math.max(6,xt-xf),col=motifColors[m.letter]||motifColors.other||'#7F7F7F';
     const meta=JSON.stringify(Object.assign({kind:'motif'},m)).replace(/"/g,'&quot;');
     const ranges=m.core_nt_ranges||[];
     // Broad span drawn light; the narrow core range(s) sit inside it, solid.
     s+=`<rect class="motif" data-m="${meta}" x="${xf}" y="${dy}" width="${w}" height="12" rx="2" fill="${col}" fill-opacity="${ranges.length?0.3:0.9}" stroke="${col}"/>`;
     ranges.forEach(r=>{const cf=x(r[0]),cw=Math.max(5,x(r[1])-cf);s+=`<rect x="${cf}" y="${dy}" width="${cw}" height="12" rx="2" fill="${col}" fill-opacity="0.95" pointer-events="none"/>`;});
     const lab=ranges.length?x(ranges[0][0])+Math.max(5,x(ranges[0][1])-x(ranges[0][0]))/2:xf+w/2;
     s+=`<text x="${lab-3}" y="${dy+9.5}" font-size="9" fill="#fff" pointer-events="none">${esc(m.letter)}</text>`;});
  }
  s+=`</svg>`;
  document.getElementById('mapholder').innerHTML=s;

  document.querySelectorAll('rect.dom').forEach(el=>{el.style.cursor='pointer';
   el.addEventListener('mousemove',ev=>{const m=JSON.parse(el.getAttribute('data-m').replace(/&quot;/g,'"'));
    let html=`<b>${m.profile}</b>`+(m.acc?` <span class="k">(${m.acc})</span>`:'')+
     (m.best&&m.best[crit]?` <span class="pill" style="background:#2e8b57">best·${CRIT[crit]}</span>`:'')+
     `<br><span class="pill" style="background:${colors[m.source]||'#888'}">${m.source}</span>`+
     `<br><span class="k">E</span> ${fmtE(m.evalue)} · <span class="k">score</span> ${m.score} · <span class="k">len</span> ${m.ali_len??'–'} · <span class="k">cov</span> ${m.cov}`+
     `<br><span class="k">Reference</span> ${referenceSpan(m)} · <span class="k">aa</span> ${m.aa_from}–${m.aa_to} · <span class="k">nt</span> ${(m.nt_from||0).toLocaleString()}–${(m.nt_to||0).toLocaleString()}`;
    if(m.query_id)html+=`<br><span class="k">Query</span> ${esc(m.query_id)} · rf${m.frame>0?'+':''}${m.frame}`;
    if(m.desc)html+=`<br><span class="k">${m.desc}</span>`;
    if(m.aln)html+=`<span class="k" style="display:block;margin-top:4px">aligned region:</span><span class="aln">${m.aln}</span>`;
    showTip(html,ev.clientX,ev.clientY);});
   el.addEventListener('mouseleave',hideTip);});
  document.querySelectorAll('rect.dens').forEach(el=>{el.addEventListener('mousemove',ev=>{
    const m=JSON.parse(el.getAttribute('data-m').replace(/&quot;/g,'"'));
    showTip(`<b>RNA secondary structure</b> <span class="k">(${m.src})</span>`+
     `<br><span class="k">window</span> nt ${m.nt_from.toLocaleString()}–${m.nt_to.toLocaleString()}`+
     `<br><span class="k">paired in window</span> ${(m.v*100).toFixed(0)}%`+
     `<br><span class="k">contig MFE</span> ${m.mfe??'–'} · <span class="k">paired</span> ${m.pf!=null?(m.pf*100).toFixed(0)+'%':'–'} · <span class="k">GC</span> ${m.gc!=null?(m.gc*100).toFixed(0)+'%':'–'}`,ev.clientX,ev.clientY);});
   el.addEventListener('mouseleave',hideTip);});
  document.querySelectorAll('rect.rnafeat').forEach(el=>{el.style.cursor='pointer';
   el.addEventListener('mousemove',ev=>{const m=JSON.parse(el.getAttribute('data-m').replace(/&quot;/g,'"'));
    let html=`<b>${m.klass}</b> <span class="k">(${m.type})</span>`+(m.profile?` ${m.profile}`:'')+
     (m.best&&m.best[crit]?` <span class="pill" style="background:#2e8b57">best·${CRIT[crit]}</span>`:'')+
     `<br><span class="k">source</span> ${m.source} · <span class="k">strand</span> ${m.strand||'?'}`+
     `<br><span class="k">nt</span> ${(m.start||0).toLocaleString()}–${(m.end||0).toLocaleString()} · <span class="k">score</span> ${m.score??'–'} · <span class="k">E</span> ${fmtE(m.evalue)}`;
    if(m.note)html+=`<br><span class="k">${esc(m.note)}</span>`;if(m.dbn)html+=`<span class="aln">${m.dbn}</span>`;
    showTip(html,ev.clientX,ev.clientY);});
   el.addEventListener('mouseleave',hideTip);});
  document.querySelectorAll('rect.nuc').forEach(el=>{el.style.cursor='pointer';
   el.addEventListener('mousemove',ev=>{const m=JSON.parse(el.getAttribute('data-m').replace(/&quot;/g,'"'));
    showTip(`<b>${esc(m.target)}</b>`+
     `<br><span class="pill" style="background:${nucColors[m.source]||'#6b7280'}">${m.source}</span>`+
     `<br><span class="k">identity</span> ${m.pident}% · <span class="k">score</span> ${m.score} · <span class="k">E</span> ${fmtE(m.evalue)} · <span class="k">strand</span> ${m.strand||'?'}`+
     `<br><span class="k">contig</span> ${m.qstart.toLocaleString()}–${m.qend.toLocaleString()} · <span class="k">target</span> ${m.tstart.toLocaleString()}–${m.tend.toLocaleString()}`+
     `<br><span class="k">qcov</span> ${(m.qcov*100).toFixed(0)}% · <span class="k">tcov</span> ${(m.tcov*100).toFixed(0)}%`,ev.clientX,ev.clientY);});
   el.addEventListener('mouseleave',hideTip);});
  document.querySelectorAll('rect.motif').forEach(el=>{el.style.cursor='pointer';
   el.addEventListener('mousemove',ev=>{const m=JSON.parse(el.getAttribute('data-m').replace(/&quot;/g,'"'));showTip(motifPopup(m),ev.clientX,ev.clientY);});
   el.addEventListener('mouseleave',hideTip);});

  const allh=[];c.orfs.forEach(o=>o.hits.forEach(h=>{if(hitVisible(h))allh.push({h,o});}));
  allh.sort((a,b)=>(b.h.score||0)-(a.h.score||0));
  const hitColumns=['contig','orf','source','profile','score','evalue','coverage','alignment_length','aa_from','aa_to','best','description','reference_start','reference_end','reference_length','stage','translation_method','nt_start','nt_end','strand','frame'];
  currentMapExport={columns:hitColumns,rows:allh.map(({h,o})=>[c.contig,o.orf_id,h.source,h.profile,h.score,h.evalue,h.cov,h.ali_len,h.aa_from,h.aa_to,isBest(h)?'true':'false',h.desc||'',h.hmm_from,h.hmm_to,h.hmm_len,o.evidence_stage||'annotation',o.translation_method,h.nt_from,h.nt_to,o.strand,o.frame]),name:safeName(c.contig)+'_hits_shown.tsv'};
  let t=`<div class="exportbar"><button onclick="exportMapTable()">Export shown hits TSV</button><details><summary>Original files</summary>${sourceLinks('protein')}${sourceLinks('rna')}${sourceLinks('motif')}</details></div>`+
    `<table><thead><tr><th>ORF / frame ID</th><th>Stage</th><th>Translation</th><th>Source</th><th>Profile</th><th>Score</th><th>E-value</th><th>Cov</th><th>Len</th><th>aa span</th><th>Reference span</th><th>Best</th><th>Description</th></tr></thead><tbody>`;
  allh.forEach(({h,o})=>{t+=`<tr><td class="mono" title="${escAttr(o.orf_id)}">${esc(o.label||o.orf_id)}</td><td>${o.evidence_stage||'annotation'}</td><td>${esc(o.translation_method||'unknown')}</td><td><span class="pill" style="background:${colors[h.source]||'#888'}">${h.source}</span></td>`+
   `<td class="mono">${h.profile}${h.marker_support?.length?' <small title="Also supported by marker-search">+ marker</small>':''}</td><td>${h.score}</td><td class="mono">${fmtE(h.evalue)}</td><td>${h.cov??'–'}</td>`+
   `<td>${h.ali_len??'–'}</td><td class="mono">${h.aa_from}–${h.aa_to}</td><td title="${escAttr(referenceStatus(h))}">${referenceSpan(h)}</td><td>${isBest(h)?'✓':''}</td>`+
   `<td style="max-width:300px">${h.desc?h.desc:'<span style="color:#9aa2b1">—</span>'}</td></tr>`;});
  t+=`</tbody></table>`;
  const supporting=c.orfs.flatMap(o=>o.hits.filter(h=>h.supporting_annotation).map(h=>({o,h})));
  if(supporting.length){t+=`<details><summary title="Original marker hits covered by an annotation of the same profile and reading phase">Supporting evidence (${supporting.length})</summary><table><thead><tr><th>Query</th><th>Supports</th><th>Source</th><th>Profile</th><th>Score</th><th>E-value</th></tr></thead><tbody>`;
   supporting.forEach(({o,h})=>{t+=`<tr><td>${esc(o.orf_id)}</td><td>${esc(h.supporting_annotation)}</td><td>${esc(h.source)}</td><td>${esc(h.profile)}</td><td>${h.score}</td><td>${fmtE(h.evalue)}</td></tr>`;});
   t+=`</tbody></table></details>`;}
  if(c.rna&&c.rna.features.length){t+=`<h2 style="margin-top:14px">RNA features</h2><table><thead><tr><th>Class</th><th>Source</th><th>nt span</th><th>Score</th><th>Best</th><th>Profile / note</th></tr></thead><tbody>`;
   c.rna.features.forEach(fe=>{t+=`<tr><td><span class="pill" style="background:${rnaColors[fe.klass]||'#7F7F7F'}">${fe.klass}</span></td>`+
     `<td>${fe.source}</td><td class="mono">${(fe.start||0).toLocaleString()}–${(fe.end||0).toLocaleString()}</td>`+
     `<td>${fe.score??'–'}</td><td>${fe.best&&fe.best[crit]?'✓':''}</td><td>${esc([fe.profile,fe.note].filter(Boolean).join(' · '))}</td></tr>`;});
   t+=`</tbody></table>`;}
  if(cnuc.length){t+=`<h2 style="margin-top:14px">Nucleic hits</h2><table><thead><tr><th>Source</th><th>Target</th><th>%id</th><th>Score</th><th>E</th><th>contig span</th><th>strand</th></tr></thead><tbody>`;
   cnuc.forEach(h=>{t+=`<tr><td><span class="pill" style="background:${nucColors[h.source]||'#6b7280'}">${h.source}</span></td>`+
     `<td>${esc(h.target)}</td><td>${h.pident}</td><td>${h.score}</td><td class="mono">${fmtE(h.evalue)}</td>`+
     `<td class="mono">${h.qstart.toLocaleString()}–${h.qend.toLocaleString()}</td><td>${h.strand||''}</td></tr>`;});
   t+=`</tbody></table>`;}
  if(cmot.length){t+=`<h2 style="margin-top:14px">RdRp motifs${c.motifs.conformation?' ('+esc(c.motifs.conformation)+')':''} <a class="k" style="font-size:11px;font-weight:400" href="https://urineri.github.io/rolypoly/commands/report/#motif-placement-beyond-a-b-and-c" target="_blank" rel="noopener noreferrer" title="Only motifs A, B and C are usually placed reliably from sequence alone">caveat ↗</a></h2>`+
     `<table><thead><tr><th>Motif</th><th>Frame</th><th>nt span</th><th>Core nt</th><th>Profile</th><th>Score</th><th>E</th><th>Profiles</th><th>Residues (core in green)</th></tr></thead><tbody>`;
   cmot.forEach(m=>{const sp=motifSpan(m);t+=`<tr><td><span class="pill" style="background:${motifColors[m.letter]||'#7F7F7F'}">${esc(m.letter)}</span></td>`+
     `<td>${fmtFrame(m.frame)}</td><td class="mono">${fmtNt(sp[0],sp[1])}</td><td class="mono">${motifCoreText(m)||'–'}</td>`+
     `<td class="mono" style="font-size:11px">${esc(m.profile||'')}${m.narrow_profiles&&m.narrow_profiles.length?'<br>core: '+esc(m.narrow_profiles[0]):''}${m.conflicts_with?'<br>overlaps stronger motif '+esc(m.conflicts_with)+' (hidden on map)':''}${m.nested&&!m.conflicts_with?'<br>drawn as core of the broad motif':''}</td>`+
     `<td>${fmtScore(m.score)}</td><td class="mono">${fmtE(m.evalue)}</td><td>${(m.support_count||1)+((m.narrow_profiles||[]).length)}</td>`+
     `<td><span class="mseq">${motifSeqHtml(m)}</span></td></tr>`;});
   t+=`</tbody></table>`;}
  document.getElementById('tablebox').innerHTML=t;
}

function renderNucleic(){
  const f=(document.getElementById('nucSearch').value||'').toLowerCase();
  const columns=['contig','source','target','pident','score','evalue','qstart','qend','tstart','tend','qcov','tcov','strand'],rows=[];
  let t=`<table><thead><tr><th>Contig</th><th>Source</th><th>Target</th><th>%id</th><th>Score</th><th>E-value</th><th>contig span</th><th>target span</th><th>qcov</th><th>strand</th><th>Sequence</th></tr></thead><tbody>`;
  NUCLEIC.forEach(h=>{const c=contigById.get(String(h.contig)),displayId=showRawIds&&c&&c.raw_id?c.raw_id:h.contig;
    const hay=(h.contig+' '+(c&&c.raw_id||'')+' '+h.target+' '+h.source).toLowerCase();if(f&&!hay.includes(f))return;
    rows.push([h.contig,h.source,h.target,h.pident,h.score,h.evalue,h.qstart,h.qend,h.tstart,h.tend,h.qcov,h.tcov,h.strand||'']);
    const link=hasMaps&&c?`<span class="cid" onclick="openContig('${h.contig}')">${esc(displayId)}</span>`:esc(displayId);
    t+=`<tr><td>${link}</td><td><span class="pill" style="background:${nucColors[h.source]||'#6b7280'}">${h.source}</span></td>`+
      `<td>${esc(h.target)}</td><td>${h.pident}</td><td>${h.score}</td><td class="mono">${fmtE(h.evalue)}</td>`+
      `<td class="mono">${h.qstart.toLocaleString()}–${h.qend.toLocaleString()}</td>`+
      `<td class="mono">${h.tstart.toLocaleString()}–${h.tend.toLocaleString()}</td>`+
      `<td>${(h.qcov*100).toFixed(0)}%</td><td>${h.strand||''}</td>`+
      `<td><button class="btn" onclick="showContigSequence('${h.contig}')">Show query</button></td></tr>`;});
  t+=`</tbody></table>`;
  document.getElementById('nuctable').innerHTML=t;
  currentNucleicExport={columns,rows};
}

function renderStats(){
  if(!STATS){document.getElementById('statsbox').innerHTML='';return;}
  let html='';
  const assemblies=STATS.assembly_sources||[];
  if(assemblies.length){
    html+=`<div class="card"><h2>Assembly / contig populations</h2>`+
      `<div class="legend-note">Sorted by contig count (largest first). Each row describes its own source, not confirmed viral genomes. Missing stages are omitted; aliases may describe unchanged populations.</div>`+
      `<table id="assemblyStatsTable"><thead><tr><th>Step / assembly source</th><th>Source artifact</th><th>Contigs</th><th>Total bp</th><th>N50 (bp)</th><th>Minimum (bp)</th><th>Maximum (bp)</th><th>Mean (bp)</th></tr></thead><tbody>`;
    assemblies.forEach(s=>{
      const value=key=>s[key]!=null?s[key].toLocaleString():s.state==='unavailable'?'Unavailable':'N/A - empty population';
      html+=`<tr><td>${esc(s.name)}</td><td class="mono">${esc(s.source)}${s.note?'<div class="legend-note">'+esc(s.note)+'</div>':''}</td>`+
        `<td>${value('n_contigs')}</td><td>${value('total_bp')}</td><td>${value('n50')}</td>`+
        `<td>${value('min')}</td><td>${value('max')}</td><td>${value('mean')}</td></tr>`;
    });
    html+=`</tbody></table></div>`;
  }
  const mg=STATS.merge||null;
  if((STATS.reads&&STATS.reads.length)||(mg&&mg.pct!=null)){
    html+=`<div class="card"><h2>Read filtering (per step)</h2>`;
    if(mg&&mg.pct!=null){
      const joined=mg.joined!=null?`, ~ ${mg.joined.toLocaleString()} joined`:'';
      html+=`<div style="margin-bottom:10px;font-size:14px"><b>${mg.pct.toFixed(1)}%</b> reads merged (bbmerge${joined})</div>`;
    }
    if(STATS.reads&&STATS.reads.length){
      html+=`<table><thead><tr><th>Step</th><th>Reads in</th><th>Removed</th><th>Removed %</th><th>Kept</th><th>Kept %</th></tr></thead><tbody>`;
      STATS.reads.forEach(r=>{html+=`<tr><td>${r.step}</td><td>${r.total!=null?r.total.toLocaleString():'–'}</td>`+
        `<td>${r.matched!=null?r.matched.toLocaleString():'–'}</td><td>${r.pct||'–'}</td>`+
        `<td>${r.kept!=null?r.kept.toLocaleString():'–'}</td><td>${r.kept_pct!=null?r.kept_pct.toFixed(1)+'%':'–'}</td></tr>`;});
      html+=`</tbody></table>`;
    }
    html+=`</div>`;
  }
  if(STATS.adapters&&STATS.adapters.length){
    html+=`<div class="card"><h2>Discovered adapters (bbmerge)</h2><table><thead><tr><th>Name</th><th>Sequence</th></tr></thead><tbody>`;
    STATS.adapters.forEach(ad=>{html+=`<tr><td>${esc(ad.name)}</td><td class="mono" style="font-size:11px;word-break:break-all">${esc(ad.sequence)}</td></tr>`;});
    html+=`</tbody></table></div>`;
  }
  const dom=STATS.rrna_domain||{};
  if(STATS.rrna_top&&STATS.rrna_top.length){
    html+=`<div class="card"><h2>Top rRNA matches (decontamination)</h2>`;
    if(dom.eukaryotic!=null||dom.prokaryotic!=null){
      html+=`<div class="statcards" style="margin-bottom:10px">`+
        `<div class="statcard"><div class="v">${(dom.eukaryotic||0).toFixed(1)}%</div><div class="l">eukaryotic</div></div>`+
        `<div class="statcard"><div class="v">${(dom.prokaryotic||0).toFixed(1)}%</div><div class="l">prokaryotic</div></div>`+
        `<div class="statcard"><div class="v">${(dom.unknown||0).toFixed(1)}%</div><div class="l">unknown</div></div></div>`;
    }
    const hasNames=STATS.rrna_top.some(r=>r.query_name);
    html+=`<table><thead><tr><th>taxid</th>${hasNames?'<th>organism</th>':''}<th>subunit</th><th>domain</th><th>rRNA type</th><th>reads</th><th>%</th>${hasNames?'<th>rel.</th><th>assembly</th>':''}</tr></thead><tbody>`;
    STATS.rrna_top.forEach(r=>{html+=`<tr><td class="mono">${r.taxid??'–'}</td>`+
      (hasNames?`<td>${esc(r.query_name||'')}</td>`:'')+
      `<td>${r.subunit}</td><td>${r.domain}</td><td class="mono" style="font-size:11px">${esc(r.rrna_type||'')}</td>`+
      `<td>${r.reads}</td><td>${r.pct}</td>`+
      (hasNames?`<td>${r.relationship||''}</td><td>${r.assembly_level||''}</td>`:'')+`</tr>`;});
    html+=`</tbody></table></div>`;
  }
  if(STATS.falco&&STATS.falco.length){
    // Per-module PASS/WARN/FAIL as labelled coloured tags (so each test's status
    // is actually readable, not a single anonymous colour bar).
    const tag=(m,v)=>{const c=v==='PASS'?'#2E8B57':(v==='WARN'?'#CCB974':'#C44E52');
      return `<span class="pill" style="background:${c};margin:1px" title="${v}">${esc(m)}</span>`;};
    html+=`<div class="card"><h2>Read QC (falco)</h2>`;
    STATS.falco.forEach((fq,i)=>{
      html+=`<div style="margin-bottom:6px"><b class="mono" style="font-size:12px">${esc(fq.file)}</b> — `+
        `${fq.total_sequences!=null?fq.total_sequences.toLocaleString():'?'} seqs, `+
        `${esc(fq.total_bases||'?')}, GC ${fq.gc!=null?fq.gc:'?'}%, length ${esc(fq.length||'?')}</div>`;
      html+=`<div style="margin-bottom:6px">`+
        Object.entries(fq.flags||{}).map(([m,v])=>tag(m,v)).join('')+`</div>`;
      // Embed the full falco HTML report in an iframe when we captured it.
      // Falco's in-report navigation uses bare fragment links (href="#module").
      // Inside a srcdoc iframe those resolve against the *parent* page URL, so a
      // click would reload the whole report page into the iframe. Inject a tiny
      // click-interceptor that turns fragment links into in-iframe scrolls, and
      // a <base target="_self"> so nothing escapes to the parent.
      if(fq.report_html){
        const guard='<base target="_self">'+
          '<script>document.addEventListener("click",function(e){'+
          'var a=e.target.closest&&e.target.closest(\'a[href^="#"]\');if(!a)return;'+
          'e.preventDefault();var el=document.getElementById(decodeURIComponent(a.getAttribute("href").slice(1)));'+
          'if(el)el.scrollIntoView();},true);<\/script>';
        const doc=/<head[^>]*>/i.test(fq.report_html)
          ? fq.report_html.replace(/<head[^>]*>/i, m=>m+guard)
          : guard+fq.report_html;
        html+=`<iframe sandbox="allow-scripts allow-same-origin" `+
          `style="width:100%;height:520px;border:1px solid var(--line);border-radius:8px;margin-bottom:14px" `+
          `srcdoc="${doc.replace(/"/g,'&quot;')}"></iframe>`;
      }
    });
    html+=`</div>`;
  }
  if(STATS.files&&STATS.files.length){
    // Point #5: show a real % merged (from bbmerge) in the merged column when known.
    const mergedPct=(mg&&mg.pct!=null)?`${mg.pct.toFixed(1)}%`:null;
    html+=`<div class="card"><h2>Intermediate files</h2><table><thead><tr><th>Step</th><th>Type</th><th>Size</th><th>Merged</th></tr></thead><tbody>`;
    STATS.files.forEach(fr=>{const cell=fr.merged?(mergedPct||'✓'):'';
      html+=`<tr><td>${fr.step}</td><td>${fr.type}</td><td>${fmtBytes(fr.size)}</td><td>${cell}</td></tr>`;});
    html+=`</tbody></table></div>`;
  }
  document.getElementById('statsbox').innerHTML=html||'<div class="card">No run statistics found.</div>';
}

addEventListener('resize',()=>{if(document.getElementById('pane-maps').classList.contains('on'))render();});
let startTab=DATA.initial_tab;
const available=TABS.map(t=>t[0]);
if(!available.includes(startTab))startTab=available[0]||"table";
showTab(startTab);
</script>
</body></html>
"""
