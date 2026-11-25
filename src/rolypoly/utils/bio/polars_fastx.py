"""
polars plugins and functions for GFF3 and FASTA/FASTQ files.
The schema utilities are msotly for annotation data.
TODO: check the coordinate system for GFF3 is 1-based (if not then shift all coordinates by 1)
TODO: Add write functions for GFF3 and FASTA/FASTQ files (partially done see frame_to_fastx).

"""

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Union

import polars as pl
from needletail import parse_fastx_file
from polars.io.plugins import register_io_source


# TODO: drop all map_elements and use polars native fucntions.
# Register custom expressions for sequence analysis
@pl.api.register_expr_namespace("seq")
class SequenceExpr:
    def __init__(self, expr: pl.Expr):
        self._expr = expr

    def gc_content(self) -> pl.Expr:
        """Calculate GC content of sequence"""
        return (
            self._expr.str.count_matches("G|g")
            + self._expr.str.count_matches("C|c")
        ) / self._expr.str.len_chars()

    def n_count(self) -> pl.Expr:
        """Count N's in sequence"""
        return self._expr.str.count_matches("N|n")

    def length(self) -> pl.Expr:
        """Get sequence length"""
        # return self._expr.str.len_chars().cast(pl.Int64)
        return self._expr.str.len_bytes().cast(
            pl.Int64
        )  # len_bytes is faster than len_chars but assumes to be 1 byte per letter assumes str is ASCII.

    def codon_usage(self) -> pl.Expr:
        """Calculate codon usage frequencies"""

        def calc_codons(seq: str) -> dict:
            codons = defaultdict(int)
            for i in range(0, len(seq) - 2, 3):
                codon = seq[i : i + 3].upper()
                if "N" not in codon:
                    codons[codon] += 1
            total = sum(codons.values())
            return (
                {k: v / total for k, v in codons.items()} if total > 0 else {}
            )

        return self._expr.map_elements(calc_codons, return_dtype=pl.Struct)

    def generate_hash(self, length: int = 32) -> pl.Expr:
        """Generate a hash for a sequence"""
        import hashlib

        def hash(seq: str) -> str:
            return hashlib.md5(seq.encode()).hexdigest()[:length]

        return self._expr.map_elements(hash, return_dtype=pl.String)

    def avg_quality(self) -> pl.Expr:
        """Calculate the mean PHRED quality score for a FASTQ read."""
        return (
            self._expr.str.encode("hex")
            .str.extract_all(r"[0-9a-f]{2}")
            .list.eval(pl.element().str.to_integer(base=16) - 33)
            .list.mean()
        )


@pl.api.register_lazyframe_namespace("from_fastx")
def from_fastx_lazy(input_file: Union[str, Path]) -> pl.LazyFrame:
    """Scan a FASTA/FASTQ file into a lazy polars DataFrame.

    This function extends polars with the ability to lazily read FASTA/FASTQ files.
    It can be used directly as pl.LazyFrame.fastx.scan("sequences.fasta").

    Args:
        path (Union[str, Path]): Path to the FASTA/FASTQ file
        batch_size (int, optional): Number of records to read per batch. Defaults to 512.

    Returns:
        pl.LazyFrame: Lazy DataFrame with columns:
            - header: Sequence headers (str)
            - sequence: Sequences (str) # TODO: maybe somehow move to largeutf8?
            - quality: Quality scores (only for FASTQ)
    """
    reader = parse_fastx_file(input_file)
    has_quality = True if next(reader).is_fastq() else False

    if has_quality:
        schema = pl.Schema(
            {"header": pl.String, "sequence": pl.String, "quality": pl.String}
        )
    else:
        schema = pl.Schema({"header": pl.String, "sequence": pl.String})

    def source_generator(
        with_columns: Optional[list],
        predicate: Optional[pl.Expr],
        n_rows: Optional[int],
        batch_size: Optional[int],
    ) -> Iterator[pl.LazyFrame]:
        if batch_size is None:
            batch_size = 512

        reader = parse_fastx_file(input_file)
        # print (n_rows)
        # print ("here")
        while n_rows is None or n_rows > 0:
            if n_rows is not None:
                batch_size = min(batch_size, n_rows)
            rows = []
            for _ in range(batch_size):
                try:
                    record = next(reader)
                    row = [record.id, record.seq]  # , record.qual]
                    if has_quality:
                        row.append(record.qual)
                except StopIteration:
                    n_rows = 0
                    break
                rows.append(row)
            df = pl.from_records(rows, schema=schema, orient="row")
            # print (df.shape)
            if n_rows:
                n_rows -= df.height
            if with_columns is not None:
                df = df.select(with_columns)
            if predicate is not None:
                df = df.filter(predicate)
            yield df

    return register_io_source(io_source=source_generator, schema=schema)


@pl.api.register_dataframe_namespace("from_fastx")
def from_fastx_eager(file: Union[str, Path]) -> pl.DataFrame:
    return pl.LazyFrame.from_fastx(file).collect()


@pl.api.register_lazyframe_namespace("from_gff")
def from_gff_lazy(input_file: Union[str, Path]) -> pl.LazyFrame:
    """Scan a gff(3) file into a lazy polars DataFrame.

    Args:
        path (Union[str, Path]): Path to the FASTA/FASTQ file

    Returns:
        pl.LazyFrame: Lazy DataFrame with columns as gff3 specs.
    """

    schema = pl.Schema(
        [
            ("seqid", pl.String),
            ("source", pl.String),
            ("type", pl.String),
            ("start", pl.UInt32),
            ("end", pl.UInt32),
            ("score", pl.Float32),
            ("strand", pl.String),
            ("phase", pl.UInt32),
            ("attributes", pl.String),
        ]
    )

    spattern = r"(?P<key>\w+)=(?P<value>[^;]+)"
    reader = pl.scan_csv(
        input_file,
        has_header=False,
        separator="\t",
        comment_prefix="#",
        schema=schema,
        null_values=["."],
        empty_as_null=True,
    )
    reader = reader.with_columns(pl.col("attributes").str.extract_all(spattern))
    return reader


@pl.api.register_dataframe_namespace("from_gff")
def from_gff_eager(
    gff_file: Union[str, Path], unnest_attributes: bool = False
) -> pl.DataFrame:
    lf = pl.LazyFrame.from_gff(gff_file)
    df = lf.collect()
    if unnest_attributes:
        df = df.with_columns(
            pl.col("attributes").list.eval(
                pl.element().str.split("=").list.to_struct()
            )
            # .list.to_struct()
        )
    return df


def validate_protein_to_contig_map(frame: pl.DataFrame) -> pl.DataFrame:
    """Validate and deduplicate a protein-to-contig mapping."""
    conflicts = (
        frame.select(
            pl.col("protein").cast(pl.String),
            pl.col("contig").cast(pl.String),
        )
        .unique()
        .group_by("protein")
        .agg(
            pl.col("contig").n_unique().alias("contig_count"),
            pl.col("contig").unique().alias("contigs"),
        )
        .filter(pl.col("contig_count") > 1)
    )
    if conflicts.height:
        raise ValueError(
            "Protein map assigns at least one protein to multiple contigs; "
            f"first conflict: {conflicts['protein'][0]} -> "
            f"{';'.join(conflicts['contigs'][0])}"
        )
    return (
        frame.select(
            pl.col("protein").cast(pl.String),
            pl.col("contig").cast(pl.String),
        )
        .drop_nulls(["protein", "contig"])
        .unique(subset=["protein"])
    )


GFF_COLUMNS = [
    "seqid",
    "source",
    "type",
    "start",
    "end",
    "score",
    "strand",
    "phase",
    "attributes",
]


def gff_protein_id_expr() -> pl.Expr:
    """Return a normalized protein ID expression for GFF3/GTF attributes."""
    return (
        pl.coalesce(
            [
                pl.col("attributes").str.extract(r"(?:^|;)\s*ID=([^;]+)", 1),
                pl.col("attributes").str.extract(
                    r"(?:^|;)\s*protein_id=([^;]+)", 1
                ),
                pl.col("attributes").str.extract(
                    r'(?:^|;)\s*protein_id "([^"]+)"', 1
                ),
                pl.col("attributes").str.extract(
                    r'(?:^|;)\s*transcript_id "([^"]+)"', 1
                ),
            ]
        )
        .str.split(" ")
        .list.first()
    )


def scan_gff_records(path: Union[str, Path]) -> pl.LazyFrame:
    """Scan tabular GFF/GTF records with standard column names."""
    return pl.scan_csv(
        path,
        has_header=False,
        separator="\t",
        comment_prefix="#",
        new_columns=GFF_COLUMNS,
        infer_schema=False,
        truncate_ragged_lines=True,
    )


def scan_protein_gff_records(path: Union[str, Path]) -> pl.LazyFrame:
    """Scan GFF/GTF records and add the normalized ``protein`` column.

    Feature type is not filtered here; callers own CDS-like feature policy.
    """
    return (
        scan_gff_records(path)
        .filter(pl.col("attributes").is_not_null())
        .with_columns(gff_protein_id_expr().alias("protein"))
        .filter(pl.col("protein").is_not_null())
    )


def read_protein_gff_map(path: Union[str, Path]) -> pl.DataFrame:
    """Read a protein-to-contig map from CDS-like GFF/GTF records.

    The protein ID is read from common GFF3/GTF attributes: ``ID``,
    ``protein_id``, or ``transcript_id``. The parent contig is read from the
    GFF ``seqid`` column. Both IDs are reduced to their first whitespace token,
    matching FASTA search-tool query ID behavior.
    """
    mapping = (
        scan_protein_gff_records(path)
        .filter(pl.col("seqid").is_not_null())
        .select(
            pl.col("protein"),
            pl.col("seqid").str.split(" ").list.first().alias("contig"),
        )
        .collect()
    )
    if mapping.is_empty():
        raise ValueError(
            f"No protein IDs could be parsed from GFF/GTF attributes in {path}"
        )
    return validate_protein_to_contig_map(mapping)


def add_missing_gff_columns(
    dataframe: pl.DataFrame,
    default_source: str = "rp",
    default_type: str = "feature",
    default_score: Any = 0,
    default_strand: str = "+",
    default_phase: str = ".",
    default_start: int = 0,
    default_end: int = 1,
    include_attributes: bool = False,
) -> pl.DataFrame:
    """Add common GFF3 columns that are missing from an annotation table."""
    defaults = {
        "source": default_source,
        "type": default_type,
        "score": default_score,
        "strand": default_strand,
        "phase": default_phase,
        "start": default_start,
        "end": default_end,
    }
    if include_attributes:
        defaults["attributes"] = "."

    for column, value in defaults.items():
        if column not in dataframe.columns:
            dataframe = dataframe.with_columns(pl.lit(value).alias(column))
    return dataframe


def convert_record_to_gff3_record(
    row: Mapping[str, Any],
    default_source: str = "rp",
    default_type: str = "feature",
    default_score: Any = "0",
) -> str:
    """Convert one annotation row to a GFF3 record string."""
    sequence_id_columns = [
        "sequence_id",
        "query",
        "qseqid",
        "contig_id",
        "contig",
        "id",
        "name",
        "query_full_name",
    ]
    sequence_id_col = next(
        (col for col in sequence_id_columns if col in row), None
    )
    if sequence_id_col is None:
        raise ValueError(
            f"No sequence ID column found in row. Available columns: {list(row.keys())}"
        )

    score_columns = ["score", "Score", "bitscore", "qscore", "bit", "bits"]
    score_col = next((col for col in score_columns if col in row), "score")

    source_columns = ["source", "Source", "db", "DB", "database"]
    source_col = next((col for col in source_columns if col in row), "source")

    type_columns = ["type", "Type", "feature", "Feature"]
    type_col = next((col for col in type_columns if col in row), "type")

    strand_columns = ["strand", "Strand", "sense", "Sense"]
    strand_col = next((col for col in strand_columns if col in row), "strand")

    phase_columns = ["phase", "Phase"]
    phase_col = next((col for col in phase_columns if col in row), "phase")

    excluded_cols = [
        sequence_id_col,
        source_col,
        score_col,
        type_col,
        strand_col,
        phase_col,
        "start",
        "end",
    ]
    attrs = []
    for key, value in row.items():
        if key not in excluded_cols:
            if (
                value
                and str(value).strip()
                and str(value) != "."
                and str(value) != ""
            ):
                from urllib.parse import quote
                attrs.append(f"{quote(str(key), safe='_.:-')}={quote(str(value), safe='_.:-|')}")

    gff3_fields = [
        str(row[sequence_id_col]),
        str(row.get(source_col, default_source)),
        str(row.get(type_col, default_type)),
        str(row.get("start", "1")),
        str(row.get("end", "1")),
        str(row.get(score_col, default_score)),
        str(row.get(strand_col, "+")),
        str(row.get(phase_col, ".")),
        ";".join(attrs) if attrs else ".",
    ]
    return "\t".join(gff3_fields)


def append_fasta_to_gff(
    input_fasta: Union[str, Path], gff_file: Union[str, Path]
) -> None:
    """Append a FASTA section to an existing GFF3 file."""
    from rolypoly.utils.bio.sequences import write_fasta_file

    with open(gff_file, "a") as output_handle:
        output_handle.write("##FASTA\n")
        write_fasta_file(
            records=parse_fastx_file(input_fasta),
            output_file=output_handle,
            format="fasta",
        )


def write_gff3_dataframe(
    dataframe: pl.DataFrame,
    output_file: Union[str, Path],
    input_fasta: Union[str, Path, None] = None,
    default_source: str = "rp",
    default_type: str = "feature",
    default_score: Any = "0",
    logger=None,
    debug_records: bool = False,
) -> None:
    """Write annotation rows to GFF3 and optionally append source FASTA."""
    with open(output_file, "w") as output_handle:
        output_handle.write("##gff-version 3\n")
        for row in dataframe.iter_rows(named=True):
            if debug_records and logger:
                logger.debug(f"Writing record:\n{row}")
            output_handle.write(
                convert_record_to_gff3_record(
                    row,
                    default_source=default_source,
                    default_type=default_type,
                    default_score=default_score,
                )
                + "\n"
            )

    if input_fasta is not None:
        append_fasta_to_gff(input_fasta, output_file)


def count_kmers_df_explicit(
    df: pl.DataFrame,
    seq_col: str = "seq",
    id_col: str = "seqid",
    k: int = 3,
    relative: bool = False,
    canonical: bool = False,
) -> pl.DataFrame:
    """Calculate ALL k-mers counts for all sequences in a DataFrame.

    All possible k-mers are counted, not just the complete ones.

    Args:
        df: Input DataFrame with sequence and ID columns.
        seq_col: Column containing sequences.
        id_col: Column containing sequence identifiers.
        k: K-mer length.
        relative: Normalise counts.
        canonical: When True, each extracted k-mer is reduced to its
            canonical form ``min(kmer, revcomp(kmer))`` before counting.
            This makes the counts strand-agnostic.
    """
    import itertools

    all_kmers = ["".join(p) for p in itertools.product("ATCG", repeat=k)]

    # Build a mapping from k-mer -> canonical form (plain str replace_strict)
    if canonical:
        _comp = str.maketrans("ACGT", "TGCA")
        canon_map: dict[str, str] = {}
        for km in all_kmers:
            rc = km.translate(_comp)[::-1]
            canon_map[km] = km if km <= rc else rc

    count_df = df.with_columns(
        pl.col(seq_col)
        .str.extract_many(
            all_kmers, overlapping=True, ascii_case_insensitive=True
        )
        .alias("kmers")
    )

    if canonical:
        count_df = count_df.with_columns(
            pl.col("kmers").list.eval(
                pl.element().replace_strict(canon_map, return_dtype=pl.String)
            )
        )

    count_df = count_df.group_by(id_col).agg(
        pl.col("kmers")
        .explode()
        .value_counts(normalize=relative)
        .alias(f"kmer_{k}_relative" if relative else f"kmer_{k}_counts")
    )
    return count_df


def count_kmers_df(
    df: pl.DataFrame,
    seq_col: str = "seq",
    id_col: str = "seqid",
    k: int = 3,
    relative: bool = False,
    canonical: bool = False,
) -> pl.DataFrame:
    """Calculate k-mer counts for all sequences in a DataFrame.

    Sequences without complete k-mers (including empty/null sequences) are
    omitted from the result.

    Args:
        df: Input DataFrame with sequence and ID columns.
        seq_col: Column containing sequences.
        id_col: Column containing sequence identifiers.
        k: K-mer length.
        relative: Normalise counts.
        canonical: When True, each k-mer is reduced to its canonical
            form ``min(kmer, revcomp(kmer))`` before counting, making
            the result strand-agnostic.
    """
    # Keep this vectorized in Polars; this is faster than Python UDF-based splitting.
    split_chars_expr = pl.col(seq_col).str.split("").alias("chars")

    # Create k-mers by shifting and concatenating
    create_kmers_expr = pl.concat_str(
        [pl.col("chars").shift(-i).over(id_col) for i in range(k)]
    ).alias("substrings")

    # Filter for complete k-mers only
    filter_complete_kmers_expr = pl.col("substrings").str.len_chars() == k

    base_df = (
        df.with_columns(split_chars_expr)
        .explode("chars", empty_as_null=True)
        .with_columns(create_kmers_expr)
        .filter(filter_complete_kmers_expr)
    )

    # Apply canonical transformation if requested
    if canonical:
        _comp = str.maketrans("ACGT", "TGCA")
        # Build the full look-up in Python once, then use replace_strict
        import itertools

        all_possible = ["".join(p) for p in itertools.product("ATCG", repeat=k)]
        canon_map: dict[str, str] = {}
        for km in all_possible:
            rc = km.translate(_comp)[::-1]
            canon_map[km] = km if km <= rc else rc
        base_df = base_df.with_columns(
            pl.col("substrings")
            .str.to_uppercase()
            .replace_strict(
                canon_map, default=pl.col("substrings"), return_dtype=pl.String
            )
        )

    # Aggregate expressions
    agg_exprs = [
        pl.first(seq_col),  # Keep the original sequence
        pl.col("substrings")
        .value_counts(normalize=relative)
        .alias("kmer_counts"),
        pl.exclude(
            seq_col, "chars", "substrings"
        ).first(),  # Keep all other original columns
    ]

    return base_df.group_by(id_col, maintain_order=True).agg(*agg_exprs)


def filter_repetitive_kmers(
    df: pl.DataFrame,
    seq_col: str = "seq",
    id_col: str = "header",
    k: int = 3,
    max_count: int = 10,
    relative: bool = False,
) -> pl.DataFrame:
    """Filter sequences that have any k-mer appearing more than max_count times"""
    # First get k-mer counts
    df_with_kmers = count_kmers_df(df, seq_col, k, relative=False)

    # Filter for sequences without highly repetitive k-mers
    filter_repetitive_expr = (
        ~pl.col("kmer_counts")
        .list.eval(pl.element().struct.field("count") > max_count)
        .list.any()
    )

    return df_with_kmers.filter(filter_repetitive_expr)


#  sequence statistics calculator with filtering
def fasta_stats(
    input_file: str,
    output_file: Optional[str] = None,  #
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    fields: str = "header,sequence,length,gc_content,n_count,hash, avg_quality",
    # kmer_length: int = 3,
    circular: bool = False,
) -> pl.DataFrame:
    """Calculate sequence statistics using Polars expressions

    Args:
        input: Input file or directory
        output: Output path
        min_length: Minimum sequence length to consider
        max_length: Maximum sequence length to consider
        fields: Comma-separated list of fields to include (available: header,sequence,length,gc_content,n_count,hash,)
        circular: indicate if the sequences are circular (in which case, they will be rotated to their minimal lexicographical option, before the other stuff).
    Returns:
        pl.DataFrame: DataFrame with sequence statistics
    Note:
        - No support yet for reverse complement (not in circular or hash). TODO: <--
        - avg_quality assumes the input is fastq
    """
    # import sys
    # output_path = Path(output_file) if output_file else sys.stdout

    # Read sequences into DataFrame
    df = pl.DataFrame.from_fastx(input_file)  # type: ignore

    # init_height = df.height
    # Apply length filters
    if min_length:
        df = df.filter(pl.col("sequence").seq.length() >= min_length)
    if max_length:
        df = df.filter(pl.col("sequence").seq.length() <= max_length)
    # print(f"Filtered {init_height - df.height} sequences out of {init_height}")
    if circular:
        # Rotate sequences to minimal lexicographical option
        # Apply Booth's algorithm using map_batches - # Note: this is using map_batches and a python function,
        # so probably not nearly as fast as Antonio's seq-hash
        # Also this doesn't consider reverse complement.
        df = df.with_columns(
            pl.col("sequence")
            .map_batches(
                lambda s: pl.Series([least_rotation(val) for val in s]),
                return_dtype=pl.String,
            )
            .alias("sequence")
        )
    # Define available fields and their dependencies
    field_options = {
        "length": {"desc": "Sequence length"},
        "gc_content": {"desc": "GC content percentage"},
        "n_count": {"desc": "Count of Ns in sequence"},
        "hash": {"desc": "Sequence hash (MD5)"},
        # "codon_usage": {"desc": "Codon usage frequencies"},
        # "kmer_freq": {"desc": "K-mer frequencies"},
        "header": {"desc": "Sequence header"},
        "sequence": {"desc": "DNA/RNA sequence"},
        "avg_quality": {"desc": "Quality scores (for FASTQ)"},
    }

    # Parse fields
    selected_fields = ["header"]
    if fields:
        # Handle both string and list inputs
        if isinstance(fields, str):
            selected_fields = [f.strip().lower() for f in fields.split(",")]
        else:
            selected_fields = [f.strip().lower() for f in fields]
        # Validate fields
        valid_fields = list(field_options.keys())
        invalid_fields = [f for f in selected_fields if f not in valid_fields]
        if invalid_fields:
            print(f"Unknown field(s): {', '.join(invalid_fields)}")
            print(f"Available fields are: {', '.join(valid_fields)}")
        selected_fields = [f for f in selected_fields if f in valid_fields]

    # Build the stats expressions
    stats_expr = []
    # for field in selected_fields: # this doesn't work  :(
    #     stats_expr.append(pl.col("sequence").seq.field(field).alias(field))

    if "length" in selected_fields:
        stats_expr.append(
            pl.col("sequence").seq.length().cast(pl.Int64).alias("length")
        )
    if "gc_content" in selected_fields:
        stats_expr.append(
            pl.col("sequence").seq.gc_content().alias("gc_content")
        )
    if "n_count" in selected_fields:
        stats_expr.append(pl.col("sequence").seq.n_count().alias("n_count"))
    if "hash" in selected_fields:
        stats_expr.append(pl.col("sequence").seq.generate_hash().alias("hash"))

    if "avg_quality" in selected_fields:
        if "quality" not in df.columns:
            selected_fields.remove("avg_quality")
            print(
                "Quality scores not found in input file for avg_quality calculation."
            )
        else:
            stats_expr.append(
                pl.col("quality").seq.avg_quality().alias("avg_quality")
            )

    # if "codon_usage" in selected_fields:
    #     stats_expr.append(pl.col("sequence").seq.codon_usage().alias("codon_usage"))
    # if "kmer_freq" in selected_fields:
    # stats_expr.append(pl.col("sequence").seq.calculate_kmer_frequencies(kmer_length).alias("kmer_freq"))

    # Apply all the stats expressions
    df = df.with_columns(stats_expr)
    df = df.select(selected_fields)

    # Convert all nested columns to strings
    for col in df.columns:
        if col != "header":  # Keep header as is
            if isinstance(df[col].dtype, pl.Struct) or isinstance(
                df[col].dtype, pl.List
            ):
                df = df.with_columns(
                    [pl.col(col).cast(pl.Utf8).alias(f"{col}")]
                )
    if output_file:
        df.write_csv(output_file, separator="\t")
    # print("Successfully wrote file after converting data types")
    return df


def compute_aggregate_stats(df: pl.DataFrame, fields: list[str]) -> dict:
    """
    Compute aggregate statistics from a per-sequence stats DataFrame.

    Args:
        df: DataFrame with per-sequence statistics
        fields: List of field names to aggregate

    Returns:
        Dictionary with aggregate statistics
    """
    agg_stats = {}
    total_seqs = df.height

    if "length" in fields:
        length_stats = df.select(
            [
                pl.col("length").min().alias("min_length"),
                pl.col("length").max().alias("max_length"),
                pl.col("length").mean().alias("mean_length"),
                pl.col("length").median().alias("median_length"),
                pl.col("length").std().alias("std_length"),
                pl.col("length").sum().alias("total_length"),
            ]
        ).to_dicts()[0]
        agg_stats.update(length_stats)

    if "gc_content" in fields:
        gc_stats = df.select(
            [
                pl.col("gc_content").min().alias("min_gc"),
                pl.col("gc_content").max().alias("max_gc"),
                pl.col("gc_content").mean().alias("mean_gc"),
                pl.col("gc_content").median().alias("median_gc"),
                pl.col("gc_content").std().alias("std_gc"),
            ]
        ).to_dicts()[0]
        agg_stats.update(gc_stats)

    if "n_count" in fields:
        n_stats = df.select(
            [
                pl.col("n_count").min().alias("min_n_count"),
                pl.col("n_count").max().alias("max_n_count"),
                pl.col("n_count").mean().alias("mean_n_count"),
                pl.col("n_count").sum().alias("total_n_count"),
            ]
        ).to_dicts()[0]
        agg_stats.update(n_stats)

    if "avg_quality" in fields or "quality" in fields:
        if "avg_quality" in df.columns:
            quality_stats = df.select(
                [
                    pl.col("avg_quality").min().alias("min_avg_quality"),
                    pl.col("avg_quality").max().alias("max_avg_quality"),
                    pl.col("avg_quality").mean().alias("mean_avg_quality"),
                    pl.col("avg_quality").median().alias("median_avg_quality"),
                    pl.col("avg_quality").std().alias("std_avg_quality"),
                ]
            ).to_dicts()[0]
            agg_stats.update(quality_stats)

    agg_stats["total_sequences"] = total_seqs

    return agg_stats


def write_fastx_output(
    df: pl.DataFrame,
    output: str,
    format: str,
    logger,
    write_to_stdout: bool = False,
):
    """
    Write DataFrame output to file or stdout.

    Args:
        df: DataFrame to write
        output: Output path (or "stdout")
        format: Output format (tsv, csv, parquet)
        logger: Logger instance
        write_to_stdout: Whether to write to stdout
    """
    if format.lower() == "parquet":
        output_path = Path(output)
        df.write_parquet(output_path)
        logger.info(f"Results written to {output_path} (parquet format)")

    elif format.lower() == "csv":
        if write_to_stdout:
            print(df.write_csv())
        else:
            output_path = Path(output)
            df.write_csv(output_path)
            logger.info(f"Results written to {output_path} (CSV format)")

    elif format.lower() == "tsv":
        if write_to_stdout:
            print(df.write_csv(separator="\t"))
        else:
            output_path = Path(output)
            df.write_csv(output_path, separator="\t")
            logger.info(f"Results written to {output_path} (TSV format)")


def write_markdown_summary(
    output_path: Path, input_file: str, agg_stats: dict, logger
):
    """
    Write aggregate statistics as a markdown report.

    Args:
        output_path: Path to output file
        input_file: Input file path (for reference in report)
        agg_stats: Dictionary with aggregate statistics
        logger: Logger instance
    """
    md_content = "# Sequence Statistics Report\n\n"
    md_content += f"**Input file:** {input_file}\n"

    if "total_sequences" in agg_stats:
        md_content += f"**Total sequences:** {agg_stats['total_sequences']}\n\n"

    md_content += "## Aggregate Statistics\n\n"
    for key, value in agg_stats.items():
        if isinstance(value, float):
            md_content += f"- **{key}:** {value:.2f}\n"
        else:
            md_content += f"- **{key}:** {value}\n"

    with open(output_path, "w") as f:
        f.write(md_content)

    logger.info(f"Markdown report written to {output_path}")


def least_rotation(s: str) -> str:
    """Finds the lexicographically minimal cyclic shift of a string using Booth's algorithm."""
    n = len(s)
    if n == 0:
        return ""

    s_double = s + s

    # KMP preprocessing failure function
    f = [-1] * (2 * n)
    k = 0  # Least starting index

    for j in range(1, 2 * n):
        i = f[j - k - 1]
        while i != -1 and s_double[j] != s_double[k + i + 1]:
            if s_double[j] < s_double[k + i + 1]:
                k = j - i - 1
            i = f[i]

        if i == -1 and s_double[j] != s_double[k + i + 1]:
            if s_double[j] < s_double[k + i + 1]:
                k = j
            f[j - k] = -1
        else:
            f[j - k] = i + 1

    return s_double[k : k + n]


# this one is complex but works...
# def parse_fasta_lazy(file_path: str) -> pl.LazyFrame:
#     # Read the whole file as a single column of lines
#     txt = pl.scan_csv(
#         file_path,
#         # treat every line as a string column called "line"
#         has_header=False,
#         separator="\n",
#                # read line‑by‑line
#         comment_prefix=None,   # we don't want Polars to skip anything
#         infer_schema=False,
#         schema={"line": pl.Utf8}
#     )#.select(pl.col("column_1").alias("line"))

#     # Group lines into blocks that start with '>'
#     # The trick: compute a cumulative sum that increments on header lines.
#     # All lines belonging to the same record get the same group id.
#     block_id = (pl.col("line").str.starts_with(">")).cum_sum()
#     block = txt.with_columns(block_id.alias("block"))

#     # Aggregate each block into a struct of (header, seq)
#     # `agg_list` collects all lines in the same block into a list.
#     agg = (
#         block
#         .group_by("block")
#         .agg(pl.concat_list(pl.col("line")).alias("lines"))
#         ) #.collect()
#     agg = (
#         block
#         .group_by("block")
#         .agg(pl.col("line"))
#         )# .collect()
#     agg = agg.select(
#             # first line (item) is the header, the rest SHOULD be (seq)
#             pl.col("line").list.first().str.slice(1).alias("header"),
#             pl.col("line").list.gather_every(1,1).list.join("").alias("seq")
#         )# ["seq"][1].to_list()
#     return agg

# lf = parse_fasta_lazy("/home/neri/Documents/projects/YNP/reps_side2_mot1.fas")
# df = lf.collect()
# print(df.head())


####################################################################################
#### output fastx/q files from polars dataframes/lazyframes
def frame_to_fastx(
    frame: Union[pl.LazyFrame, pl.DataFrame],
    output_file: Union[str, Path],
    seq_col: str = "sequence",
    header_col: str = "header",
    qual_col: Optional[str] = None,
):
    """Write a fastx file from a polars dataframe/lazyframe.
    Args:
        frame: polars dataframe/lazyframe
        output_file: path to output file
        seq_col: name of the column containing the sequence
        header_col: name of the column containing the header
        qual_col: name of the column containing the quality scores (optional)
    Returns:
        None
    Note:
        if the input is a lazyframe, the output will be written in streaming mode using sink_csv - I'm not sure this is very robust in case the file exists already / has other stuff.
    """
    if qual_col:
        prefix = "@"
    else:
        prefix = ">"

    add_prefix = (pl.lit(prefix) + pl.col(header_col)).alias(header_col)
    if qual_col:
        add_sep = pl.lit("+").alias("sep")
        add_prefix = [add_prefix, add_sep]
        expr2_select = pl.col([header_col, seq_col, "sep", qual_col])
    else:
        expr2_select = pl.col([header_col, seq_col])

    frame = frame.with_columns(add_prefix).select(expr2_select)
    # write out- for lazy will try to use sink
    if isinstance(frame, pl.LazyFrame):
        frame.sink_csv(
            output_file,
            include_header=False,
            separator="\n",
            quote_style="never",
            engine="streaming",
        )
    else:
        frame.write_csv(
            output_file,
            include_header=False,
            separator="\n",
            quote_style="never",
            # engine="streaming"
        )


def translate_6frx_numpy_polars(
    input_file: Union[str, Path],
    output_file: Union[str, Path],
    threads: int = 1,
    min_orf_length: int = 0,
    genetic_code: int = 1,
    streaming_chunk_size: int = 64,
    stops_as_x: bool = True,
    defline_template: str = "{id}_frame={frame} {description}",
    require_unique_ids: bool = True,
) -> None:
    """Translate six frames through lazy FASTX I/O and NumPy map batches.

    This is an alternative to the lower-overhead direct streaming function in
    ``translation.py``. It is useful when translation belongs in a larger lazy
    Polars pipeline, while sharing the same IUPAC-aware translation kernel.
    Stop and defline options match the direct translator.
    """
    from rolypoly.utils.bio.translation import (
        format_six_frame_header,
        translate_six_frames_numpy,
        validate_six_frame_defline,
    )

    del threads
    validate_six_frame_defline(defline_template, require_unique_ids)
    if Path(input_file).stat().st_size == 0:
        Path(output_file).write_text("")
        return
    schema = {"header": pl.String, "sequence": pl.String}

    def translate_batch(batch: pl.DataFrame) -> pl.DataFrame:
        rows = []
        for header, sequence in batch.select("header", "sequence").iter_rows():
            for frame, amino_acids in translate_six_frames_numpy(
                sequence,
                genetic_code=genetic_code,
                clean=stops_as_x,
            ):
                if len(amino_acids) < min_orf_length:
                    continue
                rows.append(
                    (
                        format_six_frame_header(
                            header, frame, defline_template
                        ),
                        amino_acids,
                    )
                )
        return pl.DataFrame(rows, schema=schema, orient="row")

    translated = pl.LazyFrame.from_fastx(input_file).map_batches(
        translate_batch, schema=schema, streamable=True
    )
    with pl.Config(streaming_chunk_size=streaming_chunk_size):
        frame_to_fastx(translated, output_file)


####################################################################################
#### Schema utilities for annotation data (mostly gff).
def enrich_protein_coordinates(hits, metadata, *, allow_original_ids=False):
    """Join translation provenance and project protein search hits onto contigs.

    Supports HMMER query alignment coordinates and normalized BLAST tabular
    coordinates (DIAMOND blastp / MMseqs protein searches). Subject coordinates
    are never used to infer the nucleotide query's strand. Original fields stay
    unchanged. Protein-only inputs carry null genomic coordinates. Lazy metadata
    is joined before collection, avoiding full-size Python alias dictionaries.
    """
    from rolypoly.utils.bio.interval_ops import amino_to_nucleotide

    query = next(c for c in ("query_full_name", "qseqid", "sequence_id", "query") if c in hits.columns)
    if {"q1", "q2"}.issubset(hits.columns):
        a, b = "q1", "q2"
    elif {"qstart", "qend"}.issubset(hits.columns):
        a, b = "qstart", "qend"
    else:
        a, b = "start", "end"
    metadata_columns = (
        metadata.collect_schema().names()
        if isinstance(metadata, pl.LazyFrame)
        else metadata.columns
    )
    additions = list(metadata_columns) + ["aa_start", "aa_end", "nt_start", "nt_end", "coordinate_system"]
    if isinstance(metadata, pl.LazyFrame):
        if allow_original_ids:
            raise ValueError("Original-ID aliases require eager translation metadata")
        work = hits.drop([c for c in additions if c in hits.columns]).lazy().with_columns(
            pl.col(query).str.split(" ").list.first().alias("search_query_id")
        ).with_columns(
            pl.col("search_query_id").alias("translation_id")
        ).join(metadata, on="translation_id", how="left", validate="m:1")
        aa_start = pl.col(a).cast(pl.Int64)
        aa_end = pl.col(b).cast(pl.Int64)
        valid = (
            pl.col("translation_method").is_not_null()
            & (aa_start >= 1)
            & (aa_end >= aa_start)
            & (aa_end <= pl.col("translation_length_aa"))
        )
        if not work.filter(~valid).limit(1).collect().is_empty():
            raise ValueError("Missing translation metadata or invalid protein query interval")
        forward = pl.col("strand") == 1
        nt_start = (
            pl.when(pl.col("translation_nt_start").is_null())
            .then(pl.lit(None, dtype=pl.Int64))
            .when(forward)
            .then(pl.col("translation_nt_start") + (aa_start - 1) * 3)
            .otherwise(pl.col("translation_nt_end") - aa_end * 3 + 1)
        )
        nt_end = (
            pl.when(pl.col("translation_nt_end").is_null())
            .then(pl.lit(None, dtype=pl.Int64))
            .when(forward)
            .then(pl.col("translation_nt_start") + aa_end * 3 - 1)
            .otherwise(pl.col("translation_nt_end") - (aa_start - 1) * 3)
        )
        return work.with_columns(
            aa_start.alias("aa_start"),
            aa_end.alias("aa_end"),
            nt_start.alias("nt_start"),
            nt_end.alias("nt_end"),
            pl.lit("1-based-inclusive").alias("coordinate_system"),
        ).collect()

    # MMseqs2 parses NCBI local IDs and omits their lcl| prefix. Retain
    # the search label while joining through an unambiguous canonical ID.
    aliases = {key: key for key in metadata["translation_id"]}
    for row in metadata.iter_rows(named=True):
        key = row["translation_id"]
        original = row.get("original_translation_id") or key
        candidates = [original] if allow_original_ids or "translation_label" not in metadata.columns else []
        if candidates and row["translation_method"] == "ORFfinder" and original.startswith("lcl|"):
            candidates.append(original[4:])
        for alias in candidates:
            if alias in aliases and aliases[alias] != key:
                raise ValueError(f"Ambiguous original protein ID: {alias}")
            aliases[alias] = key
    work = hits.drop([c for c in additions if c in hits.columns]).with_columns(
        pl.col(query).str.split(" ").list.first().alias("search_query_id")
    ).with_columns(
        pl.col("search_query_id").replace_strict(aliases, default=pl.col("search_query_id")).alias("translation_id")
    ).join(metadata, on="translation_id", how="left", validate="m:1")
    rows = []
    for row in work.iter_rows(named=True):
        if row["translation_method"] is None:
            raise ValueError(f"Missing translation metadata for {row['translation_id']}")
        aa_start, aa_end = int(row[a]), int(row[b])
        if not 1 <= aa_start <= aa_end <= row["translation_length_aa"]:
            raise ValueError(f"Invalid protein query interval for {row['translation_id']}: {aa_start}..{aa_end}")
        nt_start = nt_end = None
        if row["translation_nt_start"] is not None:
            nt_start, nt_end = amino_to_nucleotide(aa_start, aa_end, row["translation_nt_start"], row["translation_nt_end"], row["strand"])
        rows.append((aa_start, aa_end, nt_start, nt_end))
    spans = pl.DataFrame(rows, schema={"aa_start": pl.Int64, "aa_end": pl.Int64, "nt_start": pl.Int64, "nt_end": pl.Int64}, orient="row")
    return work.hstack(spans).with_columns(pl.lit("1-based-inclusive").alias("coordinate_system"))


def normalize_column_names(df):
    """Normalize common column name variations to standard names.

    Maps various column names to standard annotation schema:
    - begin/from/seq_from -> start
    - to/seq_to -> end
    - qseqid/sequence_ID/contig_id -> sequence_id
    - etc.
    """

    # Define column name mappings
    column_mappings = {
        # Start position variations
        "begin": "start",
        "from": "start",
        "seq_from": "start",
        "query_start": "start",
        "qstart": "start",
        # End position variations
        "to": "end",
        "seq_to": "end",
        "query_end": "end",
        "qend": "end",
        # Sequence ID variations
        "qseqid": "sequence_id",
        "sequence_ID": "sequence_id",
        "contig_id": "sequence_id",
        "contig": "sequence_id",
        "query": "sequence_id",
        "id": "sequence_id",
        "name": "sequence_id",
        # Score variations
        "bitscore": "score",
        "bit_score": "score",
        "bits": "score",
        "evalue": "evalue",
        "e_value": "evalue",
        # Source variations
        "tool": "source",
        "method": "source",
        "db": "source",
        "database": "source",
        # Type variations
        "feature": "type",
        "annotation": "type",
        "category": "type",
    }

    # Rename columns if they exist
    rename_dict = {}
    for old_name, new_name in column_mappings.items():
        if old_name in df.columns:
            rename_dict[old_name] = new_name

    if rename_dict:
        df = df.rename(rename_dict)

    return df


# Names and is_a ancestry validated against Sequence Ontology 2026-08-07.
RNA_FEATURE_TYPES: dict[str, tuple[str, str]] = {
    "rRNA": ("SO:0000252", "rRNA"),
    "cytosolic_LSU_rRNA": ("SO:0000651", "rRNA"),
    "cytosolic_SSU_rRNA": ("SO:0000650", "rRNA"),
    "cytosolic_5_8S_rRNA": ("SO:0000375", "rRNA"),
    "mt_LSU_rRNA": ("SO:0002345", "rRNA"),
    "mt_SSU_rRNA": ("SO:0002344", "rRNA"),
    "tRNA": ("SO:0000253", "tRNA"),
    "ncRNA": ("SO:0000655", "ncRNA"),
    "snRNA": ("SO:0000274", "ncRNA"),
    "snoRNA": ("SO:0000275", "ncRNA"),
    "C_D_box_snoRNA": ("SO:0000593", "ncRNA"),
    "H_ACA_box_snoRNA": ("SO:0000594", "ncRNA"),
    "scaRNA": ("SO:0002095", "ncRNA"),
    "miRNA": ("SO:0000276", "ncRNA"),
    "lncRNA": ("SO:0001877", "ncRNA"),
    "antisense_RNA": ("SO:0000644", "ncRNA"),
    "ribozyme": ("SO:0000374", "ribozyme"),
    "riboswitch": ("SO:0000035", "riboswitch"),
    "internal_ribosome_entry_site": ("SO:0000243", "IRES"),
    "cis_regulatory_frameshift_element": ("SO:0001427", "frameshift"),
    "RNA_thermometer": ("SO:0002168", "CRE"),
    "regulatory_region": ("SO:0005836", "CRE"),
    "intron": ("SO:0000188", "other"),
    "nucleotide_match": ("SO:0000347", "other"),
}

# Exact curated identities from Rfam 15.1, used by older bundles without metadata.
RFAM_KNOWN_FAMILIES: dict[str, tuple[str, str]] = {
    "RF00001": ("5S_rRNA", "rRNA"),
    "RF00002": ("5_8S_rRNA", "cytosolic_5_8S_rRNA"),
    "RF00005": ("tRNA", "tRNA"),
    "RF00008": ("Hammerhead_3", "ribozyme"),
    "RF00010": ("RNaseP_bact_a", "ribozyme"),
    "RF00011": ("RNaseP_bact_b", "ribozyme"),
    "RF00163": ("Hammerhead_1", "ribozyme"),
    "RF00174": ("Cobalamin", "riboswitch"),
    "RF00177": ("SSU_rRNA_bacteria", "cytosolic_SSU_rRNA"),
    "RF01959": ("SSU_rRNA_archaea", "cytosolic_SSU_rRNA"),
    "RF01960": ("SSU_rRNA_eukarya", "cytosolic_SSU_rRNA"),
    "RF02540": ("LSU_rRNA_archaea", "cytosolic_LSU_rRNA"),
    "RF02541": ("LSU_rRNA_bacteria", "cytosolic_LSU_rRNA"),
    "RF02542": ("SSU_rRNA_microsporidia", "cytosolic_SSU_rRNA"),
    "RF02543": ("LSU_rRNA_eukarya", "cytosolic_LSU_rRNA"),
    "RF02545": ("SSU_trypano_mito", "mt_SSU_rRNA"),
    "RF02546": ("LSU_trypano_mito", "mt_LSU_rRNA"),
    "RF02547": ("mtPerm-5S", "rRNA"),
    "RF02554": ("ppoRNA", "rRNA"),
    "RF02555": ("hveRNA", "rRNA"),
}


def classify_rfam_feature(
    accession: str = "", profile: str = "", family_type: str = "",
) -> tuple[str, str]:
    """Return an SO feature type and display class from curated Rfam identity.

    Rfam TP categories, not descriptions, establish biological class. An
    unclassified model match is not evidence of catalytic or noncoding activity.
    """
    accession = accession.split(".", 1)[0]
    known = RFAM_KNOWN_FAMILIES.get(accession)
    if not accession or accession == "-":
        known = next(
            (entry for entry in RFAM_KNOWN_FAMILIES.values() if entry[0] == profile),
            None,
        )
    categories = {part.strip() for part in family_type.split(";")}
    if not categories.difference({""}) and known:
        feature_type = known[1]
    elif "rRNA" in categories:
        feature_type = known[1] if known and known[1] in (
            "rRNA", "cytosolic_LSU_rRNA", "cytosolic_SSU_rRNA",
            "cytosolic_5_8S_rRNA", "mt_LSU_rRNA", "mt_SSU_rRNA",
        ) else "rRNA"
    else:
        category_types = (
            ("tRNA", "tRNA"), ("ribozyme", "ribozyme"),
            ("riboswitch", "riboswitch"), ("IRES", "internal_ribosome_entry_site"),
            ("frameshift_element", "cis_regulatory_frameshift_element"),
            ("thermoregulator", "RNA_thermometer"),
            ("scaRNA", "scaRNA"), ("CD-box", "C_D_box_snoRNA"),
            ("HACA-box", "H_ACA_box_snoRNA"),
            ("snoRNA", "snoRNA"), ("snRNA", "snRNA"), ("miRNA", "miRNA"),
            ("lncRNA", "lncRNA"), ("antisense", "antisense_RNA"),
            ("Cis-reg", "regulatory_region"), ("Intron", "intron"),
            ("Gene", "ncRNA"),
        )
        feature_type = next(
            (term for category, term in category_types if category in categories),
            "nucleotide_match",
        )
    return feature_type, RNA_FEATURE_TYPES[feature_type][1]


def annotate_rfam_hits(
    dataframe: pl.DataFrame, metadata: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Type Infernal hits while preserving identity, evidence, and curated metadata.

    Metadata uses rfam_id, profile_name, rfam_type, rfam_description, rfam_release,
    and metadata_source. Optional Ontology_term values remain attributes, never
    GFF3 feature types. Existing typed sidecars retain their curated categories.
    """
    if dataframe.is_empty():
        return dataframe
    if "rfam_id" not in dataframe.columns:
        dataframe = dataframe.with_columns(pl.lit("").alias("rfam_id"))
    if metadata is not None:
        required = {
            "rfam_id", "profile_name", "rfam_type", "rfam_description",
            "rfam_release", "metadata_source",
        }
        missing = required.difference(metadata.columns)
        if missing:
            raise ValueError(f"Rfam metadata is missing columns: {sorted(missing)}")
        if metadata["rfam_id"].n_unique() != metadata.height:
            raise ValueError("Rfam metadata contains duplicate accessions")
        columns = [
            "rfam_id", "rfam_type", "rfam_description",
            "rfam_release", "metadata_source",
        ]
        if "Ontology_term" in metadata.columns:
            columns.append("Ontology_term")
        dataframe = dataframe.drop(
            [col for col in columns if col != "rfam_id" and col in dataframe.columns]
        ).with_columns(
            pl.col("rfam_id").str.split(".").list.first().alias("_rfam_key")
        ).join(
            metadata.select(columns).rename({"rfam_id": "_rfam_key"}),
            on="_rfam_key", how="left", maintain_order="left",
        ).drop("_rfam_key")
    for col in ("profile_name", "rfam_type", "rfam_description",
                "rfam_release", "metadata_source"):
        if col not in dataframe.columns:
            dataframe = dataframe.with_columns(pl.lit("").alias(col))
    classifications = dataframe.select(
        "rfam_id", "profile_name", "rfam_type",
    ).unique(maintain_order=True)
    typed = [
        classify_rfam_feature(accession or "", profile or "", category or "")
        for accession, profile, category in classifications.iter_rows()
    ]
    classifications = classifications.with_columns(
        pl.Series("type", [term for term, _ in typed], dtype=pl.String),
        pl.Series("rna_class", [klass for _, klass in typed], dtype=pl.String),
        pl.Series("so_accession", [RNA_FEATURE_TYPES[term][0] for term, _ in typed],
                  dtype=pl.String),
    )
    return dataframe.drop(
        [col for col in ("type", "rna_class", "so_accession") if col in dataframe.columns]
    ).join(
        classifications, on=["rfam_id", "profile_name", "rfam_type"],
        how="left", nulls_equal=True, maintain_order="left",
    ).with_columns(
        pl.when(pl.col("metadata_source").fill_null("") != "")
        .then(pl.col("metadata_source"))
        .when(pl.col("type") != "nucleotide_match")
        .then(pl.lit("builtin:Rfam15.1"))
        .otherwise(pl.lit("unclassified"))
        .alias("metadata_source"),
    )


def create_minimal_annotation_schema(
    df, annotation_type, source, tool_specific_cols=None
):
    """Create a minimal standardized annotation schema.

    Args:
        df: Input DataFrame
        annotation_type: Type of annotation (e.g., 'ribozyme', 'tRNA', 'IRES')
        source: Source tool name
        tool_specific_cols: List of tool-specific columns to preserve

    Returns:
        DataFrame with standardized minimal schema. SHOULD be similar to gff3
    """

    # First normalize column names
    df = normalize_column_names(df)

    # Define minimal required columns with defaults
    minimal_schema = {
        "sequence_id": pl.Utf8,  # TODO: check if "seqid" is preferred over "chrom" or "sequence_id"
        "type": pl.Utf8,
        "start": pl.Int64,
        "end": pl.Int64,
        "score": pl.Float64,
        "source": pl.Utf8,
        "strand": pl.Utf8,
        "phase": pl.Utf8,
    }

    # Add missing columns with appropriate defaults (null is .)
    for col, dtype in minimal_schema.items():
        if col not in df.columns:
            if col == "type":
                default_val = annotation_type
            elif col == "source":
                default_val = source
            elif col in ["start", "end"]:
                default_val = 0
            elif col == "score":
                default_val = 0.0
            elif col == "strand":
                default_val = "+"
            elif col == "phase":
                default_val = "."
            else:
                default_val = ""

            df = df.with_columns(pl.lit(default_val).alias(col).cast(dtype))

    # Select minimal columns plus any tool-specific ones
    columns_to_keep = list(minimal_schema.keys())
    if tool_specific_cols:
        for col in tool_specific_cols:
            if col in df.columns and col not in columns_to_keep:
                columns_to_keep.append(col)

    # Only select columns that actually exist
    existing_columns = [col for col in columns_to_keep if col in df.columns]
    df = df.select(existing_columns)

    # Ensure all minimal schema columns exist even if not in original data
    for col, dtype in minimal_schema.items():
        if col not in df.columns:
            if col == "type":
                default_val = annotation_type
            elif col == "source":
                default_val = source
            elif col in ["start", "end"]:
                default_val = 0
            elif col == "score":
                default_val = 0.0
            elif col == "strand":
                default_val = "+"
            elif col == "phase":
                default_val = "."
            else:
                default_val = ""

            df = df.with_columns(pl.lit(default_val).alias(col).cast(dtype))

    return df


def ensure_unified_schema(dataframes):
    """Ensure all DataFrames have the same unified schema.

    Args:
        dataframes: List of (name, dataframe) tuples

    Returns:
        List of DataFrames with unified schema
    """

    if not dataframes:
        return []

    # Define the unified schema
    unified_schema = {
        "sequence_id": pl.Utf8,
        "type": pl.Utf8,
        "start": pl.Int64,
        "end": pl.Int64,
        "score": pl.Float64,
        "source": pl.Utf8,
        "strand": pl.Utf8,
        "phase": pl.Utf8,
    }

    # Add common tool-specific columns
    tool_specific_columns = {
        "profile_name": pl.Utf8,
        "evalue": pl.Float64,
        "ribozyme_description": pl.Utf8,
        "tRNA_type": pl.Utf8,
        "anticodon": pl.Utf8,
        "motif_type": pl.Utf8,
        "structure": pl.Utf8,
        "sequence": pl.Utf8,
    }
    # Preserve additional evidence/ontology columns without changing older schemas.
    for _, dataframe in dataframes:
        for column, dtype in dataframe.schema.items():
            if column not in unified_schema and column not in tool_specific_columns:
                tool_specific_columns[column] = dtype

    # Combine schemas
    full_schema = {**unified_schema, **tool_specific_columns}

    unified_dataframes = []

    for name, df in dataframes:
        # Add missing columns with appropriate defaults
        for col, dtype in full_schema.items():
            if col not in df.columns:
                if col == "type":
                    default_val = name
                elif col == "source":
                    default_val = "unknown"
                elif col in ["start", "end"]:
                    default_val = 0
                elif col == "score":
                    default_val = 0.0
                elif col == "evalue":
                    default_val = 1.0
                elif col == "strand":
                    default_val = "+"
                elif col == "phase":
                    default_val = "."
                elif dtype != pl.String:
                    default_val = None
                else:
                    default_val = ""

                df = df.with_columns(pl.lit(default_val).alias(col).cast(dtype))

        # Ensure column order is consistent
        ordered_columns = list(full_schema.keys())
        df = df.select([col for col in ordered_columns if col in df.columns])

        unified_dataframes.append(df)

    return unified_dataframes


def load_sequences(fasta_path: Union[str, Path]) -> pl.DataFrame:
    """Read a FASTA/FASTQ file into a polars DataFrame with contig_id, sequence, seq_length.

    Convenience wrapper around from_fastx_eager that normalises column names
    and adds a ``seq_length`` column.
    """
    df = from_fastx_eager(fasta_path)
    if df.is_empty():
        return df
    column_map = {"header": "contig_id"}
    df = df.rename({k: v for k, v in column_map.items() if k in df.columns})
    if "contig_id" not in df.columns:
        df = df.with_row_index("contig_id", offset=1).with_columns(
            pl.col("contig_id").cast(pl.Utf8)
        )
    df = df.with_columns(pl.col("sequence").seq.length().alias("seq_length"))
    return df


##### Single-pass streaming dereplication (identical-sequence) with stats (used in assemble and roll)
def seq_hash_xxh3(seq: str, ignore_case: bool = True) -> str:
    """Return a hex xxh3-64 hash, ignoring sequence case by default.

    With ignore_case=True, uppercase the sequence before hashing. Set False
    to hash the original case.

    Falls back to blake2b if xxhash is unavailable (both already used by
    sequences.remove_duplicates)."""
    from rolypoly.utils.bio.sequences import hash_bytes

    field = (seq.upper() if ignore_case else seq).encode("utf-8")
    return format(hash_bytes(field), "016x")


def dereplicate_fasta(
    input_file: Union[str, Path],
    output_file: Union[str, Path],
    stats_file: Optional[Union[str, Path]] = None,
    redundancy_file: Optional[Union[str, Path]] = None,
    prefix: Optional[str] = None,
    ignore_case: bool = True,
    batch_size: int = 4096,
    line_width: int = 0,
    logger=None,
) -> pl.DataFrame:
    """Dereplicate identical sequences in a single, low-memory streaming pass.

    Reads the input FASTA in batches via Needletail, computes
    per-sequence length / GC / N-count natively (the ``.seq`` expressions) and an
    ``xxh3`` content hash, keeps the first occurrence of each unique sequence, and
    writes the representatives to ``output_file`` while streaming (only the hash
    set + compact per-representative metadata are held in RAM -- never all
    sequences at once).

    This is meant to replace the seqkit-rmdup + extra intermediate-FASTA approach
    in the assembly step: one pass yields the dereplicated FASTA, the per-contig
    stats (``contigs_id_map``-style: old id, new id, length, gc, n_count, hash) and
    the redundancy map (representative -> collapsed members), so the raw
    ``all_contigs.fasta`` / ``all_contigs_renamed.fasta`` copies are no longer
    needed. Supplying a prefix adds a streaming pass to rewrite headers.

    Args:
        input_file: FASTA path to dereplicate.
        output_file: destination FASTA for the unique representatives.
        stats_file: optional TSV/parquet for the per-representative stats table.
        redundancy_file: optional TSV mapping representative -> member count/list.
        prefix: if given (e.g. ``"CID"``), representatives are renamed
            ``<prefix>_<zero-padded index>`` and the stats table records old->new;
            if None, original headers (first whitespace-delimited token) are kept.
        ignore_case: hash case-insensitively (default True).
        batch_size: records read per streaming batch (RAM/speed trade-off).
        line_width: FASTA line wrapping; 0 = one line per sequence.
        logger: optional logger.

    Returns:
        polars DataFrame of the per-representative stats (also written to
        ``stats_file`` if provided) with columns: new_id (if prefix), old_id,
        seq_hash, length, gc_content, n_count, redundancy, members.
    """
    from rolypoly.utils.logging.loggit import get_logger

    logger = get_logger(logger)
    input_file = str(input_file)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    seen: dict[str, int] = {}          # hash -> representative row index
    reps: list[dict] = []              # per-representative metadata (compact)
    members: list[list[str]] = []      # per-representative collapsed member ids
    total = 0

    # Pull records off the fastx reader in fixed-size batches so at most
    # `batch_size` sequences are ever in memory at once (the whole file is never
    # materialised). Each batch becomes a small DataFrame so length/GC/N are
    # computed with the native .seq expressions rather than per-record python.
    def read_batches(path, size):
        reader = parse_fastx_file(path)
        rows = []
        for record in reader:
            rows.append((record.id, record.seq))
            if len(rows) >= size:
                yield pl.DataFrame(rows, schema=["header", "sequence"], orient="row")
                rows = []
        if rows:
            yield pl.DataFrame(rows, schema=["header", "sequence"], orient="row")

    with open(output_file, "w") as out_fh:
        for batch in read_batches(input_file, batch_size):
            batch = batch.with_columns([
                pl.col("sequence").seq.length().alias("length"),
                (pl.col("sequence").seq.gc_content()).round(4).alias("gc_content"),
                pl.col("sequence").seq.n_count().alias("n_count"),
            ])
            headers = batch["header"].to_list()
            seqs = batch["sequence"].to_list()
            lengths = batch["length"].to_list()
            gcs = batch["gc_content"].to_list()
            ns = batch["n_count"].to_list()
            for header, seq, length, gc, n in zip(headers, seqs, lengths, gcs, ns):
                total += 1
                old_id = header.split()[0] if header else header
                h = seq_hash_xxh3(seq, ignore_case=ignore_case)
                idx = seen.get(h)
                if idx is None:
                    seen[h] = len(reps)
                    reps.append({"old_id": old_id, "seq_hash": h,
                                 "length": int(length), "gc_content": gc,
                                 "n_count": int(n)})
                    members.append([old_id])
                    # Stream the representative straight to the output FASTA.
                    out_id = old_id  # renamed below in a second cheap pass if prefix
                    if line_width and line_width > 0:
                        wrapped = "\n".join(seq[i:i + line_width]
                                            for i in range(0, len(seq), line_width))
                    else:
                        wrapped = seq
                    out_fh.write(f">{out_id}\n{wrapped}\n")
                else:
                    members[idx].append(old_id)

    stats = pl.DataFrame(reps) if reps else pl.DataFrame(
        schema={"old_id": pl.Utf8, "seq_hash": pl.Utf8, "length": pl.Int64,
                "gc_content": pl.Float64, "n_count": pl.Int64})
    stats = stats.with_columns([
        pl.Series("redundancy", [len(m) for m in members], dtype=pl.Int64),
        pl.Series("members", [";".join(m) for m in members], dtype=pl.Utf8),
    ])

    # Optional renaming to <prefix>_<index>. Because representatives were written
    # with their original id, we rewrite the FASTA headers in a cheap second pass
    # (streaming, ids only) so the output matches the stats table.
    if prefix is not None and stats.height:
        pad = len(str(stats.height))
        new_ids = [f"{prefix}_{str(i + 1).zfill(pad)}" for i in range(stats.height)]
        stats = stats.with_columns(pl.Series("new_id", new_ids)).select(
            ["new_id", "old_id", "seq_hash", "length", "gc_content", "n_count",
             "redundancy", "members"])
        rename_map = dict(zip(stats["old_id"].to_list(), new_ids))
        tmp = output_file.with_suffix(output_file.suffix + ".tmp")
        with open(output_file) as src, open(tmp, "w") as dst:
            for line in src:
                if line.startswith(">"):
                    old = line[1:].split()[0].rstrip("\n")
                    dst.write(f">{rename_map.get(old, old)}\n")
                else:
                    dst.write(line)
        tmp.replace(output_file)

    if stats_file:
        stats_file = str(stats_file)
        if stats_file.endswith((".parquet", ".pq")):
            stats.write_parquet(stats_file)
        else:
            stats.write_csv(stats_file, separator="\t")
    if redundancy_file:
        red = stats.filter(pl.col("redundancy") > 1).select(
            [c for c in ("new_id", "old_id") if c in stats.columns][:1]
            + ["redundancy", "members"])
        red.write_csv(str(redundancy_file), separator="\t")

    logger.info(
        "dereplicate_fasta: %d sequences -> %d unique (%d collapsed) written to %s",
        total, stats.height, total - stats.height, output_file,
    )
    return stats
