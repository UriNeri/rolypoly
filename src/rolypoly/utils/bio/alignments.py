"""Alignments (MSAs, HMMs, and collection of them) and mapping utility functions."""

import gzip
import io
import json
import logging
import re
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, TextIO, Union

import polars as pl
import pyhmmer
from rich.progress import track

from rolypoly.utils.logging.loggit import get_logger
from rolypoly.utils.various import find_files_by_extension, run_command_comp


def sam_record_matches_pair_filters(
    fields: list[str], concordant: bool = False, proper: bool = False,
    mapped_only: bool = False,
    mapped_templates_only: bool = False,
) -> bool:
    """Return whether one SAM record satisfies requested mate-pair filters.

    ``concordant`` means that both mates are mapped to the same reference in
    inward-facing FR orientation. ``proper`` follows the mapper-defined SAM
    proper-pair flag (0x2), which may additionally enforce an inferred fragment
    length distribution.

    ``mapped_only`` removes records flagged unmapped (0x4), not mapped reads
    whose mates are unmapped (0x8). Secondary/supplementary hits remain.
    ``mapped_templates_only`` also retains unmapped paired reads whose mates
    map, dropping only unmapped single reads and fully unmapped pairs.
    """
    if mapped_only or mapped_templates_only:
        if len(fields) < 11:
            raise ValueError("Invalid SAM record: expected at least 11 fields.")
        flag = int(fields[1])
        if flag & 0x4 and (
            mapped_only or not flag & 0x1 or flag & 0x8
        ):
            return False
    if not concordant and not proper:
        return True
    if len(fields) < 9:
        return False

    flag = int(fields[1])
    if not flag & 0x1 or flag & 0x4 or flag & 0x8:
        return False
    if proper and not flag & 0x2:
        return False
    if not concordant:
        return True

    reference = fields[2]
    mate_reference = fields[6]
    if reference == "*" or mate_reference not in {"=", reference}:
        return False

    reverse = bool(flag & 0x10)
    mate_reverse = bool(flag & 0x20)
    if reverse == mate_reverse:
        return False

    position = int(fields[3])
    mate_position = int(fields[7])
    if position <= 0 or mate_position <= 0:
        return False
    return (not reverse and position <= mate_position) or (
        reverse and position >= mate_position
    )


def filter_sam_stream(
    source: Iterable[str], destination: TextIO,
    concordant: bool = False, proper: bool = False,
    mapped_only: bool = False, mapped_templates_only: bool = False,
) -> tuple[int, int]:
    """Copy SAM lines through shared record filters without buffering records."""
    read_count = 0
    written_count = 0
    for line in source:
        if line.startswith("@"):
            destination.write(line)
            continue
        read_count += 1
        fields = line.rstrip("\n").split("\t")
        if sam_record_matches_pair_filters(
            fields, concordant=concordant, proper=proper,
            mapped_only=mapped_only,
            mapped_templates_only=mapped_templates_only,
        ):
            destination.write(line)
            written_count += 1
    return read_count, written_count


def filter_sam_by_pair_status(
    sam_path: str | Path, concordant: bool = False, proper: bool = False,
    mapped_only: bool = False,
    mapped_templates_only: bool = False,
) -> tuple[int, int]:
    """Filter SAM records in place by mapping and optional mate-pair status."""
    sam_path = Path(sam_path)
    compressed = sam_path.suffix.lower() == ".gz"
    temporary_path = sam_path.with_name(f".{sam_path.name}.pair-filter.tmp")
    open_input = gzip.open if compressed else open
    open_output = gzip.open if compressed else open
    try:
        with (
            open_input(sam_path, "rt", encoding="utf-8") as source,
            open_output(temporary_path, "wt", encoding="utf-8") as destination,
        ):
            read_count, written_count = filter_sam_stream(
                source, destination, concordant=concordant, proper=proper,
                mapped_only=mapped_only,
                mapped_templates_only=mapped_templates_only,
            )
        temporary_path.replace(sam_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    return read_count, written_count


def find_msa_files(
    input_path: Union[str, Path],
    extensions: List[str] = None,
    logger: Optional[logging.Logger] = None,
) -> List[Path]:
    """Find all Multiple Sequence Alignment files in a directory or return single file.

    Args:
        input_path: Path to directory or file
        extensions: List of extensions to look for
        logger: Logger instance

    Returns:
        List of MSA file paths
    """
    if extensions is None:
        extensions = ["*.faa", "*.afa", "*.aln", "*.msa"]

    return find_files_by_extension(input_path, extensions, "MSA files", logger)


def calculate_percent_identity(cigar_string: str, num_mismatches: int) -> float:
    """Calculate sequence identity percentage from CIGAR string and edit distance.

    Computes the percentage identity between aligned sequences using the CIGAR
    string from an alignment and the number of mismatches (NM tag).

    Args:
        cigar_string (str): CIGAR string from sequence alignment
        num_mismatches (int): Number of mismatches (edit distance)

    Returns:
        float: Percentage identity between sequences (0-100)

    Note:
        The calculation considers matches (M), insertions (I), deletions (D),
        and exact matches (=) from the CIGAR string.

    Example:
         print(calculate_percent_identity("100M", 0))
         100.0
         print(calculate_percent_identity("100M", 2))
         98.0
    """

    cigar_tuples = re.findall(r"(\d+)([MIDNSHPX=])", cigar_string)
    matches = sum(
        int(length) for length, op in cigar_tuples if op in {"M", "=", "X"}
    )
    total_length = sum(
        int(length)
        for length, op in cigar_tuples
        if op in {"M", "I", "D", "=", "X"}
    )
    return (matches - num_mismatches) / total_length * 100


def find_hmm_files(
    input_path: Union[str, Path],
    extensions: List[str] = None,
    logger: Optional[logging.Logger] = None,
) -> List[Path]:
    """Find all HMM files in a directory or return single file.

    Args:
        input_path: Path to directory or file
        extensions: List of extensions to look for
        logger: Logger instance

    Returns:
        List of HMM file paths
    """
    if extensions is None:
        extensions = ["*.hmm"]

    return find_files_by_extension(input_path, extensions, "HMM files", logger)


def validate_database_directory(
    database_path: Union[str, Path],
    expected_types: List[str] = None,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Union[str, List[Path]]]:
    """Validate and categorize database directory contents.

    This function handles the common pattern of validating custom database directories
    that can contain either HMM files or MSA files that need to be converted to HMMs.

    Args:
        database_path: Path to database file or directory
        expected_types: List of expected file types ("hmm", "msa", "fasta")
        logger: Logger instance

    Returns:
        Dictionary containing:
        - type: "hmm_file", "hmm_directory", "msa_file", "msa_directory", "mixed", "invalid"
        - files: List of relevant files found
        - message: Human-readable description
    """
    logger = get_logger(logger)
    database_path = Path(database_path)

    if expected_types is None:
        expected_types = ["hmm", "msa"]

    result = {"type": "invalid", "files": [], "message": ""}

    if not database_path.exists():
        result["message"] = f"Database path {database_path} does not exist"
        return result

    if database_path.is_file():
        # Single file - determine type
        if database_path.suffix == ".hmm":
            result["type"] = "hmm_file"
            result["files"] = [database_path]
            result["message"] = f"Single HMM file: {database_path.name}"
        elif database_path.suffix in [".faa", ".afa", ".aln", ".msa"]:
            result["type"] = "msa_file"
            result["files"] = [database_path]
            result["message"] = f"Single MSA file: {database_path.name}"
        else:
            result["message"] = f"Unsupported file type: {database_path.suffix}"

        return result

    elif database_path.is_dir():
        # Directory - analyze contents
        hmm_files = find_hmm_files(database_path, logger=logger)
        msa_files = find_msa_files(database_path, logger=logger)

        if hmm_files and not msa_files:
            result["type"] = "hmm_directory"
            result["files"] = hmm_files
            result["message"] = f"Directory with {len(hmm_files)} HMM files"
        elif msa_files and not hmm_files:
            result["type"] = "msa_directory"
            result["files"] = msa_files
            result["message"] = f"Directory with {len(msa_files)} MSA files"
        elif hmm_files and msa_files:
            result["type"] = "mixed"
            result["files"] = hmm_files + msa_files
            result["message"] = (
                f"Mixed directory: {len(hmm_files)} HMM files, {len(msa_files)} MSA files"
            )
        else:
            result["message"] = "Directory contains no HMM or MSA files"

        return result

    result["message"] = f"Path {database_path} is neither file nor directory"
    return result


def get_hmmali_length(domain) -> int:
    """Get the alignment length of an HMM domain."""
    return domain.alignment.hmm_to - domain.alignment.hmm_from + 1


def get_hmm_coverage(domain) -> float:
    """Calculate the HMM coverage of a domain alignment."""
    return get_hmmali_length(domain) / domain.alignment.hmm_length


def search_hmmdb(
    amino_file: Union[str, Path],
    db_path: Union[str, Path],
    output: Union[str, Path],
    threads: int,
    logger=None,
    inc_e=0.001,
    mscore=20,
    min_ali_len=10,
    match_region=False,
    full_qseq=False,
    ali_str=False,
    output_format="modomtblout",
    pyhmmer_hmmsearch_args=None,
    include_alignment_path=False,
):
    """Search an HMM database using pyhmmer.

    Performs a profile HMM search against a database using pyhmmer, with configurable output formats
    and filtering options.

    Args:
      amino_file(str): Path to the amino acid sequence file in FASTA format
      db_path(str): Path to the HMM database file
      output(str): Path where the output file will be written
      threads(int): Number of CPU threads to use for the search
      logger(logging.Logger, optional): Logger object for debug messages.
      inc_e(float, optional): Inclusion E-value threshold; applied to the per-target (``E``, ``incE``) and per-domain (``incdomE``) pyhmmer thresholds, so only domains passing it are reported.
      mscore(float, optional): Minimum score threshold for reporting domains.
      min_ali_len(int, optional): Minimum alignment length for reporting domains.
      match_region(bool, optional): Include aligned region in output. Only works with modomtblout format.
      full_qseq(bool, optional): Include full query sequence in output. Only works with modomtblout format.
      ali_str(bool, optional): Include alignment string in output. Only works with modomtblout format.
      output_format(str, optional): Format of the output file. One of: "modomtblout", "domtblout", "tblout".
      include_alignment_path(bool, optional): Include the profile and query
        alignment strings and a stable per-hit domain ordinal.

    Returns:
        str: Path to the output file containing search results

    Note:
      The modomtblout format is a modified domain table output that includes additional columns (like coverage, alignment string, query sequence, etc).
      match_region, full_qseq, and ali_str only work with modomtblout format.
      pyhmmer_hmmsearch_args(dict, optional): Additional arguments to pass to pyhmmer.hmmsearch; they override the thresholds derived from inc_e and mscore. (Default value = None)

    Example:
      ### Basic search with default parameters
      search_hmmdb("proteins.faa", "pfam.hmm", "results.txt", threads=4)
      ### Search with custom settings and full alignment info
      search_hmmdb("proteins.faa", "pfam.hmm", "results.txt", threads=4,
      inc_e=0.01, match_region=True, ali_str=True)
    """

    if logger:
        logger.debug(
            f"Starting pyhmmer search against {db_path} with {threads} threads"
        )

    format_dict = {
        "tblout": "targets",
        "domtblout": "domains",
        "modomtblout": "modomtblout",
    }

    # TODO: benchmark a large, memory-bounded DigitalSequenceBlock if iterative
    # SequenceFile loading is too slow; never prefetch an unbounded input on OOM-prone data.
    seq_file = pyhmmer.easel.SequenceFile(amino_file, digital=True, format="fasta")
    # see https://pyhmmer.readthedocs.io/en/stable/api/plan7/results.html#pyhmmer.plan7.TopHits for format (though I changed it a bit)
    mod_title_domtblout = [
        "query_full_name",
        "hmm_full_name",
        "profile_accession",
        "hmm_len",
        "qlen",
        "full_hmm_evalue",
        "full_hmm_score",
        "full_hmm_bias",
        "this_dom_score",
        "this_dom_bias",
        "hmm_from",
        "hmm_to",
        "q1",
        "q2",
        "env_from",
        "env_to",
        "hmm_cov",
        "ali_len",
        "dom_desc",
    ]
    mod_title_domtblout.extend(
        name
        for name, value in {
            "aligned_region": match_region,
            "full_qseq": full_qseq,
            "identity_str": ali_str,
            "domain_index": include_alignment_path,
            "profile_alignment": include_alignment_path,
            "query_alignment": include_alignment_path,
        }.items()
        if value
    )
    og_domtblout_title = [
        "#                                                                                                                --- full sequence --- -------------- this domain -------------   hmm coord   ali coord   env coord",
        "# target name        accession   tlen query name                                               accession   qlen   E-value  score  bias   #  of  c-Evalue  i-Evalue  score  bias  from    to  from    to  from    to  acc description of target",
        "#------------------- ---------- -----                                     -------------------- ---------- ----- --------- ------ ----- --- --- --------- --------- ------ ----- ----- ----- ----- ----- ---- ---------------------",
    ]
    og_tblout = [
        "#                                                                                                   --- full sequence ---- --- best 1 domain ---- --- domain number estimation ----",
        "# target name        accession  query name                                               accession    E-value  score  bias   E-value  score  bias   exp reg clu  ov env dom rep inc description of target",
        "#------------------- ----------                                     -------------------- ---------- --------- ------ ----- --------- ------ -----   --- --- --- --- --- --- --- --- ---------------------",
    ]

    output = Path(output)
    search_output = output.with_suffix(output.suffix + ".search") if full_qseq else output
    matched_ids = set()
    with open(search_output, "wb") as outfile, seq_file:
        if output_format == "modomtblout":
            outfile.write(
                "\t".join(mod_title_domtblout).encode("utf-8") + b"\n"
            )
        else:
            outfile.write(
                "\n".join(
                    (
                        og_tblout
                        if output_format == "tblout"
                        else og_domtblout_title
                    )
                )
                + "\n"
            )
        search_kwargs = {
            "T": mscore,
            "E": inc_e,
            "incE": inc_e,
            "incdomE": inc_e,
            **(pyhmmer_hmmsearch_args or {}),
        }
        with pyhmmer.plan7.HMMFile(db_path) as hmms:
            for hits in pyhmmer.hmmsearch(
                hmms,
                seq_file,
                cpus=threads,
                **search_kwargs,
            ):
                if output_format != "modomtblout":
                    # writes hits
                    hits.write(
                        outfile, format=format_dict[output_format], header=False
                    )
                    continue
                else:
                    if len(hits) >= 1:
                        for hit in hits:
                            hit_desc = hit.description or ""
                            hit_name = hit.name
                            # join the prot name and acc into a single string because God knows why there are spaces in fasta headers
                            full_prot_name = f"{hit_name} {hit_desc}"
                            if full_qseq:
                                matched_ids.add(full_prot_name.rstrip())
                            for domain_index, domain in enumerate(
                                hit.domains, start=1
                            ):
                                if not domain.included:
                                    continue
                                # Get alignment length
                                alignment_length = get_hmmali_length(domain)
                                if alignment_length < min_ali_len:
                                    continue

                                # Calculate hmm_coverage
                                hmm_coverage = get_hmm_coverage(domain)

                                dom_desc = hits.query.description or ""

                                accession = hits.query.accession
                                profile_acc = accession if accession is not None else ""

                                outputline = [
                                    f"{full_prot_name}",  # query_full_name
                                    f"{hits.query.name}",  # hmm_full_name
                                    profile_acc,  # profile_accession
                                    f"{domain.alignment.hmm_length}",  # hmm_len
                                    f"{hit.length}",  # qlen
                                    f"{hit.evalue}",  # full_hmm_evalue
                                    f"{hit.score}",  # full_hmm_score
                                    f"{hit.bias}",  # full_hmm_bias
                                    f"{domain.score}",  # this_dom_score
                                    f"{domain.bias}",  # this_dom_bias
                                    f"{domain.alignment.hmm_from}",  # hmm_from
                                    f"{domain.alignment.hmm_to}",  # hmm_to
                                    f"{domain.alignment.target_from}",  # q1
                                    f"{domain.alignment.target_to}",  # q2
                                    f"{domain.env_from}",  # env_from
                                    f"{domain.env_to}",  # env_to
                                    f"{hmm_coverage}",  # hmm_cov
                                    f"{alignment_length}",  # ali_len
                                    dom_desc,  # I think this is description of the target hit.
                                ]
                                if match_region:
                                    outputline.append(
                                        f"{domain.alignment.target_sequence}"
                                    )
                                if full_qseq:
                                    outputline.append("")
                                if ali_str:
                                    outputline.append(
                                        f"{domain.alignment.identity_sequence}"
                                    )
                                if include_alignment_path:
                                    outputline.extend(
                                        (
                                            str(domain_index),
                                            f"{domain.alignment.hmm_sequence}",
                                            f"{domain.alignment.target_sequence}",
                                        )
                                    )
                                outfile.write(
                                    ("\t".join(outputline) + "\n").encode()
                                )
    if full_qseq:
        from rolypoly.utils.bio.polars_fastx import from_fastx_lazy

        full_sequences = {}
        if matched_ids:
            for batch in from_fastx_lazy(amino_file).filter(
                pl.col("header").is_in(matched_ids)
            ).collect_batches():
                full_sequences.update(
                    dict(zip(batch["header"], batch["sequence"], strict=True))
                )
        with search_output.open("rb") as source, output.open("wb") as destination:
            for line in source:
                if line.startswith(b"query_full_name\t"):
                    destination.write(line)
                    continue
                fields = line.rstrip(b"\n").split(b"\t")
                fields[mod_title_domtblout.index("full_qseq")] = full_sequences.get(
                    fields[0].decode().rstrip(), ""
                ).encode()
                destination.write(b"\t".join(fields) + b"\n")
        search_output.unlink()
    return output


def hmm_fetch(
    hmm_db: Union[str, Path],
    accessions: List[str],
    output: Union[str, Path],
    binary: bool = False,
    strip_after_char: str = "",
    invert: bool = False,
    wrap: bool = False,
    logger: Optional[logging.Logger] = None,
):
    """Fetch specific HMMs from an HMM database by accession. sort of like hmmfetch.

    Args:
        hmm_db: str or Path, path to the HMM database
        accessions: List of str, list of HMM accessions to fetch
        output: str or Path, path to save the fetched HMMs
        binary: bool, whether to write the output in binary format (Default value = False)
        strip_after_char: str, character after which to strip accession for matching (Default value = "")
        invert: bool, if True, fetch HMMs NOT in accessions list (Default value = False)
        wrap: bool, if True, use substring matching instead of exact matching (Default value = False)
        logger: logging.Logger, optional logger for debug output

    Returns:
        dict: Statistics containing 'hmms_processed' and 'hmms_written'
    """
    logger = get_logger(logger)
    hmm_db = Path(hmm_db)
    output = Path(output)

    # Optimize for lookup pattern
    accessions_exact = set()  # For exact matches
    accessions_patterns = []  # For substring patterns

    if wrap:
        # Use list for substring matching
        accessions_patterns = [
            t.split(strip_after_char)[0] if strip_after_char else t
            for t in accessions
        ]
    else:
        # Use set for fast O(1) lookup
        accessions_exact = {
            t.split(strip_after_char)[0] if strip_after_char else t
            for t in accessions
        }

    if not hmm_db.exists():
        raise FileNotFoundError(f"HMM database {hmm_db} not found")

    if logger:
        mode_str = "excluding" if invert else "fetching"
        match_str = "substring" if wrap else "exact"
        logger.info(
            f"{mode_str.capitalize()} HMMs ({match_str} match) from database {hmm_db} to {output}"
        )

    hmms_processed = 0
    hmms_written = 0

    with pyhmmer.plan7.HMMFile(hmm_db) as hmms:
        with open(output, "wb") as outfh:
            if not invert:
                # Normal mode: include matching HMMs
                if not wrap:
                    # Fast exact match (default, most common case)
                    target_accessions = accessions_exact.copy()
                    for hmm in hmms:
                        hmms_processed += 1
                        hmm_acc = str(hmm.accession or "").strip()
                        if strip_after_char:
                            hmm_acc = hmm_acc.split(strip_after_char)[0]

                        if hmm_acc in target_accessions:
                            hmm.write(outfh, binary=binary)
                            hmms_written += 1
                            target_accessions.remove(hmm_acc)
                            if logger:
                                logger.debug(f"Fetched HMM {hmm_acc}")
                            # Early exit if all found
                            if not target_accessions:
                                break
                else:
                    # Substring match
                    for hmm in hmms:
                        hmms_processed += 1
                        hmm_acc = str(hmm.accession or "").strip()
                        if strip_after_char:
                            hmm_acc = hmm_acc.split(strip_after_char)[0]

                        if any(
                            pattern in hmm_acc
                            for pattern in accessions_patterns
                        ):
                            hmm.write(outfh, binary=binary)
                            hmms_written += 1
                            if logger:
                                logger.debug(f"Fetched HMM {hmm_acc}")
            else:
                # Inverted mode: exclude matching HMMs
                if not wrap:
                    # Exact match exclusion
                    for hmm in hmms:
                        hmms_processed += 1
                        hmm_acc = str(hmm.accession or "").strip()
                        if strip_after_char:
                            hmm_acc = hmm_acc.split(strip_after_char)[0]

                        if hmm_acc not in accessions_exact:
                            hmm.write(outfh, binary=binary)
                            hmms_written += 1
                            if logger:
                                logger.debug(f"Fetched HMM {hmm_acc}")
                else:
                    # Substring match exclusion
                    for hmm in hmms:
                        hmms_processed += 1
                        hmm_acc = str(hmm.accession or "").strip()
                        if strip_after_char:
                            hmm_acc = hmm_acc.split(strip_after_char)[0]

                        if not any(
                            pattern in hmm_acc
                            for pattern in accessions_patterns
                        ):
                            hmm.write(outfh, binary=binary)
                            hmms_written += 1
                            if logger:
                                logger.debug(f"Fetched HMM {hmm_acc}")

    if logger:
        logger.info(
            f"Processed {hmms_processed} HMMs, written {hmms_written} to {output}"
        )

    return {"hmms_processed": hmms_processed, "hmms_written": hmms_written}


def hmm_filter(
    hmm_db: Union[str, Path],
    keywords: List[str],
    output: Union[str, Path],
    binary: bool = False,
    invert: bool = False,
    case_sensitive: bool = False,
    logger: Optional[logging.Logger] = None,
):
    """Filter HMMs from a database based on description keywords.

    Useful for removing HMMs with uninformative descriptions like "hypothetical protein",
    "domain of unknown function", etc.

    Args:
        hmm_db: str or Path, path to the HMM database
        keywords: List of str, list of keywords/phrases to search for in descriptions
        output: str or Path, path to save the filtered HMMs
        binary: bool, whether to write the output in binary format (Default value = False)
        invert: bool, if True, exclude HMMs matching keywords; if False, include only matching (Default value = False)
        case_sensitive: bool, if True, perform case-sensitive matching (Default value = False)
        logger: logging.Logger, optional logger for debug output

    Returns:
        dict: Statistics containing 'hmms_processed', 'hmms_written', and 'hmms_filtered'

    Example:
        # Remove HMMs with uninformative descriptions
        hmm_filter(
            "pfam.hmm",
            ["hypothetical", "domain of unknown function", "uncharacterized"],
            "pfam_filtered.hmm",
            invert=True  # Exclude matches
        )
    """
    logger = get_logger(logger)
    hmm_db = Path(hmm_db)
    output = Path(output)

    # Prepare keywords for matching
    if not case_sensitive:
        keywords = [kw.lower() for kw in keywords]

    if not hmm_db.exists():
        raise FileNotFoundError(f"HMM database {hmm_db} not found")

    if logger:
        mode_str = "excluding" if invert else "including"
        case_str = "case-sensitive" if case_sensitive else "case-insensitive"
        logger.info(
            f"Filtering HMMs ({mode_str} keywords, {case_str}) from {hmm_db} to {output}"
        )
        logger.info(f"Keywords: {', '.join(keywords)}")

    hmms_processed = 0
    hmms_written = 0
    hmms_filtered = 0

    with pyhmmer.plan7.HMMFile(hmm_db) as hmms:
        with open(output, "wb") as outfh:
            for hmm in hmms:
                hmms_processed += 1

                # Get HMM description, handle None case
                hmm_desc = ""
                if hmm.description is not None:
                    hmm_desc = str(hmm.description).strip()

                # Prepare for matching
                search_text = hmm_desc if case_sensitive else hmm_desc.lower()

                # Check if any keyword matches
                has_match = any(keyword in search_text for keyword in keywords)

                # Determine whether to write based on invert flag
                should_write = has_match if not invert else not has_match

                if should_write:
                    hmm.write(outfh, binary=binary)
                    hmms_written += 1
                    if logger:
                        hmm_acc = str(hmm.accession).strip() if hmm.accession else "N/A"
                        logger.debug(f"Kept HMM {hmm_acc}: {hmm_desc}")
                else:
                    hmms_filtered += 1
                    if logger:
                        hmm_acc = str(hmm.accession).strip() if hmm.accession else "N/A"
                        logger.debug(f"Filtered HMM {hmm_acc}: {hmm_desc}")

    if logger:
        logger.info(
            f"Processed {hmms_processed} HMMs: {hmms_written} written, {hmms_filtered} filtered"
        )

    return {
        "hmms_processed": hmms_processed,
        "hmms_written": hmms_written,
        "hmms_filtered": hmms_filtered,
    }


def hmm_from_msa(
    msa_file, output, alphabet="amino", set_ga=None, name=None, accession=None
):
    """Create an HMM from a multiple sequence alignment file.

    Args:
      msa_file: str or Path, path to the MSA file
      output: str or Path, path to save the HMM file
      alphabet: str, sequence alphabet type ("amino" or "dna") (Default value = "amino")
      set_ga: float or None, gathering threshold to set for the HMM (Default value = None)
      name: str or None, name for the HMM profile (Default value = None)
      accession: str or None, accession for the HMM profile (Default value = None)
    """

    # Set the alphabet
    if alphabet == "amino":
        alpha = pyhmmer.easel.Alphabet.amino()
    elif alphabet == "dna":
        alpha = pyhmmer.easel.Alphabet.dna()
    else:
        raise ValueError("alphabet must be either 'amino' or 'dna'")

    # Read the MSA file
    with pyhmmer.easel.MSAFile(
        msa_file, digital=True, alphabet=alpha
    ) as msa_file:
        msa = msa_file.read()

    # Set name and accession if provided
    if name:
        msa.name = name.encode("utf-8")
    else:
        msa.name = msa.names[0]  # .decode("utf-8")
    if accession:
        msa.accession = accession.encode("utf-8")

    # Build the HMM
    builder = pyhmmer.plan7.Builder(alpha)
    background = pyhmmer.plan7.Background(alpha)
    hmm, _, _ = builder.build_msa(msa, background)

    # Transfer metadata from MSA to HMM
    hmm.name = msa.name
    if hasattr(msa, "accession") and msa.accession is not None:
        hmm.accession = msa.accession
    # Only set description when it's non-empty (avoid empty DESC lines)
    if hasattr(msa, "description") and msa.description is not None:
        try:
            if isinstance(msa.description, bytes):
                if len(msa.description.strip()) > 0:
                    hmm.description = msa.description
            else:
                if str(msa.description).strip():
                    hmm.description = str(msa.description).encode("utf-8")
        except Exception:
            # fallback: do not set an empty description
            pass

    # Set gathering threshold if provided
    if set_ga:
        hmm.cutoffs.gathering = set_ga, set_ga

    # Write the HMM to file
    with open(output, "wb") as out_f:
        hmm.write(out_f)

    return output


def hmmdb_from_directory(
    msa_dir,
    output,
    msa_pattern="*.faa",
    info_table=None,
    name_col="MARKER",
    accs_col="ANNOTATION_ACCESSIONS",
    desc_col="ANNOTATION_DESCRIPTION",
    default_gath="1",
    gath_col=None,  # "GATHERING_THRESHOLD",
    logger: Optional[logging.Logger] = None,
    missing_include: bool = False,
    debug: bool = False,
    default_description: str = None,
    pyhmmer_builder_args: Optional[dict] = None,
    min_nseq_effective: Optional[float] = None,
    return_kept_msa_paths: bool = False,
):
    """Create a concatenated HMM database from a directory of MSA files.

    Args:
        msa_dir: str or Path, directory containing MSA files
        output: str or Path, path to save the concatenated HMM database
        msa_pattern: str, glob pattern to match MSA files
        info_table: str or Path, path to a table file containing information about the MSA files - name, accession, description. merge attempted based on the stem of the MSA file names to match the `name` column of the info table.
        name_col: str, column name in the info table to use for the HMM name
        accs_col: str, column name in the info table to use for the HMM accession (must be unique!)
        desc_col: str, column name in the info table to use for the HMM description
        gath_col: str, column name for gathering threshold
        default_gath: str, default gathering threshold if none provided in info table
        default_description: str, default description if none provided in info table
        missing_include: bool, whether to include MSAs with no matching info table entry (Default value = False)
        logger: logging.Logger, optional logger for debug output
        debug: bool, whether to enable debug logging - will override logger level if provided (Default value = False)
        pyhmmer_builder_args: optional keyword arguments passed to
            ``pyhmmer.plan7.Builder``. Existing builder defaults are preserved
            when this is not provided.
        min_nseq_effective: if provided, retain only HMMs whose
            ``nseq_effective`` is strictly greater than this value.
        return_kept_msa_paths: return ``(output, kept_msa_paths)`` instead of
            only ``output``. This is useful when another profile backend must
            be built from exactly the same filtered alignments.

    Returns:
        The output path, or ``(output, kept_msa_paths)`` when
        ``return_kept_msa_paths`` is enabled.

    """

    logger = get_logger(logger)
    if debug:
        logger.setLevel(logging.DEBUG)
    else:
        logger.setLevel(logging.INFO)
    msa_dir = Path(msa_dir)
    output = Path(output)
    default_gath = default_gath.encode(
        "utf-8"
    )  # default gathering threshold if none provided
    if default_description is not None:
        default_description = default_description.encode("utf-8")

    if info_table is not None:
        info_table = Path(info_table)
        info_table = pl.read_csv(info_table, has_header=True)
        if name_col not in info_table.columns:
            raise ValueError(f"info_table must contain a '{name_col}' column")
        some_bool = True
        cols_map = {accs_col: "accession", desc_col: "description"}  # not used?
    else:
        some_bool = False

    builder_args = dict(pyhmmer_builder_args or {})
    hmms = []
    kept_msa_paths = []
    # create a temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir = Path(temp_dir)
        files = list(msa_dir.glob(msa_pattern))
        # Process each MSA file and collect HMMs
        for msa_file in track(
            files, description="Processing MSA files", total=len(files)
        ):
            this_gath = default_gath
            with pyhmmer.easel.MSAFile(msa_file, digital=True) as msa_file_obj:
                msa = msa_file_obj.read()
            msa.name = msa_file.stem.encode("utf-8")
            # get info from the info table
            if some_bool:
                # Prefer matching on accession (unique), then fall back to name-based heuristics
                stem_parts = msa_file.stem.split(".")
                base_id = msa_file.stem
                if len(stem_parts) >= 2:
                    base_id = f"{stem_parts[0]}.{stem_parts[1]}"

                info = pl.DataFrame()
                # Strategy 1: exact match on accession column
                if accs_col in info_table.columns:
                    info = info_table.filter(pl.col(accs_col) == base_id)
                # Strategy 2: if no exact accession match, allow contains on accession
                if info.height == 0 and accs_col in info_table.columns:
                    info = info_table.filter(
                        pl.col(accs_col).str.contains(base_id)
                    )
                # Strategy 3: contains match on name column with the base id or full stem
                if info.height == 0:
                    info = info_table.filter(
                        pl.col(name_col).str.contains(base_id)
                        | pl.col(name_col).str.contains(msa_file.stem)
                    )
                # Strategy 4: exact match on name column with full stem
                if info.height == 0:
                    info = info_table.filter(pl.col(name_col) == msa_file.stem)

                if info.height >= 1:
                    # If multiple rows match (names can duplicate), take the first but ensure accession uniqueness
                    info_row = info.row(0, named=True)
                    # Set MSA labels from metadata
                    if (
                        name_col in info.columns
                        and info_row.get(name_col) is not None
                    ):
                        msa.name = str(info_row.get(name_col)).encode("utf-8")
                    if (
                        accs_col in info.columns
                        and info_row.get(accs_col) is not None
                    ):
                        msa.accession = str(info_row.get(accs_col)).encode(
                            "utf-8"
                        )
                    if (
                        desc_col in info.columns
                        and info_row.get(desc_col) is not None
                    ):
                        msa.description = str(info_row.get(desc_col)).encode(
                            "utf-8"
                        )
                    elif default_description is not None:
                        msa.description = default_description

                    if gath_col in info.columns:
                        this_gath = (
                            str(info_row.get(gath_col)).encode("utf-8")
                            if info_row.get(gath_col) is not None
                            else b"1"
                        )
                    else:
                        this_gath = default_gath  # default gathering threshold

                    logger.debug(
                        "Matched MSA '%s' (base_id=%s) -> accession='%s'; name='%s'; desc='%s'",
                        msa_file.name,
                        base_id,
                        info_row.get(accs_col, ""),
                        info_row.get(name_col, ""),
                        info_row.get(desc_col, ""),
                    )
                else:
                    logger.debug(
                        "No metadata match found for MSA '%s' (base_id=%s)",
                        msa_file.name,
                        base_id,
                    )
                    # Skip unmatched MSAs if missing_include is False
                    if not missing_include:
                        logger.debug(
                            "Skipping unmatched MSA '%s' (missing_include=False)",
                            msa_file.name,
                        )
                        continue
            else:
                # Do not set an empty description when no info table
                # (setting empty bytes leads to invalid HMM DESC lines)
                if hasattr(msa, "description"):
                    try:
                        msa.description = None
                    except Exception:
                        pass
            # Build the HMM
            builder = pyhmmer.plan7.Builder(msa.alphabet, **builder_args)
            background = pyhmmer.plan7.Background(msa.alphabet)
            hmm, _, _ = builder.build_msa(msa, background)
            if min_nseq_effective is not None and (
                hmm.nseq_effective is None
                or hmm.nseq_effective <= min_nseq_effective
            ):
                logger.debug(
                    "Skipping MSA '%s': nseq_effective=%s is not greater than %s",
                    msa_file.name,
                    hmm.nseq_effective,
                    min_nseq_effective,
                )
                continue

            # Transfer metadata from MSA to HMM
            hmm.name = msa.name
            # Ensure accession present: prefer MSA accession, else use MSA name as fallback
            if hasattr(msa, "accession") and msa.accession is not None:
                hmm.accession = msa.accession
            else:
                try:
                    # use msa.name if available, else generate from first sequence name
                    fallback_acc = (
                        msa.name
                        if getattr(msa, "name", None) is not None
                        else None
                    )
                    if (
                        fallback_acc is None
                        and hasattr(msa, "names")
                        and len(msa.names) > 0
                    ):
                        fallback_acc = msa.names[0]
                    if fallback_acc is None:
                        fallback_acc = b"unknown_acc"
                    hmm.accession = (
                        fallback_acc
                        if isinstance(fallback_acc, bytes)
                        else str(fallback_acc).encode("utf-8")
                    )
                except Exception:
                    hmm.accession = b"unknown_acc"
            # Ensure description present: prefer MSA description, else use a concise fallback
            desc_set = False
            if hasattr(msa, "description") and msa.description is not None:
                try:
                    if isinstance(msa.description, bytes):
                        if len(msa.description.strip()) > 0:
                            hmm.description = msa.description
                            desc_set = True
                    else:
                        if str(msa.description).strip():
                            hmm.description = str(msa.description).encode(
                                "utf-8"
                            )
                            desc_set = True
                except Exception:
                    desc_set = False
            if not desc_set:
                # Fallback description for consistency (avoid empty DESC lines)
                try:
                    name_text = (
                        msa.name.decode("utf-8")
                        if isinstance(msa.name, bytes)
                        else str(msa.name)
                    )
                except Exception:
                    name_text = "unknown"
                fallback_desc = f"No description provided for {name_text}"
                hmm.description = fallback_desc.encode("utf-8")

            # Set gathering threshold if provided (or default to 1)
            hmm.cutoffs.gathering = (float(this_gath), float(this_gath))
            hmms.append(hmm)
            kept_msa_paths.append(msa_file)
            # write the hmm to a file
            safe_name = (
                msa.name.decode("utf-8")
                if isinstance(msa.name, bytes)
                else str(msa.name)
            ).replace("/", "_")
            fh = open(temp_dir / f"{safe_name}.hmm", "wb")
            hmm.write(fh, binary=False)
            fh.close()
        # pyhmmer.hmmer.hmmpress(iter(hmms), output=output) # this is broken
        # writing all the hmms to the output, new line as seperator
        with open(output, "wb") as out_f:
            for hmm in hmms:
                hmm.write(out_f, binary=False)
                out_f.write(b"\n")
    if return_kept_msa_paths:
        return output, kept_msa_paths
    return output


def mmseqs_profile_db_from_directory(
    msa_dir,
    output,
    msa_pattern="*.faa",
    info_table=None,
    name_col="MARKER",
    accs_col="ANNOTATION_ACCESSIONS",
    desc_col="ANNOTATION_DESCRIPTION",
    match_mode: int = 1,
    match_ratio: float = 0.5,
    threads: int = 1,
):
    """Create a concatenated HMM database from a directory of MSA files.

    Args:
        msa_dir: str or Path, directory containing MSA files
        output: str or Path, path to save the concatenated HMM database
        msa_pattern: str, glob pattern to match MSA files
        info_table: str or Path, path to a table file containing information about the MSA files - name, accession, description. merge attempted based on the stem of the MSA file names to match the `name` column of the info table.
        name_col: str, column name in the info table to use for the profile name
        accs_col: str, column name in the info table to use for the profile accession
        desc_col: str, column name in the info table to use for the profile description
        match_mode: int, passed to `mmseqs msa2profile --match-mode` (0 = by first sequence, 1 = by gap fraction). Default is 1 (safer for diverse MSAs).
        match_ratio: float, passed to `mmseqs msa2profile --match-ratio` (threshold for gap fraction). Default is 0.5.
        threads: int, number of threads passed to MMseqs profile construction. Default is 1.

    Note:
        The function now uses `mmseqs msa2profile` with configurable `--match-mode` and `--match-ratio`.
        By default we set `match_mode=1` and `match_ratio=0.5` which treats columns with at least 50% residues as match states — safer for heterogeneous MSAs.
    """

    msa_dir = Path(msa_dir)
    output = Path(output)

    if info_table is not None:
        info_table = Path(info_table)
        info_table = pl.read_csv(info_table, has_header=True)
        if name_col not in info_table.columns:
            raise ValueError(f"info_table must contain a '{name_col}' column")
        some_bool = True
        # cols_map = {accs_col: "accession", desc_col: "description"}
    else:
        some_bool = False

    all_msa_blocks = []  # List to hold the content of each complete MSA block
    # Process each MSA file
    for msa_file in track(
        msa_dir.glob(msa_pattern),
        description="Processing MSA files",
        total=len(list(msa_dir.glob(msa_pattern))),
    ):
        with pyhmmer.easel.MSAFile(msa_file, digital=True) as msa_file_obj:
            msa = msa_file_obj.read()

        # Build a combined display label to force into the profile header
        marker = msa_file.stem
        accs_val = marker  # Use marker as default instead of "None"
        desc_val = ""  # Empty string instead of "None"
        if some_bool:
            info = info_table.filter(pl.col(name_col).str.contains(marker))
            if info.height == 1:
                # prefer the accession and description columns from the info table
                if accs_col in info.columns:
                    accs_val = (
                        info[accs_col].item()
                        if info[accs_col].item() is not None
                        else marker  # Use marker as fallback
                    )
                if desc_col in info.columns:
                    desc_val = (
                        info[desc_col].item()
                        if info[desc_col].item() is not None
                        else ""  # Empty string as fallback
                    )

        # Normalize to strings and build display label
        accs_str = str(accs_val)
        desc_str = str(desc_val)
        display_label = f"{marker}|{accs_str}|{desc_str}"

        # Set MSA-level metadata so Stockholm writer will include GF tags
        try:
            msa.name = display_label.encode("utf-8")
        except Exception:
            msa.name = msa_file.stem.encode("utf-8")
        try:
            msa.accession = accs_str.encode("utf-8")
        except Exception:
            pass
        try:
            # Only set description when non-empty to avoid empty DESC lines
            if str(desc_str).strip():
                msa.description = desc_str.encode("utf-8")
        except Exception:
            pass

        # Also replace the first sequence header to the display label so mmseqs
        # will see a clear, unique identifier for the profile
        try:
            if hasattr(msa, "names") and len(msa.names) > 0:
                msa.names[0] = display_label.encode("utf-8")
        except Exception:
            # not critical; proceed
            pass

        # Write the complete MSA block content to a bytes buffer
        temp_buffer = io.BytesIO()

        # Rely on pyhmmer's msa.write to include the final '//' footer
        msa.write(format="stockholm", fh=temp_buffer)

        # Post-process the Stockholm block to explicitly include GF tags
        # for ID (display label), AC (accessions), and DE (description).
        # This ensures mmseqs convertmsa picks up the desired profile header.
        raw_block = temp_buffer.getvalue()
        try:
            text_block = raw_block.decode("utf-8")
        except Exception:
            text_block = raw_block.decode("latin-1")

        lines = text_block.splitlines()
        gf_lines = [
            f"#=GF ID {display_label}",
            f"#=GF AC {accs_str}",
            f"#=GF DE {desc_str}",
        ]
        if len(lines) > 0 and lines[0].startswith("# STOCKHOLM"):
            # Insert GF lines after the STOCKHOLM header
            lines[1:1] = gf_lines
            new_text = "\n".join(lines) + "\n"
        else:
            # Prepend a STOCKHOLM header and the GF lines
            new_text = (
                "# STOCKHOLM 1.0\n" + "\n".join(gf_lines) + "\n" + text_block
            )

        msa_block = new_text.encode("utf-8")
        all_msa_blocks.append(msa_block)

    # create a temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_dir = Path(temp_dir)
        # Write all collected blocks to the final output file
        all_sto = temp_dir / "all_msas.sto"
        with open(all_sto, "wb") as msa_sto_fh:
            msa_sto_fh.write(b"".join(all_msa_blocks))

        # ensure output parent exists
        output.parent.mkdir(parents=True, exist_ok=True)

        # Convert the combined Stockholm MSAs into an MMseqs MSA DB and then into a profile DB
        msa_db = temp_dir / "msa_db"
        try:
            # mmseqs convertmsa <sto> <msa_db>
            run_command_comp(
                "mmseqs",
                positional_args=["convertmsa", str(all_sto), str(msa_db)],
                positional_args_location="start",
                return_final_cmd=True,
                check_status=True,
                check_output=False,
            )

            # mmseqs msa2profile <msa_db> <output> --match-mode X --match-ratio Y
            run_command_comp(
                "mmseqs",
                positional_args=["msa2profile", str(msa_db), str(output)],
                params={
                    "match-mode": int(match_mode),
                    "match-ratio": float(match_ratio),
                    "threads": int(threads),
                },
                positional_args_location="start",
                return_final_cmd=True,
                check_status=True,
                check_output=False,
                output_file=str(output),
            )
        except Exception as e:
            raise RuntimeError(f"Failed to build mmseqs profile DB: {e}")

        return output



# NOTE: These are the recommended, config-free "unified schema" wrappers for domain
# search calls going forward. Various commands (e.g. annotate-prot) still have their
# own config-class-bound search_protein_domains_* implementations; those are left as
# they are for now and should eventually be migrated to call these instead.
def mmseqs_domain_search(
    query_faa: Union[str, Path],
    database_paths: Dict[str, Union[str, Path]],
    output_dir: Union[str, Path],
    threads: int = 1,
    evalue: float = 1e-5,
    cov: float = 0.5,
    tmp_dir: Optional[Union[str, Path]] = None,
    clean_sseqid_suffix: bool = True,
    logger: Optional[logging.Logger] = None,
) -> pl.DataFrame:
    """Search protein domains across one or more mmseqs2 databases via `easy-search`.

    Args:
        query_faa: Path to the query protein FASTA (e.g. predicted ORFs).
        database_paths: Mapping of database name -> database path.
        output_dir: Directory to write per-database `<db_name>_mmseqs2_domains.tsv` outputs.
        threads: Number of threads to use.
        evalue: E-value threshold passed to `mmseqs easy-search -e`.
        cov: Coverage threshold passed to `mmseqs easy-search -c`.
        tmp_dir: Temp directory for mmseqs (default: `output_dir/tmp`).
        clean_sseqid_suffix: Strip common MSA-derived suffixes (e.g. `.msa`) from `sseqid`.
        logger: Optional logger.

    Returns:
        pl.DataFrame with one row per database: file, description, db, tool, params, command.
    """
    logger = get_logger(logger)
    query_faa = Path(query_faa)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tmp_dir) if tmp_dir else output_dir / "tmp"

    if not query_faa.exists():
        raise FileNotFoundError(f"Query file not found: {query_faa}")
    if not database_paths:
        raise ValueError("No database paths provided for mmseqs2 domain search")

    mmseqs_columns = [
        "qseqid",
        "sseqid",
        "pident",
        "length",
        "mismatch",
        "gapopen",
        "qstart",
        "qend",
        "sstart",
        "send",
        "evalue",
        "bitscore",
        "qlen",
        "tlen",
    ]
    suffix_pattern = r"(?:\.faa\.msa\.Cons\.msa|\.msa\.Cons\.msa|\.Cons\.msa|\.faa\.msa|\.msa)$"

    records = []
    logger.info(f"Using {', '.join(database_paths.keys())} for domain search")
    for db_name, db_path in database_paths.items():
        logger.info(f"Searching {db_name} for domains")
        output_file = output_dir / f"{db_name}_mmseqs2_domains.tsv"
        mmseqs_easy_search(
            query=query_faa,
            target=db_path,
            output=output_file,
            tmp_dir=tmp_dir,
            threads=threads,
            evalue=evalue,
            cov=cov,
            logger=logger,
        )
        if clean_sseqid_suffix and output_file.exists() and output_file.stat().st_size > 0:
            try:
                cleaned = pl.read_csv(
                    output_file,
                    separator="\t",
                    has_header=False,
                    new_columns=mmseqs_columns,
                ).with_columns(
                    pl.col("sseqid")
                    .str.replace_all(suffix_pattern, "", literal=False)
                    .alias("sseqid")
                )
                cleaned.write_csv(output_file, separator="\t", include_header=False)
            except pl.exceptions.NoDataError:
                logger.debug(f"No data found in {output_file}, skipping suffix cleanup")
        records.append(
            {
                "file": str(output_file),
                "description": f"protein domains for {db_name}",
                "db": db_name,
                "tool": "mmseqs2",
                "params": str({"evalue": evalue, "cov": cov}),
                "command": f"ext. call mmseqs2: mmseqs easy-search {query_faa} {db_path} {output_file} {tmp_dir} -t {threads} -e {evalue} -c {cov}",
            }
        )
        logger.info(f"Finished searching {db_name} for domains")
    return pl.DataFrame(records)


def diamond_domain_search(
    query_faa: Union[str, Path],
    database_paths: Dict[str, Union[str, Path]],
    output_dir: Union[str, Path],
    threads: int = 1,
    evalue: float = 1e-5,
    logger: Optional[logging.Logger] = None,
) -> pl.DataFrame:
    """Search protein sequences across one or more DIAMOND databases via `diamond blastp`.

    Args:
        query_faa: Path to the query protein FASTA (e.g. predicted ORFs).
        database_paths: Mapping of database name -> database path.
        output_dir: Directory to write per-database `<db_name>_diamond_domains.tsv` outputs.
        threads: Number of threads to use.
        evalue: E-value threshold passed to `diamond blastp --evalue`.
        logger: Optional logger.

    Returns:
        pl.DataFrame with one row per database: file, description, db, tool, params, command.

    Note:
        This isn't a "domain" search in the "profile" sense of the term, rather we use representative sequences (e.g. from uniref50) as a proxy for domain detection.
    """
    logger = get_logger(logger)
    query_faa = Path(query_faa)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not query_faa.exists():
        raise FileNotFoundError(f"Query file not found: {query_faa}")
    if not database_paths:
        raise ValueError("No database paths provided for diamond domain search")

    records = []
    logger.info(f"Using {', '.join(database_paths.keys())} for domain search")
    for db_name, db_path in database_paths.items():
        logger.info(f"Searching {db_name} for domains")
        output_file = output_dir / f"{db_name}_diamond_domains.tsv"
        run_command_comp(
            "diamond",
            positional_args=["blastp"],
            positional_args_location="start",
            params={
                "query": str(query_faa),
                "db": str(db_path),
                "out": str(output_file),
                "threads": threads,
                "outfmt": "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen",
                "evalue": evalue,
            },
            logger=logger,
            output_file=str(output_file),
        )
        records.append(
            {
                "file": str(output_file),
                "description": f"protein domains for {db_name}",
                "db": db_name,
                "tool": "diamond",
                "params": str({"evalue": evalue}),
                "command": f"ext. call diamond: diamond blastp -d {db_path} -q {query_faa} -o {output_file} -t {threads} -e {evalue}",
            }
        )
        logger.info(f"Finished searching {db_name} for domains")
    return pl.DataFrame(records)

def mmseqs_easy_search(
    query: Union[str, Path],
    target: Union[str, Path],
    output: Union[str, Path],
    tmp_dir: Union[str, Path],
    threads: int = 1,
    sensitivity: Optional[float] = None,
    evalue: Optional[float] = None,
    cov: Optional[float] = None,
    format_mode: int = 2,
    format_output: Optional[Union[str, List[str]]] = None,
    extra_opts: str = "",
    logger: Optional[logging.Logger] = None,
):
    """Run `mmseqs easy-search` and return the output file path.

    Thin wrapper around `mmseqs easy-search`, which (unlike `mmseqs search`) accepts
    FASTA files directly for `query`/`target` (building temporary DBs internally), so
    it does not require a separate `createdb`/`convertalis` step.

    Note: this is a recommended, config-free wrapper shape for new mmseqs search
    call-sites in this project; see also `mmseqs_convertalis` for the lower-level
    `search` + `convertalis` two-step flow used when pre-built DBs and alignment DBs
    are needed downstream. There might be some difference between easy-search and search wrt to identity reporting.
    """
    positional = ["easy-search", str(query), str(target), str(output), str(tmp_dir)]
    if extra_opts:
        # split extra options naively on whitespace
        positional.extend(str(extra_opts).split())

    params = {"threads": int(threads), "format-mode": int(format_mode)}
    if sensitivity is not None:
        params["s"] = sensitivity
    if evalue is not None:
        params["e"] = evalue
    if cov is not None:
        params["c"] = cov
    if format_output:
        params["format-output"] = (
            ",".join(format_output)
            if isinstance(format_output, list)
            else str(format_output)
        )

    run_command_comp(
        "mmseqs",
        positional_args=positional,
        params=params,
        positional_args_location="start",
        logger=logger,
        check_status=True,
        check_output=True,
        output_file=str(output),
    )
    return output


def mmseqs_convertalis(
    query_db: Union[str, Path],
    target_db: Union[str, Path],
    alignment_db: Union[str, Path],
    out_file: Union[str, Path],
    format_mode: int = 0,
    format_output: Optional[Union[str, List[str]]] = None,
    compressed: int = 0,
    threads: Optional[int] = None,
):
    """Wrapper for `mmseqs convertalis` that supports custom output columns.

    Use `format_output` to include `theader` (target header) which often contains
    richer label information (for example the GF ID/AC/DE we injected into Stockholm).
    Example format_output: 'query,theader,evalue,bits,alnlen'
    """
    params = {"format-mode": int(format_mode)}
    if format_output:
        if isinstance(format_output, list):
            fmt = ",".join(format_output)
        else:
            fmt = str(format_output)
        params["format-output"] = fmt
    if compressed:
        params["compressed"] = int(compressed)
    if threads is not None:
        params["threads"] = int(threads)

    run_command_comp(
        "mmseqs",
        positional_args=[
            "convertalis",
            str(query_db),
            str(target_db),
            str(alignment_db),
            str(out_file),
        ],
        params=params,
        check_status=True,
        check_output=True,
        output_file=str(out_file),
    )
    return out_file


def msas_to_stockholm(
    msa_dir,
    out_sto: Union[str, Path],
    msa_pattern: str = "*.faa",
    info_table: Optional[Union[str, Path]] = None,
    name_col: str = "MARKER",
    accs_col: str = "ANNOTATION_ACCESSIONS",
    desc_col: str = "ANNOTATION_DESCRIPTION",
):
    """Write a combined Stockholm file from MSAs in `msa_dir` including GF tags.

    Returns the path to the written Stockholm file (`out_sto`). This re-uses the
    logic used by `mmseqs_profile_db_from_directory` to create explicit `#=GF`
    ID/AC/DE tags so downstream `mmseqs convertmsa`/`msa2profile` can see them.
    """
    msa_dir = Path(msa_dir)
    out_sto = Path(out_sto)

    if info_table is not None:
        info_table = Path(info_table)
        info_table = pl.read_csv(info_table, has_header=True)
        some_bool = True
    else:
        some_bool = False

    all_msa_blocks = []
    for msa_file in track(
        msa_dir.glob(msa_pattern),
        description="Processing MSA files to stockholm",
        total=len(list(msa_dir.glob(msa_pattern))),
    ):
        with pyhmmer.easel.MSAFile(msa_file, digital=True) as msa_file_obj:
            msa = msa_file_obj.read()

        marker = msa_file.stem
        accs_val = marker  # Use marker as default instead of "None"
        desc_val = ""  # Empty string instead of "None"
        if some_bool:
            info = info_table.filter(pl.col(name_col).str.contains(marker))
            if info.height == 1:
                if accs_col in info.columns:
                    accs_val = (
                        info[accs_col].item() or marker
                    )  # Use marker as fallback
                if desc_col in info.columns:
                    desc_val = (
                        info[desc_col].item() or ""
                    )  # Empty string as fallback

        accs_str = str(accs_val)
        desc_str = str(desc_val)
        display_label = f"{marker}|{accs_str}|{desc_str}"

        try:
            msa.name = display_label.encode("utf-8")
        except Exception:
            msa.name = msa_file.stem.encode("utf-8")
        try:
            msa.accession = accs_str.encode("utf-8")
        except Exception:
            pass
        try:
            # Only set description when non-empty to avoid empty DESC lines
            if str(desc_str).strip():
                msa.description = desc_str.encode("utf-8")
        except Exception:
            pass
        try:
            if hasattr(msa, "names") and len(msa.names) > 0:
                msa.names[0] = display_label.encode("utf-8")
        except Exception:
            pass

        temp_buffer = io.BytesIO()
        msa.write(format="stockholm", fh=temp_buffer)
        raw_block = temp_buffer.getvalue()
        try:
            text_block = raw_block.decode("utf-8")
        except Exception:
            text_block = raw_block.decode("latin-1")

        lines = text_block.splitlines()
        gf_lines = [
            f"#=GF ID {display_label}",
            f"#=GF AC {accs_str}",
            f"#=GF DE {desc_str}",
        ]
        if len(lines) > 0 and lines[0].startswith("# STOCKHOLM"):
            lines[1:1] = gf_lines
            new_text = "\n".join(lines) + "\n"
        else:
            new_text = (
                "# STOCKHOLM 1.0\n" + "\n".join(gf_lines) + "\n" + text_block
            )

        all_msa_blocks.append(new_text.encode("utf-8"))

    out_sto.parent.mkdir(parents=True, exist_ok=True)
    with open(out_sto, "wb") as fh:
        fh.write(b"".join(all_msa_blocks))

    return out_sto


def fetchPfamMSA(
    acc,
    alignment="seed",
    compressed=False,
    logger=None,
    max_retries=5,
    output_folder=".",
    timeout=60,
    outname=None,
):
    """
    Download Pfam MSA file from InterPro for a specific Pfam ID.

    Args:
        acc(str): Pfam accession code (e.g., 'PF00001')
        alignment(str): Alignment type: 'seed', 'full', or 'uniprot' (default: 'seed')
        compressed(bool): Keep file gzipped if True (default: False)
        timeout(int): Connection timeout in seconds (default: 60)
        outname(str): Output filename without extension (default: Pfam accession)
        output_folder(str): Output directory (default: '.')
        max_retries(int): Maximum number of download retries (default: 5)
        extension(str): File extension for the downloaded MSA (default: '.sth' for Stockholm format, not sure what other options are available)
        json_metadata(bool): Whether to also save metadata as JSON next to the MSA file (default: False)

    Returns:
        str: Path to the downloaded MSA file

    Raises:
        ValueError: If Pfam ID is invalid or alignment type is not recognized
        ConnectionError: If download fails or times out

    Note:
        Simplified from ProDy package to avoid dependency (http://www.bahargroup.org/prody/manual/reference/database/index.html#pfam)
        (as in, a standalone function just to fetch Pfam MSA files from InterPro).

    """
    import gzip
    from time import sleep as time_sleep

    import requests

    DOWNLOAD_FORMATS = {"seed", "full", "uniprot"}

    PREFIX = "https://www.ebi.ac.uk/interpro/wwwapi/entry/"
    logger = get_logger(logger)

    # Validate Pfam ID
    if not re.search(r"PF\d{5}$", acc):
        raise ValueError(
            f"{acc!r} is not a valid Pfam accession code (expected format: PF#####)"
        )

    if alignment not in DOWNLOAD_FORMATS:
        raise ValueError(
            f"alignment must be one of {', '.join(DOWNLOAD_FORMATS)}"
        )

    # Build URL
    url = f"{PREFIX}pfam/{acc}/?annotation=alignment:{alignment}&download"
    extension = ".sth"  # Stockholm format

    # Download with retries
    logger.info(f"Downloading Pfam MSA for {acc} from InterPro...")
    response = None
    retry_delay = 2

    for attempt in range(max_retries):
        try:
            resp = requests.get(url, verify=False, timeout=timeout)
            resp.raise_for_status()
            response = resp.content
            json_metadata = json.loads(
                requests.get(
                    f"{PREFIX}pfam/{acc}", verify=False, timeout=timeout
                ).content
            )
            break
        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                logger.warning(
                    f"Download attempt {attempt + 1} failed: {e}. Retrying in {retry_delay}s..."
                )
                time_sleep(retry_delay)
                retry_delay = min(20, int(retry_delay * 1.5))
            else:
                raise ConnectionError(
                    f"Failed to download Pfam MSA after {max_retries} attempts: {url}"
                ) from e

    if response is None or len(response) == 0:
        raise ConnectionError(f"Empty response received from {url}")

    # Prepare output path
    outname = outname if outname is not None else acc
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    filepath = output_folder / f"{outname}_{alignment}{extension}"
    json_metadata_path = output_folder / f"{outname}_{alignment}_metadata.json"

    # Write file
    if compressed:
        # Keep compressed
        filepath = Path(str(filepath) + ".gz")
        filepath.write_bytes(response)
    else:
        # Decompress if needed
        try:
            # Try to decompress (response might be gzipped)
            decompressed = gzip.decompress(response)
            filepath.write_bytes(decompressed)
        except gzip.BadGzipFile:
            # Not gzipped, write as-is
            filepath.write_bytes(response)

    logger.info(f"Pfam MSA for {acc} written to {filepath}")

    return str(filepath)


def prettify_alignment_gap_affine(
    query_seq: str,
    ref_seq: str,
    return_ref_region: bool = False,
    return_query_region: bool = False,
    return_comp_str: bool = False,
    gap_cost: int = 3,
    extend_cost: int = 1,
) -> str:
    """Return parasail NW traceback strings in query/comp/ref style."""
    try:
        import parasail as ps  # type: ignore[import-not-found]

        ali = ps.nw_trace(
            query_seq,
            ref_seq,
            open=gap_cost,
            extend=extend_cost,
            matrix=ps.nuc44,
        ).traceback
        if return_ref_region:
            return ali.ref
        if return_query_region:
            return ali.query
        if return_comp_str:
            return ali.comp
        return f"{ali.query}\n{ali.comp}\n{ali.ref}"
    except Exception:
        if return_ref_region:
            return ref_seq
        if return_query_region:
            return query_seq
        if return_comp_str:
            return "".join(
                "|" if a == b else "." for a, b in zip(query_seq, ref_seq)
            )
        comp = "".join(
            "|" if a == b else "." for a, b in zip(query_seq, ref_seq)
        )
        return f"{query_seq}\n{comp}\n{ref_seq}"


def hamming_distance(seq_a: str, seq_b: str) -> int:
    """Hamming distance between two equal-length sequences."""
    if len(seq_a) != len(seq_b):
        raise ValueError(
            "Cannot compare sequences of different lengths with the hamming metric"
        )
    return sum(ch_a != ch_b for ch_a, ch_b in zip(seq_a, seq_b))
