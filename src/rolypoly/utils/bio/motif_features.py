"""This is still a work in progress. The final goal is to have sub-alignment regions (features) similar to those you can get from CD-search (NCBI's web RPS-blast against CDD) using CDD/PFAM or earlier/historical domain databases. For now this is focused on RdRps and uses tables (from rolypoly-db) or some hardcoded logic to get those specific narrow states/residues from the full MSAs/pHMMs, but i'd like this to eventually be generic enough to support .dat files (or whatever cd-search uses), or some how built-into the msas themselves.
This might also lead back to changes in some of the interval_ops code - right now annotate-prot and marker search logic for resolving multiple hits from multiple databases is a permissive (keeps many matches in) and I want to avoid "single orf - single matched profile" becuase of how different databases treat polyproteins (or even fused domains). If the assumption of single-domain per nucleic region can be made (current aim, but not enforced too hard), labelling regions within the subject profiles based on pre-computed all vs all + agreement on annotation can allow the use of both single domain and polyprotein/fusogenes profiles in single consolidation runs. For example a marna virus with a 2 polyproteins (one for genome replication and one for capsids) that has 3 cp_sjr domains in the structural ORF (so 3 canonically termed genes, cleaved post translation), that matched a vfam profile labelled "structural_polyprotein" - that is valid, but not as informative as 3 seperate matches to individual cp_sjr (+boundaries, +their type). This feature projection approch might eventually allow to harmonise this two. I think GFF3 / some sequence onthology format already supports something of this sort.

Select, merge and export RdRp (and other feature) motif projections.

Every profile hit that carries labelled motif states contributes evidence, not
only the best-ranked hit of a range. The best-ranked qualifying profile supplies
the broad feature span; the labelled residues are bounded by the boundaries most
overlapping qualifying profiles agree on (``select_motif_projections``).
Standalone narrow-profile detections are then nested into, or hidden behind, the
projected motifs they overlap (``merge_short_motifs``), and the placed motifs are
exported as GFF3 (``write_motif_gff``).
"""

from pathlib import Path

import polars as pl

from rolypoly.utils.bio.polars_fastx import convert_record_to_gff3_record

MOTIF_TERM_PATTERN = r"^modern_structural:[A-G]$"
STATE_COUNT_COLUMNS = (
    "mapped_state_count",
    "unresolved_state_count",
    "deleted_state_count",
    "out_of_span_state_count",
)


def covered_by_alignment(min_mapped_fraction: float) -> pl.Expr:
    """True when enough of a motif's profile states fall inside the hit's alignment.

    The fraction counts states that map onto a query residue; states outside the
    aligned span, deleted states, and unresolved residues all lower it.
    """
    total = sum(pl.col(name) for name in STATE_COUNT_COLUMNS)
    return (total > 0) & (pl.col("mapped_state_count") / total >= min_mapped_fraction)


def majority_boundary(votes: list[int], fallback: int, inner) -> int:
    """Most common vote; ties resolve to the inner boundary; no votes use the fallback."""
    if not votes:
        return fallback
    counts = {}
    for vote in votes:
        counts[vote] = counts.get(vote, 0) + 1
    top = max(counts.values())
    return inner(vote for vote, count in counts.items() if count == top)


def select_motif_projections(
    evidence: pl.DataFrame,
    min_score: float = 20.0,
    min_mapped_fraction: float = 0.3,
    min_consensus_identity: float = 0.0,
    min_occurrence_score_fraction: float = 0.5,
) -> pl.DataFrame:
    """Return one row per motif occurrence, built from all qualifying profile hits.

    A projected motif qualifies when its hit has a full-hit bitscore of at least
    ``min_score``, enough of its states lie within the alignment
    (``covered_by_alignment``), and its projected residues match the profile
    consensus at least ``min_consensus_identity`` of the time (rows without that
    value are not filtered on it).

    Qualifying hits for the same query and motif letter are grouped into
    occurrences by overlapping span. Per query and letter, the occurrence with
    the highest-scoring profile is kept, and further occurrences only when their
    best score reaches ``min_occurrence_score_fraction`` of it, so a weak,
    misregistered alignment elsewhere in the query is not reported next to the
    real motif.

    Within an occurrence the highest-scoring profile is the primary: its row,
    profile and broad span are kept. The reported residues are bounded by the
    boundaries most overlapping profiles agree on. A profile votes on a boundary
    only when its alignment continues beyond it (a motif that stops where the
    alignment starts or ends says nothing about the true boundary). Ties go to
    the inner boundary, so two disagreeing profiles intersect, while one outlier
    among many cannot trim the motif. Residues come from the union of the
    members' projected positions inside the boundaries, so alignment gaps in one
    profile do not leave holes. ``supporting_profiles`` lists the members,
    primary first; ``support_count`` counts those whose projection covers the
    reported residues; ``span_residues`` holds every known residue of the broad
    span, with ``-`` for unknown positions.
    """
    numeric = ["full_hmm_score", "consensus_identity", *STATE_COUNT_COLUMNS]
    work = evidence.with_columns(
        [
            pl.col(name).cast(pl.Float64, strict=False)
            for name in numeric
            if name in evidence.columns
        ]
    )
    if "consensus_identity" not in work.columns:
        work = work.with_columns(pl.lit(None, dtype=pl.Float64).alias("consensus_identity"))
    candidates = work.filter(
        pl.col("canonical_term_id").str.contains(MOTIF_TERM_PATTERN)
        & pl.col("projection_status").is_in(["complete", "partial"])
        & (pl.col("projected_query_positions_1based").fill_null("") != "")
        & (pl.col("full_hmm_score") >= min_score)
        & covered_by_alignment(min_mapped_fraction)
        & (
            pl.col("consensus_identity").is_null()
            | (pl.col("consensus_identity") >= min_consensus_identity)
        )
    )

    selected = []
    for group in candidates.partition_by(
        ["query_full_name", "canonical_term_id"], maintain_order=True
    ):
        remaining = sorted(
            group.iter_rows(named=True), key=lambda row: -row["full_hmm_score"]
        )
        occurrences = []
        while remaining:
            members = [remaining.pop(0)]
            start = int(members[0]["feature_query_start_1based"])
            end = int(members[0]["feature_query_end_1based"])
            outside = []
            for other in remaining:
                other_start = int(other["feature_query_start_1based"])
                other_end = int(other["feature_query_end_1based"])
                if other_start > end or other_end < start:
                    outside.append(other)
                    continue
                members.append(other)
                start, end = min(start, other_start), max(end, other_end)
            remaining = outside
            occurrences.append(members)

        best_score = occurrences[0][0]["full_hmm_score"]
        for members in occurrences:
            primary = members[0]
            if (
                members is not occurrences[0]
                and primary["full_hmm_score"] < min_occurrence_score_fraction * best_score
            ):
                continue
            lefts, rights = [], []
            residue_at = {}
            span_residue_at = {}
            states_at = {}
            for member in members:
                positions = [int(v) for v in member["projected_query_positions_1based"].split(";")]
                first, last = min(positions), max(positions)
                if first > int(member["q1"]):
                    lefts.append(first)
                if last < int(member["q2"]):
                    rights.append(last)
                for position, residue in zip(positions, member["projected_query_residues"]):
                    residue_at.setdefault(position, residue)
                for positions_key, residues_key in (
                    ("unresolved_query_positions_1based", "unresolved_query_residues"),
                    ("insertion_query_positions_1based", "insertion_query_residues"),
                ):
                    extra = str(member.get(positions_key) or "")
                    if extra:
                        for position, residue in zip(
                            (int(float(v)) for v in extra.split(";")), str(member.get(residues_key) or "")
                        ):
                            span_residue_at.setdefault(position, residue)
                if member is primary:
                    states = (member["mapped_profile_states_1based"] or "").split(";")
                    if len(states) == len(positions):
                        states_at = dict(zip(positions, states))
            all_positions = list(residue_at)
            left = majority_boundary(lefts, min(all_positions), inner=max)
            right = majority_boundary(rights, max(all_positions), inner=min)
            kept = sorted(p for p in residue_at if left <= p <= right)
            if not kept:
                kept = sorted(residue_at)
            span_from = min(int(primary["feature_query_start_1based"]), kept[0])
            span_to = max(int(primary["feature_query_end_1based"]), kept[-1])
            known = {**span_residue_at, **residue_at}
            agreeing = sum(
                1 for member in members
                if min(int(v) for v in member["projected_query_positions_1based"].split(";")) <= kept[0]
                and max(int(v) for v in member["projected_query_positions_1based"].split(";")) >= kept[-1]
            )
            selected.append(
                {
                    **primary,
                    "projected_query_positions_1based": ";".join(map(str, kept)),
                    "projected_query_residues": "".join(residue_at[p] for p in kept),
                    "profile_states_1based": (
                        ";".join(states_at[p] for p in kept if p in states_at)
                        if states_at
                        else primary["profile_states_1based"]
                    ),
                    "supporting_profiles": ";".join(m["hmm_full_name"] for m in members),
                    "support_count": max(agreeing, 1),
                    "span_query_start": span_from,
                    "span_query_end": span_to,
                    "span_residues": "".join(known.get(p, "-") for p in range(span_from, span_to + 1)),
                }
            )
    if not selected:
        return candidates.head(0).with_columns(
            pl.lit(None, dtype=pl.String).alias("supporting_profiles")
        )
    return pl.DataFrame(selected, infer_schema_length=None)


def nest_short_motifs(contigs):
    """Nest narrow-profile motifs inside the broad projected motif they fall in.

    A short-motif detection of the same letter and strand whose span overlaps a
    projected broad motif narrows that motif's core to the narrow-profile
    projection when one exists, and is flagged ``nested`` so the report draws it
    once. The motif list is unchanged, so tables and the GFF still contain every
    detection.
    """
    for contig in contigs:
        entry = contig.get("motifs")
        if not entry:
            continue
        broad_motifs = [m for m in entry["motifs"] if m.get("source") == "marker projection"]
        for short in entry["motifs"]:
            if short.get("source") != "short motif" or not short.get("projected_positions"):
                continue
            for broad in broad_motifs:
                if (
                    broad["letter"] == short["letter"]
                    and (short.get("frame") or 0) * broad["strand"] > 0
                    and short["nt_from"] <= broad["nt_to"]
                    and short["nt_to"] >= broad["nt_from"]
                ):
                    best = broad.get("narrow_score")
                    if best is None or (short.get("score") or 0) > best:
                        broad["core_nt_from"], broad["core_nt_to"] = short["nt_from"], short["nt_to"]
                        broad["core_nt_ranges"] = [[short["nt_from"], short["nt_to"]]]
                        if broad["strand"] > 0:
                            offset = (short["nt_from"] - broad["nt_from"]) // 3
                        else:
                            offset = (broad["nt_to"] - short["nt_to"]) // 3
                        broad["core_idx"] = [[offset, offset + (short["nt_to"] - short["nt_from"] + 1) // 3]]
                        broad["narrow_score"] = short.get("score") or 0
                        broad["narrow_evalue"] = short.get("evalue")
                    broad.setdefault("narrow_profiles", []).append(short.get("profile"))
                    short["nested"] = True
                    break
    return contigs


def hide_conflicting_short_motifs(contigs, min_overlap_fraction=0.5):
    """Hide a standalone motif that a stronger projected motif of another letter covers.

    When the overlap between a standalone detection and a projected motif with a
    different letter on the same strand reaches ``min_overlap_fraction`` of the
    shorter of the two spans, and the projected motif scores higher, the
    projected label is preferred. The detection is flagged
    ``nested`` (not drawn) with ``conflicts_with`` naming the letter, and the
    projected motif lists it under ``hidden_conflicts``. Nothing is removed from
    the motif list or the GFF.
    """
    for contig in contigs:
        entry = contig.get("motifs")
        if not entry:
            continue
        broad_motifs = [m for m in entry["motifs"] if m.get("source") == "marker projection"]
        for short in entry["motifs"]:
            if short.get("source") != "short motif" or short.get("nested"):
                continue
            span_from = short.get("span_nt_from", short["nt_from"])
            span_to = short.get("span_nt_to", short["nt_to"])
            for broad in broad_motifs:
                if broad["letter"] == short["letter"] or (short.get("frame") or 0) * broad["strand"] <= 0:
                    continue
                overlap = min(span_to, broad["nt_to"]) - max(span_from, broad["nt_from"]) + 1
                shorter = min(span_to - span_from, broad["nt_to"] - broad["nt_from"]) + 1
                if overlap >= min_overlap_fraction * shorter and (broad.get("score") or 0) > (short.get("score") or 0):
                    short["nested"] = True
                    short["conflicts_with"] = broad["letter"]
                    broad.setdefault("hidden_conflicts", []).append(
                        {"letter": short["letter"], "profile": short.get("profile"),
                         "score": short.get("score"), "evalue": short.get("evalue")}
                    )
                    break
    return contigs


def merge_short_motifs(contigs):
    """Nest matching narrow-profile motifs, then hide conflicting ones."""
    return hide_conflicting_short_motifs(nest_short_motifs(contigs))


def write_motif_gff(contigs, output):
    """Write detector alignments and, where available, projected motif children."""
    output = Path(output)
    with output.open("w") as handle:
        handle.write("##gff-version 3\n")
        index = 0
        for contig in contigs:
            for motif in (contig.get("motifs") or {}).get("motifs", []):
                index += 1
                identifier = f"motif_match_{index}"
                strand = motif.get("strand")
                if strand is None and motif.get("frame") is not None:
                    strand = 1 if int(motif["frame"]) > 0 else -1
                strand = "+" if str(strand) in {"1", "+"} else "-" if str(strand) in {"-1", "-"} else "."
                common = {
                    "sequence_id": contig["contig"],
                    "source": "rolypoly",
                    "score": motif.get("score") if motif.get("score") is not None else ".",
                    "strand": strand, "phase": ".",
                }
                parent = {
                    **common, "type": "protein_match",
                    "start": motif.get("context_nt_from", motif["nt_from"]),
                    "end": motif.get("context_nt_to", motif["nt_to"]),
                    "ID": identifier, "Name": f"RdRp motif {motif['letter']}",
                    "evidence_source": motif.get("source", "short motif"),
                    "profile": motif.get("profile"), "database": motif.get("database"),
                    "evalue": motif.get("evalue"), "alignment": motif.get("alignment"),
                }
                handle.write(convert_record_to_gff3_record(parent) + "\n")
                if motif.get("projected_positions"):
                    feature = {
                        **common, "type": "polypeptide_motif",
                        "start": motif["nt_from"], "end": motif["nt_to"],
                        "ID": f"{identifier}_feature", "Parent": identifier,
                        "Name": f"RdRp motif {motif['letter']}",
                        "feature_id": motif.get("feature_id"),
                        "source_label": motif.get("source_label"),
                        "projection_status": motif.get("projection_status"),
                        "query_aa_positions": motif["projected_positions"],
                        "query_residues": motif.get("projected_residues"),
                        "profile_states": motif.get("profile_states"),
                        "supporting_profiles": motif.get("supporting_profiles"),
                        "unresolved_aa_positions": motif.get("unresolved_positions"),
                        "deleted_profile_states": motif.get("deleted_states"),
                        "out_of_span_profile_states": motif.get("out_of_span_states"),
                        "insertion_aa_positions": motif.get("insertion_positions"),
                        "span_status": "approximate_hull",
                    }
                    handle.write(convert_record_to_gff3_record(feature) + "\n")
