import polars as pl

from rolypoly.utils.bio.motif_features import (
    covered_by_alignment,
    select_motif_projections,
)


def evidence_row(profile, score, positions, residues, start=None, end=None, **changes):
    row = dict(
        query_full_name="CID_frame_p1 ", hmm_full_name=profile,
        full_hmm_score=str(score), canonical_term_id="modern_structural:C",
        projection_status="complete",
        projected_query_positions_1based=";".join(map(str, positions)),
        projected_query_residues=residues,
        mapped_profile_states_1based=";".join(str(100 + p) for p in positions),
        profile_states_1based=";".join(str(100 + p) for p in positions),
        feature_query_start_1based=str(start or min(positions)),
        feature_query_end_1based=str(end or max(positions)),
        mapped_state_count=str(len(positions)), unresolved_state_count="0",
        deleted_state_count="0", out_of_span_state_count="0",
        consensus_identity="0.5", q1="1", q2="100",
    )
    row.update(changes)
    return row


def with_span(row, q1, q2):
    return {**row, "q1": str(q1), "q2": str(q2)}


def unlabelled_best(score):
    return evidence_row(
        "best_unlabelled", score, [1], "A", canonical_term_id="",
        projection_status="unlabelled_profile",
        projected_query_positions_1based="",
    )


def test_unlabelled_best_profile_does_not_hide_labelled_ones():
    selected = select_motif_projections(pl.DataFrame([
        unlabelled_best(160),
        evidence_row("second", 120, range(10, 15), "AAGDD"),
    ]))
    assert selected["hmm_full_name"].to_list() == ["second"]
    assert selected["projected_query_residues"].to_list() == ["AAGDD"]


def test_overlapping_profiles_narrow_to_the_shared_residues():
    selected = select_motif_projections(pl.DataFrame([
        with_span(evidence_row("broad", 150, range(10, 18), "aaaaaGDD"), 1, 60),
        with_span(evidence_row("narrow", 140, range(15, 23), "GDDbbbbb"), 5, 60),
    ]))
    row = selected.row(0, named=True)
    assert selected.height == 1
    assert row["hmm_full_name"] == "broad"
    assert row["projected_query_residues"] == "GDD"
    assert row["projected_query_positions_1based"] == "15;16;17"
    assert row["profile_states_1based"] == "115;116;117"
    assert (row["feature_query_start_1based"], row["feature_query_end_1based"]) == ("10", "17")
    assert row["supporting_profiles"] == "broad;narrow"


def test_partial_alignment_does_not_trim_residues_it_never_aligned():
    selected = select_motif_projections(pl.DataFrame([
        with_span(evidence_row("full", 150, range(10, 18), "SGRYATLV"), 1, 60),
        with_span(evidence_row("starts_late", 140, range(15, 22), "TLVNNIV"), 15, 60),
    ]))
    assert selected["projected_query_residues"].to_list() == ["SGRYATLV"]


def test_weak_or_poorly_covered_profiles_are_not_used():
    selected = select_motif_projections(pl.DataFrame([
        unlabelled_best(160),
        evidence_row("weak", 15, range(10, 15), "AAGDD"),
        evidence_row("outside", 120, range(20, 30), "AAAAAAAAAA", mapped_state_count="1",
                     out_of_span_state_count="9"),
    ]))
    assert selected.is_empty()


def test_distinct_motif_occurrences_are_kept_separately():
    selected = select_motif_projections(pl.DataFrame([
        evidence_row("a", 150, range(10, 15), "AAGDD"),
        evidence_row("b", 140, range(200, 205), "TTGDD"),
    ]))
    assert sorted(selected["projected_query_residues"].to_list()) == ["AAGDD", "TTGDD"]


def test_covered_by_alignment_counts_states_inside_the_hit():
    frame = pl.DataFrame({
        "mapped_state_count": [15, 3, 0], "unresolved_state_count": [0, 0, 0],
        "deleted_state_count": [0, 0, 0], "out_of_span_state_count": [0, 12, 0],
    })
    assert frame.select(covered=covered_by_alignment(0.5))["covered"].to_list() == [True, False, False]


def test_one_outlier_profile_cannot_trim_the_motif():
    rows = [with_span(evidence_row(f"p{i}", 150 - i, range(10, 20), "SGRYATLVDN"), 1, 60) for i in range(4)]
    rows.append(with_span(evidence_row("shifted", 100, range(14, 24), "ATLVDNTFNN"), 1, 60))
    selected = select_motif_projections(pl.DataFrame(rows))
    assert selected["projected_query_residues"].to_list() == ["SGRYATLVDNTFNN"[:10]]


def test_alignment_holes_in_one_profile_do_not_remove_residues():
    selected = select_motif_projections(pl.DataFrame([
        with_span(evidence_row("gapped", 150, [10, 11, 13, 14], "SGYA"), 1, 60),
        with_span(evidence_row("full", 140, range(10, 15), "SGRYA"), 1, 60),
    ]))
    assert selected["projected_query_residues"].to_list() == ["SGRYA"]


def test_weak_second_occurrence_is_dropped_but_a_comparable_one_is_kept():
    weak = select_motif_projections(pl.DataFrame([
        with_span(evidence_row("good", 380, range(10, 15), "AAGDD"), 1, 60),
        with_span(evidence_row("misregistered", 29, range(40, 45), "LMRCE"), 1, 60),
    ]))
    assert weak["projected_query_residues"].to_list() == ["AAGDD"]
    both = select_motif_projections(pl.DataFrame([
        with_span(evidence_row("a", 150, range(10, 15), "AAGDD"), 1, 60),
        with_span(evidence_row("b", 100, range(40, 45), "TTGDD"), 1, 60),
    ]))
    assert sorted(both["projected_query_residues"].to_list()) == ["AAGDD", "TTGDD"]
