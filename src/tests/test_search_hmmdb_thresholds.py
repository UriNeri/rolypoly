import pyhmmer
import pytest
from click.testing import CliRunner

from rolypoly.rolypoly import rolypoly
from rolypoly.utils.bio import alignments


@pytest.fixture
def tiny_search(tmp_path):
    alphabet = pyhmmer.easel.Alphabet.amino()
    rows = ["ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWF"]
    msa = pyhmmer.easel.TextMSA(
        name=b"tiny",
        sequences=[
            pyhmmer.easel.TextSequence(name=f"s{i}".encode(), sequence=row)
            for i, row in enumerate(rows)
        ],
    ).digitize(alphabet)
    hmm, _, _ = pyhmmer.plan7.Builder(alphabet).build_msa(
        msa, pyhmmer.plan7.Background(alphabet)
    )
    db = tmp_path / "tiny.hmm"
    with db.open("wb") as handle:
        hmm.write(handle)
    query = tmp_path / "query.faa"
    query.write_text(">q\nACDEFGHIKLMNPQRSTVWY\n")
    return query, db, tmp_path / "out.tsv"


def record_search_kwargs(monkeypatch):
    seen = {}

    def fake_hmmsearch(queries, sequences, **kwargs):
        seen.update(kwargs)
        return iter(())

    monkeypatch.setattr(alignments.pyhmmer, "hmmsearch", fake_hmmsearch)
    return seen


def test_inc_e_reaches_pyhmmer_inclusion_thresholds(tiny_search, monkeypatch):
    query, db, out = tiny_search
    seen = record_search_kwargs(monkeypatch)
    alignments.search_hmmdb(query, db, out, threads=1, inc_e=0.5, mscore=None)
    assert seen["E"] == 0.5
    assert seen["incE"] == 0.5
    assert seen["incdomE"] == 0.5
    assert seen["T"] is None


def test_explicit_pyhmmer_arguments_override_inc_e(tiny_search, monkeypatch):
    query, db, out = tiny_search
    seen = record_search_kwargs(monkeypatch)
    alignments.search_hmmdb(
        query, db, out, threads=1, inc_e=0.5, mscore=None,
        pyhmmer_hmmsearch_args={"incE": 1e-5, "E": 2.0},
    )
    assert seen["incE"] == 1e-5
    assert seen["E"] == 2.0
    assert seen["incdomE"] == 0.5


def test_motif_search_exposes_min_ali_len():
    result = CliRunner().invoke(rolypoly, ["rdrp-motif-search", "--help"])
    assert result.exit_code == 0
    assert "--min-ali-len" in result.output
