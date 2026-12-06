import json
import logging

import polars as pl
import pytest

from rolypoly.utils.bio import search_reuse as reuse
from rolypoly.utils.bio import translation


SIGNATURE = {'method': 'six-frame', 'versions': {'implementation': 'test'}, 'parameters': {}}


def write_bundle(directory, contigs, faa='>CID_frame_p1\nMKK\n>CID_frame_m1\nMLL\n'):
    directory.mkdir(exist_ok=True)
    (directory / 'input.fna').write_text(''.join(f'>{name} {description}\n{sequence}\n' for name, description, sequence in contigs))
    (directory / 'predicted_orfs.faa').write_text(faa)
    for name in ('predicted_orfs.gff', 'translation_metadata.parquet'):
        (directory / name).write_text('x\n')
    translation.write_translation_manifest(directory / 'input.fna', directory, SIGNATURE)


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(reuse, 'hmm_signature', lambda db, params: {
        'tool': 'hmmsearch', 'version': 'test',
        'database_sha256': reuse.translation_file_digest(db), 'parameters': params,
    })
    source, target = tmp_path / 'source', tmp_path / 'target'
    # The source holds one more contig (without proteins), so the target is a
    # true subset and goes through the per-sequence checks.
    write_bundle(source, [('CID', 'original description', 'AAAA'), ('no_proteins', '', 'CCCC')])
    write_bundle(target, [('CID', 'original description', 'AAAA')])
    db = tmp_path / 'markers.hmm'; db.write_text('profile contents')
    raw = tmp_path / 'raw.tsv'
    pl.DataFrame({'query_full_name': ['CID_frame_p1 ', 'CID_frame_m1 '],
                  'hmm_full_name': ['marker', 'marker'], 'this_dom_score': [40., 30.]}).write_csv(raw, separator='\t')
    return source, target, db, raw


def attempt(bundle, parameters=None, fields=None):
    source, target, db, _ = bundle
    return reuse.reuse_hmm_search(source, target, db, target / 'hits.tsv',
                                  parameters or {}, fields or [], logging.getLogger(__name__))


def test_identical_search_reused_before_resolution(bundle):
    source, target, db, raw = bundle
    reuse.save_hmm_search(source, db, raw, {}, ['alignment_strings'])
    assert attempt(bundle, fields=['alignment_strings'])
    assert pl.read_csv(target / 'hits.tsv', separator='\t').height == 2
    assert (target / 'hits.tsv.reuse.json').exists()


@pytest.mark.parametrize('change', ['database', 'parameters', 'fields', 'sequence', 'header', 'version', 'result'])
def test_mismatch_runs_fresh_search(bundle, change):
    source, target, db, raw = bundle
    reuse.save_hmm_search(source, db, raw, {}, [])
    parameters, fields = {}, []
    if change == 'database': db.write_text('changed profile')
    if change == 'parameters': parameters = {'inc_e': 0.1}
    if change == 'fields': fields = ['alignment_strings']
    if change == 'sequence': (target / 'predicted_orfs.faa').write_text('>CID_frame_p1\nMNN\n')
    if change == 'header': write_bundle(target, [('CID', 'changed description', 'AAAA')])
    if change == 'version':
        path = source / 'translation_manifest.json'
        data = json.loads(path.read_text()); data['signature']['versions']['implementation'] = 'changed'
        path.write_text(json.dumps(data))
    if change == 'result': next((source / 'search_cache').glob('*/hits.parquet')).write_text('tampered')
    assert not attempt(bundle, parameters, fields)
    assert not (target / 'hits.tsv').exists()


def test_subset_requires_fixed_search_spaces(bundle):
    source, target, db, raw = bundle
    reuse.save_hmm_search(source, db, raw, {}, [])
    (target / 'predicted_orfs.faa').write_text('>CID_frame_p1\nMKK\n')
    assert not attempt(bundle)
    params = {'Z': 10, 'domZ': 10}
    reuse.save_hmm_search(source, db, raw, params, [])
    assert attempt(bundle, params)
    assert pl.read_csv(target / 'hits.tsv', separator='\t')['query_full_name'].to_list() == ['CID_frame_p1 ']


def test_nucleotide_superset_with_identical_proteins_is_reusable(bundle):
    source, target, db, raw = bundle
    reuse.save_hmm_search(source, db, raw, {}, [])
    assert attempt(bundle)


def test_empty_results_are_reusable(bundle):
    source, target, db, raw = bundle
    pl.DataFrame(schema={'query_full_name': pl.String, 'hmm_full_name': pl.String}).write_csv(raw, separator='\t')
    reuse.save_hmm_search(source, db, raw, {}, [])
    assert attempt(bundle)
    assert pl.read_csv(target / 'hits.tsv', separator='\t').is_empty()


def exact_bundle(bundle):
    """Make the target an exact copy of the source bundle."""
    source, target, _, _ = bundle
    write_bundle(target, [('CID', 'original description', 'AAAA'), ('no_proteins', '', 'CCCC')])


def test_exact_input_reads_only_the_header(bundle, monkeypatch):
    source, target, db, raw = bundle
    exact_bundle(bundle)
    reuse.save_hmm_search(source, db, raw, {}, [])
    # An exact match must not fingerprint proteins or touch the fingerprint table.
    monkeypatch.setattr(reuse, 'fingerprint_frame', lambda *a: pytest.fail('per-protein check on exact input'))
    assert attempt(bundle)
    assert pl.read_csv(target / 'hits.tsv', separator='\t').height == 2


def test_exact_digest_mismatch_falls_back_to_subset_checks(bundle):
    source, target, db, raw = bundle
    exact_bundle(bundle)
    reuse.save_hmm_search(source, db, raw, {}, [])
    write_bundle(target, [('CID', 'original description', 'AAAA'), ('no_proteins', '', 'CCCC')], faa='>CID_frame_p1\nMNN\n')
    assert not attempt(bundle)


def test_protein_fingerprints_are_shared_between_databases(bundle):
    source, _, db, raw = bundle
    other = db.with_name('other.hmm'); other.write_text('other profile contents')
    reuse.save_hmm_search(source, db, raw, {}, [])
    reuse.save_hmm_search(source, other, raw, {}, [])
    assert len(list((source / 'search_cache').glob('proteins_*.parquet'))) == 1
    assert len(list((source / 'search_cache').glob('*/manifest.json'))) == 2


def test_zero_padded_text_survives_the_cache(bundle):
    source, target, db, raw = bundle
    pl.DataFrame({'query_full_name': ['CID_frame_p1 '], 'hmm_full_name': ['000128'],
                  'this_dom_score': ['4e-05']}).write_csv(raw, separator='\t')
    reuse.save_hmm_search(source, db, raw, {}, [])
    assert attempt(bundle)
    assert (target / 'hits.tsv').read_text() == raw.read_text()
