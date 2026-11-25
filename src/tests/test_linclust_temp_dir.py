import logging
import tempfile
from pathlib import Path

from click.testing import CliRunner

from rolypoly.commands.bining import cluster as cluster_command
from rolypoly.utils.bio.clustering import compute_ani_linclust
from rolypoly.utils.cli_options import add_shared_options


def run_linclust_with_mocked_mmseqs(
    monkeypatch, tmp_path: Path, temp_dir: Path | None
) -> tuple[list[Path], object]:
    """Run linclust with a tiny MMseqs2 result and capture its scratch paths."""
    input_fasta = tmp_path / "input.fasta"
    input_fasta.write_text(">a\nACGTACGT\n>b\nACGTACGT\n")
    captured = {}

    def fake_mmseqs(base_cmd, **kwargs):
        assert base_cmd == "mmseqs"
        positional = kwargs["positional_args"]
        query, prefix, scratch = map(Path, positional[1:])
        captured.update(query=query, prefix=prefix, scratch=scratch)
        assert query.is_file()
        assert scratch.is_dir()
        Path(f"{prefix}_cluster.tsv").write_text("a\ta\na\tb\n")
        return True

    monkeypatch.setattr(
        "rolypoly.utils.various.run_command_comp", fake_mmseqs
    )
    assignments = compute_ani_linclust(
        input_fasta,
        logger=logging.getLogger("test_linclust_temp_dir"),
        temp_dir=temp_dir,
    )
    return [captured[key] for key in ("query", "prefix", "scratch")], assignments


def test_linclust_uses_requested_temp_dir(monkeypatch, tmp_path):
    scratch_parent = tmp_path / "roll-temp" / "cluster"
    paths, assignments = run_linclust_with_mocked_mmseqs(
        monkeypatch, tmp_path, scratch_parent
    )

    assert assignments.height == 2
    for path in paths:
        assert path.parent.parent == scratch_parent
        assert path.parent.name.startswith("rolypoly_linclust_")
        assert not path.parent.exists()


def test_linclust_default_temp_dir_is_unchanged(monkeypatch, tmp_path):
    default_parent = tmp_path / "default-scratch"
    default_parent.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(default_parent))
    paths, assignments = run_linclust_with_mocked_mmseqs(
        monkeypatch, tmp_path, None
    )

    assert assignments.height == 2
    for path in paths:
        assert path.parent.parent == default_parent


def test_cluster_forwards_temp_dir_to_linclust(monkeypatch, tmp_path):
    input_fasta = tmp_path / "input.fasta"
    input_fasta.write_text(">a\nACGTACGT\n>b\nACGTACGT\n")
    scratch_parent = tmp_path / "cluster-scratch"
    captured = {}

    def fake_linclust(input_path, **kwargs):
        captured.update(kwargs)
        return cluster_command.empty_cluster_frame()

    monkeypatch.setattr(cluster_command, "compute_ani_linclust", fake_linclust)
    result = CliRunner().invoke(
        add_shared_options(cluster_command.cluster),
        [
            "-i", str(input_fasta),
            "--ani-backend", "linclust",
            "-o", str(tmp_path / "assignments.tsv"),
            "-g", str(tmp_path / "cluster.log"),
            "--temp-dir", str(scratch_parent),
        ],
        catch_exceptions=False,
    )

    assert result.exit_code == 0, result.output
    assert captured["temp_dir"] == scratch_parent
