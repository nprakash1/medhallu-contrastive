"""The notebook helpers must show output, report failures and split the work."""
import pytest

from medhallu import colab


def fake_module(monkeypatch, tmp_path, code):
    """Make ``python -m medhallu.x`` run ``code`` instead of a real experiment."""
    script = tmp_path / "x.py"
    script.write_text("import sys\n" + code)
    real = colab.subprocess.Popen
    monkeypatch.setattr(colab.subprocess, "Popen", lambda command, **kw: real([command[0], str(script), *command[4:]], **kw))


def test_run_shows_output_and_stops_on_failure(monkeypatch, tmp_path, capsys):
    fake_module(monkeypatch, tmp_path, "print('args', *sys.argv[1:]); sys.exit('--bad' in sys.argv)")
    colab.run("x", "--ok")
    assert "args --ok" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="medhallu.x failed"):
        colab.run("x", "--bad")


def test_run_shards_splits_the_grid(monkeypatch, tmp_path, capsys):
    fake_module(monkeypatch, tmp_path, "i = sys.argv[-1].split('/')[0]; open(sys.argv[1] + i + '.done', 'w').close(); sys.exit(sys.argv[2] == i)")
    options = dict(logs=f"{tmp_path}/log", parallel=2, finished=f"{tmp_path}/*.done", total=2, every=.05)
    colab.run_shards("x", f"{tmp_path}/", "none", **options)
    assert "2 of 2 runs finished" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="log_1.log"):
        colab.run_shards("x", f"{tmp_path}/", "1", **options)
