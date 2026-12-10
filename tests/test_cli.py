import json

from isinglass import cli


def test_cli_flat_run(tmp_path):
    rc = cli.main(
        [
            "--cpu",
            "--preset",
            "ossidiana",
            "--width",
            "160",
            "--height",
            "90",
            "--sweeps",
            "3",
            "--sim-scale",
            "0.3",
            "--out-dir",
            str(tmp_path),
            "--flat",
            "--name",
            "smoke",
            "--no-state",
            "--no-preview",
            "--seed",
            "1",
        ]
    )
    assert rc == 0
    assert (tmp_path / "smoke.png").exists()
    meta = json.loads((tmp_path / "smoke.json").read_text())
    assert meta["app"] == "isinglass"
    assert meta["preset"] == "ossidiana"
    assert meta["seed"] == 1


def test_cli_json_output(tmp_path, capsys):
    rc = cli.main(
        [
            "--cpu",
            "--preset",
            "ossidiana",
            "--width",
            "96",
            "--height",
            "64",
            "--sweeps",
            "2",
            "--sim-scale",
            "0.4",
            "--out-dir",
            str(tmp_path),
            "--flat",
            "--name",
            "j",
            "--no-state",
            "--no-preview",
            "--json",
            "--seed",
            "2",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["app"] == "isinglass"
    assert payload["width"] == 96


def test_cli_lists(capsys):
    assert cli.main(["--list-colors"]) == 0
    out = capsys.readouterr().out
    assert "ossidiana" in out
    assert cli.main(["--list-presets"]) == 0
    out = capsys.readouterr().out
    assert "ossidiana" in out
