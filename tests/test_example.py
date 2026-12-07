from pathlib import Path
import runpy


def test_training_example_reports_loss_and_unseen_scores(capsys):
    example = Path(__file__).resolve().parents[1] / "examples" / "train.py"
    runpy.run_path(str(example), run_name="__main__")
    lines = capsys.readouterr().out.splitlines()
    results = dict(line.split(": ") for line in lines)
    assert 0 <= float(results["Final training MSE"]) < 0.01 < float(results["Initial training MSE"])
    assert 0.5 < float(results["Emily"]) <= 1
    assert 0 <= float(results["Frank"]) < 0.5
