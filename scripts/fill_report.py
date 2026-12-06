"""Fill the result tables in docs/Final_Report.md and README.md from the notebook outputs.

usage: python scripts/fill_report.py <outputs dir>
       (the folder with results.csv and model_config.json from MyDrive/CS461_DATASET/outputs)

Only the numeric table cells are filled; written analysis (*[...]* hints) is left for you.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = "⟨…⟩"


def fmt(x):
    return f"{float(x):.4f}"


def load(out_dir: Path):
    with open(out_dir / "results.csv", encoding="utf-8") as f:
        rows = {r["experiment"]: r for r in csv.DictReader(f)}
    config = json.loads((out_dir / "model_config.json").read_text(encoding="utf-8"))
    return rows, config


def by_id(rows):
    """Map the experiment letter (A..G) to its row."""
    return {name.split("_", 1)[0]: r for name, r in rows.items()}


def fill_row(line: str, values: list[str]) -> str:
    for v in values:
        line = line.replace(P, v, 1)
    return line


def fill_report(text: str, rows, config) -> str:
    ids = by_id(rows)
    base = ids["A"]
    final = config["test_metrics"]
    best_id = config["model_name"].split("_", 1)[0]
    out = []
    section = ""
    for line in text.split("\n"):
        if line.startswith("### 4.3"):
            section = "4.3"
        elif line.startswith("### 4.5"):
            section = "4.5"
        elif line.startswith("## 5"):
            section = "5"
        cw = config.get("class_weight")
        if cw:
            line = line.replace(f"(NORMAL ≈ {P}, PNEUMONIA ≈ {P})",
                                f"(NORMAL ≈ {cw['NORMAL']:.2f}, PNEUMONIA ≈ {cw['PNEUMONIA']:.2f})")
        if float(base["epochs_run"]) > 0:
            sec = float(base["train_min"]) * 60 / float(base["epochs_run"])
            line = line.replace(f"เหลือ {P} วินาทีต่อ epoch", f"เหลือประมาณ {sec:.0f} วินาทีต่อ epoch")
        m = re.match(r"\| ([A-G]) \|", line)
        if section == "4.3" and m and m.group(1) in ids and P in line:
            r = ids[m.group(1)]
            line = fill_row(line, [r["epochs_run"], fmt(r["val_auc"]), fmt(r["test_accuracy"]),
                                   fmt(r["test_precision"]), fmt(r["test_recall"]),
                                   fmt(r["test_f1"]), fmt(r["test_auc"])])
        elif section == "4.5":
            line = line.replace(f"**{P.replace('…', 'ID: ชื่อการทดลอง')}**", f"**{config['model_name']}**")
            line = line.replace("validation AUC สูงสุด (⟨…⟩)",
                                f"validation AUC สูงสุด ({fmt(ids[best_id]['val_auc'])})")
            line = line.replace("Final (th ⟨…⟩)", f"Final (th {config['threshold']:.2f})")
            for metric, key in [("Accuracy", "accuracy"), ("Precision", "precision"),
                                ("Recall", "recall"), ("F1", "f1"), ("AUC", "auc")]:
                if line.startswith(f"| {metric} |"):
                    b, a = float(base[f"test_{key}"]), float(final[key])
                    line = fill_row(line, [fmt(b), fmt(a), f"{a - b:+.4f}"])
        elif section == "5":
            tp, fp, fn, tn = final["tp"], final["fp"], final["fn"], final["tn"]
            line = line.replace("ได้ค่า **⟨…⟩**", f"ได้ค่า **{config['threshold']:.2f}**")
            line = line.replace(f"(FN) {P} จาก 390", f"(FN) {fn} จาก {fn + tp}")
            line = line.replace(f"Recall {P}%", f"Recall {final['recall'] * 100:.1f}%")
            line = line.replace(f"(FP) {P} จาก 234", f"(FP) {fp} จาก {fp + tn}")
            line = line.replace("⟨(TP+FP)/624⟩%", f"{(tp + fp) / (tp + fp + fn + tn) * 100:.1f}%")
        out.append(line)
    return "\n".join(out)


def fill_readme(text: str, rows, config) -> str:
    base = by_id(rows)["A"]
    final = config["test_metrics"]
    out = []
    for line in text.split("\n"):
        if line.startswith("| A: Baseline (threshold 0.5) |"):
            line = fill_row(line, [fmt(base[f"test_{k}"]) for k in
                                   ("accuracy", "precision", "recall", "f1", "auc")])
        elif line.startswith("| ⟨โมเดลสุดท้าย⟩"):
            line = line.replace("⟨โมเดลสุดท้าย⟩", config["model_name"])
            line = line.replace(f"(threshold {P})", f"(threshold {config['threshold']:.2f})")
            line = fill_row(line, [fmt(final[k]) for k in
                                   ("accuracy", "precision", "recall", "f1", "auc")])
        out.append(line)
    return "\n".join(out)


def main():
    out_dir = Path(sys.argv[1])
    rows, config = load(out_dir)
    for path, fn in [(ROOT / "docs" / "Final_Report.md", fill_report), (ROOT / "README.md", fill_readme)]:
        before = path.read_text(encoding="utf-8")
        after = fn(before, rows, config)
        path.write_text(after, encoding="utf-8")
        print(f"{path.relative_to(ROOT)}: filled {before.count(P) - after.count(P)} cells, "
              f"{after.count(P)} placeholders left (names, links, team info)")


if __name__ == "__main__":
    main()
