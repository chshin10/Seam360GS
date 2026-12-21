"""Summarize results with equal weight per scene, grouped by dataset and step."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(files):
    groups = defaultdict(dict)
    for path in files:
        row = json.loads(path.read_text(encoding="utf8"))
        group = groups[row["dataset"], row["iterations"]]
        if row["scene"] in group:
            raise ValueError(f"Duplicate scene in {path}")
        group[row["scene"]] = row
    summaries = []
    for (dataset, step), scenes in sorted(groups.items()):
        result = dict(dataset=dataset, iterations=step, scenes=sorted(scenes))
        for key in ("psnr", "ssim", "lpips_alex", "l1", "points", "render_fps",
                    "train_seconds", "peak_allocated_mib"):
            values = [row.get(key) for row in scenes.values()]
            result[key] = None if None in values else mean(values)
        summaries.append(result)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.files), indent=2, allow_nan=False))
