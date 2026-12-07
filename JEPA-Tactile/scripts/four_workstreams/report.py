"""Summarize published campaign artifacts without imputing missing results."""
import json
from pathlib import Path

ROOT = Path("runs/four-workstreams")


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def main():
    jobs = read(ROOT / "jobs.json") or {}
    sections = ["# Four Allegro workstreams", ""]
    payload = {}
    for stream in "ABCD":
        result = read(ROOT / stream / "summary.json")
        metadata = (result or {}).get("metadata", {})
        rows = (result or {}).get("stages", [])
        sections.extend([f"## Workstream {stream}", "",
                         f"Slurm job {jobs.get(stream, {}).get('job_id', 'unavailable')}. "
                         f"GPU {metadata.get('gpu', 'unverified')}.", "",
                         "| Stage | Status | Terminal / total | Strict | Drops |",
                         "| --- | --- | ---: | ---: | ---: |"])
        published = []
        for row in rows:
            scores = None
            if row["status"] == "complete":
                path = Path(row["artifact"])
                data = read(path) if path.suffix == ".json" else None
                if data and "counts" in data:
                    scores = {k: sum(p[k] for p in data["counts"].values())
                              for k in ("n", "terminal", "strict", "dropped")}
                    scores["panels"] = data["counts"]
                elif data and {"n", "terminal", "strict", "drops"} <= set(data.get("summary", {})):
                    scores = {k: data["summary"][k] for k in ("n", "terminal", "strict")}
                    scores["dropped"] = data["summary"]["drops"]
            published.append(dict(row, outcomes=scores))
            values = ("", "", "") if scores is None else (
                f'{scores["terminal"]}/{scores["n"]}', scores["strict"], scores["dropped"])
            sections.append(f'| {row["name"]} | {row["status"]} | {values[0]} | {values[1]} | {values[2]} |')
        sections.append("")
        payload[stream] = {"job": jobs.get(stream), "metadata": metadata, "stages": published}
    for name, body in (("combined.md", "\n".join(sections)),
                       ("combined.json", json.dumps(payload, indent=2) + "\n")):
        output = ROOT / name
        temp = output.with_suffix(output.suffix + ".pending")
        temp.write_text(body)
        temp.replace(output)


if __name__ == "__main__":
    main()
