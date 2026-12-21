import argparse
import json
import secrets
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare(evaluation, output):
    manifest = read(evaluation / "evaluation_manifest.json")
    workflow = Path(manifest["workflow_run"])
    direct = Path(manifest["direct_run"])
    ids = read(evaluation / "summary.json")["paired_ids"][:50]
    if len(set(ids)) != 50:
        raise ValueError("Need 50 distinct completed pairs")
    wi = {sid: i for i, sid in enumerate(read(workflow / "manifest.json")["sample_ids"])}
    di = {sid: i for i, sid in enumerate(read(direct / "manifest.json")["sample_ids"])}
    sides = ["A"] * 25 + ["B"] * 25
    secrets.SystemRandom().shuffle(sides)
    rows, key = [], {}
    for number, (sid, side) in enumerate(zip(ids, sides), 1):
        case = workflow / f"{wi[sid]:05d}"
        src = read(case / "source.json")
        d = read(direct / "samples" / f"{di[sid]:05d}.json")
        if not (src["id"] == sid == d["id"] and src["reference"] == d["reference"] and
                src["transcript"] == d["source"] and d["status"] == "completed"):
            raise ValueError(f"Pair mismatch: {sid}")
        semantic = (case / "semantic.summary.txt").read_text(encoding="utf-8").strip()
        single = d["result"]["answers"]["direct_text"].strip()
        if not all([src["reference"].strip(), semantic, single]):
            raise ValueError(f"Empty text: {sid}")
        row = dict(id=number, reference=src["reference"])
        row.update(A=semantic if side=="A" else single, B=single if side=="A" else semantic)
        rows.append(row)
        key[str(number)] = dict(source_id=sid, semantic=side)
    batch = secrets.token_hex(16)
    output.mkdir(parents=True, exist_ok=False)
    save(output/"review.json", dict(batch=batch, samples=rows))
    save(output/"private-key.json", dict(batch=batch, evaluation=str(evaluation.resolve()), mapping=key))
    print(output/"review.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evaluation", type=Path)
    p.add_argument("--output", type=Path, default=Path("mannul-batch"))
    args = p.parse_args()
    folder = args.evaluation
    if folder is None:
        candidates = sorted(Path("test_result/ami100_task_queue").rglob("evaluation_manifest.json"))
        folder = next((f.parent for f in reversed(candidates) if "direct_run" in read(f)
                       and len(read(f.parent/"summary.json").get("paired_ids", [])) >= 50), None)
        if folder is None:
            p.error("Supply --evaluation pointing to the completed AMI100 four-way evaluation directory")
    prepare(folder, args.output)
