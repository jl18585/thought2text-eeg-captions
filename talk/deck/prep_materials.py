"""Turn the notebook's talk_materials/ exports into the small JSON files the deck builder reads."""
import json, sys, csv
from pathlib import Path
from PIL import Image
mat = Path(sys.argv[1])
rows = list(csv.DictReader(open(mat / "sample476_captions.csv", encoding="utf8")))
with open(mat / "sample476_captions.json", "w", encoding="utf8") as f:
    for r in rows:
        f.write(json.dumps({"llm": r["llm"], "variant": r["variant"], "prediction": r["prediction"], "rouge1": float(r["rouge1"]), "refuse": int(float(r["refuse"]))}, ensure_ascii=False) + "\n")
t1 = [{"llm": r["llm"], "variant": r["variant"], "R1": float(r["R1"]), "Name": float(r["Name"]), "Ref": float(r["Ref"])} for r in csv.DictReader(open(mat / "table1_recomputed.csv", encoding="utf8"))]
json.dump(t1, open(mat / "table1_recomputed.json", "w"))
sizes = {}
for p in sorted(mat.rglob("*")):
    if p.suffix.lower() in (".png", ".jpeg", ".jpg"):
        with Image.open(p) as im: sizes[str(p.relative_to(mat)).replace("\\", "/")] = list(im.size)
json.dump(sizes, open(Path(__file__).parent / "material_sizes.json", "w"), indent=1)
print("materials:", len(rows), "captions,", len(t1), "table rows,", len(sizes), "images/figures:", ", ".join(sizes) or "none")
