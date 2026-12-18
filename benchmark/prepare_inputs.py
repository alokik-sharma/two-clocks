"""Convert the published workload data to the judge's tokenized request format."""

import argparse
import json
from pathlib import Path

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
PUBLIC_DATA = Path(__file__).resolve().parents[1] / "public-workloads.json"


def prepare(manifest, tokenizer):
    records = manifest["records"]
    encoded = [
        tokenizer.encode(manifest["common"] + "\n".join(records[i:] + records[:i]) + "\nNext entry:",
                         add_special_tokens=False)
        for i in range(len(records))
    ]
    result = {}
    for name in ("burst", "pressure"):
        result[name] = []
        for row in manifest[name]:
            ids = encoded[row["topic"]]
            length = row["prompt_tokens"]
            prompt = (ids * ((length + len(ids) - 1) // len(ids)))[:length]
            result[name].append(dict(request_id=row["request_id"], arrival_ms=row["arrival_ms"],
                                     prompt_ids=prompt, output_tokens=row["output_tokens"],
                                     steady=row.get("steady", False)))
    return result


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("public-inputs.json"))
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    requests = prepare(json.loads(PUBLIC_DATA.read_text(encoding="utf-8")), tokenizer)
    args.out.write_text(json.dumps(requests, indent=2) + "\n", encoding="utf-8")
