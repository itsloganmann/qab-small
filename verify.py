"""Check the published QAB Small files without loading a model or grading answers."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
DIGESTS = {
    "train": "05a20d3ca19c34587cc8dc969d431822061fb5ed0fc57599e9e4d871ef804f5d",
    "eval": "e621cc47444e2bc70257a98d0f8a3798ef565fcbdacd4e0cf8cff1cd49f96e5d",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root=ROOT):
    all_ids = set()
    all_groups = set()
    templates = set()
    for split, draws in (("train", 8), ("eval", 4)):
        data = (root / (split + ".jsonl")).read_bytes()
        fields = {"id", "task", "group", "prompt"}
        if split == "train":
            fields.add("answer")
        groups = {}
        for i, line in enumerate(data.decode("utf-8").splitlines(), 1):
            row = json.loads(line)
            where = f"{split} line {i}"
            check(set(row) == fields, f"Unexpected keys at {where}")
            prompt = row["prompt"]
            uid = "small-" + sha256(prompt.encode("utf-8")).hexdigest()[:20]
            check(
                uid == row["id"] and uid not in all_ids,
                f"Invalid or repeated ID at {where}",
            )
            all_ids.add(uid)
            if split == "train":
                check(row["answer"] in list("ABCDE"), f"Invalid letter at {where}")
            group = row["group"]
            check(re.fullmatch("[a-f0-9]{16}", group), f"Invalid group at {where}")
            check(group not in all_groups, f"Reused simulation at {where}")
            window = json.loads(prompt.splitlines()[-3])["windows"]
            check(len(window) == 1, f"Expected one window at {where}")
            code, values = next(iter(window.items()))
            check(set(values["options"]) == {"hold", "a", "b", "c", "d"}, where)
            task, codes = groups.setdefault(group, (row["task"], set()))
            check(
                task == row["task"] and code not in codes,
                f"Inconsistent group at {where}",
            )
            codes.add(code)
        all_groups.update(groups)
        counts = Counter(task for task, codes in groups.values() if len(codes) == 8)
        check(
            len(groups) == 18 * draws and len(counts) == 18,
            f"Missing groups in {split}",
        )
        check(set(counts.values()) == {draws}, f"Wrong group sizes in {split}")
        check(not templates or templates == set(counts), "Different template sets")
        templates = set(counts)
        check(sha256(data).hexdigest() == DIGESTS[split], f"Changed bytes in {split}")
        print(
            f"{split} verified, {len(groups) * 8:,} decisions in {len(groups)} groups"
        )
    print("18 shared designs, no repeated prompts or simulation groups across splits.")


if __name__ == "__main__":
    verify()
