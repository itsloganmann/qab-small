"""Print the training audit table in Markdown, one row per design."""

from check_shortcuts import audit


def table():
    yield "| Design | Options | Rehearsal | Matched | Swapped | Gains | Losses |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for name, c in sorted(audit(by_design=True).items()):
        yield (f"| {name} | {c['medoid']} | {c['rehearsal']} | {c['matched']} "
               f"| {c['other_hits']}/448 | {c['gained']} | {c['lost']} |")


if __name__ == "__main__":
    print("\n".join(table()))
