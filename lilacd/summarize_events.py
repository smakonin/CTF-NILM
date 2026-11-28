"""Render the frozen LILACD event summary and an illustrative vector timeline."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
with (ROOT / "lilacd_transfer" / "events.csv").open(newline="") as source:
    events = list(csv.DictReader(source))

counts = Counter((event["direction"], event["outcome"]) for event in events)
rows = []
for direction, label in [("1", "Start"), ("-1", "Shutoff")]:
    correct, missed, false = (counts[direction, outcome] for outcome in ["correct", "missed", "false"])
    scheduled = correct + missed
    rows.append(f"{label} & {scheduled} & {correct} & {missed} & {false} & {100 * correct / scheduled:.1f}\\%" + r"\\")
(ROOT / "event-rows.tex").write_text("\n".join(rows) + "\n")

# The frozen recording has both relay channels switching at the same times.
recording_id = "2016-09-13T08-46-31"
labels = [("imb3 und ie2", "IMB3 and IE2"), ("widerstand", "Resistive load")]
commands = [r"\begin{tikzpicture}[x=.18cm,y=.45cm,font=\footnotesize]",
            r"\draw[->] (0,0)--(47,0) node[right]{s};"]
for second in range(0, 46, 5):
    commands.append(rf"\draw ({second},0)--({second},-.17) node[below]{{{second}}};")
for idx, (identity, label) in enumerate(labels):
    for offset, key, name in [(1, "reported_s", "Tracker"), (2, "relay_s", "Relay")]:
        y = 3 - 3 * idx + offset
        commands.append(rf"\draw[black!28] (0,{y})--(45,{y}); \node[left] at (0,{y}) {{{label}, {name}}};")
        for event in events:
            if recording_id not in event["recording"] or event["appliance"] != identity or not event[key]:
                continue
            t = float(event[key])
            sign = 1 if event["direction"] == "1" else -1
            commands.append(
                rf"\fill ({t - 0.52},{y - 0.10 * sign}) -- "
                rf"({t + 0.52},{y - 0.10 * sign}) -- ({t},{y + 0.20 * sign}) -- cycle;"
            )
commands.append(r"\end{tikzpicture}")
(ROOT / "event-timeline.tex").write_text("\n".join(commands) + "\n")
