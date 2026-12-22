"""Ask the data a question in plain words.

.venv/bin/python src/look.py Hoyt          one corner's flood record
.venv/bin/python src/look.py 2026-08-20    one storm: what the list picked and what flooded
.venv/bin/python src/look.py worst         the 15 worst corners right now
"""
import sys
import pandas as pd


def show_corner(table, name):
    match = table[table["sensor_name"].str.contains(name, case=False, regex=False)]
    if len(match) == 0:
        print("No sensor has that name. Try one word of a street, like Hoyt.")
    for corner, rows in match.groupby("sensor_name"):
        floods = rows[rows["flood"] == 1]
        print(f"\n{corner}: flooded in {len(floods)} of {len(rows)} storms")
        for row in floods.itertuples():
            print(f"   {row.start:%b %d, %Y}   {row.max_depth:.0f} inches deep, heaviest hour of rain {row.radar_peak_1h:.1f} inches")


def show_storm(table, day):
    storm = table[table["start"].dt.strftime("%Y-%m-%d") == day]
    if len(storm) == 0:
        print("No storm in the data started that day.")
        return
    for start, rows in storm.groupby("start"):
        checks = round(len(rows) * 0.2)
        picked = rows.nlargest(checks, "past_rate")
        floods = rows[rows["flood"] == 1]
        caught = floods[floods.index.isin(picked.index)]
        missed = floods[~floods.index.isin(picked.index)]
        print(f"\nStorm of {start:%b %d, %Y}: {len(rows)} corners, the list picks {checks}")
        print(f"{len(floods)} flooded. The list caught {len(caught)} and missed {len(missed)}.")
        for title, group in (("CAUGHT", caught), ("MISSED", missed)):
            print(title)
            for row in group.itertuples():
                print(f"   {row.sensor_name}   {row.max_depth:.0f} inches, floods before this: {row.past_floods}")


def show_worst(table):
    totals = table.groupby("sensor_name")["flood"].agg(floods="sum", storms="size")
    print(totals.sort_values("floods", ascending=False).head(15).to_string())


table = pd.read_pickle("data/clean/table_all.pkl")
question = " ".join(sys.argv[1:]) or "worst"
if question == "worst":
    show_worst(table)
elif question[:2] == "20" and question.count("-") == 2:
    show_storm(table, question)
else:
    show_corner(table, question)
