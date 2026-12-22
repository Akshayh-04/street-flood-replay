"""Save three real storms and the trouble-corner list for the web page in site/."""
import json
import numpy as np
import pandas as pd
import requests
from build_table import to_new_york

STORMS = {721: "October 30, 2025", 826: "August 20, 2026", 788: "May 20, 2026"}
PROFILES = "https://data.cityofnewyork.us/resource/aq7i-eu5q.json"
FALSE_PER_TRUE = 20


def alert_line(steps, flooded_rows):
    """The lowest score that still gives at most 20 wrong corners for each right one."""
    line = None
    for cut in np.quantile(steps["model"], 1 - np.geomspace(0.0001, 0.3, 60)):
        rows = steps.loc[steps["model"] >= cut, "row"].unique()
        right = np.isin(rows, flooded_rows).sum()
        if right and (len(rows) - right) / right <= FALSE_PER_TRUE:
            line = cut
    return line


def get_profiles(first, last):
    """Measured water depth through time for each flood in a storm (GMT in the file)."""
    reply = requests.get(PROFILES, timeout=60, params={"$limit": 5000, "$where":
        f"flood_start_time between '{first - pd.Timedelta('1h'):%Y-%m-%dT%H:%M:%S}' and '{last + pd.Timedelta('12h'):%Y-%m-%dT%H:%M:%S}'"})
    reply.raise_for_status()
    events = pd.DataFrame(reply.json())
    events["start"] = to_new_york(events["flood_start_time"])
    return events


def main():
    table = pd.read_csv("data/clean/table_radar.csv", parse_dates=["start"])
    steps = pd.read_pickle("data/clean/replay.pkl")
    floods = pd.read_csv("data/clean/replay_floods.csv", parse_dates=["start", "peak"]).set_index("row")
    line = alert_line(steps, floods.index)
    output = {"storms": [], "corners": []}
    for storm, label in STORMS.items():
        rows = table[table["storm"] == storm]
        begin = rows["start"].iloc[0]
        end = begin + pd.Timedelta(hours=int(rows["storm_hours"].iloc[0]) + 2)
        times = pd.date_range(begin, end, freq="15min")
        events = get_profiles(begin, end)
        part = steps[steps["row"].isin(rows.index)]
        corners = []
        for row, item in rows.iterrows():
            mine = part[part["row"] == row]
            flags = mine.loc[mine["model"] >= line, "time"] + pd.Timedelta(minutes=5)  # radar arrives 5 minutes late
            depth = np.zeros(len(times))
            for event in events[events["sensor_id"] == item["sensor_id"]].itertuples():
                seconds = json.loads(event.flood_profile_time_secs)
                inches = json.loads(event.flood_profile_depth_inches)
                depth = np.maximum(depth, np.interp((times - event.start).total_seconds(), seconds, inches, left=0, right=0))
            corner = {"name": item["sensor_name"].split(" - ", 1)[-1], "borough": item["borough"],
                      "lat": round(item["latitude"], 5), "lon": round(item["longitude"], 5),
                      "flags": [int(np.ceil((when - begin).total_seconds() / 900)) for when in flags],
                      "most": round(float(item["max_depth"]), 1)}
            if depth.max() > 0:
                corner["depth"] = depth.round(1).tolist()
            if row in floods.index:
                rise = floods.loc[row, "start"]
                corner["rise"] = f"{rise:%-I:%M %p}"
                corner["warning"] = round((rise - flags.min()).total_seconds() / 60) if len(flags) else None
            corners.append(corner)
        output["storms"].append({"label": label, "times": [f"{when:%a %-I:%M %p}" for when in times], "corners": corners})
    history = table.groupby("sensor_id").agg(name=("sensor_name", "first"), borough=("borough", "first"), floods=("flood", "sum"),
                                             storms=("flood", "size"), deepest=("max_depth", "max")).query("storms >= 40")
    history["rate"] = history["floods"] / history["storms"]
    for item in history.sort_values(["floods", "rate"], ascending=False).head(12).itertuples():
        output["corners"].append({"name": item.name.split(" - ", 1)[-1], "borough": item.borough, "floods": int(item.floods),
                                  "storms": int(item.storms), "deepest": round(item.deepest)})
    with open("site/data.js", "w") as file:
        file.write("const DATA = " + json.dumps(output, separators=(",", ":")) + ";\n")
    for storm in output["storms"]:
        real = [corner for corner in storm["corners"] if "rise" in corner]
        early = [corner for corner in real if corner["warning"] is not None and corner["warning"] > 0]
        wrong = [corner for corner in storm["corners"] if corner["flags"] and "rise" not in corner]
        print(storm["label"], len(storm["times"]), "steps,", len(real), "floods,", len(early), "flagged early,", len(wrong), "false flags")


if __name__ == "__main__":
    main()
