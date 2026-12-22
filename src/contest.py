"""Seven models and a few simple rules for street floods, all given the same data and the same unseen tests.

before-new : only what is known BEFORE the storm, at corners the model has never seen
before-old : only what is known BEFORE the storm, at corners with a flood history. Train up to 2025, test on 2026
during-new : radar rain as it falls, at corners the model has never seen
"""
import sys
import warnings
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import QuantileTransformer
from experiments import caught_in_top
from radar_test import PLACE, RADAR, split_again

warnings.filterwarnings("ignore")
FORECAST = ["fc_total", "fc_peak", "fc_peak_nearby", "fc_peak_typical", "fc_total_nearby", "rain_before_72h", "tide_high",
            "season_sin", "season_cos"]
CLUES = ["building_year", "building_density", "open_space", "industrial", "trees", "leaf_drop_trees", "litter_calls",
         "cave_ins", "rain_gardens", "street_width", "near_highway", "paving_rating"]
CALLS = ["flood_calls_year", "clog_calls_year", "backup_calls_year"]
HISTORY = ["past_floods", "past_rate"]


class Net(torch.nn.Module):
    """kind = plain network, memory network (GRU) or transformer. The last two read the rain hour by hour."""

    def __init__(self, kind, wide, channels):
        super().__init__()
        self.kind, size = kind, 32
        self.corner = torch.nn.Sequential(torch.nn.Linear(wide, 64), torch.nn.GELU(), torch.nn.Dropout(0.3), torch.nn.Linear(64, size))
        if kind == "memory":
            self.rain = torch.nn.GRU(channels, size, batch_first=True)
        if kind == "transformer":
            self.enter = torch.nn.Linear(channels, size)
            self.place = torch.nn.Parameter(torch.randn(24, size) * 0.02)
            layer = torch.nn.TransformerEncoderLayer(size, 4, 64, dropout=0.2, batch_first=True, norm_first=True)
            self.blocks = torch.nn.TransformerEncoder(layer, 2)
        self.end = torch.nn.Sequential(torch.nn.GELU(), torch.nn.Dropout(0.3), torch.nn.Linear(size, 1))

    def forward(self, corner, rain):
        mix = self.corner(corner)
        if self.kind == "memory":
            mix = mix + self.rain(rain)[1][0]
        if self.kind == "transformer":
            # The corner joins the hours as one extra word, so attention can link corner facts to rain hours.
            words = torch.cat([mix[:, None], self.enter(rain) + self.place], dim=1)
            mix = self.blocks(words)[:, 0]
        return self.end(mix)[:, 0]


def network(kind, x, rain, y, x_new, rain_new):
    # Every flood, plus a quarter of the dry cases. This speeds training and only shifts the scale, not the ranking.
    keep = (y == 1) | (np.random.default_rng(0).random(len(y)) < 0.25)
    x, rain, y = x[keep], rain[keep], y[keep]
    guess = 0
    for seed in range(2):
        torch.manual_seed(seed)
        model = Net(kind, x.shape[1], rain.shape[2])
        steps = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.02)
        loss_of = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(3.0))
        a, b, c = torch.tensor(x), torch.tensor(rain), torch.tensor(y, dtype=torch.float32)
        for _ in range(12):
            for pick in torch.randperm(len(a)).split(256):
                steps.zero_grad()
                loss_of(model(a[pick], b[pick]), c[pick]).backward()
                steps.step()
        model.eval()
        with torch.no_grad():
            guess = guess + torch.sigmoid(model(torch.tensor(x_new), torch.tensor(rain_new))).numpy()
    return guess / 2


def all_models(x, rain, y, x_new, rain_new):
    result = {}
    result["logistic"] = LogisticRegression(C=0.05, max_iter=2000).fit(x, y).predict_proba(x_new)[:, 1]
    result["boosted trees"] = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=60,
        l2_regularization=10, max_features=0.5, random_state=1).fit(x, y).predict_proba(x_new)[:, 1]
    result["random forest"] = RandomForestClassifier(200, min_samples_leaf=15, max_features=0.3, n_jobs=1,
                                                     random_state=1).fit(x, y).predict_proba(x_new)[:, 1]
    result["similar streets"] = KNeighborsClassifier(150, weights="distance").fit(x, y).predict_proba(x_new)[:, 1]
    for kind in ("plain", "memory", "transformer"):
        result[kind + " network"] = network(kind, x, rain, y, x_new, rain_new)
    return result


def one_split(table, columns, rain, y, train, test):
    torch.set_num_threads(1)
    middle = table.loc[train, columns].median()
    scale = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0)
    x = np.clip(scale.fit_transform(table.loc[train, columns].fillna(middle)), -3, 3).astype("float32")
    x_new = np.clip(scale.transform(table.loc[test, columns].fillna(middle)), -3, 3).astype("float32")
    return all_models(x, rain[train], y[train], x_new, rain[test])


def radar_series(table):
    radar = np.load("data/clean/radar.npz")
    hours = pd.Series(np.arange(len(radar["hours"])), index=pd.DatetimeIndex(radar["hours"]))
    hours = hours[~hours.index.duplicated()]
    row = ((40.95 - table["latitude"]) / 0.01).astype(int).values
    col = ((table["longitude"] + 74.30) / 0.01).astype(int).values
    series = np.zeros((len(table), 24, 2), dtype="float32")
    hourly, burst = np.nan_to_num(radar["hourly"]), np.nan_to_num(radar["quarter_peak"])
    for number, (start, length) in enumerate(zip(table["start"], table["storm_hours"])):
        if start in hours.index:
            spot, length = hours[start], min(int(length), 24)
            series[number, :length] = np.stack([hourly[spot:spot + length, row[number], col[number]],
                                                burst[spot:spot + length, row[number], col[number]]], axis=1)
    return series


def run(setting, seed):
    table = pd.read_pickle("data/clean/table_all.pkl")
    table = split_again(table, seed)
    during = setting == "during-new"
    columns = (RADAR if during else FORECAST) + PLACE + CLUES + CALLS + (HISTORY if setting == "before-old" else [])
    columns = list(dict.fromkeys(columns))
    rain = radar_series(table) if during else np.load("data/clean/forecast_series.npy")
    rain = np.sqrt(np.clip(rain, 0, None)) * 2
    y = table["flood"].values
    scores = {}
    if setting == "before-old":
        splits = [((table["start"] < "2026-01-01").values, (table["start"] >= "2026-01-01").values)]
    else:
        splits = [(((table["sensor_id_fold"] != a) & (table["storm_fold"] != b)).values,
                   ((table["sensor_id_fold"] == a) & (table["storm_fold"] == b)).values) for a in range(5) for b in range(5)]
    guesses = Parallel(n_jobs=8)(delayed(one_split)(table, columns, rain, y, train, test) for train, test in splits)
    for (train, test), found in zip(splits, guesses):
        for name, guess in found.items():
            scores.setdefault(name, np.full(len(table), np.nan))[test] = guess
    tested = np.any([test for _, test in splits], axis=0)
    wet = table["radar_peak_15m"] if during else table["fc_peak_nearby"]
    ranks = [pd.Series(scores[name]).rank(pct=True).values for name in ("boosted trees", "logistic", "transformer network")]
    scores["blend of three"] = np.mean(ranks, axis=0)
    scores["RULE 311 flood calls"] = table["flood_calls_year"].values.astype(float)
    scores["RULE rain x 311 calls"] = (wet * (1 + table["flood_calls_year"])).values
    if setting == "before-old":
        scores["RULE past floods here"] = table["past_rate"].values
        scores["RULE rain x past floods"] = (wet * table["past_rate"]).values
    rows = []
    for name, guess in scores.items():
        part, value = table[tested].reset_index(drop=True), guess[tested]
        caught = caught_in_top(part, value)
        top = value >= np.quantile(value, 0.95)
        rows.append({"setting": setting, "seed": seed, "model": name, "auc": roc_auc_score(part["flood"], value),
                     "precision": average_precision_score(part["flood"], value), "in_storm": caught["caught"].sum() / caught["all"].sum(),
                     "overall5": part["flood"][top].sum() / part["flood"].sum(), "caught": caught["caught"].values, "all": caught["all"].values,
                     "guess": value.astype("float32")})
    return rows


if __name__ == "__main__":
    pd.DataFrame(run(sys.argv[1], int(sys.argv[2]))).to_pickle(f"data/clean/contest_{sys.argv[1]}_{sys.argv[2]}.pkl")
