"""Offline analysis of the completed A100 paired trial and the separate dev1000 panel.
Run from SpireNetFool with a Python environment containing scikit-learn and numpy.
"""
import argparse
import hashlib
import json
from collections import Counter
from math import comb, sqrt
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from diagnose_dev1000 import load_panel


def read_pairs():
    path = Path("runs/boss_ab3_extract/boss_ab3")
    records = [json.loads(line) for f in sorted(path.glob("a*/a*.jsonl")) for line in f.read_text().splitlines()]
    pairs = [r for r in records if r["event"] == "ab_pair"]
    con = [r for r in records if r["event"] == "game"]
    games = {r["seed"]: r for r in con}
    assert len(pairs) == len({p["seed"] for p in pairs}) == len(con) == len(games) == 200
    for p in pairs:
        g = games[p['seed']]
        assert p['version'] == g['version'] == 255133 and g['door_reached']
        assert (p['start_hp'],p['max_hp'],p['boss_name']) == (g['door_start_hp'],g['door_max_hp'],g['door_boss_name'])
        assert p['won_on'] == g['won'] and p['overrides'] == g['overrides']
        assert g['child_aborts'] == 0
    return pairs


def hp_band(x):
    return "<50%" if x < .50 else "50–<75%" if x < .75 else "75–100%"


def grouped_rates(items):
    groups = {}
    for key, lost in items:
        row = groups.setdefault(key, {"n":0, "lost":0})
        row["n"] += 1
        row["lost"] += int(lost)
    return groups


def pair_analysis(pairs):
    changes = [int(p["won_on"])-int(p["won_off"]) for p in pairs]
    n = len(changes)
    gained, hurt = changes.count(1), changes.count(-1)
    discordant = gained + hurt
    p_exact = min(1, 2*sum(comb(discordant,j) for j in range(min(gained,hurt)+1))/2**discordant)
    mean = sum(changes)/n
    se = sqrt(sum((d-mean)**2 for d in changes)/(n*(n-1)))
    low_hp = []
    for p in pairs:
        if not p["boss_a_won_off"]:
            continue
        # The recorder clips HP loss at zero. If entry was already >=75%, extra healing
        # cannot change this band. Here all zero-loss rows satisfy that condition.
        assert p["boss_a_hp_lost_off"]>0 or p["start_hp"]/p["max_hp"] >= .75
        band = hp_band((p['start_hp']-p['boss_a_hp_lost_off'])/p['max_hp'])
        low_hp.append((band, not p['won_off']))
    combos = {}
    for p,d in zip(pairs,changes):
        key = p["boss_name"]+" → "+p["boss_b_name"]
        row = combos.setdefault(key, Counter())
        row.update(n=1, off_loss=int(not p["won_off"]), on_loss=int(not p["won_on"]),
                   rescued=int(d==1), hurt=int(d==-1), hurt_at_first=int(d==-1 and not p["boss_a_won_on"]))
    failed = [p for p in pairs if not p['won_off']]
    return {"n":n, "wins_off":sum(p['won_off'] for p in pairs), "wins_on":sum(p['won_on'] for p in pairs),
            "rescued":gained, "hurt":hurt,"both_lost":sum(not p['won_off'] and not p['won_on'] for p in pairs),
            "mcnemar_exact":p_exact,"paired_lift_pp":100*mean,
            "paired_normal95_pp":[100*(mean-1.96*se),100*(mean+1.96*se)],
            "original_losses_searched":sum(p['searched_decs']>0 for p in failed),
            "original_losses_with_action_changed":sum(p['overrides']>0 for p in failed),
            "full_at_double_boss_entry_among_original_losses":sum(p['start_hp']==p['max_hp'] for p in failed),
            "first_boss_exit_hp_off":grouped_rates(low_hp),"boss_orders":combos,
            "searched_decisions":sum(p['searched_decs'] for p in pairs),"changed_actions":sum(p['overrides'] for p in pairs)}


def cv(rows, hp_index, penalty=.25):
    # Fixed penalty and splits; no fitting or selection on the untouched blind panel.
    rows = sorted(rows,key=lambda r:r['seed'])
    y = np.array([int(not r["win"]) for r in rows])
    cols = {name:np.empty(len(rows)) for name in ("hp","deck","hp_and_deck")}
    splits = StratifiedKFold(n_splits=5, shuffle=True,random_state=7081)
    for train,test in splits.split(np.zeros(len(y)),y):
        freq=Counter(card for i in train for card in set(rows[i]['act3_door_deck']))
        for name, pred in cols.items():
            def features(r):
                values={}
                if name != "deck":
                    values["hp_deficit_deciles"]=10*(1-r["boss_start_team_hp"][hp_index])
                if name != "hp":
                    values["deck_size_scaled"]=(r["act3_door_deck_size"]-30)/5
                    values.update({"card/"+k:v for k,v in Counter(r["act3_door_deck"]).items() if freq[k]>=10})
                return values
            enc=DictVectorizer()
            X=enc.fit_transform([features(rows[i]) for i in train])
            model=LogisticRegression(C=penalty,max_iter=500).fit(X,y[train])
            pred[test]=model.predict_proba(enc.transform([features(rows[i]) for i in test]))[:,1]
    return {k:{"oof_auc":round(roc_auc_score(y,p),3),"oof_brier":round(brier_score_loss(y,p),4)}
            for k,p in cols.items()}


def visible_offers(row, first_floor):
    return [e for e in row["card_reward_offers"] if e["act"] == 3 and first_floor <= e["floor"] < 48
            and len(set(e["cards"])) >= 2]


def make_pilot(rows):
    # Sampling uses seed and presence of a public offer, never baseline outcome or best alternative.
    eligible = [(r["seed"], offers[0]) for r in rows if (offers := visible_offers(r, 44))]
    def rank(item):
        return hashlib.sha256(("fool-late-reward-v1/"+item[0]).encode()).digest()
    return {"character":"FOOL","ascension":10,"game":"v0.114.0","policy_version":255133,
            "source":"FOOL-a10-dev1000","eligible":len(eligible),
            "decision":"first observed Act 3 card reward at floor 44..47 with >=2 distinct visible cards",
            "sampling":"first 32 by SHA256('fool-late-reward-v1/' + seed); no outcome filtering",
            "cases":[{"seed":seed,"floor":e["floor"],"visible_cards":e["cards"]}
                     for seed,e in sorted(eligible,key=rank)[:32]]}


def reward_window(rows, first_floor):
    totals=Counter()
    for r in rows:
        offers=visible_offers(r,first_floor)
        if not offers:
            continue
        totals.update(runs=1, run_losses=int(not r['win']))
        # Match repeated views of the first visible choice, not individual log entries.
        first=offers[0]
        picks={e["picked"] for e in offers if e["floor"]==first["floor"] and e["cards"]==first["cards"] and e.get("picked")}
        assert len(picks)<=1
        if not picks:
            totals.update(no_pick_recorded=1, no_pick_losses=int(not r["win"]))
    return totals


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-pilot", type=Path, help="write the 32 public reward decision references")
    args=parser.parse_args()
    dev=load_panel()
    pairs=read_pairs()
    assert not ({r["seed"] for r in dev} & {p["seed"] for p in pairs})
    door=[r for r in dev if r['act3_door_reached']]
    final=[r for r in door if len(r['boss_start_team_hp'])==4]
    out={"paired":pair_analysis(pairs),"overlapping_seeds":0,
         "dev_final_entry_hp":grouped_rates((hp_band(r["boss_start_team_hp"][3]),not r["win"]) for r in final),
         "dev_door_prediction":cv(door,2),"dev_final_prediction":cv(final,3),
         "dev_first_reward_from_floor":{str(lo):reward_window(dev,lo) for lo in (42,44,46)}}
    if args.write_pilot:
        args.write_pilot.write_text(json.dumps(make_pilot(dev), ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
