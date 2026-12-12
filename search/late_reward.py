"""Paired play of a once-per-run, public-information late card reward policy."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import socket
import tempfile
import time

import numpy as np
import torch
from spire import exit_teacher as et
from spire.actor import BatchShape, EpisodeJob, TorchPolicy, parse_lineup
from spire.gym import same_obs, SeedStream
from spire.habit_eval import extract_card_reward_offers
from spire.schema import ActionCol, CardCol, G, Kind, OptionCol, OptionKind, Result, Table, Verb


def keep_captured_shapes(policy, need):
    # Same lifetime rule as the project's validated keepgraphs_exit_teacher wrapper.
    key = (need.batch, need.tokens)
    shape = policy._caps.get(key)
    if shape is None or not shape.fits(need):
        shape = need if shape is None else BatchShape(*(max(a,b) for a,b in zip(shape.astuple(),need.astuple())))
        policy._caps[key] = shape
        policy._staging.setdefault(shape, [])
    return shape


def make_context(spec, checkpoint, out):
    if "--search" not in spec.command or "--allow-debug-options" in spec.command:
        raise ValueError("Expected public search host")
    net, tok, version, extra = et.load_policy_net(checkpoint, device="cuda", weights="ema",
                                                  vocab_path=spec.vocab, catalog_path=spec.catalog)
    assert version == 255133 and extra["actor_reset_flags"] == 134216475
    ratings = "configs/removal-ratings.json"
    tok.config = replace(tok.config, commit_select=True, removal_rule=True, removal_ratings=ratings,
                         rules_mode="free")
    net.rules_mode = "free"
    # Only this policy instance changes graph-cache behavior.
    policy = TorchPolicy(net, tok, mode="greedy", seed=0, version=version, use_graphs=True,
                         max_graphs=1 << 20, include_pwin=True)
    policy._grow_shape = keep_captured_shapes.__get__(policy)
    return et.TeacherCtx(tok,net,policy,et.GameLogger(tok.vocab,out,{}),spec,extra["actor_reset_flags"],
                         et.load_rule(tok.vocab,ratings),tok.vocab.hash,extra["catalog_hash"],version,
                         tuple(tok.vocab["enum:RoomType"].entries), torch.device("cuda"))


def reward_rows(frame, vocab, bans, scores):
    """Label only actual legal pick/skip rows; reroll and potion are distinct actions."""
    result = {}
    skip_id = vocab["card_reward_alt"].index["SKIP"]
    for i, action in enumerate(frame.actions):
        if i in bans or not np.isfinite(scores[i]):
            continue
        verb = action[ActionCol.VERB]
        table, row = action[ActionCol.SRC_TABLE], action[ActionCol.SRC_ROW]
        if verb == Verb.PICK_OFFER_CARD and table == Table.CARDS:
            c = frame.table(Table.CARDS)[row]
            result[i] = vocab["card"].entries[c[CardCol.CARD_ID]]
        elif verb == Verb.SKIP:
            result[i] = "SKIP"
        elif verb == Verb.CHOOSE_OPTION and table == Table.OPTIONS:
            op = frame.table(Table.OPTIONS)[row]
            if op[OptionCol.KIND] == OptionKind.CARD_REWARD_ALT and op[OptionCol.KEY_ID] == skip_id:
                result[i] = "SKIP"
    return result


def candidates(labels, scores, greedy):
    if greedy not in labels:
        return []
    other = sorted((i for i in labels if i != greedy and labels[i] != "SKIP"),
                   key=lambda i: (-scores[i], i))
    return list(dict.fromkeys([greedy] + other[:1] + [i for i in labels if labels[i]=="SKIP"]))


def propose(ctx, host, frame, pre, greedy, rows, worlds, listener, sock, tags, record):
    cfg = et.ExitTeacherConfig(macro_horizon_mode="act3_terminal", macro_v3=False, macro_v3_max_child_steps=800)
    def sample(choices, n):
        seeds = [worlds.next() for _ in range(n)]
        records = et.eval_macro_candidates_on_seeds(ctx,host,frame,pre,choices,seeds,10,cfg,listener,sock,tags,[])
        if records is None:
            return None
        scores = {r:[v["score"] for v in records[r]] for r in choices}
        if any(len(v)!=n or any(x not in (0,1) for x in v) for v in scores.values()):
            raise ValueError("Incomplete or nonterminal rollout")
        return scores
    try:
        initial = sample(rows,4)
        record['discovery'] = initial
        if initial is None:
            record['fallback'] = "host_refused"
            return greedy
        alt = max(rows[1:], key=lambda r:sum(initial[r]))
        if sum(initial[alt]) <= sum(initial[greedy]):
            return greedy
        verify = sample([greedy,alt],6)
        record['confirmation'] = verify
        if verify is None:
            record['fallback'] = "host_refused"
        elif sum(verify[alt]) >= sum(verify[greedy])+1:
            return alt
    except et._ChildAbortedError as e:
        record['fallback'] = "child_aborted: "+str(e)
    return greedy


def play_suffix(ctx,host,frame,player):
    steps=0
    while frame.is_obs:
        actions,_,samples=et.decide(ctx,[(frame,player)])
        player.record(frame,samples[0],actions[0])
        frame=host.step(actions[0])
        steps+=1
        if steps >= et.MAX_DECISIONS:
            raise ValueError("Incomplete root suffix")
    if not frame.is_terminal or frame.result not in (Result.WIN,Result.LOSS):
        raise ValueError("Incomplete root episode")
    return frame.result==Result.WIN,steps


def play_pair(ctx, hosts, case, worlds, listener, sock, tags):
    seed=case['seed']
    job=EpisodeJob(parse_lineup("FOOL",ctx.tok.vocab),"FOOL",10,seed,seed)
    f,g=[h.reset_with(job.reset_cmd(ctx.flags,et.MAX_DECISIONS)) for h in hosts]
    player=et.Player(ctx)
    record=None
    steps=0
    started=time.monotonic()
    while f.is_obs:
        if not g.is_obs or not same_obs(f.payload,g.payload):
            raise ValueError(f"{seed} paired public prefix diverged at step {steps}")
        floor=int(f.gvals[G.TOTAL_FLOOR])
        eligible=(record is None and f.kind==Kind.CARD_REWARD and f.gvals[G.ACT_INDEX]==2 and 44<=floor<=47)
        offers=extract_card_reward_offers(f,ctx.tok.vocab["card"].entries) if eligible else []
        pre=player.fork() if len(set(offers))>=2 else None
        actions,logits,samples=et.decide(ctx,[(f,player)])
        greedy=chosen=actions[0]
        if pre is not None:
            scores=logits[0]
            labels=reward_rows(f,ctx.tok.vocab,player.cycle.active_bans,scores)
            rows=candidates(labels,scores,greedy)
            record=dict(floor=floor,step=steps,offers=offers,labels=labels,candidates=rows,greedy=greedy)
            ts=time.monotonic()
            if len(rows)>=2:
                chosen=propose(ctx,hosts[1],g,pre,greedy,rows,worlds,listener,sock,tags,record)
            else:
                record['fallback']='no_distinct_draft_alternative'
            record.update(chosen=chosen,seconds=round(time.monotonic()-ts,3))
        player.record(f,samples[0],greedy)
        steps+=1
        if chosen!=greedy:
            alt=pre.fork()
            root_actions,_,root_samples=et.decide(ctx,[(g,alt)])
            assert root_actions[0]==greedy
            alt.record(g,root_samples[0],chosen)
            off,n1=play_suffix(ctx,hosts[0],hosts[0].step(greedy),player)
            on,n2=play_suffix(ctx,hosts[1],hosts[1].step(chosen),alt)
            break
        f=hosts[0].step(greedy)
        g=hosts[1].step(greedy)
        if steps>=et.MAX_DECISIONS:
            raise ValueError("Root decision cap")
    else:
        assert f.is_terminal and g.is_terminal and f.result == g.result and f.result in (Result.WIN,Result.LOSS)
        off=on=f.result==Result.WIN
        n1=n2=0
    return dict(seed=seed,off=bool(off),on=bool(on),search=record,shared_steps=steps,
                off_steps=steps+n1,on_steps=steps+n2,seconds=round(time.monotonic()-started,3),
                historical_offer_match=bool(record and record['floor']==case['floor'] and record['offers']==case['visible_cards']))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('panel',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--shards',type=int,default=1)
    args=ap.parse_args()
    assert 0<=args.shard<args.shards
    panel=json.loads(args.panel.read_text())
    assert len(panel['cases'])==len({c['seed'] for c in panel['cases']})==32
    cases=panel['cases'][args.shard::args.shards]
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    protocol=dict(panel_sha256=sha256(args.panel.read_bytes()).hexdigest(),code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  shards=args.shards,shard=args.shard,weights=255133,gpu=torch.cuda.get_device_name(),torch=torch.__version__)
    meta=out/'protocol.json'
    if meta.exists() and json.loads(meta.read_text())!=protocol:
        raise RuntimeError("Cannot mix different pilot protocols")
    meta.write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(1)
    ctx=make_context(et.real_host_spec('configs/hosts/colab_search.toml'),
                     Path('../checkpoints/FOOL-s44fr4-h15-v255133-ema.pt'),out)
    tags=[0]
    hosts=[]
    try:
        with tempfile.TemporaryDirectory(dir='/tmp') as scratch, socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
            sock=str(Path(scratch)/'r.sock')
            listener.bind(sock); listener.listen(32)
            for name in ('off','on'):
                hosts.append(et.make_search_host(ctx,out/'logs',name))
            for j,case in enumerate(cases):
                idx=args.shard+j*args.shards
                dest=out/f'pair-{idx:02}.json'
                if dest.exists():
                    assert json.loads(dest.read_text())['seed']==case['seed']
                    continue
                # Search randomness uses only the preassigned experiment slot, never game RNG or seed contents.
                worlds=SeedStream(2193102+idx*1907)
                rec=play_pair(ctx,hosts,case,worlds,listener,sock,tags)
                tmp=dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(rec,ensure_ascii=False,indent=2))
                tmp.replace(dest)
                print(f"{idx:02} {case['seed']} off={int(rec['off'])} on={int(rec['on'])} {rec['seconds']}s",flush=True)
    finally:
        for h in hosts:
            h.close()
        ctx.policy.close()


if __name__=='__main__':
    main()
