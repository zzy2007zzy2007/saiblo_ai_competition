#!/usr/bin/env python3
"""Replay a fixed locked subset and compare M52's menu with one extra proposal slot."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
for q in (ROOT,ROOT/"code",ROOT/"code/test_match",ROOT/"code/cpp_engine",ROOT/"Ant-Game"):
    if str(q) not in sys.path: sys.path.insert(0,str(q))
os.environ["OMP_NUM_THREADS"]="1"; os.environ["MKL_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["AZAI_PPO_V3_S1HP_H"]="32"; os.environ["AZAI_S1HP_H"]="32"; os.environ["AZAI_S1HP_TIEBREAK"]="x"
os.environ["AZAI_POSPIN_PPO_HOLD"]="1"; os.environ["AZAI_POSPIN_PPO_HOLD_RUNNERUP_BUILD"]="0"
for _k in ("AZAI_POSPIN_PPO_POSNET_CKPT","AZAI_POSPIN_PPO_LIGHT_QDISTILL_CKPT"): os.environ.pop(_k,None)

DATA_DIR=ROOT/"training_history/expert_single_actions_20261210_catalog"
MODEL_DIR=ROOT/"training_history/expert_proposal_training_fix_20261210"
OP_TO_FAMILY={11:"BUILD",13:"DOWNGRADE"}
FAMILY_TO_CLASS={"BUILD":0,"DOWNGRADE":16}
FAMILY_TO_MASK={"BUILD":0,"DOWNGRADE":1}
OPPONENTS=("runnerup","champion")


def sha256_file(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def _load_rows():
    manifest=json.loads((DATA_DIR/"manifest.json").read_text(encoding="utf-8"))
    census=json.loads((DATA_DIR/"census.json").read_text(encoding="utf-8"))
    selected=[]; counts=defaultdict(int)
    for g in census["games"]:
        if g["seed_split"]!="locked_test": continue
        p=DATA_DIR/g["dataset_file"]
        with np.load(p,allow_pickle=False) as z:
            for i in range(len(z["action_type"])):
                op=int(z["action_type"][i]); family=OP_TO_FAMILY[op]
                seed=int(z["seed"][i]); opponent=str(z["opponent"][i])
                row={"game_id":str(z["game_id"][i]),"source_group":g["source_group"],
                     "seed":seed,"opponent":opponent,"family":family,"op_type":op,
                     "round":int(z["round"][i]),"player":int(z["player"][i]),
                     "xy":[int(v) for v in z["action_xy"][i]],
                     "chosen_op":[int(v) for v in z["chosen_op"][i]],
                     "board":np.asarray(z["board"][i]).copy(),"stats":np.asarray(z["stats"][i]).copy(),
                     "legal_mask":np.asarray(z["legal_mask"][i]).copy()}
                row["bucket"]=(seed,opponent,family)
                row["sample_key"]=f"expert-proposal-menu-v1|{seed}|{opponent}|{row['source_group']}|{row['game_id']}|{row['round']}|{row['player']}|{family}"
                row["sample_hash"]=hashlib.sha256(row["sample_key"].encode("utf-8")).hexdigest()
                selected.append(row); counts[row["bucket"]]+=1
    buckets=defaultdict(list)
    for row in selected: buckets[row["bucket"]].append(row)
    picked=[]
    for bucket,rows in sorted(buckets.items()):
        if len(rows)<10: raise RuntimeError(f"preregistered bucket undersized: {bucket} n={len(rows)}")
        picked.extend(sorted(rows,key=lambda r:(r["sample_hash"],r["sample_key"]))[:10])
    if len(buckets)!=14 or len(picked)!=140: raise RuntimeError(f"fixed sample mismatch buckets={len(buckets)} rows={len(picked)}")
    if len({r["sample_key"] for r in picked})!=len(picked): raise RuntimeError("duplicate sample keys")
    return manifest,census,picked


def _canon_stats(stats,player):
    v=np.asarray(stats,dtype=np.float32).copy()
    expected=np.asarray([player==0,player==1,player==0,player==1],dtype=np.float32)
    if not np.array_equal(v[36:40],expected): raise RuntimeError("raw player-relative stats identity mismatch")
    v[36:40]=[1.0,0.0,1.0,0.0]
    return v


def _state_fingerprint(state):
    towers=[]
    for p in (0,1):
        towers.append(tuple(sorted((int(t.tower_id),int(t.x),int(t.y),int(t.tower_type)) for t in state.towers_of(p))))
    return (int(state.round_index),tuple(map(int,state.coins)),
            tuple(int(state._g.base_hp(p)) for p in (0,1)),
            tuple(len(state.ants_of(p)) for p in (0,1)),tuple(towers))


def _menus_by_family(bundles,state,player,P):
    by={"BUILD":[],"DOWNGRADE":[]}; raw={"BUILD":[],"DOWNGRADE":[]}
    towers={int(t.tower_id):t for t in state.towers_of(player)}
    for bundle in bundles:
        if not bundle: continue
        op=P._pos_to_operation(bundle[0])
        cls=P._op_class(op)
        family={0:"BUILD",16:"DOWNGRADE"}.get(cls)
        if family is None: continue
        triple=tuple(int(v) for v in bundle[0])
        if family=="BUILD":
            xy=(triple[1],triple[2]); tower_id=None
        else:
            tower=towers.get(triple[1])
            if tower is None: raise RuntimeError(f"menu downgrade has unknown tower id {triple[1]}")
            xy=(int(tower.x),int(tower.y)); tower_id=int(tower.tower_id)
        by[family].append(xy); raw[family].append({"xy":list(xy),"op":list(triple),"tower_id":tower_id})
    return by,raw


def _target_hit(family,xy,tower_id,target_xy,target_op):
    if xy is None or tuple(xy)!=tuple(target_xy): return False
    return family!="DOWNGRADE" or (tower_id is not None and int(tower_id)==int(target_op[1]))


def _load_model(device="cpu"):
    import torch
    sys.path.insert(0,str(ROOT/"code/my_ai/az_intent"))
    from train_expert_proposals import ProposalCNN
    ckpt_path=MODEL_DIR/"best_validation_provisional.pt"
    expected="aca1a43116b5aa61d5eb526efbc01a56cb0ed086f42c219c730ce04b3f1d547e"
    if sha256_file(ckpt_path)!=expected: raise RuntimeError("provisional checkpoint SHA changed")
    ckpt=torch.load(ckpt_path,map_location=device,weights_only=False)
    model=ProposalCNN().to(device); model.load_state_dict(ckpt["model_state"]); model.eval()
    return torch,model,ckpt_path


def _model_extra(torch,model,row,menu_xy,legal_mask,device="cpu"):
    board=torch.as_tensor(row["board"][None],dtype=torch.float32,device=device)
    stats=torch.as_tensor(_canon_stats(row["stats"],row["player"])[None],dtype=torch.float32,device=device)
    with torch.no_grad(): logits=model(board,stats)[0,FAMILY_TO_MASK[row["family"]]].cpu().numpy()
    points=np.argwhere(np.asarray(legal_mask,dtype=bool))
    ordered=sorted((tuple(map(int,xy)) for xy in points),key=lambda xy:(-float(logits[xy]),xy[0],xy[1]))
    menu_set={tuple(xy) for xy in menu_xy}
    chosen=next((xy for xy in ordered if xy not in menu_set),None)
    score=None if chosen is None else float(logits[chosen])
    return chosen,score



def _canonical_legal_score_extra(state, player, family, legal_mask, menu_records, catalog, incumbent_extra):
    """Canonical position score over all exact-legal cells, even if catalog filters them."""
    if family == "BUILD":
        # Exact S1HP ranking used by the incumbent menu; its ninth item is the next legal cell.
        return incumbent_extra
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    menu_ids={int(rec["tower_id"]) for rec in menu_records if rec["tower_id"] is not None}
    ranked=[]
    for tower in state.towers_of(int(player)):
        xy=(int(tower.x),int(tower.y))
        if not bool(legal_mask[xy]): continue
        op=Operation(OperationType.DOWNGRADE_TOWER,int(tower.tower_id))
        if not state.can_apply_operation(int(player),op): raise RuntimeError("native mask and can_apply disagree for downgrade")
        refund=float(state.operation_income(int(player),op))
        score=refund*0.04-float(state.slot_priority(int(player),int(tower.x),int(tower.y)))*0.3-float(tower.level)*3.0
        pressure=float(catalog._local_enemy_pressure(state,int(player),int(tower.x),int(tower.y)))
        ranked.append(((-score,int(tower.tower_id),-1),tower,score,pressure))
    ranked.sort(key=lambda item:item[0])
    for _key,tower,score,pressure in ranked:
        if int(tower.tower_id) in menu_ids: continue
        return {"xy":[int(tower.x),int(tower.y)],"op":[13,int(tower.tower_id),-1],
                "tower_id":int(tower.tower_id),"score":float(score),
                "catalog_pressure":float(pressure),"would_be_pressure_filtered":bool(pressure>1.5)}
    return None


def _sample_map(picked):
    out=defaultdict(dict)
    for row in picked: out[(row["source_group"],row["game_id"])][(row["round"],row["player"])]=row
    return out


def _replay_one(game,rows_by_key,feat,catalog,menu_fn,torch,model,phase_test=False,deadline=None):
    from my_ai.az_intent.game_state_facade import GameStateFacade
    from SDK.backend.model import Operation
    from SDK.utils.constants import OperationType
    from collect_expert_single_actions import _legal_masks,_decision_context,OP_BUILD,OP_DOWNGRADE
    from my_ai.az_intent import ppo_v3_pos as P
    from pos_menu_ppo import make_ppo_menu_fn
    from my_ai.az_intent.light_s1hp import s1hp_tiebreak

    state=GameStateFacade.initial(seed=int(game["seed"]),cold_handle_rule_illegal=False)
    expected_rounds=int(game["rounds"]); actions=game["actions"]
    if len(actions)!=expected_rounds*2: raise RuntimeError("source action trace length mismatch")
    out=[]
    for rnd in range(expected_rounds):
        if state.terminal or int(state.round_index)!=rnd: raise RuntimeError("premature replay terminal/round mismatch")
        for player in (0,1):
            key=(rnd,player)
            if key not in actions: raise RuntimeError(f"missing source actions {key}")
            triples=actions[key]
            row=rows_by_key.get(key)
            if row is not None:
                if player!=int(row["player"]) or rnd!=int(row["round"]): raise RuntimeError("selected replay key mismatch")
                if len(triples)!=1 or tuple(map(int,triples[0]))!=tuple(row["chosen_op"]):
                    raise RuntimeError("stored expert action/source action mismatch")
                fp0=_state_fingerprint(state)
                feat_row=feat.encode_observation(state,player,np.zeros(96,dtype=np.int8),context=_decision_context(player))
                board=np.asarray(feat_row["board"],dtype=np.float16)
                stats=np.asarray(feat_row["stats"],dtype=np.float16)
                if not np.array_equal(board,row["board"]) or not np.array_equal(stats,row["stats"]):
                    raise RuntimeError(f"stored raw board/stats differ from exact replay {game['game']} r{rnd} p{player}")
                masks,_=_legal_masks(state,player)
                if not np.array_equal(masks,row["legal_mask"]): raise RuntimeError("stored exact legal mask mismatch")
                slot=FAMILY_TO_MASK[row["family"]]; x,y=row["xy"]
                if not masks[slot,x,y]: raise RuntimeError("teacher target not in exact native mask")
                towers={int(t.tower_id):t for t in state.towers_of(player)}
                target_tower_id=None
                if row["family"]=="DOWNGRADE":
                    target_tower_id=int(row["chosen_op"][1])
                    t=towers.get(target_tower_id)
                    if t is None or (int(t.x),int(t.y))!=(x,y): raise RuntimeError("DOWNGRADE target id/xy mismatch")
                probs=menu_fn.class_probs(state,player)
                selected_class=(int(sorted(probs.items(),key=lambda kv:-kv[1])[0][0]) if probs else None)
                bundles=menu_fn(state,player,1)
                by_family,raw_menus=_menus_by_family(bundles,state,player,P)
                for family,records in raw_menus.items():
                    sm=FAMILY_TO_MASK[family]
                    for rec in records:
                        xx,yy=rec["xy"]
                        if not masks[sm,xx,yy]: raise RuntimeError(f"ordinary C002 menu contains mask-illegal {family} cell")
                base_hit=any(_target_hit(row["family"],tuple(rec["xy"]),rec["tower_id"],row["xy"],row["chosen_op"])
                             for rec in raw_menus[row["family"]])
                target_cls=FAMILY_TO_CLASS[row["family"]]
                gate=selected_class==target_cls
                ranked=[]; incumbent_extra=None
                if gate:
                    original_k=menu_fn.k_pos
                    try:
                        menu_fn.k_pos=9
                        ranked=menu_fn.positions(state,player,target_cls)
                    finally:
                        menu_fn.k_pos=original_k
                    actual=[tuple(v["op"]) for v in raw_menus[row["family"]]]
                    if [tuple(v) for v in ranked[:8]]!=actual:
                        raise RuntimeError(f"production PpoMenu top8 differs from first 8 of rank9 for {row['family']}")
                    if len(ranked)>8:
                        op=tuple(map(int,ranked[8]))
                        if row["family"]=="BUILD":
                            incumbent_extra={"xy":[op[1],op[2]],"op":list(op),"tower_id":None}
                        else:
                            t=towers.get(op[1])
                            if t is None: raise RuntimeError("incumbent downgrade next-outside has unknown tower")
                            incumbent_extra={"xy":[int(t.x),int(t.y)],"op":list(op),"tower_id":int(t.tower_id)}
                family_mask=masks[slot]
                canonical_score_extra=None
                if gate:
                    canonical_score_extra=_canonical_legal_score_extra(state,player,row["family"],family_mask,raw_menus[row["family"]],catalog,incumbent_extra)
                learned_xy,learned_score=(None,None)
                if gate:
                    learned_xy,learned_score=_model_extra(torch,model,row,by_family[row["family"]],family_mask)
                learned_extra=None
                if learned_xy is not None:
                    if row["family"]=="BUILD": learned_extra={"xy":list(learned_xy),"op":[OP_BUILD,*learned_xy],"tower_id":None}
                    else:
                        tower=next((t for t in state.towers_of(player) if (int(t.x),int(t.y))==learned_xy),None)
                        if tower is None: raise RuntimeError("legal downgrade mask location has no owned tower")
                        learned_extra={"xy":list(learned_xy),"op":[OP_DOWNGRADE,int(tower.tower_id),-1],"tower_id":int(tower.tower_id)}
                expert_in_menu=bool(base_hit)
                def extra_hit(rec):
                    if rec is None: return False
                    return _target_hit(row["family"],tuple(rec["xy"]),rec["tower_id"],row["xy"],row["chosen_op"])
                row_result={"sample_key":row["sample_key"],"sample_hash":row["sample_hash"],
                    "game_id":row["game_id"],"seed":row["seed"],"round":rnd,"player":player,
                    "opponent":row["opponent"],"family":row["family"],"selected_class":selected_class,
                    "gate_eligible":bool(gate),"expert_xy":row["xy"],"expert_op":row["chosen_op"],
                    "original_menu_size":len(bundles),"family_menu":raw_menus[row["family"]],
                    "expert_in_original_menu":expert_in_menu,
                    "learned_extra":learned_extra,"learned_extra_score":learned_score,
                    "learned_extra_hits_label":extra_hit(learned_extra),
                    "incumbent_next_outside":incumbent_extra,
                    "incumbent_extra_hits_label":extra_hit(incumbent_extra),
                    "canonical_legal_score_extra":canonical_score_extra,
                    "canonical_legal_score_extra_hits_label":extra_hit(canonical_score_extra),
                    "learned_combined_hits_label":bool(expert_in_menu or extra_hit(learned_extra)),
                    "incumbent_combined_hits_label":bool(expert_in_menu or extra_hit(incumbent_extra)),
                    "canonical_legal_score_combined_hits_label":bool(expert_in_menu or extra_hit(canonical_score_extra)),
                    "learned_incumbent_extra_overlap":bool(learned_extra is not None and incumbent_extra is not None and tuple(learned_extra["xy"])==tuple(incumbent_extra["xy"])),
                    "learned_canonical_score_extra_overlap":bool(learned_extra is not None and canonical_score_extra is not None and tuple(learned_extra["xy"])==tuple(canonical_score_extra["xy"])),
                    "state_fingerprint":str(fp0)}
                if _state_fingerprint(state)!=fp0: raise RuntimeError("feature/menu scoring mutated replay state")
                if phase_test:
                    probs2=menu_fn.class_probs(state,player)
                    if selected_class!=(int(sorted(probs2.items(),key=lambda kv:-kv[1])[0][0]) if probs2 else None): raise RuntimeError("C002 class output not deterministic")
                    menu_fn._cache.clear()
                    bundles2=menu_fn(state,player,1)
                    fam2,_=_menus_by_family(bundles2,state,player,P)
                    if fam2!=by_family: raise RuntimeError("C002 candidate menu not deterministic")
                out.append(row_result)
                if deadline is not None and time.perf_counter()>deadline: raise TimeoutError("audit exceeded preregistered 180s limit; partial JSONL retained")
            operations=[Operation(OperationType(int(t)),int(a0),int(a1)) for t,a0,a1 in triples]
            state.apply_operation_list(player,operations)
        state.advance_round()
    terminal_hp=[int(state._g.base_hp(0)),int(state._g.base_hp(1))]
    if not state.terminal or terminal_hp!=[int(x) for x in game["base_hp"]] or int(state._g.winner())!=int(str(game["winner_side"])[1:]):
        raise RuntimeError(f"source terminal state mismatch game={game['game']}")
    return out


def _aggregate(rows):
    by={}
    for family in ("BUILD","DOWNGRADE"):
        for opponent in OPPONENTS:
            cell=[r for r in rows if r["family"]==family and r["opponent"]==opponent]
            gated=[r for r in cell if r["gate_eligible"]]
            if not cell: continue
            base=sum(r["expert_in_original_menu"] for r in cell)
            gbase=sum(r["expert_in_original_menu"] for r in gated)
            by[f"{family}::{opponent}"]={"n_sampled":len(cell),"gate_n":len(gated),"gate_fraction":len(gated)/len(cell),
                "original_menu_hit_all":base,"original_menu_coverage_all":base/len(cell),
                "original_menu_hit_gated":gbase,"original_menu_coverage_gated":gbase/len(gated) if gated else None,
                "learned_extra_incremental_hits":sum(r["learned_extra_hits_label"] and not r["expert_in_original_menu"] for r in gated),
                "incumbent_extra_incremental_hits":sum(r["incumbent_extra_hits_label"] and not r["expert_in_original_menu"] for r in gated),
                "learned_combined_hit_rate_gated":sum(r["learned_combined_hits_label"] for r in gated)/len(gated) if gated else None,
                "incumbent_combined_hit_rate_gated":sum(r["incumbent_combined_hits_label"] for r in gated)/len(gated) if gated else None,
                "learned_extra_available":sum(r["learned_extra"] is not None for r in gated),
                "incumbent_extra_available":sum(r["incumbent_next_outside"] is not None for r in gated),
                "canonical_legal_score_extra_available":sum(r["canonical_legal_score_extra"] is not None for r in gated),
                "canonical_legal_score_extra_incremental_hits":sum(r["canonical_legal_score_extra_hits_label"] and not r["expert_in_original_menu"] for r in gated),
                "canonical_legal_score_combined_hit_rate_gated":sum(r["canonical_legal_score_combined_hits_label"] for r in gated)/len(gated) if gated else None,
                "learned_canonical_score_overlap_n":sum(r["learned_canonical_score_extra_overlap"] for r in gated),
                "both_learned_and_canonical_available_n":sum(r["learned_extra"] is not None and r["canonical_legal_score_extra"] is not None for r in gated),
                "both_available_original_miss_n":sum(not r["expert_in_original_menu"] and r["learned_extra"] is not None and r["canonical_legal_score_extra"] is not None for r in gated),
                "both_available_miss_learned_hits":sum(not r["expert_in_original_menu"] and r["learned_extra"] is not None and r["canonical_legal_score_extra"] is not None and r["learned_extra_hits_label"] for r in gated),
                "both_available_miss_canonical_hits":sum(not r["expert_in_original_menu"] and r["learned_extra"] is not None and r["canonical_legal_score_extra"] is not None and r["canonical_legal_score_extra_hits_label"] for r in gated),
                "extra_overlap_n":sum(r["learned_incumbent_extra_overlap"] for r in gated)}
    return by


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir",default="training_history/expert_proposal_menu_coverage_20261210")
    ap.add_argument("--phase-test",action="store_true")
    ap.add_argument("--timeout-sec",type=float,default=180.0)
    args=ap.parse_args()
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    if torch.get_num_threads()!=1: raise RuntimeError("Torch intra-op thread limit not applied")
    manifest,census,picked=_load_rows()
    if args.phase_test:
        phase=[]; seen=set()
        for fam in ("BUILD","DOWNGRADE"):
            for opp in OPPONENTS:
                row=next(r for r in picked if r["family"]==fam and r["opponent"]==opp)
                phase.append(row); seen.add(row["sample_key"])
        picked=phase
    out_dir=(ROOT/args.out_dir).resolve()
    if out_dir.exists(): raise FileExistsError(f"output exists: {out_dir}")
    out_dir.mkdir(parents=True)
    import c032_lightning_timing as c032
    games=c032._games(); game_map={(g["source_group"],g["game"]):g for g in games}
    wanted=_sample_map(picked)
    missing=set(wanted)-set(game_map)
    if missing: raise RuntimeError(f"selected source games missing: {sorted(missing)}")
    from SDK.utils.features import FeatureExtractor
    from SDK.utils.actions import ActionCatalog
    feat=FeatureExtractor(max_actions=96); catalog=ActionCatalog(max_actions=96)
    # Importing this wrapper installs M52's exact frozen C002 menu environment.
    import az_bridge_ai_m52_criticleaf  # noqa:F401
    from pos_menu_ppo import make_ppo_menu_fn
    from my_ai.az_intent import ppo_v3_pos as P
    if os.environ.get("AZAI_POSPIN_PPO_TOPK")!="1" or os.environ.get("AZAI_POSPIN_PPO_KPOS")!="8" or os.environ.get("AZAI_POSPIN_PPO_BUILD_SCORE")!="s1hp":
        raise RuntimeError("M52 production menu environment did not install expected top1/KPOS8/BUILD-S1HP config")
    if P.S1HP_H!=32 or os.environ.get("AZAI_S1HP_TIEBREAK","x")!="x": raise RuntimeError("M52 S1HP horizon/tie-break differs from frozen C002")
    menu_fn=make_ppo_menu_fn(); torch,model,ckpt_path=_load_model("cpu")
    manifest_path=DATA_DIR/"manifest.json"; ckpt_hash=sha256_file(ckpt_path)
    start=time.perf_counter(); deadline=start+float(args.timeout_sec)
    out_path=out_dir/"rows.jsonl"
    all_results=[]
    with out_path.open("w",encoding="utf-8") as f:
        for game_key,rows in wanted.items():
            results=_replay_one(game_map[game_key],rows,feat,catalog,menu_fn,torch,model,args.phase_test,deadline)
            for result in results:
                f.write(json.dumps(result,ensure_ascii=False)+"\n"); f.flush()
                all_results.append(result)
                print(f"[row {len(all_results)}/{len(picked)}] {result['family']} {result['opponent']} seed={result['seed']} r={result['round']} gate={result['gate_eligible']} base={result['expert_in_original_menu']} learned={result['learned_extra_hits_label']} incumbent={result['incumbent_extra_hits_label']} elapsed={time.perf_counter()-start:.1f}s",flush=True)
                if args.phase_test and len(all_results)>=4: break
            if args.phase_test and len(all_results)>=4: break
    if args.phase_test and len(all_results)!=4: raise RuntimeError(f"phase test expected four rows got {len(all_results)}")
    result={"plan":"docs/plan_expert_proposal_c002_menu_coverage_20261210.md","phase_test":bool(args.phase_test),
        "n_rows":len(all_results),"fixed_sample_total":140,"locked_split":"locked_test",
        "sample_rule":"first 10 per available seed×opponent×family bucket ordered by SHA256 of preregistered sample key",
        "data_manifest_sha256":sha256_file(manifest_path),"model_checkpoint_sha256":ckpt_hash,
        "source_games_replayed":[list(x) for x in sorted(wanted)],"c002_config":{"policy_checkpoint":"training_history/ppo_v3_e3_long/iter0150.pt","menu":"pos_menu_ppo.PpoMenu","topk_class":1,"kpos":8,"build":"S1HP H32","downgrade":"official class catalog positions","s1hp_tiebreak":"x"},
        "elapsed_seconds":time.perf_counter()-start,"metrics_by_family_opponent":_aggregate(all_results),
        "ordinary_menu_coverage":"Exact output of production M52 PpoMenu; no stage-2 search or rollouts.",
        "canonical_comparators":{"filtered_next_outside":"production PpoMenu positions ninth candidate; pressure filter preserved; unavailable counts as no proposal", "no_filter_legal_score":"same official S1HP (BUILD) or ActionCatalog score formula (DOWNGRADE) over exact-legal positions outside the menu"},
        "strength_claim":False,"ordinary_menu_row_file":"rows.jsonl"}
    (out_dir/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[done] rows={len(all_results)} phase_test={args.phase_test} output={out_dir} elapsed={result['elapsed_seconds']:.1f}s",flush=True)
    return 0

if __name__=="__main__": raise SystemExit(main())
