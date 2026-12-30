"""R78: populate previously disconnected score-derived deep-context features.

The original V231 recipe computes finite means of opponents' season-to-date
win rates at the time of each previous game, not their current win rates.
No historical decision records, price policy, or provider code modified.
"""
from collections import Counter,defaultdict
from statistics import mean
from zoneinfo import ZoneInfo
import math
import os

def enabled():
    return os.getenv('NCAAF_V55_R78_ENABLED')=='1'

def _finite(x):
    return isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x)

def score_context(teams,held,at):
    """Use the existing validated, completed CFBD scores observed before at.
    Earlier Eastern dates only for opponent baselines; a same-day collision
    cannot be ordered with verified final availability and holds the SOS field.
    First-game opponent baseline is null, as defined by the original recipe.
    """
    eastern=ZoneInfo('America/New_York')
    counts=Counter();participants=defaultdict(list); invalid=set(held)
    schedules={}
    for key,rows in teams.items():
        if key in held:continue
        ids=set(); valid=[]
        for kick,gid,pf,pa in rows:
            if not kick or kick.tzinfo is None or kick>=at or not gid or gid in ids or not all(_finite(v) and v>=0 for v in (pf,pa)):
                invalid.add(key);break
            valid.append((kick,gid,pf,pa));ids.add(gid)
        if key in invalid:continue
        if len({x[0] for x in valid})!=len(valid):invalid.add(key);continue
        schedules[key]=sorted(valid)
        for kick,gid,pf,pa in valid:participants[key[0],gid].append((key[1],kick,pf,pa))
    result={}
    for (year,team),games in schedules.items():
        if not games:continue
        # Every previous game must still have an exact opposite canonical side.
        pairs=[]
        for kick,gid,pf,pa in games:
            sides=participants[year,gid]
            opponents=[x for x in sides if x[0]!=team and x[1:]==(kick,pa,pf)]
            if len(sides)!=2 or len(opponents)!=1 or (year,opponents[0][0]) in invalid:
                counts['unpaired_prior_game']+=1;break
            pairs.append(opponents[0][0])
        if len(pairs)!=len(games):continue
        fields={'Deep_Game_Count_Prior':len(games)}
        for n,window in (('Season',games),('Recent3',games[-3:]),('Recent5',games[-5:])):
            fields[f'CTX_{n}_Off_PPG']=mean(r[2] for r in window)
            fields[f'CTX_{n}_Def_PPG']=mean(r[3] for r in window)
        baselines=[]; ambiguous=False
        for (kick,gid,_,_),opp in zip(games,pairs):
            history=schedules.get((year,opp),())
            earlier=[x for x in history if x[1]!=gid and x[0]<kick]
            if any(x[0].astimezone(eastern).date()>=kick.astimezone(eastern).date() for x in earlier):
                ambiguous=True;break
            if earlier:
                baselines.append(mean(1 if pf>pa else .5 if pf==pa else 0 for _,_,pf,pa in earlier))
        if ambiguous:counts['ambiguous_same_day_opponent_baseline']+=1
        elif baselines:
            fields['CTX_SOS_WinPct']=mean(baselines);counts['sos_team_seasons']+=1
            counts['sos_observations']+=len(baselines)
        else:counts['no_prior_opponent_baseline']+=1
        result[year,team]=fields
    counts['score_context_team_seasons']=len(result)
    return result,dict(counts)

def merge_fields(old,new):
    """Populate only absent values; never change an existing finite input."""
    counts=Counter()
    for k,v in new.items():
        if not _finite(v):continue
        if k in old and _finite(old[k]):
            if not math.isclose(old[k],v,rel_tol=1e-8,abs_tol=1e-9):counts['existing_value_conflict:'+k]+=1
            continue
        old[k]=v;counts['added:'+k]+=1
    return counts

def paired_context(teams,held,fixtures,features,at,backend,target):
    """Use exact current fixture identity and canonical ID. Share the resulting
    immutable score-context overlay with the existing R71 per-job cache."""
    context,counts=score_context(teams,held,at);counts=Counter(counts)
    for gid,fixture in fixtures.items():
        cid=backend._v55_live_id(features.get(gid,{}).get('cfbd_game_id')) or backend._v55_live_id(fixture.get('CFBD_Game_ID'))
        _,h,a,kick,_,_=backend._v55_board_fixture_identity(fixture)
        year=backend.num(fixture.get('Season'))
        if not cid or not h or not a or h==a or not kick or kick<=at or year is None or year!=int(year):continue
        if any(r[1]==cid for tm in (h,a) for r in teams.get((int(year),tm),())):continue
        new={f'{prefix}_{k}':v for prefix,tm in (('Team',h),('Opp',a)) for k,v in context.get((int(year),tm),{}).items()}
        if new:counts.update(merge_fields(target.setdefault(gid,{}),new))
    return {'status':'PASS' if counts.get('score_context_team_seasons') else 'NO_VERIFIED_SCORE_CONTEXT',
            'source':'CFBD_COMPLETED_GAMES_EXISTING_ASOF','counts':dict(counts),'extra_source_queries':0,'authority':0}

def contract_inventory(systems,backend,research,native):
    """Every frozen atom gets reviewed dependencies or an explicit unmapped state.
    Never infer a contract from the name."""
    fields={};by_system={}
    for sid,r in sorted(systems.items()):
        entries={}
        for atom in r['atoms']:
            if r['lane']=='NATIVE':
                if atom in ('EXPERT_PATHI_ANY','EXPERT_PATHI_MULTI_2PLUS'):
                    groups=[list(g) for g in [(f,) for f in native._pathi_fields(research._extended_atoms)]]
                    kind='THRESHOLD_FAMILY'
                else:
                    groups=native.FIELDS.get(atom) or native.TEXT_FIELDS.get(atom) or native.r66_field_groups(atom)
                    kind='ALL_GROUPS_ANY_ALIAS'
            else:
                columns=backend._R47_FIELDS.get(atom) or research._V55_R26_ATOM_FIELDS.get(atom)
                groups=[(x,) for x in columns] if columns else None
                kind='UNIFIED_CAPTURE_CONTRACT'
            if groups:
                dep={'status':'MAPPED','logic':kind,'field_groups':[list(g) for g in groups]}
            else:dep={'status':'CONTRACT_NOT_MAPPED','logic':'UNKNOWN','field_groups':[]}
            entries[atom]=dep
        by_system[sid]={'market':r['market'],'lane':r['lane'],'definition':r['definition'],'atoms':entries,'static_holds':r['static_holds']}
    return by_system

def compare_live(reg,native_rows,candidates,gid,market,sides,source_time,at,evaluator,native,audit,*,pt_ref=None,**memo):
    """Run original frozen rules on candidate CFBD context only; no persisted
    capture or decision is changed. V231 used an eligible-core side population;
    its membership equality to the current canonical schedule is not proved.
    """
    impacted={'OPP_SOS_ADV_10P','TEAM_SOS_WEAK_450_MINUS','OPP_SCORING_MATCHUP_EDGE_5PLUS',
              'OPP_MULTI_MATCHUP_EDGE_3PLUS','TEAM_MATCHUP_EDGE_OVER_OPP_2PLUS'}
    subset={k:v for k,v in reg.get('r64_native_records',{}).items()
            if v['market']==market and impacted.intersection(v['atoms'])}
    if not subset:return
    home,away=map(dict,native_rows)
    reverse={('Opp_' if k.startswith('Team_') else 'Team_')+k.split('_',1)[1]:v for k,v in candidates.items()}
    changes=merge_fields(home,candidates)+merge_fields(away,reverse)
    result=audit.setdefault('r78_candidate_comparison',{})
    result.update(status='SHADOW_SOURCE_POPULATION_UNVERIFIED',authority=0)
    result.setdefault('by_system',{});result.setdefault('games',{})
    if not any(k.startswith('added:') for k in changes):return
    coverage={}
    events,counts=native.native_events(dict(reg,r64_native_records=subset),home,away,market,sides,source_time,at,evaluator,pt_ref=pt_ref,coverage=coverage,**memo)
    for sid,state in coverage.items():
        aggregate=result['by_system'].setdefault(sid,{})
        for key,num in state.items():aggregate[key]=aggregate.get(key,0)+num
    result['games'][str(gid)+'|'+market]={'canonical_candidate_inputs':candidates,
        'new_fields':dict(changes),'system_states':{sid:dict(v) for sid,v in coverage.items()},
        'nonpersisted_capture_count':len(events)}
