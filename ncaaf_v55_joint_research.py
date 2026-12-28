"""Explicit historical research command; never imported by live scoring.

Input: pinned existing registry and historical-only R33 compiled cache.
Output: immutable frozen research lookup; no current games or current odds.
"""
import argparse, gzip, hashlib, json, math, os
from collections import Counter, defaultdict
from itertools import combinations
from functools import lru_cache
from pathlib import Path
from datetime import datetime, timezone
import ncaaf_v55_backend as b

SCHEMA='R58B_FROZEN_JOINT_REGISTRY_V1'
# Research-only policy sensitivity; not a new operator-authorized FDR tolerance.
FDR_LIMIT=.05
ARCHIVE_PIN='d36306ec1ecfe7558ff3735a87f8710fffcc07ed2ad8ab064e2162834aa03280'

def restore_research_inputs(reg,systems,archive):
    # Never mutate the live registry or historical cache. Use the original
    # pinned historical occurrence report as the research sample source.
    if archive.get('history_sha256')!=reg.get('history_sha256') or archive.get('uses_2026_outcomes') is not False or archive.get('bet_authority')!=0:raise ValueError('ARCHIVE_SCOPE_DRIFT')
    records={}; inventory=defaultdict(Counter);scores=b._r48_scores()
    for key,rec in sorted(archive['records'].items()):
        f,s,m=key.split('|');r=reg['systems'].get(key,{});v=systems.get(key,{})
        if (tuple(rec.get(k) for k in ('family','system_id','market'))!=(f,s,m) or rec.get('history_sha256')!=reg['history_sha256']
                or rec.get('grade_integrity_verified') is not True or rec.get('uses_2026_outcomes') is not False or rec.get('grade_integrity_holds')
                or rec.get('record_sha256')!=b.sha({k:v for k,v in rec.items() if k!='record_sha256'})):raise ValueError('ARCHIVE_RECORD_DRIFT:'+key)
        rows=rec['historical_occurrences'];h={(y,g):(sd,l,o) for y,g,sd,l,o in rows};pin=b.sha(b._v55_r4_occurrence_rows(h))
        if len(h)!=len(rows) or pin!=rec.get('historical_occurrence_sha256') or pin!=r.get('historical_sample_sha256'):raise ValueError('ARCHIVE_SAMPLE_DRIFT:'+key)
        c=inventory[f];c['archived_systems']+=1;c['occurrence_rows']+=len(h)
        if m not in ('spreads','totals'):
            c['moneyline_inventory_only']+=1;continue
        for g,(sd,l,o) in h.items():
            if g not in scores or l is None or b._r48_grade(m,sd,l,*scores[g])!=o:raise ValueError('ARCHIVE_CANONICAL_GRADE_DRIFT:'+key)
        refs,_=b._r49_refs(rec,m,{})
        definition=r.get('definition_sha256')
        # A historical name is an inventory identity only. It cannot be live bound.
        bound=bool(definition and v.get('definition_sha256')==definition and v.get('historical_sample_sha256')==pin)
        ident='|'.join((key,definition if bound else 'ARCHIVE_ONLY_'+b.sha((key,pin))))
        facts=v.get('direct_source_facts') or {}
        source_ok=bound and all(facts.get(n) is True for n in ('rule_equivalence','pregame_feature_lineage','selection_control')) and not any('CONFLICT' in str(x) or 'DEFECT' in str(x) for x in v.get('holds',[]))
        c['spread_total_samples']+=1;c['verified_grade_rows']+=len(h);c['accepted_reference_rows']+=sum(refs.get(g)==val for g,val in h.items())
        c['live_definition_bound']+=int(bound);c['source_validated']+=int(source_ok)
        c['rule_and_pregame_verified']+=int(bound and facts.get('rule_equivalence') is True and facts.get('pregame_feature_lineage') is True)
        c['original_selection_verified']+=int(bound and facts.get('selection_control') is True)
        c['restored_missing_pack']+=int(bound and not v.get('r48_sample'))
        records[ident]=(pin,{g:(*vv,refs.get(g)==vv) for g,vv in h.items()},bound,source_ok)
    for key in reg['systems']:
        if key not in archive['records']:inventory[key.split('|')[0]]['missing_archive_record']+=1
    for f in b.BRAINS:inventory[f]
    return records,{f:dict(c) for f,c in sorted(inventory.items())}


def compile_registry(reg,systems,*,base_pin,source_ref,validated_at=None,research_records=None,inventory=None):
    from scipy.stats import binomtest
    at=validated_at or datetime.now(timezone.utc)
    if not reg.get('history_sha256') or len(base_pin)!=64 or not source_ref:raise ValueError('PINNED_INPUT_REQUIRED')
    # Fixed historical hypothesis universe; not selected by the current slate.
    grids={'spreads':[n/2 for n in range(-200,201)],'totals':[n/2 for n in range(1,201)]}
    bymarket=defaultdict(list); samples={};holds=Counter()
    if research_records is None:raise ValueError('ORIGINAL_RESEARCH_ARCHIVE_REQUIRED')
    for ident,(pin,rows,bound,source_ok) in sorted(research_records.items()):
        f,s,m,d=ident.split('|');bymarket[m].append(ident)
        samples[ident]=(pin,rows,bound,source_ok)
        if not bound:holds['COMPONENT_DEFINITION_UNBOUND']+=1
        elif not source_ok:holds['COMPONENT_ORIGINAL_VALIDATION_MISSING']+=1
    pairs=[(m,ids) for m,items in bymarket.items() for ids in combinations(sorted(items),2)
           if ids[0].split('|')[0]!=ids[1].split('|')[0] and not all(i.split('|')[0] in b.V55_FORECAST_ONLY_BRAINS for i in ids)]
    singles=[(m,(i,)) for m,items in bymarket.items() for i in items if i.split('|')[0] not in b.V55_FORECAST_ONLY_BRAINS]
    # All positive/negative pair tests and standalone tests are
    # included in the fixed historical search family, before outcomes.
    theoretical_trials=sum(4*len(grids[m]) for m,ids in pairs)+sum(4*len(grids[m]) for m,ids in singles)
    trials=0;pending=[];family_sizes=Counter(); assessments={}
    qualified={};coverage={};counts=Counter();scores=b._r48_scores();top=[]
    @lru_cache(maxsize=None)
    def targets(m,line):
        return tuple(t for t in grids[m] if (band:=b._r48_band(m,t)) and band[0]<=line<=band[1])

    for m,ids in pairs+singles:
        index=dict(components=list(ids),market=m,default='INSUFFICIENT_HISTORY',dispositions={})
        bound=all(samples[i][2] for i in ids);source_ok=all(samples[i][3] for i in ids)
        if bound:coverage[b._r58_joint_pair_key(ids,m)]=index
        if not source_ok:index['default']='HOLD_COMPONENT_VALIDATION'
        if any(i not in samples for i in ids):
            index['default']='HOLD_COMPONENT_VALIDATION';counts['PAIR_COMPONENT_UNVERIFIED']+=1;continue
        pa,a,_,_=samples[ids[0]];pc,c,_,_=samples[ids[-1]]
        common=defaultdict(dict)
        for g in a.keys()&c.keys():
            sd,l,grade,ref=a[g];sd2,l2,grade2,ref2=c[g]
            if sd!=sd2 or l is None or l!=l2 or grade!=grade2:continue
            if not 2013<=g[0]<=2025 or g[0]>=at.year or g not in scores or b._r48_grade(m,sd,l,*scores[g])!=grade:
                raise ValueError('CANONICAL_GRADE_DRIFT')
            common[sd][g]=(sd,l,grade,ref is True and ref2 is True)
        for side in (('HOME','AWAY') if m=='spreads' else ('OVER','UNDER')):
            buckets=defaultdict(dict)
            for g,v in common[side].items():
                for line in targets(m,v[1]):buckets[line][g]=v
            for line,rows in sorted(buckets.items()):
                band=b._r48_band(m,line)
                if len(rows)<b.V55_HISTORY_MIN_DECISIONS:continue
                counts['HISTORICAL_RANGE_EVALUATED']+=1
                # Count every historically testable hypothesis with the fixed raw
                # sample floor (including unverifiable and failing outcomes).
                # Raw membership, not wins/losses/pushes, fixes the family.
                trials+=2
                for action in ('PLAY','STAY_AWAY'):family_sizes[(ids,m,side,action)]+=1
                key=b._r58_joint_key(ids,m,side,line)
                reference_ok=all(v[3] for v in rows.values())
                original={g:v[:3] for g,v in rows.items()};target={g:(side,line,b._r48_grade(m,side,line,*scores[g])) for g in rows}
                # A negative directional strategy is explicitly researched.
                # A failed positive screen alone is never a stay-away signal.
                def invert(h):return {g:(v[0],v[1],{'WIN':'LOSS','LOSS':'WIN','PUSH':'PUSH'}[v[2]]) for g,v in h.items()}
                chosen=None;screened=False
                for action in ('PLAY','STAY_AWAY'):
                    x,y=(original,target) if action=='PLAY' else (invert(original),invert(target))
                    _,a1=b._v55_r4_history_screen(x);_,c1=b._v55_r4_history_screen(y)
                    if not a1.get('pass') or not c1.get('pass'):continue
                    screened=True;counts['HISTORICAL_SCREEN_PASS']+=1
                    counts['SCREEN_PASS_'+action]+=1
                    counts['SCREEN_PASS_'+('BOUND' if bound else 'ARCHIVE_ONLY')]+=1
                    if not source_ok:counts['SCREEN_PASS_SOURCE_HOLD']+=1
                    def p(h):
                        w=sum(v[2]=='WIN' for v in h.values());l=sum(v[2]=='LOSS' for v in h.values())
                        return binomtest(w,w+l,.5,alternative='greater').pvalue
                    raw_p=max(p(x),p(y))
                    chosen=(action,a1,c1,raw_p);break
                if chosen is None:
                    index['dispositions'][key]='NOT_QUALIFIED_PERFORMANCE'
                    if bound:assessments[key]=dict(action='NONE',status='NOT_QUALIFIED_PERFORMANCE',games=len(rows))
                    continue
                action,a1,c1,raw_p=chosen
                am=b._v55_r4_current_ev(original,100);cm=b._v55_r4_current_ev(target,100)
                if not am or not cm:continue
                evidence='SOURCE_HOLD' if not source_ok else 'REFERENCE_HOLD' if not reference_ok else 'READY'
                digest=b.sha(('R57_JOINT_RANGE_V1',ids,b._R48_DIGEST,band,line,b._v55_r4_occurrence_rows(original)))
                n=len(rows)
                candidate=dict(status='VALIDATED',action=action,selection_control_verified=True,components=list(ids),component_samples=[pa,pc] if len(ids)==2 else [pa],market=m,side=side,line=line,history_sha256=reg['history_sha256'],validated_at_utc=at.isoformat(),source_ref=source_ref,bet_authority=0,holds=[],history_games=n,verified=n,sample_sha256=digest,original_screen=a1,target_screen=c1,original_metrics=am,target_metrics=cm,band=dict(low=band[0],high=band[1],games=n,verified=n,exact_games=sum(v[1]==line for v in rows.values()),changed=sum(original[g][2]!=target[g][2] for g in rows),full_rule_games=n,sample_sha256=digest))
                pending.append((key,index,candidate,raw_p,evidence))
    # Weighted Benjamini-Yekutieli: each fixed rule/side/action family
    # receives equal total weight; price variants share its weight.
    # All outcomes and source statuses count in the universe; screened-out
    # hypotheses conservatively get p=1 (can never be published).
    # BY allows arbitrary dependence across overlapping historical games.
    h=sum(1/i for i in range(1,trials+1))
    def weighted_p(item):
        _,_,c,p,_=item
        f=(tuple(c['components']),c['market'],c['side'],c['action'])
        return p*len(family_sizes)*family_sizes[f]/trials
    # Include omitted hypotheses as p=1 (after weighting they may be <1;
    # include them in ordering so the adjustment is exactly reproducible).
    ranked=[(weighted_p(item),i) for i,item in enumerate(pending)]
    seen=Counter((tuple(c['components']),c['market'],c['side'],c['action']) for _,_,c,_,_ in pending)
    for f,n in family_sizes.items():
        ranked.extend((len(family_sizes)*n/trials,None) for _ in range(n-seen[f]))
    ranked.sort(key=lambda x:x[0]);adjusted={};running=1.
    for rank in range(len(ranked),0,-1):
        p,i=ranked[rank-1];running=min(running,p*trials*h/rank)
        if i is not None:adjusted[i]=running
    assert len(ranked)==trials
    for i,(key,index,candidate,raw_p,evidence) in enumerate(pending):
        adj=adjusted[i]
        cm=candidate['target_metrics'];action=candidate['action']
        row=dict(components=candidate['components'],market=candidate['market'],side=candidate['side'],line=candidate['line'],action=action,wins=cm['wins'],losses=cm['losses'],pushes=cm['pushes'],raw_p=raw_p,adjusted_p=adj,evidence=evidence,posterior=candidate['target_screen']['posterior_prob'],original_metrics=candidate['original_metrics'],target_metrics=cm)
        top.append(row)
        if adj<=.20:counts['EXPLORATORY_FDR20_'+action]+=1
        is_single=len(candidate['components'])==1 and action=='PLAY'
        if adj<=FDR_LIMIT:counts['SELECTION_SENSITIVITY_PASS_'+action]+=1
        if evidence!='READY':
            # A saved individual rule that already passed original research
            # selection does not need a second global discovery test. Its
            # predetermined price range must still pass performance and EV.
            index['dispositions'][key]='HOLD_COMPONENT_VALIDATION' if evidence=='SOURCE_HOLD' else 'HOLD_REFERENCE'
            if adj<=FDR_LIMIT:counts['ADJUSTED_PASS_'+evidence]+=1
            counts['SOURCE_OR_REFERENCE_HOLD']+=1
        elif not is_single and adj>FDR_LIMIT:
            index['dispositions'][key]='NOT_QUALIFIED_RESEARCH_SELECTION';counts['RESEARCH_SELECTION_HOLD']+=1
        else:
            candidate['research_selection']=dict(method='REUSE_ORIGINAL_FROZEN_SYSTEM_SELECTION' if is_single else 'WEIGHTED_BY_RULE_SIDE_ACTION',adjusted_p=adj,family_trials=trials,rule_families=len(family_sizes),alpha=None if is_single else FDR_LIMIT)
            qualified[key]=candidate
        if b._r58_joint_pair_key(candidate['components'],candidate['market']) in coverage:
            assessments[key]={**row,'status':'QUALIFIED' if key in qualified else index['dispositions'][key]}
            # Preserve the complete, source-validated research record WITH
            # its own assessment. Live does not need another approval lookup.
            if key in qualified:
                assessments[key]['direct_history']={'source_and_reference_verified':True,'record':candidate}

    return dict(schema=SCHEMA,history_sha256=reg['history_sha256'],base_registry_sha256=base_pin,score_sha256=b._R48_DIGEST,bet_authority=0,validated_at_utc=at.isoformat(),qualified=qualified,coverage=coverage,research_inventory=inventory,descriptive_top_100=sorted(top,key=lambda x:x['raw_p'])[:100], research_assessments=assessments,summary=dict(pairs=len(pairs),standalone_rules=len(singles),rule_side_action_families=len(family_sizes),selection_method='WEIGHTED_BY_RULE_SIDE_ACTION',research_fdr_limit=FDR_LIMIT,stay_away=sum(x['action']=='STAY_AWAY' for x in qualified.values()),positive=sum(x['action']=='PLAY' for x in qualified.values()),fixed_family_trials=trials,theoretical_empty_inclusive_trials=theoretical_trials,research_sample_components=len(samples),bound_components=sum(x[2] for x in samples.values()),bound_source_validated_components=sum(x[3] for x in samples.values()),component_holds=dict(holds),research_counts=dict(counts),qualified=len(qualified)))

def read_pinned(path,pin):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=pin:raise ValueError('INPUT_HASH_DRIFT')
    return json.loads(gzip.decompress(raw))

def main():
    p=argparse.ArgumentParser();p.add_argument('--registry',required=True);p.add_argument('--registry-sha256',required=True);p.add_argument('--historical-cache',required=True);p.add_argument('--cache-sha256',required=True);p.add_argument('--out',required=True);p.add_argument('--original-archive',required=True)
    p.add_argument('--publish-canonical',action='store_true')
    args=p.parse_args()
    rawreg=read_pinned(args.registry,args.registry_sha256)
    env=read_pinned(args.historical_cache,args.cache_sha256)
    if env.get('scope',{}).get('history_sha256')!=rawreg.get('history_sha256') or env.get('scope',{}).get('registry_sha256')!=b.sha(rawreg):raise ValueError('CACHE_SCOPE_DRIFT')
    q=env.get('result',{})
    if q.get('status')!='R32_DIRECT_HISTORICAL_SYSTEMS_EVALUATED' or q.get('history_sha256')!=rawreg.get('history_sha256') or q.get('bet_authority')!=0:raise ValueError('CACHE_NOT_HISTORICAL')
    # R53 deterministic definition recovery already used by the compiled cache.
    # Use the established historical compiler flags for deterministic definition recovery.
    for n in (29,30,31,32,33,38,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55):
        os.environ['NCAAF_V55_R%d_ENABLED'%n]='1'
    os.environ.update(NCAAF_V55_R281_DECISION_TEST='1',NCAAF_V55_CUTOVER_MODE='RESEARCH_BOARD',NCAAF_V55_BET_AUTHORITY_MODE='OFF',NCAAF_V55_SAVED_HISTORY_REBUILD_R2='0')
    reg=b._r53_registry_view(rawreg)
    b._v55_r32_current_validity(reg,q)
    records,inventory=restore_research_inputs(reg,q['systems'],read_pinned(args.original_archive,ARCHIVE_PIN))
    doc=compile_registry(reg,q['systems'],base_pin=args.registry_sha256,source_ref='cache:'+args.cache_sha256+';archive:'+ARCHIVE_PIN,research_records=records,inventory=inventory)
    raw=gzip.compress(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    out=Path(args.out)
    with out.open('xb') as f:f.write(raw)
    if args.publish_canonical:
        from google.cloud import storage
        import ncaaf_v55_r64 as r64
        print(json.dumps(r64.update_current(storage.Client(),'sharp-models',lambda d:r64.attach_price_decisions(d,doc,hashlib.sha256(raw).hexdigest())),sort_keys=True))
    print(json.dumps({'summary':doc['summary'],'sha256':hashlib.sha256(raw).hexdigest(),'file':str(out)},sort_keys=True))
if __name__=='__main__':main()
