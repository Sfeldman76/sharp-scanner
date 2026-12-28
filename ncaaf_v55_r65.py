"""R65: exact board match -> single saved historical record -> existing safeguards.

Research facts and decisions share the canonical generation. No discovery,
history replay, outcome refresh, or synthetic approvals are performed live.
"""
import copy, math, os
from collections import Counter
from pathlib import Path
import ncaaf_v55_research_database as db

CACHE_PIN='6f17eed14af60d80120a7ac2b5c7e47a7f112e2113d431468e31440398ebe5c3'
FACT_NAMES=('rule_equivalence','pregame_feature_lineage','selection_control')

def enabled():
    return os.getenv('NCAAF_V55_R65_ENABLED')=='1' and os.getenv('NCAAF_V55_R63_CANONICAL')=='1' and os.getenv('NCAAF_V55_BET_AUTHORITY_MODE','OFF').upper()=='OFF'

def source_projection(doc,raw):
    """Once, research-side: preserve facts from original pinned R33 cache."""
    import ncaaf_v55_backend as b
    q=db.checked(raw,CACHE_PIN);scope=q['scope'];result=q['result']
    if (scope['history_sha256']!=doc['runtime_registry']['history_sha256'] or scope['registry_sha256']!=b.sha(doc['sources']['persistent_registry']['document']) or result['history_sha256']!=scope['history_sha256'] or result['status']!='R32_DIRECT_HISTORICAL_SYSTEMS_EVALUATED' or result['bet_authority']!=0):
        raise ValueError('R65_CACHE_SCOPE_DRIFT')
    items={}
    for key,r in result['systems'].items():
        base=doc['runtime_registry']['systems'].get(key,{})
        definition=r.get('definition_sha256');sample=r.get('historical_sample_sha256')
        if not definition or not sample or base.get('definition_sha256')!=definition or base.get('historical_sample_sha256')!=sample:continue
        ident=key+'|'+definition
        if ident not in doc['runtime_identities']:continue
        original=r.get('direct_source_facts') or {}
        items[ident]=dict(sample_sha256=sample,facts={f:original.get(f) is True for f in FACT_NAMES},
                 sources={f:v for f,v in (original.get('sources') or {}).items() if f in FACT_NAMES},
                 holds=r.get('holds',[]),source_sha256=CACHE_PIN)
    return dict(cache_sha256=CACHE_PIN,history_sha256=scope['history_sha256'],registry_sha256=doc['sources']['persistent_registry']['input_sha256'],items=items)

def _wlp(screen,n=None):
    if not isinstance(screen,dict):return None
    w,l=screen.get('wins'),screen.get('losses')
    if not all(isinstance(v,int) and not isinstance(v,bool) and v>=0 for v in (w,l)) or not w+l:return None
    if screen.get('decisive_n',w+l)!=w+l:return None
    n=w+l if n is None else n
    if not isinstance(n,int) or n<w+l:return None
    p=screen.get('posterior_prob')
    return dict(wins=w,losses=l,pushes=n-w-l,games=n,posterior=p,win_rate=w/(w+l),
                assumed_minus110_roi=(w*100/110-l)/n)

def attach(doc,projection):
    """Store the one-time projection; no price or approval is manufactured."""
    if (projection['cache_sha256']!=CACHE_PIN or projection['history_sha256']!=doc['runtime_registry']['history_sha256'] or projection['registry_sha256']!=doc['sources']['persistent_registry']['input_sha256']):
        raise ValueError('R65_PROJECTION_SCOPE_DRIFT')
    for ident,f in projection['items'].items():
        base=doc['runtime_registry']['systems'].get('|'.join(ident.split('|')[:3]),{})
        if ident not in doc['runtime_identities'] or base.get('definition_sha256')!=ident.split('|')[-1] or base.get('historical_sample_sha256')!=f['sample_sha256'] or f['source_sha256']!=CACHE_PIN:raise ValueError('R65_PROJECTION_ID_DRIFT')
    out=copy.deepcopy(doc)
    # Precompute named expert reference only, from 2013-2025 rows. The
    # archived definition link does not establish historical equivalence.
    experts={}
    for key,e in out['sources']['r55_archive']['document']['expert'].items():
        ident=key+'|'+str(e.get('definition') or '')
        if ident not in out['runtime_identities'] or e.get('conflicting_games'):continue
        rows=[r for r in e['rows'] if 2013<=r[0]<=2025]
        counts=Counter(r[4] for r in rows)
        if not rows or set(counts)-{'WIN','LOSS','PUSH'}:continue
        w,l,p=counts['WIN'],counts['LOSS'],counts['PUSH']
        experts[ident]=dict(basis='NAMED_EXPERT_ARCHIVE_REFERENCE_ONLY',games=w+l+p,wins=w,losses=l,pushes=p,
          assumed_minus110_roi=(w*100/110-l)/(w+l+p),source_sha256=out['sources']['r55_archive']['input_sha256'],
          holds=['HISTORICAL_LIVE_EQUIVALENCE_NOT_ESTABLISHED','EXACT_HISTORICAL_PRICE_SCOPE_NOT_ESTABLISHED'])
    out['r65_expert_references']=experts
    out['r65_source_facts']=projection
    out['r65_source_facts_sha256']=db.digest(db.canonical(projection))
    out['summary']['r65_exact_historical_components']=len(projection['items'])
    out['summary']['r65_complete_assessment_records']=sum('direct_history' in x for x in out['saved_decisions'].get('research_assessments',{}).values())
    out['summary']['r65_original_source_complete']=sum(all(x['facts'].values()) and not any('CONFLICT' in h or 'DEFECT' in h for h in x['holds']) for x in projection['items'].values())
    return db.validate(out)

def component_record(reg,ident):
    """Exact definition+sample only. Named and aggregate history is explicitly
    reference-only; never assign another rule's performance to this rule."""
    key='|'.join(ident.split('|')[:3]);f,sid,m,d=ident.split('|')
    base=reg.get('systems',{}).get(key,{})
    facts=reg.get('r65_source_facts',{}).get('items',{}).get(ident,{})
    native=reg.get('r64_native_records',{}).get(sid,{})
    if native.get('definition_sha256')==d and native.get('full_history'):
        h=native['full_history'];return dict(basis='NATIVE_ORIGINAL_AGGREGATE_REFERENCE',games=h['decisions'],wins=h['wins'],losses=h['losses'],pushes=None,posterior=h['posterior_prob'],assumed_minus110_roi=h['roi_at_assumed_minus110'],source_sha256=native['source_sha256'],holds=[native['price_scope_hold']])
    if base.get('definition_sha256')==d and base.get('historical_sample_sha256'):
        historical=_wlp(base.get('historical_screen'),base.get('sample_games'))
        if historical:
            return dict(basis='EXACT_DEFINITION_FULL_HISTORY_REFERENCE',**historical,sample_sha256=base['historical_sample_sha256'],source_sha256=facts.get('source_sha256'),
                        facts=facts.get('facts',{}),holds=facts.get('holds',[]) or base.get('production_holds',[]))
    # The saved R55 archive's expert entries are exact named reference
    # connections, not historical rule-equivalence or executable price proof.
    expert=reg.get('r65_expert_references',{}).get(ident)
    if expert:return dict(expert)
    return dict(basis='NO_EXACT_HISTORICAL_SAMPLE',holds=['NO_EXACT_HISTORICAL_SAMPLE'])

def scope_record(reg,identities,key,market,side,line):
    row=reg.get('r63_saved_assessments',{}).get(key)
    if not isinstance(row,dict):return None
    if row.get('components') is None:
        # Old failed-screen rows have an exact key but no saved W-L/price metrics.
        if row.get('status')=='NOT_QUALIFIED_PERFORMANCE':
            return dict(basis='EXACT_SCOPE_SCREEN_FAILED',games=row.get('games'),action='NONE',status=row['status'])
        return None
    if (row.get('components')!=list(identities) or row.get('market')!=market or row.get('side')!=side or row.get('line')!=line):return None
    return dict(row)

def direct_record(reg,ids,key,market,side,line):
    """Use the complete research assessment itself, not separate approval
    lookup. If old data lacks needed facts it remains held. No live discovery."""
    row=scope_record(reg,ids,key,market,side,line)
    if not row or row.get('evidence')!='READY':return None
    proof=row.get('direct_history')
    if not isinstance(proof,dict) or proof.get('source_and_reference_verified') is not True:return None
    d=proof.get('record')
    if not isinstance(d,dict):return None
    if (d.get('components')!=list(ids) or d.get('market')!=market or d.get('side')!=side or d.get('line')!=line or d.get('action')!=row.get('action') or d.get('target_metrics')!=row.get('target_metrics') or d.get('original_metrics')!=row.get('original_metrics') or d.get('target_screen',{}).get('posterior_prob')!=row.get('posterior')):
        return None
    selection=d.get('research_selection') or {}
    single_play=len(ids)==1 and d['action']=='PLAY'
    if single_play:
        if selection.get('method')!='REUSE_ORIGINAL_FROZEN_SYSTEM_SELECTION':return None
    elif (selection.get('method')!='WEIGHTED_BY_RULE_SIDE_ACTION' or selection.get('alpha')!=.05 or not isinstance(row.get('adjusted_p'),(int,float)) or not 0<=row['adjusted_p']<=.05 or selection.get('adjusted_p')!=row['adjusted_p']):return None
    # These receipts did not require a separate certificate. The same existing
    # price/grade/sample/safeguard code checks this complete record below.
    return d

def compare(result,ids,k,reg,*,pair=None,at=None):
    """Attach exact saved history and price comparison to the existing outcome.
    Research-only metrics never change approved decisions or conflict logic."""
    import ncaaf_v55_backend as b
    ids=tuple(sorted(ids));g,m,side,book,line,odds,qt=k[0]
    if reg.get('r58_joint_load_status')!='LOADED' or any(i not in reg.get('r63_runtime_identities',{}) for i in ids):return result
    history=component_record(reg,ids[0]) if len(ids)==1 else dict(basis='EXACT_COMBINATION_REQUIRED')
    out=dict(result,r65_history=history)
    if m not in ('spreads','totals') or line is None:return out
    key=b._r58_joint_key(ids,m,side,line)
    row=scope_record(reg,ids,key,m,side,line)
    if not row:return out
    scope=dict(basis='EXACT_SAVED_PRICE_SCOPE',status=row.get('status'),action=row.get('action'),games=row.get('games'),authority=0)
    if row.get('target_metrics'):
        metrics=row['target_metrics']; orig=row.get('original_metrics') or {}
        scope.update(games=metrics.get('n'),wins=metrics.get('wins'),losses=metrics.get('losses'),pushes=metrics.get('pushes'),posterior=row.get('posterior'),adjusted_p=row.get('adjusted_p'),source_state=row.get('evidence'))
        if row.get('action')=='PLAY' and pair and at:
            old=b.clock(pair.get('oldest_pair_quote_observed_at_utc'));kick=k[1]
            if old and old<=qt<=at<kick and at-old<=b.timedelta(minutes=b._v55_direct_quote_minutes()) and b.profit(odds) is not None:
                a=b._r58_current_return(orig,odds);c=b._r58_current_return(metrics,odds)
                if a and c:
                    scope.update(research_ev=c[0],research_lower_ev=c[1],numerical_price_pass=min(a[0],c[0])>=max(.02,b.V55_R4_MIN_EV) and min(a[1],c[1])>0)
    exact_facts=reg.get('r65_source_facts',{}).get('items',{})
    scope['missing_source_facts']=sorted({f for i in ids for f in FACT_NAMES if exact_facts.get(i,{}).get('facts',{}).get(f) is not True})
    out['r65_scope']=scope
    return out

def direct_assess(base,ids,k,pair,reg,at,captures):
    """Retain the current legacy approved path; fallback only on complete
    original research facts, with same live input and current quote guards."""
    import ncaaf_v55_backend as b
    ids=tuple(sorted(ids));g,m,side,book,line,odds,qt=k[0]
    # Do not bypass any live safety hold, forecast-only policy, unknown ID or
    # invalid previously saved decision. Only the absent approval lookup.
    if (m in ('spreads','totals') and line is not None and base.get('decision')=='PASS' and base.get('research_disposition') in ('RECOGNIZED_NO_PASSING_DECISION','HOLD_COMPONENT_VALIDATION','HOLD_REFERENCE','NOT_QUALIFIED_PERFORMANCE','NOT_QUALIFIED_RESEARCH_SELECTION','INSUFFICIENT_HISTORY') and len(captures)==len(ids) and all(captures)):
        key=b._r58_joint_key(ids,m,side,line)
        if key not in reg.get('r58_joint_records',{}):
            d=direct_record(reg,ids,key,m,side,line)
            if d:
                try:
                    candidate=b._r56_joint_assess(ids,k,pair,{**reg,'r58_joint_records':{key:d}},{},{},at)
                    candidate['component_captures']=list(captures)
                    base=candidate
                except (KeyError,TypeError,ValueError,ArithmeticError):pass
    return compare(base,ids,k,reg,pair=pair,at=at)

def short_reason(result):
    scope=result.get('r65_scope') or {};h=result.get('r65_history') or {}
    if scope.get('wins') is not None:
        label=f"Saved matching line: {scope['wins']}–{scope['losses']}–{scope['pushes']} ({scope['action']})"
        if scope.get('research_ev') is not None:label+=f"; projected EV {scope['research_ev']:.1%} (research only)"
        if scope.get('source_state')=='SOURCE_HOLD' and scope.get('missing_source_facts'):label+='; missing '+', '.join(scope['missing_source_facts'])
        return label
    if h.get('wins') is not None:return f"Historical reference: {h['wins']}–{h['losses']}; {h['basis']}"
    return 'No exact historical performance record for this definition.'
