"""R66: recovered references inside the existing immutable research database.

A descriptive historical result is not a validated PLAY/STAY_AWAY. Actual
decision authority remains exclusively with the existing R65 complete saved
assessment / R58 approved record. Live never reads historical games.
"""
import os, math, copy
from collections import Counter
import ncaaf_v55_research_database as db

PARENT='6d625cf9777a3edb9813e05b532632935d3cdcea1f2a9d834a76048589895d3f'
SCHEMA='R66_RECOVERED_REFERENCE_V1'
FULL=('EXACT_SAVED_SAMPLE_REPRODUCED','NATIVE_COMPLETE_ORIGINAL_SEASON_WL')

def enabled():
    return all(os.getenv('NCAAF_V55_'+x)=='1' for x in ('R63_CANONICAL','R64_ENABLED','R65_ENABLED','R66_ENABLED')) and os.getenv('NCAAF_V55_BET_AUTHORITY_MODE','OFF').upper()=='OFF'

def unified_enabled():
    return enabled() and os.getenv("NCAAF_V55_R68_ENABLED")=="1"

def key(ident,market,side,line):
    return db.digest(db.canonical(('R58B_FROZEN_JOINT_V1',(ident,),market,side,float(line))))

def _pin(x):return isinstance(x,str) and len(x)==64 and all(c in '0123456789abcdef' for c in x)

def _metrics(x,n):
    if x is None:return
    if not isinstance(x,dict) or x.get('n')!=n or any(type(x.get(k)) is not int or x[k]<0 for k in ('wins','losses','pushes')) or sum(x[k] for k in ('wins','losses','pushes'))!=n:
        raise ValueError('R66_SCOPE_METRICS')
    v=[x.get(k) for k in ('win_probability','lose_probability','push_probability','conditional_win_lower_80')]
    if not all(isinstance(a,(float,int)) and math.isfinite(a) and 0<=a<=1 for a in v) or abs(sum(v[:3])-1)>1e-8:raise ValueError('R66_PROBABILITY_DRIFT')

def validate(doc,p):
    # In the same hash-pinned generation, all current identities must be
    # present and exact historical samples remain bound to their saved pins.
    if p.get('schema')!=SCHEMA or p.get('parent_database_sha256')!=PARENT or p.get('cutoff_season')!=2025 or p.get('authority')!=0 or not _pin(p.get('score_sha256')) or not p.get('source_sha256') or not all(_pin(x) for x in p['source_sha256'].values()):
        raise ValueError('R66_REFERENCE_SCHEMA')
    records=p['records'];scopes=p['scopes']
    if set(records)!=set(doc['runtime_identities']):raise ValueError('R66_REFERENCE_INVENTORY')
    prior=doc.get('r65_source_facts',{}).get('items',{})
    counts=Counter();passed=Counter()
    for ident,r in records.items():
        brain,sid,m,d=ident.split('|')
        if r.get('identity')!=ident or r.get('authority')!=0 or r.get('research_disposition')!='REFERENCE_ONLY' or not r.get('holds') or r.get('actual_price_roi') is not None:
            raise ValueError('R66_REFERENCE_AUTHORITY_DRIFT')
        if any(r.get('source_facts',{}).get(f) is not (prior.get(ident,{}).get('facts',{}).get(f) is True) for f in ('rule_equivalence','pregame_feature_lineage','selection_control')):raise ValueError('R66_SOURCE_FACT_DRIFT')
        if r['basis'] in FULL:
            if not _pin(r.get('reference_sample_sha256')) or r['reference_rows']!=r['regraded_rows'] or r['unregraded_rows']!=0 or sum(r[x] for x in ('wins','losses','pushes'))!=r['reference_rows']:raise ValueError('R66_COMPLETE_SAMPLE_DRIFT')
            if r['basis']==FULL[0]:
                old=doc['runtime_registry']['systems'].get(ident.rsplit('|',1)[0],{})
                if old.get('definition_sha256')!=d or old.get('historical_sample_sha256')!=r['reference_sample_sha256']:raise ValueError('R66_R44_SAMPLE_DRIFT')
            elif sid not in doc.get('r64_native_records',{}) or doc['r64_native_records'][sid]['definition_sha256']!=d:raise ValueError('R66_NATIVE_SAMPLE_DRIFT')
        expected=doc.get('r64_native_records',{}).get(sid,{}).get('research_disposition')=='ORIGINAL_RESEARCH_PLAY'
        if r.get('original_selection_play') is not expected:raise ValueError('R66_ORIGINAL_SELECTION_DRIFT')
    for k,s in scopes.items():
        ident=s['identity'];r=records.get(ident);m=s['market'];sd=s['side'];line=s['line'];n=s['history_games']
        if not r or r['basis'] not in FULL or ident.split('|')[2]!=m or m not in ('spreads','totals') or sd not in (('HOME','AWAY') if m=='spreads' else ('OVER','UNDER')) or not isinstance(line,(int,float)) or not math.isfinite(line) or line*2!=round(line*2) or not (-100<=line<=100 if m=='spreads' else .5<=line<=100) or k!=key(ident,m,sd,line) or s['sample_sha256']!=r['reference_sample_sha256'] or not _pin(s.get('scope_sample_sha256')) or type(n) is not int or not 0<n<=r['reference_rows'] or s['authority']!=0 or s['status'] not in ('NUMERICAL_PASS_REFERENCE_ONLY','NUMERICAL_SCREEN_NOT_PASSED'):
            raise ValueError('R66_SCOPE_DRIFT')
        for v in (s['original_metrics'],s['target_metrics']):_metrics(v,n)
        if (s['status']=='NUMERICAL_PASS_REFERENCE_ONLY') is not s['assumed_minus110_pass']:raise ValueError('R66_SCREEN_STATUS_DRIFT')
        if s['assumed_minus110_pass'] and not (s['original_screen_pass'] and s['target_screen_pass'] and s['original_metrics'] and s['target_metrics']):raise ValueError('R66_SCREEN_METRIC_DRIFT')
        counts[ident]+=1;passed[ident]+=int(s['assumed_minus110_pass'])
    if any((counts[i],passed[i])!=(r['scope_count'],r['scope_minus110_pass_count']) for i,r in records.items()):raise ValueError('R66_SCOPE_COUNT_DRIFT')
    return p

def attach(doc,p):
    out=copy.deepcopy(doc)
    validate(out,p)
    out['r66_recovered']=p;out['r66_recovered_sha256']=db.digest(db.canonical(p))
    r=p['records'];s=p['scopes']
    out['summary'].update(r66_systems=len(r),r66_complete_references=sum(x['basis'] in FULL for x in r.values()),r66_named_expert_references=sum(x['basis']=='NAMED_REFERENCE_ONLY_REPRODUCED' for x in r.values()),r66_scopes=len(s),r66_numerical_scopes=sum(x['assumed_minus110_pass'] for x in s.values()),r66_numerical_systems=sum(x['scope_minus110_pass_count']>0 for x in r.values()),r66_new_approved_records=0)
    return db.validate(out)

def native_catalog_enabled(reg):
    return enabled() and reg.get('r66_reference_load_status')=='LOADED'

def _compare_existing(result,ids,k,pair,reg,at,captures):
    """Compare one recovered reference at this exact current scope. Never
    manufacture a decision from original W/L, assumed odds or marginal data."""
    import ncaaf_v55_backend as b
    ids=tuple(sorted(ids));g,m,side,book,line,odds,qt=k[0];kick=k[1]
    if reg.get('r58_joint_load_status')!='LOADED':return result
    if len(ids)!=1 or any(i not in reg.get('r63_runtime_identities',{}) for i in ids):
        # Cross-brain records continue to require the exact saved joint
        # assessment. Never infer independent votes from these single scopes.
        return result
    if reg.get('r66_reference_load_status')!='LOADED':return dict(result,r66_reference_status='REFERENCE_GENERATION_UNAVAILABLE')
    r=reg['r66_records'].get(ids[0])
    if not r:return result
    out=dict(result,r66_history={x:r.get(x) for x in ('basis','reference_rows','regraded_rows','wins','losses','pushes','original_decisive_wins','original_decisive_losses','assumed_minus110_roi','actual_price_roi','reference_sample_kind','original_selection_play','holds')})
    if m not in ('spreads','totals') or line is None or not b._r48_band(m,line):return out
    s=reg['r66_scopes'].get(key(ids[0],m,side,line))
    if not s:return dict(out,r66_reference_status='NO_RECOVERED_EXACT_SCOPE')
    if s['identity']!=ids[0] or s['sample_sha256']!=r['reference_sample_sha256'] or s['market']!=m or s['side']!=side or s['line']!=line:return out
    c=s.get('target_metrics') or {};a=s.get('original_metrics') or {}
    summary=dict(status=s['status'],games=s['history_games'],wins=c.get('wins'),losses=c.get('losses'),pushes=c.get('pushes'),posterior=s.get('target_posterior'),assumed_minus110_pass=s['assumed_minus110_pass'],research_disposition='REFERENCE_ONLY',holds=list(r['holds']),authority=0)
    old=b.clock(pair.get('oldest_pair_quote_observed_at_utc'))
    if len(captures)==1 and captures[0] and old and old<=qt<=at<kick and at-old<=b.timedelta(minutes=b._v55_direct_quote_minutes()) and b.profit(odds) is not None and a and c:
        av=b._r58_current_return(a,odds);cv=b._r58_current_return(c,odds)
        if av and cv:
            num=bool(s['original_screen_pass'] and s['target_screen_pass'] and min(av[0],cv[0])>=max(.02,b.V55_R4_MIN_EV) and min(av[1],cv[1])>0)
            summary.update(research_ev=cv[0],research_lower_ev=cv[1],numerical_price_pass=num)
    out['r66_scope']=summary
    if not unified_enabled() or out.get('decision')!='PASS':
        return out
    # A completed saved decision (including a negative or a price hold)
    # takes precedence over a descriptive recovered scope.
    if key(ids[0],m,side,line) in reg.get('r58_joint_records',{}) or (reg.get('r63_saved_assessments',{}).get(key(ids[0],m,side,line)) or {}).get('direct_history'):
        return out
    if out.get('research_disposition') in ('LIVE_PRICE_HOLD','LIVE_INPUT_HOLD','LOOKUP_UNAVAILABLE','RECOGNIZED_PRICE_SCOPE_UNAVAILABLE'):
        return out
    if (reg.get('r63_saved_assessments',{}).get(key(ids[0],m,side,line)) or {}).get('action')=='STAY_AWAY':
        return dict(out,holds=['SAVED_NEGATIVE_REFERENCE_NOT_AUTHORIZED'])
    facts=r.get('source_facts',{})
    blockers=[]
    if not all(facts.get(f) is True for f in ('rule_equivalence','pregame_feature_lineage')):
        blockers.extend('MISSING_'+f.upper() for f in ('rule_equivalence','pregame_feature_lineage') if facts.get(f) is not True)
    original=reg.get('r65_source_facts',{}).get('items',{}).get(ids[0],{})
    if any('CONFLICT' in str(h) or 'DEFECT' in str(h) for h in original.get('holds',[])):
        blockers.append('ORIGINAL_SOURCE_CONFLICT_OR_DEFECT')
    if r['basis'] not in FULL or s['history_games']<b.V55_HISTORY_MIN_DECISIONS:
        blockers.append('HISTORICAL_SAMPLE_INSUFFICIENT')
    if not (s['original_screen_pass'] and s['target_screen_pass'] and min(s.get('original_posterior') or 0,s.get('target_posterior') or 0)>=.8):
        blockers.append('SAVED_PERFORMANCE_NOT_PASSED')
    if not summary.get('numerical_price_pass'):
        blockers.append('CURRENT_PRICE_EV_NOT_PASSED')
    if len(captures)!=1 or not captures[0] or ids[0].split('|')[0] in b.V55_FORECAST_ONLY_BRAINS:
        blockers.append('LIVE_INPUT_OR_FORECAST_HOLD')
    if blockers:
        return dict(out,holds=blockers,research_disposition='SAVED_SCOPE_PASS' if not summary.get('numerical_price_pass') else 'SAVED_SCOPE_EVIDENCE_HOLD')
    n=s['history_games'];ev=summary['research_ev'];lower=summary['research_lower_ev'];pin=s['scope_sample_sha256']
    proof=dict(method='R68_SAVED_SCOPE',selection_verified=facts.get('selection_control') is True,
               original_selection_control=facts.get('selection_control') is True,scope_key=key(ids[0],m,side,line),scope_sha256=b.sha(s),
               rule_equivalence=True,pregame_feature_lineage=True,authority=0,database_sha256=reg.get('r63_database_sha256'))
    band=dict(games=n,verified=n,sample_sha256=pin,range_pass=True,replay_ev=ev,price_holds=[],authority=0)
    return dict(out,decision='TEST BET',numeric_pass=True,holds=[],research_disposition='R68_SAVED_SCOPE_MATCH',
                selection=proof,history_games=n,verified=n,posterior=s['target_posterior'],ev=ev,lower_ev=lower,
                win=c['win_probability'],wins=c['wins'],losses=c['losses'],pushes=c['pushes'],sample_sha256=pin,band=band,authority=0)

def compare(result,ids,k,pair,reg,at,captures):
    out=_compare_existing(result,ids,k,pair,reg,at,captures)
    from ncaaf_v55_r82 import compare as corrected
    out=corrected(result,out,ids,k,pair,reg,at,captures)
    from ncaaf_v55_r84 import compare as recovered_source
    out=recovered_source(out,ids,k,pair,reg,at,captures)
    from ncaaf_v55_r85 import compare as r85_compare
    out=r85_compare(out,ids,k,pair,reg,at,captures)
    from ncaaf_v55_r86 import compare as r86_compare
    out=r86_compare(out,ids,k,pair,reg,at,captures)
    from ncaaf_v55_r88 import compare as r88_compare
    return r88_compare(out,ids,k,pair,reg,at,captures)

def short_reason(result):
    s=result.get('r66_scope') or {};h=result.get('r66_history') or {}
    if s:
        text=f"{'R82 quoted' if s.get('status')=='R82_CORRECTED_SCOPE' else 'R66'} reference scope {s['wins']}–{s['losses']}–{s['pushes']} ({s['games']} games)"
        if s.get('research_ev') is not None:text+=f"; reference EV {s['research_ev']:.1%}, lower {s['research_lower_ev']:.1%}"
        if result.get('research_disposition') in ('R68_SAVED_SCOPE_MATCH','R82_SAVED_SCOPE_MATCH'):return text+'; recommendation from saved matching scope'
        return text+'; '+(', '.join(result.get('holds') or []) or 'reference only')
    if h.get('wins') is not None:
        return f"R66 {h['basis']}: {h['wins']}–{h['losses']}–{h['pushes']} ({h['regraded_rows']}/{h['reference_rows']} graded)"
    return 'R66: '+str(h.get('basis',result.get('r66_reference_status','no recovered reference')))

def compact_projection(rows,limit):
    import json
    def size(xs):return len(json.dumps(xs,separators=(',',':'),default=str).encode())
    # Remove optional reference columns only; preserve prior fields and
    # approved decisions. If expansion would still overrun the limit remove
    # only newly considered non-approved native rows first.
    compact=[{k:v for k,v in r.items() if k not in ('r66_reference','r66_scope')} for r in rows]
    if size(compact)<=limit:return compact,'R66_REFERENCE_FIELDS_AUDIT_ONLY'
    keep=[];optional=[]
    for old,new in zip(rows,compact):
        if str(old.get('system','')).startswith('NCAAF-MECH-') and old.get('r66_reference',{}).get('original_selection_play') is False and old.get('decision')=='PASS':optional.append(new)
        else:keep.append(new)
    if size(keep)>limit:return compact,'AUDIT_ONLY_SIZE_LIMIT'
    # Keep as many supplemental rows as can fit without crossing the cap.
    n=size(keep)
    for r in optional:
        delta=size([r])-1
        if n+delta<=limit:keep.append(r);n+=delta
    return keep,'R66_EXPANDED_NATIVE_OVERFLOW_AUDIT_ONLY'
