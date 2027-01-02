"""R91: exact reference handoff and proof-gap classification. No approval/decision changes."""
from collections import Counter
from ncaaf_v55_r90 import CATALOG,clock,profit
from datetime import timedelta
LEGACY='MONEYLINE_PRICE_HISTORY_NOT_IMPLEMENTED'
ML_TIMING='R91_ML_ARCHIVE_PRICE_TIMING_UNVERIFIED'
ML_VINTAGE='R91_ML_ORIGINAL_RULE_AND_PREGAME_VINTAGE_UNVERIFIED'
ML_SELECTION='R91_ML_ORIGINAL_SELECTION_CONTROL_UNVERIFIED'
ML_SAMPLE='R91_ML_EXACT_HISTORICAL_SAMPLE_UNAVAILABLE'
ML_BAND='R91_ML_MATCHED_PRICE_BAND_UNAVAILABLE'
ML_SCREEN='R91_ML_REFERENCE_NUMERICAL_SCREEN_NOT_PASSED'
ML_SCREEN_UNKNOWN='R91_ML_REFERENCE_NUMERICAL_SCREEN_UNAVAILABLE'
PROOF_FIELDS=('Team_Game_Number_Prior','Is_Home','Is_Conference_Game','Opp_Revenge_Flag_CurrentOrPriorSeason','Prev_Points_For','Pregame_Prev_SU_Margin')
def eligible(reg):
    return reg.get('r90_catalog_sha256')==CATALOG and bool(reg.get('r63_database_sha256')) and reg.get('r63_database_sha256')==reg.get('r90_database_pin')
def valid_wlp(s):
    return all(type(s.get(k)) is int and s[k]>=0 for k in ('wins','losses','pushes','games')) and s['games']>0 and s['wins']+s['losses']+s['pushes']==s['games']
def compare(result,ids,k,pair,reg,at,captures,*,max_minutes=60):
    if not eligible(reg) or len(ids)!=1 or len(captures)!=1 or not captures[0]:return result
    i=ids[0];g,m,side,book,line,odds,qt=k[0]
    oldest=clock(pair.get("oldest_pair_quote_observed_at_utc"))
    if not oldest or not oldest<=qt<=at<k[1] or at-oldest>timedelta(minutes=max_minutes) or profit(odds) is None:return result
    old=list(result.get('holds') or [])
    if result.get('decision') not in ('PASS','FORECAST ONLY'):return result
    ref=result.get('r90_reference') or {};scope=ref.get('scope') or {}
    a=ref.get('authority')==0 and ref.get('identity')==i and all(ref.get(key)==v for key,v in (('market',m),('side',side),('book',book),('line',line),('odds',odds)))
    if m=='h2h' and LEGACY in old:
        # This branch runs only after the original assessor verified the live paired price/capture.
        if a and valid_wlp(scope) and scope.get('scope_sha256') and scope.get('price_sample_sha256'):
            status='MATCHED_ARCHIVED_REFERENCE_CONNECTED'
            numeric=scope.get('numerical_price_pass')
            replacements=[ML_TIMING,ML_VINTAGE,ML_SELECTION]
            if numeric is False:replacements.append(ML_SCREEN)
            elif numeric is not True:replacements.append(ML_SCREEN_UNKNOWN)
        elif a and valid_wlp(ref.get('full') or {}) and not scope:
            status='EXACT_SAMPLE_NO_MATCHED_PRICE_BAND';numeric=None;replacements=[ML_BAND]
        elif i not in reg.get('r90_bound',{}) and not ref:
            status='EXACT_HISTORICAL_SAMPLE_NOT_AVAILABLE';numeric=None;replacements=[ML_SAMPLE]
        else:return result
        holds=list(dict.fromkeys(h for x in old for h in (replacements if x==LEGACY else [x])))
        receipt={'status':status,'identity':i,'legacy_holds':old,'matched_scope_games':scope.get('games') if a else None,
                 'numerical_reference_pass':numeric,'historical_executable_price_certified':False,'original_selection_certified':False,'original_pregame_vintage_certified':False,'authority':0}
        out=dict(result,holds=holds,r91_evidence=receipt)
        # Preserve raw original disposition in the receipt, and retain decision
        # and numeric_pass (which are eligibility, not descriptive statistics).
        if result.get('research_disposition')=='RECOGNIZED_PRICE_SCOPE_UNAVAILABLE':
            receipt['legacy_disposition']=result['research_disposition']
            out['research_disposition']='R91_'+status
        ev=result.get('r86_evidence')
        if ev:
            from ncaaf_v55_r86 import category,source
            out['r86_evidence']=dict(ev,categories=sorted({category(h) for h in holds}),gaps=[{'hold':h,'category':category(h),'source':source(h)} for h in holds])
        return out
    if m not in ('spreads','totals') or not any('EQUIVALENCE' in h or 'PREGAME' in h or 'VINTAGE' in h or 'SELECTION' in h for h in old):return result
    prior=result.get('r66_scope') or {}
    if not valid_wlp(prior):return result
    replay=(result.get('r85_evidence') or {}).get('scope_replay') or {}
    r84=result.get('r84_evidence') or {};r88=result.get('r88_evidence') or {}
    # R85 is exact by identity/side/line and sample pin, not by matching totals.
    exact=(replay.get('identity')==i and replay.get('side')==side and replay.get('line')==line and replay.get('games')==prior['games'] and prior.get('status')!='R82_CORRECTED_SCOPE' and isinstance(replay.get('scope_sample_sha256'),str) and len(replay['scope_sample_sha256'])==64 and replay['scope_sample_sha256']==r84.get('scope_sample_sha256') and replay.get('authority')==r84.get('authority')==0)
    count=replay.get('all_atoms_replayed') if exact else None
    if type(count) is not int or not 0<=count<=prior['games']:count=None
    status='FULL_NUMERICAL_RULE_REPLAY_ORIGINAL_PROOF_OPEN' if count==prior['games'] else 'PARTIAL_RULE_REPLAY_ORIGINAL_PROOF_OPEN' if count is not None else 'EXACT_RULE_REPLAY_NOT_ESTABLISHED'
    receipt={'status':status,'identity':i,'legacy_holds':old,'matched_scope_games':prior['games'],'numerically_replayed_rows':count,'scope_sample_sha256':replay.get('scope_sample_sha256') if exact else None,'numeric_reference_pass':prior.get('numerical_price_pass'),'original_rule_equivalence_certified':False,'original_pregame_vintage_certified':False,'original_selection_certified':False,'authority':0}
    from ncaaf_v55_r92c import compare as r92c_compare
    extra=r92c_compare(reg,i,side,line,prior['games'],receipt)
    if extra:receipt['r92c_cfbd_replay']=extra
    from ncaaf_v55_r94 import compare as r94_compare
    recovered=r94_compare(reg,i,m,side,line,prior)
    if recovered:receipt['r94_source_recovery']=recovered
    return dict(result,r91_evidence=receipt)
def bind(opinions,captures):
    for g,ops in opinions.items():
        for o in ops:
            key=(str(g),o.get('brain'),o.get('system'),o.get('definition_sha256'),o.get('market'),o.get('side'),o.get('book'),o.get('line'),o.get('odds'),o.get('quote_utc'),o.get('signal_capture_ref'))
            row=captures.get(key)
            if row and row.get('r91_evidence'):o['r91_evidence']=row['r91_evidence']
def summary(rows):
    r=[x['r91_evidence'] for x in rows if x.get('r91_evidence')]
    recovered=[x['r92c_cfbd_replay'] for x in r if x.get('r92c_cfbd_replay')]
    return {'r94_exact_scope_matches':sum(bool(x.get('r94_source_recovery')) for x in r),'status_counts':dict(Counter(x['status'] for x in r)),'reference_numerical_passes':sum(x.get('numerical_reference_pass') is True for x in r),'r92c_exact_scope_matches':len(recovered),'r92c_prior_only_atom_occurrences':sum(x['prior_only_predicate_passes'] for x in recovered),'authority':0,'new_approved_records':0}
def _display_r91(ev):
    if not ev:return ''
    status=ev.get('status')
    if status=='MATCHED_ARCHIVED_REFERENCE_CONNECTED':
        n=ev.get('matched_scope_games');p=ev.get('numerical_reference_pass')
        return f'R91 archived matched price reference connected ({n} games); numerical reference screen '+('passed' if p is True else 'not passed' if p is False else 'unavailable')+'; original timing, vintage and selection not certified'
    if status=='FULL_NUMERICAL_RULE_REPLAY_ORIGINAL_PROOF_OPEN':
        text=f"R91 numerical rule replay {ev['numerically_replayed_rows']}/{ev['matched_scope_games']}"
        r92=ev.get('r92c_cfbd_replay') or {}
        if r92:text+=f"; R92C CFBD prior-only predicates {r92['prior_only_predicate_passes']}/{r92['recovered_atom_occurrences']} pass ({r92['exact_value_occurrences']} exact values, {r92['value_drift_occurrences']} changed values)"
        return text+"; original equivalence, vintage and selection still require proof"
    if status=='PARTIAL_RULE_REPLAY_ORIGINAL_PROOF_OPEN':return f"R91 partial numerical rule replay {ev['numerically_replayed_rows']}/{ev['matched_scope_games']}; original proof still open"
    return ''
def display(ev):
    old=_display_r91(ev)
    from ncaaf_v55_r94 import display as r94_display
    new=r94_display((ev or {}).get('r94_source_recovery'))
    return '; '.join(x for x in (old,new) if x)
def bigal_missing(context,number):
    # Instrument only: preserve frozen CF1 predicate. Never infer a phase gate.
    return [k for k in PROOF_FIELDS if number(context.get(k)) is None]

def display_rank(row):
    """Only rank non-approved, exact paired moneyline reference opinions.
    Never use to originate a bet, select research, or rank spread/total rows.
    """
    if row.get('market')!='h2h' or row.get('decision')!='PASS':return (0,0,0.,0)
    r=row.get('r91_evidence') or {};v=(row.get('r90_reference') or {}).get('scope') or {}
    if r.get('status')!='MATCHED_ARCHIVED_REFERENCE_CONNECTED' or not valid_wlp(v):return (0,0,0.,0)
    # Favor the presence of matched evidence only; the screen and return sort
    # research display, not approvals or authorization.
    import math
    lower=v.get('research_lower_ev')
    return (1,int(v.get('numerical_price_pass') is True),float(lower) if isinstance(lower,(int,float)) and math.isfinite(lower) else -1e9,v['games'])

# R97 augments only the evidence already accepted by R91's current quote,
# capture, exact identity and pin gates. R91/R92C/R94 decisions remain intact.
_compare_before_r97=compare
_display_before_r97=display
_summary_before_r97=summary
def compare(result,ids,k,pair,reg,at,captures,*,max_minutes=60):
    out=_compare_before_r97(result,ids,k,pair,reg,at,captures,max_minutes=max_minutes)
    if out is result:return out
    from ncaaf_v55_r97 import attach
    return attach(out,ids,k,reg)
def display(ev):
    from ncaaf_v55_r97 import display as r97_display
    return '; '.join(x for x in (_display_before_r97(ev),r97_display((ev or {}).get('r97_matched_replay'))) if x)
def summary(rows):
    from ncaaf_v55_r97 import summary as r97_summary
    rows=list(rows)
    return dict(_summary_before_r97(rows),r97=r97_summary(rows))
