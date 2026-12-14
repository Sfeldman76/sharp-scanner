#!/usr/bin/env python3
"""NCAAF V5.5 authoritative LIVE BET engine (no other NCAAF Python imports).

Consumes one original live signal stream, one same-book two-sided price stream,
and the sealed ROI research registry. One authoritative output ledger. All 7
brains may originate. Research ML manifests are audited in shadow only; no
model receives betting authority without independently validated evidence.
This module does NOT fetch live sportsbook odds or place wagers.
The explicit recover-cfbd-sources CLI captures complete original CFBD responses;
normal scoring only reads the pinned or latest validated season source bundle.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, math, os, sys, uuid
from collections import Counter,defaultdict
from datetime import date,datetime,timezone,timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

SCHEMA='NCAAF-V55-TWO-ENGINE-ROI-REGISTRY-V1'
POLICY='V55-UNIFIED-SEVEN-BRAIN-VALIDATED-BETTING-EDGE-20261106-R1'
POLICY_STATUS='OOS_VALIDATED_BETTING_EDGE_AUTHORITY'
V55_EXECUTION_QUOTE_MAX_AGE_MINUTES=24*60
V55_EXECUTION_QUOTE_MAX_AGE=timedelta(minutes=V55_EXECUTION_QUOTE_MAX_AGE_MINUTES)
# Named outputs already calculated by the CFBD pregame feature loader.
# The frozen atom provider reads these exact names and orientations.
V55_MINER_PREGAME_FIELDS=frozenset((
    'CFBD_Matchup_Elo_Adv',
    'CFBD_Matchup_Talent_Adv','CFBD_Matchup_Talent_Rank_Adv','CFBD_Talent_Rank',
    'CFBD_Matchup_Recruit_Adv','CFBD_Matchup_Recruit_Rank_Adv',
    'CFBD_Matchup_PriorYear_SP_Adv','CFBD_Matchup_PriorYear_SRS_Adv',
    'CFBD_Matchup_PriorYear_FPI_Adv','CFBD_Matchup_PriorYear_CORE_Adv',
    'CFBD_Matchup_Net_PPA_Adv','CFBD_Matchup_Net_Success_Adv',
    'CFBD_Matchup_Net_Explosiveness_Adv','CFBD_Matchup_EarlyDown_PPA_Adv',
    'CFBD_Matchup_PPA_Per_Drive_Adv','CFBD_Matchup_Scoring_Opp_Rate_Adv',
    'CFBD_Prior_Top3_Usage_Share',
))
# Exact same-side differences from the CFBD warehouse loader.
V55_MINER_MATCHUP_COMPONENTS={
    'CFBD_Matchup_Elo_Adv':'CFBD_Elo_Prior',
    'CFBD_Matchup_PriorYear_SP_Adv':'CFBD_PriorYear_SP_Rating',
    'CFBD_Matchup_PriorYear_FPI_Adv':'CFBD_PriorYear_FPI',
    'CFBD_Matchup_PriorYear_CORE_Adv':'CFBD_PriorYear_CORE_Overall',
    'CFBD_Matchup_Net_PPA_Adv':'CFBD_Season_Net_PPA_Prior',
    'CFBD_Matchup_Net_Success_Adv':'CFBD_Season_Net_Success_Prior',
    'CFBD_Matchup_EarlyDown_PPA_Adv':'CFBD_Season_CFBD_Game_Off_EarlyDown_PPA_Prior',
    'CFBD_Matchup_PPA_Per_Drive_Adv':'CFBD_Season_CFBD_Game_Off_PPA_Per_Drive_Prior',
}
V55_MINER_MATCHUP_INPUTS=frozenset(
    c for field in V55_MINER_MATCHUP_COMPONENTS.values()
    for c in (field,'CFBD_Opp_'+field.removeprefix('CFBD_')))
V55_MINER_ADDITIONAL_PRIORS=frozenset((
    'CFBD_Portal_In_4StarPlus','CFBD_Portal_Out_4StarPlus',
    'CFBD_Portal_Net_Rating','CFBD_Portal_Net_Prior_TotalPPA','CFBD_Portal_Net_Prior_Usage',
    'CFBD_Portal_Net_PriorPPA_Pct','CFBD_Portal_Net_PriorUsage_Pct','CFBD_Prior_PPA_Return_Pct','CFBD_Prior_Usage_Return_Pct',
    'CFBD_Returning_Pct_PPA','CFBD_Returning_Pct_Pass_PPA',
    'CFBD_Returning_Pct_Rush_PPA','CFBD_Returning_Pct_Receive_PPA',
    'CFBD_QB_Game_PPA_SeasonPrior','CFBD_Opp_QB_Game_PPA_SeasonPrior',
    'CFBD_QB_Game_Pass_Success_SeasonPrior','CFBD_Opp_QB_Game_Pass_Success_SeasonPrior',
))
V55_MINER_PREGAME_LABELS=frozenset(('CFBD_Conference','CFBD_Opp_Conference','Opponent_Subdivision'))
# Live weather is not collected by the forward CFBD feature feed. Preserve the
# frozen library unchanged, but do not hold live data completion or emit a
# research firing that depends on an unavailable weather observation.
V55_MINER_LIVE_EXCLUDED_PREFIXES=('CFBD_WEATHER_',)

# Canonical team identity is a known game fact, not a historical outcome or a
# betting signal. Exact aliases only: no substring/fuzzy team comparisons.
V55_MINER_EXACT_TEAM_ATOMS={
    'TEAM_ALABAMA_CRIMSON_TIDE':'alabama',
    'TEAM_OHIO_STATE_BUCKEYES':'ohiostate',
    'TEAM_CLEMSON_TIGERS':'clemson',
    'TEAM_ARKANSAS_RAZORBACKS':'arkansas',
}
V55_MINER_TEAM_MASCOT_KEYS={
    'alabamacrimsontide':'alabama','ohiostatebuckeyes':'ohiostate',
    'clemsontigers':'clemson','arkansasrazorbacks':'arkansas',
}

def _v55_miner_live_excluded_atom(name):
    return any(str(name).startswith(prefix) for prefix in V55_MINER_LIVE_EXCLUDED_PREFIXES)

def _v55_miner_verified_team_atoms(market_atoms, home):
    """Match frozen HOME-team identity atoms against an exact canonical school."""
    school=_v55_cfbd_school_key(home)
    # Require a canonical key, not a token-prefix or invented alias.
    if not school:
        return {}
    school=V55_MINER_TEAM_MASCOT_KEYS.get(school,school)
    return {atom:(school==target) for atom,target in V55_MINER_EXACT_TEAM_ATOMS.items()
            if atom in market_atoms}

V55_MINER_OPENING_ROLE_ATOMS=frozenset(
    ('CURRENT_FAVORITE','CURRENT_DOG',*(f'{role}_{lo}_{hi}' for role in ('FAV','DOG')
      for lo,hi in ((0,3),(3,7),(7,10),(10,14),(14,99))),
     *(f'DOG_{label}_PLUS' for label in ('6P5','7','8','9','10'))))
V55_MINER_OPENING_TOTAL_ATOMS=frozenset((
    'TOTAL_0_45','TOTAL_45_52','TOTAL_52_60','TOTAL_60_99','TOTAL_55_PLUS','TOTAL_58_PLUS',
))
BRAINS=frozenset(('CORE','STAT','SYSTEM_MINER','PATHI','BIG_AL','PREDICTION_TRACKER','MARKET_RICH'))

def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False,default=str).encode()).hexdigest()
def num(x):
    try:
        x=float(x);return x if math.isfinite(x) else None
    except (TypeError,ValueError):return None

def clock(x):
    try:
        x=datetime.fromisoformat(str(x).replace('Z','+00:00'))
        return x.astimezone(timezone.utc) if x.tzinfo else None
    except (TypeError,ValueError,OverflowError):return None

def s(x):return str(x).strip() if x is not None else ''
def slug(x):return ''.join(c for c in s(x).lower() if c.isalnum())
def truth(x):return x is True or s(x).lower() in ('true','yes','1')
def family(x):
    f=s(x).upper();return {'PT':'PREDICTION_TRACKER','MINER':'SYSTEM_MINER','BIGAL':'BIG_AL'}.get(f,f)
def market(x):
    m=s(x).lower();return {'ats':'spreads','spread':'spreads','ml':'h2h','moneyline':'h2h','total':'totals'}.get(m,m)
def profit(american):
    o=num(american)
    return (o/100 if o>=100 else 100/-o) if o is not None and not (-100<o<100) else None

def t_bound(profits,alpha):
    # Same conservative one-sided betting-RETURN bound as research.
    # All-win samples do not get artificial zero uncertainty.
    n=len(profits)
    if n<2 or not 0<alpha<1:return None
    low=-1.0;high=max(0.0,max(profits))
    return sum(profits)/n-(high-low)*math.sqrt(math.log(1/alpha)/(2*n))

def checked_registry(doc,at):
    """Validate registry envelope, OOS proofs, complete component keys.

    Does not blindly trust a PASS label or convert shadow Miner observations
    into certified matches. Fail-closed on altered certificate signatures.
    """
    if (not isinstance(doc,dict) or doc.get('schema')!=SCHEMA or
        doc.get('status')!='PASS_CERTIFIED_ROI_REGISTRY' or
        doc.get('policy')!='HISTORICAL_BETTING_ROI_NOT_PREDICTIVE_PROBABILITY' or
        doc.get('certificates_sha256')!=sha(doc.get('certificates',[])) or
        not doc.get('capture_audit_sha256') or not doc.get('source_sha256') or
        not clock(doc.get('created_utc')) or clock(doc['created_utc'])>at):return []
    universe=int(doc.get('tested_hypotheses') or 0)
    if universe<1 or doc.get('invalid_rows'):return []
    found=[];seen=set()
    for c in doc.get('certificates',[]):
        try:
            keys=c['components'];deps=c['dependencies'];hashes=c['definition_hashes']
            if (c['status']!='VALIDATED_OOS_BETTING_ROI' or c['source_sha256']!=doc['source_sha256']
                or c['tested_hypotheses']!=universe or not keys or keys!=sorted(set(keys))
                or set(keys)!=set(deps) or set(keys)!=set(hashes)
                or len(set(deps.values()))!=len(deps) or c['id'] in seen):continue
            if c['market'] not in ('spreads','h2h','totals') or c['side'] not in ('HOME','AWAY','OVER','UNDER'):continue
            if c['market']=='totals' and c['side'] not in ('OVER','UNDER'):continue
            if c['market']!='totals' and c['side'] not in ('HOME','AWAY'):continue
            if any(k.split('|')[0] not in BRAINS or len(s(hashes[k]))!=64 for k in keys):continue
            if c['market']=='h2h' and c.get('line') is not None:continue
            if c['market']!='h2h' and num(c.get('line')) is None:continue
            w,l,p=(int(c[k]) for k in ('wins','losses','pushes'))
            n=int(c['oos_unique_games'])
            if n<100 or w+l+p!=n or num(c['realized_roi']) is None or c['realized_roi']<.02:continue
            if num(c['oos_roi_lower_adjusted']) is None or c['oos_roi_lower_adjusted']<=0:continue
            years=c['holdout_seasons']
            if not isinstance(years,list) or len(years)<2:continue
            if any(int(c['selection_end'][k])>=min(years) for k in keys):continue
            if any(not clock(c['freeze_utc'][k]) or clock(c['freeze_utc'][k])>=datetime(min(years),1,1,tzinfo=timezone.utc) for k in keys):continue
            if not s(c.get('book')) or profit(c.get('min_historical_odds')) is None:continue
            if c.get('confidence_method')!='ONE_SIDED_BONFERRONI_HOEFFDING_RETURN_BOUND':continue
            seen.add(c['id']);found.append(c)
        except (KeyError,ValueError,TypeError,OverflowError):continue
    return found

def audit_ml_research_manifest(doc):
    """Shadow-only handoff audit; never reinterpret an ML model as bet authority.

    Production predictions need the exact training feature schema, original
    pregame feature capture and independently evaluated executable prices.
    Merely loading a model manifest does not grant any of those properties.
    """
    if not isinstance(doc,dict) or doc.get('schema') not in ('NCAAF_V55_ML_RESEARCH_V1','NCAAF_V55_ML_RESEARCH_V2_HISTORICAL_MARKET','NCAAF_V55_ML_RESEARCH_V3_SPREAD_TOTAL_PREGAME_REFERENCES'):
        return {'status':'HOLD_ML_MANIFEST_SCHEMA','bet_authority':0}
    models=doc.get('artifacts') or {}
    invalid=[k for k,v in models.items() if not isinstance(v,dict) or
             not s(v.get('uri')).startswith('gs://') or len(s(v.get('sha256')))!=64 or
             not isinstance(v.get('features'),list)]
    return {'status':('ML_SHADOW_MANIFEST_PRESENT' if models and not invalid else
                      'HOLD_ML_ARTIFACTS_MISSING_OR_INVALID'),
            'models':sorted(models),'invalid_models':invalid,
            'manifest_policy':doc.get('registry_policy'),
            'live_feature_parity_verified':False,'bet_authority':0}

def row_quotes(board):
    """Translate existing V5.5 paired HOME/AWAY backend prices, not inferred odds.

    Other markets require their own actual same-book quote rows in --quotes.
    """
    out=[]
    for r in board:
        gid=s(r.get('Game_ID') or r.get('game_id'))
        kick=r.get('Game_Start_UTC') or r.get('kickoff_utc')
        q=r.get('Backend_Quote_Timestamp') or r.get('quote_observed_at_utc')
        book=s(r.get('Backend_Quote_Book') or r.get('book')).lower()
        state=s(r.get('Quote_State'))
        if not gid or not book or not state.startswith('FRESH_'):continue
        # Board rows use the newer pair timestamp as the join key. Freshness
        # must also cover the older sportsbook side when both stamps exist.
        clock_q=clock(q)
        side_stamps=[clock(r.get('Backend_'+label+'_Quote_UTC')) for label in ('Home','Away')]
        age_basis=min([t for t in [clock_q,*side_stamps] if t],default=None)
        for side,prefix in (('HOME','Home'),('AWAY','Away')):
            line=num(r.get('Backend_'+prefix+'_Spread'))
            odds=num(r.get('Backend_'+prefix+'_Odds_American'))
            if line is None or odds is None:continue
            out.append(dict(game_id=gid,kickoff_utc=kick,market='spreads',side=side,
                            book=book,line=line,odds=odds,quote_observed_at_utc=q,
                            oldest_pair_quote_observed_at_utc=age_basis.isoformat() if age_basis else None,
                            home_team=r.get('Home_Team') or r.get('Home_Team_Norm'),
                            away_team=r.get('Away_Team') or r.get('Away_Team_Norm'),
                            paired_source_verified=True,backend_published_quote_verified=True))
    return out

def quote_normal(raw,at,age_limit=V55_EXECUTION_QUOTE_MAX_AGE_MINUTES):
    gid=s(raw.get('game_id') or raw.get('Game_ID'))
    m=market(raw.get('market') or raw.get('Market'))
    side=s(raw.get('side') or raw.get('Side')).upper()
    kick=clock(raw.get('kickoff_utc') or raw.get('Game_Start_UTC'))
    quoted=clock(raw.get('quote_observed_at_utc') or raw.get('Snapshot_Timestamp'))
    age_basis=clock(raw.get('oldest_pair_quote_observed_at_utc')) or quoted
    book=s(raw.get('book') or raw.get('Bookmaker')).lower()
    line=num(raw.get('line') if 'line' in raw else raw.get('Value'))
    odds=num(raw.get('odds') if 'odds' in raw else raw.get('Odds_Price'))
    if (not gid or m not in ('spreads','h2h','totals') or not book or
        side not in (('OVER','UNDER') if m=='totals' else ('HOME','AWAY')) or
        not kick or not quoted or not age_basis or not age_basis<=quoted<=at<kick or
        (age_limit is not None and (at-age_basis).total_seconds()>age_limit*60) or
        profit(odds) is None or
        (m!='h2h' and (line is None or round(line*2)!=line*2)) or
        not truth(raw.get('paired_source_verified')) or
        not (truth(raw.get('backend_published_quote_verified')) or s(raw.get('quote_capture_ref')))):
        return None
    return dict(game_id=gid,market=m,side=side,book=book,line=(line if m!='h2h' else None),
                odds=odds,quote=quoted,kickoff=kick,
                kickoff_utc=kick.isoformat(),quote_observed_at_utc=quoted.isoformat(),
                oldest_pair_quote_observed_at_utc=age_basis.isoformat(),
                paired_source_verified=True,backend_published_quote_verified=True,
                quote_capture_ref=raw.get('quote_capture_ref'))

def _v55_signal_quote_sequence(event, observed, quoted, book_quote, at):
    """Two legitimate prospective sequences; NEVER backdate model decisions.

    Original signals may precede the recorded sportsbook snapshot. A frozen
    rule evaluated *on* an already recorded current quote naturally fires
    after that snapshot. The latter must have its own immutable first-seen
    capture and an exact quote-source reference within the execution-age window.
    """
    qclock=book_quote['quote']
    kickoff=book_quote['kickoff']
    if not (observed and quoted and observed<=at<kickoff and quoted<=qclock<kickoff):
        return False
    if observed<=quoted:
        return True
    return (truth(event.get('prospective_evaluation_after_quote'))
        and bool(s(event.get('signal_capture_ref')))
        and bool(s(event.get('quote_capture_ref')))
        and quoted<=observed and observed-quoted<=V55_EXECUTION_QUOTE_MAX_AGE)


def signals_by_side(events,boards,quotes,at):
    """Only original pregame, direction-verified events from seven brains.

    The upstream event producer may be CORE, STAT, PT, expert, Market Rich or
    the fresh 345-rule Miner executor. No signal is inferred from display text.
    """
    origins=defaultdict(dict);rejected=Counter()
    bmap={s(r.get('Game_ID') or r.get('game_id')):r for r in boards}
    for e in events:
        if (e.get('producer') in (V55_RECOVERED_MARKET_PRODUCER,V55_LIBRARY_MINER_PRODUCER,
                                 V55_HISTORICAL_EXPERT_PRODUCER_TAG)
                or e.get('qualification_level')=='HISTORICAL_SCREEN_ONLY'):
            rejected['SHADOW_ONLY_MARKET_RULE']+=1;continue
        gid=s(e.get('game_id') or e.get('Game_ID'))
        f=family(e.get('source_family') or e.get('Source_Family'))
        sid=s(e.get('system_id') or e.get('Signal_Family') or e.get('Rule_ID'))
        dep=s(e.get('evidence_family_key') or e.get('Evidence_Family_Key')).upper()
        hash_id=s(e.get('frozen_definition_sha256') or e.get('Rule_Definition_SHA256')).lower()
        book=s(e.get('book') or e.get('Observed_Book')).lower()
        m=market(e.get('market') or e.get('Market') or 'spreads')
        board=bmap.get(gid,{})
        rawside=s(e.get('side') or e.get('Signal_Side')).upper()
        home=s(board.get('Home_Team') or board.get('Home_Team_Norm'))
        away=s(board.get('Away_Team') or board.get('Away_Team_Norm'))
        if not home or not away:
            matchup=s(board.get('Matchup'))
            if ' @ ' in matchup:away,home=matchup.split(' @ ',1)
        side=rawside if rawside in ('HOME','AWAY','OVER','UNDER') else ('HOME' if slug(rawside)==slug(home) else 'AWAY' if slug(rawside)==slug(away) else '')
        observed=clock(e.get('signal_observed_at_utc') or e.get('Observed_At_UTC'))
        quoted=clock(e.get('quote_observed_at_utc') or e.get('Observed_Quote_UTC'))
        line=num(e.get('line') if 'line' in e else e.get('Observed_Spread'))
        if (not gid or f not in BRAINS or not sid or not dep or not observed or not book or not quoted or
            not s(e.get('signal_capture_ref') or e.get('source_capture_ref') or e.get('original_capture_id')) or
            observed>at or not truth(e.get('direction_verified',e.get('Direction_Verified'))) or
            side not in (('OVER','UNDER') if m=='totals' else ('HOME','AWAY'))):
            rejected['INVALID_LIVE_EVENT']+=1;continue
        # A blank definition hash can originate research but NEVER match a
        # certified edge (certificate requires exact frozen component hash).
        component=f+'|'+sid
        for q in quotes:
            if (q['game_id']!=gid or q['market']!=m or q['side']!=side or
                book!=q['book'] or not _v55_signal_quote_sequence(e,observed,quoted,q,at) or
                (q['quote']-quoted).total_seconds()>900 or
                (m!='h2h' and (line is None or abs(line-q['line'])>1e-7))):
                continue
            key=(gid,m,side,q['book'],q['line'])
            prev=origins[key].get(component)
            item={'component':component,'dependency':dep,'definition_hash':hash_id,'origin':f}
            if prev is not None and (prev['dependency']!=dep or prev['definition_hash']!=hash_id):
                rejected['DUPLICATE_COMPONENT_DEFINITION_CONFLICT']+=1
                origins[key].pop(component,None)
                continue
            if prev is None:origins[key][component]=item
    return origins,dict(rejected)

def payoff(c,odds):
    net=profit(odds)
    if net is None or num(odds)<num(c.get('min_historical_odds')):return None
    n=c['oos_unique_games'];w,l,p=c['wins'],c['losses'],c['pushes']
    returns=([net]*w)+([-1.0]*l)+([0.0]*p)
    roi=sum(returns)/n
    lower=t_bound(returns,.05/max(1,c['tested_hypotheses']))
    return {'repriced_roi':roi,'repriced_lower_roi':lower,'n':n} if lower is not None else None

def v55_verify_combined_model_authority_attestation(attestation, secret, *, now=None):
    """Operator-controlled, independently attested combined-ML OOS contract.

    Historical replay, preselected rules, shadow metrics and manifest presence
    NEVER create this contract. HMAC requires a separately managed independent
    verification key, not an automatically generated digest in the job.
    """
    import hmac
    at=clock(now) if now else datetime.now(timezone.utc)
    if not isinstance(attestation,dict) or not secret or len(secret)<32:
        return None,'NO_INDEPENDENT_VERIFICATION_SECRET_OR_ATTESTATION'
    proof=attestation.get('certificate')
    mac=attestation.get('hmac_sha256')
    if not isinstance(proof,dict) or not isinstance(mac,str) or len(mac)!=64:
        return None,'INVALID_COMBINED_ATTESTATION_ENVELOPE'
    body=json.dumps(proof,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    expect=hmac.new(secret.encode(),body,hashlib.sha256).hexdigest()
    if not hmac.compare_digest(mac,expect):return None,'INDEPENDENT_ATTESTATION_SIGNATURE_INVALID'
    try:
        if proof.get('schema')!='NCAAF_V55_COMBINED_MODEL_OOS_CERT_V1':raise ValueError('SCHEMA')
        if proof.get('status')!='INDEPENDENT_VALIDATED_EXECUTABLE_OOS':raise ValueError('STATUS')
        if not all(len(s(proof.get(k)))==64 for k in ('model_sha256','feature_schema_sha256',
                   'game_universe_sha256','original_signal_quote_ledger_sha256','independent_audit_sha256')):
            raise ValueError('PROOF_HASHES')
        if not s(proof.get('independent_validator_id')):raise ValueError('VALIDATOR')
        start=clock(proof.get('test_start_utc'));end=clock(proof.get('test_end_utc'))
        frozen=clock(proof.get('model_frozen_utc'));expires=clock(proof.get('valid_until_utc'))
        if not all((start,end,frozen,expires)) or not frozen<start<end<=at<expires:
            raise ValueError('CHRONOLOGY')
        if int(proof.get('oos_unique_games',0))<100 or len(set(proof.get('test_seasons',[])))<2:
            raise ValueError('INSUFFICIENT_HOLDOUT')
        if int(proof.get('tested_hypotheses',0))<1:raise ValueError('MULTIPLICITY')
        if num(proof.get('oos_roi_lower_adjusted')) is None or float(proof['oos_roi_lower_adjusted'])<=0:
            raise ValueError('NO_POSITIVE_MULTIPLICITY_ADJUSTED_RETURN_LOWER_BOUND')
        if num(proof.get('oos_brier')) is None or num(proof.get('baseline_brier')) is None or not float(proof['oos_brier'])<float(proof['baseline_brier']):
            raise ValueError('NO_VALIDATED_CALIBRATION_IMPROVEMENT')
        if proof.get('original_signal_and_price_capture_verified') is not True or proof.get('feature_vintage_verified') is not True:
            raise ValueError('ORIGINAL_EVENT_EVIDENCE_REQUIRED')
        if proof.get('market') not in ('spreads','h2h','totals') or not s(proof.get('book')):
            raise ValueError('MARKET_OR_BOOK')
        variant=s(proof.get('model_variant') or 'COMBINED').upper()
        if variant not in ('COMBINED','STACKED'):
            raise ValueError('UNRECOGNIZED_COMBINED_MODEL_VARIANT')
        if variant=='STACKED' and proof.get('market')!='spreads':
            raise ValueError('STACKED_MARGIN_ONLY_CERTIFIED_FOR_SPREADS')
        if not 0<float(proof.get('min_live_ev',0.02))<1:raise ValueError('EV_THRESHOLD')
    except (ValueError,TypeError,KeyError) as exc:
        return None,'INVALID_COMBINED_PROOF:'+str(exc)
    return proof,'PASS_VERIFIED_COMBINED_MODEL_ATTESTATION'


def v55_apply_combined_model_authority(board_rows, shadow, attestation, *,
                                       secret='', now=None, max_bets=3):
    """Optional independently certified combined-model path, not CORE gated.

    Consumes only forward-scored exact same-book quotes already checked by
    score_snapshot. Never reuses a research probability from an older game.
    """
    at=clock(now) if now else datetime.now(timezone.utc)
    proof,status=v55_verify_combined_model_authority_attestation(attestation,secret,now=at)
    audit={'status':status,'combined_authorized':0,'candidate_count':0,'bet_authority':0}
    if proof is None:return board_rows,audit
    if s(os.getenv('NCAAF_V55_BET_AUTHORITY_MODE','OFF')).upper()!='ON':
        audit['status']='COMBINED_MODEL_AUTHORITY_OPERATOR_OFF';return board_rows,audit
    scored=(shadow or {}).get('records',[])
    if not isinstance(scored,list):return board_rows,{**audit,'status':'INVALID_LIVE_ML_SCORE_RECORDS'}
    by_game=defaultdict(list)
    for item in scored:
        if str(item.get('market'))!=proof['market'] or str(item.get('book')).lower()!=str(proof['book']).lower():continue
        variant=s(proof.get('model_variant') or 'COMBINED').upper()
        if variant=='STACKED':
            matched_model=(item.get('stacked_model_sha256')==proof['model_sha256'] and
                           item.get('stacked_feature_schema_sha256')==proof['feature_schema_sha256'])
        else:
            matched_model=(item.get('combined_model_sha256')==proof['model_sha256'] and
                           item.get('combined_feature_schema_sha256')==proof['feature_schema_sha256'])
        if not matched_model:continue
        if item.get('feature_original_capture_certified') is not True:
            continue
        combined=(item.get('models') or {}).get('STACKED' if variant=='STACKED' else 'COMBINED') or {}
        ev=num(combined.get('shadow_ev_per_unit'))
        prob=num(combined.get('shadow_probability'))
        if ev is None or prob is None or not 0<prob<1 or ev<float(proof['min_live_ev']):continue
        quoted=clock(item.get('quote_observed_at_utc'))
        oldest=clock(item.get('oldest_pair_quote_observed_at_utc'))
        kickoff=clock(item.get('kickoff_utc'))
        if not (oldest and quoted and kickoff and oldest<=quoted<=at<kickoff
                and at-oldest<=V55_EXECUTION_QUOTE_MAX_AGE):
            continue
        gid=s(item.get('game_id'));side=s(item.get('side')).upper()
        if side not in (('OVER','UNDER') if proof['market']=='totals' else ('HOME','AWAY')):continue
        by_game[(gid,proof['market'])].append((item,ev,prob))
    selected=[];conflicts=0
    for (gid,mkt),options in by_game.items():
        if len({x[0]['side'] for x in options})>1:
            conflicts+=1;continue  # opposite positive-EV predictions veto
        chosen=max(options,key=lambda x:x[1]);selected.append((gid,*chosen))
    selected.sort(key=lambda x:x[2],reverse=True)
    audit.update(candidate_count=sum(map(len,by_game.values())),conflict_games=conflicts)
    used=set()
    for gid,item,ev,prob in selected:
        if gid in used or len(used)>=max_bets:continue
        row=next((r for r in board_rows if s(r.get('Game_ID') or r.get('game_id'))==gid),None)
        if row is None or row.get('V55_Bet_Authority')==1:continue
        used.add(gid)
        row.update({'V55_Bet_Authority':1,'V55_Bet_Decision':'BET',
           'V55_Authority_State':'VERIFIED_COMBINED_ML_OOS',
           'V55_Authority_Policy_Id':'V55_COMBINED_OOS_CERT_V1',
           'V55_Authority_Hold_Reason':None,
           'V55_Selected_Market':proof['market'],
           'V55_Policy_EV':round(ev,6),'V55_Policy_Win_Prob':round(prob,6),
           'V55_Validated_Edge_ROI':float(proof.get('oos_realized_roi',0)),
           'V55_Validated_Edge_Lower_ROI':float(proof['oos_roi_lower_adjusted']),
           'V55_Validated_Edge_Certificate_ID':str(proof['model_sha256'])[:24],
           'Backend_Quote_Book':item['book'],'Odds_American':item['quoted_odds'],
           'Backend_Quote_Timestamp':item['quote_observed_at_utc'],
           'V55_Authority_Quote_Age_Basis_UTC':item['oldest_pair_quote_observed_at_utc'],
           'Current_Spread':item['quoted_line'],
           'V55_Bet_Key':sha((gid,proof['market'],item['side']))[:28],
           'V55_Unified_Research_State':'COMBINED_ML_VALIDATED',
           'V55_Research_Selected_Side':item['side']})
        if item['side'] in ('HOME','AWAY'):
            row['Selected_Team']=(row.get('Home_Team') if item['side']=='HOME' else row.get('Away_Team'))
        else:row['Selected_Team']=item['side']
    audit.update(status='COMBINED_MODEL_CERTIFIED_PATH_EVALUATED',combined_authorized=len(used),bet_authority=int(bool(used)))
    return board_rows,audit


def evaluate(board,signals,registry,*,now=None,extra_quotes=None,max_bets=3,allow_authority=True,
             historical_candidates=(),r4_authority_ready=False):
    """Return one canonical backend board and audit for all markets/seven brains.

    A missing/incomplete registry is a research HOLD. A certified opposing side
    vetoes a bet. An exact combo certificate is required for STRONG BET.
    """
    if hasattr(board,'to_dict'):board=board.to_dict('records')
    if hasattr(signals,'to_dict'):signals=signals.to_dict('records')
    if hasattr(extra_quotes,'to_dict'):extra_quotes=extra_quotes.to_dict('records')
    board=list(board);signals=list(signals)
    at=clock(now) if now else datetime.now(timezone.utc)
    if not at:raise ValueError('INVALID_TIME')
    certs=checked_registry(registry,at)
    r4_by_quote=defaultdict(list)
    for r in historical_candidates or ():
        if isinstance(r,dict):r4_by_quote[_v55_r4_quote_key(r)].append(r)
    rawquotes=row_quotes(board)+(extra_quotes or [])
    quotes=[q for r in rawquotes if (q:=quote_normal(r,at))]
    # A spread's HOME (-6) and AWAY (+6) MUST be paired by absolute
    # magnitude; grouping by the signed line would silently lose the pair.
    grouped=defaultdict(dict);conflicting_latest=set()
    for q in quotes:
        grouping_line=(abs(q['line']) if q['market']=='spreads' else q['line'])
        key=(q['game_id'],q['market'],q['book'],grouping_line)
        old=grouped[key].get(q['side']);sidekey=(key,q['side'])
        if old is None or q['quote']>old['quote']:
            grouped[key][q['side']]=q;conflicting_latest.discard(sidekey)
        elif q['quote']==old['quote']:
            if (q['odds'],q['line'],q['kickoff'])!=(old['odds'],old['line'],old['kickoff']):
                conflicting_latest.add(sidekey)
            else:
                old['oldest_pair_quote_observed_at_utc']=min(old['oldest_pair_quote_observed_at_utc'],q['oldest_pair_quote_observed_at_utc'])
    pairs=[];rejected_quotes=0
    for key,g in grouped.items():
        if any((key,side) in conflicting_latest for side in g):
            rejected_quotes+=1;continue
        m=next(iter(g.values()))['market']
        a,b=('OVER','UNDER') if m=='totals' else ('HOME','AWAY')
        if a not in g or b not in g:
            rejected_quotes+=1;continue
        x,y=g[a],g[b]
        if x['kickoff']!=y['kickoff'] or abs((x['quote']-y['quote']).total_seconds())>15*60:
            rejected_quotes+=1;continue
        if m=='spreads' and abs(x['line']+y['line'])>1e-8:
            rejected_quotes+=1;continue
        if m=='totals' and abs(x['line']-y['line'])>1e-8:
            rejected_quotes+=1;continue
        oldest=min(x['oldest_pair_quote_observed_at_utc'],y['oldest_pair_quote_observed_at_utc'])
        for q in (x,y):
            q['oldest_pair_quote_observed_at_utc']=oldest
        pairs.extend([x,y])
    unique={(q['game_id'],q['market'],q['side'],q['book'],q['line']):q for q in pairs}
    pairs=list(unique.values())
    origins,rej_signals=signals_by_side(signals,board,pairs,at)
    by_game=defaultdict(list);candidates=defaultdict(list);match_errors=Counter()
    for q in pairs:
        k=(q['game_id'],q['market'],q['side'],q['book'],q['line'])
        obs=origins.get(k,{})
        hist=[r for r in r4_by_quote.get(_v55_r4_quote_key(q),[]) if clock(r.get('kickoff_utc'))==q['kickoff']]
        if not obs and not hist:continue
        comps=set(obs)
        hist_components={a+'|'+b for r in hist for a,b,_ in r.get('components',[])}
        hist_brains={a for r in hist for a,_,_ in r.get('components',[])}
        verified=[]
        for c in certs:
            if (c['market'],c['side'],c['book'])!=(q['market'],q['side'],q['book']):continue
            if c['market']!='h2h' and abs(c['line']-q['line'])>1e-7:continue
            keys=set(c['components'])
            if not keys.issubset(comps):continue
            if any(obs[s]['dependency']!=c['dependencies'][s] or obs[s]['definition_hash']!=c['definition_hashes'][s] for s in keys):
                match_errors['DEFINITION_OR_DEPENDENCY_DRIFT']+=1;continue
            p=payoff(c,q['odds'])
            if p is None or p['repriced_lower_roi']<=0 or p['repriced_roi']<.02:continue
            verified.append((c,p))
        best=max(verified,key=lambda x:(len(x[0]['components']),x[1]['repriced_lower_roi'])) if verified else None
        # The historical builder has verified the sample, definition, source
        # and exact current quote. Recheck its decision payload before use.
        r4_valid=[]
        for r in hist:
            met=r.get('expected_current_return') or {};components=r.get('components') or []
            roi=num(met.get('repriced_roi'));lower=num(met.get('repriced_lower_roi'))
            if (r.get('eligible') is True and not r.get('holds') and r.get('status')=='QUALIFIED_CURRENT_EDGE'
                    and (r.get('historical_price_screen') or {}).get('pass') is True
                    and len(s(r.get('historical_qualification_id')))==64 and len(s(r.get('historical_sample_sha256')))==64
                    and components and len({c[0] for c in components})==len(components)
                    and all(c[0] in BRAINS and c[2]==q['market'] for c in components)
                    and len(set(r.get('capture_refs') or []))>=len(components)
                    and roi is not None and lower is not None and roi>=V55_R4_MIN_EV and lower>0):
                r4_valid.append(r)
        hb=max(r4_valid,key=lambda r:(r['expected_current_return']['repriced_lower_roi'],len(r['components']))) if r4_valid else None
        # If the reader has not yet accepted R4, an existing eligible legacy
        # certificate can still be selected. R4 opposing evidence still vetoes.
        choose_r4=bool(hb and (not best or ((not allow_authority or r4_authority_ready) and
                      hb['expected_current_return']['repriced_lower_roi']>best[1]['repriced_lower_roi'])))
        selected_keys=[a+'|'+b for a,b,_ in hb['components']] if choose_r4 else (list(best[0]['components']) if best else [])
        metrics=hb['expected_current_return'] if choose_r4 else (best[1] if best else {})
        record={'game_id':q['game_id'],'market':q['market'],'side':q['side'],
                'origins':sorted({r['origin'] for r in obs.values()}|hist_brains),
                'system_ids':sorted(comps|hist_components),'raw_signal_count':len(comps|hist_components),
                'price_book':q['book'],'price_spread':q['line'],'price_odds':q['odds'],
                'quote_utc':q['quote'].isoformat(),
                'oldest_pair_quote_observed_at_utc':q['oldest_pair_quote_observed_at_utc'],
                'qualified_independent_families':len(selected_keys),
                'qualified_family_keys':selected_keys,
                'certificate_id':hb['historical_qualification_id'] if choose_r4 else (best[0]['id'] if best else None),
                'validated_roi':metrics.get('repriced_roi'),
                'validated_roi_lower':metrics.get('repriced_lower_roi'),
                'validation_basis':'R4_AUDITED_HISTORICAL_EXPECTED_CURRENT_RETURN' if choose_r4 else ('LEGACY_OOS_REALIZED_RETURN_REPRICING' if best else None),
                'historical_qualification_id':hb['historical_qualification_id'] if choose_r4 else None,
                'historical_sample_sha256':hb['historical_sample_sha256'] if choose_r4 else None,
                'expected_current_return':metrics if choose_r4 else None,
                'r4_eligible_edges_at_quote':len(r4_valid),
                'r4_qualification_holds':sorted({h for r in hist for h in r.get('holds',[])}),
                'status':'VALIDATED_EDGE' if best or choose_r4 else ('R4_HISTORICAL_QUALIFICATION_HOLD' if hist else ('NO_VALIDATED_EDGE_REGISTRY' if not certs else 'NO_EXACT_OOS_EDGE_AT_THIS_LINE_BOOK_PRICE')),
                'bet_authority':0}
        by_game[(q['game_id'],q['market'])].append(record)
        candidates[q['game_id']].append(record)
    selected=[];blocked=0;board_id_counts=Counter(s(r.get('Game_ID') or r.get('game_id')) for r in board)
    for _,group in by_game.items():
        valid=[r for r in group if r['status']=='VALIDATED_EDGE']
        sides={r['side'] for r in valid}
        # Either side of the spread/ML, or Over vs Under, vetoes both.
        if len(sides)>1:
            blocked+=len(valid)
            for r in valid:r['status']='CERTIFIED_OPPOSING_SIDE_VETO'
            continue
        if not valid:continue
        best=max(valid,key=lambda r:(r['validated_roi_lower'],r['validated_roi']))
        selected.append(best)
    selected.sort(key=lambda r:(r['validated_roi_lower'],r['validated_roi']),reverse=True)
    authorized=[];authorized_game_ids=set()
    authority_on=allow_authority and s(os.getenv('NCAAF_V55_BET_AUTHORITY_MODE','OFF')).upper()=='ON'
    for rec in selected:
        if not authority_on:
            rec['status']='BETTING_AUTHORITY_EMERGENCY_OFF';continue
        if board_id_counts[rec['game_id']]!=1:
            rec['status']='NONUNIQUE_OR_ABSENT_CANONICAL_BOARD_GAME';continue
        if rec.get('validation_basis')=='R4_AUDITED_HISTORICAL_EXPECTED_CURRENT_RETURN' and not r4_authority_ready:
            rec['status']='R4_READER_POLICY_NOT_CONFIRMED';continue
        if rec['market']!='spreads' and os.getenv('NCAAF_V55_MARKET_AWARE_UI_READY','OFF').upper()!='ON':
            rec['status']='MARKET_AWARE_DASHBOARD_RENDERER_NOT_CONFIRMED';continue
        if rec['game_id'] in authorized_game_ids:
            rec['status']='ONE_AUTHORIZED_MARKET_PER_GAME';continue
        if len(authorized)>=max_bets:
            rec['status']='WAGER_CAP_EXCEEDED';continue
        authorized_game_ids.add(rec['game_id'])
        rec['bet_authority']=1;rec['status']='STRONG BET' if rec['qualified_independent_families']>=2 else 'BET'
        authorized.append(rec)
    r4_authorized=any(c.get('validation_basis')=='R4_AUDITED_HISTORICAL_EXPECTED_CURRENT_RETURN' for c in authorized)
    snapshot_policy=V55_R4_POLICY if r4_authorized else POLICY
    snapshot_policy_status=V55_R4_POLICY_STATUS if r4_authorized else POLICY_STATUS
    out=[]
    for raw in board:
        r=dict(raw);gid=s(r.get('Game_ID') or r.get('game_id'))
        cands=candidates.get(gid,[])
        h=s(r.get('Home_Team') or r.get('Home_Team_Norm'))
        a=s(r.get('Away_Team') or r.get('Away_Team_Norm'))
        if not h or not a:
            if ' @ ' in s(r.get('Matchup')):a,h=s(r.get('Matchup')).split(' @ ',1)
        # Selected_Team is overwritten during two-sided scanning and cannot
        # establish CORE origin. Only the original pre-scan research field can.
        core=s(r.get('V55_Research_Selected_Team') or r.get('CORE_Selected_Team'))
        for c in cands:
            c['team']=(h if c['side']=='HOME' else a if c['side']=='AWAY' else c['side'])
            c['core_reference_team']=core
            c['opposes_core']=c['market'] in ('spreads','h2h') and slug(core) in (slug(h),slug(a)) and slug(c['team'])!=slug(core)
            c['hold']=None if c['bet_authority'] else c['status']
        chosen=next((x for x in authorized if x['game_id']==gid),None)
        r.update({'V55_Selected_Market':chosen['market'] if chosen else None,
                  'V55_Unified_Research_State':'LIVE_CANDIDATES_PRESENT' if cands else 'NO_LIVE_CANDIDATE',
                  'V55_Bet_Authority':int(bool(chosen)),'V55_Bet_Decision':chosen['status'] if chosen else ('CANDIDATE' if cands else 'PASS'),
                  'V55_Authority_State':snapshot_policy_status if chosen else None,
                  'V55_Authority_Policy_Id':snapshot_policy if chosen else None,
                  'V55_Authority_Hold_Reason':None if chosen else ('R4_NO_AUTHORIZED_CURRENT_EDGE' if any(c.get('r4_qualification_holds') or c.get('r4_eligible_edges_at_quote') for c in cands) else ('NO_VALIDATED_EDGE_REGISTRY' if not certs else 'NO_MATCHED_VALIDATED_ROI_EDGE')),
                  'V55_Unified_Candidates_JSON':json.dumps(cands,sort_keys=True,allow_nan=False),
                  'V55_Unified_Brains_Seen':'|'.join(sorted({f for c in cands for f in c['origins']})),
                  'V55_Validated_Edge_Lower_ROI':chosen['validated_roi_lower'] if chosen else None,
                  'V55_Validated_Edge_ROI':chosen['validated_roi'] if chosen else None,
                  'V55_Validated_Edge_Certificate_ID':chosen['certificate_id'] if chosen else None,
                  'V55_Policy_EV':chosen['validated_roi'] if chosen else None,
                  'V55_Policy_Win_Prob':(chosen.get('expected_current_return') or {}).get('win_probability') if chosen else None,
                  'V55_Policy_Push_Prob':(chosen.get('expected_current_return') or {}).get('push_probability') if chosen else None,
                  'V55_Policy_Lose_Prob':(chosen.get('expected_current_return') or {}).get('lose_probability') if chosen else None,
                  'V55_Edge_Validation_Basis':chosen.get('validation_basis') if chosen else None,
                  'V55_Historical_Qualification_ID':chosen.get('historical_qualification_id') if chosen else None,
                  'Confirm_Count':chosen['qualified_independent_families'] if chosen else 0,
                  'Confirm_Families':'|'.join(chosen['qualified_family_keys']) if chosen else None,
                  'Oppose_Families':None, 'Oppose_Count':0})
        if chosen:
            r['Selected_Team']=chosen['team'];r['V55_Research_Selected_Side']=chosen['side']
            r['Backend_Quote_Book']=chosen['price_book'];r['Backend_Quote_Timestamp']=chosen['quote_utc']
            r['V55_Authority_Quote_Age_Basis_UTC']=chosen['oldest_pair_quote_observed_at_utc']
            r['Current_Spread']=chosen['price_spread'];r['Odds_American']=chosen['price_odds']
            r['Quote_State']='FRESH_VERIFIED_SELECTED_SIDE_BACKEND_'+chosen['market'].upper()
            r['V55_Bet_Key']=sha((gid,chosen['market'],chosen['side']))[:28]
            r['V55_Qualified_Evidence_Detail_JSON']=json.dumps(chosen['qualified_family_keys'])
            r['V55_Independent_Support_Keys']='|'.join(chosen['qualified_family_keys'])
            r['V55_Active_System_Names']='|'.join(chosen['system_ids'])
        out.append(r)
    audit={'status':'COMPLETE_V55_INDEPENDENT_WEEKLY_SHADOW','production_v1_probabilities_used':False,
           'v55_authority_policy_id':snapshot_policy,'v55_authority_policy_status':snapshot_policy_status,
           'v55_authority_probability_basis':V55_R4_PROBABILITY_BASIS if r4_authorized else 'NOT_USED__VALIDATED_OUT_OF_SAMPLE_BETTING_RETURNS',
           'v55_r4_reader_policy_ready':bool(r4_authority_ready),
           'v55_r4_historical_candidate_rows':sum(len(x) for x in r4_by_quote.values()),
           'v55_r4_qualified_edges_at_paired_quotes':sum(c.get('r4_eligible_edges_at_quote',0) for x in candidates.values() for c in x),
           'v55_r4_authorized_bet_rows':sum(c.get('validation_basis')=='R4_AUDITED_HISTORICAL_EXPECTED_CURRENT_RETURN' for c in authorized),
           'v55_bet_authority':int(bool(authorized)), 'v55_authorized_bet_rows':len(authorized),
           'v55_strong_bet_rows':sum(c['status']=='STRONG BET' for c in authorized),
           'v55_candidate_rows':sum(len(x) for x in candidates.values()),
           'v55_validated_edge_certificates':len(certs),'v55_unified_candidate_sides':sum(len(x) for x in candidates.values()),
           'v55_unified_live_research_by_brain':dict(Counter(f for x in candidates.values() for c in x for f in c['origins'])),
           'v55_decision_ladder':'ANY_BRAIN__LEGACY_ROI_OR_R4_REVIEWED_HISTORY__EXACT_LIVE_PRICE__CONFLICT_VETO' if r4_by_quote else 'ANY_BRAIN__EXACT_MARKET_BOOK_LINE_OOS_ROI__CONFLICT_VETO__PRICE',
           'v55_authority_evaluable':len(selected),'v55_conflict_veto_rows':blocked,
           'v55_rejected_quote_pairs':rejected_quotes,'v55_live_signal_rejections':rej_signals,
           'v55_definition_mismatch_holds':dict(match_errors),'v55_policy_status':'VALIDATED_EDGE_BETS_PUBLISHED' if authorized else 'NO_AUTHORIZED_BETS',
           'v55_automatic_wager_execution':False,'publication_status':'CURRENT_MARKET',
           'engine':'ncaaf_v55_backend.py','published_at_utc':at.isoformat()}
    return out,audit

def read_rows(path):
    if not path:raise ValueError('EMPTY_SOURCE_RECORDS_URI')
    if path.startswith('bq://'):
        import re
        name=path[5:]
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*\.[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*',name):
            raise ValueError('INVALID_BQ_SOURCE_TABLE_ID')
        from google.cloud import bigquery
        return [dict(row.items()) for row in bigquery.Client(project='sharplogger').query(
            'SELECT * FROM `'+name+'` LIMIT 100000').result()]
    if path.startswith('gs://'):
        from google.cloud import storage
        b,p=path[5:].split('/',1);content=storage.Client().bucket(b).blob(p).download_as_bytes()
    else:content=Path(path).read_bytes()
    text=content.decode('utf-8-sig').strip()
    if path.lower().endswith('.csv'):return list(csv.DictReader(io.StringIO(text)))
    return json.loads(text) if text.startswith('[') else [json.loads(line) for line in text.splitlines() if line.strip()]

def read_registry(path):
    if not path:return None
    if path.startswith('gs://'):
        from google.cloud import storage
        b,p=path[5:].split('/',1);return json.loads(storage.Client().bucket(b).blob(p).download_as_text())
    return json.loads(Path(path).read_text())

def write_json(path,doc):
    content=json.dumps(doc,sort_keys=True,indent=2,allow_nan=False,default=str)+'\n'
    if path.startswith('gs://'):
        from google.cloud import storage
        b,p=path[5:].split('/',1);storage.Client().bucket(b).blob(p).upload_from_string(content,content_type='application/json')
    else:Path(path).write_text(content)

def publish_snapshot(rows,audit,*,client=None,table='sharplogger.sharp_data.ncaaf_v55_live_board'):
    """Exactly one DATA/COMPLETE snapshot. No UI-side recalculation.

    Existing reader's _verify_audit accepts this format for research-only rows;
    the authorized policy ID must match the installed reader before any BET.
    """
    from ncaaf_v55_board import _verify_authorized_rows
    _verify_authorized_rows(pd.DataFrame(rows),audit)
    body=json.dumps(rows,separators=(',',':'),allow_nan=False,default=str)
    digest=hashlib.sha256(body.encode()).hexdigest();snapshot=uuid.uuid4().hex
    created=datetime.now(timezone.utc).isoformat()
    records=[{'snapshot_id':snapshot,'published_at':created,'record_kind':'DATA',
              'payload_json':body,'audit_json':None,'row_count':len(rows),'payload_sha256':digest,'publication_type':'MARKET_REFRESH'},
             {'snapshot_id':snapshot,'published_at':created,'record_kind':'COMPLETE',
              'payload_json':None,'audit_json':json.dumps(audit,allow_nan=False,sort_keys=True),
              'row_count':len(rows),'payload_sha256':digest,'publication_type':'MARKET_REFRESH'}]
    published_policy=audit.get('v55_authority_policy_id')
    if audit.get('v55_bet_authority'):
        if published_policy not in (POLICY,V55_R4_POLICY):raise RuntimeError('INVALID_LIVE_AUTHORITY_POLICY')
        if published_policy==V55_R4_POLICY and (not _v55_r4_reader_ready() or
                audit.get('v55_authority_probability_basis')!=V55_R4_PROBABILITY_BASIS):
            raise RuntimeError('R4_READER_POLICY_NOT_CONFIRMED')
    # Operational bet kill switch: fail-closed even in LIVE publication mode.
    # A true certification is not equivalent to authorization to place bets.
    authorized_switch=os.environ.get('NCAAF_V55_BET_AUTHORITY_MODE','OFF').upper()=='ON'
    if not authorized_switch and any(r.get('V55_Bet_Authority') for r in rows):
        raise RuntimeError('BET_AUTHORITY_KILL_SWITCH_OFF__WOULD_PUBLISH_BET')
    # Prevent an H2H/totals action from reaching an old spread-only UI.
    # Enable only AFTER ncaaf_v55_dashboard_route_v3.py (market-aware ROI
    # renderer) has been deployed and tested in the actual Streamlit app.
    non_spread=[r for r in rows if r.get('V55_Bet_Authority') and r.get('V55_Selected_Market')!='spreads']
    if non_spread and os.getenv('NCAAF_V55_MARKET_AWARE_UI_READY','OFF').upper()!='ON':
        raise RuntimeError('MARKET_AWARE_DASHBOARD_RENDERER_NOT_CONFIRMED')
    # Verify every authorized game has an exact matching published side event.
    for row in rows:
        if not row.get('V55_Bet_Authority'):continue
        chosen_market=market(row.get('V55_Selected_Market'))
        selected_side=s(row.get('V55_Research_Selected_Side')).upper()
        if (chosen_market not in ('spreads','h2h','totals') or
            selected_side not in (('OVER','UNDER') if chosen_market=='totals' else ('HOME','AWAY')) or
            s(row.get('V55_Authority_Policy_Id'))!=published_policy or
            s(row.get('V55_Bet_Decision')) not in ('BET','STRONG BET') or
            not s(row.get('V55_Validated_Edge_Certificate_ID'))):
            raise RuntimeError('AUTHORIZED_MARKET_SIDE_POLICY_MISMATCH')
        candidate_records=json.loads(row.get('V55_Unified_Candidates_JSON') or '[]')
        matches=[c for c in candidate_records if c.get('bet_authority') and
                 market(c.get('market'))==chosen_market and
                 s(c.get('side')).upper()==selected_side and
                 s(c.get('certificate_id'))==s(row.get('V55_Validated_Edge_Certificate_ID')) and
                 s(c.get('price_book')).lower()==s(row.get('Backend_Quote_Book')).lower()]
        if len(matches)!=1:raise RuntimeError('AUTHORIZED_BET_MISSING_CANONICAL_CANDIDATE')
        c=matches[0]
        if num(c.get('price_odds'))!=num(row.get('Odds_American')):
            raise RuntimeError('AUTHORIZED_BET_ODDS_MISMATCH')
        if chosen_market!='h2h' and num(c.get('price_spread'))!=num(row.get('Current_Spread')):
            raise RuntimeError('AUTHORIZED_BET_LINE_MISMATCH')
    from google.cloud import bigquery
    bq=client or bigquery.Client(project='sharplogger')
    errors=bq.insert_rows_json(table,[records[0]],row_ids=[snapshot+':DATA'])
    if errors:raise RuntimeError('BQ_DATA_WRITE_ERROR:'+str(errors)[:300])
    check=list(bq.query('SELECT payload_sha256 FROM `'+table+'` WHERE snapshot_id=@sid AND record_kind="DATA"',
        job_config=bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter('sid','STRING',snapshot)])).result())
    if len(check)!=1 or check[0].payload_sha256!=digest:raise RuntimeError('BQ_DATA_NOT_READABLE')
    errors=bq.insert_rows_json(table,[records[1]],row_ids=[snapshot+':COMPLETE'])
    if errors:raise RuntimeError('BQ_COMPLETE_WRITE_ERROR:'+str(errors)[:300])
    return {'snapshot_id':snapshot,'status':'PASS','rows':len(rows),'authorized':int(audit.get('v55_authorized_bet_rows',0))}

def canonicalize_live_signal_game_ids(events,board):
    """Use existing exact stable game IDs, never fuzzy names or final scores.

    The previous Stage1 crosswalk is historical and cannot make an unverified
    current producer game ID a CFBD ID. For live observations accept only an
    exact canonical Game_ID or an explicit matching named ID in both records.
    """
    aliases=('CFBD_Game_ID','cfbd_game_id','ESPN_Game_ID','espn_game_id',
             'Canonical_Game_ID','canonical_game_id','Source_Game_ID','source_game_id')
    b=list(board.to_dict('records') if hasattr(board,'to_dict') else board)
    index={};ambiguous=set();canonical=set();by_canonical={}
    for row in b:
        gid=s(row.get('Game_ID') or row.get('game_id'))
        if not gid:continue
        canonical.add(gid);by_canonical[gid]=row
        for field in aliases:
            v=s(row.get(field))
            if not v:continue
            key=(field,v)
            if key in index and index[key]!=gid:ambiguous.add(key)
            index[key]=gid
    result=[];holds=Counter();per_family=Counter();matched=Counter();games=defaultdict(set)
    for item in events:
        if not isinstance(item,dict):holds['BAD_SIGNAL_ROW']+=1;continue
        fam=family(item.get('source_family') or item.get('Source_Family'))
        per_family[fam]+=1
        gid=s(item.get('game_id') or item.get('Game_ID'))
        if gid not in canonical:
            available=set()
            for field in aliases:
                v=s(item.get(field))
                if not v:continue
                k=(field,v)
                if k in ambiguous:
                    holds['AMBIGUOUS_EXACT_ID_ALIAS']+=1;continue
                if k in index:available.add(index[k])
            if len(available)!=1:
                holds['NO_UNIQUE_EXACT_LIVE_GAME_ID']+=1
                continue
            gid=next(iter(available))
        src_kick=clock(item.get('kickoff_utc') or item.get('Game_Start_UTC'))
        board_kick=clock(by_canonical[gid].get('Game_Start_UTC') or by_canonical[gid].get('kickoff_utc'))
        if src_kick and board_kick and abs((src_kick-board_kick).total_seconds())>15*60:
            holds['CANONICAL_ID_KICKOFF_CONFLICT']+=1;continue
        copy=dict(item);copy['game_id']=gid;copy['Game_ID']=gid
        result.append(copy);matched[fam]+=1;games[fam].add(gid)
    audit={'all_seven_expected':sorted(BRAINS),
           'by_family_input':dict(per_family),
           'by_family_matched':{fam:matched[fam] for fam in sorted(BRAINS)},
           'by_family_distinct_games':{fam:len(games[fam]) for fam in sorted(BRAINS)},
           'unmatched_reasons':dict(holds),
           'missing_live_families':sorted(BRAINS-set(matched)),
           'canonical_board_games':len(canonical),
           'matched_signal_rows':len(result)}
    return result,audit


def _v55_live_id(value):
    """Normalize BQ INT64 IDs and blank pandas values without fuzzy aliases."""
    if value is None:return ''
    if isinstance(value,float) and not math.isfinite(value):return ''
    raw=s(value)
    if raw.lower() in ('nan','none','null','nat','<na>'):return ''
    if raw.endswith('.0') and raw[:-2].isdigit():return raw[:-2]
    return raw



# Scope-limited aliases for 2026 CFBD game-side prior-feature identity.
# These are verified SAME-SCHOOL representations; NO fuzzy/substring joins.
# Do not apply this mapping to sportsbook quote provenance or signal authority.
def _v55_cfbd_school_key(value):
    import unicodedata
    raw=unicodedata.normalize('NFKD',s(value).lower())
    key=''.join(ch for ch in raw if ch.isalnum() and not unicodedata.combining(ch))
    explicit={
        'olemississippi':'olemiss',
        'southernmississippi':'southernmiss',
        'northcarolinastate':'ncstate',
        'texasaandm':'texasam',
    }
    return explicit.get(key,key)

def _v55_board_fixture_identity(row):
    """Read verified board ID/ordered teams/kickoff, or exact 'AWAY @ HOME'.

    The existing published weekly board can contain Matchup without separate
    Home_Team/Away_Team. Never infer sides from 'vs', a selected team, or odds.
    """
    board_id=_v55_live_id(row.get('Game_ID') or row.get('game_id'))
    home=_v55_cfbd_school_key(row.get('Home_Team') or row.get('Home_Team_Norm'))
    away=_v55_cfbd_school_key(row.get('Away_Team') or row.get('Away_Team_Norm'))
    method='EXPLICIT_HOME_AWAY'
    if not home or not away:
        matchup=s(row.get('Matchup') or row.get('matchup'))
        if matchup.count('@')==1:
            raw_away,raw_home=(v.strip() for v in matchup.split('@',1))
            if raw_away and raw_home:
                parsed_home,parsed_away=_v55_cfbd_school_key(raw_home),_v55_cfbd_school_key(raw_away)
                if parsed_home and parsed_away and parsed_home!=parsed_away:
                    if (not home or home==parsed_home) and (not away or away==parsed_away):
                        home,away=parsed_home,parsed_away
                        method='EXACT_MATCHUP_AWAY_AT_HOME'
    kickoff_field=next((k for k in ('Game_Start_UTC','kickoff_utc','Kickoff_UTC','Commence_Time_UTC','Game_Date')
                        if row.get(k) is not None and s(row.get(k)) not in ('','nan','NaT','None')),None)
    kick=clock(row.get(kickoff_field)) if kickoff_field else None
    return board_id,home,away,kick,method,kickoff_field


def _v55_r26f_conference_streak_snapshot(home, away):
    """Verify the new loader contract without inventing old feature vintage."""
    if any(num(r.get('CFBD_Conference_Streak_Recipe_V2'))!=1 for r in (home,away)):
        return 'LEGACY_OR_UNVERIFIED_STREAK_RECIPE'
    field='CFBD_Conference_Game_Streak_Prior'
    for row,opponent in ((home,away),(away,home)):
        a=num(row.get(field)); n=num(row.get('CFBD_Conference_Games_Prior'))
        mirror=num(row.get('CFBD_Opp_Conference_Game_Streak_Prior'))
        if a is None or n is None or not 0<=a<=n or a!=int(a) or mirror!=num(opponent.get(field)):
            return 'HOLD_R26F_INVALID_OR_UNPAIRED_STREAK'
    return 'PASS_R26F_CORRECTED_STREAK_SNAPSHOT'


def build_live_cfbd_feature_snapshots(board_rows, cfbd_rows, required_features, *, now=None):
    """Build live HOME-AWAY model inputs from 2026 CFBD prior-team rows.

    The existing CFBD miner table has Game_ID, Team_Key, Is_Home,
    Game_Date, Season, Week and *_Prior features, but NO capture timestamp.
    An observed prekick read produces a NEW shadow snapshot; this does NOT
    certify a vintage of a historical observation or permit bet authority.

    Identity: first exact CFBD game ID (if available), otherwise UNIQUE
    ordered home/away team keys + kickoff within 15 minutes. Never use
    approximate names or ambiguous fixture matches.
    """
    now=clock(now or datetime.now(timezone.utc))
    if now is None:raise ValueError('NOW_MUST_BE_TIMEZONE_AWARE')
    holds=Counter();out=[];seen_board={};groups=defaultdict(list)
    verified_placeholder_hints={}
    verified_placeholder_links=0;past_source_placeholder_links=0
    conflict_types=Counter();conflict_examples=[]
    board_methods=Counter();board_kickoff_fields=Counter()
    board_input_fields=set()
    priors=sorted({name[len('CFBD_DIFF_'):] for name in required_features
                   if name.startswith('CFBD_DIFF_') and name.endswith('_Prior')})
    # Project every verified numeric team prior supplied by the forward
    # reader to Miner. The ML feature vector still uses the requested fields.
    cfbd_rows=list(cfbd_rows)
    available_priors=sorted({key for r in cfbd_rows if isinstance(r,dict) for key in r
                             if key.endswith('_Prior') or key in V55_MINER_PREGAME_FIELDS
                             or key in V55_MINER_MATCHUP_INPUTS or key in V55_MINER_ADDITIONAL_PRIORS
                             or key in V55_MINER_PREGAME_LABELS})
    exact_fields=V55_MINER_PREGAME_FIELDS & set(available_priors)
    exact_field_coverage=Counter()
    for r in board_rows:
        if not isinstance(r,dict):holds['INVALID_BOARD_ROW']+=1;continue
        board_input_fields.update(r.keys())
        board_id,home,away,kick,method,kick_field=_v55_board_fixture_identity(r)
        if not board_id:holds['BOARD_MISSING_GAME_ID']+=1;continue
        if not home or not away or home==away:holds['BOARD_MISSING_HOME_AWAY_TEAM_IDENTITY']+=1;continue
        if not kick:holds['BOARD_MISSING_OR_UNZONED_KICKOFF']+=1;continue
        if kick<=now:holds['BOARD_KICKOFF_NOT_FUTURE']+=1;continue
        board_methods[method]+=1
        board_kickoff_fields[kick_field]+=1
        cfbd_id=_v55_live_id(r.get('CFBD_Game_ID') or r.get('cfbd_game_id'))
        # Board pricing may have replaced CFBD's unknown midnight kickoff
        # with an independently verified, two-sided sportsbook event time.
        # Preserve its ORIGINAL timestamp solely to link the same CFBD
        # game-side prior-feature rows; NEVER use the placeholder as kickoff.
        original=clock(r.get('V55_Original_CFBD_Kickoff_UTC'))
        market_verification=s(r.get('V55_Kickoff_Verification'))
        if original and original!=kick:
            eastern=ZoneInfo('America/New_York')
            original_local=original.astimezone(eastern)
            if ((market_verification=='VERIFIED_TWO_SIDED_SPORTSBOOK_SAME_GAME_DATE'
                    and original_local.date()==kick.astimezone(eastern).date())
                or (market_verification=='VERIFIED_TWO_SIDED_SPORTSBOOK_REPLACED_CFBD_MIDNIGHT_PLACEHOLDER'
                    and abs((original-kick).total_seconds())<=26*3600
                    and original_local.hour==0 and original_local.minute==0)):
                verified_placeholder_hints[board_id]=original
        identity=(home,away,kick,cfbd_id)
        if board_id in seen_board and seen_board[board_id]!=identity:
            holds['CONFLICTING_BOARD_GAME_ID']+=1;seen_board[board_id]=None
        elif board_id not in seen_board:seen_board[board_id]=identity
    for r in cfbd_rows:
        if not isinstance(r,dict):holds['INVALID_CFBD_SOURCE_ROW']+=1;continue
        gid=_v55_live_id(r.get('Game_ID') or r.get('game_id'))
        kick=clock(r.get('Game_Date') or r.get('game_date') or r.get('Game_Start_UTC'))
        season=num(r.get('Season') if 'Season' in r else r.get('season'))
        side=num(r.get('Is_Home') if 'Is_Home' in r else r.get('is_home'))
        name=_v55_cfbd_school_key(r.get('Team_Key') or r.get('team_key'))
        # A CFBD MIDNIGHT SENTINEL may precede the verified sportsbook
        # kickoff on the same date. Admit a bounded source lookback for
        # identity evaluation only; ordinary past games cannot match a
        # future verified board event without the explicit saved hint.
        if (not gid or not kick or kick<=now-timedelta(hours=27)
                or season!=now.year or side not in (0.0,1.0) or not name):
            holds['SOURCE_NOT_CURRENT_FUTURE_TWO_SIDE_RECORD']+=1;continue
        groups[gid].append(r)
    # Only complete, non-duplicated, correctly oriented CFBD fixtures can be
    # candidates. This also prevents one-side rows creating phantom opponents.
    fixtures={};by_teams=defaultdict(list)
    for gid,records in groups.items():
        if len(records)!=2:
            holds['CFBD_GAME_NOT_EXACTLY_TWO_ROWS']+=1;continue
        home_rows=[r for r in records if num(r.get('Is_Home') if 'Is_Home' in r else r.get('is_home'))==1.0]
        away_rows=[r for r in records if num(r.get('Is_Home') if 'Is_Home' in r else r.get('is_home'))==0.0]
        if len(home_rows)!=1 or len(away_rows)!=1:
            holds['CFBD_GAME_HAS_DUPLICATE_OR_MISSING_ORIENTATION']+=1;continue
        hr,ar=home_rows[0],away_rows[0]
        h=_v55_cfbd_school_key(hr.get('Team_Key') or hr.get('team_key'))
        a=_v55_cfbd_school_key(ar.get('Team_Key') or ar.get('team_key'))
        ht=clock(hr.get('Game_Date') or hr.get('game_date') or hr.get('Game_Start_UTC'))
        at=clock(ar.get('Game_Date') or ar.get('game_date') or ar.get('Game_Start_UTC'))
        if not ht or not at or abs((ht-at).total_seconds())>900 or h==a:
            holds['CFBD_GAME_ROLE_OR_DATE_CONFLICT']+=1;continue
        fixtures[gid]=(h,a,ht,hr,ar)
        by_teams[(h,a)].append(gid)
    for board_id,identity in seen_board.items():
        if identity is None:continue
        home,away,kick,cfbd_id=identity
        # The sportsbook board Game_ID and CFBD's numeric Game_ID need not
        # share a namespace. Prefer a true explicitly mapped CFBD_Game_ID;
        # otherwise fall back to exact two-team and kickoff identity.
        ids=[cfbd_id] if cfbd_id else ([board_id] if board_id in fixtures else [])
        if ids:
            candidates=ids;method='EXACT_CFBD_GAME_ID'
        else:
            candidates=[gid for gid in by_teams.get((home,away),[])
                        if abs((fixtures[gid][2]-kick).total_seconds())<=900]
            method='EXACT_TEAM_PAIR_AND_KICKOFF'
            # When IDs have different namespaces, recover only a UNIQUE
            # exact team pair with the original verified CFBD placeholder.
            if not candidates and board_id in verified_placeholder_hints:
                orig=verified_placeholder_hints[board_id]
                candidates=[gid for gid in by_teams.get((home,away),[])
                            if abs((fixtures[gid][2]-orig).total_seconds())<=900]
                method='EXACT_TEAMS_AND_ORIGINAL_CFBD_MIDNIGHT_PLACEHOLDER'
        if len(candidates)!=1:
            holds['NO_UNIQUE_FUTURE_CFBD_FIXTURE' if not candidates else 'AMBIGUOUS_FUTURE_CFBD_FIXTURE']+=1
            continue
        source_id=candidates[0]
        fixture=fixtures.get(source_id)
        if not fixture:
            holds['MAPPED_CFBD_ID_NOT_IN_FORWARD_FEATURE_TABLE']+=1;continue
        h,a,cfbd_kick,hr,ar=fixture
        source_kickoff_gap=abs((cfbd_kick-kick).total_seconds())
        if h!=home or a!=away:
            holds['CFBD_FIXTURE_TEAM_OR_KICKOFF_CONFLICT']+=1
            conflict_types['EXACT_CFBD_GAME_ID_HOME_AWAY_NAME_MISMATCH']+=1
            if len(conflict_examples)<12:conflict_examples.append({
                'board_game_id':board_id,'cfbd_game_id':source_id,
                'board_teams':away+' @ '+home,'source_teams':a+' @ '+h,
                'market_kickoff_utc':kick.isoformat(),
                'source_game_date_utc':cfbd_kick.isoformat(),
                'reason':'HOME_AWAY_NAME_MISMATCH'})
            continue
        if source_kickoff_gap>900:
            orig=verified_placeholder_hints.get(board_id)
            if orig and abs((cfbd_kick-orig).total_seconds())<=900:
                # Both teams and original CFBD timestamp match exactly;
                # actual event kickoff remains the VERIFIED market time.
                verified_placeholder_links+=1
                if cfbd_kick<=now:past_source_placeholder_links+=1
                method+='__VERIFIED_MARKET_KICKOFF_CFBD_PLACEHOLDER_LINK'
            else:
                holds['CFBD_FIXTURE_TEAM_OR_KICKOFF_CONFLICT']+=1
                conflict_types['KICKOFF_CONFLICT_NO_VERIFIED_ORIGINAL_MATCH']+=1
                if len(conflict_examples)<12:conflict_examples.append({
                    'board_game_id':board_id,'cfbd_game_id':source_id,
                    'board_teams':away+' @ '+home,
                    'market_kickoff_utc':kick.isoformat(),
                    'source_game_date_utc':cfbd_kick.isoformat(),
                    'original_cfbd_hint_utc':orig.isoformat() if orig else None,
                    'reason':'KICKOFF_CONFLICT_NO_VERIFIED_ORIGINAL_MATCH'})
                continue
        missing=[c for c in priors if c not in hr or c not in ar]
        if missing:
            holds['MISSING_REQUIRED_CFBD_PRIOR_COLUMNS']+=1;continue
        # A row with a true feature timestamp must still be pregame. A table
        # without capture timestamps is usable for NEW forward shadow reads
        # only; never backdate it or claim historic/vintage certification.
        supplied_times=[clock(r.get('feature_asof_utc') or r.get('Feature_AsOf_UTC')) for r in (hr,ar)]
        if any((r.get('feature_asof_utc') or r.get('Feature_AsOf_UTC')) for r in (hr,ar)):
            if not all(t is not None and t<=now and t<kick for t in supplied_times):
                holds['INVALID_EXPLICIT_FEATURE_CAPTURE_TIMESTAMP']+=1;continue
            snapshot_time=max(supplied_times)
            vintage_verified=True
        else:
            snapshot_time=now
            vintage_verified=False
        features={}
        for c in priors:
            hv=num(hr[c]);av=num(ar[c]);features['CFBD_DIFF_'+c]=(hv-av if hv is not None and av is not None else float('nan'))
        if not (any(math.isfinite(v) for v in features.values()) or
                any(num(hr.get(c)) is not None for c in available_priors if c not in priors)):
            holds['NO_NUMERIC_PREGAME_PRIORS']+=1;continue
        exact_field_coverage.update(c for c in exact_fields if num(hr.get(c)) is not None)
        out.append({'game_id':board_id,'cfbd_game_id':source_id,
                    'Home_Team':home,'Away_Team':away,'Season':int(now.year),'kickoff_utc':kick.isoformat(),
                    'feature_asof_utc':snapshot_time.isoformat(),
                    'feature_read_at_utc':now.isoformat(),
                    'cfbd_game_date_utc':cfbd_kick.isoformat(),
                    'verified_sportsbook_kickoff_utc':kick.isoformat(),
                    'core_features':features,
                    'r26f_conference_streak_snapshot':_v55_r26f_conference_streak_snapshot(hr,ar),
                    # Preserve exact independently oriented team priors for the
                    # full-history Miner V5 (ML sees only aggregate differences).
                    'team_side_features':{
                        'HOME':{c:hr.get(c) for c in available_priors},
                        'AWAY':{c:ar.get(c) for c in available_priors}},
                    'source':'EXISTING_CFBD_MINER_PREKICK_PRIORS_READ_TIME_SHADOW',
                    'identity_match_method':method,
                    'feature_vintage_verified':vintage_verified,
                    'bet_authority':0})
    return out,{'status':'PREGAME_CFBD_FEATURES_BUILT_SHADOW' if out else 'HOLD_NO_VERIFIED_FORWARD_FEATURES',
                'board_games':len(seen_board),'board_rows_examined':len(board_rows),
                'board_identity_methods':dict(board_methods),
                'board_kickoff_fields':dict(board_kickoff_fields),
                'board_identity_fields_present':sorted(board_input_fields.intersection({
                    'Game_ID','game_id','Matchup','matchup','Home_Team','Away_Team',
                    'Home_Team_Norm','Away_Team_Norm','Game_Start_UTC','kickoff_utc',
                    'Kickoff_UTC','Commence_Time_UTC','Game_Date','CFBD_Game_ID'})),
                'source_rows':len(cfbd_rows),
                'future_source_fixture_groups':len(fixtures),
                'feature_games':len(out),'prior_columns_required':len(priors),
                'miner_exact_pregame_field_coverage':{
                    c:{'present_in_forward_rows':c in exact_fields,
                       'matched_games_with_home_value':exact_field_coverage[c]}
                    for c in sorted(V55_MINER_PREGAME_FIELDS)},
                'verified_market_placeholder_links':verified_placeholder_links,
                'past_cfbd_placeholder_date_links':past_source_placeholder_links,
                'cfbd_school_alias_version':'V55_CFBD_EXPLICIT_SCHOOL_ALIAS_20261110',
                'cfbd_conflict_types':dict(conflict_types),
                'cfbd_conflict_examples':conflict_examples,
                'capture_timestamp_available':any(r.get('feature_vintage_verified') for r in out),
                'read_time_only_snapshots':sum(not r['feature_vintage_verified'] for r in out),
                'r26f_conference_streak_snapshots':dict(Counter(r['r26f_conference_streak_snapshot'] for r in out)),
                'identity_methods':dict(Counter(r['identity_match_method'] for r in out)),
                'holds':dict(holds),'bet_authority':0}


def read_live_cfbd_rows_from_bq(bq_client, table_id, required_features, *,now=None, include_miner_priors=False):
    """Read existing miner prior features only for future 2026 fixtures.

    Game_Date is a KICKOFF, not a feature capture. An un-timestamped source
    may generate a current shadow snapshot only while kickoff is in the
    future. Never use archive/postgame/research tables as a live source.
    """
    import re
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*\.[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*',table_id or ''):
        raise ValueError('INVALID_LIVE_CFBD_TABLE_ID')
    if table_id.lower()!='sharplogger.sharp_data.ncaaf_cfbd_miner_features_v1':
        raise ValueError('LIVE_CFBD_TABLE_NOT_APPROVED_AS_FORWARD_PRIOR_SOURCE')
    table=bq_client.get_table(table_id)
    fields={field.name for field in table.schema}
    required={'Game_ID','Team_Key','Is_Home','Game_Date','Season','Week'}
    if not required.issubset(fields):
        raise ValueError('EXISTING_CFBD_SOURCE_MISSING_GAME_ROLE_OR_KICKOFF_FIELDS:'+str(sorted(required-fields)))
    priors={name[len('CFBD_DIFF_'):] for name in required_features
            if name.startswith('CFBD_DIFF_') and name.endswith('_Prior')}
    if not priors.issubset(fields):
        raise ValueError('LIVE_CFBD_SOURCE_MISSING_MODEL_PRIOR_FIELDS:'+str(sorted(priors-fields)[:12]))
    now=clock(now or datetime.now(timezone.utc))
    if not now:raise ValueError('NOW_MUST_BE_TIMEZONE_AWARE')
    optional=[c for c in ('feature_asof_utc','Feature_AsOf_UTC','Is_Regular_Season',
                          'Season_Type','Game_Type','Season_Stage','CFBD_Conference_Streak_Recipe_V2') if c in fields]
    if include_miner_priors:
        # The ML feature schema is only a subset of the published Miner's
        # inputs. Read available numeric priors from the approved source.
        priors.update(f.name for f in table.schema
                      if (f.name.endswith('_Prior') or f.name in V55_MINER_PREGAME_FIELDS
                          or f.name in V55_MINER_MATCHUP_INPUTS or f.name in V55_MINER_ADDITIONAL_PRIORS)
                      and f.field_type.upper() in
                      ('FLOAT','FLOAT64','INTEGER','INT64','NUMERIC','BIGNUMERIC','BOOLEAN','BOOL'))
        optional.extend(sorted(V55_MINER_PREGAME_LABELS & fields))
    wanted=['Game_ID','Team_Key','Is_Home','Game_Date','Season','Week']+optional+sorted(priors)
    sql=('SELECT '+','.join('`'+c+'`' for c in wanted)+f' FROM `{table_id}` '
         # Include a bounded earlier CFBD midnight sentinel so an actual
         # future market kickoff later the same day can be verified.
         'WHERE `Season` = @season AND `Game_Date` > TIMESTAMP_SUB(@now, INTERVAL 27 HOUR) '
         'AND `Game_Date` <= TIMESTAMP_ADD(@now, INTERVAL 45 DAY) LIMIT 10000')
    from google.cloud import bigquery
    config=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter('season','INT64',now.year),
        bigquery.ScalarQueryParameter('now','TIMESTAMP',now)])
    rows=[dict(row.items()) for row in bq_client.query(sql,job_config=config).result()]
    # Wyoming Athletics moved this game to Friday, November 20 at 7 p.m. MST.
    # Match the exact stale CFBD fixture on both sides and preserve its ID.
    if now.year==2026:
        stale_kickoff=datetime(2026,11,22,2,tzinfo=timezone.utc)
        official_kickoff=datetime(2026,11,21,2,tzinfo=timezone.utc)
        candidates=defaultdict(list)
        for row in rows:
            gid=_v55_live_id(row.get('Game_ID'))
            if gid and clock(row.get('Game_Date'))==stale_kickoff:
                candidates[gid].append(row)
        matches=[pair for pair in candidates.values() if len(pair)==2 and
            {(_v55_cfbd_school_key(r.get('Team_Key')),num(r.get('Is_Home')))
             for r in pair}=={('wyoming',1.0),('newmexico',0.0)}]
        if len(matches)==1:
            pair=matches[0]
            gid=_v55_live_id(pair[0].get('Game_ID'))
            if sum(_v55_live_id(row.get('Game_ID'))==gid for row in rows)==2:
                for row in pair:
                    row['Original_Game_Date']=row['Game_Date']
                    row['Game_Date']=official_kickoff
    return rows


def read_original_live_signals_from_bq(bq_client,table_id,*,now=None):
    """Read recorded prekick directional events, not reconstructed picks."""
    import re
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*\.[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*',table_id or ''):
        raise ValueError('INVALID_LIVE_SIGNAL_TABLE_ID')
    if any(word in table_id.lower() for word in ('postgame','archive','research')):
        raise ValueError('HISTORICAL_SIGNAL_TABLE_FORBIDDEN_AS_LIVE_INPUT')
    fields={field.name for field in bq_client.get_table(table_id).schema}
    required={'game_id','market','side','source_family','signal_observed_at_utc','kickoff_utc'}
    if not required.issubset(fields):
        raise ValueError('LIVE_SIGNAL_TABLE_MISSING_CAPTURE_SCHEMA:'+str(sorted(required-fields)))
    now=now or datetime.now(timezone.utc)
    sql=(f'SELECT * FROM `{table_id}` '
         'WHERE signal_observed_at_utc >= TIMESTAMP_SUB(@now, INTERVAL 14 DAY) '
         'AND signal_observed_at_utc <= @now '
         'AND kickoff_utc > @now LIMIT 10000')
    from google.cloud import bigquery
    config=bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter('now','TIMESTAMP',now)])
    return [dict(row.items()) for row in bq_client.query(sql,job_config=config).result()]



# Unified live signal ingestion: original observations ONLY. This is a source
# connector, not a seventh competing decision/prediction engine.
SEVEN_BRAIN_MANIFEST_SCHEMA='NCAAF_V55_SEVEN_BRAIN_LIVE_SOURCES_V1'
V55_DEFAULT_LIVE_MANIFEST_KEY='research/ncaaf/v55/live/seven_brain_sources_verified_auto_v1.json'

def read_seven_brain_signal_sources(manifest_uri, bq_client, *, now=None, storage_client=None):
    """Read every configured brain's original directional observations.

    Individual brains may originate with no CORE selection. Missing families
    are disclosed but do not veto other legitimate origins. A source failure
    is a HOLD; historical replay/ML shadow documents are never interpreted as
    live observations. The source manifest must itself be explicitly supplied.
    """
    at=now or datetime.now(timezone.utc)
    if storage_client is not None and manifest_uri.startswith('gs://'):
        manifest_bucket,manifest_key=manifest_uri[5:].split('/',1)
        manifest=json.loads(storage_client.bucket(manifest_bucket).blob(manifest_key).download_as_bytes())
    else:
        manifest=read_registry(manifest_uri)
    if not isinstance(manifest,dict) or manifest.get('schema')!=SEVEN_BRAIN_MANIFEST_SCHEMA:
        raise ValueError('INVALID_SEVEN_BRAIN_SOURCE_MANIFEST_SCHEMA')
    sources=manifest.get('sources')
    if not isinstance(sources,list) or not sources or len(sources)>25:
        raise ValueError('INVALID_SEVEN_BRAIN_SOURCE_LIST')
    records=[];source_results=[];failures=[];dedup=set()
    by_family=Counter();seen_source=set()
    for j,entry in enumerate(sources):
        if not isinstance(entry,dict):raise ValueError('INVALID_SOURCE_ENTRY_'+str(j))
        fam=family(entry.get('family'))
        uri=s(entry.get('uri'))
        if fam not in BRAINS and fam!='ALL' or not uri.startswith(('gs://','bq://')) or uri in seen_source:
            raise ValueError('UNSAFE_OR_DUPLICATE_BRAIN_SOURCE_'+str(j))
        # Never allow a GCS research-only/replay product to masquerade as a
        # newly observed live prediction; only explicitly named live sources.
        uri_lower=uri.lower()
        if (any(t in uri_lower for t in ('historical','retrospective','postgame','archive',
                'frozen_brain_canonical_events','replay','ml/current_manifest'))
            or ('research/' in uri_lower and '/live/' not in uri_lower)):
            raise ValueError('RESEARCH_ONLY_SOURCE_FORBIDDEN_IN_LIVE_MANIFEST:'+fam)
        seen_source.add(uri)
        try:
            if uri.startswith('bq://'):
                rows=read_original_live_signals_from_bq(bq_client,uri[5:],now=at)
            else:
                if storage_client is not None:
                    source_bucket,source_key=uri[5:].split('/',1)
                    payload=storage_client.bucket(source_bucket).blob(source_key).download_as_bytes()
                    if source_key.lower().endswith('.csv'):
                        rows=list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))
                    else:
                        payload=payload.lstrip()
                        rows=(json.loads(payload) if payload.startswith(b'[') else
                              [json.loads(line) for line in payload.splitlines() if line.strip()])
                else:
                    rows=read_rows(uri)
            if not isinstance(rows,list):raise ValueError('SIGNALS_NOT_A_LIST')
            accepted=0;rejected=Counter()
            for e in rows:
                if not isinstance(e,dict):rejected['INVALID_ROW']+=1;continue
                reported=family(e.get('source_family') or e.get('Source_Family'))
                if reported not in BRAINS or (fam!='ALL' and reported!=fam):
                    rejected['UNEXPECTED_SOURCE_FAMILY']+=1;continue
                gid=s(e.get('game_id') or e.get('Game_ID'))
                sid=s(e.get('system_id') or e.get('Signal_Family') or e.get('Rule_ID'))
                evtime=clock(e.get('signal_observed_at_utc') or e.get('Observed_At_UTC'))
                kickoff=clock(e.get('kickoff_utc') or e.get('Game_Start_UTC'))
                quote_time=clock(e.get('quote_observed_at_utc') or e.get('Observed_Quote_UTC'))
                capture=s(e.get('signal_capture_ref') or e.get('source_capture_ref') or e.get('original_capture_id'))
                if not gid or not sid or not capture or not evtime or not kickoff or not quote_time:
                    rejected['MISSING_ORIGINAL_EVENT_PROVENANCE']+=1;continue
                producer_after_quote=(truth(e.get('prospective_evaluation_after_quote')) and
                    quote_time<=evtime<kickoff and evtime-quote_time<=V55_EXECUTION_QUOTE_MAX_AGE and
                    bool(s(e.get('quote_capture_ref'))) and bool(s(e.get('signal_capture_ref'))))
                if not ((evtime<=quote_time<kickoff) or producer_after_quote) or quote_time>at or evtime>at:
                    rejected['NOT_VERIFIED_PREGAME_CHRONOLOGY']+=1;continue
                if not truth(e.get('direction_verified',e.get('Direction_Verified'))):
                    rejected['DIRECTION_UNVERIFIED']+=1;continue
                dep=s(e.get('evidence_family_key') or e.get('Evidence_Family_Key'))
                def_hash=s(e.get('frozen_definition_sha256') or e.get('Rule_Definition_SHA256')).lower()
                if not dep or len(def_hash)!=64 or any(c not in '0123456789abcdef' for c in def_hash):
                    rejected['MISSING_FROZEN_COMPONENT_IDENTITY']+=1;continue
                emarket=market(e.get('market') or e.get('Market') or 'spreads')
                eside=s(e.get('side') or e.get('Signal_Side')).upper()
                ebook=s(e.get('book') or e.get('Observed_Book'))
                eline=num(e.get('line') if 'line' in e else e.get('Observed_Spread'))
                if emarket not in ('spreads','h2h','totals') or not eside or not ebook or (emarket!='h2h' and eline is None):
                    rejected['MISSING_LIVE_MARKET_SIDE_BOOK_LINE']+=1;continue
                identity=(reported,gid,sid,s(e.get('market') or e.get('Market')),
                          s(e.get('side') or e.get('Signal_Side')),
                          s(e.get('book') or e.get('Observed_Book')).lower(),
                          s(e.get('line') if 'line' in e else e.get('Observed_Spread')),
                          evtime.isoformat(),quote_time.isoformat(),capture)
                if identity in dedup:rejected['DUPLICATE_OBSERVATION']+=1;continue
                dedup.add(identity)
                records.append(dict(e,game_id=gid,source_family=reported,system_id=sid,
                    market=emarket,side=eside.upper(),book=ebook.lower(),line=eline if emarket!='h2h' else None,
                    odds=num(e.get('odds',e.get('Observed_Odds_American'))),
                    kickoff_utc=kickoff.isoformat(),quote_observed_at_utc=quote_time.isoformat(),
                    signal_observed_at_utc=evtime.isoformat(),signal_capture_ref=capture,
                    direction_verified=True,evidence_family_key=dep,frozen_definition_sha256=def_hash))
                accepted+=1;by_family[reported]+=1
            source_results.append({'family':fam,'uri':uri,'source_rows':len(rows),
                                   'accepted_original_events':accepted,'rejected':dict(rejected)})
        except Exception as exc:
            failures.append({'family':fam,'uri':uri,'error':type(exc).__name__+':'+str(exc)[:240]})
    return records,{'status':'PASS' if not failures else 'HOLD_SOURCE_ERRORS',
                    'schema':SEVEN_BRAIN_MANIFEST_SCHEMA,'source_results':source_results,
                    'source_failures':failures,'accepted_events':len(records),
                    'by_family':dict(by_family),
                    'families_without_current_live_events':sorted(BRAINS-set(by_family)),
                    'all_seven_brains_supported':True,
                    'original_capture_required_for_execution':True,
                    'retrospective_observations_not_reclassified_as_live':True}

# NCAAF V5.5: prospective producer -> unified authority handoff.
# Only the EXISTING board's frozen/qualified expert evaluator is reused.
# The retired NCAAF Research V2 Miner evaluator and the old V55 publisher are
# NEVER invoked from this bridge. Current V5 full-history Miner needs its
# separately published prospective rule firings (not the old RV22 votes).
V55_PROSPECTIVE_PRODUCER_TAG='V55_FROZEN_EXPERT_ORIGIN_CAPTURE_20261110_V1'
V55_HISTORICAL_EXPERT_PRODUCER_TAG='V55_EXACT_EXPERT_RESEARCH_CAPTURE'
V55_BIG_AL_REVENGE_RULE='BigAl_CF2_LateSeasonRevengeDog'
V55_PATHI_KEY_RULE='Pathi_FB_Crossed_Key_Toward_Team'
V55_PATHI_MOVEMENT_RECIPE_IDS=frozenset((V55_PATHI_KEY_RULE,'Pathi_FB_Crossed_Key_Away_From_Team'))
V55_EXPERT_REFERENCE_RULES=frozenset((('BIG_AL',V55_BIG_AL_REVENGE_RULE),
                                     ('PATHI',V55_PATHI_KEY_RULE)))


def _v55_producer_definition_hash(rule, family_name, system_id, registry_sha):
    """Exact deterministic frozen rule identity for prospective captures."""
    recipe={'registry_sha256':registry_sha,'family':family_name,'system_id':system_id,
        'source_signal_field':rule['signal'],'signal_type':rule['signal_type'],
        'ready_field':rule['ready_field'],'direction':rule['direction'],
        'dependency':rule['key'],'qualified_at':None if rule.get('historical_screen_only')
        else rule['qualified_at'].isoformat()}
    return sha(recipe)


def normalize_v55_producer_events(raw_events, board_rows, qualified_registry, *, now=None,
                                  reference_quote=False):
    """Adapt current frozen-rule firings to the existing 7-brain contract.

    Only actual pregame evaluation rows produced NOW are accepted. Match an
    exact paired sportsbook, canonical game ID, HOME/AWAY direction, current
    line and price. Do not transform archived Big Al/Pathi context into votes.
    """
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    if at is None:raise ValueError('PRODUCER_NOW_NOT_UTC_AWARE')
    if hasattr(raw_events,'to_dict'):raw_events=raw_events.to_dict('records')
    if hasattr(board_rows,'to_dict'):board_rows=board_rows.to_dict('records')
    rules=(qualified_registry or {}).get('rules') or {}
    qualified_sha=s((qualified_registry or {}).get('report_sha256'))
    out=[];holds=Counter();seen=set()
    for e in raw_events:
        fam=family(e.get('Source_Family'));sid=s(e.get('Signal_Family'))
        rule=rules.get((fam,sid))
        if fam not in ('STAT','PATHI','BIG_AL','PREDICTION_TRACKER') or not rule:
            holds['FROZEN_RULE_ID_NOT_VERIFIED']+=1;continue
        research_only=rule.get('historical_screen_only') is True
        reference=reference_quote and research_only and (
            (fam,sid) in V55_EXPERT_REFERENCE_RULES or rule.get('saved_directional_catalog') is True
            or (rule.get('r20_exact_builtin_research_rule') is True and fam=='BIG_AL' and sid in ('BigAl_CF1_Week2Home42Win','BigAl_CF2_LateSeasonRevengeDog','BigAl_CF3_Fade19PlusFavoriteUpsetLoss')))
        if reference_quote and not reference:
            holds['RULE_NOT_ELIGIBLE_FOR_RESEARCH_REFERENCE']+=1;continue
        pathi_key=fam=='PATHI' and (
            sid in V55_PATHI_MOVEMENT_RECIPE_IDS or rule['signal'] in V55_PATHI_MOVEMENT_RECIPE_IDS)
        opener=num(e.get('V55_Recorded_Opening_Spread'))
        if pathi_key and opener is None:
            holds['NO_RECORDED_PATHI_OPENING_SPREAD']+=1;continue
        registry_sha=s(rule.get('report_sha256')) if research_only else qualified_sha
        required_status=('HISTORICAL_RESEARCH_ONLY','NOT_CERTIFIED') if research_only else ('QUALIFIED_OOS','PASS')
        if (s(e.get('Qualification_Status')),s(e.get('OOS_Status')))!=required_status or not truth(e.get('Direction_Verified')):
            holds['LIVE_QUALIFICATION_NOT_VERIFIED']+=1;continue
        if (s(e.get('Registry_SHA256'))!=registry_sha or
            s(e.get('Evidence_Family_Key'))!=s(rule['key']) or
            not registry_sha):
            holds['REGISTRY_OR_DEPENDENCY_MISMATCH']+=1;continue
        if s(e.get('Provenance_Status'))!='PRE_GAME_VERIFIED_LIVE_RECALCULATED':
            holds['NOT_DIRECT_FROZEN_RULE_EVALUATION']+=1;continue
        observed=clock(e.get('Observed_At_UTC'))
        source_quote=clock(e.get('Observed_Quote_UTC'))
        if not (observed and source_quote and
                (research_only or rule['qualified_at']<=source_quote) and source_quote<=observed<=at and
                (reference or observed-source_quote<=V55_EXECUTION_QUOTE_MAX_AGE)):
            holds['NO_CURRENT_ORIGINAL_QUOTE_PROVENANCE']+=1;continue
        gid=s(e.get('Game_ID'));direction=s(e.get('Signal_Side'))
        source_book=s(e.get('Observed_Book')).lower()
        options=[]
        for r in board_rows:
            if gid!=s(r.get('Game_ID') or r.get('game_id')):continue
            if research_only and not (reference and fam=='PATHI') and num(r.get('V55_Is_Regular_Season'))!=1:
                continue
            kick=clock(r.get('Game_Start_UTC'))
            quote=clock(r.get('Backend_Quote_Timestamp'))
            if not (kick and quote and source_quote<=quote<=observed<kick and
                    0<=(quote-source_quote).total_seconds()<=900 and
                    (reference or at-quote<=V55_EXECUTION_QUOTE_MAX_AGE) and
                    source_book==s(r.get('Backend_Quote_Book')).lower() and
                    s(r.get('Quote_State')).startswith('FRESH_')):continue
            matchup=s(r.get('Matchup'))
            if ' @ ' not in matchup:continue
            away,home=matchup.split(' @ ',1)
            # The old helper returns a named school, not HOME/AWAY. Require
            # exact normalized name or canonical quoted team identity.
            try:
                import ncaaf_v55_board as board_tools
                norm=board_tools._norm_team
            except ImportError:
                norm=slug
            t=norm(direction)
            side='HOME' if t==norm(home) else 'AWAY' if t==norm(away) else ''
            if not side:continue
            prefix='Home' if side=='HOME' else 'Away'
            line=num(r.get('Backend_'+prefix+'_Spread'))
            odds=num(r.get('Backend_'+prefix+'_Odds_American'))
            if line is None or profit(odds) is None:continue
            options.append((r,kick,quote,side,line,odds))
        if len(options)!=1:
            holds['NO_UNIQUE_FRESH_SAME_BOOK_SIDE_QUOTE']+=1;continue
        r,kick,quote,side,line,odds=options[0]
        if s(e.get('Game_Start_UTC')) and clock(e.get('Game_Start_UTC'))!=kick:
            holds['KICKOFF_CONFLICT']+=1;continue
        if s(e.get('Observed_Spread')):
            # The original observed spread belongs to the row that triggered
            # the rule. For FADE rules the actual *selected* side has the
            # opposite spread, so it must come from the paired board.
            orig_line=num(e.get('Observed_Spread'))
            if orig_line is None or min(abs(line-orig_line),abs(line+orig_line))>1e-6:
                holds['QUOTE_LINE_NOT_PAIRED']+=1;continue
        component_hash=_v55_producer_definition_hash(rule,fam,sid,registry_sha)
        identity=(gid,side,source_book,line,fam,sid,component_hash,source_quote.isoformat())
        if identity in seen:
            holds['DUPLICATE_RULE_FIRE']+=1;continue
        seen.add(identity)
        # A stable capture ID identifies this run's prospective observation;
        # the actual GCS object URI is added BEFORE persistence below.
        producer=V55_HISTORICAL_EXPERT_PRODUCER_TAG if research_only else V55_PROSPECTIVE_PRODUCER_TAG
        capture_id=sha((producer,identity,observed.isoformat()))
        paired_quote=quote if research_only else source_quote
        quote_ref='bq://sharplogger.sharp_data.sharp_moves_master#'+sha(
            (gid,source_book,side,line,paired_quote.isoformat()))
        out.append({'game_id':gid,'market':'spreads','side':side,
            'source_family':fam,'system_id':sid,
            'evidence_family_key':s(rule['key']),
            'frozen_definition_sha256':component_hash,
            'book':source_book,'line':line,'odds':odds,
            'kickoff_utc':kick.isoformat(),
            'signal_observed_at_utc':observed.isoformat(),
            'quote_observed_at_utc':paired_quote.isoformat(),
            'trigger_quote_observed_at_utc':source_quote.isoformat(),
            'direction_verified':True,
            'prospective_evaluation_after_quote':True,
            'quote_capture_ref':quote_ref,
            'signal_capture_ref':None,
            'capture_id':capture_id,
            'rule_registry_sha256':registry_sha,
            'producer':producer,
            'qualification_level':'HISTORICAL_SCREEN_ONLY' if research_only else 'QUALIFIED_OOS',
            'original_event_created_prospectively':True,
            'historical_betting_roi_certified':False})
        if reference:
            out[-1].update(bet_authority=0,research_reference_quote=True)
            if rule.get('saved_directional_catalog') is True:
                out[-1]['saved_directional_catalog']=True
            if rule.get('r20_exact_builtin_research_rule') is True:
                out[-1]['r20_exact_builtin_research_rule']=True
        if pathi_key:
            out[-1]['trigger_opening_spread']=opener
    return out,{'status':'PROSPECTIVE_RULE_FIRINGS_PREPARED' if out else 'NO_VERIFIED_PROSPECTIVE_RULE_FIRINGS',
                'prepared':len(out),'by_brain':dict(Counter(e['source_family'] for e in out)),
                'holds':dict(holds),'legacy_miner_used':False,
                'research_replays_promoted':False}


def persist_v55_prospective_events(events, storage_client, bucket, *, now=None):
    """Write one immutable append-only capture before authority may read it."""
    if not events:return [],{'status':'NO_EVENTS_TO_CAPTURE','captured':0}
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    if at is None:raise ValueError('CAPTURE_NOW_NOT_AWARE')
    name='research/ncaaf/v55/live/prospective_events/'+at.strftime('%Y%m%d')+'/'+at.strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex+'.jsonl'
    uri='gs://'+bucket+'/'+name
    captured=[]
    for row in events:
        item=dict(row)
        item['signal_capture_ref']=uri+'#'+s(item['capture_id'])
        captured.append(item)
    payload=('\n'.join(json.dumps(e,sort_keys=True,allow_nan=False) for e in captured)+'\n').encode()
    blob=storage_client.bucket(bucket).blob(name)
    blob.upload_from_string(payload,content_type='application/x-ndjson',if_generation_match=0)
    return captured,{'status':'IMMUTABLE_PROSPECTIVE_CAPTURED','captured':len(captured),
                     'uri':uri,'sha256':hashlib.sha256(payload).hexdigest(),
                     'legacy_miner_used':False,'historical_certification_claimed':False}


# V5.5 shared qualification contract (research publisher -> live backend).
V55_QUALIFICATION_SCHEMA='NCAAF_V55_FULL_HISTORY_QUALIFICATION_AUDIT_V3'
V55_QUALIFICATION_POLICY='V55-FULL-HISTORY-CHRONOLOGICAL-RESEARCH-R3'

# Shared V5.5 small-sample OOS screening contract. This is a research
# eligibility test, NOT an independently multiplicity-adjusted ROI certificate.
V55_OOS_MIN_DECISIONS = 12
V55_OOS_MIN_DECISIONS_PER_SEASON = 4
V55_OOS_POSTERIOR_MIN_PROB = 0.80
V55_OOS_REFERENCE_BASELINE = 0.50
V55_OOS_SCREEN_POLICY = 'V55-2024-2025-BETA11-POSTERIOR-80PCT-VS-50PCT-R2'


def v55_oos_statistical_screen(wins, losses, year_2024, year_2025):
    """Return auditable Beta(1,1) posterior one-sided P(p > 0.5).

    A small data sufficiency floor prevents five-game systems from qualifying.
    Pushes do not count as Bernoulli trials. Confirming outcomes must arise
    from 2024 and 2025; neither retrospective selection nor data provenance is
    certified by this screen. Independence/multiple-testing still gate authority.
    For integer beta shapes, the probability is an exact binomial CDF.
    """
    w, l = int(wins), int(losses)
    a, b = int(year_2024), int(year_2025)
    n = w + l
    if min(w,l,a,b) < 0 or a+b != n:
        return {'pass': False, 'reason': 'INCONSISTENT_CONFIRMATION_COUNTS',
                'decisive_n': n, 'posterior_prob': None}
    if n < V55_OOS_MIN_DECISIONS or min(a,b) < V55_OOS_MIN_DECISIONS_PER_SEASON:
        return {'pass': False, 'reason': 'INSUFFICIENT_STATISTICAL_EVIDENCE',
                'decisive_n': n, 'posterior_prob': None}
    # For P(Beta(w+1,l+1) > .5), the exact tail is
    # P(Binomial(n+1,.5) <= w); no scipy dependency required.
    probability = sum(math.comb(n+1,k) for k in range(w+1)) / (1 << (n+1))
    passed = probability >= V55_OOS_POSTERIOR_MIN_PROB
    return {'pass': passed,
            'reason': 'PASS_STATISTICAL_OOS_SCREEN' if passed else 'POSTERIOR_EDGE_EVIDENCE_BELOW_THRESHOLD',
            'decisive_n': n, 'posterior_prob': round(probability,8),
            'baseline_rate': V55_OOS_REFERENCE_BASELINE,
            'posterior_threshold': V55_OOS_POSTERIOR_MIN_PROB,
            'policy': V55_OOS_SCREEN_POLICY}







V55_HISTORY_SCREEN_POLICY = 'V55-2013-2025-POOLED-BETA11-80PCT-RESEARCH-R3'
V55_HISTORY_MIN_DECISIONS = 12
V55_HISTORY_MIN_SEASONS = 3


def v55_full_history_statistical_screen(by_season, *, last_season=2025):
    """Descriptive 2013–2025 screen; NOT an independently selected OOS test.

    Use every distinct game/side observation across seasons, not a universal
    two-season sample. Low season coverage reduces research eligibility;
    independence and multiplicity are addressed by a separate audited replay.
    """
    years={}
    for sy, rec in (by_season or {}).items():
        try:
            y=int(sy)
            if not 2013<=y<=last_season:continue
            w=int(rec['wins']);l=int(rec['losses']);p=int(rec.get('pushes',0))
            if min(w,l,p)<0:raise ValueError('negative')
            years[y]={'wins':w,'losses':l,'pushes':p}
        except (TypeError,ValueError,KeyError):
            return {'pass':False,'reason':'INVALID_SEASON_GRADES','policy':V55_HISTORY_SCREEN_POLICY,
                    'posterior_prob':None}
    wins=sum(v['wins'] for v in years.values())
    losses=sum(v['losses'] for v in years.values())
    n=wins+losses
    observed=[y for y,v in years.items() if v['wins']+v['losses']>0]
    policy=(V55_HISTORY_SCREEN_POLICY if last_season==2025 else
            'V55-2013-2026-POOLED-ASOF-BETA11-80PCT-RESEARCH')
    result={'policy':policy,'decisive_n':n,'wins':wins,'losses':losses,
        'participating_seasons':len(observed),'observed_seasons':sorted(observed),
        'min_decisions':V55_HISTORY_MIN_DECISIONS,'min_seasons':V55_HISTORY_MIN_SEASONS,
        'posterior_threshold':0.80,'baseline_rate':0.50,
        'independent_out_of_sample':False,'retrospective_research_only':True}
    if n<V55_HISTORY_MIN_DECISIONS or len(observed)<V55_HISTORY_MIN_SEASONS:
        return dict(result,**{'pass':False,'posterior_prob':None,
            'reason':'INSUFFICIENT_FULL_HISTORY_COVERAGE'})
    # P(Beta(w+1,l+1)>0.5) = P(Binomial(n+1,0.5)<=w).
    coefficient=1; cumulative=1
    for k in range(1,wins+1):
        coefficient=coefficient*(n+2-k)//k
        cumulative+=coefficient
    probability=cumulative/(1 << (n+1))
    passed=probability>=0.80
    return dict(result,**{'pass':passed,'posterior_prob':round(probability,8),
        'reason':'PASS_FULL_HISTORY_RESEARCH_SCREEN' if passed else 'FULL_HISTORY_POSTERIOR_BELOW_THRESHOLD'})


def v55_validate_rolling_folds(folds, by_season, frozen_definition_sha256):
    """Accept only independently frozen-before-test chronological folds.

    Folds and their proof refs must be externally attested. This function
    checks consistency, never reconstructs prior freezes from a 2026 export.
    A rule chosen using a test season cannot qualify on that season.
    """
    if not isinstance(folds,list) or not folds:
        return {'pass':False,'reason':'NO_VERIFIABLE_ROLLING_FOLDS','fold_count':0}
    used=set();w=l=0;checked=[]
    for fold in sorted(folds,key=lambda x:str(x.get('test_season','')) if isinstance(x,dict) else ''):
        if not isinstance(fold,dict):return {'pass':False,'reason':'INVALID_ROLLING_FOLD'}
        try:
            test=int(fold['test_season']);end=int(fold['selection_end_season'])
            fw=int(fold['wins']);fl=int(fold['losses'])
            year=by_season[str(test)]
            frozen=clock(fold['definition_frozen_at_utc'])
            if (test in used or not 2014<=test<=2025 or end>=test or end<2013
                or not frozen or frozen>=datetime(test,1,1,tzinfo=timezone.utc)
                or fold.get('rule_definition_sha256')!=frozen_definition_sha256
                or len(str(frozen_definition_sha256 or ''))!=64
                or fold.get('independent_audit_pass') is not True
                or not fold.get('independent_audit_ref')
                or not fold.get('feature_vintage_audit_ref')
                or fold.get('selection_uses_test_outcomes') is not False
                or fw<0 or fl<0 or fw!=int(year['wins']) or fl!=int(year['losses'])):
                raise ValueError('invalid proof')
            used.add(test);w+=fw;l+=fl;checked.append(test)
        except (KeyError,TypeError,ValueError):
            return {'pass':False,'reason':'FOLD_CHRONOLOGY_OR_COUNTS_NOT_ATTESTED'}
    decisive=w+l
    if decisive<12 or len(used)<2:
        return {'pass':False,'reason':'INSUFFICIENT_INDEPENDENT_ROLLING_TESTS',
                'fold_count':len(used),'decisive_n':decisive}
    return {'pass':True,'reason':'INDEPENDENT_ROLLING_FOLDS_VERIFIED',
            'fold_count':len(used),'test_seasons':checked,'decisive_n':decisive,
            'wins':w,'losses':l}


def validate_v55_current_qualification(doc, raw_sha='', *, now=None):
    """Validate exact V5.5 research schema WITHOUT consulting legacy V2 registry.

    Original evidence proof fields and OOS results must be present in each
    accepted system. The issuer's status alone NEVER grants an individual rule.
    """
    import re
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    rejects=Counter();rules={}
    if not isinstance(doc,dict) or doc.get('schema')!=V55_QUALIFICATION_SCHEMA:
        return None,'QUALIFICATION_SCHEMA_MISMATCH'
    if doc.get('policy')!=V55_QUALIFICATION_POLICY or doc.get('uses_2026_outcomes') is not False:
        return None,'QUALIFICATION_POLICY_OR_LEAKAGE_MISMATCH'
    if doc.get('status')!='FROZEN_OOS_QUALIFIED' or doc.get('operator_approved') is not True:
        return None,'NO_INDEPENDENTLY_APPROVED_FROZEN_OOS_RULES:'+s(doc.get('status'))
    created=clock(doc.get('created_utc'))
    if not created or not at or created>at:
        return None,'INVALID_QUALIFICATION_PUBLICATION_TIME'
    if doc.get('validation_contract') not in (
        'INDEPENDENT_CHRONOLOGICAL_ROLLING_FOLDS_OR_LEGACY_PROOF',
        'HISTORICAL_FULL_RECORD_OR_EXISTING_FROZEN_PROOF'):
        return None,'UNRECOGNIZED_HISTORICAL_VALIDATION_CONTRACT'
    for entry in doc.get('systems') or []:
        if not isinstance(entry,dict):rejects['BAD_RULE']+=1;continue
        fam=family(entry.get('family'));sid=s(entry.get('system_id'))
        key=(fam,sid);recipe=entry.get('live_recipe') or {}
        if not sid or fam not in BRAINS or key in rules:
            rejects['DUPLICATE_OR_INVALID_RULE_ID']+=1;continue
        if not (entry.get('oos_pass') is True and entry.get('pregame_feature_vintage_pass') is True
            and entry.get('split_disjoint') is True and entry.get('source_neutral') is True
            and entry.get('overlap_audit')=='PASS' and entry.get('multiple_testing_audit')=='PASS'
            and entry.get('uses_2026_outcomes') is False
            and (entry.get('independent_preholdout_freeze_ref') or
                 entry.get('validation_type') in ('INDEPENDENT_ROLLING_FOLDS','HISTORICAL_FULL_RECORD'))
            and entry.get('source_pinned_sha256')
            and not entry.get('holds')):
            rejects['EVIDENCE_ATTESTATION_INCOMPLETE']+=1;continue
        frozen=clock(entry.get('definition_frozen_at_utc'))
        mode=entry.get('validation_type')
        if mode=='INDEPENDENT_ROLLING_FOLDS':
            audit=v55_validate_rolling_folds(entry.get('rolling_folds'),
                entry.get('by_season') or {},entry.get('frozen_definition_sha256'))
            if not audit['pass']:
                rejects['ROLLING_VALIDATION_INCOMPLETE']+=1;continue
        elif mode=='HISTORICAL_FULL_RECORD':
            proof=entry.get('historical_validation_audit') or {}
            if not (proof.get('status')=='PASS' and proof.get('audit_ref') and
                proof.get('discovery_controls_ref') and
                proof.get('selection_bias_reviewed') is True and
                proof.get('source_sha256')==entry.get('source_pinned_sha256')):
                rejects['HISTORICAL_VALIDATION_PROOF_MISSING']+=1;continue
        elif not frozen or frozen>=datetime(2024,1,1,tzinfo=timezone.utc):
            rejects['RULE_NOT_FROZEN_BEFORE_HOLDOUT']+=1;continue
        try:
            seasons=entry.get('by_season') or {}
            screen=v55_full_history_statistical_screen(seasons)
            recorded=entry.get('full_history_statistical_screen') or {}
            if (not screen['pass'] or recorded.get('pass') is not True
                or recorded.get('policy')!=V55_HISTORY_SCREEN_POLICY
                or screen['posterior_prob']!=recorded.get('posterior_prob')):
                raise ValueError('HISTORY_SCREEN_MISMATCH')
            n=screen['decisive_n'];rate=screen['wins']/n
        except (ValueError,KeyError,TypeError,ZeroDivisionError):
            rejects['FULL_HISTORY_RESULTS_INVALID']+=1;continue
        if not (recipe.get('role')=='directional' and recipe.get('market')=='spreads'
            and recipe.get('direction') in ('PLAY_ON','FADE') and recipe.get('feature_parity_ref')):
            rejects['LIVE_RECIPE_UNVERIFIED']+=1;continue
        if fam=='SYSTEM_MINER':
            conditions=recipe.get('conditions')
            if not isinstance(conditions,list) or not conditions or any(
               not isinstance(c,dict) or c.get('op') not in ('==','!=','<=','<','>=','>','in')
               or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}',s(c.get('field')))
               or 'value' not in c for c in conditions):
                rejects['MINER_CONDITION_GRAMMAR_UNSUPPORTED']+=1;continue
        else:
            f=s(recipe.get('signal_field'));t=s(recipe.get('signal_type'))
            expected={'STAT':'NCAAF_Stat_','PATHI':'Pathi_','BIG_AL':'BigAl_'}
            if (not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}',f) or t not in ('FLAG','SIDE')
                or (fam in expected and not f.startswith(expected[fam]))
                or (fam=='PREDICTION_TRACKER' and t!='SIDE')):
                rejects['EXPERT_LIVE_FIELD_UNSUPPORTED']+=1;continue
        rules[key]={'family':fam,'id':sid,'signal':recipe.get('signal_field'),
            'signal_type':recipe.get('signal_type'),'direction':recipe['direction'],
            'ready_field':s(recipe.get('ready_field')),'conditions':recipe.get('conditions'),
            'key':s(entry.get('evidence_family_key') or fam),'qualified_at':created,
            'n':n,'rate':rate,'frozen_hash':s(entry.get('source_pinned_sha256')),
            'feature_parity_ref':recipe['feature_parity_ref']}
    return {'rules':rules,'created_utc':created,'report_sha256':raw_sha,
        'source_seasons':'2013-2025','rejected_by_reason':dict(rejects),
        'miner_rules':sum(k[0]=='SYSTEM_MINER' for k in rules)},None


def _v55_exact_condition(features, condition):
    """Exact, declared predicates only. Missing inputs never match."""
    field=condition['field'];op=condition['op'];wanted=condition['value']
    if field not in features or features[field] is None:return False
    val=features[field]
    if op=='in':
        return isinstance(wanted,(list,tuple)) and val in wanted
    if op in ('==','!='):
        return (val==wanted) if op=='==' else (val!=wanted)
    try:
        x=float(val);y=float(wanted)
        if not math.isfinite(x) or not math.isfinite(y):return False
        return {'<':lambda:x<y,'<=':lambda:x<=y,'>':lambda:x>y,'>=':lambda:x>=y}[op]()
    except (ValueError,TypeError,KeyError):return False


def produce_v55_full_history_miner(board, feature_rows, qualified_registry, *,
                                    storage_client, bucket, now=None):
    """Execute independently attested V5 frozen Miner conditions on live priors.

    The actual feature record MUST identify the team side and pass feature
    vintage verification. Game-level ML diff features alone are insufficient.
    Never invoke retired RV22 votes, infer missing conditions, or flip sides.
    """
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    rules={k:r for k,r in (qualified_registry or {}).get('rules',{}).items()
           if k[0]=='SYSTEM_MINER'}
    holds=Counter();prepared=[];seen=set()
    audit={'status':'NO_QUALIFIED_V5_MINER_RULES','frozen_rules':len(rules),
        'evaluated_side_features':0,'fired':0,'holds':{},'legacy_v2_used':False,
        'bet_authority':0}
    if not rules:return [],audit
    if (qualified_registry or {}).get('historical_screen_only'):
        return [],{**audit,'status':'USE_PUBLISHED_MINER_LIBRARY'}
    if hasattr(board,'to_dict'):board=board.to_dict('records')
    byid={s(r.get('Game_ID') or r.get('game_id')):r for r in board}
    oriented=[]
    for item in feature_rows:
        if not isinstance(item,dict):holds['INVALID_FEATURE_RECORD']+=1;continue
        sides=item.get('team_side_features')
        if isinstance(sides,dict):
            for side in ('HOME','AWAY'):
                if isinstance(sides.get(side),dict):
                    oriented.append(dict(item,team_side=side,features=sides[side],
                                         core_features=sides[side]))
        else:
            oriented.append(item)
    for item in oriented:
        gid=s(item.get('game_id') or item.get('Game_ID'))
        side=s(item.get('team_side') or item.get('Team_Side')).upper()
        if side not in ('HOME','AWAY'):
            holds['NO_TEAM_SIDE_FEATURE_VIEW']+=1;continue
        if item.get('feature_vintage_verified') is not True:
            holds['PREGAME_FEATURE_VINTAGE_NOT_VERIFIED']+=1;continue
        feats=item.get('core_features') or item.get('features') or {}
        if not isinstance(feats,dict):holds['FEATURES_NOT_A_DICTIONARY']+=1;continue
        row=byid.get(gid)
        if not row:holds['NO_MATCHED_BOARD_GAME']+=1;continue
        quote=clock(row.get('Backend_Quote_Timestamp'))
        kickoff=clock(row.get('Game_Start_UTC'))
        book=s(row.get('Backend_Quote_Book')).lower()
        if not (quote and kickoff and quote<=at<kickoff and
                at-quote<=V55_EXECUTION_QUOTE_MAX_AGE and book and
                s(row.get('Quote_State')).startswith('FRESH_')):
            holds['NO_CURRENT_BOOK_PRICE']+=1;continue
        prefix='Home' if side=='HOME' else 'Away'
        line=num(row.get('Backend_'+prefix+'_Spread'))
        odds=num(row.get('Backend_'+prefix+'_Odds_American'))
        if line is None or profit(odds) is None:
            holds['SIDE_HAS_NO_EXECUTABLE_SPREAD_AND_ODDS']+=1;continue
        audit['evaluated_side_features']+=1
        for (fam,sid),rule in rules.items():
            conditions=rule.get('conditions') or []
            if not conditions or any(c['field'] not in feats for c in conditions):
                holds['FROZEN_RULE_FEATURES_NOT_AVAILABLE']+=1;continue
            if not all(_v55_exact_condition(feats,c) for c in conditions):continue
            target=side if rule['direction']=='PLAY_ON' else ('AWAY' if side=='HOME' else 'HOME')
            selected='Home' if target=='HOME' else 'Away'
            selected_line=num(row.get('Backend_'+selected+'_Spread'))
            selected_odds=num(row.get('Backend_'+selected+'_Odds_American'))
            if selected_line is None or profit(selected_odds) is None:
                holds['FADE_SELECTED_SIDE_HAS_NO_PRICE']+=1;continue
            identity=(gid,target,book,selected_line,fam,sid,quote.isoformat())
            if identity in seen:holds['DUPLICATE_FIRING']+=1;continue
            seen.add(identity)
            definition=sha((rule['frozen_hash'],sid,conditions,rule['direction']))
            capture_id=sha(('V55_MINER_FROZEN_V5',identity,at.isoformat()))
            prepared.append({'game_id':gid,'market':'spreads','side':target,
                'source_family':'SYSTEM_MINER','system_id':sid,
                'evidence_family_key':rule['key'],'frozen_definition_sha256':definition,
                'book':book,'line':selected_line,'odds':selected_odds,
                'kickoff_utc':kickoff.isoformat(),
                'signal_observed_at_utc':at.isoformat(),
                'quote_observed_at_utc':quote.isoformat(),
                'direction_verified':True,'prospective_evaluation_after_quote':True,
                'quote_capture_ref':'bq://sharplogger.sharp_data.sharp_moves_master#'+sha(identity),
                'signal_capture_ref':None,'capture_id':capture_id,
                'original_event_created_prospectively':True,
                'historical_betting_roi_certified':False,
                'source_frozen_miner_v5':True})
    audit['fired']=len(prepared);audit['holds']=dict(holds)
    if not prepared:
        audit['status']='NO_VERIFIABLE_V5_MINER_FIRINGS';return [],audit
    try:
        captured,cap=persist_v55_prospective_events(prepared,storage_client,bucket,now=at)
        audit.update(status='PASS_V5_MINER_CAPTURED',capture=cap)
        return captured,audit
    except Exception as exc:
        audit.update(status='HOLD_MINER_CAPTURE_WRITE_FAILED',error=type(exc).__name__+':'+str(exc)[:160])
        return [],audit

# ---------------------------------------------------------------------------
# V5.5 IN-MODULE HISTORICAL-SYSTEM CONNECTOR (NO NEW REPO MODULE/REGISTRY).
# This adapter reconstructs only executable RESEARCH-SHADOW rules from the
# existing full-history issuer and its SHA-pinned frozen V5 rule definitions.
# It does not manufacture approvals, point-in-time historical capture or ROI
# certificates. An actually approved executable registry always takes priority.
# ---------------------------------------------------------------------------
# R12: immutable historical evidence, separate from live approval discovery.
V55_R12_HISTORICAL_REGISTRY_SHA = '53c36d32fcd8ccc0e06e400d68ec6b70aaffd15a54bf648e9ca8c87b26040a7a'
V55_R12_HISTORICAL_REGISTRY_NAME = 'qualified_independent_brains_v55_current.json'
V55_R12_HISTORICAL_REGISTRY_KEY = 'research/ncaaf/v55/qualification_evidence/registry_archive/'+V55_R12_HISTORICAL_REGISTRY_SHA+'.json'
# Exact compressed recovery bytes from the original verified historical archive.
# This is evidence only (zero approved systems), never a production release.
_V55_R12_REGISTRY_SEED = (
    'ABzY8000000{`s2VUyj)ktO<9Cj5E*qADvZtLl9NP=yg=HKKx~?VZ?o(V?+uTd}g}5apS0jQ77k+<O}!&|L`>c&`fG&7?FMi(+4('
    '(OG$rnJ3Tr@8A5#`(N(9`};3{`S9}(zx?Aj|L?!3|M4%s`Qvv#egDJv-~ICb?)x9U`}0p9KK}B<A3qNN?SKFGZ~o&ScOTz>_wmC|'
    '!@vIbZ$JT@|HqFXK7M?E`XexW`RTvW@c;kz_m6)$|K{m4e;z*W^gsU}I{k9P@BG&fKb`&~{@>w$4<BUmAB5}&*-xJV_n(2w&(Qau'
    'VcE~{kMG0g?}Psg`t%v*|DHbNj~{;e(+@xY^}Anw`0&%+_wWDs!^a=~^ZniFL$rGMpQr1XhyNx2=clW>hyUgN7EZta{riu9{P~B!'
    '{c^hO&+q^A{^$2U{qg<Xho62t{eXY@`S0&ff98jefBf*D?|=Ts>`(mpyT4wZ+v&3J|MQ3M&%gVB-k-kgH|?u`y=%VyXZypSn;-AG'
    '9`3##ZsqMc7T&!7&-Xw5`F;HG=idxp_^0pw`ooX2FFF6--+%n^?k_)l{N=-N!H>TTcYKPe?|!@+ZuI^8OECS%cOT#X_`^@{?-oDd'
    '#q)#Hjs5V`_wWDqe)z{vzubNJ`|y8%y8HOuU;p;w>1+P<-H#tn-`(_BPmklTKa4+y59ddu;r=%-kvu;A5C8G;{m=jT{`=W)|L;?P'
    '|Brt;Md$gSc>bsT|4y;+-Os~!@WbDRZ{?>y&%Wdwuit(A_~}Xi?Zb~h{PFxeesAq>L22{b(}(=_+t;tZPVu*Gde><ETd%(D-u?DX'
    'dYhUz-B-VTV}5h~(vQEq|M`axKi~cB=MVpJekMU#;|R^-zy9)<pWlD{%ZDGopMv`5@sR%J+ve@tyZ(1ye|`7WtGDl7zxnsO@gjF`'
    'yEiF)^PBS@|K;ZoAOH6LkM}V%d_O<`@h=ZT=03u-IR*LYYUfAvn^)h&^lcjc@y)xt?yEPizj^)j>wkUKHDBNLufL9O@4k8c?yh<F'
    'F1>x1;^|snzxsW;d-J=m(_Q~6eI19}>0W)C9{sU@``y>?UVS_Ksnc)0`eulvZ{pqC*S~wyrMpj;>>hvNw{OzFHvcw!dTQSN?oGP;'
    '{i|=@HUIkH&z*jRfBo*~|MUKr(=+<`x8ZpW-_9utK772p|M`u<bowoc*%uJAAOA62{I7REe1A?(>xpdm^V?`=?!m$FAmubdC`LQa'
    'evq5N9p&N9Y(f=2hD>|aXM8r?(N4HS2JY|{aA&vS&fN9ieg9sEZ-4yz$NszjJiRTw|J~m{zW?Rx;XC@ZQP1wpAX*=oLdLtfZ4Pmu'
    'QE9ZrIb@MOzI{Dp{Wq^(zqxDE*RTI@_wK9VieC-zv^$aD68zSZ)Lr>42!_fDcvdGM3#IExGLNYG0seS3Vk#|ARpSDLf;ARqg_kpV'
    'U^Rh8Xf-hZyv4^^(9X<J+AtL*>M(s=Slpgn-k!E<2H2=<9&Qob{pW>q#D4m`<y!=h^0RLj9d1FdJD-_6_<GF4ud_S=TNNx>28F!~'
    'H^Jc$GDzILev|%r`p4aHiiS-0?#=7B-=^-}kOG&$d-^jsgk574?M^!caCPF*PwVa7+hB)qKJx9I`~%qi=Jj3rU#a`uyQUq`Exvkl'
    'iig+V40w44#qRYt@7^@sJAqb-@@E(23utBXo?xk9>1Si<DV)x6C0Ht0Dp)F5`h{RAllSsi`T$%;Xwi##q+S3OX>0tvOS=Iph6NRu'
    'g%sqwqvNG>fI>HbliWb?+veR@um1V%cfb7Qhr7PL>wZ4n{r7kO^Zh^Wn*aLlA9wxFAO3px?)`UvT_Vf*%WeoQ=f_xizOs6{^sn0p'
    '`e}G<#Ru!vH*bH}_piEFr;NQgVBPEAr#C~c+<UTUNB^_z>H;bf-%l*Q7qC&1;fgSXwlQSL;z+aN#C<-7&`u1QF8yn<N_Jw%yAS{M'
    '-Ot}YNdO@^V4r`$oB+sE2M~$xYvX$xK<4SK2tE9W9#q1J^jp9|d`Bw_9K-_$*T|}a8UOa-6n?M&^rzEf{gshocXjXOBz^u#@`4nV'
    'kwW6TdVJ@RVwu#6@WE^{?`=6zo%Zq6_k)9}3JyR0^5NG<huw$A$l>|?!(#*->VkuWclGdI#fCAb6@f!`EeqIfs&#Nc798L<-~ctj'
    ';oV<;{_yud|K-=m2i$vrKn~F7A0QBXsEZF0-qpi<4Ik!dt!$U+OuITK?DNXn1QTX4<n{q+UPvfl$YOTfzI9;OkFy%)A4Y-MY_enb'
    '%W1Ph74uH3`8qBtX3Ggb-P~f+$uF5=h|0~0ahoH3)I3v+&Wx<gNape6e#R6drPx(peT&h)Hs{5>M_BnL#aCw{(A|mt^FPy@e||gU'
    'l}ohV{r>Hl7nJ_jySvvzg1TFyl0E*UTkb}=Gj(wv<;I*N_+@Q}5CI13>FDhc<DG0s9k3xK=io`6gC#^4C(t5(x5kk`ZOnr3yZ}Xu'
    '5O4;v+PQmBeDDIGX(YKB@I1@S2MBJ?v{U&PfZ;mR-Fdd`L}x(HR*JP{UIDZlUr!7zs#sdSPZ;lK<a6yAvbgqRNo@Sevm0*5&cE5P'
    '#T9pErFCkvygrAH$N%AH{Fq=qy^q|2DIU&0&4=*+_FePtpI`m^w|8H?9+KSaz8{j>+q<t{zkRy|_tT%d<%G@cU-k57ru{7lv^#T|'
    '{q;9K$$-^I=Q8iCK>7jGI5`VX_AD%5J)b7aAl!|Gs6o%8+8n(#gWh%mGz~nzP!9!n7H%J+x3?weJ)qNkH%nW+joykcxE1(wW&Y?@'
    '<q>+1{Q%=UyNQNjc)6hY%fMFs?qCJIDLeXfYt=gk++=P7+`b67-~O%!ZtMNI%IO!HtH8RU9y?sA!J~+k9D>_&7M|)^;BkA*l4Y<x'
    'ts27;&X!=S0$DTf2>^rLYFZ5lyxt|+0Xt{=W!^K;J?&M)gFWcQr<v2QPoEYz<W}Pw%JAQKsP(~zS=}8t;D+%%0L;q0S+X$Og3!ut'
    'jikZzLutsaLZC7HKAqFyG2D-%7j=vIG?Cpz?;%m1a_k>oeKVZ3Aw2)^>teVHdT-vc&cD#SHQa?IXWYSg%W5MSegKBcS$MK%A&=pY'
    'b7dKlPm^V{T+5>egJq@XNNyE_<Ytsy0ly*&icZZp#kF+|l-sF?uG~sXo&wB24!IusDVpwITLRy00B`lY>1_f7=0wxLK(BQ81Hq!@'
    'uth$$9(XVhDhK8^tf{RGZ{*x^JcL_-c~HIp%zvN0`PcO8LOA;U+rq}a(6mKESgLSo5FMDd9D0H910Y<^!jnA<9E4voWFEL5DrV!v'
    'R%3yY6j{3<aBUzDuUDN#9S(Euxq&&nQMV`^AqO`9KKzLO?e5=ReUsk&^LO988qRq9tx{Tt0Ms|$^rnlEObfP)4?t-4rMKLN+5HB6'
    '{+V8P`pg%+G9a7vwO3*!!Vie>1$b;`x;&UXER6IxJO#v+!YH7gw<Td~o(P6-OJ1(|2vaUMz*I8h4djqT!>=Xu#XyS%f;K6uqwh_!'
    'p(7oWssb&S=eko6{`!3b{Bn=pDb@vD>QZ_o$d3tf24I+cR|GJ2+|CdDdOo5H^S&FJeA~@^(h&o`>vl38nsqD*H=&BBzG%p9uD}ZQ'
    '1+6iGLn`H}B9)0TSi<3rpzky#9h%sus4F4Wenr^x)4uW$Z?_!aWglfF)lhZ3l2AV|)bpst<-VeoP#A|<*6=;Hlk)I<hm+d}9Vc0y'
    'c)|>!o9}O;e-ZsUZ9*|tp-Y`dtGZ-bWvLG)VYI#qR_XK4Xy?rPRtscb?)mjfkgB#KrUd$7fu6@HF7K7K?>?;qc*`&IohrCFi6bx`'
    'sM=0@mCJ76QZUC@<>#ymZ#K6JcwU3S{BGdm%4@dE5zLvTl-~`sRckDl%y6%vS5aYy!z)QNt!t?YZe5=1K5Z&=^5S`YJKhR%)kQ7|'
    '^+Q8Fk6m2uE5oj7^2A$i&)wPd7Rs!6l`#`1yE1U%T6m@^x_FgTZ*)wJiveRyW_Uk{sZIxPzxS{-;jd|Dh_dI?ch{B(zdFM6Si)tx'
    'A}k5xs+L}AnmkZ&^Nw)7(Vnk@0!$xPq#7EwWJ3+{<&XB+<!VE`Gztbp$8A{an@FSV0H~AjT$}n<`=NRz<+|vMs#E@4p6kBz>y5k<'
    'UVV&R5TvSXuqmN_WT-Qc#pJ%S@`pa@i~uVPf<d{3Fo+FXU<15LwSMfq{OJZbu(`j1EZErEV1pD|YN=^}8sDL5bnNRe?=H`Er^Bt4'
    'x5X>Yo)ws>4Kott#{@YCF!_8}<a{twwKPR_%<u(U*kabO#pSVOzYD_UqbkBm9|@GAzC&od^^LQQZ7RWv`HT}MKDXDLI1++fZCH^Y'
    'KPJc-SYh&AQQb1~xmQFUoJN>QB4NJGHj%mYitrQKxq|bS7?S3fj`9u!`xOl97CepXEOel~PXqcBdZm5r>L8Qey@Vl@)~nC0R6MmA'
    'aT4VRMR^{ZxQtgMjqr(5pm<Cvw~BrqBx@*#lNO)>MKQH)Yn|$~A_uM#n?M~fYc=8_El5&}OdtV%u!;0$o-5-LOyhqS_$^bfV6L$4'
    'H%k-e_}V1PPP<&5naYfp&w+}sOMq@|un@X7#uU8r(Z;^-Jk+UC-0ppbAPk;s4xJF6tBa~jh#wH*46rb{u4o`LHM|VpIx`+=#(CZv'
    '$Y{fxZe}rsSN@(Zoi*I7izpPmHsn2#GmZ0&4Z}aM(kkfQ(?-&#{`|uxqnPR&pc3D;<D0<}Cd-ux6if;Qh`gP|Y;-bwL0+B!CVc|5'
    'E5;OVX_^6>+c?jodFDg8q-a!4lPGG1y-|H@S`~XRrV1?iu)Di}vblZz`9&j3Ih7GgLjBNC&w~}0`^v^LYBG&do*&G3Yu(&^L1{*%'
    'K#!FaKv>!KA-C{A)M{&gbj1Vla?QsZq_EbbBggjWhP%1R=*JhMR}WoM3RLSzH{J|YtPKJCD(Hp#`9A>HZ!efHea;G63wqT>FA4QS'
    'Lp_gPT<$AEugQt%;(f?8?ySD7o{n{&dKm(4=Wn?PV1`!%0PF~o?`-N~8%>jRtkkuGBXq64;Nhzi>9*R9I|=b4LOcs7Y_2Pt1BFS('
    'I`FMKW1OFH)!f$Jr$(OqOnLS*u1Ktnm(Navs*<3!Y6(-*_`Vq`P8Ezgksm@OV8Pw|Pzus8zv9#h1G>IloP>D&5NCje$#rFt0%me_'
    '<qH+BXueXTw@A=N^G&h5bdBawWxRN{CFbj*N;GkRZ9_UhXotsao20<iS^C^<pQVjZdal@p6Ebw|jZca210tNk6eiOZValaBdG2fi'
    'vI^5k&dn8}!<IiB>cBf)Ll##Mcz?L@`dM5FRqf%l?x^egG@v&^R2D!d-!^sl(3i(rz5DznAG{#;aJ5G)66D7Oc^+Q4d{@L{^Jdc8'
    'M80N0AGBFA175^*<@`ODp^8au>YKJn1AvoHj=XAHohm5-?4D`fKzk6r;Pa+rZeLvoKw|ue7|&x0m+gw?D*&S@4lWyEZdtMb%+;U^'
    'YL*pc&C4|(*DNc|u;~V#LeWBG;(+5_blBm^)gd{hs1COo;WH>RUOLcHv^=MxMS}b(6)jx8D`JFA^ZT%3Tti0B*~c%04_55wsh!b%'
    'Ov;-fhPoD2XCv4q)G1g(eNiX#CBMoEnpCb<B*5zjcpgc(JXh5IvT72+M4k#}orRew0Ga$IryWgj0`N;VXlZV$hWdqQpiwz6wc2*A'
    'ir^5e3#g-RbkLPV(Dpk{DJ{Eg*B@XMh^j4zCZT>{s54;2<i0ZAvdJ&PEQQg+tm>gHXEeRy*-2Rzz~$PUR}Hsrc^0;**G=<H(`w&Z'
    '({_MB*f>X_tF;QV``nR{KEvl9I0Au|+N&@U;s=Cy9#Xhmw^Oj$7uyMFdKo24@#?<rhQ}Iw+w_r?(hXU2dc<{xGvGzlwytr9ph@LI'
    'MI!uw2+xBFm+8vZUnWg7SQ?%^(1pR^=5V47BQx{q<4E)VX@+Rdd^THqnizO9XuvE&4L8iM)M(IwTd4tCx9;hjSAmR)eP{dRjcYm='
    'Y#lS`%X8f~U_C!>@$$G%c*9ElQ=3a5p?+kjGtkB4zA{raJ!x>Vb&%1gUo)t|Eu`UlYmaGZ`7d~U@hn*ltD;O)(5p5zjSD(C)%U4`'
    'HZ*lmW_RboXxTit;$>0hHnqV;BK&{|&tnRg>B=x=9M_QLWt}}5H&X*JTXX>8DbOZ6uOYi4ka>Uc9HyLusv@TJ26Rfg9Zn%OjdeD('
    'v8`jYNxPY$Mz-0mIB`anYbs-kMEDUA&R`0Y>53=-7EAbQ02*eSHFi_FY{kaLVwMG<c`bnH@;O+sb*0OaGrsGw@xgjXCZZoeystC4'
    '(fh4F&JSCrq@Q`}tVoyDCIU!^9}(htVBvCI84)^^h%6h6a}yf!c_OqQyJ>pO(Pqw53onCG;L14#z3Y0V&~#0cx&Xr)fVJLrbvOn4'
    'Ee-Vz`qx4YHDb3`n_M8Feq^ZUk&4TGWt24<YaoMbHIVi+-~YUber8Au=LXsN<CYvaTK4IjT?nk%EoV>zJk3BqZpwYS0j^hfe*@Y1'
    'kG+LI=;d)1p%*~x8dT^_3q1u;EmBWSogE&c{T*@$H*)yEFZW0rBh<LseLD&DBSSrlUTp3wLa)h#nqLu}jf3cgnAjBKih<q|dT7up'
    ')C#RnUDs7oS%dn{yk9U4RlubB){ew??fA|k2$$u`Sk`)CMf24U?Vzcxtbpn)P3^I%=JLYFQ`7)e(|~bWHP}b%v2os5TgO~r|8krb'
    '0*_GCo>NmzBK)aP)Ywc{H1(M`zsw3r?Q!!fJNMB<Q)>=*aMDJHMQhG73qWpM05YCf9Z_pF+8Hey)YdS`INtl<a?QuBIlqE=;|*jt'
    'fYdDr50^ebA@mK8H<31^w71ZmnDB_PlJ1+r-7lH;cA_KO`w`|-p16PPw@ed5CI|r5p7+7ZlEt^p+qZXXh_!n{j1Sm#f@Ko2&mv?Q'
    'd}GpC*{tYOv1C>nZlLX4lTE`55oI&wjW;xUs6cz?I@k3ny5VJ_ccG4H&gDLLzE5iDO<eIp2|~fHT{B6L9~0yZtT6emtOYlfIj~YR'
    '8Sm!XqV@`(Ps-B;R@egf7tgZ=>bBxsqrfZGSVP_L*a;N{ici(&lcZ5`#gVfDD^K3%QzHE82xl;b$#i9yf+MIvFuZt9pk=9oo70`Z'
    '7b}-*KA!IcvnKI*xq<wUr}C7iZJp5}Vnf42?@Wi(#7d?)m*={ZSSm;FsxG(;dTJLf66D7OIRh|EzT3w<Gb{T&9%+Uy?q$%=OfjHX'
    ')!9UyZj*1&AT-0jT31JfVE-ze&~vUhXtIe@d(a~BT|K_@Fv4ZIGF2Nlj#L~j_GQituUVadcCKqfW&=x{Sy8reSsvQu2Dm!qa{a8d'
    '%~_1RUYTN}(yemPm{wWSX^2e+O`Q(d<+1MDAaFv~xn_6ZVh<(IQV&`r$PWr~249$bSE!mcS`v_>HGJ{t!+c|B%ixm;R;1G)tDWX('
    '1z_%PAd4_YRYe$=y1s8y@J)xkgV;G#KDCwBF=4;B6v*MbW;;#%KC3TcN{}BC<avbQ@?BXYZ0dyR6?K}KMJK+DHrV;QEyEL!U8iDF'
    ')<UCAr<`*k^|6v{+U}k+NvGh7lO|)8`m$*f;s=Cy9!t1fSA->Q5;|KMs+@j(x)=X4(4>4JB>?IsQllvaXPgR+i=FT5fXVJnH7Don'
    '^Us+VB&m!f65rM1I}amVmMfBVJ`XZ7CCSq1%%1FRW&#6STPj-ddybDsC!a3QtvTLbKI`vX)h%Fn*u5H_FC^Qx*xJw}ur0YtJC0%R'
    'nL9sh(Y*a!Ar0A8slF2_A$~xJbHI|%bw$&ZFz)wj?^$3$KY*9}bT>ig_wmETP*!Wgn*;XEx@TH#DrNeWb^MT>{F}h<zF6hMW53Sv'
    'Zi251RIWoLXM)ufLmN|1E_8KtGB3|{A9*uqaVfl-!WpCts=Wmxp?+kjGr+~<zM_g~B$;`(ujc2zX<HcMd4$Q~3(qU_tYMm~3M>sI'
    'hi!}yP<Pb(gy7m>s{qS>zjk>y6r%F80TT)DC&E+aa$Hg6<EF~T^2%mbk##c`ncKn<ZFv%z%ZmD6F3*)J_m|J&NnJo`i4ujb>3kO&'
    ')wI?&eN2@`{&qLJ=KQdQT=ThyPC%vlphiOcfDq3E3zzGPG&5nebzXX#Eoc51)NGFu7@stpR%!f-O`5X?=FICC;t3GSp((g%K|>6|'
    'M0aBRMKHFKq9yEp9V8U{sH+>|!bz*{4j_SkSfDd7#pJy*=}R?9U#b<O0OgE!^Jxt-Hfd@!2nD?`2wiUFcn@TjAGaY-vtm7+;V*o;'
    '0Z#br{sywcA9V|Pn#<!XM6S+sP4q1_(FJdZpPuW$`zpwVdiQ|_t;9R(+7k^*#y^#@OG5q7P-oDK$$drRAE1#DXVI{(oK~q|=F<P0'
    'KGN1W7H%%rd;~X_8{isv_cxH0{-;p2gV*W4_h2bT(#oX<(6+j()4{tu*L^3Dgfeu^*`pvZQx|3=$PWtgJiu`IuB?lvM{gO_#53ap'
    'IE!<@W6C2?pFR#(@G5wPkMJ`Ce=vGn<I>~WKH%*+oK3G_Q)AjA4}S=lr9#*>k)41X`XSsxWask3Da5~4o6v-|?|Tf6RHL-+o2F8m'
    'kai34lDSp?1b4ZJ{2F;;hy~C=sq<ke%NC0S@$Kv3$MWXY>o<38`ug=B?%sVhT=A;`bawYsV9#i){2l}vCH|jL{4<EjWXLi`p7E3M'
    '=!!r!1(=s)8eppfNGk%>#^()4R|KlZ8_0G5PXSZ0B#Vh`lLEFnU^4AVvLXRgvLU7Y+Py~JR<AM~0V&BU3sg&x9~0zxfZ_685x`7d'
    'q<SeVYM0CkyAT$2TXG5-`2iE<8G9?TqSNKGjJ>+MMLl$V<Lv<F2~rzv3q!HkQJs1R_pA9@Id)gjnPjL`yQGm2KO)5Qz{2IaGAe{0'
    'sSxHol40Z(6nQ<j*73wpAw1<j&MljBblJI`T&}l>duBzTRQtRI9EBAs#QhCq3!$^J>9tsOxqKm7H6FT?+PE>jvQ8sW=Q^w-f(^UZ'
    '0}VNu4_~hmECo?*DQpS#BSW1*FDCaDEi&OqyjxRnFvE{v#=A3{`>@2%fwH7KzcK|HFP>GxuDZo!bO*X^lL~$702PFgw5?<|dVZ$+'
    'L{oxncwBMhWQnQvW~@Z`0TG_X6gJZpu^({sSnzAqaO?f79zydX7LR-}p}>GPq`RPX6MYCa#Fo04>g*l)-NKG|z1%!}!3x1*+EW`$'
    'B*G7f@I07snXb&SXXL6ayJ70Vo)MglVMk=MdEy(6Ga%0kYNI<L)9f2lo1zW8wVVri(FR=Ut2w2)a>v=K<&GI{CN@nA=xl?rcTt;0'
    'LnYCM-KJYEh~(DQU2-cxRa?420{yT+&*K%B_lk-i9Y)s%6V}Qf4MdNm?sC(mu|a1X@G=fT*~Q0scoF54J1;mCq7|J=R76c}-$%ru'
    'cI_0^siz$6?p+v9vfqAn3&V?7UF{K&g!+-8&L9?(`w9sRV_Aet<!!Sx8uDb#d>!azNCjQK=R$~SP?-pg*S6KRk7R~N?duq!qT0Oz'
    'arwcD9n0sg2Wk><sVuc1L4Hh-GqA$syE10MsAT69+iWxb#8;Tz%@(u3@u2dUiJkv~#~07aE7WBcm`+D%9Vi?gWNN)pZ3?}rQ@re6'
    'ayUO~nY(`OkrQS??V3d*{D25&Fonr<Wu?j_j|#M65@f*WnR0>NoZ&o=QsweJmjMcD?A1`RDbw4w53OmELlZ0QhVI^Nxcp${E$(yI'
    '=1}@z)ptWB$PWqfJgji}u4ras#~F(TwL&uR=7B+Kc4A|vMN{DIg{)I%z7FI}ej8{Ks?%m|x5&_JX?0VkPOr$+<yGn~SLamf3~@WF'
    'H_@mAEFS_{*Q?O9s6v~Xrf&kM*rm3TBc9#gyntJE#<y1_W+El`PyMzUB||xlXm)6neA~Qzd$)#E`xPS}@azP`Bx0XK#O5)LOJ-&5'
    'x5@p%@rymyEFjHn>1jVUAzEJVar<pWOnba|cCiPmw%=^j9xcSEJ8iUgO^*#hU#I=HpQ);)IdR1xRm>l1x8Eef4~TFEQ<zLwgeh84'
    '-t}QA(&n6>qe^gjHnyIq-9WHnAC9E$Tp?(ScYwre@&INVdPpk^s9qDRLkc(1AuR_g(oNJ&8(P)%!%xqorlr``A-UoHj>qM33sv>H'
    'ZaT>JP;DN9g!+-8o`)_j_Z7*%O{+gzDZY`0%Ig`8+HNhS2HyD_^XhL(t*F1<Up)sjwldB@?;|$0p~f3((45THv5vH8*lo9hqKtLL'
    'p|b)nmElDq{D=r=P=(2KMSKJ|xq$PN9<%JR`Ilj^YRjQyc%-e>%JnJP)M8IV1xj6|Ez;e)buyv-{BtHMqScp2CBAFNHv=O~mMiM3'
    '`Dx1UdG7<OPrqhuwXGFT?RhNm`7ys=F{2wVpM#W8)%d{pc6iRQ?Y*;_QtBEqo+`1WFHd#Xne$${*`I&tf~b7fMimM1BSJh6EL^TD'
    '<4e;h#b%V})dL(DJ@?f{%S~)1Z3AUln{JEf=K~wsVig#rS3G)LR+?Jbl|I_#`dMXax&^V|@-WM=s_~Qv8y`sZosJ!*lSxvYi4Cd!'
    '&cz|zNUrw_ZetrI?x~eAOG5q7P|sr*m-~va%TLWUzoPtR0{J;~sh1&qbNQZ25vC_>sXqzF1?O9@mB!#JRYSW4;k~pVu33UmQVvxw'
    'ha|?2h;a^6^4YG;W%QF*&(a0%0fEh4+;Yk*7_=+qI$374S@D6JZs6A|Val6rUBc9dCMEFQ0OKAz)9R*9v+eR+cP=Ps8I@jf_DJZ_'
    'wYP92$d3u~Jiu`Iu4t1K#(o>F)GT%YxE-1|&qPP9ykLolzK4`rYc1#)dgYyIbR81&?sqv5U3d|@c~0DAiSQ>QcEe@5G9_s}?Z;?d'
    'mH<y8X7g<uVuYl%n?B91Y=kPOaPes`0-T_nuQvR!lro^G^<ZO&rcVz0I@D)`{d)&Si@5I9FN8ues18#S>PLop9<R9ESJYesoQw}v'
    '1V0~abK0%WT3FfT%=Xp7is0w{#j|a-s@^)N5kf+35>Q8hK)ay3T3xmMZ-^-EhAWPonCjGSsY!$%5aC%&VKZG3ri^l*+Oh04uVD@-'
    'TPvHI_omJYNNZlf=KjiAG%<D2B!c&yZ+j2e2kX(O;oj<~ed_&wAac~MIBK%3S$qC30bW1A87yJ)Tp1a9(vIe-&{li9l#b5pa_Uh|'
    'z<6Fwz%MsHL2uPMJT&R7nt<Uc1k=T{sx|r+vYf>n=;5a{+{=LZ$+qAi>RwYHsg9B8XDE628_`1X3#Nri$y1vEEpdKWoae!c%X&qH'
    'PnaaBgX4*6K2Vsigl=`ybl|<JL*A=8tSESnm(Q+**6pVm9aQXF>P<(fH6f~Ycr`F}Dxk32!uJNN2Vd|jVi0txT?0vo9}(gVurRr<'
    's0xBn!t<<Y$xLa;dW$=zG|z+upo`%IkretAn$Wk=kn-9n(3MC4yFCzrWZgi<GtX%DFA@G^#xq=|D-(nsTWUu0Ej1c`x!KLQO*w!S'
    'HGpgzO!IB9@#5JbO;wLi#2%W{1}wqwyvaJFeB(9N8Ts#4^w8pfc+H6u+H>uZzeM-}5zb%=lj+JZWl}>ke&O-y7pOA36ThXYY23<W'
    'B`<|`xi$kT9G;v%sve-&Rypu3bZr{~btW|-#8gLG=JH5)F0F}3)HMgri@auSOpzczCdl)!!sWZNZ5kLSDqvQ&X-rrsp()1X^TPbP'
    'c-IhL`hYj{RnL0|(+uXph<RXnVKoeDzMG@La58Ob{4}Rls1D>{PIWL_zM&TQ$_#84MlIMi<4}*B-@(Na==!BpDn?U+<cQi{hbFdQ'
    'Ix@YZHr1IRsr^d6R^Ql(aa+m?f8E@3V(5F17fMZ00$SvpZ(k2Tn>VjszqxDE*RTI@_wK9Vf?o|dwp%V<?cvy!--Dp79D?U|2=YkG'
    '<;pT1-lV|;EDn>UIjeh<I`=#VQ0H&B5RDR=#s_SMN}4<<<C><om5i)m_gk-)_WTta<XQ^5%7vXo_yG~lU<s4yikgKq*}Cb#>sw>c'
    '*6gr#)0+2nqr9)1=GRWA%OCIShC}^qyEdB6hLg&XZKG~oSBHsxd8)fk9a(9nh_Tx<Dq$qVpNz8`o9oKjg_b62gW;vzhLSbRxeeAa'
    '{X#o2C2++n&XNUqq}7n=7rN>0mi<D%>=%Ly^Ff*0+(1Id56T`7(LUV(gM8x+<k=Uu*g_&(zJ}z{BE^%5M%QYsTxg(I!By(;sol+u'
    'i;cw%n;UC+!hFgT_mBOyT@6omc-Dx;$>Q7Q?c2LG$l9GNKrQi5z)V8+S%hpJ-?(&ExC}eV!G)Cp){x!9d>&>!14szd$Z7d;%kdhK'
    'ra2<Pma_I`yv86BLJpDOF;G3efh;1yEtIuk$IQuF)u3_Crx0D2eB+X_Z5<_4OZ!>4F38H@)x8ieT62|=OhWz8P-oza$$dqAzlnaa'
    'tfrRRu?pS7#$k(i{uoY{*L#FCxKjFz7k>i8bKh#)^vd^2b*XDr>>b#SDk+-oK6%m*5#sr?5;Bzte=5XtF4L6}&!=IMS*|m=2P8a)'
    'dR`K3(dG>Bq6<1dPBJSiP16nJRZK%wXbCz-7aVj3`(8KgfO(B=QYD(g?wxck-S+GD2*ua5I#WS{{E#5e0}Pk%%6e{}dSojjpy3z2'
    'IO&D+cU%T3O>)j*q7FT}n3~izPOCb0rsvz-ci2F9K_b2IeDFjf{OL$9aG9=*prCZYK9eQo=llc+3_k%?!9Ei@O~KDU?u7^g?HJj#'
    'rg5R`2IzN9)LpO9+a`9E%<JraU3>9NxxSBW#T2!=i=Bk}fuWuUEH3vIRzK4ME*c(Uhyu=sHkw^>oj#5<?`KEG%s&m(7T>^z74@O4'
    'MC#@G9N*w_{XE^^CY9CsVHRRntNI3Pr+PZ~N6An#1Zy3-f%**5uUjb;+b{S)8)1RhrW;789~tTlb}_lHsMsQy){OX_RYbzMpn_E|'
    'qBy#I%Vhx5k+aqeF9rsUiUars3@YhL>qWZ<u_VUF*X&*>0hZe9MH1o%gm@lMxLjAJ!acUz3@^}Qw7M({jgsImLj$3lToAP-a0!Q^'
    'Q&a4%)84sQM*{)&J4h<&lV72CFIZA}5F`O!Kfv=y!sWRlBr#)YLMx;K0OS3_wdf^436+xyVlrTKt9z$S(;C$&I??FrIMD4Lxf&U{'
    'iuc@e@}83je=@FfT&CMsmJqLbKpy7aKxpzCp=aLWxf{w0^H@)yX7mJu`B~32Ia<Rwa++rMWwu1YGv?i&WCin9;J`1ITE{7wx?2dD'
    'Qu&Z4`QfLpkvb2_qxL4X<oY^LcTqpyl?j}=)t=pU`}@~k7!Sb*?atl*gBHg1Lq?q-mjvuH2-rN9ajC4xL3Og|hQN<(JUF|w``(}j'
    'gq;@Mu%Zh$UOY<<z^Z#ZsSn0AUY*RJlsR`b6Sek<w%W86Yso7psX}IZ^1U{R@arR-!4xLb74ZNrRIg9`L`Hak!bO*S;w3OH5*M!Z'
    'xk%E;bJ)BZK5_PONKBdJ>{N3RyTEFV(Tk#M6ZEX-QSWli$G#6?rBoVkAcuSACcvka3Z>XLJbLRbohbOqnbySQU1+h6Jc7Q+EA7e+'
    'UfovnzVr?BS5mtV!wVjs$J9s4-MgU0^WlK{OXB}Y#eWtv*$i1Is{j+%A@EwIq+P&0ZbU}u6<LL>GTh|`IHvaf4P>h^Q&m>MYNsLT'
    'KA8}`34Ll?f0_+evWnIFH_kye&aZe~HNt+V?iMRSen^lr0K??FqDG$?z4M%(!;4*Rt_HNQg8|_T3oa(>bmu$|E#t+r1&^(YEGM~&'
    '*cv<BQRlh{t-`Kr>r98-?pHnIr41rPi01<<65&sV2*GB$qDG&a7JlrCxWWujoPQb1K6Ve3c-^+PG1PV5#m1{%S#K)!&D8F>t!zSE'
    'anhWak5_MvNr)d1;vAUdb6pXuZn6@3U{d!0Oajh_Mr2;d_GtMa#^|V3i=DG6wh2sXPL0N{()Q@?8SVMUDje3&JZ&Vh1l6}kCBzR1'
    '@jRe#xvp%af_^fm<7o&MEG?9(iKACfv~SdFtOim#EY0aQdT1-c*M{<4G^198ueH;LZKF}uKAN$q^`VQ=cG?p{*ZW>Ib(9X=eobI='
    '1AP(v()C4#7!%B@+)$HHKQh!A>|%0X(X<9AyBG981Us0y531R!g;qq{fb#q_o}M;dJPR{b?YgbCO=^R0$aM-smt5>k>+0Am*!>IQ'
    'B)#k_j+_)kwRPGg!Vie>Jf?7&u1s3gPU_Xc@zSD0UdOqaDbmaERtT;fP(o;eBdsE}O`DSIDGu0OY0roDuR)0B$W?m~Qm|BC^^qVy'
    'B*+<9Ve(xOthg|d06br-%sJFAgahEq@#Lhc>M+@ul!^|Ae{Vtvl{f(VcejI_v?~UrLQ}5J0gw<sAjBCgVRBv3$i|xqOWcZE0a`sX'
    'e{)+C7HxSA8=u#(v2JAr=Kk`(nvBhk&R3gEpkP8mi+vl1M{OEci(Izbd&C>r4Y=aefdETwV380%AjCOf$>+K<E`Xg}s}-#5zj&?Z'
    '>y-$bN;hsr>L%}6tzcyb=KcoqVmEcc#i0TR(RLB~j-c(LBc*F~!S*{aS~2v!szD&|QoRc%L4HV(=K+SxcSWl(c3g!CE5@J}XzsH%'
    'iGn_4LXV=LS`~HFEW=o%>2qL3H^<pI{mpI*f&z<pgn2<wTmihx)pK}vuIjHI`zS01Jg-!*hC}ImNQR7U0(KGW@CXd-e$~`Yy&#1T'
    'P)1R3c(B69kYGjO<^ZJu3IC@Q{&|4p@?%j2_6dyiiV>*>k8{~<n@6_Ut`IN5Z51NSVbX0Cb1Tqxu_1jdT)KvBr=?m}xm49H=KK&{'
    'EwmnO@_pk2G}LsdQZWa+4Y~9UY*fB@dg>5kQqol}=_J&T40R5-^0}`}%v9mD_CqXiS>*s{GbzxD5i?cOQqocz^+8dloS9h>Y0m&5'
    'O#0o3$o4hu@ObR3$Qw{=0}9csaK-Z)-j^F-*y7_2<e>0^q1Qs8KfhKKf}u_-#@@S>z{f_##`Ms~I%Bg-ob0rxbT8;t7qv3M1by(U'
    'F6khZ-T^Z;iT@`R{|sa@8M0`32}i_qD<lqWj4^Y4?X5Lgp2LCJwxe62aEuqvYin06%z_%;O3-wjbHf{ohjw`3(0v^dQ@6Y6a(>jZ'
    '+VQ!o9a`$K%A2tg;Ri%`9#gnXS5$_Dv240{Q87kE&O4ZaN>DF@YVOOa=7At~jZa9}ghZ{Q_N1NuRDJD&7cH(U+>({x$&+`&lMuf?'
    '#2G+ga$Ql8GEI<Rg|Bh?Yc@dIqDJsm3zR2Dtjvz?FP$YuR4q_iR0;;f?p$cK^4PjQrBsPyzFU7@R?n|EY@&o+U2IO`yLNo%v4qQV'
    'WhSa4n1E$#6Em9*ZEe7=cy8+~l05!`<#lr?QrD}e1MHk`)v4-p&ZW=~N6^+;f&C0_ksPyY-q{33DzgqG!0QKi9!I!5S0tt2M}Zzq'
    'YZBOWnTOrqjDI0|3REtE-I){#I&vnt;5z56wZ4ZsB?*Q7R*bT2{`rT^3!K!hN+iUO2yq5bm|VB3$+g`7S-^?2bDG&!VS@WQTr2Eo'
    '$91=~uUeQ450_kW*me+_l-dB`p{+!WMk)Vml0?Owr*>f?0bW1A^Ekrgxia|#Jt>E>(-KlnFN8xk*KIuC<<eO+;pM2Oi)RtVRYjEE'
    'V5?g1sT-bmR1O<}gmtPD*gc*+KWbSh|J)Pj1X3zPibVJU5uV2sF4Gk;x+a!zShF}7e$56a*1m{dS150F^=%3^G;IUPsAOGI&{Czj'
    'NeBm!C%<5>i<S9%WiXKlKO({zFkv!XnP1KbCQBpgr8S!mhGz0Ru;rJ7ytW%;S5EATE!%kU>;`02zZ}v{LTVZXy-jFA^#IgBo%KiD'
    'EqMh($iL#mf%xTA#uSP0BO*MDDQu=IV|AIS>*W?D3N6R+N~7DQ8R`t*_%iv<ms@dS8*ktVXoeElwgc+5rPvX4v55)|**d+i^K;$T'
    '8ZcUpo@j<Xr}mcw`4iF%W%FH82kbnTxTvkL9WYWz3+WbObY({UQRDdaNM(n==VEU!qMPQ+;mLqXO&1eIn@&GD*TlYuI=d|A+uY~T'
    '8*Zg~@#P9bp{(3jMktB%<KjFIQe4(6s)F3KcyCuWCB4D9Zl^PwmOT8fr1N=8o|SFM@$y+qp1RF7lcICcLrXn5-6gLLSm-KQ^6cIx'
    'b6(yJukb68?pk$A9trUSLYx5>CfAj5%D_)slZ*D6TiQ{BqB*N<Q@RrDnu@c}uTS#rwdn@3?X{aoSC)edb}4nx*%+<I&Kjjd@4L3r'
    '7UgG1+j^niT+w*|6nLq<Nhv{oNRa0NhRb(F0E446a&T<nVvSx{1Zc)dXYABz!xNybMhr8ka$Ay?U~q*24Oygmyv{!x1ZhK_MXI`k'
    'pwqe%BK2LL`V?q@P#A8{*Fh?S`#GW@BJ9^6Wf=$6#w!W+BSSrpT3qfc(f}}{1-8Q#TJ&j@vuOUkgh7tOa(MAw*QA6#bzQ5xH`KI='
    '>QLC+?jvW6Y)8uo=NYLcON2j};SHDR%6e>+-P>HU0?>n-?bv9u>3O|ZoouDMHeNhiv(%m3gxExK*2T65rwO&|Qt+yh-}M0sPG54@'
    'K?XO~&8{WF>qmGVQ@Bi5MvESqW}tXXnQ7Z>p@~|V)@0FSWyyvClB$X_)c7`P-8Q{SooTzSA8NnW_jPbY?QdVpbo2`4CV`R4Fd_k7'
    'Kfv=S!sWR#smrYV{!%g7EG@$DW$0W&F_5%QV}lC&E}9TDQpBdWs*+9RZV5o?09?@l5FDv(Ln-lHJHGQU!ezO#6&f`T`Qa?{!^}&D'
    'XFp%jRLl~M{-kqeR;DjthmvVN3o`c~_eeEuVz?P%&6&{$?dEs4-GDQCg*V{$@&=|G$oAlF(uBh^7o!yQd@w3#hz^HW40NbWYU>zc'
    'lB4~dZ@j5DEgtGkOQ0Nr4hMVFnq7;f;>~;`P?Ye0QsK|xWj;Ud6kUTAeADhsa~rYS=h4!RpQV-NH-l!AC8U>8!JSEdWnk6;k?%Wg'
    'OgOuKI|ARtI`VBgz!6@BU-~9qkXo*GEhm9~T%hMcipzUtMIDW_1!MT44uc;mms#CJmZ|F82vo-U74|mJLL9+!Ro(347P<{#d3UJ&'
    'oK@kryr>PXu)$qcZ|-sf+}_gt4dfNEZvlklLpcyy+u7lMV*uMKY&z_m>nr(EE3-R6SpAaTYb^$={drO4$oE>i%Yi}4x?AC+#Q&3u'
    'e+Dv{3|R!3FfJ$&FaKkMQ+kGQsPcGe#;&F3Wr^%iCDXh{w0W>JV|#YR&<+E*Ih);JehCXlcRX)bYS#hwU~yktLKHmeKDH=gzGD6o'
    '5j@vQb+>R_)wZ07(h+G?2=2lljcrf5i*>AxjM~4Lg6g&@XM0HnKP8^~XMfwg6SOttF7jSQdFR{a?c2LGRNPGiqX*@vV5P+E^NCvq'
    'Dw)JqwqP}uZ;sb9vY_?cW7W8qv0zosJ?VN<4s@_Yr$}hM(rp{-?C-kW5-&FxLVUr)c_Su9wHK@;!VidW227YtS5$X>nt|yx!U!2X'
    '>je^1csZC<ChW>U4am=+iQq**6JU8SF`~s3L8s1m?Z^kCBdJiyvUR`z7?2DbL|ft+nzu@*KRIm)F839!1G}*sr*YAa!zCXPoSn7y'
    'oXWT3{Me4u%if+@PSw0}vwoc4qJS8^!fmwKhMaj!d7LpnH7QmT>1-`nZ!s*P8(uSF00^pWJW>Q>x;o6p%X8g#n9q+}gkr8c%$5YV'
    'D!1??)Q=4HJZ^EhuZ$34CLIfJi<@?uBQ9PvgfF48=mEk5LP$_^<yjkEM5SfVa)^b9<)JYcokC+{YoltA(AV+Huwi#69?pfaynbHS'
    'D^b!8tc+L^>W79pgIG-ND;hF|snS{@QJ`1e&80H@%izcRa(;YIdH~rTJXwQEHLbC!Np*DmF88^QHf*H}e}$HSsAbe<{z-@*5#o73'
    ';c{J3>kdAd1%l_@GCW$Ey9KH((F_E>-*&m?BUnN3E4#$^H;}bCS9RSodWs%H<85bJb6P?`?2WJFa}K+k5SPa-f@h!W1FdB7s<zd+'
    '1o<&R&H+q5-xXCX8n>llt#+_bzIYi1vQSJtaLU-Ad<qRV);BsN2Yo_(sv5CE8oH{VEqL<eHDV>gua596n6R0y(A#f96TeW2rR5Tl'
    'y9fhKx5H2k*!hor;J*Zmm0R2@e(cKf4^S4OELomxU=*<{w-BlpKMtbl9Gw2fE~W_9y1vnM!~-wSb>Dj-DVe}t{dOqY6V*pI66!~W'
    'dLFyD+*d|6z|nyTXoZGt{X(2pgXS~^8JpWB*#MQd3lokPLN)*_N332atEo|)iu&xK<z3Kq+I99bIvM9ar%Yh4JI0q?2tllhh$W$Z'
    'WT-QU#pJ%SYRgS>Ni4wN@acMvSGY;UUQr{;(y&*wh{lU&S=e>!BBLPr7($Ct1@xWolk3{P5(#^Ee?z+E*Yr1}9IDQ}mI$vO;dxBq'
    'GF{O)h$aG?acfHG7H5oW_cC@-FW+(@oY)u}=ergxQtWMKqwiI!Lts1K=dRO6!tS}^v^m*9txaH)5I-Ws89-rjU6F0zq;0^v2KsW>'
    'K+Pjb)-+J_rh)z`m<BpSq3gjUP!_-&iV23lDhY+}_EZx~HSr95PWq=3-%r9akj-*s#<MhHhyllMfhwcOErsMZI$c03hUQr~x!eFJ'
    'IdFdi*=842?sm1Vb-kvfLOQwq4i#Y^O&u1%<+<*(e3p}UO*ep~;Z?igB|&~nkTU?o<h!yRn@OyipQG5IE;)Q$A*DQJ?UNw4;h~C7'
    'gOS;1ZHiTcVUfz_>mJ~J|EzNvTfngn)KziHqHaUu!KPp-bq)}t^Ofu&VE2-o1!3@9-D%K*Rkb~DCD0EG^gLd1d9MtwMxxr%U3P&n'
    '2Ep5TIkYvRF_!PFnQSe@Bg}O1Y$*g)5r!ILQXl%p#-2=TW58gQt5XTt-3<sMQ_*V_6a`u;mq8NY2Sj)tQ@Bi5#w9~PX`?M&T^~5A'
    'd!y!jWoww#9h%(ol;t%?t(`j)=}o@{QozF0MbzyPPLW=-K-UgDySbz4B2{Oc@4RY!A1G<-k$Rvy47JO1-KR{i<sI<`>kPt!u5ETM'
    'p?+kjGuXxCzB25Zh|m|pI=6K?{JF)djc1_iERy}n6e<s0R+;4@kky-8rz<5E(eABNIN4Wl*yTfI>>>=&CDnAjbvmLm<XT^8>vaE1'
    'D3KiKs}Hmff?c(@P9@Y240R5>^0}{w+~BD|Fw`2Q?5s`-TV>Ma!}3t$vq+QqipQ7FA<bD;x*pIB<(ft3hj)XvkA0&dp#ylb!l9mI'
    '<oo%@E{G!a(-#hv5Whae^T5L8x}rrMJNEN}W^u(3keS<^nisLhbN-IY;3TNfV%v}l(R)m)g(mn;SAmnTduQ(aGnEyG&sBXlf+ls*'
    'L?Zl%2+xBFm+6YY1jh!O=UHtC<RR=}wLK3oDK|A3o-9JLDf+0qj}*FAQ);^^VB&W-wb98@yW*&cNN8m+kqAE`!Wl4OGF_3-n(^Bd'
    'Y2%#=v&sbUMSuyFgGuWH8WVys)|-fW_;*LC4sVV2Pe`wSZ-Xyb-CfpqYLfsY!Vie>JeY8qZl_)iuJ{*_adxgUfXwm^W(Cz2p9Svp'
    '*Q|lJ#jEBgF@QVu)TV1^2Qjx$z`=4$gcQ5BQOPG0+Mt8&t&ZfW(j;d0`8^XNu6!B%(#N1dI%w7BF%sy91$rK?xV%>;GX06FwzQyL'
    '8ib<PbJ5Q5Li~2l-*Oqc^rrP*cTUHy$DzQq28m)Fbh+H;zTNH{$QgdYuZKapX|*kPB*qVk@jRw**{*CI6ja_Kbh&DCf)v<i5xU}%'
    '18ToT==}{m0gF)AdljR0eFCxooj0K|h;1c{(EZjSpk!-KEJB}^MW_V%)3FF;^Icid5~khIz$*@5@XpK>a`Yxk`FT_=m+!d{RuXlg'
    '#~7$d<h@E=G%nOp^E6@iZouUSD{pk4yNoUT<m!3@66D7OIRh(9zAJ+jH~H5f@~|>s70opQh#12)qUqxn;~TRy3)OD%agLb<X*W)m'
    'j9*k$?ty<B`9)PlTk{~lX0T(k6Cux6RnraRt17w$X~7rUB6ww73@L`LPbOMTwo}lnO6xg_cE594?Qi99wcRr}pAyCWW4~pd7*c^k'
    'i*$YnW!d7}=Iz_NHPG6dEQZT35mDewLiSmNY!=_xbXL}v8)XFSik&DypxLAcwkADm&eb6+A;2pLOc&2$hppL=^I&=%RIiO4ZV9RB'
    'ZELlu(~$cNE8ifUiYq!5GVQ6Y8z2#WK!oQph0AnBbT^o|({@E(8f-?W`q9*AL?_RRUXyYcSM2e#m|E%6dJw;BibEl3m!GwvVPG5!'
    'b(DoVZ32&V!^7qz4Coe?Kj$AvA=V+qX!{`!l<8B4A-TTsO&xB7+P#w(+>HoDxa)oM*GLOPNPF+-ys}=F8y4x{+t<U-<jt$sZ|>Uk'
    '_3J;}z58mo;8z2{>~5;;8c3DjgTSB!|8og`1|6B)SR|%n^+*N>#XC8WbMw_A+7#2#o_Al+dG`h0c5b?S7KvQlqKjPD=|)rA^uct_'
    'TCI()quO?PsyjO$qBQdP@1!Kds@mN>3GpLBoB<Xl*Oe)Zs&N<uOEqg)j;g@fnF2!K1V+_3se+}U-EvYj+_9hQm1@69*yAfE&{?Fy'
    '$Bew0!m0JF>>FsR3RT9aK2cOejWfxDYS9kwGL;B>yUmC%k6Tn1uj`^{63D7e+mlc~Fx2zV#pS*-=$f#`uIRv(@3VqkF-^@u4DbUe'
    ')`c$A#TN3BqQ}<QzR{*v!xOftj#(<~=QELX=C9bo5JaimbCUqCAK(m*FnO+Q@-$XJmY?xh6}*~Jz=2)_1KbwtiFz_Bgccg#x(>Yt'
    '(y8e}owZfFySaV-nTkNx=f1N^byAzgAQ65*gy+G8%XCG98ja)1Dg?(n_GlmW80<h;p;luSQQ+|?=HcbD9;UXcO|~a&S~w|y_pNHE'
    '4c=k2eI08!*stPydDzm%{@j%dD;C+cs}u?HV}hIk7bf2ob-c`|;^qub0syV&DsG#`qmG9bla+CED}FlT#dFYN>QVrlSH`HJYHNB#'
    'h%tb1w#O>S;&z|8^P`s5z~?IZ3Im`rtVo0(5#f1E;WAxW!Q#|pkG-<1YRS{QWWg;%9iz?4HfXkFx!eH5avpCWTeO_1+!djvfz-wj'
    '(e%A_&fC5jK)lY#{_<S+z0Wy$pS$LL4n-Wawitp0`7uGx01T7wii#E*7kji>*%l38=YDNOn>#f8x+wYl4$aEG=y>@ob-6Ad%*EhS'
    'j4o+V7&|?{du!3up)Q-<>vZJhweAXDr%YOEQ<o*gj|g!FSeRT_q_Q)q5IDup?Y(t+Hn&IpBIfpP2b?6+g#<}?1K^N?Lxrua(*{!q'
    'EN6egidHDomD+7EiSPp=oB<Oi)0L6H#?gx94RS0xJ$G&kFM|VC?A+#kv|Y4L#lGzuHT(;z0kP|pCU$p608kh*S1@FRPh6V=CJ}x>'
    'gy*q@%XCE}l~1k(D_COC`#GU_Yo3BDZfkkRf|W7-c=7E1W8GOw02jOl8zVH)H?B`fTVKhqVE>7eCi68XP6jEpw;m<J4~XzQrf`|A'
    'Oj6oR+m2rG0%^m?qkS~h$w*2YmH)U0AhqnCX{+**YZ@mN0dHB>GkOJnRzPXPDpY?Gyw)qC1j@r)Mu4_3lvea^3}j^l2x!IkM_JFR'
    'jD}m#-7M`uQV-hLw(C6UmQrYg^R`o!G;iGQ^=j+gP33+IR;}^Z)}cDRS)JH72MbZzphSi32w5CC1yAo3FlfwV%c5?fb}#{y<Ehw6'
    'BhE>4&b$oYAS|~{=v-{bnkKc_`39_OtV3I8ZPeiY4Q&U~Qn`Xf<fOu@O_h@%KPJfYu)^iLqQ)U%o+<|qc1M>gpJ9_K$F~j%_fqAi'
    '%V()_b>(f63dwiiwbqGRY*pKxe9J3Q<#xAL2&J`h1&>GuQq`$)65<Dhcpg}|Tvt@Dgpn$ziT6Z6WoX{*qnF`wdij<M0R>}(F7>eo'
    'O<h3WHrh6o0Oiax-zVW7<ULMgqn{C=NQgfj*=R1;m2Hhq<D(Tr(z!9hmcR{<B|0x}v%+rRwnSCk;>3aht6T_ZLbOV2G|8k&UO2mZ'
    '0y6f!rX`>RN@^S4NQBpqa0W@3OjooXI#ni)H&}DZo{ggK?`6v^K=Wn+d3QBlDQ&uR4p4kuJZW5NAaqvwUiT14J430`Ug++zrkE^V'
    'aoD_|N#(*s;=6i$Gg!i8IZ<-HnUZsFNHtyCIGx&<R8Y}2olT<TEK1G-C8Ff~f|Q)OOjpFXwj-EmtyXkvEb5u}v&B5$nx+pkYtUr8'
    'b`O;k9yi~@*nHD=Q8eMwm0CNRwcs|%(c1Dffslo|%jKEEX}o-vCUA=tBfuSym%MGYiQagmrj2dW81G#j7FyW9gK>ji#hep*tT(Un'
    'G(7k7EcsA#UT=gGeE>gA!v86SKLeCZek}80L!6d>aAo;tc#ybU{@IubIlp3hkR`5xUr`VpZy-AxI;%oeYvu(tyoOM0!4GdIZE7fl'
    'q3m^a6htr2b*Cb{i1%L8JijcuNf}mgJ|sbYOps>*hRt_ndJ2<-s9h>5EIoCU3g_Z#Dh#)X(HY6l2iJTAFm_E<VZ4FtI%r*LbkGQ0'
    'n^c#S3nr!(d(zJPN>V-ht#)sqvG^sgoeMd-zFLn2`5{4`2N*8j?QQj~b?4BkSwqcIzSVbbOPxM!>HoIWX>btcojz+{#1IOUF9#^1'
    '5V22D8Pn^=Q6H5BQ;8n8f8I;CYDs*#R`A2=5|pY<laok4F47sOVlrQu1)SN|DK*X+JLAiN+AM^4SsarsgZL_Fx_Gt<s!G8Q08QhP'
    '>f5&0ZS-9La>M_7qI#w0M=kA#&wV=-3igxNE0qYpKEm^u!ezQLZMpMH!ey(*@HLC^F3hM78f?A*3X@WuvMbVZ+Nrq~oO&5*+Gxs4'
    'Ah6a$3aPQ=ZS<}Ot6~!>NuTa-UnnDQhSv*3$|$J12C9VmfuYU-7L)sm211kinzqOi;4FN)6}P!EWO;ZwUoAs^!xbBB24P&)m7#z('
    'sxF4mhW;dG-nSZ4qhg(vA-j7+?*_6|UvPWe$<|Qqtsx2VBSJh6C|s^98vsonr8@8>iw2qxfJkq0y;r2QXP@&zhCgSi(?VdP9;nyB'
    '8SJg<Y)d{ETc`55+~+=K5XkG`^*wRfMXEmikx)M})ES^+a$i}iZpO9dTXi^mBEg)R=QnL2aAnEKlA;&btFusSeHUy8ZEH0SKdg|P'
    'BHii~W2L28*uPWgP>%7{4Ga{8xY{!%3H2jGJ&#yi?kgfJ;7C|-ngtm1z@;0ult&#8FqkDQIL#9l#*1eO3$ALz&c?R$jZxiDy$0)='
    '=nUCbJyEl6lyUAgM^3=y$(wacgkK-w45l!du59B}ji3U0Z6OFyFGNT;H%^sXks-|j%jE{Rg`oQz$g7do-8glP^IdeOC10{+v2P#^'
    'b?Q^)TWcjp?<%=Qp&2}Vs<j09ErL7`FkHSXlefl^VQ|?aW^_q?05$h_Gjx@tL6&Eb`I5&ske4)|x&YG#Qk{08i5*xUHH02&0nF!Y'
    'd&?;Hs%>wX<~#>U0}1l$gPZ{vCf}7Ah>o(?W|eQ?LGM`Oc_!|m<un18jOk3<I;9(OE_J#$O$(J|+jbu|u_}@MooA)YCK3Kr_IJ2U'
    'R|X~{;mmk`dncd`vt}5;%K($|Z5wZrjnF`k-YY#kZwfYQtOF+dTLU5re9ch<0h7vLA`yN-gy+G8%XCFxGFeaqTbR)4mn-+<c_u!g'
    'P!1&yleZ8%GCCwg-z2TOI&#wI+uS$AlyfFlJkMvTM&kQvSn;q~u8j6I`MRkUNdX;5&4g;~rbmGSp7@pbc2g_!`SJ2ONU^5s^dw-f'
    'eK3wvW4qz+UaLfv^g1t3b>Ep2|Entwoi&0gl~F}P{D=_G0}GeyibnH(l-JZtvw@}cv<37uX9{f1PPEr7vONAzpRUg!%Xs}f^Q*23'
    'TA<b|ipsi9S?WX728VjE4z&2)eE#!S$jI`uIWaOvsf{fX<A=mJ11?OqE1RUavHfM7<<Z3e%=I;O7}qQDp>e_ZaaJwB$}ebS<Q&3W'
    'H)m@$gMn6z3$o5Qmm6ScWaABFH((6hVoq~@oP~JRG@a5d0VeRR=~NtE6m%WcPEUUSj==S*?iZgb{Brlt&<Jc*hAj#8LqnZGFDCaD'
    '_1uUi;hDwo#x6<A%IKwv%|>Me{89{2wlXrXLRr4QeAX9KS1pXXrfsqFZL-npR_opyi?ORT#@RhEC6b23=N~%~?}6%*90~CQLOc&F'
    'T&^oCi>7tU6}Ga~4(9%zl&^{Oq&QO~j;7V-&gRO>W_F=Q@ohV{V|NREv~u2aj6DrMsAPK!+EcLhBxP5JU$9>?>IRBYU;Im<XronE'
    'g_bx!EY9-~#bv$1jm<D&lx913=z+{)V{=Q%4E);0W|nerxdGOM`f>yLjm^3qp*=;dTi>d-^T`>dyQq9yr~bJ-*PY93LAvJGEVGG6'
    'Xzh(n3G!otJP$BjzAI|31vBvu0_!<|!9kcYqXTTx4lD~V!Q^QNfk&6|@;P(~P!n7l)vMMu5x|{{9y*s|V`B)FSO<2u>!B!dTygAz'
    '?Auf)9Y}~D5aL;2VRK!Pq%)2Uu`^+eb4x?-XU#RF7qN14{*KGwM8`&%p86)F2FR<3Y4~TTL<-nFC{@=>(tf!|4W$`YoeLllUO&R~'
    'V8Ug(GJk-Ol>%U=E8z=M0cb!|7aD49h=!;e;5tR$*g7fz{s6&^FZh&cX?WFE0gwnkAj0!F!ezRmamuJD!_WKi{A&hj8%PpZB(XUp'
    'S!r^O7tWzcRZZpL5uaq=V&C+Ul6Bq#=q{NmV6uCBX{E1x#S5DtNnIq7@U9--9E{|1T+z_Pjxx%@@<3vN49xk__r$S>rq2_*85itk'
    'Sbmt(XVZp}61OS&Z}<U>2A`ep8^?o_wMMh^edX%HQ-J6axt@%5$pn)+Ykeh`O=I_44_?1rfM<e@{erCrmDtMEp7Kkm9~tTlY%#fS'
    'pJ$nOD^xPC=7O5IwMX+<E?~p6%&)-Ac=2ovq${J0@vVj?YOk%f$~mwN#5$816i273?}@TRQ+qNa5q>~~bC{CPbVVICP?Hn@TfJCs'
    'hF>$b^p>(F^5kStc^LqH`DMI#Rt3OU#T0XTu%T}P(#ci9t4@ce)&k7#9yTcHJzTL8AQGFkS6?K;4~XzQrf`|AXxa~E6hp(XCRd}-'
    '`}q!zX5?z@*kZG=6z$Xue_;5E4TQ3qSM0o8?=eP!*}b88`KW6F>hcuJAPUhT^i89b^IaOAWf%Hj`bvVGYX58DxtzR(P5KwSzGk&_'
    '*QzUbN~|9l>v`DXvR{#$Kp0CQ9n1>l*^ryBYATaQtpL+v&dOZK55H!g=Kbbk4o`gxkYCJMQ@y#rd=9((Eo!UFqb!3i+e8o1V`qGb'
    'u2WvC&P7wn3CHYimV1!J>+6|9(z>f|i6fzYV5sMTi_3jQJ-kU`fM+w%QUYg#e6X_onPnbW7Ga2E#ObOo(2b3~i^{3cbd9nNMPpQJ'
    '>WEFl{*^dsYg}>8WKE|w(?9~eet<JL!sNNKl}|UB<E%J#l5#j}+mX7je;yjPjZHhh#<BB$F3x6N#@^4Kq9<y?)HdKLb%p}KP`A3S'
    'snf3uaKN(mrGsI<+!w(h`#-gtbrR^u1$rK+xV%?X@VKc{hsd)Q1{j?C7r0H)8{}s~E{iW3SG;z{%jZzW)fK%-eIHPn*y<(?PcwC`'
    'ail8^g>d)Tb28Sw;?y}2y{Qc^65>aMcpg}|Tvx`h9v4i#W(y#^n8u7Hi{0W^^EC@*S4{niOy}j&IYcqGCZe<hZj<$~Z<9CC8*N)_'
    'yGV7|)oS<P)e86Y^H19l;sPjj+0_!^2Sj)lPuNUXW_^QGp<-F<8;juWOr6uwW}(7kO5SEoBR`^<E}tz_s4lFuruPYhY1;@k`L<07'
    'QmsN|_o*Y4Q+LH%oD6EJ7b+6s2ZT5SEKIH|0+x|r&CgbRxdzUP)IgR9%|eNP3i3AtJ}dHu&{FJA!Vngn*HKjgk^L*za=b+T=Gg#<'
    'g!j{szhQG+(fDN25eUeS`Hdqp8_nA-!?VY>02?|2VP$qQUOWdTR@Ft5Mm3$oq%c@zfOKkl8|x@@26Moc^%vY%w&M0&TTe|Q{D25&'
    'Fonr<WjX@my34ZB#cpVB4daoQrGf08%UXwv+s>>yg>T71tHF0M1=shfYeO>D)j<;6y{rZx=j@8zY8k@URu7N}KOn;MNWx{hGOqwV'
    'LJ2%r_g`9?S)A*fX|3}5oEk<VG7!IrX|*+e{&8kgp_5h|o*}CsaJc~nqsAM^J8<5jgLZkGg;>=>qeDd9d&1auvB&7JsibrR`#o^|'
    'jp&+Ruy7%u^wX+K-bkn)80rjqF}bg3Fyp3)Khes>UtP9v$5nf`HSs6SQ<L)(f1;I%|NZ5&YyVZnpj!v2ZHAWw)NPv#bzqbYzD`ke'
    'd8+$(n=%f);@EkSsi{5jmk>W9#Ph(y<+`G>i2MjF;P{2g(?n=SC9@&FoJpf(fVMo*+0Mp4p3!D=)5<8C754)ZlwP<W<gFAY$sAm<'
    'iPOev+`*Ou&wKn_Y|S4RYGH+g?Gb^sQovgbr@$2($F)ARK)vl%>QSlC`F8lHtweU9-TsVlwsgG7Ufo4cWcy7Pf8BgDM1)cnjW)$u'
    'XOU>WeLeha-n@GK=B`a&zy8DByRU{Tel=j%emTcI)2s4(5QLRO@Z1hT9)G!9S)>kU#=?&LN>dW7nZd6yFGA0N%HgQ#niE$(df(|7'
    'A$F8vZ|d|7&o4f^4x+jKRo8sMTN6gAxw=>*5q?C3=fQ-_bY(NHNz&TDiqsB3Ff<!VIh`-(E>-^d<JJte!4S=*OPzZe@N|9yE5oNq'
    'COOlSwVF;p!5%vubR7o=qTTdaqn*f*Tz!gBtQ=|sm4y0{p`J%9F87r!9F2`WqxkNlS^5O&t@6jLP$*muVT@YQMp*F)I@hK3hFY=f'
    'o8H)jZRonz_I(SfsWj9wyI1^faPYq1hQF37sJ4K$MEC&_&R`0Y>B?-l$Cg@H;rVH!=FZv1=VwQsyivo-=!pD$sD+zC3!bN41h?C5'
    'flzsFMb=l{k?oYi&UYc&6uMR^8xnR=)p19?Jk@<_j81%subxZ`yRSC+LIVA`K+ob8oA-+F%8cr8PM7RBZA!yAzWgy+X*j2M?>N=f'
    'h3kg6=_x{IV{CNev?0{NhAOz?cE1-IQOy!vxMu_?65&rq7mm$z`?h7x3YkFJ;qO@)wgo4~?Od5Pp08ELi)XuOl`+M5^khux$@j?y'
    'vNRw#Rq}<Ct-`9k2Eml-c5o8m^&_0Y6eiQ{v@i93WzUr~%s2pnUWVh2FQ%w<8Vp+Jn*p&y)T!^ObtXck*4J*bXi&o7xx#`(G)Aj8'
    'y(GjB2=P3iaJjCqNEumWNDEOPw?q_&^OYkoTdXp)ex*>!N{(J`fKyJmzk#g8kEy!O+JW|g(3rOG6q0e|`liD=KBJfCy7N^|%e&ka'
    'Yve{2T5BsNNRS^B<avPM@?8<YXf+Z5K%14Ry>|1Z8m+cmLNA}j@XAzHE+O+Jk8dE`3sa#gzz}x62TWug_SU!<siD5DV`Q!OJI5=O'
    'vv)<aK#5mqZ8K{L@?(NL4=`N5D;wDBam|KcDRsS^w0N{?<`fEHtAwEygt=Vw5yD*VfYlVZ+(5R333W>tN)!|}zE$93?{vV}`?gLA'
    'L;DZk<#Ef1^K;+sf|M||mt!Qzj|p-HVVHbZW~DF!j3aiCZ#>bWL$+1FINp#4v)JNzt+(mod1$GMEG~lc7=m@d+t~HPU*4EX<gncf'
    'X-M)?cg>L#SgA}7lL$W`!t<EIWxAq4z8%LdS^?h`n~A*XmodXXf45~w62Ldg>EwOrD8xqfp-ZNcYN*<+*=w~7IIr+5(E=rvXZRB0'
    'M}&ADOSoKDBs2pfDa;ZJCG^05+E89)2F4Xj%e#(RuZO>8p9L=io6ZfxLTo}8U8_iYWj!^0-y#K9X|+=81N^kUc-ajSftlI}C4qii'
    'pffnd<h^}0kLOn_4T0U!MSC8|;>&@hb<wwpj6&*TfW|h)wB)M*i&yeODDAVCj3^S}Pp5sxWxAq~%xG<}ocJ#*9@w*23A`0)-aUXH'
    '^j|Lg1a>OB5UfIo!vluY1~Ay@zOS=W3A>#dgY>CorSch3$Rxm@%0?xZ=ZcVIob9iXlZ{83QO7oo+<4wtcCx=lOCB$sgOj?Hu@s{V'
    'x{Cl_Ve7r3&?#Mql)RrzBU8^S4x6yWYInLMzN^P~9!t0^S7zTfZRcygE<tC=&jczhGWKngQJS&55}9!qKc4YB1IEJb(}!u^!VNEb'
    'z2l9!yb33o$)s*ghEo&FW<<2<;I^_bs`E-|8F%j4QznPV)nRZ8sc1O+%9Vj<4<1zCG>!K@dDFPAqY&z}^{m=&US-{jGp{nFK_SA?'
    '=2aNP!R-JCH#r1P?-1l6n9G$#+dvRT3soByCI)&5!k$3Q>Dqpa!(cr>Yr0(Y5k6h+fZGPTzkw`e`z$bBt+b13c;O)*l}df@K%1sZ'
    'y-sxu-R%CJ{N-`WqQvJm<vmD!R~daI$d3u~EW)t)u875eqe+fmF*E@3a|O0dmFQ=}V=(2A653YTrg2dXNN&KSKI%}XTj+NaThYms'
    'S2UuZ5syJ4{HbU}vze}F`ZT%Y=(Bwh*W^R=vnC&H)hhb2I>GXak4I3Ct=Jx4J_jpQxl(CPbP?mgxY#M`Y&X=3zN^H$-rYj5q8V}x'
    '5moAx>Wpg%@dHAf0Tw3L6;&xZj1)P9MV(@nZqcM?WeR}KkB>l4Dxpg&>xD`v2JiJ;Vn?g|1WAXHb%D!qlzTASa&u>F0Kb8I9#=#a'
    'RMyMQ+pwYu=M8eehi7AjYmx8r!zsf)jh)dcs5tzvF$L3yCb_=S&JpZ4`z3Y#kh-{YZa$@n`^SFU#(6N><K?iF<%(~cw{P#(5Nmg;'
    'unz`Df@Ko2&mv^=@W!RHGN<Z^Y2kRH#Zc6c-9g)PD}tigqKU7WrfVP0+l#tsW2@Q_d^8@RQ_A<or#i6V_RB0v*IS5t&j(~Az@G?n'
    'kIi#Mc;Y91oLg|(a9NOOT=?pkO+?}A5f6DtSt&=x%jYm9n5v)xy0Zz5ajGG7;DgdlpRf|B?0&EFAcyV>^ARJkQX5tz#19DZJg{)N'
    'ZfBtqiW%Wsq6a$cEmXn^Px}7aSx~8pDX2QHNDqZzpL~j1wZ0=;X~8JSdtBA?CWulQQ6#|Y2Y4P&xI9-j*Et(DUpy>mW&6f>KdV%<'
    'ei`zim+!d{P9WLPLf>N3QwuJsWU<FeCOWkLxLIN7T(KXnML@K=iH-#MAwkZ-3X|{3R1hXPYOuVov_dr>sBH7lU_}Wb>jA1^#RGJ_'
    '{1f1zA)217Z?z7DltO0!byAgP@%y*M#T-$1XwPbPFCqS9cxYU%E7PVPfyJs7J?V#vagXaBGY)7huhU}!0n7<wFU2#VoFitN)>DYS'
    '!PfSqZM1#FTKs6W`_NjE>%Cr9UI{wYc21B$KP=Gm7{%qiB8-~+-NK5VjT!!$tM(X1wWnmE2hoF@EA7A+*PXM;G;K$&>8SHvtCJgk'
    'Be+W4x!u!MeS>cJ7k_}Yl10(#Jvs^X14EqwD<=095ejU`8^<jHMq7`wO&o;$A`bfL!&b^O*nw2TPi=*qkX^xn$FA6)z7cZ7>YoOz'
    '+VdkYUfUi_Km5pyRX#y#2<kwV())Yu*ROmRY%#p-a~x0*t1@Cqq#qdRdBEZ_U(sl3Yyk4Ll|TKOu@$z~JXh#%Ieg*CZ_|Zy=;G^w'
    '3%aC(?sOBH9usLDQldI+h5ghZX|;d;K@%If%7`N2T|K-R7-4c;5sdiBsKIGg&j7twVa8C{RQ1%vt4{m8S%cFnqMrAc&*Dj4h5{w8'
    'Q)7Fy5Ovp3*C!WM9mVO(Q{A_|AcFSS96Dhr)SdxJh#wK+46rb{u53dGCNnu&aNqm`Z5uV8|7h@xwv8J<&LHs(I<K{z6SOz|5$JK3'
    '>=QXcW%Z{?uR@h^Tw@I?ch<boM(fn~Mzy^g%K4ad7ef`Sx;)oi2l?{2rQdL+HKerGDr1&}`k|qo$1X1S6)_jWv|YNi)LzbS6u7y4'
    'UC?>zf**ygL9J{SIY(~JNDq0%xJys=GJ=HFdd>Lx*lc^g6n4*-G^|!^#&b47>J}xNIX~AjAZ(EUbbuZ@w9&K*4Mktch#~BENbz`E'
    'hm<4bvb;mBEWmMcSw@2>yh+49zlhBv8<)(Akj+gdbF^a2YC+=+je>d^gl{S*e77Dn>EtPOu2I8#M2t@RN{dLen+NM|z=QpQm&%3e'
    'UA@gGA$~xJGl0V6x+38OYo`rY-~k1Lo|~4smw_ke@3;(4Iv}SyX#3Wy-X|YT*TgndT5R3jpRlq|e$CdO=!I5aY?Tl{AjI={!sWW6'
    'vC*{W!<Q!%;L<-W)pg_567r@!hV5%jmp)$Bt@EleCb$8$Nq5d0?|ny=^rv^fy`hL+iK^T4ffI@ECnD;`Wx1kemz}t6u(E+l)(1V4'
    '!Zt6YI0?m25<y|#cP(0kwzHk_=sVR^Do%FuNG(Yx;0mdCQJt<{oJfct5aM}2;c{J3apERB0|eI20G$V#0m>!?O&gvp?eca8xH5Vl'
    'FQ1ijqpCGZv=O}x!S|S))x8S@D%Pq|b~8zxXuV(45+DJV+GUD__yHl#01K1r%G3uY!kO~CPmT^?X24=GPnG_pl>>Uk96>8L7v9;L'
    '$pG-CJ6dNOX#gt*3Be4%IEL7nVO<ZWdPHrTHkjU}zK_(X-uIg7ND#nhNQt1ZM@8BC`DqYHs6Rb@YcBVd*(OXCky(!a7XsHvFk2qg'
    '=wC#K&FmQe_YQp@6-2}ad)Fx62a0t%YzEZsQ+I>c#4lM-9z~3xGPFpL9~9&as4)4i2vjC*Yh2lvL4$6tZ*5-$reLws=gEdbbwj!7'
    '!1sOMHEF0mU00{KhWi%;w4AjoHr+(vvofAYgdY*%SukNUU71YUL{K)%^~;9~lZatYjbaqfD!W|s5vE*jfL)lp+(5P+hE+w=l4&{!'
    'r`6e}3%v&&eP=o}b*h#9BJlbKR8A|^il9rqYDI$l2~{g>zALI$W}E<?vW$W3`DZ>d6kdph4i;}zCJZeNRh#ZoFvjcQfpo2nl{PBT'
    '955*Tf?wyH%vNf10VKqa2=P3iaJjCCwXBJznTlRhI$I1?EWVJTiY`VJ*QfaZw|8yJZQMxoeLusmTaExUu6~<qMYS#~D=XP8zp&=&'
    'XiJe)B&BS&%KyGSGa70r4agZ$0c{6~inb++7y#Yppc{SRghnJ~L`nQJ4wzQttG!f_KB)7M6P)mc&Ax$46))tkAmrn$V#B*><v5Ah'
    'lp)(H$0@d>!UmjTgryXx>1&XI*wu_pN;Y(<iG6vRLdYGZI7b7ah1?McEu;op)o3Q1mf}o|W-JJT2q=$|SQ}22NutzE1u`M$*C%8?'
    '?B;Nvwr4EYrOUjiA5+xFdCP`<lXwgIU}j;j`iv%)9@dxH+n`$5Lz#h(^Nf{dHiM7S40X#gsgj(8DoQA51z`}N;R(_a%gok1pEP}l'
    '%6S)?b8_(#?q0$zoMJ(`X*J6p>jLa(&j}9+Dt+#cCEMn)aVP_81hl{(nn6WPxwnB1v-kTHW;7?1*~`{!h9AudWv^0hU^+{Mf=VM5'
    'q@f}y)mjM?o5WGWPd>j5B7KEQQGfXq1m?3tU1!^PQ9q`rkMoud`zF~!T}S8E@us)ZMAde-jnPyNo=5F-yn(ip4I6j7bq`=`F8%NT'
    'qp@ttX_+)!@HhgK@W8}`8VymDKtPn6OCmj60~zrN+K1?#^0m@jUlMsCKaP;w2xc7bCIw4FZy2@h9L7VXMf2Z)UiiMun;ql=qpd(S'
    'w;MA3;A7Ong<EC`OhDs=CscFfd@VFj2~a1@GGFJwcS$@z<+xA4aZD>-!jB>07EZAs-6W$$Zu*s3?{9{U&-mU(WmYzk<6X+EWTLF;'
    'Hg0(&i5S7<WP$-CCPCv63<=%1!)6EgNPluWBn!dQh+`+17jX9iZebA%&P@x7=9})%_8S|m84Tjr*!R)4tex>RDv1e%oJvY)Bp{HC'
    's*sq(4VAQyInUe7eW>UGx1+vknQKp%m+&J<_&Ax^kZxvQ0J@_<rV;oxD3B?}J2LaWT8&{=0|!5ei(%zXvM-hZsNDgFtU2sEE%#mT'
    'FuJR^Ga0Ykxg(f>11M{$0{R-)JKera<UCEeVv!Ue!yrk5ARtLd-PFMWn4ci=8l~O49=ZE3TL1J;xuBI$OdYRNE>+z3cJ>nc?MbYK'
    ')+}H)t#w+TmZR;>3BV{0a@c8l4|yniZvw7HZ*S}wIh(=9m;>B~O2=A<5G7HlQf9b9n>6APb3+?ycG>oJsl8X?g$GISq0)|N#!L7y'
    'B;3X+<48BHz_afCZp!X=qaf&@l>jxCywOc1Hf^_*&`=s$U2I>VG^ibA*v2E*?3PVG_-HE6YlKO+PdkmE5|PCCGyxZA+BQwONt6Zw'
    'cSBIKJski(aP;6SSWi=~Y0As_(d2xbtZb+^t=6a9uod6oKO@YDVPOKb@16*DG-&I_e9ki59(S;LfbsZf;?xdGw9z_>h~Y6|Ne~*P'
    'fPtecqxt=-y5;s!J}(X(^|waOJ#Jpek0Rt2g0bM;B!cPbWxLnSmN6s&|L1c8+L)DF^!U|`l~^`oe+5x(DN%t4X)K8h2&95)4%`v1'
    'v`aKg<GjB4sJ3sak(w9quOzC?hI7-rYkb2fYDXnC2}<f=g6a3sK&_keBsxh+pd-zZsuK#3h?FOB$U-;XFs9`Ez#r{v>mHIq?OPJK'
    'rW7ya#}V>TTCw8YBs0a<0QzZDPO7)#+xC>C*%3x2`FKehx}!+I!|-G5BAjM&rc47@OmYEC%7_9XaS}u9rZqvks`D}wxIfIjT<wHU'
    '<#gSez>D}XM0}iBY*;s~01fY%g&VVFuWVC`(MAnQr!fwDxP@!`HGVhfGji#kz(Owl1B_nex1BOvvP&8nl1LgPNfO7JFat^KrrcS#'
    'uJej>a9_0Wkfa5ab<Zzudv$stKaP;w7-k&rrgc;69b#0`UCp2MAcon%_t8vEO-_1AAs|se!oWbP1P`gEJdPqaRn5BRoY!f}I|>fa'
    'Hscw^wZ-B^{1_rW&L=jko0RIw&6HBlhDxcvzwVsVYci)0a>)akFtiDSR4T0^VnR1Y3Y}l1quo}YSna!Wek+9HMf|Jj&S}NENiHz4'
    'Y4=RXj=L4p6-e$Qp5-1wG4=psF<O6lBya!u=%Yn4rBmk@B#amps#NnNRxBc#NRk*QykcetUJ75A_K>)KU*g{}t#}DPhJ;&K#e#Ix'
    'x^tRM&u3+<nJXNriVf~nsNS2oqU<d-yD^_<uBaXND*XeD1{iDNmRiyzHG&Hka|(%3j4~>SaFe<6f@m4zD+?YHEu($ritEf3FXYD&'
    'atpy&@NQB_n4z2Q&&=BWS%4;LP^OHMeRc~q_IrCnN7Gk`J%430{wTc=x0Va1BA^L10q78E9TX7|X*Uta-LlToymqyH#LP<-k9ga~'
    'wM)#)_)%nhoLp>ZH_du!ol#w>$*nXNxy3F_5;^QkM(N(dm2`IDN~-Mi(m%j>;Y#Y3ULwM9xl=_njj0Y}ttE{dCA84_odMhB_6NI{'
    '>K^r1F0K<=ypSJ9$Snk8!MkbI|6!9Ssli@53>glFd6JxeA9<4PoTt%>z-10Zq%|XHKtW2S6BD^<O2+i;wB&AM{VnH<6O(=Fy=z+W'
    'LVg?}AEy-?-c7SxRByKc+iELgwlDJu(5)6_`!XfrdF9C`V?MuiVSLAZ{=)-|mvwQQD=8%lX%rB{C}&K?X{2%e12?xW?Yhp>J>`#d'
    '2kD;AmUMmV;)VP;LOxC~HoTh_ecbbl-VuB}2ruZ{!aPZe;eFxcHtWSwBt{Xj6>|1{G(V%Q!)_Wi84-a>bZS5cNtz}`Q!Ya{whxuF'
    'wYIH(@EUD3;ICUs)&~VRzqav$emp@RrzjilO$!Vln}kbc4GiE)Dn2M`srOaor^;T{(v0#;H@q$E>|yvZmeI_q{S$;5znH|YGzu6?'
    'S*p_5QCNVQ?Rzl9Uzr}Db<ER?>&#0p;ztniabmGy-8AP~pC|)%+h-UJu&<^i*bNpsnj!=C3>j+>fOg6yaX@03C@w?-CQd@eO!MW&'
    'mo~o-pidn*D74d4iDO5am+&J<_&Af;kZxLE%f9HCrgrz&z>NlSy#LrHh(PfjZZyNipt&;at%@nYUcY}lbyJ8PS3R6OPx##Aw7O-d'
    'h((GfO7TGHkOoEuMt~!CTDz+AybQ0Pynpr1OujIHb9=`N`qx$-z=nI1+-aMLg048WB~Xol9;DeQwU1-CJ<Dc1oS+-s76#poK1wml'
    'Da9m0NyACdBs5VabVMNvBk6`>`0V@x<vk6D=$!K8;+R~#h#y15$7#ieb(3g?v5hy)>@Z$HP%4Iv(Dr56fU#RIjE%e1%#KL4{sG22'
    'Te`Jhl2Aoa5{4wy+GrMqi3xGx-FVl`>|<TG++Ouw-1N`eF0LJHUdWFl<Q9Ul;N7H1HDShE#%zbGQ3hrZ2`$-pyqcsFK8zcohh5EN'
    'AN=;j`={lmasjtLnbI7Fl?ys&<VcHXvdJW(U@x?zg`&eIo@8IZ1E+jPp`Gyt2D?&KfpTIq(inS{tRl`PQ)$Y8<6d$TNFA$`DP@2-'
    'stzi}>?$Nc`D;ZSwXYN0CHxV09@hRfVF!^#GO3^qhMWdIKLsB@E_QL?T<ih<BpAZ8qnF!nM{dVC(*|r`nl&r3>+-V14PHF_a&dEa'
    'y>4$7p8@({6WU+J39WH&?$$*!9xkAKi>pTY1?BGqdq>m{RBB1o-wAm~$eS&!zRFhXN49=Aa%`jNaLZ}C*|gp4#`wZl*}kgwRkyFE'
    '6$R41()QINDE$yPwc%5A!?fDpEyJqSgPn)$tsnk$hWdAYdUn1DllN!;T3q~yZ~qa2q7S<`^t|4*Fod~>_I@v?U{n9zmjP7&+aJyr'
    '$-k56=Zhf3kBCokq>IzD5BPZP@X^_ai}N75c<{ha!nF3IzdQw-<>lwgYeX%CxQ6l<MRvQsTjHM;B0+swl|!Vvtq{miGqYRN-21Jc'
    'ZR0_+_HQ57{_WQCJ_UoPI@+H<u5Z?h>c3TSx6bk_{K3uTqsp#|U#s7;W~>iU5TpwnaeKG_`E&3dRW}NnHCqHf$EO#IU)teTH+M_?'
    '^z5#@T(_c`t=CnH-i>y)`ip3OcYAx)O}z^axX-RG%SP4_6+4OkfS>yjmpzCVD66L*e!&58d)u>3mn%X@gZ1Z0nw+=WjPpi`Xx{xE'
    'k3M+*`S=l~q6thhV7^$9`gPT|<*JsS76$<M!y+!LqQaA9w;<8kdD8x6dGq@No;H%X`ZZ%hHltLus`EliP=tddIXAMdlrXd=M(4mP'
    'L3yqOt4)oQGa}cSM%WdSK&B)wnt|_@jTF53yn1(Xf}gy+ef!%@SzWD8dTc+rF0!mXxfkLjTO(61FOkLnz#rdUWq7*1yI!3%AWJEM'
    '3#xF*(7FI3*r$_iIV^5a1)5K2b)qUiSF0b2)qP_my-Cl{J|Wh02iU=kX?Ng$oG}Mc@d8Dm(!lW;pXC{j3!pMZR8iwv2m+cGl#!~S'
    's?1phIu~_bXG~QlpEYB4g4|y%QD?GZjYpLAuM2#CdGq_pVAd_M;Gn=YQ(AmF=|pW&-z<O6mMG!NoByF`Ebp$W)#6@kru<WI@#E<t'
    'JVg+D-%j~)l8hG>R5hMNa-348D#dCdaOa9T<BUL65)c`wGfhZNDav}uGNM@_YC|d}=Wc7h%<znZIMJL9PKr7&amt8G>qU9FY<BOa'
    'L9-%5h(LyHbo+<@G~D#1gUR@`#nDBBp8we1KcH>R(#NS$V>GY0&T#VxDRC%K7QEDo<aJf%U__<xTN&iCG<lwzoO4l<f*Ye~CTCBr'
    'xcM!|JuDaP99JXz*GerX1c%18)la3i6Z4Z>M9$t`+j_%hKR-6?z!se(57z*#-PXi^Tm&L@sT7smRCSS)Qc{@}RZ%Ocgw|EfYAtwK'
    'QXsWP9hMao6*r`;D!^kB%w7cKq5I35yVcbn3q0kt4Ah*iKUZvV4<`?Qdyvyk7OHzBvej^I7h7tHdig{#i6kWopAd{lVRQomQZ?Ve'
    '9jAumSzXpO=Otvg`HXP<M`loz^D-Bd7;~(RZS)eSn_b<te6_Oe?$E*>Zf=97+afLtTJVfZ1SD1!LXc8(ikeCdW1v}G<yz57A|wlx'
    'ZX&4=Sy@2Mb3|}e2?r3hy%H@R_h!%HszK)E5UILzX={hI*wDWJx9s||MkMIpxQ$?yFpw2Eu*fnbq#6{}MJ<X_8&GA&s=QzdS0tB='
    '(>hnpq7bEd&S+L?S<RM)?E2=qvlJU?rufYTJDK$0))}r)-B;t&D{y0TU2|#5vQVr<Zq0F`f@dVdt>#sUBA`u%C|7{0k%Vhua3fe='
    'WcaW0Pn_P?Q@7Sv`x}eLkJxN*cVg?He0zQrDCD{-N+}BD(5yBEf>2%3oY$P<H#9<YMRHjnaB*bfl0#Jyj&Cw`sp;#?Z`zZ8`SLK!'
    '^<AToZyLj9F|<TdG-Ey`t*OwT;k)yDdy;*#F;F)a<lPEau+f~xZGbpa4LuX>v9&weq7}McqS|#1XPfDBe)j%-W2$r}P;*p8yCOoX'
    '?ELI3ee>mS{|7Zh(g$S42LJ'
)

def _v55_r12_historical_registry(gcs,bucket):
    """Read checksum-addressed archive; automatically bootstrap once if absent.

    Never overwrite a mismatched object or fall back to mutable audit contents.
    A permission/storage failure is a visible hold rather than a fake receipt.
    """
    import base64, gzip
    key=V55_R12_HISTORICAL_REGISTRY_KEY
    uri='gs://'+bucket+'/'+key
    configured=os.getenv('NCAAF_V55_R12_PINNED_REGISTRY_URI','').strip()
    if configured and configured!=uri:
        raise ValueError('R12_PINNED_REGISTRY_URI_MUST_MATCH_CONTENT_ADDRESS')
    blob=gcs.bucket(bucket).blob(key)
    try:
        raw=blob.download_as_bytes()
    except Exception as exc:
        code=getattr(exc,'code',None)
        if callable(code):code=code()
        if code!=404 and type(exc).__name__!='NotFound':raise
        seed=gzip.decompress(base64.b85decode(_V55_R12_REGISTRY_SEED))
        if hashlib.sha256(seed).hexdigest()!=V55_R12_HISTORICAL_REGISTRY_SHA:
            raise ValueError('R12_EMBEDDED_REGISTRY_CHECKSUM_MISMATCH')
        _v55_r7_write_immutable(gcs,bucket,key,seed,'application/json')
        raw=blob.download_as_bytes()
    if hashlib.sha256(raw).hexdigest()!=V55_R12_HISTORICAL_REGISTRY_SHA:
        raise ValueError('R12_HISTORICAL_REGISTRY_CHECKSUM_MISMATCH')
    return raw, {'uri':uri,'sha256':V55_R12_HISTORICAL_REGISTRY_SHA}

def connect_v55_existing_historical_rules(storage_client, bucket, *, now=None):
    """Join historical screen passes to exact frozen rules; never promote them.

    Reads existing GCS objects directly; nothing is published or re-tested.
    Only an explicitly implemented original predicate may become a forward
    prospective research firing. Unsupported atoms remain visible holds.
    """
    import re
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    audit={'status':'HOLD_HISTORICAL_RULE_CONNECTOR','historical_screen_passes':0,'raw_historical_screen_passes':0,
           'frozen_systems_matched':0,'executable_shadow_rules':0,
           'approved_executable_rules':0,'bet_authority':0,
           'repeat_validation_performed':False,'recovery_mode_used':False,
           'systems_held':{},'by_family':{},'source_sha256_verified':False,
           'historical_original_capture_certified':False}
    try:
        raw,registry_receipt=_v55_r12_historical_registry(storage_client,bucket)
        audit['historical_registry_receipt']=registry_receipt
        doc=json.loads(raw)
        if (not isinstance(doc,dict) or doc.get('schema')!=V55_QUALIFICATION_SCHEMA
            or doc.get('policy')!=V55_QUALIFICATION_POLICY
            or doc.get('uses_2026_outcomes') is not False):
            audit['status']='HOLD_HISTORICAL_ISSUER_SCHEMA_OR_LEAKAGE'
            return None,audit
        records=doc.get('candidate_diagnostics')
        if not isinstance(records,list):
            audit['status']='HOLD_NO_HISTORICAL_CANDIDATES'
            return None,audit
        receipts=((doc.get('source_audit') or {}).get('source_receipts') or {})
        frozen=receipts.get('FROZEN_MINER') or {}
        uri=s(frozen.get('uri'))
        match=re.fullmatch(r'gs://([^/]+)/(.+\.csv)',uri)
        digest=s(frozen.get('sha256')).lower()
        if not match or match.group(1)!=bucket or not re.fullmatch(r'[0-9a-f]{64}',digest):
            audit['status']='HOLD_NO_PINNED_FROZEN_RULE_SOURCE'
            return None,audit
        frozen_raw=storage_client.bucket(bucket).blob(match.group(2)).download_as_bytes()
        if hashlib.sha256(frozen_raw).hexdigest()!=digest:
            audit['status']='HOLD_FROZEN_RULE_SHA256_MISMATCH'
            return None,audit
        audit['source_sha256_verified']=True
        frozen_rows=list(csv.DictReader(io.StringIO(frozen_raw.decode('utf-8-sig'))))
        by_rule=defaultdict(list)
        for item in frozen_rows:
            by_rule[s(item.get('rule_id'))].append(item)
        ready={};holds=Counter();passes=Counter();seen_systems=set();seen_record_fingerprints=set()
        # Closed original-atom recipe list: only where the original source
        # semantics are directly observable on a *current, paired* quote.
        # No arbitrary unknown atom is assumed to be a BigQuery field.
        market_atoms={
          'DOG_3_7':[{'field':'CURRENT_SPREAD','op':'>=','value':3.0},
                     {'field':'CURRENT_SPREAD','op':'<=','value':7.0}],
        }
        for candidate in records:
            if not isinstance(candidate,dict):continue
            fam=family(candidate.get('family'));sid=s(candidate.get('system_id'))
            key=(fam,sid)
            if not sid or fam not in BRAINS or key in seen_systems:
                holds['DUPLICATE_OR_INVALID_CANDIDATE_ID']+=1;continue
            seen_systems.add(key)
            recorded=candidate.get('full_history_statistical_screen') or {}
            screen=v55_full_history_statistical_screen(candidate.get('by_season') or {})
            if not (screen.get('pass') is True and recorded.get('pass') is True
                and recorded.get('policy')==V55_HISTORY_SCREEN_POLICY
                and screen.get('posterior_prob')==recorded.get('posterior_prob')
                and screen.get('decisive_n')==recorded.get('decisive_n')):
                holds['HISTORICAL_80PCT_SCREEN_NOT_VERIFIED']+=1;continue
            audit['raw_historical_screen_passes']+=1
            # Independently published aliases carrying the same historical
            # wins/losses are ONE evidence population, not separate support.
            evidence=(fam,tuple((str(y),int(v.get('wins',0)),int(v.get('losses',0)),
                     int(v.get('pushes',0))) for y,v in sorted((candidate.get('by_season') or {}).items())))
            if evidence in seen_record_fingerprints:
                holds['IDENTICAL_HISTORICAL_EVIDENCE_DUPLICATE']+=1;continue
            seen_record_fingerprints.add(evidence)
            audit['historical_screen_passes']+=1;passes[fam]+=1
            if fam!='SYSTEM_MINER':
                holds['EXPERT_NEEDS_EXACT_NAMED_LIVE_RULE_RECIPE']+=1;continue
            rows=by_rule.get(sid,[])
            if not rows:
                holds['NO_MATCHING_FROZEN_MINER_DEFINITION']+=1;continue
            audit['frozen_systems_matched']+=1
            definitions={(s(row.get('market')).lower(),s(row.get('direction')).upper(),
                          s(row.get('condition_atoms')),s(row.get('underlying_sources')))
                          for row in rows}
            if (len(definitions)!=1 or any(s(row.get('catalog_exact_duplicate_id')) for row in rows)):
                holds['CONFLICTING_OR_DUPLICATE_FROZEN_RULE_RECIPE']+=1;continue
            m,d,atoms,sources=next(iter(definitions))
            if m!='spreads' or d not in ('PLAY_ON','FADE'):
                holds['FROZEN_MARKET_OR_DIRECTION_UNSUPPORTED']+=1;continue
            if atoms not in market_atoms:
                holds['FROZEN_ATOM_NEEDS_VERIFIED_LIVE_SOURCE']+=1;continue
            # These conditions execute only on actual paired sportsbook lines.
            # This is a current prospective signal, NOT historical validation.
            conditions=market_atoms[atoms]
            definition_sha=sha({'frozen_csv_sha256':digest,'system_id':sid,
                 'market':m,'direction':d,'atoms':atoms,'sources':sources,
                 'conditions':conditions})
            ready[key]={'family':fam,'id':sid,'direction':d,
               'market':m,'conditions':conditions,'source_atom':atoms,
               'key':'SYSTEM_MINER|FROZEN_V5_SHARED_DISCOVERY',
               'independence_group':'SYSTEM_MINER|FROZEN_V5_SHARED_DISCOVERY',
               'frozen_hash':definition_sha,'source_pinned_sha256':digest,
               'historical_posterior_prob':screen['posterior_prob'],
               'historical_decisive_n':screen['decisive_n'],
               'qualification_level':'HISTORICAL_SCREEN_ONLY',
               'historical_roi_certified':False}
        audit['by_family']=dict(passes)
        audit['systems_held']=dict(holds)
        audit['executable_shadow_rules']=len(ready)
        audit['source_uri']=uri
        audit['historical_registry_uri']=registry_receipt['uri']
        audit['historical_registry_sha256']=hashlib.sha256(raw).hexdigest()
        audit['current_live_recipe_coverage']='SUPPORTED_ATOMS_ONLY'
        if not ready:
            audit['status']='HOLD_NO_DIRECTLY_EXECUTABLE_RECOVERED_RULES'
            return None,audit
        audit['status']='PASS_RECOVERED_SHADOW_RECIPES_NO_AUTHORITY'
        return {'rules':ready,'report_sha256':hashlib.sha256(raw).hexdigest(),
                'miner_rules':len(ready),'historical_screen_only':True,
                'qualification_status':'HISTORICAL_SCREEN_ONLY',
                'research_only':True,'bet_authority':0,
                'source_seasons':'2013-2025'},audit
    except Exception as exc:
        audit.update(status='HOLD_HISTORICAL_SOURCE_FETCH_OR_PARSE',
                     error=type(exc).__name__+':'+str(exc)[:200])
        return None,audit


V55_RECOVERED_MARKET_PRODUCER = 'V55_RECOVERED_FROZEN_V5_MARKET_SHADOW'
V55_LIBRARY_MINER_PRODUCER = 'V55_FROZEN_LIBRARY_MARKET_SHADOW'


def _v55_recorded_opener_pairs(captures, recorded_lines, *, earliest=False):
    """Pair invariant explicit openers; earliest reference is available after both sides appear."""
    grouped=defaultdict(lambda:defaultdict(list))
    for (fixture,mkt,book,kick,stamp),sides in captures.items():
        if not stamp or not kick or stamp>=kick:
            continue
        for side,values in sides.items():
            if len(values)==1 and len(recorded_lines.get((fixture,mkt,book,kick,side),()))==1:
                grouped[(fixture,mkt,book,kick)][side].append((stamp,next(iter(values))))
    pairs={}
    from bisect import bisect_left, bisect_right
    for key,sides in grouped.items():
        fixture,mkt,book,kick=key
        first,second=fixture if mkt=='spreads' else ('OVER','UNDER')
        left=sorted(sides.get(first,())); right=sorted(sides.get(second,()))
        if not left or not right:
            continue
        a,b=left[0][1],right[0][1]
        if (mkt=='spreads' and (abs(a)>100 or abs(a+b)>1e-6)) or (mkt!='spreads' and (a<=0 or abs(a-b)>1e-6)):
            continue
        if earliest:
            # Explicit invariant opening values may be repeated asynchronously.
            # Both sides must have been observed; their maximum first timestamp
            # is the earliest defensible availability time. Never use this as
            # an executable current quote or as evidence before that time.
            pairs[key]=(max(left[0][0],right[0][0]),a)
            continue
        stamps=[x[0] for x in right]
        for stamp,_ in left:
            lo=bisect_left(stamps,stamp-timedelta(minutes=15))
            hi=bisect_right(stamps,stamp+timedelta(minutes=15))
            if lo>=hi:
                continue
            paired=max(stamp,stamps[hi-1])
            if key not in pairs or paired>pairs[key][0]:
                pairs[key]=(paired,a)
    return pairs


def v55_observed_openers(bq_client, board, quotes, *, now, horizon_days, trace_limit=0,
                        as_of=False, include_under=False, paired_reference=None, paired_first_reference=None):
    """Read explicit openers on the exact quote, or from earlier same-book rows."""
    from google.cloud import bigquery
    from ncaaf_v55_board import _norm_team

    table='sharplogger.sharp_data.moves_with_features_merged'
    fields={f.name for f in bq_client.get_table(table).schema}
    required={'Game_Start','Home_Team_Norm','Away_Team_Norm','Sport','Market',
              'Outcome','Snapshot_Timestamp','Value','Odds_Price','Open_Value'}
    if not required.issubset(fields):
        return {},{'status':'SOURCE_FIELDS_MISSING','missing_fields':sorted(required-fields)}
    book_cols=[k for k in ('Bookmaker','Book') if k in fields]
    if not book_cols:
        return {},{'status':'SOURCE_BOOK_FIELD_MISSING'}
    book_sql='COALESCE('+','.join(f"NULLIF(LOWER(TRIM(CAST(`{k}` AS STRING))), '')"
                                  for k in book_cols)+",'')"
    quoted=[clock(q.get('quote_observed_at_utc')) for q in quotes]
    quoted=[ts for ts in quoted if ts]
    if not quoted:
        return {},{'status':'NO_VERIFIED_QUOTES'}
    lookback_days=90 if as_of else 0
    first=min(quoted)-timedelta(days=lookback_days)
    cfg=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter('now','TIMESTAMP',now),
        bigquery.ScalarQueryParameter('first','TIMESTAMP',first),
        bigquery.ScalarQueryParameter('days','INT64',horizon_days)])
    sql=f"""SELECT Game_Start, Home_Team_Norm, Away_Team_Norm, Market, Outcome,
                    Snapshot_Timestamp, Value, Odds_Price, Open_Value, {book_sql} AS book
             FROM `{table}`
             WHERE UPPER(TRIM(CAST(Sport AS STRING)))='NCAAF'
               AND LOWER(TRIM(CAST(Market AS STRING))) IN ('spreads','spread','totals','total')
               AND Game_Start > @now AND Game_Start <= TIMESTAMP_ADD(@now, INTERVAL @days DAY)
               AND Snapshot_Timestamp BETWEEN @first AND @now AND Open_Value IS NOT NULL"""
    fixtures={s(r.get('Game_ID')):(_norm_team(r.get('Home_Team')),
                                   _norm_team(r.get('Away_Team'))) for r in board}
    wanted={}
    for q in quotes:
        m=market(q.get('market'))
        side=s(q.get('side')).upper()
        gid=s(q.get('game_id'))
        if gid not in fixtures or ((m,side) not in (('spreads','HOME'),('totals','OVER'))
                                   and not (include_under and (m,side)==('totals','UNDER'))):
            continue
        key=(gid,m,q['book'],q['line'],q['odds'],clock(q['quote_observed_at_utc']),
             clock(q['kickoff_utc']))
        home,away=fixtures[gid]
        wanted[(home,away,m,home if m=='spreads' else side,*key[2:])]=(
            (*key,'UNDER') if side=='UNDER' else key)
    candidates=defaultdict(set)
    def opener_key(row):
        m=market(row['Market'])
        outcome=s(row['Outcome'])
        side=_norm_team(outcome) if m=='spreads' else outcome.upper().split()[0] if outcome else ''
        return (_norm_team(row['Home_Team_Norm']),_norm_team(row['Away_Team_Norm']),m,side,
                row['book'],num(row['Value']),num(row['Odds_Price']),clock(row['Snapshot_Timestamp']),
                clock(row['Game_Start']))

    as_of_targets=defaultdict(list)
    if as_of:
        for key, identity in wanted.items():
            # Ordered fixture and kickoff identify the event. Book and outcome
            # keep the opener on the same side of the same sportsbook market.
            as_of_targets[(*key[:5],key[-1])].append((key,identity,1))
            # Explicit same-book away opener can establish the signed home
            # opener for an already verified two-sided current spread. Any
            # disagreement with the recorded home opener holds the quote.
            if key[2]=='spreads' and key[3]==key[0]:
                as_of_targets[(key[0],key[1],key[2],key[1],key[4],key[-1])].append((key,identity,-1))
    opposite_matches=set()
    exact_matches=set()
    captures=defaultdict(lambda:defaultdict(set))
    recorded_lines=defaultdict(set)
    requested_fixtures=set(fixtures.values())
    for row in bq_client.query(sql,job_config=cfg).result():
        key=opener_key(row)
        opener=num(row['Open_Value'])
        if opener is None:
            continue
        if not as_of:
            if key in wanted:
                candidates[wanted[key]].add(opener)
            continue
        captured=key[-2]
        if not (captured and key[-1] and first<=captured<key[-1] and captured<=now):
            continue
        if paired_reference is not None or paired_first_reference is not None:
            home,away,mkt,side,book,_,_,_,kick=key
            fixture=(home,away)
            expected_sides=fixture if mkt=='spreads' else ('OVER','UNDER')
            if fixture in requested_fixtures and home and away and home!=away and book and side in expected_sides:
                captures[fixture,mkt,book,kick,captured][side].add(opener)
                recorded_lines[fixture,mkt,book,kick,side].add(opener)
        for expected, identity, sign in as_of_targets.get((*key[:5],key[-1]),()):
            if expected[-2] is None or captured>expected[-2]:
                continue
            if expected[2]=='spreads' and (abs(opener)>100 or round(opener*2)!=opener*2):
                continue
            candidates[identity].add(sign*opener)
            if sign==-1:
                opposite_matches.add(identity)
            if key==expected:
                exact_matches.add(identity)
    matched={key:next(iter(lines)) for key,lines in candidates.items() if len(lines)==1}
    audit={'status':'PASS' if matched else ('NO_AS_OF_PUBLISHED_OPENERS' if as_of
                                           else 'NO_EXACT_PUBLISHED_OPENERS'),
           'matched_quotes':len(matched),
           'conflicting_openers':sum(len(lines)>1 for lines in candidates.values()),
           'quotes_searched':len(wanted)}
    if as_of:
        audit.update(join_policy='RECORDED_SAME_FIXTURE_BOOK_SIDE_AS_OF_QUOTE',
                     opener_lookback_days=lookback_days,
                     matched_without_exact_current_snapshot=len(matched.keys()-exact_matches),
                     matched_with_recorded_opposite_side=len(matched.keys() & opposite_matches),
                     missing_opener_quotes=len(wanted)-len(candidates))
    if paired_reference is not None or paired_first_reference is not None:
        fixture_ids=defaultdict(list)
        for gid,fixture in fixtures.items():
            fixture_ids[fixture].append(gid)
        for earliest,reference in ((False,paired_reference),(True,paired_first_reference)):
            if reference is None:
                continue
            pairs=_v55_recorded_opener_pairs(captures,recorded_lines,earliest=earliest)
            for (fixture,mkt,book,kick),quote in pairs.items():
                for gid in fixture_ids[fixture]:
                    reference.setdefault((gid,kick),{}).setdefault(book,{})[mkt]=quote
            audit['recorded_first_reference_pairs_by_market' if earliest else 'recorded_reference_pairs_by_market']=dict(Counter(key[1] for key in pairs))
    if trace_limit and len(matched)<len(wanted):
        try:
            sample=[(k,v) for k,v in sorted(wanted.items(),key=lambda item: item[1][0])
                    if v not in matched][:trace_limit]
            trace_first='@first' if as_of else 'TIMESTAMP_SUB(@first, INTERVAL 7 DAY)'
            trace_sql=sql.replace('Snapshot_Timestamp BETWEEN @first AND @now AND Open_Value IS NOT NULL',
                f"""Snapshot_Timestamp BETWEEN {trace_first} AND @now
               AND DATE(Game_Start) IN UNNEST(@sample_dates)""")
            # Include nearby kickoff versions by calendar date to show time-key
            # mismatches without requiring every raw quote onto the production join.
            dates=sorted({k[-1].date()+timedelta(days=d) for k,_ in sample for d in (-1,0,1) if k[-1]})
            trace_cfg=bigquery.QueryJobConfig(query_parameters=[
                *cfg.query_parameters,bigquery.ArrayQueryParameter('sample_dates','DATE',dates)])
            sample_keys={k[:3] for k,_ in sample}
            rows_by_game=defaultdict(list)
            for row in bq_client.query(trace_sql,job_config=trace_cfg).result():
                actual=opener_key(row)
                if actual[:3] not in sample_keys:
                    continue
                rows_by_game[actual[:3]].append((actual,num(row['Open_Value'])))
            traces=[]
            fields=('home','away','market','outcome','book','spread','odds','snapshot_utc','kickoff_utc')
            comparison_fields=fields[3:]
            for key, identity in sample:
                rows=rows_by_game[key[:3]]
                exact=[(actual,opening) for actual,opening in rows if actual==key]
                source_openers=[(actual,opening) for actual,opening in rows if opening is not None]
                wanted_book=[(actual,opening) for actual,opening in source_openers
                             if actual[3]==key[3] and actual[4]==key[4]]
                def differences(actual):
                    return tuple(name for name,x,y in zip(comparison_fields, actual[3:],key[3:]) if x!=y)

                mismatches=Counter('+'.join(differences(actual)) or 'EXACT'
                                   for actual,_ in source_openers)
                nearest=sorted(wanted_book,key=lambda row:(
                    len(differences(row[0])),
                    abs((row[0][-2]-key[-2]).total_seconds()) if row[0][-2] and key[-2] else float('inf')))[:2]
                traces.append({'game_id':identity[0],
                    'scanner_quote':dict(zip(fields,key)),
                    'source_game_market_rows':len(rows),
                    'exact_source_quote_rows':len(exact),
                    'exact_source_quote_rows_with_opener':sum(opening is not None for _,opening in exact),
                    'source_opener_rows':len(source_openers),
                    'same_book_and_side_opener_rows':len(wanted_book),
                    'opener_row_key_differences':dict(mismatches.most_common(12)),
                    'nearest_same_book_opener_rows':[
                        {'quote':dict(zip(fields,actual)),'recorded_open_value':opening,
                         'different_fields':differences(actual)} for actual,opening in nearest]})
            audit['unmatched_quote_trace']={'status':'PASS','lookback_days_before_first_quote':lookback_days if as_of else 7,
                                            'sampled_quotes':len(traces),'quotes':traces}
        except Exception as exc:
            audit['unmatched_quote_trace']={'status':'HOLD_OPENER_TRACE_QUERY_FAILED',
                                            'error':type(exc).__name__+':'+str(exc)[:240]}
    return matched,audit


def _v55_published_miner_library(storage_client, bucket):
    """Verify the library and atom evaluator shared by live and historical scoring."""
    import ast
    import inspect
    import ncaaf_v55_research as miner

    root='research/ncaaf/v55/unified_executable_miner_library_v2/'
    protocol='V55-EXECUTABLE-UNIFIED-FULL-HISTORY-2013-2025-R2'
    storage=storage_client.bucket(bucket)
    pointer=json.loads(storage.blob(root+'current_library.json').download_as_bytes())
    uri=s(pointer.get('latest_uri'))
    prefix='gs://'+bucket+'/'
    if (pointer.get('schema')!=protocol or pointer.get('bet_authority')!=0
            or not uri.startswith(prefix+root+'runs/') or not uri.endswith('/library.json')):
        raise ValueError('INVALID_PUBLISHED_MINER_LIBRARY_POINTER')
    raw=storage.blob(uri[len(prefix):]).download_as_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    library=json.loads(raw)
    rules=library['rules']
    markets=('spreads','h2h','totals')
    counts={m:sum(r.get('market')==m for r in rules) for m in markets}
    if (digest!=pointer.get('sha256') or library.get('schema')!=protocol
            or library.get('bet_authority')!=0 or len(rules)!=pointer.get('rule_count')
            or not rules or sum(counts.values())!=len(rules) or counts!=pointer.get('market_counts')
            or len({r['rule_id'] for r in rules})!=len(rules)):
        raise ValueError('PUBLISHED_MINER_LIBRARY_INTEGRITY_FAILURE')
    provider_source=inspect.getsource(miner._extended_atoms)
    function=ast.parse(provider_source).body[0]
    provider_hash=hashlib.sha256(ast.get_source_segment(provider_source,function).encode()).hexdigest()
    if provider_hash!=library.get('atom_provider_sha256'):
        raise ValueError('LIVE_ATOM_PROVIDER_DEFINITION_DRIFT')
    for rule in rules:
        identity=(rule['market'],rule['direction'],tuple(sorted(rule['atoms'])))
        rule_id='UNIFIED-'+hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24].upper()
        if (rule_id!=rule['rule_id'] or not rule['atoms'] or rule['direction'] not in ('PLAY_ON','FADE')
                or rule.get('live_authority_eligible') is not False or rule.get('legacy_incumbent') is not False):
            raise ValueError('INVALID_FROZEN_MINER_RULE:'+rule['rule_id'])
    return rules,counts,uri,digest,miner._extended_atoms


def _v55_read_miner_score_history(bq_client, seasons, at):
    """Read the latest CFBD score version visible at the live evaluation cutoff."""
    from google.cloud import bigquery

    config=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter('seasons','INT64',sorted(seasons)),
        bigquery.ScalarQueryParameter('as_of','TIMESTAMP',at),
    ])
    return bq_client.query('''
        WITH visible AS (
          SELECT season, game_id, home_team, away_team, home_points,
                 away_points, api_completed, ingested_at
          FROM `sharplogger.sharp_data.ncaaf_cfbd_postgame_finals_v1`
          WHERE season IN UNNEST(@seasons) AND ingested_at <= @as_of
          QUALIFY DENSE_RANK() OVER (
            PARTITION BY season, game_id ORDER BY ingested_at DESC
          ) = 1
        ), kickoffs AS (
          SELECT season, game_id,
                 IF(COUNT(DISTINCT kickoff_at) = 1, MIN(kickoff_at), NULL) AS kickoff_at
          FROM `sharplogger.sharp_data.ncaaf_cfbd_postgame_game_sides_v1`
          WHERE season IN UNNEST(@seasons)
          GROUP BY season, game_id
        )
        SELECT DISTINCT v.*, k.kickoff_at
        FROM visible v LEFT JOIN kickoffs k USING (season, game_id)
    ''',job_config=config).result()


def _v55_miner_score_history(rows, at):
    by_game=defaultdict(set)
    for r in rows:
        game_id=_v55_live_id(r['game_id'])
        observed=clock(r['ingested_at'])
        if game_id and observed and observed<=at:
            by_game[(r['season'],game_id)].add((observed,clock(r['kickoff_at']),
                _v55_cfbd_school_key(r['home_team']),_v55_cfbd_school_key(r['away_team']),
                r['home_points'],r['away_points'],r['api_completed']))
    teams=defaultdict(list)
    held_teams=set()
    counts=Counter()
    for (season,game_id),versions in by_game.items():
        latest=max(v[0] for v in versions)
        visible=[v for v in versions if v[0]==latest]
        if not any(v[-1] is True for v in visible):
            continue
        observed,kickoff,home,away,hp,ap,_=visible[0]
        if (len(visible)!=1 or not kickoff or kickoff>=observed or not home or not away
                or home==away or hp is None or ap is None or min(hp,ap)<0):
            counts['unusable_completed_games']+=1
            held_teams.update((season,team) for v in visible for team in v[2:4] if team)
            continue
        teams[season,home].append((kickoff,game_id,hp,ap))
        teams[season,away].append((kickoff,game_id,ap,hp))
        counts['usable_completed_games']+=1
    return teams,held_teams,dict(counts)


def _v55_snapshot_prior_market(bq_client, targets, seasons, at):
    """Recover historical prices from paired, prekick snapshots of verified CFBD games."""
    from google.cloud import bigquery

    source='scores_with_features'
    if not targets:
        return {}, {'status':'NO_PRIOR_GAME_TARGETS','source':source}
    config=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter('seasons','INT64',sorted(seasons)),
        bigquery.ArrayQueryParameter('ids','STRING',sorted(targets)),
        bigquery.ScalarQueryParameter('earliest','TIMESTAMP',min(targets.values())),
        bigquery.ScalarQueryParameter('as_of','TIMESTAMP',at),
    ])
    sql=r"""
    CREATE TEMP FUNCTION team_key(s STRING) AS (
      REGEXP_REPLACE(NORMALIZE_AND_CASEFOLD(COALESCE(s, ''), NFKD), r'[^a-z0-9]', '')
    );
    WITH finals AS (
      SELECT src.season, src.game_id,
        ANY_VALUE(src.home_team) AS home_team,
        ANY_VALUE(src.away_team) AS away_team
      FROM (
        SELECT season, game_id, home_team, away_team, home_points, away_points, api_completed
        FROM `sharplogger.sharp_data.ncaaf_cfbd_postgame_finals_v1`
        WHERE season IN UNNEST(@seasons) AND ingested_at <= @as_of
        QUALIFY DENSE_RANK() OVER (PARTITION BY season, game_id ORDER BY ingested_at DESC) = 1
      ) AS src
      GROUP BY src.season, src.game_id
      HAVING COUNT(DISTINCT TO_JSON_STRING(STRUCT(
        src.home_team, src.away_team,
        src.home_points, src.away_points, src.api_completed
      ))) = 1
        AND LOGICAL_AND(src.api_completed IS TRUE)
    ),
    kickoffs AS (
      SELECT season, game_id, MIN(kickoff_at) AS kickoff
      FROM `sharplogger.sharp_data.ncaaf_cfbd_postgame_game_sides_v1`
      WHERE season IN UNNEST(@seasons)
      GROUP BY season, game_id
      HAVING COUNT(DISTINCT kickoff_at) = 1
    ),
    aliases AS (
      SELECT DISTINCT f.season, CAST(f.game_id AS STRING) AS game_id, k.kickoff,
          f.home_team, f.away_team, team_key(h) AS home, team_key(a) AS away
      FROM finals AS f
      JOIN kickoffs AS k USING (season, game_id)
      LEFT JOIN `sharplogger.sharp_data.ncaaf_game_travel_reference` AS r
        ON r.Season = f.season AND CAST(r.Game_ID AS STRING) = CAST(f.game_id AS STRING)
      CROSS JOIN UNNEST(ARRAY_CONCAT(
        [f.home_team, r.Home_School, r.Home_Team_Norm],
        SPLIT(COALESCE(r.Home_Alias_Tokens, ''), '|')
      )) AS h
      CROSS JOIN UNNEST(ARRAY_CONCAT(
        [f.away_team, r.Away_School, r.Away_Team_Norm],
        SPLIT(COALESCE(r.Away_Alias_Tokens, ''), '|')
      )) AS a
      WHERE team_key(h) != '' AND team_key(a) != '' AND team_key(h) != team_key(a)
        AND k.kickoff >= TIMESTAMP_TRUNC(@earliest, HOUR) AND k.kickoff < @as_of
    ),
    snapshots AS (
      SELECT DISTINCT team_key(Home_Team_Norm) AS home, team_key(Away_Team_Norm) AS away,
        team_key(Outcome) AS outcome, feat_Game_Start AS quote_start,
        LOWER(TRIM(Bookmaker)) AS book, Snapshot_Timestamp AS observed,
        IF(LOWER(TRIM(Market)) IN ('spread','spreads'), 'spreads', 'h2h') AS market,
        First_Line_Value AS opener, SAFE_CAST(Value AS FLOAT64) AS current_line, Odds_Price AS odds
      FROM `sharplogger.sharp_data.scores_with_features`
      WHERE UPPER(TRIM(Sport)) = 'NCAAF'
        AND feat_Game_Start >= TIMESTAMP_SUB(TIMESTAMP_TRUNC(@earliest, HOUR), INTERVAL 6 HOUR) AND feat_Game_Start < @as_of
        AND LOWER(TRIM(Market)) IN ('spread','spreads','h2h','ml','moneyline')
        AND NULLIF(TRIM(Bookmaker), '') IS NOT NULL
        AND Snapshot_Timestamp < feat_Game_Start
    ),
    identity_candidates AS (
      SELECT DISTINCT s.home, s.away, s.quote_start, a.season, a.game_id, a.kickoff,
        a.home_team, a.away_team
      FROM (SELECT DISTINCT home, away, quote_start FROM snapshots) AS s
      JOIN aliases AS a USING (home, away)
      WHERE ABS(TIMESTAMP_DIFF(s.quote_start, a.kickoff, SECOND)) <= 21600
        AND DATE(s.quote_start, 'America/New_York') = DATE(a.kickoff, 'America/New_York')
    ),
    identity AS (
      SELECT * FROM identity_candidates
      QUALIFY COUNT(*) OVER (PARTITION BY home, away, quote_start) = 1
    ),
    eligible AS (
      SELECT s.*, i.season, i.game_id, i.kickoff, i.home_team, i.away_team
      FROM snapshots AS s JOIN identity AS i USING (home, away, quote_start)
      WHERE i.game_id IN UNNEST(@ids) AND s.observed < i.kickoff AND s.observed <= @as_of
    ),
    expanded AS (
      SELECT e.* REPLACE (kind AS market) FROM eligible e
      CROSS JOIN UNNEST(IF(e.market = 'spreads', ['spreads', 'latest_spread'], ['h2h'])) AS kind
    ),
    synchronous_pairs AS (
      SELECT DISTINCT h.season, h.game_id, h.kickoff, h.home_team, h.away_team, h.market,
        GREATEST(h.observed, a.observed) AS pair_at,
        ABS(TIMESTAMP_DIFF(h.observed, a.observed, MICROSECOND)) AS pair_gap,
        IF(h.market = 'spreads', h.opener, NULL) AS home_opener,
        IF(h.market = 'latest_spread', h.current_line, NULL) AS home_latest_spread,
        IF(h.market = 'h2h', h.odds, NULL) AS home_odds,
        IF(h.market = 'h2h', a.odds, NULL) AS away_odds
      FROM expanded AS h
      JOIN expanded AS a USING (season, game_id, market, book, home, away, quote_start)
      WHERE h.outcome = h.home AND a.outcome = a.away
        AND ABS(TIMESTAMP_DIFF(h.observed, a.observed, MICROSECOND)) <= 900000000
        AND (
          (h.market = 'spreads' AND h.opener BETWEEN -100 AND 100
            AND ABS(h.opener + a.opener) < 0.000001)
          OR (h.market = 'latest_spread' AND h.current_line BETWEEN -100 AND 100
            AND ABS(h.current_line + a.current_line) < 0.000001)
          OR (h.market = 'h2h' AND ABS(h.odds) >= 100 AND ABS(a.odds) >= 100
            AND NOT IS_INF(h.odds) AND NOT IS_INF(a.odds))
        )
    ),
    invariant_sides AS (
      SELECT season, game_id, kickoff, home_team, away_team, book, quote_start, home, away, outcome,
        MIN(e.observed) AS first_seen, ANY_VALUE(e.opener) AS opener
      FROM eligible AS e
      WHERE market = 'spreads' AND outcome IN (home, away)
        AND opener BETWEEN -100 AND 100
      GROUP BY season, game_id, kickoff, home_team, away_team, book, quote_start, home, away, outcome
      HAVING COUNT(DISTINCT e.opener) = 1
    ),
    invariant_pairs AS (
      SELECT h.season, h.game_id, h.kickoff, h.home_team, h.away_team, 'spreads' AS market,
        GREATEST(h.first_seen, a.first_seen) AS pair_at,
        ABS(TIMESTAMP_DIFF(h.first_seen, a.first_seen, MICROSECOND)) AS pair_gap,
        h.opener AS home_opener, CAST(NULL AS FLOAT64) AS home_latest_spread,
        CAST(NULL AS FLOAT64) AS home_odds, CAST(NULL AS FLOAT64) AS away_odds
      FROM invariant_sides h JOIN invariant_sides a
        USING (season, game_id, kickoff, home_team, away_team, book, quote_start, home, away)
      WHERE h.outcome = h.home AND a.outcome = a.away
        AND ABS(h.opener + a.opener) < 0.000001
    ),
    pairs AS (
      SELECT * FROM synchronous_pairs
      QUALIFY pair_gap <= 120000000 OR
        MIN(pair_gap) OVER (PARTITION BY season, game_id, market) > 120000000
    ),
    all_pairs AS (
      SELECT * FROM pairs
      UNION DISTINCT SELECT * FROM invariant_pairs
    ),
    ranked AS (
      SELECT *,
        MIN(home_opener) OVER (PARTITION BY season, game_id, market) AS home_opener_min,
        MAX(home_opener) OVER (PARTITION BY season, game_id, market) AS home_opener_max,
        MIN(home_latest_spread) OVER (PARTITION BY season, game_id, market) AS latest_spread_min,
        MAX(home_latest_spread) OVER (PARTITION BY season, game_id, market) AS latest_spread_max
      FROM all_pairs
      QUALIFY DENSE_RANK() OVER (
        PARTITION BY season, game_id, market
        ORDER BY IF(market = 'spreads', pair_at, NULL) ASC,
                 IF(market IN ('h2h','latest_spread'), pair_at, NULL) DESC, pair_gap ASC
      ) = 1
    )
    SELECT * FROM ranked
    UNION ALL
    SELECT DISTINCT f.season, CAST(f.game_id AS STRING), k.kickoff, f.home_team, f.away_team,
      'identity', CAST(NULL AS TIMESTAMP), CAST(NULL AS INT64),
      CAST(NULL AS FLOAT64), CAST(NULL AS FLOAT64), CAST(NULL AS FLOAT64), CAST(NULL AS FLOAT64),
      CAST(NULL AS FLOAT64), CAST(NULL AS FLOAT64), CAST(NULL AS FLOAT64), CAST(NULL AS FLOAT64)
    FROM finals f JOIN kickoffs k USING (season, game_id)
    WHERE CAST(f.game_id AS STRING) IN UNNEST(@ids) AND k.kickoff < @as_of
    """
    by_side=defaultdict(lambda:defaultdict(set))
    bounds_by_side=defaultdict(set)
    latest_bounds_by_side=defaultdict(set)
    for row in bq_client.query(sql,job_config=config).result():
        gid=_v55_live_id(row['game_id'])
        home,away=(_v55_cfbd_school_key(row[key]) for key in ('home_team','away_team'))
        if clock(row['kickoff'])!=targets.get(gid) or not home or not away or home==away:
            continue
        season=row['season']
        if row['market']=='spreads' and (opener:=num(row['home_opener'])) is not None:
            by_side[season,gid,home]['opener'].add(opener)
            by_side[season,gid,away]['opener'].add(-opener)
            low,high=num(row['home_opener_min']),num(row['home_opener_max'])
            if low is not None and high is not None and low<=opener<=high:
                bounds_by_side[season,gid,home].add((low,high))
                bounds_by_side[season,gid,away].add((-high,-low))
        elif row['market']=='latest_spread' and (line:=num(row['home_latest_spread'])) is not None:
            by_side[season,gid,home]['latest_spread'].add(line)
            by_side[season,gid,away]['latest_spread'].add(-line)
            low,high=num(row['latest_spread_min']),num(row['latest_spread_max'])
            if low is not None and high is not None and low<=line<=high:
                latest_bounds_by_side[season,gid,home].add((low,high))
                latest_bounds_by_side[season,gid,away].add((-high,-low))
        elif row['market']=='h2h':
            hp,ap=profit(row['home_odds']),profit(row['away_odds'])
            if hp is not None and ap is not None:
                by_side[season,gid,home]['dog'].add(int(hp>ap))
                by_side[season,gid,away]['dog'].add(int(ap>hp))
                by_side[season,gid,home]['favorite'].add(int(hp<ap))
                by_side[season,gid,away]['favorite'].add(int(ap<hp))
        elif row['market']!='identity':
            continue
        by_side[season,gid,home]['home'].add(1)
        by_side[season,gid,away]['home'].add(0)
    fields={key:{name:next(iter(values)) for name,values in results.items() if len(values)==1}
            for key,results in by_side.items()}
    for key,bounds in bounds_by_side.items():
        if len(bounds)==1:
            fields[key]['ats_opener_bounds']=next(iter(bounds))
    for key,bounds in latest_bounds_by_side.items():
        if len(bounds)==1:
            fields[key]['latest_spread_bounds']=next(iter(bounds))
    return fields,{'pair_policy':'SAME_BOOK_SYNCHRONOUS_OR_INVARIANT_RECORDED_OPENERS',
        'games_with_cfbd_side_identity':len({key[:2] for key,values in fields.items() if 'home' in values}),
        'games_with_latest_spread_bounds':len({key[:2] for key,values in fields.items() if 'latest_spread_bounds' in values}),
        'status':'READ' if fields else 'NO_VERIFIED_SNAPSHOT_PAIRS','source':source,
        'sides_with_conflicting_openers_and_ats_bounds':sum(
            'ats_opener_bounds' in side for side in fields.values()),
        'target_games':len(targets),
        'games_with_paired_openers':len({key[:2] for key,values in fields.items() if 'opener' in values}),
        'games_with_paired_moneylines':len({key[:2] for key,values in fields.items() if 'dog' in values}),
        'games_with_paired_latest_spreads':len({key[:2] for key,values in fields.items() if 'latest_spread' in values}),
        'conflicting_side_fields':sum(len(values)>1 for side in by_side.values() for values in side.values())}


def _v55_miner_prior_market_context(bq_client, fixtures, seasons, at, teams, held_teams, complete_sources=None):
    """Attach recorded openers to consecutive prior CFBD finals for live screening."""
    if not seasons or not fixtures or not teams:
        return {}, {'status':'NO_CFBD_PRIOR_GAME_HISTORY'}
    status=Counter()
    # CFBD completed game history defines the sequence and score. Only verified
    # prekick sportsbook snapshots supply market information; no legacy feed.
    # Use the same sequence for the scan and the evaluator. Include the
    # eleventh game only to detect ambiguous ordering at the ten-game boundary.
    prior_by_team={}
    for fixture in fixtures.values():
        _,home,away,kickoff,_,_=_v55_board_fixture_identity(fixture)
        season=num(fixture.get('Season'))
        if not kickoff or at>=kickoff or not home or not away or season not in seasons:
            continue
        for team in (home,away):
            key=(season,team)
            if key not in held_teams and key not in prior_by_team:
                prior_by_team[key]=sorted((g for g in teams.get(key,()) if g[0]<at),reverse=True)[:11]
    targets={prior_id:played for history in prior_by_team.values()
             for played,prior_id,_,_ in history[:10]}
    snapshot_fields={}
    try:
        snapshot_fields,snapshot_audit=_v55_snapshot_prior_market(bq_client,targets,seasons,at)
    except Exception as exc:
        snapshot_audit={'status':'HOLD_HISTORICAL_SNAPSHOTS','source':'scores_with_features',
                        'error':type(exc).__name__+':'+str(exc)[:240]}

    try:
        refs,provider_audit=_v55_prior_cfbd_provider_recovery(bq_client,targets,seasons,at,teams,complete_sources)
        for key,values in refs.items():
            existing=snapshot_fields.setdefault(key,{})
            # Do not overwrite any observed snapshot or bypass conflicting bounds.
            for field,bound in (('opener','ats_opener_bounds'),('latest_spread','latest_spread_bounds')):
                if field not in existing and bound not in existing:
                    if bound in values:existing[bound]=values[bound]
                    if field in values:existing[field]=values[field]
                    if field in values or bound in values:existing['cfbd_archived_provider_reference']=True;existing['cfbd_archive_'+field]=True
            if 'home' not in existing:existing['home']=values['home']
        snapshot_audit['cfbd_provider_reference_recovery']=provider_audit
    except Exception as exc:
        snapshot_audit['cfbd_provider_reference_recovery']={'status':'HOLD_PROVIDER_REFERENCE','error':type(exc).__name__+':'+str(exc)[:240]}

    result={}
    for gid,fixture in fixtures.items():
        _,home,away,kickoff,_,_=_v55_board_fixture_identity(fixture)
        season=num(fixture.get('Season'))
        if not kickoff or at>=kickoff or not home or not away or season not in seasons:
            status['fixtures_without_verified_score_history']+=1
            continue
        state={}
        for team,prefix in ((home,''),(away,'Opp_')):
            if (season,team) in held_teams:
                continue
            prior=prior_by_team.get((season,team),())
            if not prior or (len(prior)>1 and prior[0][0]==prior[1][0]):
                status['sides_without_unique_latest_game']+=1
                continue
            lines=[]
            ats_covers=[]
            ats_bounds_used=[]
            dogs=[]
            prior_home=None
            prior_moneyline_role=None
            prior_role_from_bounds=False
            prior_role_from_latest_bounds=False
            for index,(played,game_id,points,conceded) in enumerate(prior[:10]):
                if index+1<len(prior) and played==prior[index+1][0]:
                    break
                ambiguous_pair=False  # snapshot reader already holds ambiguous identities
                priced=set()
                observed_roles=set()
                snapshot=snapshot_fields.get((season,game_id,team),{})
                if snapshot.get('cfbd_archived_provider_reference'):
                    status['prior_sides_with_archived_provider_reference']+=1
                    if index==0:
                        state['CFBD_Prior_Market_Archive_Reference_Used']=1
                        if snapshot.get('cfbd_archive_latest_spread'):
                            state[prefix+'CFBD_Prev_Spread_Archive_Reference_Used']=1
                    if index<2 and not prefix and snapshot.get('cfbd_archive_opener'):
                        state['CFBD_Prior_ATS_Archive_Reference_Used']=1
                if index==0 and not ambiguous_pair and num(snapshot.get('latest_spread')) is not None:
                    state[prefix+'Prev_Spread_Value']=snapshot['latest_spread']
                    status['latest_prior_sides_with_archived_spread_reference' if snapshot.get('cfbd_archive_latest_spread') else 'latest_prior_sides_with_paired_spread']+=1
                snapshot_dog=snapshot.get('dog')
                snapshot_favorite=snapshot.get('favorite')
                if (index==0 and not ambiguous_pair and snapshot_dog in (0,1) and
                        snapshot_favorite in (0,1) and snapshot_dog+snapshot_favorite<=1 and
                        (not observed_roles or observed_roles=={snapshot_dog})):
                    prior_moneyline_role=(snapshot_favorite,snapshot_dog)
                if not observed_roles and snapshot_dog is not None:
                    observed_roles.add(snapshot_dog)
                    status['prior_sides_with_snapshot_moneyline']+=1
                dogs.append(next(iter(observed_roles)) if len(observed_roles)==1 and not ambiguous_pair else None)
                if index==0 and not ambiguous_pair:
                    roles=set()
                    if not roles and snapshot.get('home') is not None:
                        roles.add(snapshot['home'])
                    if len(roles)==1:
                        prior_home=next(iter(roles))
                snapshot_opener=snapshot.get('opener')
                if index==0:
                    bounds=snapshot.get('ats_opener_bounds')
                    if bounds and snapshot_opener is None:
                        low,high=bounds
                        if high<0 or low>0 or low==high==0:
                            prior_moneyline_role=(int(high<0),int(low>0))
                            prior_role_from_bounds=True
                            status['latest_prior_sides_with_invariant_opener_role']+=1
                    latest_bounds=snapshot.get('latest_spread_bounds')
                    if latest_bounds:
                        low,high=latest_bounds
                        if snapshot_opener is None and prior_moneyline_role is None and (high<0 or low>0 or low==high==0):
                            prior_moneyline_role=(int(high<0),int(low>0))
                            prior_role_from_latest_bounds=True
                            status['latest_prior_sides_with_invariant_archived_spread_role' if snapshot.get('cfbd_archive_latest_spread') else 'latest_prior_sides_with_invariant_paired_spread_role']+=1
                        if low>-19 or high<=-19:
                            state[prefix+'Verified_Prev_Spread_LE_NEG19']=int(high<=-19)
                            status['latest_prior_sides_with_invariant_19pt_band']+=1
                if snapshot_opener is not None:
                    lines.append(snapshot_opener)
                    if index<2:
                        status['prior_games_matched_by_snapshot']+=1
                else:
                    lines.append(None)
                    if index<2:
                        status['prior_games_without_verified_opener']+=1
                if not prefix and index<2:
                    margin=points-conceded
                    line=lines[-1]
                    cover=None if line is None else margin+line>0
                    used_bounds=False
                    # Preserve the exact-opener hold. The boolean cover test
                    # can only use these lines when the answer is invariant.
                    if cover is None and not ambiguous_pair:
                        bounds=snapshot.get('ats_opener_bounds')
                        if priced:
                            observed=list(priced)+ (list(bounds) if bounds else [])
                            bounds=(min(observed),max(observed))
                        if bounds:
                            low,high=bounds
                            if margin+low>0 or margin+high<=0:
                                cover=margin+low>0
                                used_bounds=True
                            else:
                                status['ats_prior_sides_with_line_dependent_cover']+=1
                    ats_covers.append(cover)
                    ats_bounds_used.append(used_bounds)
            if prior_home is not None:
                state[prefix+'Prev_Is_Home']=prior_home
            # Match the frozen Pathi rolling mean: last ten game positions,
            # with null roles excluded and at least one observation required.
            # Hold the rate if a kickoff tie made the sequence ambiguous.
            observed_dogs=[role for role in dogs if role is not None]
            if observed_dogs and len(dogs)==min(10,len(prior)):
                state[prefix+'Pathi_FB_Dog_Rate_Last10_Prior']=sum(observed_dogs)/len(observed_dogs)
                status['sides_with_pathi_moneyline_role_history']+=1
                coverage='complete' if len(observed_dogs)==len(dogs) else 'partial'
                status[f'sides_with_{coverage}_pathi_moneyline_role_history']+=1
            if not prefix and ats_covers and ats_covers[0] is not None:
                last_won=ats_covers[0]
                second_won=ats_covers[1] if len(ats_covers)>1 else None
                if second_won is not None:
                    state['ATS_Win_Streak_Prior']=int(last_won)+int(last_won and second_won)
                    if lines[0] is not None and len(lines)>1 and lines[1] is not None:
                        status['games_with_two_prior_priced_games']+=1
                elif not last_won:
                    state['ATS_Win_Streak_Prior']=0
                    status['ats_streak_resolved_by_latest_noncover']+=1
                if ('ATS_Win_Streak_Prior' in state and
                        (ats_bounds_used[0] or last_won and len(ats_bounds_used)>1 and ats_bounds_used[1])):
                    status['ats_streak_resolved_by_unanimous_cover_outcome']+=1
            if not prefix and len(ats_covers)>1 and ats_covers[0] is None and ats_covers[1] is False:
                state['Verified_Prior_ATS_Two_Wins_Impossible']=1
                status['ats_streak_ruled_out_by_second_game_noncover']+=1
            if not lines or lines[0] is None:
                status['sides_without_latest_opener']+=1
                if prior_moneyline_role is not None:
                    favorite,dog=prior_moneyline_role
                    state.update({prefix+'Prev_Is_ML_Favorite':favorite,
                                  prefix+'Prev_Is_ML_Dog':dog})
                    if prior_role_from_bounds:
                        state[prefix+'Prior_Role_From_Verified_Opener_Bounds']=1
                    elif prior_role_from_latest_bounds:
                        state[prefix+'Prior_Role_From_Verified_Paired_Spread_Bounds']=1
                    else:
                        state[prefix+'Prior_Role_From_Verified_Moneyline']=1
                        status['latest_prior_sides_with_moneyline_role_fallback']+=1
                continue
            line=lines[0]
            # Match the original Miner live role-context builder's
            # convention for reconstructing prior favorite/dog from the opener.
            state.update({prefix+'Prev_Is_ML_Favorite':int(line<0),
                          prefix+'Prev_Is_ML_Dog':int(line>0),
                          prefix+'Prev_Open_Spread':line})
            if prefix:
                continue
            state['Prior_Market_Opening_Spread']=line
            state['Prior_Market_Game_Date']=prior[0][0].date().isoformat()
            status['games_with_prior_priced_game']+=1
        if state:
            result[gid]=state
    return result, {'status':'READ' if result else 'NO_VERIFIED_PRIOR_MARKET_ROWS',
                    'source':'CFBD_FINALS_AND_VERIFIED_SCORES_WITH_FEATURES',
                    'snapshot_fallback':snapshot_audit,
                    'chronology':'CONSECUTIVE_CFBD_FINALS_AND_MATCHED_RECORDED_OPEN',
                    **dict(status)}


def _v55_miner_score_fields(fixture, game_id, teams, held_teams, at):
    _,home,away,kickoff,_,_=_v55_board_fixture_identity(fixture)
    season=num(fixture.get('Season'))
    if not game_id or not kickoff or at>=kickoff or season is None or season!=int(season):
        return {}
    fields={}
    for team,prefix in ((home,''),(away,'Opp_')):
        key=(int(season),team)
        if key in held_teams:
            continue
        history=sorted((r for r in teams.get(key,()) if r[1]!=game_id and r[0]<at),reverse=True)
        if not history:
            continue
        margins=[pf-pa for _,_,pf,pa in history]
        fields[prefix+'WinPct_Prior' if prefix else 'Team_WinPct_Prior']=(
            sum(1 if margin>0 else .5 if margin==0 else 0 for margin in margins)/len(margins))
        if not prefix:
            fields['Team_Game_Number_Prior']=len(margins)
        if len(history)>1 and history[0][0]==history[1][0]:
            continue
        _,_,pf,pa=history[0]
        fields.update({prefix+'Pregame_Prev_SU_Margin':pf-pa,
                       prefix+'Prev_Points_For':pf,prefix+'Prev_Points_Against':pa,
                       prefix+'Pregame_Prev_Points_For':pf,prefix+'Pregame_Prev_Points_Against':pa})
        if not prefix and len({r[0] for r in history})==len(history):
            streak=next((i for i,m in enumerate(margins) if m<=0),len(margins))
            fields['Current_Win_Streak_Prior']=streak
    return fields


def _v55_capture_miner_box_scores(bq_client, seasons):
    """Retain box-score versions first observed by this backend run."""
    from google.cloud import bigquery

    bq_client.query("""
        CREATE TABLE IF NOT EXISTS
          `sharplogger.sharp_data.ncaaf_cfbd_postgame_feed_versions_v1`
        (season INT64, game_id INT64, feed STRING, status STRING,
         record_count INT64, payload_json STRING, ingested_at TIMESTAMP, payload_sha256 STRING)
        PARTITION BY DATE(ingested_at)
        CLUSTER BY season, feed, game_id
    """).result()
    config=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter('seasons','INT64',sorted(seasons)),
    ])
    job=bq_client.query("""
        INSERT INTO `sharplogger.sharp_data.ncaaf_cfbd_postgame_feed_versions_v1`
          (season, game_id, feed, status, record_count, payload_json, ingested_at, payload_sha256)
        WITH live AS (
          SELECT DISTINCT season, game_id, feed, status, record_count, payload_json
          FROM `sharplogger.sharp_data.ncaaf_cfbd_postgame_feeds_v1`
          WHERE season IN UNNEST(@seasons) AND status = 'PRESENT'
            AND feed IN ('team_game','player_game','advanced_game')
            AND game_id IS NOT NULL AND ingested_at <= CURRENT_TIMESTAMP()
            AND payload_json IS NOT NULL AND record_count > 0
        ), unambiguous AS (
          SELECT *, LOWER(TO_HEX(SHA256(payload_json))) AS payload_sha256
          FROM live
          QUALIFY COUNT(*) OVER (PARTITION BY season,game_id,feed) = 1
        ), latest_archived AS (
          SELECT season, game_id, feed, payload_json
          FROM `sharplogger.sharp_data.ncaaf_cfbd_postgame_feed_versions_v1`
          WHERE season IN UNNEST(@seasons) AND ingested_at <= CURRENT_TIMESTAMP()
          QUALIFY DENSE_RANK() OVER (
            PARTITION BY season,game_id,feed ORDER BY ingested_at DESC
          ) = 1
        ), previous AS (
          SELECT season, game_id, feed, ANY_VALUE(payload_json) AS payload_json,
                 COUNT(DISTINCT payload_json) AS version_count
          FROM latest_archived
          GROUP BY season,game_id,feed
        )
        SELECT v.season, v.game_id, v.feed, v.status, v.record_count, v.payload_json,
               CURRENT_TIMESTAMP(), v.payload_sha256
        FROM unambiguous v LEFT JOIN previous p USING (season,game_id,feed)
        WHERE p.version_count IS DISTINCT FROM 1
           OR p.payload_json IS DISTINCT FROM v.payload_json
    """,job_config=config)
    job.result()
    return {'status':'PASS','versions_inserted':job.num_dml_affected_rows,
            'availability_basis':'BACKEND_WAREHOUSE_OBSERVATION_TIME'}


def _v55_miner_prior_underperformance(margin,team,opponent):
    """Resolve the frozen underperformance condition from provable box-score facts."""
    if margin>=0:
        return False
    wins=0
    for field in ('yards','ypp','first_downs'):
        left,right=team.get(field),opponent.get(field)
        wins+=int(left is not None and right is not None and left>right)
    own_turnovers,opp_turnovers=team.get('turnovers'),opponent.get('turnovers')
    turnover_adversity=(own_turnovers is not None and opp_turnovers is not None
                        and own_turnovers-opp_turnovers>=2)
    if wins>=2 or turnover_adversity:
        return True
    # A nonoffensive touchdown deficit can independently satisfy the rule.
    # The team box feed does not establish that it was absent.
    return None


def _v55_miner_ypp_context(bq_client, seasons, teams, held_teams, at):
    """Build the frozen deep-context YPP fields from observed CFBD box scores."""
    from google.api_core.exceptions import GoogleAPICallError, NotFound
    from google.cloud import bigquery
    from itertools import chain
    from statistics import mean
    import re

    schedules={key:sorted(games) for key,games in teams.items() if key not in held_teams}
    participants=defaultdict(set)
    for (season,team),games in schedules.items():
        for kickoff,gid,_,_ in games:
            participants[season,gid].add((team,kickoff))
    cfg=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter('seasons','INT64',sorted(seasons)),
        bigquery.ScalarQueryParameter('as_of','TIMESTAMP',at),
    ])
    def read_feeds(table):
        return bq_client.query(f"""
        SELECT season, game_id, feed, payload_json, ingested_at
        FROM `sharplogger.sharp_data.{table}`
        WHERE season IN UNNEST(@seasons) AND ingested_at <= @as_of
          AND status = 'PRESENT' AND payload_json IS NOT NULL
          AND feed IN ('team_game','player_game','advanced_game')
        """,job_config=cfg).result()

    latest_rows=read_feeds('ncaaf_cfbd_postgame_feeds_v1')
    version_status='READ'
    try:
        version_rows=read_feeds('ncaaf_cfbd_postgame_feed_versions_v1')
    except NotFound:
        version_rows=()
        version_status='TABLE_NOT_CREATED'
    except GoogleAPICallError as exc:
        version_rows=()
        version_status=f'READ_FAILED_{type(exc).__name__}'
    feeds=defaultdict(lambda:defaultdict(dict))
    history_feeds=defaultdict(lambda:defaultdict(dict))
    for row,archived in chain(((r,True) for r in version_rows),((r,False) for r in latest_rows)):
        key=(row['season'],_v55_live_id(row['game_id']))
        sides=participants.get(key,())
        observed=clock(row['ingested_at'])
        if len(sides)!=2 or not observed or not all(kick<observed<=at for _,kick in sides):
            continue
        try:
            payload=json.loads(row['payload_json'])
        except (TypeError,ValueError):
            continue
        if isinstance(payload,list):
            normalized=json.dumps(payload,sort_keys=True)
            sources=(feeds,history_feeds) if archived else (feeds,)
            for source in sources:
                versions=source[key][row['feed']]
                if observed not in versions:
                    versions[observed]=normalized
                elif versions[observed]!=normalized:
                    versions[observed]=None

    def side_rows(payload, gid, flat=False):
        for item in payload:
            if not isinstance(item,dict) or _v55_live_id(item.get('gameId',item.get('id')))!=gid:
                continue
            for side in ([item] if flat else item.get('teams') or []):
                if isinstance(side,dict):
                    yield _v55_cfbd_school_key(side.get('team')),side

    def pairs_for(key, visible, quality=None):
        _,gid=key
        boxes={}
        for team,side in side_rows(visible.get('team_game',[]),gid):
            if team in boxes:
                return {}
            boxes[team]={slug(stat.get('category')):stat.get('stat')
                         for stat in side.get('stats') or [] if isinstance(stat,dict)}
        if boxes.keys()!={team for team,_ in participants[key]}:
            return {}
        sacks=defaultdict(list)
        for team,side in side_rows(visible.get('player_game',[]),gid):
            for category in side.get('categories') or []:
                if isinstance(category,dict) and slug(category.get('name'))=='defensive':
                    for stat in category.get('types') or []:
                        if isinstance(stat,dict) and slug(stat.get('name'))=='sacks':
                            sacks[team].extend(v for a in stat.get('athletes') or []
                                               if isinstance(a,dict) and (v:=num(a.get('stat'))) is not None)
        advanced={team:num((side.get('offense') or {}).get('plays'))
                  for team,side in side_rows(visible.get('advanced_game',[]),gid,flat=True)
                  if isinstance(side.get('offense'),dict)}
        ypp={}
        for team,stats in boxes.items():
            yards=num(stats.get('totalyards'))
            if yards is None:
                rush_yards=num(stats.get('rushingyards'))
                pass_yards=num(stats.get('netpassingyards',stats.get('passingyards')))
                if rush_yards is not None and pass_yards is not None:
                    yards=rush_yards+pass_yards
            rush=num(stats.get('rushingattempts'))
            attempts=re.fullmatch(r'\s*\d+\s*[-/]\s*(\d+)\s*',s(stats.get('completionattempts')))
            team_sacks=sum(sacks[team]) if sacks[team] else num(stats.get('sacks'))
            if rush is not None and rush>=0 and attempts:
                # Match the frozen CFBD warehouse loader's play-count precedence.
                plays=rush+int(attempts[1])+(team_sacks or 0)
            else:
                plays=advanced.get(team) or num(stats.get('totalplays'))
            if yards is not None and plays is not None and plays>0:
                ypp[team]=yards/plays
            if quality is not None:
                first_downs,turnovers=(num(stats.get(name)) for name in ('firstdowns','turnovers'))
                quality[team]={
                    'yards':yards if yards is not None and yards>=0 else None,
                    'ypp':ypp.get(team) if yards is not None and yards>=0 else None,
                    'first_downs':first_downs if first_downs is not None and first_downs>=0 else None,
                    'turnovers':turnovers if turnovers is not None and turnovers>=0 else None,
                }
        return ypp

    def build_timeline(source, quality_boxes=None):
        timeline={}
        for key,sources in source.items():
            visible={}
            updates=sorted((timestamp,feed,payload) for feed,versions in sources.items()
                           for timestamp,payload in versions.items())
            history=[]
            for i,(timestamp,feed,payload) in enumerate(updates):
                visible[feed]=json.loads(payload) if payload is not None else []
                if i+1==len(updates) or timestamp!=updates[i+1][0]:
                    quality={} if quality_boxes is not None and i+1==len(updates) else None
                    history.append((timestamp,pairs_for(key,visible,quality)))
                    if quality:
                        quality_boxes[key]=quality
            timeline[key]=history
        return timeline

    quality_boxes={}
    current_timeline=build_timeline(feeds,quality_boxes)
    archived_timeline=build_timeline(history_feeds)

    def game_ypp(timeline,season,gid,team,cutoff,*,before_kickoff=False):
        for stamp,values in reversed(timeline.get((season,gid),())):
            if stamp<cutoff or (stamp==cutoff and not before_kickoff):
                other=next((opp for opp,_ in participants[season,gid] if opp!=team),None)
                offense,defense=values.get(team),values.get(other)
                net=offense-defense if offense is not None and defense is not None else None
                return offense,defense,net
        return None,None,None

    context={}
    eastern=ZoneInfo('America/New_York')
    game_dates={(season,gid):start.astimezone(eastern).date()
                for (season,_),games in schedules.items() for start,gid,_,_ in games}
    baseline_inputs=Counter()
    adjustment_sources=Counter()
    for (season,team),games in schedules.items():
        metrics=[game_ypp(current_timeline,season,gid,team,at) for _,gid,_,_ in games]
        fields={}
        if len(games)==1 or games[-1][0]>games[-2][0]:
            _,prior_id,pf,pa=games[-1]
            box=quality_boxes.get((season,prior_id),{})
            opponent=next((name for name in box if name!=team),None)
            result=_v55_miner_prior_underperformance(pf-pa,box.get(team,{}),box.get(opponent,{}))
            if result is not None:
                fields['RQ_Prev_Result_Underperformance']=int(result)
        for i,name in enumerate(('Off_YPP','Def_YPP_Allowed','Net_YPP')):
            for period,window in (('Season',metrics),('Recent3',metrics[-3:])):
                values=[row[i] for row in window if row[i] is not None]
                if values:
                    fields[f'CTX_{period}_{name}']=mean(values)
        adjusted=[]
        team_inputs=Counter()
        for (kick,gid,_,_),(_,_,net) in zip(games,metrics):
            if net is None:
                continue
            opponent=next((opp for opp,_ in participants[season,gid] if opp!=team),None)
            prior_net=[]
            for start,prior,_,_ in schedules.get((season,opponent),()):
                if start>=kick or prior==gid:
                    continue
                value=game_ypp(archived_timeline,season,prior,opponent,kick,
                               before_kickoff=True)[2]
                source='ARCHIVED_PREKICK'
                if value is None:
                    # Reconstruct from CFBD-confirmed finals on earlier Eastern
                    # dates, using box scores visible at this evaluation cutoff.
                    if game_dates[season,prior]>=game_dates[season,gid]:
                        continue
                    value=game_ypp(current_timeline,season,prior,opponent,at)[2]
                    source='RECONSTRUCTED_PRIOR_FINALS'
                if value is not None:
                    prior_net.append(value)
                    team_inputs[source]+=1
            if prior_net:
                adjusted.append(net+mean(prior_net))
        if adjusted:
            fields['CTX_OppAdj_NetYPP']=mean(adjusted)
            adjustment_source=('MIXED' if len(team_inputs)>1 else next(iter(team_inputs)))
            fields['CTX_OppAdj_NetYPP_Source']=adjustment_source
            adjustment_sources[adjustment_source]+=1
            baseline_inputs.update(team_inputs)
        if any(name.startswith('CTX_') for name in fields):
            fields['Deep_Game_Count_Prior']=len(games)
        if fields:
            context[season,team]=fields
    return context,{'box_game_count':sum(len(h[-1][1])==2 for h in current_timeline.values()),
                    'box_version_history_status':version_status,
                    'games_with_two_sided_archived_ypp':sum(
                        any(len(values)==2 for _,values in h) for h in archived_timeline.values()),
                    'team_seasons_with_opponent_adjustment':sum(
                        'CTX_OppAdj_NetYPP' in values for values in context.values()),
                    'team_seasons_by_opponent_adjustment_source':dict(adjustment_sources),
                    'opponent_baseline_contributions_by_source':dict(baseline_inputs),
                    'team_seasons_with_ypp':len(context)}


def _v55_miner_prior_meetings(storage_client,bucket,teams):
    import ncaaf_v55_research as research

    root=f'gs://{bucket}/research/ncaaf/v55/canonical_stage1/v5_2/'
    blobs=(research._obj_bytes(root+name,storage_client) for name in (
        'historical_cfbd_game_manifest_v5.csv','historical_cfbd_game_sides_v5.csv',
        'stage1_canonical_ledger_v5_audit.json'))
    _,games,_,sides,_=research._checked_canonical(*blobs)
    meetings=defaultdict(dict)
    for key,game in games.items():
        if not 2013<=key[0]<=2025:
            continue
        rows=sides[key]
        pair=frozenset(_v55_cfbd_school_key(team) for team in rows)
        if len(pair)!=2 or '' in pair or any(num(row.get('team_score')) is None for row in rows.values()):
            continue
        try:
            date=datetime.strptime(s(game.get('game_date'))[:10],'%Y-%m-%d').replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        scores={_v55_cfbd_school_key(team):num(row.get('team_score')) for team,row in rows.items()}
        meetings[pair][key]=(date,False,scores)
    current_sides=defaultdict(dict)
    for (season,team),history in teams.items():
        if season>=2026:
            for kickoff,gid,points,_ in history:
                current_sides[season,gid,kickoff][team]=points
    for (season,gid,kickoff),scores in current_sides.items():
        if len(scores)==2:
            meetings[frozenset(scores)][season,gid]=(kickoff,True,scores)
    return meetings


def _v55_r26e_expand_prior_meetings(bq,meetings,fixtures,at):
    """Recover additional actual CFBD finals for current matchup pairs.
    Raw CFBD game ids and final scores must agree with any canonical counterpart.
    Never infer no prior meeting from an incomplete archive.
    """
    pairs={frozenset(_v55_board_fixture_identity(f)[1:3]) for f in fixtures.values()}
    pairs={p for p in pairs if len(p)==2 and '' not in p}
    if not pairs:return meetings,{'status':'NO_TARGET_PAIRS','added':0}
    from google.cloud import bigquery
    cfg=bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter('at','TIMESTAMP',at)])
    sql="""SELECT Season,Payload_JSON,Retrieved_At FROM `sharplogger.sharp_data.ncaaf_cfbd_api_archive`
       WHERE Season BETWEEN 2013 AND 2026 AND Endpoint='/games' AND Retrieved_At<=@at"""
    raw=defaultdict(set); identity_pairs=defaultdict(set); rejected=Counter()
    for row in bq.query(sql,job_config=cfg).result():
        try:
            y=int(row['Season']);p=json.loads(row['Payload_JSON']);gid=_v55_live_id(p.get('id'));kick=clock(p.get('startDate'));observed=clock(row['Retrieved_At'])
            h,a=(_v55_cfbd_school_key(p.get(k)) for k in ('homeTeam','awayTeam'));pair=frozenset((h,a))
            if int(p['season'])!=y or not gid or not kick or not observed or not kick<observed<=at:continue
            identity_pairs[y,gid].add(pair)
            if pair not in pairs:continue
            hp,ap=num(p.get('homePoints')),num(p.get('awayPoints'))
            if p.get('completed') is not True or hp is None or ap is None or hp<0 or ap<0 or hp!=int(hp) or ap!=int(ap):continue
            raw[y,gid].add((kick,h,a,hp,ap))
        except (ValueError,TypeError,KeyError,OverflowError):rejected['INVALID_RAW_GAME']+=1
    merged=defaultdict(dict,{k:dict(v) for k,v in meetings.items()});existing={k:(pair,v) for pair,values in meetings.items() for k,v in values.items()}
    added=upgraded=0;conflicted=set()
    for k,versions in raw.items():
        if len(versions)!=1 or len(identity_pairs[k])!=1:
            conflicted.update(identity_pairs[k]);rejected['CONFLICTING_RAW_FINAL']+=1;continue
        kick,h,a,hp,ap=next(iter(versions));pair=frozenset((h,a));scores={h:hp,a:ap}
        old=existing.get(k)
        if old:
            op,(date,exact,previous)=old
            if op!=pair or previous!=scores or (date!=kick if exact else date.date()!=kick.date()):
                conflicted.add(pair);conflicted.add(op);rejected['CANONICAL_RAW_FINAL_CONFLICT']+=1;continue
            if not exact:merged[pair][k]=(kick,True,scores);upgraded+=1
        else:
            # Different native game ids on same date for same teams are ambiguous.
            if any(d.date()==kick.date() for d,_,_ in merged[pair].values()):
                conflicted.add(pair);rejected['SAME_PAIR_DATE_DIFFERENT_GAME_ID']+=1;continue
            merged[pair][k]=(kick,True,scores);added+=1
    for pair in conflicted:merged.pop(pair,None)
    return merged,{'status':'R26E_CFBD_RAW_MEETING_RECOVERY','added':added,'exact_kickoff_upgrades':upgraded,'conflicted_target_pairs':len(conflicted & pairs),'holds':dict(rejected),'absence_certified':False}


def _v55_miner_rivalry_fields(meetings,fixture,canonical_id,kickoff,at):
    _,home,away,_,_,_=_v55_board_fixture_identity(fixture)
    if not canonical_id or not home or not away:
        return {}
    cutoff=min(kickoff,at)
    prior=[(date,exact,scores,season) for (season,gid),(date,exact,scores) in
           meetings.get(frozenset((home,away)),{}).items()
           if gid!=canonical_id and (date if exact else date+timedelta(days=1))<cutoff]
    if not prior:
        return {}
    prior.sort(key=lambda item:item[0],reverse=True)
    last,exact,_,last_season=prior[0]
    days=(kickoff-last).total_seconds()/86400
    fields={'H2H2_Prior_Meetings':len(prior)}
    # A date-only record cannot resolve this cutoff when the day spans it.
    if exact or not 450<days<451:
        fields['Days_Since_Last_Matchup']=days
    if len({date for date,_,_,_ in prior})==len(prior):
        margins=[scores[home]-scores[away] for _,_,scores,_ in prior]
        season=num(fixture.get('Season'))
        if season is not None:
            fields['Opp_Revenge_Flag_CurrentOrPriorSeason']=int(
                last_season in (season,season-1) and margins[0]>0)
        fields.update(Last_Matchup_Margin=margins[0],Opp_Last_Matchup_Margin=-margins[0],
                      Revenge_Flag=int(margins[0]<0),Opp_Revenge_Flag=int(margins[0]>0),
                      Revenge_Depth=next((i for i,m in enumerate(margins) if m>=0),len(margins)),
                      Opp_Revenge_Depth=next((i for i,m in enumerate(margins) if m<=0),len(margins)))
    return fields


def _v55_miner_travel_inputs(bq_client, fixtures, features, seasons, at, provider):
    """Join archived CFBD game travel to the verified forward CFBD fixture.

    The lookup identity is the CFBD game ID (not the sportsbook board ID),
    integer season, ordered school identities and the original CFBD date.
    No fuzzy matching, substitution of venue, or historical backfilling.

    Detailed rejection counts distinguish a missing source from a join defect.
    """
    from google.cloud import bigquery

    table=provider.get('NCAAF_TRAVEL_REFERENCE_TABLE','sharplogger.sharp_data.ncaaf_game_travel_reference')
    import re
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*\.[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*',table):
        raise ValueError('INVALID_TRAVEL_REFERENCE_TABLE')
    fields={
        'Team_Travel_Miles':'Home_Travel_Miles','Opp_Travel_Miles':'Away_Travel_Miles',
        'Team_Time_Zones_Crossed':'Home_Time_Zones_Crossed','Opp_Time_Zones_Crossed':'Away_Time_Zones_Crossed',
        'Team_Travel_Eastward':'Home_Travel_Eastward','Opp_Travel_Eastward':'Away_Travel_Eastward',
        'Team_Travel_Westward':'Home_Travel_Westward','Opp_Travel_Westward':'Away_Travel_Westward',
        'Neutral_Site':'Neutral_Site','Travel_Destination_Resolved':'Destination_Resolved',
    }
    # Current game IDs come from the CFBD fixture join, not a sportsbook or
    # historical replay. Read those IDs explicitly. The date-window read alone
    # has been observed returning only 54 older records after newer verified
    # fixtures were inserted into the same reference table. Preserve a narrow
    # date-window fallback for games whose exact CFBD ID is unavailable.
    # Every returned row still passes exact ID, ordered-school and date checks
    # below; this query never certifies travel by itself.
    expected_ids=sorted({_v55_live_id(
        (features.get(gid,{}) or {}).get('cfbd_game_id') or fixture.get('CFBD_Game_ID'))
        for gid,fixture in fixtures.items()
        if isinstance(fixture,dict) and (
            (features.get(gid,{}) or {}).get('cfbd_game_id') or fixture.get('CFBD_Game_ID'))})
    config=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter('seasons','INT64',sorted(seasons)),
        bigquery.ArrayQueryParameter('fixture_ids','STRING',expected_ids),
        bigquery.ScalarQueryParameter('earliest','DATE',(at-timedelta(days=2)).date()),
        bigquery.ScalarQueryParameter('latest','DATE',(at+timedelta(days=9)).date()),
    ],use_query_cache=False)
    rows=bq_client.query(f"""SELECT Season, Game_ID, Game_Date, Home_School, Away_School,
                         Home_Team_Norm, Away_Team_Norm, Home_Alias_Tokens, Away_Alias_Tokens,
                         {','.join(fields.values())}
                  FROM `{table}` WHERE Season IN UNNEST(@seasons)
                  AND (CAST(Game_ID AS STRING) IN UNNEST(@fixture_ids)
                       OR SAFE_CAST(Game_Date AS DATE) BETWEEN @earliest AND @latest)""",
                  job_config=config).result()
    by_id=defaultdict(list)
    by_pair=defaultdict(list)
    eastern=ZoneInfo('America/New_York')
    counts=Counter()
    rejected_examples=[]

    def season_key(value):
        """Normalize BQ INT64/NUMERIC to one unambiguous integer season."""
        n=num(value)
        return int(n) if n is not None and n==int(n) else None

    for row in rows:
        counts['reference_rows']+=1
        game_id=_v55_live_id(row['Game_ID'])
        season=season_key(row['Season'])
        day=s(row['Game_Date'])[:10]
        home={_v55_cfbd_school_key(v) for v in (
            row['Home_School'],row['Home_Team_Norm'],*s(row['Home_Alias_Tokens']).split('|'))}-{''}
        away={_v55_cfbd_school_key(v) for v in (
            row['Away_School'],row['Away_Team_Norm'],*s(row['Away_Alias_Tokens']).split('|'))}-{''}
        values=tuple(num(row[name]) for name in fields.values())
        entry=(game_id,day,home,away,values)
        if game_id and season is not None:
            by_id[season,game_id].append(entry)
        for h in home:
            for a in away-{h}:
                by_pair[season,day,h,a].append(entry)
    counts['reference_distinct_ids']=len(by_id)
    counts['explicit_cfbd_ids_requested']=len(expected_ids)
    counts['explicit_cfbd_ids_returned']=len(set(expected_ids) & {k[1] for k in by_id})
    counts['explicit_cfbd_ids_not_returned']=len(set(expected_ids) - {k[1] for k in by_id})

    result={}
    for gid,fixture in fixtures.items():
        _,home,away,kickoff,_,_=_v55_board_fixture_identity(fixture)
        if not kickoff or kickoff<=at or not home or not away:
            counts['board_identity_or_kickoff_unavailable']+=1
            continue
        season=season_key(fixture.get('Season'))
        cfbd=features.get(gid,{})
        game_id=_v55_live_id(cfbd.get('cfbd_game_id') or fixture.get('CFBD_Game_ID'))
        original=clock(cfbd.get('cfbd_game_date_utc'))
        starts=(kickoff,original)
        days={day.isoformat() for t in starts if t for day in (t.date(),t.astimezone(eastern).date())}
        exact=by_id.get((season,game_id),()) if game_id and season is not None else ()
        # Board IDs are not interchangeable with CFBD IDs. A fallback must
        # still be unique on ordered schools and a verified game date.
        choices=exact if exact else [r for day in days for r in by_pair.get((season,day,home,away),())]
        matching_team=[r for r in choices if home in r[2] and away in r[3]
                       and home not in r[3] and away not in r[2]]
        # Only an exact CFBD ID and an explicitly neutral destination permit
        # reorientation. Non-neutral reversed rows may describe the wrong venue.
        reversed_team=[r for r in exact if r[1] in days and home in r[3]
                       and away in r[2] and home not in r[2] and away not in r[3]
                       and r[4][8]==1 and r[4][9]==1]
        valid={(g,values) for g,day,h,a,values in matching_team if day in days}
        for g,day,h,a,values in reversed_team:
            swapped=tuple(values[i] for i in (1,0,3,2,5,4,7,6,8,9))
            valid.add((g,swapped))
        if reversed_team and len(valid)==1:
            counts['neutral_exact_id_orientation_recovered']+=1
        if len(valid)!=1:
            if not game_id:
                why='NO_VERIFIED_CFBD_GAME_ID'
            elif not exact and not choices:
                why='NO_TRAVEL_ROW_FOR_CFBD_ID_OR_ORDERED_PAIR'
            elif not matching_team:
                why='ORDERED_TEAM_IDENTITY_MISMATCH'
            elif not valid:
                why='TRAVEL_GAME_DATE_MISMATCH'
            else:
                why='AMBIGUOUS_DUPLICATE_TRAVEL_VALUES'
            counts[why]+=1
            counts['ambiguous_or_unmatched']+=1
            if len(rejected_examples)<12:
                rejected_examples.append({
                    'board_game_id':str(gid),'cfbd_game_id':game_id,
                    'season':season,'board_home':home,'board_away':away,
                    'candidate_rows':len(choices),'exact_id_rows':len(exact),
                    'candidate_days':sorted({r[1] for r in choices})[:6],
                    'candidate_home_keys':sorted({v for r in choices for v in r[2]}),
                    'candidate_away_keys':sorted({v for r in choices for v in r[3]}),
                    'candidate_neutral_flags':sorted({str(r[4][8]) for r in choices}),
                    'expected_days':sorted(days),'reason':why,
                })
            continue
        _,values=next(iter(valid))
        matched={k:v for k,v in zip(fields,values) if v is not None}
        if matched.get('Travel_Destination_Resolved')!=1:
            counts['matched_but_unresolved_destination']+=1
            matched={k:v for k,v in matched.items() if k in ('Neutral_Site','Travel_Destination_Resolved')}
        result[gid]=matched
        counts['games_matched_by_id' if exact else 'games_matched_by_pair']+=1
    return result,{'status':'READ' if result else 'NO_VERIFIED_TRAVEL_REFERENCE_MATCHES',
                   'source':table,'games_by_field':dict(Counter(k for r in result.values() for k in r)),
                   'rejection_examples':rejected_examples,
                   **dict(counts)}


def _v55_r10_travel_from_cfbd(fixtures, features, seasons, at, index, *, raw_geography=None):
    """Verified CFBD geography fallback, not a school-stadium guess."""
    venues=raw_geography.get('venues',[]) if raw_geography is not None else _v55_cfbd_full_rows(index,'/venues',{})
    def coordinate(x):
        if not isinstance(x,dict):return None
        lat,lon=num(x.get('latitude')),num(x.get('longitude'))
        if lat is None or lon is None or abs(lat)>90 or abs(lon)>180 or (lat==lon==0):return None
        return (lat,lon,s(x.get('timezone')))
    def distinct(rows,key,mapper):
        groups=defaultdict(set)
        for r in rows:
            k=key(r);v=mapper(r)
            if k and v is not None:groups[k].add(v)
        return {k:next(iter(v)) for k,v in groups.items() if len(v)==1}
    vmap=distinct(venues,lambda r:_v55_live_id(r.get('id')),coordinate)
    result={}; holds=Counter()
    for y in seasons:
        games=raw_geography.get(('games',y),[]) if raw_geography is not None else _v55_cfbd_full_rows(index,'/games',{'year':y,'seasonType':'both','classification':'fbs'})
        teams=raw_geography.get(('teams',y),[]) if raw_geography is not None else _v55_cfbd_full_rows(index,'/teams/fbs',{'year':y})
        campuses=distinct(teams,lambda r:_v55_cfbd_school_key(r.get('school') or r.get('team')),lambda r:coordinate(r.get('location')))
        gmap=distinct(games,lambda r:_v55_live_id(r.get('id')),lambda r:(
            _v55_cfbd_school_key(r.get('homeTeam')),_v55_cfbd_school_key(r.get('awayTeam')),clock(r.get('startDate')),
            _v55_live_id(r.get('venueId')),r.get('neutralSite') if isinstance(r.get('neutralSite'),bool) else None))
        for gid,fixture in fixtures.items():
            if num(fixture.get('Season'))!=y:continue
            _,home,away,kick,_,_=_v55_board_fixture_identity(fixture)
            f=features.get(gid,{}) or {}; cid=_v55_live_id(f.get('cfbd_game_id') or fixture.get('CFBD_Game_ID'))
            game=gmap.get(cid)
            original=clock(f.get('cfbd_game_date_utc'))
            if (not game or not kick or kick<=at or game[2] not in {kick,original}
                    or (game[:2]!=(home,away) and not (game[4] is True and game[:2]==(away,home)))):
                holds['CFBD_GAME_IDENTITY_NOT_VERIFIED']+=1;continue
            v=vmap.get(game[3]);h=campuses.get(home);a=campuses.get(away)
            if not all((v,h,a)):
                holds['CFBD_VENUE_OR_CAMPUS_UNAVAILABLE']+=1;continue
            def distance(origin):
                x,b,z,d=map(math.radians,(*origin[:2],*v[:2]));u=math.sin((z-x)/2)**2+math.cos(x)*math.cos(z)*math.sin((d-b)/2)**2
                return 3958.7613*2*math.asin(min(1.,math.sqrt(max(0.,u))))
            def zone(origin):
                try:
                    delta=(kick.astimezone(ZoneInfo(v[2])).utcoffset()-kick.astimezone(ZoneInfo(origin[2])).utcoffset()).total_seconds()/3600
                    return abs(delta),int(delta>0),int(delta<0)
                except Exception:return None,None,None
            ht,he,hw=zone(h);atc,ae,aw=zone(a)
            rec=dict(Team_Travel_Miles=distance(h),Opp_Travel_Miles=distance(a),Team_Time_Zones_Crossed=ht,Opp_Time_Zones_Crossed=atc,
                Team_Travel_Eastward=he,Opp_Travel_Eastward=ae,Team_Travel_Westward=hw,Opp_Travel_Westward=aw,Travel_Destination_Resolved=1,
                Neutral_Site=int(game[4]) if game[4] is not None else None)
            result[gid]={k:v for k,v in rec.items() if v is not None}
    return result,{'status':'READ' if result else 'HOLD_CFBD_GEOGRAPHY','games':len(result),'holds':dict(holds),'source':'VERIFIED_CFBD_GAMES_VENUES_FBS_CAMPUSES'}


def _v55_r26e_raw_travel_geography(bq,fixtures,features,seasons,at):
    from google.cloud import bigquery
    cfg=bigquery.QueryJobConfig(query_parameters=[bigquery.ArrayQueryParameter('years','INT64',sorted(seasons)),bigquery.ScalarQueryParameter('at','TIMESTAMP',at)])
    sql="""SELECT Season,Endpoint,Params_JSON,Payload_JSON,Retrieved_At FROM `sharplogger.sharp_data.ncaaf_cfbd_api_archive`
       WHERE Retrieved_At<=@at AND ((Endpoint='/venues') OR (Season IN UNNEST(@years) AND Endpoint IN ('/games','/teams/fbs')))"""
    latest={};conflict=set()
    for row in bq.query(sql,job_config=cfg).result():
        try:
            ep=row['Endpoint'];p=json.loads(row['Payload_JSON']);q=json.loads(row['Params_JSON']);observed=clock(row['Retrieved_At'])
            if not observed or observed>at or not isinstance(p,dict) or not isinstance(q,dict):continue
            if ep=='/venues':
                if q!={}:continue
                group='venues';ident=_v55_live_id(p.get('id'))
            else:
                y=int(row['Season'])
                if int(q.get('year',0))!=y or y not in seasons:continue
                if ep=='/games':
                    if int(p.get('season',0))!=y or q.get('seasonType')!='both' or q.get('classification') not in (None,'fbs') or set(q)-{'year','seasonType','classification'}:continue
                    group=('games',y);ident=_v55_live_id(p.get('id'))
                elif ep=='/teams/fbs':
                    if set(q)!={'year'}:continue
                    group=('teams',y);ident=_v55_cfbd_school_key(p.get('school') or p.get('team'))
                else:continue
            if not ident:continue
            k=(group,ident);old=latest.get(k)
            if old is None or observed>old[0]:latest[k]=(observed,p);conflict.discard(k)
            elif observed==old[0] and p!=old[1]:conflict.add(k)
        except (ValueError,TypeError,KeyError,OverflowError):continue
    groups=defaultdict(list)
    for (group,ident),(_,p) in latest.items():
        if (group,ident) not in conflict:groups[group].append(p)
    result,audit=_v55_r10_travel_from_cfbd(fixtures,features,seasons,at,{},raw_geography=groups)
    audit.update(source='LATEST_EXACT_CFBD_ARCHIVE_GEOGRAPHY',conflicting_identity_rows=len(conflict),batch_completeness_certified=False)
    return result,audit


def _v55_miner_returning_inputs(bq_client,seasons,at):
    """Recover same-season preseason returning production by exact school."""
    from google.cloud import bigquery

    table='sharplogger.sharp_data.ncaaf_cfbd_miner_features_v1'
    field='CFBD_Returning_Pct_Receive_PPA'
    schema={f.name for f in bq_client.get_table(table).schema}
    if field not in schema:
        return {},{'status':'RETURNING_RECEIVE_FIELD_UNAVAILABLE','source':table}
    config=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter('seasons','INT64',sorted(seasons)),
        bigquery.ScalarQueryParameter('as_of','TIMESTAMP',at),
    ])
    rows=bq_client.query(f"""SELECT Season, Team_Key, `{field}` AS value
                  FROM `{table}` WHERE Season IN UNNEST(@seasons)
                  AND Game_Date < @as_of AND `{field}` IS NOT NULL
                  GROUP BY 1,2,3""",job_config=config).result()
    seen=defaultdict(set)
    for r in rows:
        team=_v55_cfbd_school_key(r['Team_Key'])
        value=num(r['value'])
        if team and value is not None and 0<=value<=1:
            seen[r['Season'],team].add(value)
    values={k:next(iter(v)) for k,v in seen.items() if len(v)==1}
    return values,{'status':'READ' if values else 'NO_UNAMBIGUOUS_SEASON_VALUES',
                   'source':table,'team_seasons':len(values),'conflicting_team_seasons':len(seen)-len(values)}


V55_CFBD_STATIC_RECOVERY_FIELDS=frozenset((
    'CFBD_PriorYear_SP_Rating','CFBD_PriorYear_FPI','CFBD_PriorYear_CORE_Overall',
    'CFBD_PriorYear_SRS_Rating','CFBD_Portal_Net_Prior_TotalPPA',
    'CFBD_Portal_Net_Prior_Usage','CFBD_Portal_Net_PriorPPA_Pct',
    'CFBD_Portal_Net_PriorUsage_Pct',
))




# Exact CFBD loader v2 pure feature recipes; no loader execution or warehouse writes.
import numpy as np
import pandas as pd
import unicodedata
from typing import Any, Iterable

def _v55_raw__team_key(x: Any) -> str:
    s = '' if x is None else str(x)
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode('ascii')
    s = s.lower().replace('&', ' and ')
    s = re.sub('[^a-z0-9]+', ' ', s).strip()
    replacements = {'st': 'state', 'mich': 'michigan', 'fla': 'florida', 'ill': 'illinois', 'ind': 'indiana', 'mass': 'massachusetts', 'miss': 'mississippi', 'mo': 'missouri', 'tenn': 'tennessee', 'tex': 'texas', 'va': 'virginia', 'wash': 'washington', 'wis': 'wisconsin', 'conn': 'connecticut', 'colo': 'colorado', 'ark': 'arkansas', 'cal': 'california', 'neb': 'nebraska'}
    toks = [replacements.get(t, t) for t in s.split()]
    s = ' '.join(toks)
    aliases = {'nc state': 'north carolina state', 'n c state': 'north carolina state', 'sc state': 'south carolina state', 's c state': 'south carolina state', 'e michigan': 'eastern michigan', 'w michigan': 'western michigan', 'c michigan': 'central michigan', 'n illinois': 'northern illinois', 's mississippi': 'southern mississippi', 'southern miss': 'southern mississippi'}
    return aliases.get(s, s)

def _v55_raw__person_key(x: Any) -> str:
    """Conservative player-name key; unlike team keys, do not expand abbreviations."""
    s = '' if x is None else str(x)
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode('ascii')
    return re.sub('[^a-z0-9]+', ' ', s.lower()).strip()

def _v55_raw__num(s: pd.Series | Iterable[Any]) -> pd.Series:
    return pd.to_numeric(s, errors='coerce')

def _v55_raw__first_col(df: pd.DataFrame, *names: str, default=np.nan) -> pd.Series:
    for name in names:
        if name in df.columns:
            return df[name]
    return pd.Series(default, index=df.index)

def _v55_raw__prior_player_value_table(ppa: pd.DataFrame, usage: pd.DataFrame) -> pd.DataFrame:
    """Normalize previous-season player PPA/usage for portal value matching."""
    parts = []
    if ppa is not None and (not ppa.empty):
        x = ppa.copy()
        z = pd.DataFrame(index=x.index)
        z['Team_Key'] = _v55_raw__first_col(x, 'team').map(_v55_raw__team_key)
        z['Player_Key'] = _v55_raw__first_col(x, 'name').map(_v55_raw__person_key)
        z['Position'] = _v55_raw__first_col(x, 'position').astype(str).str.upper().str.strip()
        z['Prior_Total_PPA'] = _v55_raw__num(_v55_raw__first_col(x, 'totalPPA.all', 'totalPPA.total', 'total_ppa_all'))
        z['Prior_Avg_PPA'] = _v55_raw__num(_v55_raw__first_col(x, 'averagePPA.all', 'averagePPA.total', 'average_ppa_all'))
        parts.append(z)
    base = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['Team_Key', 'Player_Key', 'Position', 'Prior_Total_PPA', 'Prior_Avg_PPA'])
    if usage is not None and (not usage.empty):
        u = usage.copy()
        uz = pd.DataFrame(index=u.index)
        uz['Team_Key'] = _v55_raw__first_col(u, 'team').map(_v55_raw__team_key)
        uz['Player_Key'] = _v55_raw__first_col(u, 'name').map(_v55_raw__person_key)
        uz['Prior_Usage'] = _v55_raw__num(_v55_raw__first_col(u, 'usage.overall', 'usage_all', 'overall'))
        if base.empty:
            base = uz
        else:
            base = base.merge(uz.drop_duplicates(['Team_Key', 'Player_Key'], keep='last'), on=['Team_Key', 'Player_Key'], how='outer')
    if 'Prior_Usage' not in base.columns:
        base['Prior_Usage'] = np.nan
    for c in ('Prior_Total_PPA', 'Prior_Avg_PPA'):
        if c not in base.columns:
            base[c] = np.nan
    if 'Position' not in base.columns:
        base['Position'] = ''
    return base.loc[base['Team_Key'].ne('') & base['Player_Key'].ne('')].drop_duplicates(['Team_Key', 'Player_Key'], keep='last')

def _v55_raw_build_portal_features(df: pd.DataFrame, year: int, prior_player_ppa: pd.DataFrame | None=None, prior_player_usage: pd.DataFrame | None=None, season_start: pd.Timestamp | None=None, *, resolved_values=None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=['Season', 'Team_Key'])
    x = df.copy()
    x['origin_key'] = _v55_raw__first_col(x, 'origin').map(_v55_raw__team_key)
    x['destination_key'] = _v55_raw__first_col(x, 'destination').map(_v55_raw__team_key)
    x['player_key'] = (_v55_raw__first_col(x, 'firstName').astype(str).str.strip() + ' ' + _v55_raw__first_col(x, 'lastName').astype(str).str.strip()).map(_v55_raw__person_key)
    x['rating_num'] = _v55_raw__num(_v55_raw__first_col(x, 'rating'))
    x['stars_num'] = _v55_raw__num(_v55_raw__first_col(x, 'stars'))
    x['position_u'] = _v55_raw__first_col(x, 'position').astype(str).str.upper().str.strip()
    x['eligibility_u'] = _v55_raw__first_col(x, 'eligibility').astype(str).str.upper().str.strip()
    x['transfer_date'] = pd.to_datetime(_v55_raw__first_col(x, 'transferDate'), errors='coerce', utc=True)
    x = x.loc[~x['eligibility_u'].eq('WITHDRAWN')].copy()
    if season_start is not None and pd.notna(season_start):
        cutoff = pd.Timestamp(season_start)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize('UTC')
        else:
            cutoff = cutoff.tz_convert('UTC')
        x = x.loc[x['transfer_date'].notna() & x['transfer_date'].lt(cutoff)].copy()
    pv = _v55_raw__prior_player_value_table(prior_player_ppa if prior_player_ppa is not None else pd.DataFrame(), prior_player_usage if prior_player_usage is not None else pd.DataFrame())
    if resolved_values is not None:
        for col in ('Prior_Total_PPA','Prior_Avg_PPA','Prior_Usage'):
            x[col]=[resolved_values.get(i,{}).get(col,np.nan) for i in x.index]
    elif not pv.empty:
        j = pv.rename(columns={'Team_Key': 'origin_key', 'Player_Key': 'player_key', 'Position': 'prior_position'})
        x = x.merge(j[['origin_key', 'player_key', 'Prior_Total_PPA', 'Prior_Avg_PPA', 'Prior_Usage']], on=['origin_key', 'player_key'], how='left')
    else:
        x['Prior_Total_PPA'] = np.nan
        x['Prior_Avg_PPA'] = np.nan
        x['Prior_Usage'] = np.nan
    teams = sorted((set(x['origin_key']) | set(x['destination_key'])) - {''})
    rows = []
    for tk in teams:
        inc = x[x['destination_key'].eq(tk)]
        out = x[x['origin_key'].eq(tk)]

        def avg(s):
            z = _v55_raw__num(s).dropna()
            return float(z.mean()) if len(z) else np.nan

        def mx(s):
            z = _v55_raw__num(s).dropna()
            return float(z.max()) if len(z) else np.nan

        def sm(s):
            z = _v55_raw__num(s).dropna()
            return float(z.sum()) if len(z) else np.nan

        def flow_sum(frame, col):
            if frame is None or len(frame) == 0:
                return 0.0
            z = _v55_raw__num(frame[col]).dropna()
            if resolved_values is not None and len(z)!=len(frame):
                return np.nan
            return float(z.sum()) if len(z) else np.nan
        rec = {'Season': year, 'Team_Key': tk, 'CFBD_Portal_In_Count': int(len(inc)), 'CFBD_Portal_Out_Count': int(len(out)), 'CFBD_Portal_Net_Count': int(len(inc) - len(out)), 'CFBD_Portal_In_Avg_Rating': avg(inc['rating_num']), 'CFBD_Portal_Out_Avg_Rating': avg(out['rating_num']), 'CFBD_Portal_In_Max_Rating': mx(inc['rating_num']), 'CFBD_Portal_Out_Max_Rating': mx(out['rating_num']), 'CFBD_Portal_In_4StarPlus': int((inc['stars_num'] >= 4).sum()), 'CFBD_Portal_Out_4StarPlus': int((out['stars_num'] >= 4).sum()), 'CFBD_Portal_In_QB_Count': int(inc['position_u'].eq('QB').sum()), 'CFBD_Portal_Out_QB_Count': int(out['position_u'].eq('QB').sum()), 'CFBD_Portal_In_QB_Best_Rating': mx(inc.loc[inc['position_u'].eq('QB'), 'rating_num']), 'CFBD_Portal_Out_QB_Best_Rating': mx(out.loc[out['position_u'].eq('QB'), 'rating_num']), 'CFBD_Portal_In_Prior_TotalPPA': flow_sum(inc, 'Prior_Total_PPA'), 'CFBD_Portal_Out_Prior_TotalPPA': flow_sum(out, 'Prior_Total_PPA'), 'CFBD_Portal_In_Prior_Usage': flow_sum(inc, 'Prior_Usage'), 'CFBD_Portal_Out_Prior_Usage': flow_sum(out, 'Prior_Usage'), 'CFBD_Portal_In_QB_Prior_TotalPPA': flow_sum(inc.loc[inc['position_u'].eq('QB')], 'Prior_Total_PPA'), 'CFBD_Portal_Out_QB_Prior_TotalPPA': flow_sum(out.loc[out['position_u'].eq('QB')], 'Prior_Total_PPA'), 'CFBD_Portal_Prior_Value_Matched_In': int(inc['Prior_Total_PPA'].notna().sum()), 'CFBD_Portal_Prior_Value_Matched_Out': int(out['Prior_Total_PPA'].notna().sum())}
        rec['CFBD_Portal_Net_Rating'] = rec['CFBD_Portal_In_Avg_Rating'] - rec['CFBD_Portal_Out_Avg_Rating'] if np.isfinite(rec['CFBD_Portal_In_Avg_Rating']) and np.isfinite(rec['CFBD_Portal_Out_Avg_Rating']) else np.nan
        rec['CFBD_Portal_Net_Prior_TotalPPA'] = rec['CFBD_Portal_In_Prior_TotalPPA'] - rec['CFBD_Portal_Out_Prior_TotalPPA'] if np.isfinite(rec['CFBD_Portal_In_Prior_TotalPPA']) and np.isfinite(rec['CFBD_Portal_Out_Prior_TotalPPA']) else np.nan
        rec['CFBD_Portal_Net_Prior_Usage'] = rec['CFBD_Portal_In_Prior_Usage'] - rec['CFBD_Portal_Out_Prior_Usage'] if np.isfinite(rec['CFBD_Portal_In_Prior_Usage']) and np.isfinite(rec['CFBD_Portal_Out_Prior_Usage']) else np.nan
        rows.append(rec)
    outdf = pd.DataFrame(rows)
    if not outdf.empty:
        outdf['CFBD_Portal_Net_PriorPPA_Pct'] = _v55_raw__num(outdf['CFBD_Portal_Net_Prior_TotalPPA']).rank(pct=True, method='average')
        outdf['CFBD_Portal_Net_PriorUsage_Pct'] = _v55_raw__num(outdf['CFBD_Portal_Net_Prior_Usage']).rank(pct=True, method='average')
        if resolved_values is not None:
            for raw,rank in (('CFBD_Portal_Net_Prior_TotalPPA','CFBD_Portal_Net_PriorPPA_Pct'),
                             ('CFBD_Portal_Net_Prior_Usage','CFBD_Portal_Net_PriorUsage_Pct')):
                if outdf[raw].isna().any():outdf[rank]=np.nan
    return outdf

def _v55_raw_build_prior_rating_features(sp: pd.DataFrame, srs: pd.DataFrame, fpi: pd.DataFrame, core: pd.DataFrame, target_year: int) -> pd.DataFrame:
    """Use only year-1 season ratings as static target-year context."""
    parts = []
    if sp is not None and (not sp.empty):
        x = sp.copy()
        z = pd.DataFrame(index=x.index)
        z['Team_Key'] = _v55_raw__first_col(x, 'team').map(_v55_raw__team_key)
        for dst, src in {'CFBD_PriorYear_SP_Rating': 'rating', 'CFBD_PriorYear_SP_Rank': 'ranking', 'CFBD_PriorYear_SP_SOS': 'sos', 'CFBD_PriorYear_SP_SecondOrderWins': 'secondOrderWins', 'CFBD_PriorYear_SP_Off_Rating': 'offense.rating', 'CFBD_PriorYear_SP_Off_Success': 'offense.success', 'CFBD_PriorYear_SP_Off_Explosiveness': 'offense.explosiveness', 'CFBD_PriorYear_SP_Off_Pace': 'offense.pace', 'CFBD_PriorYear_SP_Def_Rating': 'defense.rating', 'CFBD_PriorYear_SP_Def_Success': 'defense.success', 'CFBD_PriorYear_SP_Def_Explosiveness': 'defense.explosiveness', 'CFBD_PriorYear_SP_Def_Havoc': 'defense.havoc.total', 'CFBD_PriorYear_SP_ST_Rating': 'specialTeams.rating'}.items():
            z[dst] = _v55_raw__num(_v55_raw__first_col(x, src))
        parts.append(z.drop_duplicates('Team_Key', keep='last'))
    if srs is not None and (not srs.empty):
        x = srs.copy()
        z = pd.DataFrame(index=x.index)
        z['Team_Key'] = _v55_raw__first_col(x, 'team').map(_v55_raw__team_key)
        z['CFBD_PriorYear_SRS_Rating'] = _v55_raw__num(_v55_raw__first_col(x, 'rating'))
        z['CFBD_PriorYear_SRS_Rank'] = _v55_raw__num(_v55_raw__first_col(x, 'ranking'))
        parts.append(z.drop_duplicates('Team_Key', keep='last'))
    if fpi is not None and (not fpi.empty):
        x = fpi.copy()
        z = pd.DataFrame(index=x.index)
        z['Team_Key'] = _v55_raw__first_col(x, 'team').map(_v55_raw__team_key)
        for dst, src in {'CFBD_PriorYear_FPI': 'fpi', 'CFBD_PriorYear_FPI_Eff_Overall': 'efficiencies.overall', 'CFBD_PriorYear_FPI_Eff_Offense': 'efficiencies.offense', 'CFBD_PriorYear_FPI_Eff_Defense': 'efficiencies.defense', 'CFBD_PriorYear_FPI_Eff_ST': 'efficiencies.specialTeams', 'CFBD_PriorYear_FPI_SOS': 'resumeRanks.strengthOfSchedule', 'CFBD_PriorYear_FPI_SOR': 'resumeRanks.strengthOfRecord', 'CFBD_PriorYear_FPI_GameControl': 'resumeRanks.gameControl'}.items():
            z[dst] = _v55_raw__num(_v55_raw__first_col(x, src))
        parts.append(z.drop_duplicates('Team_Key', keep='last'))
    if core is not None and (not core.empty):
        x = core.copy()
        x['throughWeek_num'] = _v55_raw__num(_v55_raw__first_col(x, 'throughWeek'))
        z = pd.DataFrame(index=x.index)
        z['Team_Key'] = _v55_raw__first_col(x, 'team').map(_v55_raw__team_key)
        z['throughWeek_num'] = _v55_raw__num(_v55_raw__first_col(x, 'throughWeek'))
        z['CFBD_PriorYear_CORE_Overall'] = _v55_raw__num(_v55_raw__first_col(x, 'overall'))
        z['CFBD_PriorYear_CORE_Offense'] = _v55_raw__num(_v55_raw__first_col(x, 'offense'))
        z['CFBD_PriorYear_CORE_Defense'] = _v55_raw__num(_v55_raw__first_col(x, 'defense'))
        z['CFBD_PriorYear_CORE_Off_Plays'] = _v55_raw__num(_v55_raw__first_col(x, 'offensePlays'))
        z['CFBD_PriorYear_CORE_Def_Plays'] = _v55_raw__num(_v55_raw__first_col(x, 'defensePlays'))
        z = z.sort_values(['Team_Key', 'throughWeek_num']).drop_duplicates('Team_Key', keep='last').drop(columns='throughWeek_num')
        parts.append(z)
    if not parts:
        return pd.DataFrame(columns=['Season', 'Team_Key'])
    out = parts[0]
    for z in parts[1:]:
        out = out.merge(z, on='Team_Key', how='outer')
    out['Season'] = int(target_year)
    return out.loc[out['Team_Key'].ne('')]

def _v55_raw_build_elo_prior(elo: pd.DataFrame, target_rows: pd.DataFrame) -> pd.DataFrame:
    """Use the latest observed Elo snapshot strictly BEFORE the target week.

    The endpoint can skip a weekly snapshot (especially around championship
    games). Exact week-1 matching silently loses a previously recorded rating.
    Never use same-week or later snapshots, and do not cross season boundaries.
    """
    if elo.empty or target_rows.empty:
        return pd.DataFrame(index=target_rows.index)
    e = elo.copy()
    e['Season'] = _v55_raw__num(_v55_raw__first_col(e, 'year', 'season')).astype('Int64')
    e['Team_Key'] = _v55_raw__first_col(e, 'team').map(_v55_raw__team_key)
    e['snapshot_week'] = _v55_raw__num(_v55_raw__first_col(e, 'snapshot_week')).astype('Int64')
    e['elo'] = _v55_raw__num(_v55_raw__first_col(e, 'elo'))
    available = {}
    for (season, team, week), g in e.dropna(subset=['Season', 'Team_Key', 'snapshot_week', 'elo']).groupby(['Season', 'Team_Key', 'snapshot_week'], sort=False):
        unique = set((float(x) for x in g['elo']))
        if len(unique) == 1:
            available.setdefault((int(season), str(team)), []).append((int(week), next(iter(unique))))
    for entries in available.values():
        entries.sort()
    values = []
    for r in target_rows.itertuples():
        season = getattr(r, 'Season', None)
        week = getattr(r, 'Week', None)
        if pd.isna(season) or pd.isna(week):
            values.append(np.nan)
            continue
        earlier = [(w, rating) for w, rating in available.get((int(season), str(r.Team_Key)), ()) if w < int(week)]
        values.append(earlier[-1][1] if earlier else np.nan)
    return pd.DataFrame({'CFBD_Elo_Prior': values}, index=target_rows.index)


# Complete original response snapshots. The content-addressed row archive is
# not a batch-membership ledger: later batches can omit unchanged rows.
V55_CFBD_FULL_SOURCE_PREFIX='research/ncaaf/v55/cfbd_complete_source_recovery/'
V55_CFBD_FULL_SOURCE_SCHEMA='NCAAF_V55_CFBD_COMPLETE_RESPONSES_V1'


def _v55_cfbd_request_key(path, params):
    return (path, json.dumps(params,sort_keys=True,separators=(',',':')))


def _v55_cfbd_recovery_requests(season, games, at):
    prior=season-1
    requests=[('/player/portal',{'year':season}),
              ('/ppa/players/season',{'year':prior,'excludeGarbageTime':'true'}),
              ('/player/usage',{'year':prior,'excludeGarbageTime':'true'}),
              ('/ratings/sp',{'year':prior}),('/ratings/fpi',{'year':prior}),
              ('/ratings/core',{'year':prior}),('/teams/fbs',{'year':prior}),
              ('/teams/fbs',{'year':season}),
              ('/games',{'year':prior,'seasonType':'both','classification':'fcs'}),
              ('/lines',{'year':season,'seasonType':'both'}),
              ('/ratings/elo',{'year':season,'seasonType':'regular','preseason':'true'})]
    # Request only observed regular-season calendar weeks before at least one
    # future fixture week. Never use a same-week or postseason snapshot.
    target_weeks=[int(w) for g in games if (k:=clock(g.get('startDate'))) and k>at
                  and (w:=num(g.get('week'))) is not None and w==int(w) and w>=1]
    max_week=max(target_weeks,default=0)
    completed_weeks=sorted({int(w) for g in games if g.get('completed') is True
        and s(g.get('seasonType')).lower()=='regular' and (k:=clock(g.get('startDate')))
        and k<at and (w:=num(g.get('week'))) is not None and w==int(w) and 1<=w<max_week})
    requests.extend(('/ratings/elo',{'year':season,'week':w,'seasonType':'regular'}) for w in completed_weeks)
    return requests


def _v55_cfbd_collect_complete_sources(season, token, *, reader=None, now=None):
    reader=reader or _v55_qb_cfbd_read
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    if not at or not token:raise ValueError('CFBD_RECOVERY_REQUIRES_AWARE_TIME_AND_API_KEY')
    responses=[]
    def pull(path,params):
        try:
            if reader is _v55_qb_cfbd_read:
                import time
                time.sleep(0.35)
            rows=reader(path,params,token)
            if not isinstance(rows,list) or not all(isinstance(r,dict) for r in rows):
                raise ValueError('INVALID_COMPLETE_RESPONSE_SHAPE')
            entry={'endpoint':path,'params':params,'status':'SUCCESS' if rows else 'SUCCESS_EMPTY',
                   'retrieved_at':datetime.now(timezone.utc).isoformat(),'row_count':len(rows),
                   'payload_sha256':sha(rows),'rows':rows}
        except Exception as exc:
            entry={'endpoint':path,'params':params,'status':'SOURCE_REQUEST_FAILED',
                   'retrieved_at':datetime.now(timezone.utc).isoformat(),
                   'error_type':type(exc).__name__,'http_status':getattr(exc,'code',None)}
        responses.append(entry)
        return entry.get('rows',[])
    games=pull('/games',{'year':season,'seasonType':'both','classification':'fbs'})
    pull('/venues',{})
    deferred=[]
    for path,params in _v55_cfbd_recovery_requests(season,games,at):
        if path=='/ratings/elo' and 'week' in params:deferred.append((path,params))
        else:pull(path,params)
    # Target the known missing schools, plus FBS schools entirely absent from
    # either national production response. No player value is inferred from absence.
    prior=season-1
    lookup={_v55_cfbd_request_key(r['endpoint'],r['params']):r for r in responses}
    def rows(ep,q):return lookup.get(_v55_cfbd_request_key(ep,q),{}).get('rows',[])
    fbs=rows('/teams/fbs',{'year':prior})
    national={'year':prior,'excludeGarbageTime':'true'}
    represented=[{_v55_cfbd_school_key(r.get('team')) for r in rows(ep,national)}
                 for ep in ('/ppa/players/season','/player/usage')]
    schools={_v55_cfbd_school_key(r.get('school') or r.get('team')):s(r.get('school') or r.get('team')) for r in fbs}
    slate_teams={_v55_cfbd_school_key(g.get(side)) for g in games
                 if (k:=clock(g.get('startDate'))) and at<k<=at+timedelta(days=14)
                 for side in ('homeTeam','awayTeam')}-{''}
    targets=set(slate_teams)
    # Also check schools where all outgoing player names are unmatched or
    # one name has competing production values in the national source.
    portal_rows=rows('/player/portal',{'year':season})
    starts=[v for g in games if (v:=clock(g.get('startDate')))]
    outgoing=defaultdict(set)
    if starts:
        for r in portal_rows:
            date=pd.to_datetime(r.get('transferDate'),errors='coerce',utc=True)
            if pd.isna(date) or date>=min(starts) or s(r.get('eligibility')).upper()=='WITHDRAWN':continue
            t=_v55_cfbd_school_key(r.get('origin')); n=_v55_raw__person_key(s(r.get('firstName'))+' '+s(r.get('lastName')))
            if t and n:outgoing[t].add(n)
    for ep,field in (('/ppa/players/season','totalPPA.all'),('/player/usage','usage.overall')):
        observed=defaultdict(lambda:defaultdict(set))
        for r in pd.json_normalize(rows(ep,national),sep='.').to_dict('records'):
            t=_v55_cfbd_school_key(r.get('team')); n=_v55_raw__person_key(r.get('name')); v=num(r.get(field))
            if t and n and v is not None:observed[t][n].add(v)
        targets.update(t for t,names in outgoing.items() if t in slate_teams and any(len(observed[t][n])!=1 for n in names))
    pull('/roster',{'year':prior,'classification':'fbs'})
    for t in sorted(targets & schools.keys()):
        school=schools[t]
        for ep in ('/ppa/players/season','/player/usage'):
            pull(ep,{**national,'team':school})
        pull('/roster',{'year':prior,'team':school})
    # Evidence-only requests. Unfiltered production is NOT a substitute for
    # the frozen garbage-time-filtered fields. Positive play stats are not snaps.
    for t in sorted(slate_teams & schools.keys()):
        school=schools[t]
        for ep in ('/ppa/players/season','/player/usage'):
            pull(ep,{'year':prior,'excludeGarbageTime':'false','team':school})
        pull('/stats/player/season',{'year':prior,'team':school,'seasonType':'both'})
    # Request player-linked play stats only for unresolved targeted transfers
    # with verified athlete identities. API caps results at 2,000; no absence inference.
    if starts and portal_rows:
        current_index={_v55_cfbd_request_key(r['endpoint'],r['params']):r for r in responses}
        _,identity=_v55_portal_identity_values(pd.json_normalize(portal_rows,sep='.'),
            pd.json_normalize(rows('/ppa/players/season',national),sep='.'),
            pd.json_normalize(rows('/player/usage',national),sep='.'),current_index,prior,min(starts))
        wanted={(r['origin'],r['athlete_id']) for r in identity['target_and_conflict_player_details']
            if r['origin'] in slate_teams and r['athlete_id'] and str(r['athlete_id']).isdigit()
            and any(v=='NO_RECORDED_PRODUCTION_UNVERIFIED' for v in r['states'].values())}
        for t,aid in sorted(wanted):
            if t in schools:pull('/plays/stats',{'year':prior,'team':schools[t],'athleteId':int(aid),'seasonType':'both'})
    for path,params in deferred:pull(path,params)
    # SP's national response contains non-FBS labels, so absence alone does
    # not certify its scope. Request the specific newly promoted FBS school.
    current=rows('/teams/fbs',{'year':season})
    for r in current:
        school=s(r.get('school') or r.get('team')); t=_v55_cfbd_school_key(school)
        if t and t not in schools:pull('/ratings/sp',{'year':prior,'team':school})
    return {'schema':V55_CFBD_FULL_SOURCE_SCHEMA,'season':season,'started_at':at.isoformat(),
            'completed_at':datetime.now(timezone.utc).isoformat(),'responses':responses,
            'complete_response_bodies_not_content_deduplicated':True,
            'historical_vintage_certified':False,'bet_authority':0}


def _v55_cfbd_validate_complete_sources(doc, at):
    if (not isinstance(doc,dict) or doc.get('schema')!=V55_CFBD_FULL_SOURCE_SCHEMA
        or doc.get('bet_authority')!=0 or doc.get('historical_vintage_certified') is not False
        or not doc.get('complete_response_bodies_not_content_deduplicated')):
        raise ValueError('INVALID_CFBD_COMPLETE_SOURCE_SCHEMA')
    started,completed=clock(doc.get('started_at')),clock(doc.get('completed_at'))
    if not started or not completed or not started<=completed<=at:
        raise ValueError('CFBD_COMPLETE_SOURCE_NOT_VISIBLE_AS_OF_AUDIT')
    indexed={}
    for r in doc.get('responses',[]):
        path,params=r.get('endpoint'),r.get('params')
        if not isinstance(path,str) or not isinstance(params,dict):raise ValueError('INVALID_CFBD_RESPONSE_IDENTITY')
        key=_v55_cfbd_request_key(path,params); observed=clock(r.get('retrieved_at'))
        if key in indexed or not observed or not started<=observed<=completed:
            raise ValueError('CFBD_COMPLETE_SOURCE_DUPLICATE_OR_INVALID_TIMESTAMP')
        if r.get('status') in ('SUCCESS','SUCCESS_EMPTY'):
            rows=r.get('rows')
            if (not isinstance(rows,list) or not all(isinstance(x,dict) for x in rows)
                or len(rows)!=r.get('row_count') or sha(rows)!=r.get('payload_sha256')
                or bool(rows)!=(r['status']=='SUCCESS')):
                raise ValueError('CFBD_COMPLETE_SOURCE_PAYLOAD_HASH_OR_COUNT_MISMATCH')
        elif r.get('status')!='SOURCE_REQUEST_FAILED':raise ValueError('INVALID_CFBD_RESPONSE_STATUS')
        indexed[key]=r
    return indexed


def recover_cfbd_sources_main(argv=None):
    parser=argparse.ArgumentParser(description='Collect immutable full CFBD source responses, without model training or warehouse mutation')
    parser.add_argument('--season',type=int,required=True)
    parser.add_argument('--bucket',default=os.getenv('MODEL_BUCKET','sharp-models'))
    args=parser.parse_args(argv)
    token=os.getenv('CFBD_API_KEY','')
    if not token:parser.error('CFBD_API_KEY must be set in the environment')
    from google.cloud import storage
    doc=_v55_cfbd_collect_complete_sources(args.season,token)
    _v55_cfbd_validate_complete_sources(doc,datetime.now(timezone.utc))
    report=_v55_persist_complete_cfbd_sources(storage.Client(project='sharplogger'),args.bucket,doc)
    print(json.dumps(report,sort_keys=True),file=sys.stderr)
    # stdout is the URI only so Cloud Shell may save it without scraping logs.
    print(report['uri'])
    return 0


def _v55_persist_complete_cfbd_sources(storage_client,bucket,doc):
    _v55_cfbd_validate_complete_sources(doc,datetime.now(timezone.utc))
    payload=json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    key=V55_CFBD_FULL_SOURCE_PREFIX+str(doc['season'])+'/'+stamp+'_'+hashlib.sha256(payload).hexdigest()+'.json'
    blob=storage_client.bucket(bucket).blob(key)
    blob.upload_from_string(payload,content_type='application/json',if_generation_match=0)
    if hashlib.sha256(blob.download_as_bytes()).digest()!=hashlib.sha256(payload).digest():
        raise RuntimeError('CFBD_COMPLETE_SOURCE_READBACK_HASH_MISMATCH')
    report=[{k:v for k,v in r.items() if k!='rows'} for r in doc['responses']]
    return {'status':'COMPLETE_RESPONSE_CAPTURED','uri':'gs://'+bucket+'/'+key,
            'requests':report,'request_count':len(report),'bet_authority':0,
            'failed_requests':sum(r['status']=='SOURCE_REQUEST_FAILED' for r in report),
            'historical_vintage_certified':False}


def _v55_collect_cfbd_sources_for_audit(storage_client,bucket,season):
    """Explicit one-time job option. Never runs in the normal scanner."""
    if not truth(os.getenv('NCAAF_V55_CFBD_RECOVER_COMPLETE_SOURCES')):
        return {'status':'NOT_REQUESTED','api_calls':0}
    if (s(os.getenv('SPORT')).upper()!='NCAAF' or
            s(os.getenv('MARKET')).lower()!='ncaaf_v55_live_audit'):
        return {'status':'HOLD_SOURCE_RECOVERY_REQUIRES_EXPLICIT_LIVE_AUDIT_MODE','api_calls':0}
    token=s(os.getenv('CFBD_API_KEY'))
    if not token:return {'status':'HOLD_CFBD_API_KEY_NOT_CONFIGURED','api_calls':0}
    doc=_v55_cfbd_collect_complete_sources(season,token)
    return _v55_persist_complete_cfbd_sources(storage_client,bucket,doc)


def _v55_read_cfbd_complete_sources(storage_client,bucket,at):
    uri=s(os.getenv('NCAAF_V55_CFBD_SOURCE_RECOVERY_URI'))
    if uri.upper()=='AUTO':uri=''
    if not uri:
        # Normal weekly runs can reuse the immutable season bundle without API
        # calls. Explicit URI still wins. Do not silently select a failed bundle.
        if truth(os.getenv('NCAAF_V55_CFBD_DISABLE_AUTO_REUSE')):return {},{'status':'AUTO_REUSE_DISABLED'}
        season=at.year-1 if at.month==1 else at.year
        prefix=V55_CFBD_FULL_SOURCE_PREFIX+str(season)+'/'
        candidates=sorted((b.name for b in storage_client.list_blobs(bucket,prefix=prefix) if b.name.endswith('.json')),reverse=True)
        rejected=[]
        for key in candidates:
            try:
                payload=storage_client.bucket(bucket).blob(key).download_as_bytes()
                if hashlib.sha256(payload).hexdigest()!=key.rsplit('_',1)[-1].removesuffix('.json'):raise ValueError('OBJECT_HASH')
                doc=json.loads(payload); index=_v55_cfbd_validate_complete_sources(doc,at)
                y=doc['season']; prior=y-1
                required=[('/games',{'year':y,'seasonType':'both','classification':'fbs'}),('/player/portal',{'year':y}),('/ppa/players/season',{'year':prior,'excludeGarbageTime':'true'}),('/player/usage',{'year':prior,'excludeGarbageTime':'true'})]
                required.extend([('/ratings/'+ep,{'year':prior}) for ep in ('sp','fpi','core')])
                required.extend([('/teams/fbs',{'year':prior}),('/teams/fbs',{'year':y}),
                    ('/games',{'year':prior,'seasonType':'both','classification':'fcs'}),
                    ('/lines',{'year':y,'seasonType':'both'})])
                if y!=season or not all(index.get(_v55_cfbd_request_key(ep,q),{}).get('status')=='SUCCESS' for ep,q in required):raise ValueError('REQUIRED_RESPONSE_MISSING')
                if not any(e.get('endpoint')=='/ratings/elo' and e.get('status')=='SUCCESS' and e.get('params',{}).get('year')==y for e in index.values()):raise ValueError('ELO_RESPONSE_MISSING')
                return index,{'status':'VERIFIED_COMPLETE_RESPONSES','uri':'gs://'+bucket+'/'+key,'season':y,'completed_at':doc['completed_at'],'selection':'AUTO_LATEST_VALID_SEASON_BUNDLE','rejected_newer_objects':rejected,'historical_vintage_certified':False,'requests':[{k:v for k,v in r.items() if k!='rows'} for r in index.values()]}
            except Exception as exc:rejected.append({'key':key,'reason':type(exc).__name__})
        return {},{'status':'NO_VALID_AUTO_REUSE_BUNDLE','rejected_objects':rejected}
    prefix='gs://'+bucket+'/'+V55_CFBD_FULL_SOURCE_PREFIX
    if not uri.startswith(prefix) or not uri.endswith('.json'):
        raise ValueError('CFBD_COMPLETE_SOURCE_URI_OUTSIDE_APPROVED_BUCKET_PREFIX')
    key=uri[len('gs://'+bucket+'/'):]
    payload=storage_client.bucket(bucket).blob(key).download_as_bytes()
    if hashlib.sha256(payload).hexdigest()!=key.rsplit('_',1)[-1].removesuffix('.json'):
        raise ValueError('CFBD_COMPLETE_SOURCE_OBJECT_HASH_MISMATCH')
    doc=json.loads(payload); index=_v55_cfbd_validate_complete_sources(doc,at)
    return index,{'status':'VERIFIED_COMPLETE_RESPONSES','uri':uri,'season':doc['season'],
                  'completed_at':doc['completed_at'],'historical_vintage_certified':False,
                  'requests':[{k:v for k,v in r.items() if k!='rows'} for r in index.values()]}


def _v55_cfbd_full_response(index,path,params):
    return index.get(_v55_cfbd_request_key(path,params),{})


def _v55_cfbd_full_rows(index,path,params):
    r=_v55_cfbd_full_response(index,path,params)
    return r.get('rows',[]) if r.get('status') in ('SUCCESS','SUCCESS_EMPTY') else []


def _v55_cfbd_source_team_classification(index,season):
    # Positive classification from actual game participants, not inferred from
    # the absence of a team in a list. Conflicting classifications stay unknown.
    seen=defaultdict(set)
    for classification in ('fbs','fcs'):
        for g in _v55_cfbd_full_rows(index,'/games',{'year':season,'seasonType':'both','classification':classification}):
            for side in ('home','away'):
                t=_v55_cfbd_school_key(g.get(side+'Team')); c=s(g.get(side+'Classification')).upper()
                if t and c in ('FBS','FCS'):seen[t].add(c)
    for g in _v55_cfbd_full_rows(index,'/teams/fbs',{'year':season}):
        t=_v55_cfbd_school_key(g.get('school') or g.get('team'))
        if t:seen[t].add('FBS')
    return {t:next(iter(cs)) if len(cs)==1 else 'CLASSIFICATION_CONFLICT' for t,cs in seen.items()}


def _v55_cfbd_rating_row_identity(row,year):
    # CFBD team SP/CORE/FPI response schema identifies the team and year.
    # Never attribute a national-average row to the requested school.
    if num(row.get('year',row.get('season'))) != year:return ''
    return _v55_cfbd_school_key(row.get('team'))


def _v55_cfbd_rating_source_state(index,year,team,ep,raw,classification):
    r=_v55_cfbd_full_response(index,ep,{'year':year})
    if not r:return 'SOURCE_NOT_INGESTED'
    if r.get('status')=='SOURCE_REQUEST_FAILED':return 'SOURCE_REQUEST_FAILED'
    rows=r.get('rows',[])
    matched=[x for x in rows if _v55_cfbd_rating_row_identity(x,year)==team]
    for e in index.values():
        q=e.get('params',{})
        if e.get('endpoint')==ep and q.get('year')==year and _v55_cfbd_school_key(q.get('team'))==team and e.get('status')=='SUCCESS':
            matched.extend(x for x in e['rows'] if _v55_cfbd_rating_row_identity(x,year)==team)
    if matched:
        if ep=='/ratings/core':
            weeks=[num(x.get('throughWeek')) for x in matched]
            known=[w for w in weeks if w is not None]
            if known:matched=[x for x in matched if num(x.get('throughWeek'))==max(known)]
        values={v for x in matched if (v:=num(x.get(raw))) is not None}
        return 'AVAILABLE' if len(values)==1 else 'SOURCE_CONFLICT' if len(values)>1 else 'SOURCE_FIELD_NULL'
    if not rows:return 'SOURCE_RESPONSE_EMPTY_UNVERIFIED'
    # A successful full response and verified FCS classification establish the
    # observed omission; not a permanent assertion about every CFBD product.
    fbs={_v55_cfbd_school_key(x.get('school') or x.get('team')) for x in
         _v55_cfbd_full_rows(index,'/teams/fbs',{'year':year})}
    fbs.discard('')
    rated={_v55_cfbd_school_key(x.get('team')) for x in rows if _v55_cfbd_school_key(x.get('team'))}
    rated-= {'nationalaverage','nationalaverages','fbsaverage','fbsaverages','average','averages'}
    if (classification=='FCS' and team not in fbs and len(fbs)>=100 and rated
            and rated<=fbs and len(rated)/len(fbs)>=.95):
        return 'STRUCTURAL_UNAVAILABLE_IN_VERIFIED_RESPONSE'
    if classification=='FCS':
        specific=[e for e in index.values() if e.get('endpoint')==ep and e.get('params',{}).get('year')==year and _v55_cfbd_school_key(e.get('params',{}).get('team'))==team]
        if len(specific)==1 and specific[0].get('status')=='SUCCESS_EMPTY':
            return 'STRUCTURAL_UNAVAILABLE_IN_VERIFIED_RESPONSE'
        if specific and any(e.get('status')=='SOURCE_REQUEST_FAILED' for e in specific):return 'SOURCE_REQUEST_FAILED'
        if specific and all(e.get('status') in ('SUCCESS','SUCCESS_EMPTY') for e in specific):
            returned=[p for e in specific for p in e.get('rows',[])]
            # SP sometimes returns a league aggregate. This is not the team rating.
            if returned and all(_v55_cfbd_rating_row_identity(p,year) in ('nationalaverage','nationalaverages','fbsaverage','fbsaverages','average','averages') for p in returned):
                return 'SOURCE_TEAM_OMITTED_TARGETED_RESPONSE_AGGREGATE_ONLY'
            if returned:return 'SOURCE_TARGETED_RESPONSE_IDENTITY_MISMATCH'
        return 'SOURCE_TEAM_ABSENT_VERIFIED_FCS_SCOPE_UNCERTIFIED' 
    return 'SOURCE_TEAM_ABSENT_UNVERIFIED'


def _v55_portal_participation_evidence(index,year,detail):
    team=_v55_cfbd_school_key(detail['origin']); aid=_v55_live_id(detail.get('athlete_id'))
    result={'status':'UNVERIFIED_MISSING','eligible_zero_certified':False,'sources':[]}
    for e in index.values():
        q=e.get('params',{}); ep=e.get('endpoint')
        if q.get('year')!=year or _v55_cfbd_school_key(q.get('team'))!=team:continue
        if ep not in ('/ppa/players/season','/player/usage','/stats/player/season','/plays/stats'):continue
        if ep in ('/ppa/players/season','/player/usage') and q.get('excludeGarbageTime')!='false':continue
        if ep=='/plays/stats' and _v55_live_id(q.get('athleteId'))!=aid:continue
        matches=[]
        for p in e.get('rows',[]):
            ids={_v55_live_id(p.get(k)) for k in ('athleteId','playerId','id')}-{''}
            if not aid or ids!={aid} or _v55_cfbd_school_key(p.get('team'))!=team:continue
            if any(k in p and num(p[k])!=year for k in ('season','year')):continue
            matches.append(p)
        rec={'endpoint':ep,'params':q,'status':e.get('status'),'response_rows':e.get('row_count'),
             'matched_rows':len(matches),'stat_types':sorted({s(p.get('statType') or p.get('stat_type') or p.get('category')) for p in matches}-{''}),
             'potentially_truncated':ep=='/plays/stats' and (e.get('row_count') or 0)>=2000}
        if ep in ('/ppa/players/season','/player/usage'):
            rec['observations']=matches
        result['sources'].append(rec)
    if any(r['matched_rows'] and r['endpoint'] in ('/ppa/players/season','/player/usage') for r in result['sources']):
        result['status']='UNFILTERED_PRODUCTION_PRESENT_FILTERED_ABSENCE_UNRESOLVED'
    elif any(r['matched_rows'] for r in result['sources']):result['status']='RECORDED_ACTIVITY_PRESENT_ELIGIBLE_PRODUCTION_UNVERIFIED'
    elif result['sources']:result['status']='NO_MATCHED_ACTIVITY_NOT_PROOF_OF_ZERO'
    return result


def _v55_portal_identity_values(portal, ppa, usage, index, year, cutoff):
    """Resolve original player observations, never impute absent production.

    Portal record id is NOT assumed to be an athlete id. Explicit playerId /
    athleteId or a unique prior-team roster name supplies identity. Production
    records may use id as the athlete identifier. Distinct known identities or
    conflicting finite observations stay unknown, regardless of response order.
    """
    def clean(v):
        return _v55_live_id(v)
    def pid(r, allow_id=False):
        vals={clean(r.get(k)) for k in ('athleteId','playerId')} - {''}
        if not vals and allow_id:vals={clean(r.get('id'))}-{''}
        return next(iter(vals)) if len(vals)==1 else ''
    def name(r):
        return _v55_raw__person_key(clean(r.get('name')) or ' '.join([clean(r.get('firstName')),clean(r.get('lastName'))]))
    def team(r):return _v55_raw__team_key(clean(r.get('team')) or clean(r.get('school')))
    roster=defaultdict(set)
    for e in index.values():
        if e.get('endpoint')!='/roster' or e.get('params',{}).get('year')!=year or e.get('status')!='SUCCESS':continue
        for r in e['rows']:
            t=team(r); n=name(r); i=pid(r,True)
            if t and n and i:roster[t,n].add(i)
    observations=defaultdict(list); production_ids=defaultdict(set)
    metric_specs={'/ppa/players/season':(ppa,{'Prior_Total_PPA':('totalPPA.all','totalPPA.total','total_ppa_all'), 'Prior_Avg_PPA':('averagePPA.all','averagePPA.total','average_ppa_all')}),
                  '/player/usage':(usage,{'Prior_Usage':('usage.overall','usage_all','overall')})}
    for ep,(frame,metrics) in metric_specs.items():
        sources=[('national',frame.to_dict('records'))]
        for e in index.values():
            q=e.get('params',{})
            if e.get('endpoint')==ep and q.get('year')==year and q.get('team') and q.get('excludeGarbageTime')=='true' and e.get('status')=='SUCCESS':
                expected=_v55_raw__team_key(q['team'])
                rr=pd.json_normalize(e['rows'],sep='.').to_dict('records')
                sources.append(('team_specific',[r for r in rr if team(r)==expected]))
        for source,records in sources:
            for r in records:
                t=team(r); n=name(r); i=pid(r,True)
                if not t or not n:continue
                ids=roster.get((t,n),set())
                if not i and len(ids)==1:i=next(iter(ids))
                if i:production_ids[t,n].add(i)
                for metric,fields in metrics.items():
                    v=next((num(r.get(k)) for k in fields if num(r.get(k)) is not None),None)
                    if v is not None:observations[t,metric].append((n,i,v,source))
    values={}; counts=Counter(); detail=[]
    for ix,r in portal.iterrows():
        r=r.to_dict(); date=pd.to_datetime(r.get('transferDate'),errors='coerce',utc=True)
        if s(r.get('eligibility')).upper()=='WITHDRAWN' or pd.isna(date) or date>=cutoff:continue
        t=_v55_raw__team_key(clean(r.get('origin'))); n=name(r); i=pid(r)
        ids=roster.get((t,n),set()); explicit=i
        if not i and len(ids)==1:i=next(iter(ids))
        values[ix]={}; states={}
        for metric in ('Prior_Total_PPA','Prior_Avg_PPA','Prior_Usage'):
            pool=observations[t,metric]; same=[o for o in pool if o[0]==n]
            known={o[1] for o in same if o[1]} | ids | production_ids[t,n]
            if i:
                matches=[o for o in pool if o[1]==i]
                # Name-only values are usable only with unambiguous identity.
                if not (known-{i}):matches += [o for o in same if not o[1]]
            elif len(known)<=1:matches=same
            else:matches=[]
            unique={o[2] for o in matches}
            if len(unique)==1:
                values[ix][metric]=next(iter(unique)); state='AVAILABLE_ID' if i and any(o[1]==i for o in matches) else 'AVAILABLE_EXACT_NAME'
                if any(o[3]=='team_specific' for o in matches) and not any(o[3]=='national' for o in matches):state='AVAILABLE_TEAM_SPECIFIC'
            elif len(unique)>1 or (not i and len(known)>1) or (i and not matches and bool(known-{i})):state='SOURCE_CONFLICT'
            else:state='NO_RECORDED_PRODUCTION_UNVERIFIED'
            states[metric]=state;counts[state]+=1
        if any(v in ('SOURCE_CONFLICT','NO_RECORDED_PRODUCTION_UNVERIFIED') for v in states.values()):
            detail.append({'origin':t,'destination':clean(r.get('destination')),'player':n,'athlete_id':i or None,'explicit_portal_athlete_id':explicit or None,'states':states,'values':values[ix]})
    for d in detail:
        d['participation_evidence']=_v55_portal_participation_evidence(index,year,d)
    return values,{'counts':dict(counts),'target_and_conflict_player_details':detail,'no_production_is_not_zero':True,'ranking_population_recomputed':True,'historical_vintage_certified':False}


def _v55_raw_cfbd_recovery(bq, fixtures, features, seasons, at, static, complete_sources=None):
    """Read original CFBD payloads, no API calls or writes; shadow evidence only."""
    from google.cloud import bigquery
    endpoints=['/games','/player/portal','/ppa/players/season','/player/usage',
               '/ratings/elo','/ratings/sp','/ratings/fpi','/ratings/core']
    cfg=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter('years','INT64',sorted(set(seasons)|{y-1 for y in seasons})),
        bigquery.ArrayQueryParameter('endpoints','STRING',endpoints),
        bigquery.ScalarQueryParameter('at','TIMESTAMP',at)])
    sql="""SELECT Season, Endpoint, Params_JSON, Archive_Batch_ID, Row_Index, Retrieved_At, Payload_JSON
    FROM `sharplogger.sharp_data.ncaaf_cfbd_api_archive`
    WHERE Season IN UNNEST(@years) AND Endpoint IN UNNEST(@endpoints) AND Retrieved_At<=@at"""
    complete_sources=complete_sources or {}
    batches=defaultdict(list); allrows=defaultdict(list); counts=Counter()
    for r in bq.query(sql,job_config=cfg).result():
        try:
            y=int(r['Season']); ep=r['Endpoint']; params=json.loads(r['Params_JSON']); payload=json.loads(r['Payload_JSON']); seen=clock(r['Retrieved_At'])
            if not isinstance(payload,dict) or not isinstance(params,dict) or int(params.get('year',-1))!=y or not seen or seen>at:continue
            allrows[y,ep].append((params,payload,seen))
            batches[y,ep,str(r['Params_JSON']),str(r['Archive_Batch_ID'])].append((int(r['Row_Index']),payload,seen))
        except (ValueError,TypeError,KeyError):counts['invalid_archive_rows']+=1
    # Successful explicit complete responses are a separate evidence source.
    # For the same endpoint+parameters, do not mix conflicting archived versions.
    for entry in complete_sources.values():
        params=entry['params']; y=num(params.get('year')); ep=entry['endpoint']
        if y is None or entry.get('status') not in ('SUCCESS','SUCCESS_EMPTY'):continue
        y=int(y); seen=clock(entry['retrieved_at'])
        if not seen or seen>at:continue
        allrows[y,ep]=[(q,p,t) for q,p,t in allrows[y,ep] if q!=params or (ep in ('/games','/ratings/elo') and t>seen)]
        allrows[y,ep].extend((params,p,seen) for p in entry['rows'])
    def frame(y,ep,params):
        full=_v55_cfbd_full_response(complete_sources,ep,params)
        if full.get('status') in ('SUCCESS','SUCCESS_EMPTY'):
            return pd.json_normalize(full['rows'],sep='.')
        # Archive content deduplication may leave incomplete later batches.
        # Never union different portal snapshots (withdrawals/changes would double count).
        choices=[]
        for (yr,path,p,bid),rows in batches.items():
            if (yr,path)!=(y,ep) or json.loads(p)!=params:continue
            indices=sorted(x[0] for x in rows)
            if indices!=list(range(len(rows))):continue
            choices.append((max(x[2] for x in rows),bid,rows))
        if not choices:return pd.DataFrame()
        _,_,rows=max(choices,key=lambda z:(z[0],z[1]))
        return pd.json_normalize([x[1] for x in sorted(rows,key=lambda x:x[0])],sep='.')
    target=defaultdict(set)
    for f in fixtures.values():
        _,h,a,_,_,_=_v55_board_fixture_identity(f); y=num(f.get('Season'))
        if y in seasons:target[int(y)].update((h,a))
    stat={}; elo={}; reports={}; coherent_portal={}
    portal_fields={x for x in V55_CFBD_STATIC_RECOVERY_FIELDS if 'Portal' in x}
    rating_fields={x for x in V55_CFBD_STATIC_RECOVERY_FIELDS if 'PriorYear' in x}
    def put(y,t,values):
        for field,value in values.items():
            if num(value) is not None and num(static.get((y,t),{}).get(field)) is None:
                stat.setdefault((y,t),{})[field]=float(value)
    for y in sorted(seasons):
        report=reports[str(y)]={}; teams=target[y]
        # Use the original season-wide transfer population and first kickoff.
        game_rows=[p for q,p,_ in allrows[y,'/games'] if q.get('classification')=='fbs' and q.get('seasonType')=='both']
        starts=[clock(p.get('startDate')) for p in game_rows]; starts=[v for v in starts if v]
        portal=frame(y,'/player/portal',{'year':y})
        ppa=frame(y-1,'/ppa/players/season',{'year':y-1,'excludeGarbageTime':'true'})
        usage=frame(y-1,'/player/usage',{'year':y-1,'excludeGarbageTime':'true'})
        report['portal_source_rows']={'portal':len(portal),'ppa':len(ppa),'usage':len(usage),'games':len(game_rows)}
        full_requests=[('/games',{'year':y,'seasonType':'both','classification':'fbs'}),
            ('/player/portal',{'year':y}),('/ppa/players/season',{'year':y-1,'excludeGarbageTime':'true'}),
            ('/player/usage',{'year':y-1,'excludeGarbageTime':'true'})]
        full_inputs=all(_v55_cfbd_full_response(complete_sources,ep,q).get('status')=='SUCCESS' for ep,q in full_requests)
        if full_inputs:
            # Only the exact original full FBS schedule population sets cutoff.
            game_rows=_v55_cfbd_full_rows(complete_sources,*full_requests[0])
            starts=[v for g in game_rows if (v:=clock(g.get('startDate')))]
        # Successful HTTP retrieval alone does not establish provider-side
        # population completeness. Reject missing required schema/season scope.
        if full_inputs:
            required=(('origin','destination','firstName','lastName','transferDate'),
                      ('team','name'),('team','name'))
            full_inputs=(all(set(fields)<=set(f.columns) for f,fields in zip((portal,ppa,usage),required))
                         and any(c in ppa for c in ('totalPPA.all','totalPPA.total','total_ppa_all'))
                         and any(c in usage for c in ('usage.overall','usage_all','overall'))
                         and all(clock(g.get('startDate')) and num(g.get('season',y))==y for g in game_rows))
        report['complete_response_inputs']=full_inputs
        report['portal_season_cutoff']=min(starts).isoformat() if starts else None
        if starts and min(starts)<at and len(portal)>=100 and len(ppa)>=100 and len(usage)>=100:
            player_conflicts=0
            for f,cols in ((ppa,('totalPPA.all','totalPPA.total','total_ppa_all')),
                           (usage,('usage.overall','usage_all','overall'))):
                player=pd.DataFrame({'team':_v55_raw__first_col(f,'team').map(_v55_raw__team_key),
                    'name':_v55_raw__first_col(f,'name').map(_v55_raw__person_key),
                    'value':_v55_raw__num(_v55_raw__first_col(f,*cols))})
                player_conflicts+=int(player.dropna(subset=['value']).groupby(['team','name'])['value'].nunique().gt(1).sum())
            report['portal_conflicting_player_keys']=player_conflicts
            report['portal_duplicate_key_policy']='ORIGINAL_LOADER_KEEP_LAST_RESPONSE_ORDER_SHADOW_ONLY'
            resolved=None
            if full_inputs and any(e.get('endpoint')=='/roster' and e.get('status')=='SUCCESS' and e.get('params',{}).get('year')==y-1 for e in complete_sources.values()):
                resolved,report['portal_player_identity_recovery']=_v55_portal_identity_values(portal,ppa,usage,complete_sources,y-1,min(starts))
                report['portal_duplicate_key_policy']='EXACT_ATHLETE_ID_OR_UNAMBIGUOUS_NAME_CONFLICTS_UNKNOWN'
            rebuilt=_v55_raw_build_portal_features(portal,y,ppa,usage,pd.Timestamp(min(starts)))
            if resolved is not None:
                corrected=_v55_raw_build_portal_features(portal,y,ppa,usage,pd.Timestamp(min(starts)),resolved_values=resolved)
                def records(frame):
                    return [{k:(v if k=='Team_Key' else num(v)) for k,v in r.items()} for r in frame.to_dict('records')]
                original_records=records(rebuilt); corrected_records=records(corrected)
                old_by={r['Team_Key']:r for r in original_records}
                differences=[]
                for r in corrected_records:
                    old=old_by.get(r['Team_Key'],{})
                    fields={k:{'original':old.get(k),'corrected':r.get(k)} for k in portal_fields if old.get(k)!=r.get(k)}
                    if fields:differences.append({'team':r['Team_Key'],'fields':fields})
                report['portal_corrected_identity_candidate']={'status':'RESEARCH_ONLY_NOT_APPLIED_TO_FROZEN_RULES',
                    'original_population_sha256':sha(original_records),'corrected_population_sha256':sha(corrected_records),
                    'population_team_count':len(corrected_records),'differences':differences,
                    'corrected_population':corrected_records,'historical_vintage_certified':False}
                report['portal_duplicate_key_policy']='EXACT_IDENTITY_CORRECTED_SHADOW__INCOMPLETE_SUMS_AND_RANKS_HELD'
                report['portal_corrected_identity_candidate']['status']='APPLIED_TO_SHADOW_SCREEN_ONLY'
                rebuilt=corrected
            # Require agreement with populated original fields before using a
            # reconstructed season percentile from a potentially partial archive.
            matches=0; conflicts=0; candidates={}; full_candidates={}; details={}
            for r in rebuilt.to_dict('records'):
                t=_v55_cfbd_school_key(r.get('Team_Key'))
                if t not in teams:continue
                vals={k:num(r.get(k)) for k in portal_fields}; candidates[t]=vals
                full_candidates[t]={k:num(v) for k,v in r.items() if k.startswith('CFBD_Portal_')}
                details[t]={k:num(r.get(k)) for k in ('CFBD_Portal_In_Count','CFBD_Portal_Out_Count',
                    'CFBD_Portal_Prior_Value_Matched_In','CFBD_Portal_Prior_Value_Matched_Out',
                    'CFBD_Portal_In_Prior_TotalPPA','CFBD_Portal_Out_Prior_TotalPPA',
                    'CFBD_Portal_In_Prior_Usage','CFBD_Portal_Out_Prior_Usage')}
                details[t]['fields']={k:('AVAILABLE' if v is not None else 'SOURCE_PLAYER_VALUE_UNMATCHED') for k,v in vals.items()}
                details[t]['reconstructed_values']=vals
                for k,v in vals.items():
                    old=num(static.get((y,t),{}).get(k))
                    if old is not None and v is not None:
                        if math.isclose(old,v,rel_tol=1e-8,abs_tol=1e-8):matches+=1
                        else:conflicts+=1
            report['portal_anchor_matches']=matches;report['portal_anchor_conflicts']=conflicts
            report['portal_population_teams']=len(rebuilt)
            report['portal_population_sha256']=sha([{k:num(v) if k!='Team_Key' else v for k,v in r.items()} for r in rebuilt.to_dict('records')])
            report['portal_team_details']=details
            report['portal_teams_without_preseason_transfer_rows']=sorted(teams-candidates.keys())
            if full_inputs:
                # This is a newly observed full-population calculation, not the
                # original historical vintage. Use every field together in the
                # shadow screen, including explicit nulls; never mix percentile
                # populations. A separate capture guard below holds these rules.
                for t in teams:coherent_portal[y,t]=full_candidates.get(t,{})
                report['portal_complete_response_available_target_values']=sum(v is not None for t in teams for v in candidates.get(t,{}).values())
                report['portal_status']='RECONSTRUCTED_COMPLETE_RESPONSE_SHADOW_ONLY'
                report['portal_population_changed_vs_stored']=bool(conflicts)
                report['portal_historical_vintage_certified']=False
            elif matches>=8 and conflicts==0 and not player_conflicts:
                for t,v in candidates.items():put(y,t,v)
                report['portal_status']='RECONSTRUCTED_ORIGINAL_RECIPE_SHADOW'
            else:report['portal_status']='HOLD_ARCHIVE_POPULATION_NOT_RECONCILED'
        else:report['portal_status']='HOLD_INCOMPLETE_RAW_SEASON_SOURCES'
        report['portal_source_response_states']={ep:_v55_cfbd_full_response(complete_sources,ep,q).get('status','SOURCE_NOT_INGESTED') for ep,q in full_requests}
        prior_classes=_v55_cfbd_source_team_classification(complete_sources,y-1)
        current_classes=_v55_cfbd_source_team_classification(complete_sources,y)
        report['classification_by_team']={t:{'prior_season':prior_classes.get(t,'UNVERIFIED'),
            'current_season':current_classes.get(t,'UNVERIFIED')} for t in sorted(teams)}
        # Prior-season ratings: select only exact team and exact endpoint season.
        for ep,field,raw in [('/ratings/sp','CFBD_PriorYear_SP_Rating','rating'),('/ratings/fpi','CFBD_PriorYear_FPI','fpi'),('/ratings/core','CFBD_PriorYear_CORE_Overall','overall')]:
            by_team=defaultdict(lambda:defaultdict(set))
            for params,payload,seen in allrows[y-1,ep]:
                if params.get('year')!=y-1 or set(params)-{'year','team'}:continue
                t=_v55_cfbd_rating_row_identity(payload,y-1)
                if 'team' in params and _v55_cfbd_school_key(params['team'])!=t:continue
                val=num(payload.get(raw)); week=num(payload.get('throughWeek')) if ep.endswith('/core') else 0
                if t in teams and val is not None and week is not None:by_team[t][week].add(val)
            recovered=0
            for t,ws in by_team.items():
                vals=ws[max(ws)]
                if len(vals)==1:put(y,t,{field:next(iter(vals))});recovered+=1
            report[ep]={'teams_with_unambiguous_value':recovered,'missing_teams':sorted(teams-set(t for t,ws in by_team.items() if len(ws[max(ws)])==1))}
            report[ep]['team_specific_response_details']=[{'requested_team':q.get('team'),
                'status':e.get('status'),'rows':[{'team':p.get('team'),'year':p.get('year'),
                'rating_value':num(p.get(raw)),'identity_matches':_v55_cfbd_rating_row_identity(p,y-1)==_v55_cfbd_school_key(q.get('team')),
                'payload_keys':sorted(p)} for p in e.get('rows',[])]}
                for e in complete_sources.values() if e.get('endpoint')==ep
                and (q:=e.get('params',{})).get('year')==y-1 and q.get('team')]
            report[ep]['source_availability_by_team']={t:_v55_cfbd_rating_source_state(
                complete_sources,y-1,t,ep,raw,prior_classes.get(t)) for t in sorted(teams)}
            for t in teams:
                if t in by_team and len(by_team[t][max(by_team[t])])==1:
                    if report[ep]['source_availability_by_team'][t]!='AVAILABLE':
                        report[ep]['source_availability_by_team'][t]='AVAILABLE_ARCHIVE_REFERENCE'

        # Original Elo recipe: exact game value first, then latest prior-week
        # same-season snapshot (including explicit preseason week zero).
        es=[]
        for params,payload,seen in allrows[y,'/ratings/elo']:
            if params.get('seasonType')!='regular':continue
            w=0 if str(params.get('preseason','')).lower()=='true' else num(params.get('week'))
            if w is None or w<0 or w!=int(w):continue
            if num(payload.get('year',payload.get('season',y)))!=y:continue
            es.append(dict(payload,year=y,snapshot_week=int(w)))
        ed=pd.DataFrame(es); report['elo_snapshot_rows']=len(ed); report['elo_by_game_side']={}
        for gid,f in fixtures.items():
            if num(f.get('Season'))!=y:continue
            _,h,a,kick,_,_=_v55_board_fixture_identity(f)
            cid=_v55_live_id(features.get(gid,{}).get('cfbd_game_id')) or _v55_live_id(f.get('CFBD_Game_ID')) or _v55_live_id(gid)
            if not kick or kick<=at:continue
            exact=defaultdict(set); weeks=set()
            for params,p,seen in allrows[y,'/games']:
                if _v55_live_id(p.get('id'))!=cid or clock(p.get('startDate'))!=kick:continue
                ph,pa=(_v55_cfbd_school_key(p.get(x)) for x in ('homeTeam','awayTeam'))
                if (ph,pa)!=(h,a) and not (p.get('neutralSite') is True and (ph,pa)==(a,h)):continue
                w=num(p.get('week'))
                if w is not None:weeks.add(w)
                for t,k in ((ph,'homePregameElo'),(pa,'awayPregameElo')):
                    v=num(p.get(k))
                    if v is not None:exact[t].add(v)
            if len(weeks)!=1:
                for t in (h,a):report['elo_by_game_side'][gid+'|'+t]='GAME_WEEK_IDENTITY_UNVERIFIED'
                continue
            for t in (h,a):
                vals=exact[t]
                if len(vals)==1:
                    elo[gid,t]=next(iter(vals));report['elo_by_game_side'][gid+'|'+t]='AVAILABLE_EXACT_GAME_ELO';continue
                if len(vals)>1:
                    report['elo_by_game_side'][gid+'|'+t]='SOURCE_CONFLICT';continue
                if ed.empty:
                    report['elo_by_game_side'][gid+'|'+t]='SOURCE_NOT_INGESTED_OR_NO_WEEKLY_RATINGS';continue
                # Match original loader's team normalization, while keeping
                # exact canonical fixture identity for the output key.
                ed2=ed.copy();ed2=ed2.loc[ed2['team'].map(_v55_cfbd_school_key).eq(t)].copy()
                # Use a single exact school key for this isolated team so the
                # original loader normalization cannot re-expand it differently.
                ed2['team']='verifiedteam'
                out=_v55_raw_build_elo_prior(ed2,pd.DataFrame([{'Season':y,'Week':next(iter(weeks)),'Team_Key':'verifiedteam'}]))
                val=num(out.iloc[0].get('CFBD_Elo_Prior')) if len(out) else None
                if val is not None:
                    elo[gid,t]=val;report['elo_by_game_side'][gid+'|'+t]='AVAILABLE_STRICT_PRIOR_WEEK_ELO'
                else:report['elo_by_game_side'][gid+'|'+t]='NO_UNAMBIGUOUS_PRIOR_WEEK_VALUE'
    return stat,elo,{'status':'READ_RAW_CFBD_RESEARCH_ONLY' ,'by_season':reports,'recovered_static_cells':sum(len(v) for v in stat.values()),'elo_sides':len(elo),'counts':dict(counts),'archive_batch_completeness_certified':False,'authority':0,'coherent_portal_overlay':coherent_portal}


def _v55_cfbd_raw_line_observations(index, targets, schedule, seasons, at):
    observations=[]; diagnostics={}
    for y in sorted(seasons):
        params={'year':int(y),'seasonType':'both'}
        entry=_v55_cfbd_full_response(index,'/lines',params)
        count=0; rejected=Counter()
        for row in entry.get('rows',[]) if entry.get('status')=='SUCCESS' else []:
            gid=_v55_live_id(row.get('id') or row.get('gameId'))
            if gid not in targets:continue
            meta=schedule.get((y,gid))
            h,a=(_v55_cfbd_school_key(row.get(k)) for k in ('homeTeam','awayTeam'))
            if not meta or clock(meta[0])!=targets[gid] or (h,a)!=meta[1:3] or targets[gid]>=at:
                rejected['CANONICAL_COMPLETED_GAME_IDENTITY_MISMATCH']+=1;continue
            # /lines may omit date. When provided it must agree with CFBD finals.
            date_value=row.get('startDate') or row.get('startTime')
            if date_value and clock(date_value)!=targets[gid]:
                rejected['LINE_KICKOFF_MISMATCH']+=1;continue
            if num(row.get('season',y))!=y:
                rejected['LINE_SEASON_MISMATCH']+=1;continue
            for line in row.get('lines') or []:
                if not isinstance(line,dict) or not s(line.get('provider')):continue
                observations.append({'season':y,'game_id':gid,'home_team':h,'away_team':a,
                    'provider':line['provider'],'spread_open':line.get('spreadOpen'),
                    'spread_quoted':line.get('spread')})
                count+=1
        diagnostics[str(y)]={'response_status':entry.get('status','SOURCE_NOT_INGESTED'),
            'matched_provider_records':count,'rejected':dict(rejected),
            'response_sha256':entry.get('payload_sha256')}
    return observations,diagnostics


def _v55_prior_cfbd_provider_recovery(bq, targets, seasons, at, teams, complete_sources=None):
    """Reference only: original CFBD /lines, not executable original bet prices."""
    from google.cloud import bigquery
    cfg=bigquery.QueryJobConfig(query_parameters=[bigquery.ArrayQueryParameter('years','INT64',sorted(seasons)),bigquery.ArrayQueryParameter('ids','STRING',list(targets))])
    schedule,_=_v55_power_schedule(bq,seasons,at,include_finals=True)
    # Require BOTH canonical final sides and exact game ID/kickoff; then a full
    # current CFBD /games response can repair a missing archived schedule row.
    conflicting_schedule=set()
    for y in seasons:
        for g in _v55_cfbd_full_rows(complete_sources or {},'/games',{'year':int(y),'seasonType':'both','classification':'fbs'}):
            gid=_v55_live_id(g.get('id')); kick=clock(g.get('startDate'))
            if gid not in targets or not kick or kick!=targets[gid] or kick>=at or g.get('completed') is not True:continue
            h,a=(_v55_cfbd_school_key(g.get(k)) for k in ('homeTeam','awayTeam'))
            hp,ap=num(g.get('homePoints')),num(g.get('awayPoints'))
            if not h or not a or h==a or hp is None or ap is None:continue
            if (kick,gid,hp,ap) not in teams.get((y,h),()) or (kick,gid,ap,hp) not in teams.get((y,a),()):continue
            rec=(kick.isoformat(),h,a)
            old=schedule.get((y,gid))
            if old and (clock(old[0]),old[1],old[2])!=(kick,h,a):
                conflicting_schedule.add((y,gid));schedule.pop((y,gid),None);continue
            if not old and (y,gid) not in conflicting_schedule:schedule[y,gid]=rec
    sql="""SELECT season,game_id,home_team,away_team,provider,spread_open,spread_quoted
    FROM `sharplogger.sharp_data.ncaaf_archive_market_provider_quotes_v1`
    WHERE season IN UNNEST(@years) AND game_id IN UNNEST(@ids) AND source_endpoint='/lines'"""
    seen=defaultdict(lambda:defaultdict(set)); identities={}
    raw_rows,raw_audit=_v55_cfbd_raw_line_observations(complete_sources or {},targets,schedule,seasons,at)
    normalized=[]; normalized_status='READ'
    try:normalized=list(bq.query(sql,job_config=cfg).result())
    except Exception as exc:normalized_status='HOLD_'+type(exc).__name__
    # Keep all versions when they differ; conflict detection below refuses to
    # cherry-pick. No current executable prices are supplied by these records.
    for r in [*normalized,*raw_rows]:
        y=num(r['season']); gid=_v55_live_id(r['game_id']); meta=schedule.get((y,gid))
        if not meta or gid not in targets or clock(meta[0])!=targets[gid]:continue
        h,a=(_v55_cfbd_school_key(r[k]) for k in ('home_team','away_team'))
        if (h,a)!=meta[1:3] or not s(r['provider']):continue
        identities[y,gid]=(h,a)
        for field,key in [('opener','spread_open'),('latest_spread','spread_quoted')]:
            v=num(r[key])
            if v is not None and abs(v)<=100:seen[y,gid,field][s(r['provider']).lower()].add(v)
    result=defaultdict(dict)
    for (y,gid,field),books in seen.items():
        if any(len(v)!=1 for v in books.values()):continue
        vals=[next(iter(v)) for v in books.values()]
        if not vals or max(vals)-min(vals)>7:continue
        h,a=identities[y,gid]
        for t,sign in ((h,1),(a,-1)):
            z=sorted(sign*v for v in vals); out=result[y,gid,t];out['home']=int(t==h)
            # Only invariant references, never choose a convenient provider.
            out['ats_opener_bounds' if field=='opener' else 'latest_spread_bounds']=(z[0],z[-1])
            if z[0]==z[-1]:out[field]=z[0]
    return dict(result),{'status':'READ_CFBD_PROVIDER_REFERENCE_ONLY','sides':len(result),'original_capture_certified':False,'normalized_provider_status':normalized_status,'raw_lines_by_season':raw_audit,'research_only':True}


def _v55_miner_static_prior_inputs(bq_client, fixtures, seasons, at):
    """Recover invariant preseason fields only, with cross-source agreement.

    CFBD archive tables are consulted solely for named season-static priors
    on already elapsed games; never for current Elo, game outcomes, or dynamic
    postgame statistics. No cross-season substitution or missing-as-zero.
    """
    from google.cloud import bigquery
    sources=('ncaaf_cfbd_miner_features_v1','ncaaf_cfbd_miner_features_postgame_v1',
             'ncaaf_cfbd_archive_research_v1')
    teams={team for fixture in fixtures.values() for team in _v55_board_fixture_identity(fixture)[1:3] if team}
    if not teams or not seasons:
        return {}, {'status':'NO_TARGET_TEAMS'}
    aliases={'olemississippi':'olemiss','southernmississippi':'southernmiss',
             'northcarolinastate':'ncstate','texasaandm':'texasam'}
    keys=sorted(teams | {k for k,v in aliases.items() if v in teams})
    config=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter('seasons','INT64',sorted(seasons)),
        bigquery.ArrayQueryParameter('teams','STRING',keys),
        bigquery.ScalarQueryParameter('at','TIMESTAMP',at)])
    candidates=defaultdict(lambda:defaultdict(set)); source_audit={}
    for name in sources:
        table='sharplogger.sharp_data.'+name
        try:
            schema={f.name for f in bq_client.get_table(table).schema}
            fields=sorted(V55_CFBD_STATIC_RECOVERY_FIELDS & schema)
            if not fields or not {'Season','Team_Key','Game_Date'}<=schema:
                source_audit[name]={'status':'FIELDS_UNAVAILABLE'};continue
            cols=','.join('`'+field+'`' for field in fields)
            query=f"""SELECT Season, Team_Key, Game_Date, {cols}
                FROM `{table}` WHERE SAFE_CAST(Season AS INT64) IN UNNEST(@seasons)
                AND SAFE_CAST(Game_Date AS TIMESTAMP) < @at
                AND REGEXP_REPLACE(NORMALIZE_AND_CASEFOLD(CAST(Team_Key AS STRING), NFKD), r'[^a-z0-9]', '') IN UNNEST(@teams)"""
            count=Counter()
            for r in bq_client.query(query,job_config=config).result():
                season=num(r['Season']); team=_v55_cfbd_school_key(r['Team_Key'])
                if season not in seasons or team not in teams or not clock(r['Game_Date']) or clock(r['Game_Date'])>=at:
                    continue
                for field in fields:
                    value=num(r[field])
                    if value is not None:
                        candidates[season,team][field].add(value);count[field]+=1
            source_audit[name]={'status':'READ','observations_by_field':dict(count)}
        except Exception as exc:
            source_audit[name]={'status':'HOLD_SOURCE_READ','error':type(exc).__name__+':'+str(exc)[:180]}
    out={key:{field:next(iter(values)) for field,values in data.items() if len(values)==1}
         for key,data in candidates.items()}
    return out, {'status':'READ' if any(v.get('status')=='READ' for v in source_audit.values()) else 'HOLD_STATIC_SOURCES',
                 'source':'CFBD_SEASON_STATIC_PRIORS_ONLY','sources':source_audit,'shadow_only':True,
                 'historical_feature_vintage_certified':False,
                 'coverage_by_field':dict(Counter(field for data in out.values() for field in data)),
                 'conflict_by_field':dict(Counter(field for data in candidates.values() for field,values in data.items() if len(values)>1)),
                 'missing_by_team':[{'season':int(y),'team':t,'fields':sorted(V55_CFBD_STATIC_RECOVERY_FIELDS-set(out.get((y,t),{})))}
                                    for y in sorted(seasons) for t in sorted(teams)
                                    if V55_CFBD_STATIC_RECOVERY_FIELDS-set(out.get((y,t),{}))]}


def _v55_miner_fill_matchup_fields(row,team,opponent):
    recovered=[]
    for raw in ('CFBD_QB_Game_PPA_SeasonPrior','CFBD_QB_Game_Pass_Success_SeasonPrior'):
        other='CFBD_Opp_'+raw.removeprefix('CFBD_')
        for dst,values in ((raw,(team.get(raw),opponent.get(other))),
                           (other,(opponent.get(raw),team.get(other)))):
            vals=[v for x in values if (v:=num(x)) is not None]
            current=num(row.get(dst))
            if current is not None:vals.append(current)
            if vals and not all(math.isclose(v,vals[0],rel_tol=1e-8,abs_tol=1e-9) for v in vals):
                row.pop(dst,None)  # conflicting team and opponent mirror: no guessed value
            elif vals and current is None:
                row[dst]=vals[0];recovered.append(dst)
    if num(row.get('CFBD_Matchup_PriorYear_CORE_Adv')) is None:
        away_core=num(opponent.get('CFBD_Matchup_PriorYear_CORE_Adv'))
        if away_core is not None:
            row['CFBD_Matchup_PriorYear_CORE_Adv']=-away_core
            recovered.append('CFBD_Matchup_PriorYear_CORE_Adv')
    for field,component in V55_MINER_MATCHUP_COMPONENTS.items():
        if num(row.get(field)) is not None:
            continue
        home,away=num(team.get(component)),num(opponent.get(component))
        mirrored='CFBD_Opp_'+component.removeprefix('CFBD_')
        if home is None:
            home=num(opponent.get(mirrored))
        if away is None:
            away=num(team.get(mirrored))
        if home is not None and away is not None:
            row[field]=home-away
        elif (away_delta:=num(opponent.get(field))) is not None:
            row[field]=-away_delta
        else:
            continue
        recovered.append(field)
    return recovered


def _v55_miner_expert_quote_fields(events,board_rows,at):
    """Map recorded directional expert firings into their frozen side fields."""
    canonical,identity_audit=canonicalize_live_signal_game_ids(events,board_rows)
    values=defaultdict(dict)
    counts=Counter()
    allowed=set(V55_EXPERT_REFERENCE_RULES)|{('PATHI',sid) for sid in V55_PATHI_MOVEMENT_RECIPE_IDS}
    for event in canonical:
        fam,sid=family(event.get('source_family')),s(event.get('system_id'))
        if (fam,sid) not in allowed or market(event.get('market'))!='spreads':
            continue
        side=s(event.get('side')).upper()
        observed=clock(event.get('signal_observed_at_utc'))
        quoted=clock(event.get('quote_observed_at_utc'))
        kickoff=clock(event.get('kickoff_utc'))
        if (side not in ('HOME','AWAY') or not all((observed,quoted,kickoff))
                or max(observed,quoted)>at or at>=kickoff
                or not truth(event.get('direction_verified'))
                or not s(event.get('signal_capture_ref')) or not s(event.get('quote_capture_ref'))):
            continue
        if fam=='PATHI' and num(event.get('trigger_opening_spread')) is None:
            continue
        line,odds=num(event.get('line')),num(event.get('odds'))
        if line is None or odds is None or not s(event.get('book')):
            continue
        key=(s(event['game_id']),s(event['book']).lower(),side,line,odds,quoted,kickoff)
        values[key][sid+('__ROAD_SIDE' if side=='AWAY' else '')]=s(event['signal_capture_ref'])
        counts[fam]+=1
    return values,{'canonical_events_by_family':identity_audit.get('by_family_matched',{}),
                   'mapped_expert_events_by_family':dict(counts),'mapped_spread_contexts':len(values)}


def _v55_pt_iso_date(value):
    day=s(value)
    try:
        parsed=date.fromisoformat(day)
        return parsed if parsed.isoformat()==day else None
    except ValueError:
        return None


def _v55_miner_current_pt_rows(storage_client,bucket,board_rows,at,team_key,parse_csv=None,*,bq_client=None):
    """Join the existing live PT feeds on season, Eastern date and ordered schools."""
    prefix='research/ncaaf/external/prediction_tracker/'
    stored=storage_client.bucket(bucket)
    all_matchups={}
    matchups={}
    for fixture in board_rows:
        gid,_,_,kickoff,_,_=_v55_board_fixture_identity(fixture)
        home,away=(team_key(_v55_live_id(fixture.get(side+'_Team_Norm')) or _v55_live_id(fixture.get(side+'_Team')))
                   for side in ('Home','Away'))
        if not home or not away:
            matchup=s(fixture.get('Matchup') or fixture.get('matchup'))
            if matchup.count('@')==1:
                raw_away,raw_home=(v.strip() for v in matchup.split('@',1))
                ph,pa=team_key(raw_home),team_key(raw_away)
                if (not home or home==ph) and (not away or away==pa):home,away=ph,pa
        season=_v55_live_id(fixture.get('Season'))
        if gid and season and kickoff and home and away and home!=away:
            day=kickoff.astimezone(ZoneInfo('America/New_York')).date().isoformat()
            all_matchups[gid]=(season,day,home,away)
            if at<kickoff:
                matchups[gid]=all_matchups[gid]

    matches={}
    sources={}
    season_pairs=None
    configured=[v.strip() for v in os.getenv('NCAAF_V55_R14_PT_SOURCE_FILES','').split(',') if v.strip()]
    # Additional dated feeds must stay within the original PT source namespace.
    configured=[v for v in configured if re.fullmatch(r'(?:raw/)?[A-Za-z0-9_.-]+\.csv',v) and '..' not in v]
    for file in dict.fromkeys(('current_live.csv','current.csv','raw/ncaapredictions.csv','raw/r10_dated_ncaapredictions.csv',*configured)):
        name=prefix+file
        diag=sources[file]={'status':'NOT_READ'}
        if file.startswith('raw/') and not callable(parse_csv):
            diag['status']='PINNED_PT_PARSER_UNAVAILABLE'
            continue
        slate=None
        slate_evidence=None
        try:
            blob=stored.blob(name)
            blob.reload()
            observed=clock(blob.time_created)
            if not observed or observed>at or not blob.generation:
                diag['status']='NO_PREGAME_GENERATION'
                continue
            ref=f'gs://{bucket}/{name}#{blob.generation}'
            diag.update(source_ref=ref,observed_at_utc=observed.isoformat())
            payload=stored.blob(name,generation=blob.generation).download_as_bytes()
            if file.startswith('raw/'):
                metadata=blob.metadata or {}
                start=_v55_pt_iso_date(metadata.get('pt_slate_start_et'))
                end=_v55_pt_iso_date(metadata.get('pt_slate_end_et'))
                tagged_at=clock(blob.updated)
                diag['slate_status']='NO_VALID_VISIBLE_SLATE_METADATA'
                if (start and end and 0<=(end-start).days<7 and tagged_at
                        and observed<=tagged_at<=at and blob.metageneration):
                    slate=(start.isoformat(),end.isoformat())
                    slate_evidence={'start_et':slate[0],'end_et':slate[1],
                                    'metadata_updated_at_utc':tagged_at.isoformat(),
                                    'object_metageneration':str(blob.metageneration)}
                    diag.update(slate_status='READ',slate=slate_evidence)
                records=[]
                for season in sorted({key[0] for key in matchups.values()}):
                    frame,parsed=parse_csv(payload,int(season),source_context='LIVE_GCS_FIRST')
                    diag['raw_parser_status']=parsed.get('status')
                    records.extend(frame.to_dict('records'))
            else:
                records=list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))
        except Exception as exc:
            diag.update(status='HOLD_PT_SOURCE',error=type(exc).__name__+':'+str(exc)[:240])
            continue

        grouped=defaultdict(list)
        dates=Counter()
        undated_rows=defaultdict(list)
        slate_pair_counts=Counter((sy,h,a) for sy,day,h,a in all_matchups.values()
                                  if slate and slate[0]<=day<=slate[1])
        ordered_pairs=Counter()
        undated=archive_rows=0
        for row in records:
            if not file.startswith('raw/') and file!='current_live.csv' and s(row.get('source_kind')).upper()!='LIVE_CURRENT':
                archive_rows+=1
                continue
            season=_v55_live_id(row.get('season'))
            home,away=(team_key(_v55_live_id(row.get(c))) for c in ('home_key','away_key'))
            if not season or not home or not away or home==away:
                continue
            ordered_pairs[season,home,away]+=1
            day=s(row.get('game_date'))
            if not _v55_pt_iso_date(day):
                undated+=1
                if day.lower() in ('','nan','nat','none','null','<na>'):
                    undated_rows[season,home,away].append(row)
                continue
            dates[day]+=1
            grouped[season,day,home,away].append(row)
        diag.update(status='READ',rows=len(records),non_live_rows_skipped=archive_rows,
                    undated_live_rows=undated,source_dates=dict(sorted(dates.items())[-16:]),
                    matched_games=0,selected_games=0,ambiguous_games=0,slate_matched_games=0,
                    ordered_pair_matches=sum((sy,h,a) in ordered_pairs for sy,_,h,a in matchups.values()),
                    board_date_matches=sum(day in dates for _,day,_,_ in matchups.values()))
        for gid,key in matchups.items():
            rows=grouped.get(key,())
            used_slate=None
            if not rows and slate and slate[0]<=key[1]<=slate[1]:
                pair=(key[0],key[2],key[3])
                rows=undated_rows.get(pair,())
                if rows and (slate_pair_counts[pair]!=1 or ordered_pairs[pair]!=1):
                    diag['ambiguous_games']+=1
                    continue
                if len(rows)==1:
                    used_slate=slate_evidence
                    diag['slate_matched_games']+=1
            # A freshly uploaded original raw forecast may retain obsolete slate tags.
            # Resolve undated rows only with an exact unique ordered pair in the
            # full canonical CFBD season, never by the short board window alone.
            if (not rows and file=='raw/ncaapredictions.csv' and slate and key[1]>slate[1]
                    and observed.astimezone(ZoneInfo('America/New_York')).date().isoformat()>slate[1]
                    and timedelta(0)<=at-observed<=timedelta(days=7)):
                if season_pairs is None:
                    season_pairs=defaultdict(set)
                    try:
                        if bq_client is None:
                            from google.cloud import bigquery
                            bq_client=bigquery.Client(project='sharplogger')
                        for sr in _v55_miner_schedule_classifications(bq_client,{int(k[0]) for k in all_matchups.values()},at):
                            sy=s(sr['season']); h=team_key(sr['home']); a=team_key(sr['away']); k=clock(sr['kickoff'])
                            if h and a and k and s(sr['game_id']):
                                season_pairs[sy,h,a].add((s(sr['game_id']),k.astimezone(ZoneInfo('America/New_York')).date().isoformat()))
                    except Exception as exc:
                        season_pairs={};diag['canonical_schedule_hold']=type(exc).__name__+':'+str(exc)[:180]
                pair=(key[0],key[2],key[3]); canonical=season_pairs.get(pair,set())
                candidates=undated_rows.get(pair,())
                if len(canonical)==1 and next(iter(canonical))[1]==key[1] and len(candidates)==1 and ordered_pairs[pair]==1:
                    rows=candidates
                    used_slate={'method':'FRESH_RAW_EXACT_UNIQUE_FULL_SEASON_CFBD_PAIR','canonical_game_id':next(iter(canonical))[0],
                                'canonical_date_et':key[1],'obsolete_slate':slate_evidence,'source_generation_created_at':observed.isoformat(),
                                'research_only':True}
                    diag['canonical_unique_pair_recovered']=diag.get('canonical_unique_pair_recovered',0)+1
                elif candidates:diag['canonical_pair_not_unique_or_date_mismatch']=diag.get('canonical_pair_not_unique_or_date_mismatch',0)+1
            if len(rows)>1:
                diag['ambiguous_games']+=1
            if len(rows)!=1:
                continue
            diag['matched_games']+=1
            # Keep each forecast row intact. Prefer newer visible generations,
            # retaining the dedicated live feed on a timestamp tie.
            if gid not in matches or observed>matches[gid][2]:
                matches[gid]=(rows[0],ref,observed,file,used_slate)
    for _,_,_,file,_ in matches.values():
        sources[file]['selected_games']+=1
    status='READ' if any(d['status']=='READ' for d in sources.values()) else 'HOLD_PT_LIVE_FORECAST_SOURCE'
    return {gid:(row,ref,slate) for gid,(row,ref,_,_,slate) in matches.items()},{
        'status':status,'matched_games':len(matches),'eligible_board_games':len(matchups),'sources':sources}


# R18: independent research origination from immutable, dated PT forecasts.
V55_R18_PT_PRODUCER = 'V55_R18_CURRENT_FIVE_PT_FORECAST'
V55_R18_MARKET_PRODUCER = 'V55_R18_MARKET_RICH_REFERENCE_CLASSIFIER'


def _v55_r18_reference_event(q, *, family_name, system, producer, definition, source_ref, observed, payload):
    """Capture an actually evaluated direction; never confer historical qualification."""
    quoted=clock(q.get('quote_observed_at_utc')); kick=clock(q.get('kickoff_utc'))
    if not quoted or not kick or not quoted<=observed<kick or observed-quoted>V55_EXECUTION_QUOTE_MAX_AGE:
        return None
    if not source_ref or profit(q.get('odds')) is None:return None
    e={k:q.get(k) for k in ('game_id','market','side','book','line','odds','quote_observed_at_utc','kickoff_utc')}
    e.update(source_family=family_name,system_id=system,producer=producer,
        evidence_family_key=family_name,independence_group=family_name,
        frozen_definition_sha256=definition,source_capture_ref=source_ref,
        signal_observed_at_utc=observed.isoformat(),direction_verified=True,
        original_event_created_prospectively=True,prospective_evaluation_after_quote=True,
        research_reference_quote=True,qualification_level='HISTORICAL_SCREEN_ONLY',
        r18_unqualified_reference=True,research_only=True,bet_authority=0,
        quote_capture_ref=q.get('quote_capture_ref') or 'bq://sharplogger.sharp_data.moves_with_features_merged#'+sha(_v55_r4_quote_key(q)))
    e.update(payload)
    e['capture_id']=sha((definition,source_ref,_v55_r4_quote_key(q),e['signal_observed_at_utc'],payload))
    return e


def _v55_r18_pt_events(matches, quotes, components, *, at):
    """Only the current five-source equal-weight contract; no imputed forecast."""
    approved,holds=v55_validate_shadow_quote_pairs(quotes); events=[]; diagnostics=Counter(holds)
    for q in approved:
        gid=s(q.get('game_id')); mk=market(q.get('market')); side=s(q.get('side')).upper()
        if mk not in ('spreads','h2h') or gid not in matches:continue
        row,ref,slate=matches[gid]
        if row.get('pt_header_contract')!='CURRENT_FIVE_VERIFIED':
            diagnostics['CURRENT_FIVE_CONTRACT_NOT_VERIFIED']+=1;continue
        vals={k:num(row.get(v)) for k,v in components.items()}
        available={k:v for k,v in vals.items() if v is not None}
        count=len(available)
        if len(vals)!=5 or count<3 or num(row.get('meta_system_count'))!=count:
            diagnostics['INSUFFICIENT_VERIFIED_COMPONENTS']+=1;continue
        forecast=sum(available.values())/count
        published=num(row.get('meta_margin_home') if count==5 else row.get('pt_stable5_shadow_margin_home'))
        if count<5 and num(row.get('pt_stable5_shadow_source_count'))!=count:
            diagnostics['PARTIAL_COMPONENT_COUNT_MISMATCH']+=1;continue
        if published is None or abs(forecast-published)>1e-5:
            diagnostics['META_RECIPE_MISMATCH']+=1;continue
        line=num(q.get('line')) if mk=='spreads' else 0.
        if line is None:continue
        edge=(forecast if side=='HOME' else -forecast)+line
        if edge<=1e-7:continue
        system='PT_CURRENT_FIVE_EQUAL_WEIGHT_DIRECTION_V1' if count==5 else 'PT_STABLE5_MIN3_AVAILABLE_SHADOW_DIRECTION_V1'
        definition=sha((V55_R18_PT_PRODUCER,system,sorted(components.items()),mk,'CURRENT_QUOTE_POINT_DIRECTION'))
        event=_v55_r18_reference_event(q,family_name='PREDICTION_TRACKER',system=system,
            producer=V55_R18_PT_PRODUCER,definition=definition,source_ref=ref,observed=at,
            payload={'forecast_home_margin':forecast,'forecast_components':vals,'available_component_count':count,'forecast_point_edge':edge,
                     'pt_slate_evidence':slate,'pt_forecast_row_sha256':sha((sorted(vals.items()),published,row.get('game_date')))})
        if event:events.append(event)
        else:diagnostics['QUOTE_CHRONOLOGY_HOLD']+=1
    return events,dict(diagnostics)


def _v55_r18_pt_producer(board_rows,quotes,storage_client,bucket,*,at):
    from ncaaf_v55_research import _pt_team_key,_pt_parse_csv,PT_STABLE_FIVE_SHADOW_SOURCES
    matches,audit=_v55_miner_current_pt_rows(storage_client,bucket,board_rows,at,_pt_team_key,_pt_parse_csv)
    evaluated=datetime.now(timezone.utc)
    fixtures={_v55_board_fixture_identity(r)[0]:_v55_board_fixture_identity(r)[3] for r in board_rows}
    exact=[q for q in quotes if fixtures.get(s(q.get('game_id')))==clock(q.get('kickoff_utc'))]
    events,holds=_v55_r18_pt_events(matches,exact,PT_STABLE_FIVE_SHADOW_SOURCES,at=evaluated)
    captured,receipt=persist_v55_prospective_events(events,storage_client,bucket,now=evaluated)
    audit.update(status='PASS_PT_REFERENCE_CAPTURE' if captured else 'NO_CURRENT_PT_DIRECTIONAL_CAPTURE',
                 accepted_events=len(captured),capture_audit=receipt,directional_holds=holds,bet_authority=0)
    return captured,audit


def _v55_miner_schedule_classifications(bq_client,seasons,at):
    """Read only identity and classification from pregame CFBD schedule payloads."""
    from google.cloud import bigquery

    config=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter('seasons','INT64',sorted(seasons)),
        bigquery.ScalarQueryParameter('cutoff','TIMESTAMP',at),
    ])
    return bq_client.query('''
        SELECT Season AS season, JSON_VALUE(Payload_JSON,'$.id') AS game_id,
               SAFE_CAST(JSON_VALUE(Payload_JSON,'$.startDate') AS TIMESTAMP) AS kickoff,
               JSON_VALUE(Payload_JSON,'$.homeTeam') AS home,
               JSON_VALUE(Payload_JSON,'$.awayTeam') AS away,
               JSON_VALUE(Payload_JSON,'$.awayClassification') AS away_classification,
               SAFE_CAST(JSON_VALUE(Payload_JSON,'$.neutralSite') AS BOOL) AS neutral_site,
               LOWER(JSON_VALUE(Payload_JSON,'$.seasonType')) AS season_type,
               SAFE_CAST(JSON_VALUE(Payload_JSON,'$.conferenceGame') AS BOOL) AS conference_game,
               Retrieved_At AS observed
        FROM `sharplogger.sharp_data.ncaaf_cfbd_api_archive`
        WHERE Season IN UNNEST(@seasons) AND Endpoint = '/games' AND Retrieved_At <= @cutoff
    ''',job_config=config).result()


def _v55_miner_schedule_context(rows,fixtures,features,at):
    by_match=defaultdict(lambda:defaultdict(set))
    for row in rows:
        game_id=_v55_live_id(row['game_id'])
        kickoff,observed=clock(row['kickoff']),clock(row['observed'])
        home,away=(_v55_cfbd_school_key(row[name]) for name in ('home','away'))
        if not (game_id and home and away and home!=away and kickoff and observed and observed<=at):
            continue
        context=by_match[row['season'],game_id,kickoff,home,away]
        cls=s(row['away_classification']).upper()
        if cls in ('FBS','FCS','II','II/III','III'):
            context['Opponent_Subdivision'].add(cls)
        if isinstance(row['neutral_site'],bool):
            context['Neutral_Site'].add(int(row['neutral_site']))
        if isinstance(row['conference_game'],bool):
            context['Is_Conference_Game'].add(int(row['conference_game']))
        if row['season_type'] in ('regular','postseason'):
            context['Is_Regular_Season'].add(int(row['season_type']=='regular'))
    found={}
    for gid,fixture in fixtures.items():
        _,home,away,kickoff,_,_=_v55_board_fixture_identity(fixture)
        source=features.get(gid,{})
        canonical_id=_v55_live_id(source.get('cfbd_game_id') or fixture.get('CFBD_Game_ID'))
        if not kickoff or not at<kickoff or not canonical_id:
            continue
        original=clock(source.get('cfbd_game_date_utc'))
        choices=defaultdict(set)
        for start in {kickoff,original}-{None}:
            for name,values in by_match.get((num(fixture.get('Season')),canonical_id,start,home,away),{}).items():
                choices[name].update(values)
        if choices:
            found[gid]={field:next(iter(values)) for field,values in choices.items() if len(values)==1}
    return found


def _v55_miner_fill_conference_atoms(atoms,rule_atoms):
    """The frozen evaluator emits only the categories present in a one-row frame."""
    for prefix in ('CONF_','CONFPAIR_'):
        if any(name.startswith(prefix) and value for name,value in atoms.items()):
            for name in rule_atoms:
                if name.startswith(prefix):
                    atoms.setdefault(name,False)


def _v55_pt_current_dispersion(row,sources):
    from statistics import pstdev

    values=[value for field in sources.values() if (value:=num(row.get(field))) is not None]
    return len(values),pstdev(values) if len(values)>=3 else None


def _v55_pt_portal_history(bq,games,team_map):
    """Read the pregame portal field already used by the frozen rule."""
    field='CFBD_Portal_Net_PriorPPA_Pct'
    values=defaultdict(set)
    coverage={}
    for name in ('ncaaf_cfbd_miner_features_postgame_v1','ncaaf_cfbd_archive_research_v1'):
        table=f'sharplogger.sharp_data.{name}'
        try:
            columns={f.name for f in bq.get_table(table).schema}
            if not {'Game_ID','Game_Date','Team_Key',field}<=columns:
                coverage[name]='FIELD_UNAVAILABLE'
                continue
            year='SAFE_CAST(Season AS INT64)' if 'Season' in columns else 'EXTRACT(YEAR FROM Game_Date)'
            rows=bq.query(f'SELECT {year} AS year, Game_ID, Game_Date, Team_Key, {field} '
                          f'FROM `{table}` WHERE {year} BETWEEN 2013 AND 2025').result()
            for row in rows:
                game=(row['year'],_v55_live_id(row['Game_ID']))
                fixture=games.get(game)
                value=num(row[field])
                if (not fixture or fixture.get('role_verification_status')!='HOME_AWAY_VERIFIED'
                        or value is None or not 0<=value<=1
                        or s(row['Game_Date'])[:10]!=s(fixture.get('game_date'))[:10]):
                    continue
                key=_v55_cfbd_school_key(row['Team_Key'])
                roles=[s(side.get('is_home_verified')) for name,side in team_map[game].items()
                       if key and key in {_v55_cfbd_school_key(name),
                                          _v55_cfbd_school_key(side.get('source_team_label'))}]
                if roles==['1']:
                    values[game].add(value)
            coverage[name]='READ'
        except Exception as exc:
            coverage[name]=type(exc).__name__+':'+str(exc)[:180]
    return {game:next(iter(v)) for game,v in values.items() if len(v)==1},coverage


def _v55_pt_dispersion_research(gcs,bq,bucket,sources,team_key,parse_csv):
    """Research-only current-five PT dispersion, joining undated season archives.

    PT archive CSVs have no game date; never join on their missing date.
    Use season + *ordered*, exact normalized aliases and require a single
    canonical fixture. Do not infer identity from scores, prices, week offsets,
    fuzzy similarity, or a broad team-name prefix. Repeated/ambiguous games HOLD.
    """
    import ncaaf_v55_research as research

    root=f'gs://{bucket}/research/ncaaf/v55/canonical_stage1/v5_2/'
    _,games,_,team_map,_=research._checked_canonical(*(research._obj_bytes(root+name,gcs) for name in (
        'historical_cfbd_game_manifest_v5.csv','historical_cfbd_game_sides_v5.csv',
        'stage1_canonical_ledger_v5_audit.json')))
    # Portal prior values are not proven historical pregame captures merely
    # because the column ends in _Prior. Never grade the portal combination
    # against potentially backfilled postgame-named snapshots.
    portal_sources={'status':'HOLD_HISTORICAL_PREGAME_VINTAGE_NOT_CERTIFIED',
                    'portal_combo_graded':False,
                    'reason':'NO_ORIGINAL_PREKICK_FEATURE_CAPTURE_FOR_HISTORICAL_PORTAL_PPA'}
    identities=defaultdict(set)
    grade_inputs={}
    for game,fixture in games.items():
        year,_=game
        day=s(fixture.get('game_date'))[:10]
        if not 2022<=year<=2025 or not _v55_pt_iso_date(day) or fixture.get('role_verification_status')!='HOME_AWAY_VERIFIED':
            continue
        sides={s(side.get('is_home_verified')):(key,side) for key,side in team_map[game].items()}
        if sides.keys()!={'0','1'}:
            continue
        (hk,home),(ak,away)=sides['1'],sides['0']
        # The existing PT parser and frozen canonical source both provide
        # school aliases. Normalize each explicitly supplied name, not a
        # guess at mascot/school substrings.
        homes={team_key(v) for v in (hk,s(home.get('source_team_label'))) if s(v)}-{''}
        aways={team_key(v) for v in (ak,s(away.get('source_team_label'))) if s(v)}-{''}
        for h in homes:
            for a in aways:
                if h!=a:
                    identities[year,h,a].add(game)
        line,mirror=num(home.get('retrospective_open_spread')),num(away.get('retrospective_open_spread'))
        hp,ap=num(home.get('team_score')),num(away.get('team_score'))
        if (line is not None and abs(line)<=100 and (mirror is None or abs(line+mirror)<1e-7)
                and hp is not None and ap is not None and hp>=0 and ap>=0
                and hp==int(hp) and ap==int(ap)
                and hp==num(away.get('opponent_score')) and ap==num(home.get('opponent_score'))):
            grade_inputs[game]=(line,hp,ap)

    archives={}
    groups=defaultdict(lambda:defaultdict(Counter))
    for year in range(2013,2026):
        path=f'research/ncaaf/external/prediction_tracker/raw/ncaa{year}.csv'
        blob=gcs.bucket(bucket).blob(path)
        counts=Counter()
        try:
            blob.reload()
            payload=gcs.bucket(bucket).blob(path,generation=blob.generation).download_as_bytes()
            frame,parsed=parse_csv(payload,year,source_context='V55_DISPERSION_ARCHIVE',log_func=lambda *_:None)
        except Exception as exc:
            archives[year]={'status':type(exc).__name__,'detail':str(exc)[:180]}
            continue
        matches=defaultdict(list)
        example_holds=[]
        for row in frame.to_dict('records'):
            home,away=team_key(s(row.get('home_key'))),team_key(s(row.get('away_key')))
            candidates=identities.get((year,home,away),()) if home and away and home!=away else ()
            if len(candidates)!=1:
                reason='ambiguous_identity' if candidates else 'unmatched_identity'
                counts[reason]+=1
                if len(example_holds)<10:
                    example_holds.append({'home':s(row.get('home_raw') or row.get('home_key')),
                                          'away':s(row.get('away_raw') or row.get('away_key')),
                                          'reason':reason,'candidate_count':len(candidates)})
                continue
            matches[next(iter(candidates))].append(row)
        for game,rows in matches.items():
            if len(rows)!=1:
                counts['duplicate_forecast_games']+=len(rows)
                continue
            counts['unique_matches']+=1
            n,dispersion=_v55_pt_current_dispersion(rows[0],sources)
            counts[f'matched_with_{n}_forecasters']+=1
            if dispersion is None or game not in grade_inputs:
                counts['ungraded']+=1
                continue
            line,hp,ap=grade_inputs[game]
            outcome={'WIN':'wins','LOSS':'losses','PUSH':'pushes'}[research.grade('spreads','HOME',line,hp,ap)]
            for size in (str(n),'3plus'):
                key='le3' if dispersion<=3 else 'gt3'
                groups[f'standalone_{size}_{key}'][year][outcome]+=1
            counts['graded']+=1
        archives[year]={'status':parsed.get('status'),'source_ref':f'gs://{bucket}/{path}#{blob.generation}',
                        'sha256':hashlib.sha256(payload).hexdigest(),'rows':len(frame),
                        'identity_join':'UNIQUE_SEASON_ORDERED_TEAM_ALIAS_NO_DATE_OR_WEEK',
                        'identity_holds_examples':example_holds,**counts}

    results={}
    for key,years in sorted(groups.items()):
        grades={year:{k:cnt[k] for k in ('wins','losses','pushes')} for year,cnt in years.items()}
        wins=sum(r['wins'] for r in grades.values())
        losses=sum(r['losses'] for r in grades.values())
        results[key]={'by_season':grades,'cover_rate':wins/(wins+losses) if wins+losses else None,
                      'screen':v55_full_history_statistical_screen(grades)}
    return {'status':'GRADED_RECONSTRUCTED_HISTORY' if results else 'NO_GRADEABLE_ARCHIVE_ROWS',
            'rule_candidates':['PT_CURRENT5_DISPERSION_LE3_HOME','PT_CURRENT5_DISPERSION_LE3_PORTAL_TOP25_HOME'],
            'forecasters':dict(sources),'historical_archives':archives,'portal_sources':portal_sources,
            'grade_basis':'CANONICAL_RETROSPECTIVE_HOME_OPENER',
            'identity_join':'UNIQUE_SEASON_ORDERED_TEAM_ALIAS_NO_DATE_OR_WEEK',
            'portal_combo_status':'HOLD_HISTORICAL_PREGAME_VINTAGE_NOT_CERTIFIED',
            'original_pregame_forecast_capture_certified':False,
            'independent_out_of_sample':False,'bet_authority':0,'results':results}


def _v55_miner_pt_fields(pt,opening,weights):
    """Preserve frozen PT component definitions, independent of opener availability.

    Recorded opener is needed ONLY to translate a forecast home margin into
    a relative-to-opening-line edge. Component dispersion and forecast count
    are independent of any market quote, and may be populated by themselves.
    """
    from statistics import pstdev
    import re

    out={}
    opener=num(opening)
    if opener is not None:
        for name,raw in pt.items():
            if not name.startswith('ptidx__') or (value:=num(raw)) is None:
                continue
            code=re.sub(r'[^A-Z0-9]+','_',name.removeprefix('ptidx__').upper())
            if code:
                out[f'_V218_PTIDX_{code}_EDGE_POINTS']=value+opener
    components={name:value for name in weights if (value:=num(pt.get(name))) is not None}
    if opener is not None:
        for name,value in components.items():
            out[f'_V212_PT_{name}_EDGE_POINTS']=value+opener
    if len(components)==5:
        out['_V210_PT_META_SYSTEM_COUNT']=5
        out['_V212_PT_COMPONENT_STD']=pstdev(components.values())
        if opener is not None and (meta:=num(pt.get('meta_margin_home'))) is not None:
            out['_V210_PT_META_EDGE_POINTS']=meta+opener
    return out


def _v55_miner_pathi_inputs(row, generator):
    import pandas as pd

    current=num(row.get('Current_Spread'))
    opening=num(row.get('Opening_Spread'))
    if current is None:
        return {}
    base={'Sport':'NCAAF','Market':'spreads',
          'Current_Total':row.get('Current_Total'),'Opening_Total':row.get('Opening_Total')}
    rows=generator(pd.DataFrame([{**base,'Value':current,'Opening_Spread':opening},
                                {**base,'Value':-current,'Opening_Spread':None if opening is None else -opening}]))
    result={}
    for index,side in enumerate(rows.to_dict('records')):
        road=index==1
        if road and num(row.get('Neutral_Site'))!=0:
            continue
        suffix='__ROAD_SIDE' if road else ''
        for name,value in side.items():
            if not name.startswith(('Pathi_FB_Dog_','Pathi_FB_Favorite_','Pathi_FB_Crossed_Key_','Pathi_FB_Moved_')):
                continue
            if name.endswith('_DataReady') or num(value) not in (0,1):
                continue
            if ('Moved_' in name or 'Crossed_Key_' in name) and opening is None:
                continue
            if name=='Pathi_FB_Dog_TotalSpread_Gap_LE10' and num(side.get(name+'_DataReady'))!=1:
                if (-current if road else current)<=0:result[name+suffix]=0
                continue
            result[name+suffix]=int(value)
        # The original threshold formulas are unavailable. On a line that
        # stays positive, a move to the opposite side of a key is impossible
        # if either endpoint contradicts its direction. Leave touches and
        # possible crossings to an exact frozen implementation.
        side_open=(-opening if road else opening) if opening is not None else None
        side_current=-current if road else current
        if side_open is not None:
            stayed_favorite=side_open<0 and side_current<0
            stayed_dog=side_open>0 and side_current>0
            for key in (3,7,10):
                if stayed_favorite or stayed_dog and (side_open<key or side_current>key):
                    result.setdefault(f'Pathi_FB_Dog_Moved_Below_Key_{key}'+suffix,0)
                if stayed_favorite or stayed_dog and (side_open>key or side_current<key):
                    result.setdefault(f'Pathi_FB_Dog_Moved_Above_Key_{key}'+suffix,0)
        rate=num(row.get(('Opp_' if road else '')+'Pathi_FB_Dog_Rate_Last10_Prior'))
        line=-current if road else current
        if rate is not None:
            result['Pathi_FB_Usually_Dog_Now_Favorite'+suffix]=int(rate>=.70 and line<0)
            result['Pathi_FB_Usually_Favorite_Now_Dog'+suffix]=int(rate<=.30 and line>0)
    return result


def _v55_miner_bigal_inputs(row):
    """Apply the frozen home-side gates when their input state is known."""
    result={}
    games=num(row.get('Team_Game_Number_Prior'))
    home=num(row.get('Is_Home'))
    points=num(row.get('Prev_Points_For'))
    margin=num(row.get('Pregame_Prev_SU_Margin'))
    conference=num(row.get('Is_Conference_Game'))
    recent_revenge=num(row.get('Opp_Revenge_Flag_CurrentOrPriorSeason'))
    checks=((games,1),(home,1),(conference,0),(recent_revenge,0))
    if (any(value is not None and value!=required for value,required in checks)
            or (points is not None and points<=42) or (margin is not None and margin<=0)):
        result['BigAl_CF1_Week2Home42Win']=0
    elif all(value is not None for value,_ in checks) and points is not None and margin is not None:
        result['BigAl_CF1_Week2Home42Win']=1

    regular=num(row.get('Is_Regular_Season'))
    current=num(row.get('Current_Spread'))
    revenge=num(row.get('Revenge_Flag'))
    cf2=((regular,lambda n:n==1),(games,lambda n:n>=8),
         (revenge,lambda n:n==1),(points,lambda n:n>50),(current,lambda n:n>0))
    if any(value is not None and not passes(value) for value,passes in cf2):
        result['BigAl_CF2_LateSeasonRevengeDog']=0
    elif all(value is not None for value,_ in cf2):
        result['BigAl_CF2_LateSeasonRevengeDog']=1

    # CF3 needs the recorded prior spread used for the expert rule.
    # A prior win already proves that there was no upset loss.
    opp_margin=num(row.get('Opp_Pregame_Prev_SU_Margin'))
    opp_line=num(row.get('Opp_Prev_Spread_Value'))
    opp_band=int(opp_line<=-19) if opp_line is not None else num(row.get('Opp_Verified_Prev_Spread_LE_NEG19'))
    if regular==0 or (opp_margin is not None and opp_margin>=0) or opp_band==0:
        result['BigAl_CF3_Fade19PlusFavoriteUpsetLoss']=0
    elif regular==1 and opp_margin is not None and opp_band in (0,1):
        result['BigAl_CF3_Fade19PlusFavoriteUpsetLoss']=int(opp_margin<0 and opp_band==1)
    return result


def _v55_miner_missing_input_reason(atom,row,pathi_ready,bigal_ready):
    """Describe what a remaining missing atom still depends on."""
    if atom=='META_PT_LOW_DISPERSION_LE3':
        return 'FROZEN_FIVE_FORECASTS_INCOMPLETE'
    if atom.startswith(('META_PT_','PTIDX_','PT_')):
        return ('RECORDED_CURRENT_MATCHUP_SPREAD_OPENER_REQUIRED' if num(row.get('Opening_Spread')) is None
                else 'MATCHED_PT_FORECAST_OR_COMPONENT_UNAVAILABLE')
    if atom.startswith(('CORE_OOF_','SPEC_')):
        return 'MATCHING_FROZEN_MODEL_OUTPUT_UNAVAILABLE'
    if 'TRAVEL' in atom or 'CROSSES_' in atom:
        return 'MATCHED_TRAVEL_REFERENCE_FIELD_UNAVAILABLE'
    if 'RETURNING' in atom:
        return 'SAME_SEASON_RETURNING_PRODUCTION_UNAVAILABLE'
    if atom.startswith('CFBD_QB_'):
        return 'POINT_IN_TIME_QB_PRIOR_OR_GAME_COUNT_UNAVAILABLE'
    if atom.startswith('EXPERT_PATHI_') or atom in ('ROLE_FLIP_DOG_TO_FAV_HISTORY','ROLE_FLIP_FAV_TO_DOG_HISTORY'):
        if not pathi_ready:
            return 'PATHI_FEATURE_BUILDER_UNAVAILABLE'
        if atom.endswith('_ROAD_SIDE') and num(row.get('Neutral_Site'))!=0:
            return 'TRUE_ROAD_SITE_NOT_VERIFIED'
        if 'CROSSED_KEY' in atom and num(row.get('Opening_Spread')) is None:
            return 'SAME_BOOK_RECORDED_OPENER_UNAVAILABLE'
        if 'USUALLY_' in atom or atom.endswith('_HISTORY'):
            return 'NO_USABLE_PRIOR_MONEYLINE_ROLE_OR_CURRENT_SPREAD'
        return 'PATHI_RULE_INPUT_OR_COMPLETE_FAMILY_EVIDENCE_UNAVAILABLE'
    if atom.startswith('EXPERT_BIGAL_'):
        return ('BIG_AL_FAMILY_EVALUATION_INCOMPLETE' if bigal_ready
                else 'BIG_AL_SITE_SCORE_OR_MATCHUP_CONTEXT_INCOMPLETE')
    if atom=='PRIOR_FAVORITE' or atom.startswith(('ATS_WIN_STREAK','ROLE_FLIP_','OPP_BOUNCEBACK_','BOUNCEBACK_')):
        return 'PRIOR_MARKET_OR_CURRENT_SITE_AND_OPENER_CONTEXT_INCOMPLETE'
    if atom=='VS_FCS':
        return 'VERIFIED_OPPONENT_CLASSIFICATION_UNAVAILABLE'
    if atom.startswith(('CFBD_ELO_','CFBD_PRIORYEAR_')):
        return 'CFBD_RATING_PRIOR_OR_VERIFIED_MATCHUP_DELTA_UNAVAILABLE'
    if atom.startswith('CFBD_PORTAL_'):
        return 'CFBD_TRANSFER_PORTAL_PRIOR_INPUT_UNAVAILABLE'
    if atom.startswith(('IMPLIED_','SPREAD_TOTAL_RATIO_','BIG_FAVORITE_LOW_','BIG_DOG_LOW_IMPLIED_SCORE')):
        return 'VERIFIED_PAIRED_OPENING_SPREAD_AND_TOTAL_UNAVAILABLE'
    if 'TOTAL' in atom:
        return 'VERIFIED_MARKET_LINE_INPUT_UNAVAILABLE'
    return 'FROZEN_PROVIDER_INPUT_UNAVAILABLE'


def _v55_miner_pathi_catalog(evaluate_atoms):
    """Read the exact expert catalog from the already pinned atom provider."""
    import ast
    import inspect
    import textwrap

    try:
        source=ast.parse(textwrap.dedent(inspect.getsource(evaluate_atoms)))
        declarations=[node.value for node in ast.walk(source) if isinstance(node,ast.Assign)
                      and any(isinstance(t,ast.Name) and t.id=='pathi_cols' for t in node.targets)]
        if len(declarations)==1:
            fields=ast.literal_eval(declarations[0])
            if isinstance(fields,(list,tuple)) and fields and all(
                    isinstance(field,str) and field.startswith('Pathi_FB_') for field in fields):
                return tuple(dict.fromkeys(fields))
    except (OSError,TypeError,ValueError,SyntaxError):
        pass
    return ()


def _v55_miner_pathi_maximum(row,catalog):
    # Without known neutral-site status, road-side components remain possible.
    keys=list(catalog)
    if num(row.get('Neutral_Site'))!=1:
        keys.extend(field+'__ROAD_SIDE' for field in catalog)
    return sum(num(row.get(field))!=0 for field in keys)


def _v55_miner_provably_false_role_atoms(row,opening,requested):
    """Short-circuit the frozen conjunctions only on observed disqualifiers."""
    favorite=num(row.get('Prev_Is_ML_Favorite'))
    dog=num(row.get('Prev_Is_ML_Dog'))
    false_atoms=set()
    if favorite==0 or opening is not None and opening<=0:
        false_atoms.add('ROLE_FLIP_FAVORITE_TO_DOG')
    if dog==0 or opening is not None and opening>=0:
        false_atoms.add('ROLE_FLIP_DOG_TO_FAVORITE')
    opp_margin=next((value for key in ('Context_Opp_Prev_SU_Margin','Opp_Pregame_Prev_SU_Margin',
                                      'Opp_Prev_SU_Margin') if (value:=num(row.get(key))) is not None),None)
    team_margin=next((value for key in ('Pregame_Prev_SU_Margin','Prev_SU_Margin',
                                       'Context_Prev_SU_Margin') if (value:=num(row.get(key))) is not None),None)
    team_pct=num(row.get('Team_WinPct_Prior'))
    opp_pct=num(row.get('Opp_WinPct_Prior'))
    for prefix,wrong_line,margin,win_pct,other_pct,spread in (
        ('OPP_',opening is not None and opening>=0,opp_margin,opp_pct,team_pct,
         None if opening is None else -opening),
        ('',opening is not None and opening<=0,team_margin,team_pct,opp_pct,opening),
    ):
        wrong_site=num(row.get('Is_Home'))==(0 if prefix else 1)
        base_false=(wrong_line or wrong_site or num(row.get(prefix.title()+'Prev_Is_Home'))==0
                    or num(row.get(prefix.title()+'Prev_Is_ML_Favorite'))==0
                    or margin is not None and margin>=0)
        if base_false:
            false_atoms.add(prefix+'BOUNCEBACK_HOME_FAV_UPSET_TO_ROAD_DOG')
        winning_false=base_false or win_pct is not None and win_pct<.500
        if winning_false:
            false_atoms.add(prefix+'BOUNCEBACK_WINNING_TEAM')
        if winning_false or other_pct is not None and other_pct<.500:
            false_atoms.add(prefix+'BOUNCEBACK_BOTH_WINNING_TEAMS')
        if winning_false or spread is not None and not 5<=spread<=7.5:
            false_atoms.add(prefix+'BOUNCEBACK_WINNING_TEAM_DOG_5_TO_7P5')
    return false_atoms & requested


def _v55_miner_verified_neutral_road_false(row, requested):
    """A verified neutral venue cannot satisfy a *true road* Pathi atom.

    This is a logical disqualifier for the frozen ROAD_SIDE requirement,
    not a claim that unavailable Pathi inputs or opener-based conditions
    are known. Unknown site classifications must remain MISSING.
    """
    if num(row.get('Neutral_Site')) != 1:
        return {}
    return {name: False for name in requested
            if name.startswith('EXPERT_PATHI_') and name.endswith('_ROAD_SIDE')}


def _v55_miner_alternate_opening_totals(books,openers):
    """Index mutually verified same-book opening totals for standalone bands."""
    totals=defaultdict(list)
    for (gid,mkt,book),sides in books.items():
        if mkt!='totals' or not {'OVER','UNDER'}<=sides.keys():
            continue
        over,under=(sides[side] for side in ('OVER','UNDER'))
        kick=clock(over['kickoff_utc'])
        over_at=clock(over['quote_observed_at_utc'])
        under_at=clock(under['quote_observed_at_utc'])
        if not kick or not over_at or not under_at or kick!=clock(under['kickoff_utc']):
            continue
        over_open=num(openers.get((gid,mkt,book,over['line'],over['odds'],over_at,kick)))
        under_open=num(openers.get((gid,mkt,book,under['line'],under['odds'],under_at,kick,'UNDER')))
        if over_open is not None and under_open is not None and over_open>0 and abs(over_open-under_open)<1e-6:
            totals[gid].append((min(over_at,under_at),book,kick,over_open))
    return totals


# Fixed-recipe Power/SOS inference and explicit one-time fitting. No other
# feature feed or legacy football context is consulted. All game metadata,
# outcomes and archived provider opening spreads come directly from CFBD.
def _v55_power_schedule(bq,seasons,at,*,include_finals=False):
    from google.cloud import bigquery
    config=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter('seasons','INT64',sorted(seasons)),
        bigquery.ScalarQueryParameter('at','TIMESTAMP',at),
    ])
    final_cols=(""", SAFE_CAST(JSON_VALUE(Payload_JSON,'$.homePoints') AS INT64) AS hp,
        SAFE_CAST(JSON_VALUE(Payload_JSON,'$.awayPoints') AS INT64) AS ap,
        SAFE_CAST(JSON_VALUE(Payload_JSON,'$.completed') AS BOOL) AS completed""" if include_finals else '')
    sql=f"""SELECT Season AS season, JSON_VALUE(Payload_JSON,'$.id') AS game_id,
        SAFE_CAST(JSON_VALUE(Payload_JSON,'$.startDate') AS TIMESTAMP) AS kickoff,
        JSON_VALUE(Payload_JSON,'$.homeTeam') AS home,
        JSON_VALUE(Payload_JSON,'$.awayTeam') AS away,
        JSON_VALUE(Payload_JSON,'$.homeConference') AS home_conf,
        JSON_VALUE(Payload_JSON,'$.awayConference') AS away_conf,
        JSON_VALUE(Payload_JSON,'$.homeClassification') AS home_class,
        JSON_VALUE(Payload_JSON,'$.awayClassification') AS away_class,
        SAFE_CAST(JSON_VALUE(Payload_JSON,'$.neutralSite') AS BOOL) AS neutral,
        Retrieved_At AS observed {final_cols}
        FROM `sharplogger.sharp_data.ncaaf_cfbd_api_archive`
        WHERE Season IN UNNEST(@seasons) AND Endpoint='/games'
          AND Retrieved_At <= @at"""
    selected={}; conflicts=set(); holds=Counter()
    for rr in bq.query(sql,job_config=config).result():
        r=dict(rr.items()); gid=_v55_live_id(r.get('game_id')); year=num(r.get('season'))
        kick,seen=clock(r.get('kickoff')),clock(r.get('observed'))
        home,away=(_v55_cfbd_school_key(r.get(k)) for k in ('home','away'))
        if year not in seasons or not gid or not kick or not seen or seen>at or not home or not away or home==away:
            holds['INVALID_CFBD_SCHEDULE_ROW']+=1;continue
        key=(int(year),gid)
        if include_finals:
            hp,ap=num(r.get('hp')),num(r.get('ap'))
            if r.get('completed') is not True or hp is None or ap is None or min(hp,ap)<0 or kick>=at:
                continue
        else:hp=ap=None
        neutral=r.get('neutral')
        if neutral not in (True,False):
            holds['UNKNOWN_CFBD_NEUTRAL_STATUS']+=1;continue
        record=(kick.isoformat(),home,away,s(r.get('home_conf')),s(r.get('away_conf')),bool(neutral),hp,ap,
                s(r.get('home_class')).upper(),s(r.get('away_class')).upper())
        previous=selected.get(key)
        if previous is None or seen>previous[0]:
            selected[key]=(seen,record);conflicts.discard(key)
        elif seen==previous[0] and record!=previous[1]:
            conflicts.add(key)
    holds['CONFLICTING_LATEST_CFBD_GAMES']=len(conflicts)
    return {k:v[1] for k,v in selected.items() if k not in conflicts},dict(holds)


def _v55_power_row(year,gid,meta,home_margin=None,home_spread=None):
    kickoff,home,away,hc,ac,neutral,_,_=meta[:8]
    # Original historical anchor is home, or lexical first side at a neutral
    # site. Convert the edge back to HOME after inference on the same anchor.
    flip=bool(neutral and away<home)
    if flip:home,away,hc,ac=away,home,ac,hc
    sign=-1 if flip else 1
    return {'Season':int(year),'Source_Game_ID':str(gid),'Game_Date':kickoff,
        'Team_Norm':home,'Opponent_Norm':away,'Conference':hc,'Opponent_Conference':ac,
        'Is_Home':int(not neutral),'Is_Away':0,'Is_Neutral':int(neutral),
        'Actual_Margin':None if home_margin is None else sign*home_margin,
        'Market_Open_Margin':None if home_spread is None else -sign*home_spread,
        'home_orientation_sign':sign}


def _v55_power_training_records(bq,gcs,bucket,at):
    """CFBD-only historical fit inputs; provider openers are not closing quotes."""
    import statistics
    from google.cloud import bigquery
    seasons={2022,2023,2024,2025}
    schedule,holds=_v55_power_schedule(bq,seasons,at,include_finals=True)
    table='sharplogger.sharp_data.ncaaf_archive_market_provider_quotes_v1'
    required={'season','game_id','home_team','away_team','provider','spread_open','source_endpoint'}
    present={field.name for field in bq.get_table(table).schema}
    if not required<=present:
        raise ValueError('POWER_SOS_CFBD_OPENER_SCHEMA_MISSING:'+str(sorted(required-present)))
    cfg=bigquery.QueryJobConfig(query_parameters=[bigquery.ArrayQueryParameter('seasons','INT64',sorted(seasons))])
    sql=f"""SELECT season,game_id,home_team,away_team,provider,spread_open
        FROM `{table}` WHERE SAFE_CAST(season AS INT64) IN UNNEST(@seasons)
        AND TRIM(CAST(source_endpoint AS STRING))='/lines' AND spread_open IS NOT NULL"""
    providers=defaultdict(lambda:defaultdict(set)); counts=Counter()
    for rr in bq.query(sql,job_config=cfg).result():
        r=dict(rr.items()); year=num(r.get('season')); gid=_v55_live_id(r.get('game_id'))
        if year not in seasons:continue
        key=(int(year),gid); meta=schedule.get(key)
        if not meta:
            counts['OPENER_WITHOUT_CFBD_FINAL']+=1;continue
        home,away=(_v55_cfbd_school_key(r.get(k)) for k in ('home_team','away_team'))
        if (home,away)!=meta[1:3]:
            counts['OPENER_ORDERED_TEAM_IDENTITY_HOLD']+=1;continue
        line=num(r.get('spread_open')); book=s(r.get('provider')).lower()
        if line is None or abs(line)>100 or not book:
            counts['INVALID_CFBD_OPENER']+=1;continue
        # CFBD /lines spread and spreadOpen are signed from the home side.
        # Verify the ordered CFBD team identity; never use spread_quoted as an opener.
        providers[key][book].add(line)
    openers={}
    for key,books in providers.items():
        valid=[next(iter(values)) for values in books.values() if len(values)==1]
        counts['CONFLICTING_PROVIDER_OPENERS']+=sum(len(v)!=1 for v in books.values())
        if not valid or max(valid)-min(valid)>7:
            counts['CROSS_PROVIDER_OPENING_DISPERSION_HOLD']+=1;continue
        openers[key]=float(statistics.median(valid))
        counts['ACCEPTED_PROVIDER_OPENERS']+=len(valid)
    out=[]
    for (yr,gid),meta in sorted(schedule.items()):
        kickoff,home,away,hc,ac,neutral,hp,ap=meta[:8]
        # Keep the FBS-involved population, including FCS opponents. Explicit
        # CFBD provider opener evidence also admits a priced game whose old
        # schedule lacks classification. No legacy classification inference.
        if (yr,gid) not in openers and 'FBS' not in meta[8:10]:
            counts['UNPRICED_NON_FBS_OR_UNKNOWN_CLASSIFICATION']+=1;continue
        spread=openers.get((yr,gid))
        out.append(_v55_power_row(yr,gid,meta,hp-ap,spread))
        counts[f'CFBD_FINALS_{yr}']+=1
        if spread is not None:counts[f'PRICED_{yr}']+=1
    return out,{'schedule_holds':holds,'counts':dict(counts),
                'source':'CFBD_API_ARCHIVE_GAMES_AND_CFBD_PROVIDER_SPREAD_OPEN',
                'opening_source':table,'historical_reference_capture_certified':False,
                'opening_aggregation':'MEDIAN_OF_NONCONFLICTING_CFBD_PROVIDER_OPENERS',
                'spread_orientation':'CFBD_HOME_SIGN__ORDERED_TEAM_IDENTITY_MATCHED'}


def _v55_power_live_inputs(bq,gcs,bucket,at,fixtures,features,first_refs):
    import statistics
    import ncaaf_v55_research as research
    artifact=research.v55_power_load(gcs,bucket)
    fitted=False
    if artifact is None:
        if os.getenv('NCAAF_V55_POWER_SOS_REFIT_ONCE','').strip()!='1':
            return {},{'status':'HOLD_POWER_SOS_ARTIFACT_NOT_FITTED','bet_authority':0}
        records,train_audit=_v55_power_training_records(bq,gcs,bucket,at)
        try:
            artifact=research.v55_power_fit(records)
        except Exception as exc:
            return {},{'status':'HOLD_POWER_SOS_FIXED_RECIPE_FIT',
                'training_audit':train_audit,'fit_performed':False,
                'error':type(exc).__name__+':'+str(exc)[:500],'bet_authority':0}
        artifact['training_audit']=train_audit
        artifact=research.v55_power_publish(gcs,bucket,artifact)
        fitted=True
    audit={'status':'READ','fit_performed':fitted,'training_end_season':2025,
           'training_counts':artifact['training_counts'],'training_audit':artifact.get('training_audit'),
           'artifact_uri':f'gs://{bucket}/{research.V55_POWER_KEY}',
           'history_sha256':artifact['history_sha256'],'artifact_sha256':artifact.get('artifact_sha256'),
           'feature_count':len(research.V55_POWER_RECIPE['features']),
           'chronology_policy':artifact.get('chronology_policy'),'bet_authority':0}
    schedule,holds=_v55_power_schedule(bq,{2026},at)
    # Current year outcomes are used solely for live rating state, not fitting.
    # Use already-verified CFBD final versions visible at the actual cutoff.
    teams,held,final_counts=_v55_miner_score_history(_v55_read_miner_score_history(bq,{2026},at),at)
    records=[];target={};skips=Counter()
    matched_team_finals=defaultdict(set)
    non_fbs_final_ids=set()
    for (year,gid),meta in schedule.items():
        kickoff,home,away,*_=meta
        played=clock(kickoff)
        if not played or played>=at:continue
        if 'FBS' not in meta[8:10] and all(meta[8:10]):
            non_fbs_final_ids.add(gid);continue
        if (year,home) in held or (year,away) in held:
            skips['HELD_CFBD_FINAL_IDENTITY']+=1;continue
        home_rows=[g for g in teams.get((year,home),()) if g[1]==gid and g[0]==played]
        away_rows=[g for g in teams.get((year,away),()) if g[1]==gid and g[0]==played]
        if len(home_rows)!=1 or len(away_rows)!=1 or home_rows[0][2:]!=away_rows[0][2:][::-1]:
            skips['NO_MATCHING_VISIBLE_CFBD_FINAL']+=1;continue
        records.append(_v55_power_row(year,gid,meta,home_rows[0][2]-home_rows[0][3]))
        for team in (home,away):matched_team_finals[(year,team)].add(gid)
    for gid,fixture in fixtures.items():
        _,home,away,kick,_,_=_v55_board_fixture_identity(fixture)
        canonical=_v55_live_id(features.get(gid,{}).get('cfbd_game_id') or fixture.get('CFBD_Game_ID'))
        if not canonical or not kick or kick<=at or num(fixture.get('Season'))!=2026:
            skips['INVALID_LIVE_FIXTURE']+=1;continue
        meta=schedule.get((2026,canonical))
        if not meta or meta[1:3]!=(home,away) or clock(meta[0])!=kick:
            skips['CFBD_LIVE_SCHEDULE_IDENTITY_HOLD']+=1;continue
        # Use one explicit, verified recorded opener per book for the same
        # fixture. No current spread substituted for an absent opener.
        by_book=defaultdict(set)
        for book,markets in first_refs.get((gid,kick),{}).items():
            if 'spreads' in markets:
                stamp,line=markets['spreads']
                if stamp<=at and num(line) is not None and abs(line)<=100:
                    by_book[book].add(float(line))
        valid=[next(iter(v)) for v in by_book.values() if len(v)==1]
        if not valid or max(valid)-min(valid)>7:
            skips['NO_CONSISTENT_RECORDED_LIVE_OPENER']+=1;continue
        opener=float(statistics.median(valid))
        # Missing own current-season result history is not equivalent to a
        # verified first game. Do not silently score a midseason fixture from
        # zero-initialized state.
        team_keys=((2026,home),(2026,away))
        if any(key in held or not matched_team_finals[key] for key in team_keys):
            skips['NO_VERIFIED_CURRENT_SEASON_TEAM_HISTORY']+=1;continue
        expected=[{g[1] for g in teams.get(key,()) if g[0]<at}-non_fbs_final_ids for key in team_keys]
        if any(ids-matched_team_finals[key] for key,ids in zip(team_keys,expected)):
            skips['UNMATCHED_CURRENT_TEAM_FINAL_HISTORY']+=1;continue
        record=_v55_power_row(2026,canonical,meta,None,opener)
        record['rating_asof_utc']=at.isoformat()
        if canonical in target:raise ValueError('POWER_SOS_DUPLICATE_FORWARD_IDENTITY')
        records.append(record)
        target[canonical]=(gid,record['home_orientation_sign'],opener,len(valid))
    edges=research.v55_power_edges(artifact,records)
    fields={gid:{'_V29_SPEC_POWER_SOS_CONTEXT_EDGE_POINTS':sign*edges[cid]}
            for cid,(gid,sign,opener,n) in target.items() if cid in edges}
    audit.update(status='PASS' if fields else 'HOLD_NO_POWER_SOS_LIVE_EDGES',
        schedule_holds=holds,final_counts=final_counts,live_holds=dict(skips),
        games_with_edges=len(fields),current_year_final_rows=len(records)-len(target),
        live_inputs={gid:{'cfbd_game_id':cid,'home_open_spread':opener,'verified_opening_books':n,
             'home_edge_points':fields[gid]['_V29_SPEC_POWER_SOS_CONTEXT_EDGE_POINTS']}
             for cid,(gid,sign,opener,n) in target.items() if gid in fields})
    return fields,audit


def produce_v55_library_signals(board, feature_rows, quotes, *, storage_client, bucket,
                                 bq_client=None, horizon_days=7, now=None):
    """Evaluate the published full-history library with its pinned atom provider."""
    import pandas as pd

    at=clock(now) if now is not None else datetime.now(timezone.utc)
    rules,counts,uri,digest,evaluate_atoms=_v55_published_miner_library(storage_client,bucket)
    board_rows=board.to_dict('records') if hasattr(board,'to_dict') else board
    fixtures={s(r.get('Game_ID')):r for r in board_rows}
    features={s(r.get('game_id')):r for r in feature_rows}
    paired,holds=v55_validate_shadow_quote_pairs(quotes)
    books=defaultdict(dict)
    for q in paired:
        quoted,kick=clock(q.get('quote_observed_at_utc')),clock(q.get('kickoff_utc'))
        if quoted and kick and quoted<=at<kick:
            books[(q['game_id'],q['market'],q['book'])][q['side']]=q
    # Use one complete pair per game/market. Keep the original HOME/OVER
    # perspective used by the historical evaluator across every market.
    pairs={}
    for (gid,mkt,book),sides in books.items():
        if len(sides)!=2 or gid not in fixtures:
            continue
        stamp=min(clock(q['quote_observed_at_utc']) for q in sides.values())
        key=(gid,mkt)
        if key not in pairs or (stamp,book)>pairs[key][0]:
            pairs[key]=((stamp,book),sides)

    prior,_=read_recent_v55_prospective_captures(storage_client,bucket,now=at,
                                                include_reference_quotes=True)
    prior_ids={r['capture_id'] for r in prior}
    audit={'status':'EVALUATED_PUBLISHED_MINER_LIBRARY','library_uri':uri,
           'library_sha256':digest,'rule_count':len(rules),'market_counts':counts,
           'by_market':{},'pair_holds':dict(holds),'bet_authority':0}
    # Non-authoritative coverage telemetry. This is NOT an additional rule
    # engine: every status comes from the pinned frozen atom provider below.
    # Keep NOT_EVALUATED distinct from a legitimate evaluated FALSE.
    screen_games={}
    screen_atom_coverage=defaultdict(Counter)
    missing_input_reasons=defaultdict(Counter)
    screen_system_coverage=defaultdict(lambda:Counter())
    prepared=[]
    live_events=list(prior)
    manifest_uri=s(os.getenv('NCAAF_V55_SEVEN_BRAIN_MANIFEST_URI'))
    try:
        if not manifest_uri and storage_client.bucket(bucket).blob(V55_DEFAULT_LIVE_MANIFEST_KEY).exists():
            manifest_uri=f'gs://{bucket}/{V55_DEFAULT_LIVE_MANIFEST_KEY}'
        if manifest_uri:
            imported,source_audit=read_seven_brain_signal_sources(
                manifest_uri,bq_client,now=at,storage_client=storage_client)
            live_events.extend(imported)
            audit['miner_signal_manifest']=source_audit
    except Exception as exc:
        audit['miner_signal_manifest']={'status':'HOLD_LIVE_SIGNAL_SOURCE',
                                        'error':type(exc).__name__+':'+str(exc)[:240]}
    expert_fields,audit['miner_expert_quote_inputs']=_v55_miner_expert_quote_fields(live_events,board_rows,at)
    supported_expert_games=set()
    atom_globals=getattr(evaluate_atoms,'__globals__',{})
    rivalry_detector=atom_globals.get('_v230_is_rivalry')
    pt_rows={}
    pt_games=set()
    pt_verified_openers=set()
    pt_weights=atom_globals.get('PT_PUBLISHED_WEIGHTS',{})
    pt_component_coverage=Counter()
    pt_full_five=0
    blocker_counts=Counter()
    if pairs and callable(pt_key:=atom_globals.get('_pt_team_key')):
        try:
            pt_rows,audit['miner_pt_live_inputs']=_v55_miner_current_pt_rows(
                storage_client,bucket,board_rows,at,pt_key,atom_globals.get('_pt_parse_csv'),bq_client=bq_client)
        except Exception as exc:
            audit['miner_pt_live_inputs']={'status':'HOLD_PT_LIVE_FORECAST_SOURCE',
                                           'error':type(exc).__name__+':'+str(exc)[:240]}
    openers={}
    recorded_opening_references={}
    recorded_first_opening_references={}
    prior_market_fields={}
    score_fields={}
    ypp_fields={}
    ypp_provenance={}
    schedule_context={}
    travel_fields={}
    returning_fields={}
    static_prior_fields={}
    raw_elo_fields={}
    coherent_portal={}
    complete_sources={}
    try:
        complete_sources,audit['complete_cfbd_source_bundle']=_v55_read_cfbd_complete_sources(storage_client,bucket,at)
    except Exception as exc:
        audit['complete_cfbd_source_bundle']={'status':'HOLD_COMPLETE_SOURCE_BUNDLE','error':type(exc).__name__+':'+str(exc)[:200]}
    teams={}
    held_teams=set()
    prior_meetings={}
    rivalry_games=set()
    recovered_fields=defaultdict(set)
    alternate_opening_games=set()
    audit['completed_game_inputs']={'status':'NOT_EVALUATED','games_with_fields':0}
    audit['ypp_inputs']={'status':'NOT_EVALUATED','games_with_fields':0}
    audit['box_score_version_capture']={'status':'NOT_EVALUATED'}
    audit['cfbd_schedule_classifications']={'status':'NOT_EVALUATED'}
    if bq_client is not None and pairs:
        relevant={gid:fixtures[gid] for gid,_ in pairs}
        seasons={int(season) for r in relevant.values() if (season:=num(r.get('Season'))) is not None
                 and season==int(season)}
        if seasons:
            try:
                if len(seasons)==1:
                    audit['complete_cfbd_source_collection']=_v55_collect_cfbd_sources_for_audit(
                        storage_client,bucket,next(iter(seasons)))
                else:audit['complete_cfbd_source_collection']={'status':'HOLD_AMBIGUOUS_TARGET_SEASON','api_calls':0}
            except Exception as exc:
                audit['complete_cfbd_source_collection']={'status':'HOLD_COMPLETE_SOURCE_COLLECTION','error':type(exc).__name__}
            try:
                rows=_v55_miner_schedule_classifications(bq_client,seasons,at)
                schedule_context=_v55_miner_schedule_context(rows,relevant,features,at)
                audit['cfbd_schedule_classifications']={'status':'READ',
                    'matched_games':sum('Opponent_Subdivision' in r for r in schedule_context.values()),
                    'games_with_neutral_site_status':sum('Neutral_Site' in r for r in schedule_context.values())}
            except Exception as exc:
                audit['cfbd_schedule_classifications']={'status':'HOLD_CFBD_SCHEDULE',
                    'error':type(exc).__name__+':'+str(exc)[:240]}
            try:
                travel_fields,audit['travel_inputs']=_v55_miner_travel_inputs(
                    bq_client,relevant,features,seasons,at,atom_globals)
            except Exception as exc:
                audit['travel_inputs']={'status':'HOLD_TRAVEL_REFERENCE','error':type(exc).__name__+':'+str(exc)[:240]}
            fallback,geo_audit=_v55_r10_travel_from_cfbd(relevant,features,seasons,at,complete_sources)
            for gid,values in fallback.items():
                if travel_fields.get(gid,{}).get('Travel_Destination_Resolved')!=1:
                    travel_fields[gid]=values
            audit['r10_cfbd_travel_fallback']=geo_audit
            unresolved={gid:f for gid,f in relevant.items() if travel_fields.get(gid,{}).get('Travel_Destination_Resolved')!=1}
            if unresolved:
                try:
                    raw_geo,audit['r26e_raw_travel_geography']=_v55_r26e_raw_travel_geography(bq_client,unresolved,features,seasons,at)
                    for gid,values in raw_geo.items():travel_fields[gid]=values
                except Exception as exc:audit['r26e_raw_travel_geography']={'status':'HOLD_CFBD_ARCHIVE_GEOGRAPHY','error':type(exc).__name__+':'+str(exc)[:180]}
            try:
                static_prior_fields,audit['static_prior_recovery']=_v55_miner_static_prior_inputs(bq_client,relevant,seasons,at)
                try:
                    raw_static,raw_elo_fields,audit['raw_cfbd_recovery']=_v55_raw_cfbd_recovery(bq_client,relevant,features,seasons,at,static_prior_fields,complete_sources)
                    coherent_portal=audit['raw_cfbd_recovery'].pop('coherent_portal_overlay',{})
                    for key,values in raw_static.items():
                        static_prior_fields.setdefault(key,{}).update({k:v for k,v in values.items() if num(static_prior_fields.get(key,{}).get(k)) is None})
                except Exception as exc:
                    audit['raw_cfbd_recovery']={'status':'HOLD_RAW_CFBD_SOURCE','error':type(exc).__name__+':'+str(exc)[:240]}
            except Exception as exc:
                audit['static_prior_recovery']={'status':'HOLD_STATIC_PRIOR_SOURCE','error':type(exc).__name__+':'+str(exc)[:240]}
            try:
                returning_fields,audit['returning_inputs']=_v55_miner_returning_inputs(bq_client,seasons,at)
            except Exception as exc:
                audit['returning_inputs']={'status':'HOLD_RETURNING_SOURCE','error':type(exc).__name__+':'+str(exc)[:240]}
            try:
                audit['box_score_version_capture']=_v55_capture_miner_box_scores(bq_client,seasons)
            except Exception as exc:
                audit['box_score_version_capture']={'status':'HOLD_BOX_SCORE_VERSION_CAPTURE',
                    'error':type(exc).__name__+':'+str(exc)[:240]}
            try:
                score_rows=_v55_read_miner_score_history(bq_client,seasons,at)
                teams,held_teams,score_counts=_v55_miner_score_history(score_rows,at)
                for gid,fixture in relevant.items():
                    canonical_id=_v55_live_id(features.get(gid,{}).get('cfbd_game_id')) or _v55_live_id(fixture.get('CFBD_Game_ID'))
                    score_fields[gid]=_v55_miner_score_fields(fixture,canonical_id,teams,held_teams,at)
                audit['completed_game_inputs']={
                    'status':'PASS' if any(score_fields.values()) else 'NO_MATCHED_PRIOR_SCORES',
                    'as_of_utc':at.isoformat(),'availability_basis':'FINAL_ROW_INGESTED_AT',
                    'games_with_fields':sum(bool(fields) for fields in score_fields.values()),
                    'games_by_field':dict(Counter(key for fields in score_fields.values() for key in fields)),
                    'held_team_seasons':len(held_teams),**score_counts}
            except Exception as exc:
                score_fields={}
                audit['completed_game_inputs']={'status':'HOLD_CFBD_SCORE_INPUTS',
                    'error':type(exc).__name__+':'+str(exc)[:240],'games_with_fields':0}
            else:
                try:
                    context,coverage=_v55_miner_ypp_context(bq_client,seasons,teams,held_teams,at)
                    for gid,fixture in relevant.items():
                        canonical_id=_v55_live_id(features.get(gid,{}).get('cfbd_game_id')) or _v55_live_id(fixture.get('CFBD_Game_ID'))
                        _,home,away,kickoff,_,_=_v55_board_fixture_identity(fixture)
                        season=num(fixture.get('Season'))
                        if not canonical_id or not kickoff or at>=kickoff or season not in seasons:
                            continue
                        if any(game[1]==canonical_id for team in (home,away) for game in teams.get((season,team),())):
                            continue
                        ypp_fields[gid]={f'{prefix}_{key}':value
                                         for prefix,team in (('Team',home),('Opp',away))
                                         for key,value in context.get((season,team),{}).items()
                                         if key!='CTX_OppAdj_NetYPP_Source'}
                        ypp_provenance[gid]={
                            prefix:source for prefix,team in (('Team',home),('Opp',away))
                            if (source:=context.get((season,team),{}).get('CTX_OppAdj_NetYPP_Source'))
                        }
                    audit['ypp_inputs']={
                        'status':'PASS' if any(ypp_fields.values()) else 'NO_MATCHED_CFBD_BOX_SCORES',
                        'as_of_utc':at.isoformat(),'availability_basis':'BOX_SCORE_ROW_INGESTED_AT',
                        'opponent_baseline_availability_basis':'PREFER_PREKICK_ARCHIVE_ELSE_RECONSTRUCT_PRIOR_FINALS',
                        'games_with_fields':sum(bool(fields) for fields in ypp_fields.values()),
                        'games_by_field':dict(Counter(key for fields in ypp_fields.values() for key in fields)),
                        'live_sides_by_opponent_adjustment_source':{
                            prefix:dict(Counter(sources[prefix] for sources in ypp_provenance.values()
                                                if prefix in sources))
                            for prefix in ('Team','Opp')},
                        **coverage}
                except Exception as exc:
                    ypp_fields={}
                    ypp_provenance={}
                    audit['ypp_inputs']={'status':'HOLD_CFBD_BOX_SCORE_INPUTS',
                        'error':type(exc).__name__+':'+str(exc)[:240],'games_with_fields':0}
    r26h_qb={}
    if bq_client is not None and pairs:
        try:
            relevant={gid:fixtures[gid] for gid,_ in pairs}
            seasons={int(y) for f in relevant.values() if (y:=num(f.get('Season'))) is not None and y==int(y)}
            r26h_qb,audit['r26h_qb_archive_priors']=_v55_r26h_read_qb_archive(bq_client,relevant,features,seasons,at)
        except Exception as exc:audit['r26h_qb_archive_priors']={'status':'HOLD_R26H_QB_ARCHIVE','error':type(exc).__name__+':'+str(exc)[:240],'bet_authority':0}
    if bq_client is not None and pairs:
        try:
            relevant={gid:fixtures[gid] for gid,_ in pairs}
            seasons={int(y) for f in relevant.values()
                     if (y:=num(f.get('Season'))) is not None and y==int(y)}
            prior_market_fields,audit['prior_market_history']=_v55_miner_prior_market_context(
                bq_client,relevant,seasons,at,teams,held_teams,complete_sources)
        except Exception as exc:
            audit['prior_market_history']={'status':'HOLD_HISTORICAL_SOURCE',
                'error':type(exc).__name__+':'+str(exc)[:240]}
    if bq_client is not None:
        try:
            openers,audit['opening_quotes']=v55_observed_openers(
                bq_client,board_rows,paired,now=at,horizon_days=horizon_days,as_of=True,
                include_under=True,paired_reference=recorded_opening_references,
                paired_first_reference=recorded_first_opening_references)
        except Exception as exc:
            audit['opening_quotes']={'status':'OPENING_QUOTE_SOURCE_ERROR',
                                     'error':type(exc).__name__+':'+str(exc)[:200]}
    if pairs and any(any(term in atom for term in ('RIVALRY','H2H','REVENGE','LAST_MATCHUP'))
                     for r in rules for atom in r['atoms']):
        try:
            prior_meetings=_v55_miner_prior_meetings(storage_client,bucket,teams)
            audit['rivalry_history']={'status':'READ','pairs_in_source':len(prior_meetings)}
            if bq_client is not None:
                try:
                    prior_meetings,audit['r26e_raw_meeting_recovery']=_v55_r26e_expand_prior_meetings(bq_client,prior_meetings,{gid:fixtures[gid] for gid,_ in pairs},at)
                except Exception as exc:audit['r26e_raw_meeting_recovery']={'status':'HOLD_CFBD_RAW_MEETINGS','error':type(exc).__name__+':'+str(exc)[:180]}
        except Exception as exc:
            audit['rivalry_history']={'status':'HOLD_CFBD_MEETING_HISTORY',
                                      'error':type(exc).__name__+':'+str(exc)[:240]}
    opening_totals=_v55_miner_alternate_opening_totals(books,openers)
    alternate_total_games=set()
    alternate_cross_market_games=set()
    recorded_cross_market_games=set()
    recorded_total_band_games=set()
    recorded_spread_band_games=set()
    recorded_same_book_spread_games=set()
    resolved_role_false=Counter()
    resolved_pathi_false=Counter()
    resolved_neutral_road_false=Counter()
    pathi_catalog=_v55_miner_pathi_catalog(evaluate_atoms)
    recorded_cross_market_held=0
    alternate_role_spread_games=set()
    opening_spreads=defaultdict(list)
    for (gid,mkt,book),sides in books.items():
        if mkt!='spreads' or len(sides)!=2:
            continue
        q=sides['HOME']
        stamp=clock(q['quote_observed_at_utc'])
        kick=clock(q['kickoff_utc'])
        opener=openers.get((gid,mkt,book,q['line'],q['odds'],stamp,kick))
        if opener is not None:
            opening_spreads[gid].append((stamp,book,kick,opener))
    power_fields={}
    if bq_client is not None and pairs and any(
            'SPEC_POWER_SOS_CONTEXT_EDGE_OPP_2PLUS' in r['atoms'] for r in rules):
        try:
            power_fields,audit['power_sos_specialist']=_v55_power_live_inputs(
                bq_client,storage_client,bucket,at,{gid:fixtures[gid] for gid,_ in pairs},
                features,recorded_first_opening_references)
        except Exception as exc:
            audit['power_sos_specialist']={'status':'HOLD_POWER_SOS_SPECIALIST',
                'error':type(exc).__name__+':'+str(exc)[:500],'bet_authority':0}
    try:
        from ncaaf_v55_research import add_pathi_football_key_features as pathi_generator
    except ImportError as exc:
        pathi_generator=None
        audit['pathi_input_hold']=type(exc).__name__+':'+str(exc)[:240]
    for mkt in counts:
        market_rules=[r for r in rules if r['market']==mkt]
        market_atoms={name for rule in market_rules for name in rule['atoms']}
        stats={'rules':len(market_rules),'source_games':0,'fired':0,'not_met':0,
               'missing_inputs':0,'already_captured':0,'inactive_weather':0}
        rule_stats={r['rule_id']:Counter() for r in market_rules}
        rule_missing={r['rule_id']:Counter() for r in market_rules}
        audit['by_market'][mkt]=stats
        missing=Counter()
        for (gid,game_market),(_,sides) in pairs.items():
            if game_market!=mkt:
                continue
            fixture=fixtures[gid]
            source=features.get(gid,{})
            source_time=clock(source.get('feature_asof_utc'))
            base=sides['OVER' if mkt=='totals' else 'HOME']
            kickoff=clock(base['kickoff_utc'])
            side_priors=source.get('team_side_features') or {}
            home_priors=side_priors.get('HOME',{})
            row={k:v for k,v in home_priors.items() if num(v) is not None} if (
                source_time and source_time<=at<kickoff) else {}
            _,home_key,away_key,_,_,_=_v55_board_fixture_identity(fixture)
            season=num(fixture.get('Season'))
            if source_time and source_time<=at<kickoff:
                hp=dict(home_priors); ap=dict(side_priors.get('AWAY',{}))
                for target,team_key in ((hp,home_key),(ap,away_key)):
                    if num(target.get('CFBD_Elo_Prior')) is None and (v:=num(raw_elo_fields.get((gid,team_key)))) is not None:
                        target['CFBD_Elo_Prior']=v
                        recovered_fields['RAW_CFBD_ELO'].add(gid)
                    for field,value in static_prior_fields.get((season,team_key),{}).items():
                        if num(target.get(field)) is None:
                            target[field]=value
                            recovered_fields['STATIC_'+field].add(gid)
                for field in V55_CFBD_STATIC_RECOVERY_FIELDS:
                    if num(row.get(field)) is None and num(hp.get(field)) is not None:
                        row[field]=hp[field]
                if (season,home_key) in coherent_portal:
                    # Remove the old portal population in its entirety, including
                    # mirrors, before overlaying the new original-formula fields.
                    for field in list(row):
                        if field.startswith(('CFBD_Portal_','CFBD_Opp_Portal_')):row.pop(field,None)
                    for field,value in coherent_portal[season,home_key].items():
                        if value is None:row.pop(field,None)
                        else:row[field]=value
                    for field,value in coherent_portal.get((season,away_key),{}).items():
                        mirror='CFBD_Opp_'+field.removeprefix('CFBD_')
                        if value is None:row.pop(mirror,None)
                        else:row[mirror]=value
                    for target,team_key in ((hp,home_key),(ap,away_key)):
                        for field in list(target):
                            if field.startswith(('CFBD_Portal_','CFBD_Opp_Portal_')):target.pop(field,None)
                        target.update({k:v for k,v in coherent_portal.get((season,team_key),{}).items() if v is not None})
                    row['CFBD_Complete_Portal_Response_Shadow']=1
                for team_key,target,other in ((home_key,hp,ap),(away_key,ap,hp)):
                    for field,value in (r26h_qb.get((gid,team_key),{}) if audit.get('r26h_qb_archive_priors',{}).get('complete_original_response_attested') is True else {}).items():
                        mirror='CFBD_Opp_'+field.removeprefix('CFBD_')
                        if num(target.get(field)) is None and num(other.get(mirror)) is None:
                            target[field]=value;other[mirror]=value
                            recovered_fields['R26H_QB_ARCHIVE_'+field].add(gid)
                for field in _v55_miner_fill_matchup_fields(row,hp,ap):
                    recovered_fields[field].add(gid)
                for target,field in (('Conference','CFBD_Conference'),
                                     ('Opponent_Conference','CFBD_Opp_Conference'),
                                     ('Opponent_Subdivision','Opponent_Subdivision')):
                    val=s(home_priors.get(field))
                    if val and val.lower() not in ('nan','unknown','none','null','<na>'):
                        row[target]=val
            status=schedule_context.get(gid,{})
            travel=travel_fields.get(gid,{})
            phase=num(fixture.get('V55_Is_Regular_Season'))
            if phase in (0,1) and 'Is_Regular_Season' not in status:
                row['Is_Regular_Season']=phase
            row.update(travel)
            for key,value in status.items():
                if key=='Neutral_Site' and key in row and row[key]!=value:
                    for field in travel:
                        row.pop(field,None)
                    continue
                row.setdefault(key,value)
            if num(row.get('Neutral_Site'))==0:
                row['Is_Home']=1
            _,home,_,_,_,_=_v55_board_fixture_identity(fixture)
            returning=returning_fields.get((num(fixture.get('Season')),home))
            if returning is not None:
                row.setdefault('CFBD_Returning_Pct_Receive_PPA',returning)
            row.update(score_fields.get(gid,{}))
            row.update(ypp_fields.get(gid,{}))
            prior_market=prior_market_fields.get(gid,{})
            row.update(prior_market)
            if 'Prev_Open_Spread' in prior_market:
                row['Prior_Opening_Spread']=prior_market['Prev_Open_Spread']
            canonical_id=_v55_live_id(source.get('cfbd_game_id')) or _v55_live_id(fixture.get('CFBD_Game_ID'))
            rivalry=_v55_miner_rivalry_fields(prior_meetings,fixture,canonical_id,kickoff,at)
            if rivalry:
                row.update(rivalry)
                rivalry_games.add(gid)
            if callable(rivalry_detector) and fixture.get('Home_Team') and fixture.get('Away_Team'):
                row['Rivalry_Flag']=int(rivalry_detector(
                    s(fixture['Home_Team']).lower(),s(fixture['Away_Team']).lower()))
            row.update(Team_Norm=fixture.get('Home_Team'),Opponent_Norm=fixture.get('Away_Team'),
                       Season=fixture.get('Season'),Week=fixture.get('Week'),
                       Game_Start=base['kickoff_utc'],Snapshot_Timestamp=base['quote_observed_at_utc'])
            recorded_same_book_spread=None
            for companion_market,side,suffix in (('spreads','HOME','Spread'),('totals','OVER','Total')):
                companion=books.get((gid,companion_market,base['book']),{})
                current=companion.get(side)
                if len(companion)!=2 or not current or any(
                        clock(q.get('kickoff_utc'))!=kickoff for q in companion.values()):
                    continue
                row['Current_'+suffix]=current['line']
                opener=openers.get((gid,companion_market,current['book'],current['line'],
                                    current['odds'],clock(current['quote_observed_at_utc']),kickoff))
                if opener is None and current['book']==base['book']:
                    reference=(recorded_first_opening_references.get((gid,kickoff),{})
                               .get(base['book'],{}).get(companion_market))
                    if reference and reference[0]<=clock(current['quote_observed_at_utc']):
                        stamp,opener=reference
                        if companion_market=='spreads':
                            recorded_same_book_spread={
                                'book':base['book'],'source':'sharplogger.sharp_data.moves_with_features_merged',
                                'spread_observed_at_utc':stamp.isoformat(),'opening_spread':opener,
                            }
                            recorded_same_book_spread_games.add((gid,mkt))
                if opener is not None:
                    row['Opening_'+suffix]=opener
            # Recorded opening structure does not require a current companion quote.
            # Do not populate Current_* or fabricate line movement from these references.
            for companion_market,suffix in (('spreads','Spread'),('totals','Total')):
                ref=recorded_first_opening_references.get((gid,kickoff),{}).get(base['book'],{}).get(companion_market)
                if (num(row.get('Opening_'+suffix)) is None and ref
                        and ref[0]<=clock(base['quote_observed_at_utc'])):
                    row['Opening_'+suffix]=ref[1]
            # Role transitions can use another verified sportsbook opener
            # for the same matchup. Keep movement atoms on same-book inputs.
            role_row={}
            alternate_book=None
            alternate_role_atoms=set()
            if 'Opening_Spread' not in row and any(name.startswith(
                    ('ROLE_FLIP_','OPP_BOUNCEBACK_','BOUNCEBACK_','CURRENT_','FAV_','DOG_'))
                    for name in market_atoms):
                alternatives=[(stamp,book,line) for stamp,book,kick,line in opening_spreads.get(gid,())
                              if book!=base['book'] and kick==kickoff
                              and stamp<=clock(base['quote_observed_at_utc'])]
                if not alternatives:
                    alternatives=[(stamp,book,line) for book,markets in recorded_first_opening_references.get((gid,kickoff),{}).items()
                                  if 'spreads' in markets for stamp,line in [markets['spreads']]
                                  if stamp<=clock(base['quote_observed_at_utc'])]
                if alternatives:
                    _,alternate_book,line=max(alternatives)
                    role_row={'Opening_Spread':line}
                    alternate_opening_games.add((gid,mkt))
            road_inputs_ready=num(row.get('Neutral_Site'))==0
            if not road_inputs_ready or (num(row.get('Opening_Spread')) is None and not role_row):
                held_role_atoms={name for name in market_atoms if name.startswith(('OPP_BOUNCEBACK_','BOUNCEBACK_'))}
            else:
                held_role_atoms={name for name in market_atoms if name.startswith('OPP_BOUNCEBACK_')
                                 and (num(row.get('Opp_Prev_Is_Home')) is None or
                                      num(row.get('Opp_Prev_Is_ML_Favorite')) is None or
                                      num(row.get('Opp_Pregame_Prev_SU_Margin')) is None or
                                      ('WINNING' in name and num(row.get('Opp_WinPct_Prior')) is None) or
                                      ('BOTH_WINNING' in name and num(row.get('Team_WinPct_Prior')) is None))}
                if any(num(row.get(field)) is None for field in
                       ('Prev_Is_Home','Prev_Is_ML_Favorite','Pregame_Prev_SU_Margin')):
                    held_role_atoms.update(name for name in market_atoms if name.startswith('BOUNCEBACK_'))
            home_conf=s(row.get('Conference')).strip().lower()
            away_conf=s(row.get('Opponent_Conference')).strip().lower()
            if home_conf and away_conf and not {home_conf,away_conf}.intersection(
                    {'unknown','none','nan','independent','fbs independents','fcs independents'}):
                row.setdefault('Is_Conference_Game',int(home_conf==away_conf))
            expert_refs={}
            pt_ref=None
            pt_slate=None
            trend_rate=num(row.get('Pathi_FB_Dog_Rate_Last10_Prior'))
            current_spread=num(row.get('Current_Spread'))
            role_spread_book=None
            if (mkt=='h2h' and trend_rate is not None and current_spread is None
                    and market_atoms.intersection(('ROLE_FLIP_DOG_TO_FAV_HISTORY','ROLE_FLIP_FAV_TO_DOG_HISTORY'))):
                spread_pair=pairs.get((gid,'spreads'))
                if spread_pair:
                    candidate=spread_pair[1]['HOME']
                    if clock(candidate['kickoff_utc'])==kickoff:
                        current_spread=num(candidate['line'])
                        role_spread_book=candidate['book']
                        alternate_role_spread_games.add((gid,mkt))
            if trend_rate is not None and current_spread is not None:
                row['Pathi_FB_Usually_Dog_Now_Favorite']=int(trend_rate>=.70 and current_spread<0)
                row['Pathi_FB_Usually_Favorite_Now_Dog']=int(trend_rate<=.30 and current_spread>0)
            bigal_fields={}
            if mkt=='spreads':
                if pathi_generator is not None:
                    try:
                        row.update(_v55_miner_pathi_inputs(row,pathi_generator))
                    except Exception as exc:
                        audit['pathi_input_hold']=type(exc).__name__+':'+str(exc)[:240]
                bigal_fields=_v55_miner_bigal_inputs(row)
                row.update(bigal_fields)
                for q in sides.values():
                    key=(gid,s(q['book']).lower(),s(q['side']).upper(),num(q['line']),num(q['odds']),
                         clock(q['quote_observed_at_utc']),kickoff)
                    expert_refs.update(expert_fields.get(key,{}))
                if expert_refs:
                    row.update(dict.fromkeys(expert_refs,1))
                    supported_expert_games.add(gid)
                if gid in pt_rows:
                    opening=num(row.get('Opening_Spread'))
                    if opening is not None:
                        pt_verified_openers.add(gid)
                    forecast,ref,slate=pt_rows[gid]
                    pt_component_coverage.update(name for name in pt_weights if num(forecast.get(name)) is not None)
                    fields=_v55_miner_pt_fields(forecast,opening,pt_weights)
                    pt_full_five+=int('_V212_PT_COMPONENT_STD' in fields)
                    if fields:
                        row.update(fields)
                        pt_games.add(gid)
                        pt_ref=ref
                        pt_slate=slate
            row.update(power_fields.get(gid,{}))
            atoms={r['name']:bool(r['mask'][0]) for r in evaluate_atoms(
                pd.DataFrame([row]).dropna(axis=1,how='all'),for_live=True,
                market=mkt,enforce_support_floor=False)}
            if (result:=num(row.get('Team_RQ_Prev_Result_Underperformance'))) is not None:
                atoms.setdefault('TEAM_OFF_RESULT_UNDERPERFORMANCE',bool(result))
            if mkt=='spreads':
                for name in ('META_PT_LOW_DISPERSION_LE3','TEAM_OFF_RESULT_UNDERPERFORMANCE'):
                    value=atoms.get(name)
                    blocker_counts[name,'missing' if value is None else 'true' if value else 'false']+=1
            _v55_miner_fill_conference_atoms(atoms,market_atoms)
            for atom,value in _v55_miner_verified_team_atoms(market_atoms,fixture.get('Home_Team')).items():
                atoms.setdefault(atom,value)
            # A partial expert catalog can establish a positive, but cannot
            # establish absence across the entire family.
            for name in ('EXPERT_PATHI_ANY','EXPERT_PATHI_MULTI_2PLUS'):
                if atoms.get(name) is False:
                    atoms.pop(name)
            if mkt=='spreads' and pathi_catalog:
                pathi_maximum=_v55_miner_pathi_maximum(row,pathi_catalog)
                for name,threshold in (('EXPERT_PATHI_ANY',1),('EXPERT_PATHI_MULTI_2PLUS',2)):
                    if name in market_atoms and name not in atoms and pathi_maximum<threshold:
                        atoms[name]=False
                        resolved_pathi_false[name]+=1
            if atoms.get('EXPERT_BIGAL_ANY') is False and len(bigal_fields)<3:
                atoms.pop('EXPERT_BIGAL_ANY')
            # The pinned provider does not emit absent road-only Pathi atoms
            # when the schedule explicitly identifies a neutral venue. In
            # that verified case the road-site condition is impossible, even
            # if the independent Pathi calculation or market opener is missing.
            # Do not fill anything when the true road/neutral status is unknown.
            neutral_road_false=_v55_miner_verified_neutral_road_false(
                row,market_atoms-atoms.keys())
            if neutral_road_false:
                atoms.update(neutral_road_false)
                resolved_neutral_road_false.update(neutral_road_false.keys())
            if role_row:
                role_atoms=V55_MINER_OPENING_ROLE_ATOMS | {
                    name for name in market_atoms if name.startswith(('ROLE_FLIP_','OPP_BOUNCEBACK_','BOUNCEBACK_'))}
                alternate_results={r['name']:bool(r['mask'][0]) for r in evaluate_atoms(
                    pd.DataFrame([{**row,**role_row}]).dropna(axis=1,how='all'),for_live=True,
                    market=mkt,enforce_support_floor=False) if r['name'] in role_atoms}
                atoms.update(alternate_results)
                alternate_role_atoms.update(alternate_results)
            for atom in held_role_atoms:
                atoms.pop(atom,None)
            opening_role_spread=next((value for value in
                (num(row.get('Consensus_Open_Spread')),num(row.get('Opening_Spread')),
                 num(role_row.get('Opening_Spread'))) if value is not None),None)
            for name in _v55_miner_provably_false_role_atoms(row,opening_role_spread,market_atoms-atoms.keys()):
                atoms[name]=False
                resolved_role_false[name]+=1
            if num(row.get('Verified_Prior_ATS_Two_Wins_Impossible'))==1:
                atoms.setdefault('ATS_WIN_STREAK_2',False)
            recorded_spread_band_evidence=None
            recorded_spread_band_atoms=set()
            spread_band_atoms=(market_atoms & V55_MINER_OPENING_ROLE_ATOMS)-atoms.keys()
            if spread_band_atoms and num(row.get('Opening_Spread')) is None:
                candidates=[(*values['spreads'],book)
                            for book,values in recorded_first_opening_references.get((gid,kickoff),{}).items()
                            if 'spreads' in values and values['spreads'][0]<=clock(base['quote_observed_at_utc'])]
                if candidates:
                    stamp,spread,book=max(candidates,key=lambda item:(item[0],item[2]))
                    spread_results={r['name']:bool(r['mask'][0]) for r in evaluate_atoms(
                        pd.DataFrame([{**row,'Opening_Spread':spread}]).dropna(axis=1,how='all'),
                        for_live=True,market=mkt,enforce_support_floor=False)
                        if r['name'] in spread_band_atoms}
                    if spread_results:
                        atoms.update(spread_results)
                        recorded_spread_band_atoms.update(spread_results)
                        recorded_spread_band_games.add((gid,mkt))
                        recorded_spread_band_evidence={
                            'book':book,'source':'sharplogger.sharp_data.moves_with_features_merged',
                            'spread_observed_at_utc':stamp.isoformat(),'opening_spread':spread,
                        }
            total_reference_book=None
            recorded_total_band_evidence=None
            alternate_total_atoms=set()
            total_atoms=(market_atoms & V55_MINER_OPENING_TOTAL_ATOMS)-atoms.keys()
            if total_atoms and num(row.get('Opening_Total')) is None:
                alternatives=[(stamp,book,line) for stamp,book,kick,line in opening_totals.get(gid,())
                              if book!=base['book'] and kick==kickoff
                              and stamp<=clock(base['quote_observed_at_utc'])]
                if not alternatives:
                    candidates=[(book==base['book'],*values['totals'],book)
                                for book,values in recorded_first_opening_references.get((gid,kickoff),{}).items()
                                if 'totals' in values and values['totals'][0]<=clock(base['quote_observed_at_utc'])]
                    if candidates:
                        _,stamp,line,book=max(candidates)
                        alternatives=[(stamp,book,line)]
                        recorded_total_band_evidence={
                            'book':book,'source':'sharplogger.sharp_data.moves_with_features_merged',
                            'total_observed_at_utc':stamp.isoformat(),'opening_total':line,
                        }
                if alternatives:
                    _,total_reference_book,line=max(alternatives)
                    total_results={r['name']:bool(r['mask'][0]) for r in evaluate_atoms(
                        pd.DataFrame([{**row,'Opening_Total':line}]).dropna(axis=1,how='all'),for_live=True,
                        market=mkt,enforce_support_floor=False) if r['name'] in total_atoms}
                    atoms.update(total_results)
                    alternate_total_atoms.update(total_results)
                    if total_results:
                        if recorded_total_band_evidence:
                            recorded_total_band_games.add((gid,mkt))
                        else:
                            alternate_total_games.add((gid,mkt))
            cross_market_reference_book=None
            alternate_cross_market_atoms=set()
            recorded_cross_market_evidence=None
            if (mkt in ('spreads','totals')
                    and (any(name.startswith(('IMPLIED_','SPREAD_TOTAL_RATIO_','BIG_FAVORITE_LOW_',
                                             'BIG_DOG_LOW_IMPLIED_SCORE'))
                            for name in market_atoms-atoms.keys()) or
                         (mkt=='spreads' and pathi_catalog and pathi_generator is not None and
                          bool({'EXPERT_PATHI_ANY','EXPERT_PATHI_MULTI_2PLUS'} & (market_atoms-atoms.keys()))))
                    and (num(row.get('Opening_Spread')) is None or num(row.get('Opening_Total')) is None)):
                spreads={book:(stamp,line) for stamp,book,kick,line in opening_spreads.get(gid,())
                         if kick==kickoff and abs(line)<=100 and stamp<=clock(base['quote_observed_at_utc'])}
                compatible=[(min(stamp,spreads[book][0]),book,spreads[book][1],total)
                            for stamp,book,kick,total in opening_totals.get(gid,())
                            if kick==kickoff and book in spreads and stamp<=clock(base['quote_observed_at_utc'])]
                if not compatible:
                    references=recorded_first_opening_references.get((gid,kickoff),{})
                    recorded_candidates=[]
                    for book,markets in references.items():
                        markets=dict(markets)
                        if book==base['book']:
                            for companion,field in (('spreads','Opening_Spread'),('totals','Opening_Total')):
                                value=num(row.get(field))
                                q=books.get((gid,companion,book),{}).get('HOME' if companion=='spreads' else 'OVER')
                                if companion not in markets and value is not None and q:
                                    stamp=clock(q.get('quote_observed_at_utc'))
                                    if stamp and stamp<kickoff and stamp<=at:
                                        markets[companion]=(stamp,value)
                        if not {'spreads','totals'}<=markets.keys():
                            continue
                        spread_at,spread=markets['spreads']
                        total_at,total=markets['totals']
                        if max(spread_at,total_at)>clock(base['quote_observed_at_utc']):
                            continue
                        if book==base['book'] and any(
                                num(row.get(field)) is not None and abs(num(row[field])-line)>1e-6
                                for field,line in (('Opening_Spread',spread),('Opening_Total',total))):
                            continue
                        recorded_candidates.append((book==base['book'],min(spread_at,total_at),
                                                    book,spread,total,spread_at,total_at))
                    if recorded_candidates:
                        _,stamp,book,spread,total,spread_at,total_at=max(recorded_candidates)
                        compatible=[(stamp,book,spread,total)]
                        recorded_cross_market_evidence={
                            'book':book,'source':'sharplogger.sharp_data.moves_with_features_merged',
                            'spread_observed_at_utc':spread_at.isoformat(),
                            'total_observed_at_utc':total_at.isoformat(),
                            'opening_spread':spread,'opening_total':total,
                        }
                    else:
                        recorded_cross_market_held+=1
                if compatible:
                    _,cross_market_reference_book,spread,total=max(compatible)
                    cross_results={r['name']:bool(r['mask'][0]) for r in evaluate_atoms(
                        pd.DataFrame([{**row,'Opening_Spread':spread,'Opening_Total':total}]).dropna(axis=1,how='all'),
                        for_live=True,market=mkt,enforce_support_floor=False)
                        if r['family']=='CROSS_MARKET_STRUCTURE' and r['name'] in market_atoms and r['name'] not in atoms}
                    # Only the total/spread gap may borrow an opening pair; movement
                    # and current role keep their original same-book input. The
                    # frozen gap recipe uses current dog identity even in fallback.
                    if mkt=='spreads' and pathi_catalog and pathi_generator is not None:
                        gap_name='Pathi_FB_Dog_TotalSpread_Gap_LE10'
                        current=num(row.get('Current_Spread'))
                        if current is not None and num(row.get('Current_Total')) is None and total>=abs(spread):
                            gap=total-abs(spread)
                            for suffix,side_line in (('',current),('__ROAD_SIDE',-current)):
                                if suffix and num(row.get('Neutral_Site'))!=0:continue
                                row.setdefault(gap_name+suffix,int(side_line>0 and gap<=10))
                            for name,threshold in (('EXPERT_PATHI_ANY',1),('EXPERT_PATHI_MULTI_2PLUS',2)):
                                if name not in market_atoms or name in atoms:continue
                                keys=list(pathi_catalog)+([f+'__ROAD_SIDE' for f in pathi_catalog] if num(row.get('Neutral_Site'))!=1 else [])
                                lower=sum(num(row.get(f))==1 for f in keys)
                                upper=_v55_miner_pathi_maximum(row,pathi_catalog)
                                if lower>=threshold or upper<threshold:
                                    cross_results[name]=lower>=threshold
                    atoms.update(cross_results)
                    alternate_cross_market_atoms.update(cross_results)
                    if cross_results:
                        if recorded_cross_market_evidence:
                            recorded_cross_market_games.add((gid,mkt))
                        else:
                            alternate_cross_market_games.add((gid,mkt))
            if any(num(row.get(field)) is None for field in ('Team_Travel_Miles','Opp_Travel_Miles')):
                for name in ('TEAM_TRAVEL_ADV_500_PLUS','TEAM_TRAVEL_DISADV_500_PLUS'):
                    atoms.pop(name,None)
            # The provider treats a null sample-size as a false predicate.
            # Preserve a coverage gap when the denominator is unobserved.
            if num(row.get('CFBD_Games_Prior')) is None:
                for name in market_atoms:
                    if name.startswith('CFBD_QB_'):
                        atoms.pop(name,None)
            stats['source_games']+=1
            screen_key=f'{gid}|{mkt}'
            screen_record={'game_id':gid,'market':mkt,
                'matchup':s(fixture.get('Matchup')),
                'home_team':s(fixture.get('Home_Team')),
                'away_team':s(fixture.get('Away_Team')),
                'kickoff_utc':s(base.get('kickoff_utc')),
                'book':s(base.get('book')),
                'quote_observed_at_utc':s(base.get('quote_observed_at_utc')),
                'atom_values':{},'system_status':{},
                'available_source_fields':sorted(k for k,v in row.items()
                    if v is not None and s(v).lower() not in ('','nan','nat','none','null','<na>')),
                'source_status':{
                    'cfbd_prior_snapshot':bool(source_time and source_time<=at<kickoff),
                    'verified_spread_opener':num(row.get('Opening_Spread')) is not None,
                    'verified_total_opener':num(row.get('Opening_Total')) is not None,
                    **({'recorded_same_book_spread_opener':recorded_same_book_spread}
                       if recorded_same_book_spread else {}),
                    **({'recorded_spread_band_opener':recorded_spread_band_evidence}
                       if recorded_spread_band_evidence else {}),
                    'verified_alternate_total_band_opener':bool(
                        alternate_total_atoms and not recorded_total_band_evidence),
                    **({'recorded_total_band_opener':recorded_total_band_evidence}
                       if alternate_total_atoms and recorded_total_band_evidence else {}),
                    'verified_alternate_cross_market_openers':bool(
                        alternate_cross_market_atoms and not recorded_cross_market_evidence),
                    **({'recorded_cross_market_openers':recorded_cross_market_evidence}
                       if alternate_cross_market_atoms and recorded_cross_market_evidence else {}),
                    'verified_alternate_role_current_spread':bool(role_spread_book),
                    'pt_snapshot_matched':gid in pt_rows,
                    'pt_frozen_atom_fields':gid in pt_games,
                    'expert_context':bool(expert_refs) or any(k.startswith(('Pathi_FB_','BigAl_CF')) for k in row),
                    'power_sos_fixed_recipe':gid in power_fields,
                    'opponent_adjusted_ypp':gid in ypp_fields,
                    'prior_meeting':bool(rivalry),
                    'verified_prior_market':'Prev_Open_Spread' in prior_market,
                    'complete_portal_response_shadow':bool(row.get('CFBD_Complete_Portal_Response_Shadow')),
                    'archived_prior_market_reference_used':bool(row.get('CFBD_Prior_Market_Archive_Reference_Used')),
                }}
            for atom_name in sorted(market_atoms):
                state=('EXCLUDED_WEATHER' if _v55_miner_live_excluded_atom(atom_name) else
                       ('TRUE' if atoms[atom_name] else 'FALSE') if atom_name in atoms else 'MISSING')
                screen_record['atom_values'][atom_name]=state
                screen_atom_coverage[mkt,atom_name][state]+=1
                if state=='MISSING':
                    reason=_v55_miner_missing_input_reason(
                        atom_name,row,pathi_generator is not None,bool(bigal_fields))
                    rating_endpoint=next((ep for prefix,ep in (('CFBD_PRIORYEAR_CORE_','/ratings/core'),
                        ('CFBD_PRIORYEAR_FPI_','/ratings/fpi'),('CFBD_PRIORYEAR_SP_','/ratings/sp')) if atom_name.startswith(prefix)),None)
                    season_report=audit.get('raw_cfbd_recovery',{}).get('by_season',{}).get(str(int(season)) if season is not None else '',{})
                    if rating_endpoint and source_time and source_time<=at<kickoff:
                        states=season_report.get(rating_endpoint,{}).get('source_availability_by_team',{})
                        if any(states.get(t)=='STRUCTURAL_UNAVAILABLE_IN_VERIFIED_RESPONSE' for t in (home_key,away_key)):
                            reason='STRUCTURAL_UNAVAILABLE_IN_VERIFIED_RESPONSE'
                    screen_record.setdefault('missing_atom_reasons',{})[atom_name]=reason
                    missing_input_reasons[mkt,atom_name][reason]+=1
            screen_games[screen_key]=screen_record
            for rule in market_rules:
                rid=rule['rule_id']
                inactive_weather=any(_v55_miner_live_excluded_atom(a) for a in rule['atoms'])
                unavailable=[name for name in rule['atoms'] if name not in atoms]
                rule_state=('INACTIVE_WEATHER' if inactive_weather else
                            'MISSING_ATOMS' if unavailable else
                            'FALSE_CONDITION' if not all(atoms[name] for name in rule['atoms']) else
                            'FIRED')
                screen_record['system_status'][rid]=rule_state
                screen_system_coverage[mkt,rid][rule_state]+=1
                if inactive_weather:
                    stats['inactive_weather']+=1
                    rule_stats[rid]['inactive_weather']+=1
                    continue
                if unavailable:
                    stats['missing_inputs']+=1
                    rule_stats[rid]['missing_inputs']+=1
                    missing.update(unavailable)
                    rule_missing[rid].update(unavailable)
                    continue
                if not all(atoms[name] for name in rule['atoms']):
                    stats['not_met']+=1
                    rule_stats[rid]['not_met']+=1
                    continue
                stats['fired']+=1
                target=('OVER' if rule['direction']=='PLAY_ON' else 'UNDER') if mkt=='totals' else (
                    'HOME' if rule['direction']=='PLAY_ON' else 'AWAY')
                q=sides[target]
                feature_provenance={}
                if any('OPPADJ_NETYPP' in atom or 'WEAK_UNDERLYING' in atom for atom in rule['atoms']):
                    feature_provenance=ypp_provenance.get(gid,{})
                exact=(gid,mkt,target,q['book'],q['line'],q['odds'],q['quote_observed_at_utc'],
                       q['kickoff_utc'],rule['rule_id'])
                cid=sha((V55_LIBRARY_MINER_PRODUCER,digest,exact))
                rule_stats[rid]['fired']+=1
                if cid in prior_ids:
                    stats['already_captured']+=1
                    continue
                if row.get('CFBD_Complete_Portal_Response_Shadow') and any(a.startswith('CFBD_PORTAL_') for a in rule['atoms']):
                    stats['complete_portal_shadow_capture_held']=stats.get('complete_portal_shadow_capture_held',0)+1
                    continue
                if any((row.get('CFBD_Prior_Market_Archive_Reference_Used') and
                        (a in ('PRIOR_FAVORITE','PRIOR_DOG','OPP_PRIOR_FAVORITE','OPP_PRIOR_DOG') or
                         a.startswith(('ROLE_FLIP_','BOUNCEBACK_','OPP_BOUNCEBACK_')))) or
                       (row.get('CFBD_Prior_ATS_Archive_Reference_Used') and a.startswith('ATS_')) or
                       (row.get('Opp_CFBD_Prev_Spread_Archive_Reference_Used') and a.startswith(('EXPERT_BIGAL','BIGAL_')))
                       for a in rule['atoms']):
                    stats['archived_market_reference_capture_held']=stats.get('archived_market_reference_capture_held',0)+1
                    continue
                dep='SYSTEM_MINER|FROZEN_V5_SHARED_DISCOVERY' 
                quote_fields={k:q[k] for k in ('game_id','market','side','book','line','odds',
                                               'quote_observed_at_utc','kickoff_utc')}
                prepared.append({**quote_fields,'source_family':'SYSTEM_MINER','system_id':rule['rule_id'],
                    'evidence_family_key':dep,'independence_group':dep,
                    'frozen_definition_sha256':sha((digest,rule['rule_id'])),
                    'rule_registry_sha256':digest,'signal_observed_at_utc':at.isoformat(),
                    'direction_verified':True,'original_event_created_prospectively':True,
                    'prospective_evaluation_after_quote':True,'producer':V55_LIBRARY_MINER_PRODUCER,
                    **({'opponent_adjusted_ypp_provenance':feature_provenance} if feature_provenance else {}),
                    **({'opening_role_reference_book':alternate_book} if alternate_book and
                        alternate_role_atoms.intersection(rule['atoms']) else {}),
                    **({'opening_total_band_reference_book':total_reference_book} if total_reference_book and
                        alternate_total_atoms.intersection(rule['atoms']) else {}),
                    **({'recorded_same_book_spread_opening_evidence':recorded_same_book_spread}
                       if recorded_same_book_spread else {}),
                    **({'recorded_spread_band_opening_evidence':recorded_spread_band_evidence}
                       if recorded_spread_band_atoms.intersection(rule['atoms']) else {}),
                    **({'recorded_total_band_opening_evidence':recorded_total_band_evidence}
                       if recorded_total_band_evidence and alternate_total_atoms.intersection(rule['atoms']) else {}),
                    **({'cross_market_opening_reference_book':cross_market_reference_book}
                       if alternate_cross_market_atoms.intersection(rule['atoms']) else {}),
                    **({'cross_market_recorded_opening_evidence':recorded_cross_market_evidence}
                       if recorded_cross_market_evidence and alternate_cross_market_atoms.intersection(rule['atoms']) else {}),
                    **({'current_role_spread_reference_book':role_spread_book} if role_spread_book and
                        {'ROLE_FLIP_DOG_TO_FAV_HISTORY','ROLE_FLIP_FAV_TO_DOG_HISTORY'}.intersection(rule['atoms']) else {}),
                    **({'expert_context_capture_refs':sorted(set(expert_refs.values()))} if expert_refs and
                        any(a.startswith(('EXPERT_PATHI','EXPERT_BIGAL')) for a in rule['atoms']) else {}),
                    **({'prediction_tracker_snapshot_ref':pt_ref,
                        **({'prediction_tracker_slate':pt_slate} if pt_slate else {})} if pt_ref and
                        any(a.startswith(('PTIDX_','META_PT_')) for a in rule['atoms']) else {}),
                    'quote_capture_ref':q.get('quote_capture_ref') or
                        'bq://sharplogger.sharp_data.sharp_moves_master#'+sha(exact[:-1]),
                    **({'power_sos_fixed_recipe_provenance':{
                        'artifact_uri':audit['power_sos_specialist'].get('artifact_uri'),
                        'history_sha256':audit['power_sos_specialist'].get('history_sha256'),
                        'artifact_sha256':audit['power_sos_specialist'].get('artifact_sha256'),
                        'live_input':audit['power_sos_specialist'].get('live_inputs',{}).get(gid)}}
                       if gid in power_fields and any(a.startswith('SPEC_POWER_SOS_CONTEXT_') for a in rule['atoms']) else {}),
                    **({'cfbd_complete_source_bundle_uri':audit.get('complete_cfbd_source_bundle',{}).get('uri')} if complete_sources else {}),
                    'qualification_level':'HISTORICAL_SCREEN_ONLY','capture_id':cid,'bet_authority':0})
        stats['missing_atoms']=dict(missing)
        stats['rules_by_id']={rid:{**counts,'missing_atoms':dict(rule_missing[rid])}
                              for rid,counts in rule_stats.items()}
    captured,capture_audit=persist_v55_prospective_events(prepared,storage_client,bucket,now=at)
    audit.setdefault('rivalry_history',{'status':'NOT_EVALUATED'})['games_with_prior_meetings']=len(rivalry_games)
    audit['recovered_cfbd_matchup_games_by_field']={field:len(gids) for field,gids in recovered_fields.items()}
    audit['alternate_opening_role_game_markets']=len(alternate_opening_games)
    audit['alternate_opening_total_band_game_markets']=len(alternate_total_games)
    audit['recorded_opening_total_band_game_markets']=len(recorded_total_band_games)
    audit['recorded_opening_spread_band_game_markets']=len(recorded_spread_band_games)
    audit['recorded_same_book_spread_opening_game_markets']=len(recorded_same_book_spread_games)
    audit['role_atoms_resolved_false_by_observed_disqualifier']=dict(resolved_role_false)
    audit['pathi_atoms_resolved_false_by_component_bound']=dict(resolved_pathi_false)
    audit['pathi_road_atoms_resolved_false_by_verified_neutral_site']=dict(resolved_neutral_road_false)
    audit['alternate_cross_market_opening_game_markets']=len(alternate_cross_market_games)
    audit['recorded_cross_market_opening_game_markets']=len(recorded_cross_market_games)
    audit['cross_market_game_markets_without_recorded_reference']=recorded_cross_market_held
    audit['alternate_h2h_pathi_current_spread_game_markets']=len(alternate_role_spread_games)
    audit['miner_expert_quote_inputs']['matched_current_spread_games']=len(supported_expert_games)
    audit.setdefault('miner_pt_live_inputs',{'status':'NOT_EVALUATED'}).update(
        matched_spread_games=sum(gid in pt_rows for gid,mkt in pairs if mkt=='spreads'),
        matched_spread_games_with_verified_openers=len(pt_verified_openers),
        games_with_pt_atom_fields=len(pt_games),
        games_with_pt_dispersion_without_opener=len(pt_games-pt_verified_openers),
        frozen_five_component_coverage={name:pt_component_coverage[name] for name in pt_weights},
        frozen_five_complete_games=pt_full_five)
    audit['pt_spread_blocker_atoms']={
        name:{state:blocker_counts[name,state] for state in ('true','false','missing')}
        for name in ('META_PT_LOW_DISPERSION_LE3','TEAM_OFF_RESULT_UNDERPERFORMANCE')}
    if truth(os.getenv('NCAAF_V55_PT_DISPERSION_RESEARCH')):
        sources=atom_globals.get('PT_STABLE_FIVE_SHADOW_SOURCES',{})
        parser=atom_globals.get('_pt_parse_csv')
        expected={'PI_RATE_BIAS':'PI_RATE_BIAS','KEEPER':'KEEPER','ESPN_FPI':'ESPN_FPI',
                  'MASSEY':'ptidx__linemassey','SAGARIN_PREDICTOR':'ptidx__linesagpred'}
        if sources!=expected or not callable(parser) or not callable(atom_globals.get('_pt_team_key')):
            audit['pt_current_five_dispersion_research']={'status':'HOLD_EXISTING_PT_CONTRACT_UNAVAILABLE'}
        else:
            live=Counter()
            for gid,mkt in pairs:
                if mkt!='spreads' or gid not in pt_rows:
                    continue
                count,dispersion=_v55_pt_current_dispersion(pt_rows[gid][0],sources)
                live[f'{count}_forecasters']+=1
                if dispersion is not None and dispersion<=3:
                    live[f'{count}_forecasters_le3']+=1
            try:
                report=_v55_pt_dispersion_research(storage_client,bq_client,bucket,sources,
                                                   atom_globals['_pt_team_key'],parser)
            except Exception as exc:
                report={'status':'HOLD_PT_DISPERSION_ARCHIVE','error':type(exc).__name__+':'+str(exc)[:240]}
            audit['pt_current_five_dispersion_research']={**report,'live_spread_matches':dict(live)}
    # Describe ALL frozen atoms/systems, even when no game has a complete
    # quote pair. An empty set of evaluated games is NOT zero-valued atoms.
    for mkt in counts:
        names=sorted({a for r in rules if r['market']==mkt for a in r['atoms']})
        audit['by_market'][mkt]['atom_coverage']={
            name:{state:screen_atom_coverage[mkt,name][state]
                  for state in ('TRUE','FALSE','MISSING','EXCLUDED_WEATHER')}
            for name in names}
        audit['by_market'][mkt]['missing_atom_reasons']={
            name:dict(missing_input_reasons[mkt,name]) for name in names if missing_input_reasons[mkt,name]}
        audit['by_market'][mkt]['system_coverage']={
            r['rule_id']:{state:screen_system_coverage[mkt,r['rule_id']][state]
                          for state in ('FIRED','FALSE_CONDITION','MISSING_ATOMS','INACTIVE_WEATHER')}
            for r in rules if r['market']==mkt}
    audit['live_screen_inputs']={
        'schema':'NCAAF_V55_LIVE_SCREEN_ATOMS_V1',
        'status':'EVALUATED_RESEARCH_CONTEXT_NO_AUTHORITY',
        'game_markets':screen_games,
        'game_markets_evaluated':len(screen_games),
        'rules_in_frozen_library':len(rules),
        'atom_status_contract':'TRUE_FALSE_MISSING_EXCLUDED_WEATHER__NO_SYNTHETIC_VALUES',
        'system_status_contract':'FIRED_FALSE_CONDITION_MISSING_ATOMS_INACTIVE_WEATHER',
        'live_weather_policy':'EXCLUDED_NO_FORWARD_WEATHER_SOURCE',
        'all_seven_brains_expected':sorted(BRAINS),
        'source_evidence':{
            'original_events_by_brain':audit.get('miner_signal_manifest',{}).get('by_family',{}),
            'expert_context':audit.get('miner_expert_quote_inputs',{}),
            'prediction_tracker':audit.get('miner_pt_live_inputs',{}),
            'cfbd_matchups':audit.get('recovered_cfbd_matchup_games_by_field',{}),
            'complete_cfbd_sources':audit.get('complete_cfbd_source_bundle',{}),
            'prior_scores':audit.get('completed_game_inputs',{}),
            'prior_market':audit.get('prior_market_history',{}),
            'travel':audit.get('travel_inputs',{}),
            'returning':audit.get('returning_inputs',{}),
            'pathi_input_hold':audit.get('pathi_input_hold'),
            'ypp':audit.get('ypp_inputs',{}),
            'opening_quotes':audit.get('opening_quotes',{}),
        },
        'bet_authority':0,
    }
    # Preserve raw coverage, separately summarize explicitly certified source
    # omissions. Do not change the frozen evaluator's MISSING status.
    availability=Counter(); structural=[]
    for game_key,record in screen_games.items():
        for atom,state in record['atom_values'].items():
            if state!='MISSING':continue
            reason=record.get('missing_atom_reasons',{}).get(atom,'UNVERIFIED_MISSING')
            availability[reason]+=1
            if reason=='STRUCTURAL_UNAVAILABLE_IN_VERIFIED_RESPONSE':structural.append({'game_market':game_key,'atom':atom})
    audit['source_availability_summary']={'missing_atom_reasons':dict(availability),
        'structural_unavailable_atom_evaluations':len(structural),'structural_unavailable_atoms':structural,
        'missing_atoms_still_unknown':sum(availability.values())-len(structural),
        'structural_exclusions_do_not_change_raw_coverage':True}
    audit['capture']=capture_audit
    return captured,audit


def produce_v55_recovered_market_shadow(board, historical_registry, *,
                                         storage_client, bucket, now=None):
    """Execute recovered market-only recipes on the latest verified pregame pairs.

    Does not infer non-market pregame features, grant historical OOS approval,
    or create ROI certificates. Writes first-seen prospective events only.
    """
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    rules={k:r for k,r in (historical_registry.get('rules') or {}).items()
           if k[0]=='SYSTEM_MINER' and r.get('qualification_level')=='HISTORICAL_SCREEN_ONLY'}
    holds=Counter();prepared=[];latest={}
    audit={'frozen_rules':len(rules),'quote_policy':'LATEST_VERIFIED_PREGAME_PAIR',
           'evaluated_games':0,'pairs_over_15_minutes':0,'matched_rule_sides':0,
           'bet_authority':0}
    if hasattr(board,'to_dict'):board=board.to_dict('records')
    if not rules:
        return [],{'status':'NO_RECOVERED_MARKET_SHADOW_RULES','fired':0,'holds':{},'bet_authority':0}
    # Exclude repeat firings for identical quote+rule+side between audit cycles.
    prior_ids=set()
    try:
        prior,_=read_recent_v55_prospective_captures(
            storage_client,bucket,now=at,include_reference_quotes=True)
        prior_ids={s(x.get('capture_id')) for x in prior}
    except Exception:
        # If prior-capture inspection fails, fail closed rather than emitting
        # duplicate prospective signals.
        return [],{'status':'HOLD_CANNOT_RECONCILE_PREVIOUS_CAPTURES',
                    'fired':0,'bet_authority':0}
    for row in board:
        gid=s(row.get('Game_ID') or row.get('game_id'))
        kick=clock(row.get('Game_Start_UTC'))
        quoted=clock(row.get('Backend_Quote_Timestamp'))
        book=s(row.get('Backend_Quote_Book')).lower()
        state=s(row.get('Quote_State'))
        if not (gid and book and state.startswith('FRESH_TWO_SIDED_')):
            holds['NO_VERIFIED_TWO_SIDED_SPREAD']+=1;continue
        if not (kick and quoted and quoted<=at<kick):
            holds['PREGAME_QUOTE_CHRONOLOGY_INVALID']+=1;continue
        prices={side:(num(row.get('Backend_'+prefix+'_Spread')),
                      num(row.get('Backend_'+prefix+'_Odds_American')))
                for side,prefix in (('HOME','Home'),('AWAY','Away'))}
        if (any(ln is None or profit(odds) is None for ln,odds in prices.values())
            or abs(prices['HOME'][0]+prices['AWAY'][0])>0.01):
            holds['SPREAD_SIDE_PAIR_INVALID']+=1;continue
        previous=latest.get(gid)
        if previous is None or (quoted,book)>(previous[0],previous[1]):
            latest[gid]=(quoted,book,kick,prices)
    audit['evaluated_games']=len(latest)
    for gid,(quoted,book,kick,prices) in latest.items():
        audit['pairs_over_15_minutes']+=int((at-quoted).total_seconds()>900)
        for side,(line,odds) in prices.items():
            observed={'CURRENT_SPREAD':line}
            for (fam,sid),rule in rules.items():
                cond=rule.get('conditions') or []
                if (not cond or any(c.get('field') not in observed for c in cond)
                    or not all(_v55_exact_condition(observed,c) for c in cond)):
                    continue
                audit['matched_rule_sides']+=1
                selected_side=side if rule['direction']=='PLAY_ON' else (
                    'HOME' if side=='AWAY' else 'AWAY')
                sel_line,sel_odds=prices[selected_side]
                identity=(gid,'spreads',selected_side,book,sel_line,
                          fam,sid,quoted.isoformat())
                capture_id=sha(('V55_FROZEN_HISTORICAL_SHADOW',identity))
                if capture_id in prior_ids:
                    holds['ALREADY_CAPTURED_THIS_EXACT_QUOTE']+=1;continue
                prior_ids.add(capture_id)
                prepared.append({'game_id':gid,'market':'spreads',
                    'side':selected_side,'source_family':fam,'system_id':sid,
                    'evidence_family_key':rule['key'],
                    'frozen_definition_sha256':rule['frozen_hash'],
                    'book':book,'line':sel_line,'odds':sel_odds,
                    'kickoff_utc':kick.isoformat(),
                    'signal_observed_at_utc':at.isoformat(),
                    'quote_observed_at_utc':quoted.isoformat(),
                    'quote_capture_ref':'bq://sharplogger.sharp_data.sharp_moves_master#'+sha(
                        ('OBSERVED_QUOTE',gid,book,quoted.isoformat(),
                         prices['HOME'],prices['AWAY'])),
                    'direction_verified':True,
                    'prospective_evaluation_after_quote':True,
                    'original_event_created_prospectively':True,
                    'capture_id':capture_id,'signal_capture_ref':None,
                    'producer':V55_RECOVERED_MARKET_PRODUCER,
                    'rule_registry_sha256':historical_registry['report_sha256'],
                    'historical_posterior_prob':rule['historical_posterior_prob'],
                    'qualification_level':'HISTORICAL_SCREEN_ONLY',
                    'independence_group':rule['independence_group'],
                    'historical_betting_roi_certified':False,
                    'bet_authority':0})
    if not prepared:
        return [],{**audit,'status':'NO_NEW_RECOVERED_MARKET_FIRINGS','fired':0,
                   'holds':dict(holds)}
    try:
        captured,cap=persist_v55_prospective_events(prepared,storage_client,bucket,now=at)
    except Exception as exc:
        return [],{**audit,'status':'HOLD_RECOVERED_CAPTURE_WRITE_FAILED','fired':0,
                   'error':type(exc).__name__+':'+str(exc)[:200],
                   'holds':dict(holds),'bet_authority':0}
    return captured,{**audit,'status':'PASS_RECOVERED_SHADOW_CAPTURES','fired':len(captured),
                     'holds':dict(holds),
                     'capture':cap,'bet_authority':0,
                     'independent_of_core':True,
                     'historical_authority_claimed':False}


# Read existing qualification publications, including versioned archived registries.
# Discovery is not qualification: only records accepted by the unchanged strict
# validate_v55_current_qualification() contract can execute prospective rules.
def discover_v55_qualified_registry(storage_client, bucket, *, now=None):
    import re
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    default='research/ncaaf/v55/qualified_independent_brains_v55_current.json'
    configured=s(os.getenv('NCAAF_V55_QUALIFIED_RULE_REGISTRY_KEY')) or default
    if configured.startswith('gs://'):
        match=re.fullmatch(r'gs://([^/]+)/(.+)',configured)
        if not match or match.group(1)!=bucket:
            return None,{'status':'HOLD_BAD_EXPLICIT_QUALIFICATION_URI','configured':configured}
        configured=match.group(2)
    explicit=[configured]
    extra=s(os.getenv('NCAAF_V55_QUALIFIED_RULE_REGISTRY_CANDIDATES'))
    for path in extra.split(',') if extra else ():
        path=path.strip()
        if path.startswith('gs://'):
            match=re.fullmatch(r'gs://([^/]+)/(.+)',path)
            if not match or match.group(1)!=bucket:continue
            path=match.group(2)
        if path and path not in explicit:explicit.append(path)
    # Deliberately narrow listings, not a bucket-wide search or legacy V2 fallback.
    prefixes=('research/ncaaf/v55/qualified_independent_brains',
              'research/ncaaf/v55/qualification_evidence/',
              'research/ncaaf/v55/qualification_registry/')
    keys=list(explicit)
    listing_issues=[]
    for prefix in prefixes:
        try:
            count=0
            for obj in storage_client.list_blobs(bucket,prefix=prefix,max_results=250):
                key=s(getattr(obj,'name',''))
                if not key.endswith('.json') or key in keys:continue
                if '/registry_archive/' in key or '/isolated/' in key:continue
                # Never mistake historical candidate diagnostics for an approved
                # producer contract; still inspect them for precise reporting.
                if not ('qualif' in key or 'registry' in key or 'attest' in key):continue
                keys.append(key)
                count+=1
                if count>=250:break
        except Exception as exc:
            listing_issues.append(prefix+':'+type(exc).__name__)
    inspected=[]; eligible=[]
    for key in keys[:754]:
        try:
            raw=storage_client.bucket(bucket).blob(key).download_as_bytes()
            doc=json.loads(raw)
            if not isinstance(doc,dict):continue
            if doc.get('schema')!=V55_QUALIFICATION_SCHEMA:continue
            verified,hold=validate_v55_current_qualification(
                doc,raw_sha=hashlib.sha256(raw).hexdigest(),now=at)
            n=len((verified or {}).get('rules') or {})
            item={'uri':'gs://'+bucket+'/'+key,'status':s(doc.get('status')),
                'candidate_count':int(doc.get('candidate_system_count') or 0),
                'published_system_count':len(doc.get('systems') or []),
                'accepted_executable_rules':n,'hold':hold or '',
                'validation_contract':s(doc.get('validation_contract'))}
            inspected.append(item)
            if verified and n:
                created=clock(doc.get('created_utc'))
                eligible.append((created or datetime.min.replace(tzinfo=timezone.utc),n,key,verified,item))
        except Exception as exc:
            inspected.append({'uri':'gs://'+bucket+'/'+key,
                              'read_error':type(exc).__name__})
    audit={'status':'HOLD_NO_APPROVED_EXECUTABLE_REGISTRY',
           'configured_uri':'gs://'+bucket+'/'+configured,
           'registries_examined':inspected[:40],
           'registry_count':len(inspected),
           'listing_issues':listing_issues,
           'historical_candidates_not_promoted':True}
    if not eligible:
        # Existing validated *historical* systems can be adapted prospectively
        # without publishing a false approved registry. These firings remain
        # research-only until separate genuine ROI/authority certification.
        historical,trace=connect_v55_existing_historical_rules(
            storage_client,bucket,now=at)
        audit['historical_rule_connector']=trace
        audit['approved_executable_rule_count']=0
        if historical and historical.get('rules'):
            audit.update(status='PASS_HISTORICAL_MARKET_SHADOW_CONNECTOR',
                qualified_rule_count=0,
                executable_shadow_rule_count=len(historical['rules']),
                reason='Historical screened frozen rules may produce only captured research-shadow signals; no live authority granted')
            return historical,audit
        audit['reason']='No approved executable registry; recovered historical connector also held'
        return None,audit
    eligible.sort(key=lambda item:(item[0],item[1],item[2]),reverse=True)
    _,_,key,verified,item=eligible[0]
    audit.update(status='PASS_EXISTING_APPROVED_REGISTRY_FOUND',
                 selected_uri=item['uri'],qualified_rule_count=len(verified['rules']),
                 selected_contract=item['validation_contract'])
    return verified,audit


def _v55_expert_pathi_key_rows(source, board, utils, *, bq_client, at, horizon_days):
    """Compute the directional flag from the original same-book spread and opener."""
    import pandas as pd
    from ncaaf_v55_board import _norm_team

    if bq_client is None:
        return source.iloc[:0],{'status':'NO_RECORDED_OPENER_CLIENT'}
    fixtures={s(r['Game_ID']):r for r in board.to_dict('records')}
    home_quotes=[]
    for row in source.to_dict('records'):
        if _norm_team(row['Outcome'])!=_norm_team(row['Home_Team_Norm']):
            continue
        home_quotes.append({'game_id':s(row['V55_Quote_Game_ID']),'market':'spreads',
            'side':'HOME','book':row['V55_Quote_Book'],
            'line':num(row['Value']),'odds':num(row['Odds_Price']),
            'quote_observed_at_utc':row['Snapshot_Timestamp'],'kickoff_utc':row['Game_Start']})
    openers,audit=v55_observed_openers(bq_client,list(fixtures.values()),home_quotes,
                                        now=at,horizon_days=horizon_days,trace_limit=8,as_of=True)
    home_open={(key[0],key[2],key[-1]):value for key,value in openers.items()}
    ready=source.copy()
    quote_keys=zip(ready['V55_Quote_Game_ID'].map(s),ready['V55_Quote_Book'],
                  ready['Game_Start'].map(clock))
    ready['V55_Recorded_Opening_Spread']=[home_open.get(key) for key in quote_keys]
    ready=ready.loc[ready['V55_Recorded_Opening_Spread'].notna()].copy()
    if ready.empty:
        return ready,audit
    opening=ready['V55_Recorded_Opening_Spread']
    home=ready['Outcome'].map(_norm_team).eq(ready['Home_Team_Norm'].map(_norm_team))
    ready['V55_Recorded_Opening_Spread']=opening.where(home,-opening)
    ready['First_Line_Value']=ready['V55_Recorded_Opening_Spread']
    ready['Opening_Spread']=ready['V55_Recorded_Opening_Spread']
    ready=utils.add_pathi_football_key_features(ready)
    if not isinstance(ready,pd.DataFrame) or not {
            V55_PATHI_KEY_RULE,'Pathi_FB_Key_DataReady','V55_Recorded_Opening_Spread'}.issubset(ready):
        raise RuntimeError('PATHI_DIRECTIONAL_KEY_FIELDS_MISSING')
    audit['r14_symmetric_key_movement_context']={}
    for col in ('Pathi_FB_Moved_Off_Key','Pathi_FB_Moved_Onto_Key','Pathi_FB_Moved_Through_Key'):
        if col in ready:
            vals=pd.to_numeric(ready[col],errors='coerce');ok=pd.to_numeric(ready['Pathi_FB_Key_DataReady'],errors='coerce').eq(1)
            audit['r14_symmetric_key_movement_context'][col]={'ready_sides':int((ok & vals.notna()).sum()),'true_sides':int((ok & vals.eq(1)).sum()),'directional_event_emitted':False,'status':'SYMMETRIC_CONTEXT_REQUIRES_SAVED_SIDE_SELECTION'}
    audit['games_with_recorded_opener']=len({key[0] for key in home_open})
    audit['game_book_pairs_with_recorded_opener']=len(home_open)
    return ready,audit


def _v55_saved_expert_recipes(storage_client,bucket,utils):
    """Reuse published named-side research recipes with an existing evaluator."""
    path='research/ncaaf/v55/brain_refresh/cfbd_expert_directional_cache_latest.json'
    allowed={
        'BIG_AL':{name for name in getattr(utils,'BIGAL_EXACT_SIGNAL_COLS',())
                  if name.startswith(('BigAl_CF1_','BigAl_CF2_','BigAl_CF3_'))},
        'PATHI':set(getattr(utils,'PATHI_KEY_EVENT_COLS',())) & V55_PATHI_MOVEMENT_RECIPE_IDS,
    }
    rules={}
    holds={}
    try:
        raw=storage_client.bucket(bucket).blob(path).download_as_bytes()
        cache=json.loads(raw)
        if not isinstance(cache,dict):
            raise ValueError('INVALID_SAVED_EXPERT_CATALOG')
        audit={'status':'SAVED_DIRECTIONAL_CATALOG_READ','uri':'gs://'+bucket+'/'+path,
               'catalog_sha256':hashlib.sha256(raw).hexdigest()}
        for sid,entry in cache.items():
            if not isinstance(entry,dict) or entry.get('role')!='directional':
                continue
            fam=family(entry.get('family'))
            if fam not in allowed:
                continue
            if sid not in allowed[fam]:
                holds[fam+'|'+sid]='NO_EXACT_DIRECTIONAL_LIVE_FEATURE_MAPPING'
            elif not entry.get('occurrences'):
                holds[fam+'|'+sid]='NO_SAVED_HISTORICAL_OCCURRENCES'
            else:
                rules[(fam,sid)]=True
    except Exception as exc:
        audit={'status':'HOLD_SAVED_EXPERT_CATALOG','uri':'gs://'+bucket+'/'+path,
               'error':type(exc).__name__+':'+str(exc)[:180]}
    # Preserve the two previously working, exact research recipes even if
    # the saved cache cannot be read for this invocation.
    for identity in V55_EXPERT_REFERENCE_RULES:
        rules.setdefault(identity,False)
    # All three implemented exact Big Al flags must be evaluated independently.
    # Missing current-cache occurrences do not make a real CFBD evaluation impossible.
    for sid in allowed['BIG_AL']:
        rules.setdefault(('BIG_AL',sid),False)
    recipes={}
    for (fam,sid),saved in sorted(rules.items()):
        recipe={'family':fam,'id':sid,'signal':sid,'signal_type':'FLAG','direction':'PLAY_ON',
                'key':fam+'|COLLEGE_FOOTBALL','historical_screen_only':True,
                'ready_field':('Pathi_FB_Key_DataReady' if fam=='PATHI' else sid+'_DataReady')}
        # Keep the two existing research rule hashes stable.
        if saved and (fam,sid) not in V55_EXPERT_REFERENCE_RULES:
            recipe['saved_directional_catalog']=True
        if fam=='BIG_AL' and sid in allowed['BIG_AL'] and (fam,sid) not in V55_EXPERT_REFERENCE_RULES and not saved:
            recipe['r20_exact_builtin_research_rule']=True
        recipes[(fam,sid)]=dict(recipe,report_sha256=sha(recipe))
    audit.update(research_rule_ids=[fam+'|'+sid for fam,sid in recipes],held_rules=holds,
                 bet_authority=0)
    return recipes,audit


def _v55_cfbd_expert_bigal_rows(source, board, *, bq_client, storage_client, bucket, at):
    """Run the frozen Big Al CF1/CF2/CF3 gates using CFBD and recorded market data.

    Evaluate both actual current quote sides, not only the home Miner perspective.
    Unknown inputs remain unready. Never call the legacy Big Al context view,
    general score table, or scored-market-history fallback for NCAAF.
    """
    from ncaaf_v55_board import _norm_team
    names=('BigAl_CF1_Week2Home42Win','BigAl_CF2_LateSeasonRevengeDog',
           'BigAl_CF3_Fade19PlusFavoriteUpsetLoss')
    out=source.copy()
    # Quote rows can carry old feature columns. Only freshly computed Big Al
    # flags from this function are eligible for the independent producer.
    out=out.drop(columns=[c for c in out.columns if c.startswith(('BigAl_','Pathi_','STAT_','Stat_','PTIDX_'))],errors='ignore')
    for name in names:
        out[name]=float('nan'); out[name+'_DataReady']=0
    quote_ids={_v55_live_id(v) for v in out['V55_Quote_Game_ID']}
    fixtures={_v55_live_id(r.get('Game_ID')):r for r in board.to_dict('records')
              if _v55_live_id(r.get('Game_ID')) in quote_ids and _v55_live_id(r.get('CFBD_Game_ID'))}
    seasons={int(y) for r in fixtures.values() if (y:=num(r.get('Season'))) is not None and y==int(y)}
    if not fixtures or not seasons:
        return out, {'status':'HOLD_CANONICAL_CFBD_FIXTURES','source':'CFBD_FINALS_AND_VERIFIED_SCORES_WITH_FEATURES'}
    teams,held,counts=_v55_miner_score_history(_v55_read_miner_score_history(bq_client,seasons,at),at)
    schedule=_v55_miner_schedule_context(_v55_miner_schedule_classifications(bq_client,seasons,at),fixtures,{},at)
    meetings=_v55_miner_prior_meetings(storage_client,bucket,teams)
    views={}
    for gid,fixture in fixtures.items():
        _,home,away,kickoff,_,_=_v55_board_fixture_identity(fixture)
        if not home or not away or not kickoff or not at<kickoff:
            continue
        views[gid,'HOME']=fixture
        views[gid,'AWAY']=dict(fixture,Home_Team=away,Away_Team=home)
    try:
        complete_sources,bundle_audit=_v55_read_cfbd_complete_sources(storage_client,bucket,at)
    except Exception as exc:
        complete_sources={};bundle_audit={'status':'HOLD_COMPLETE_SOURCE_BUNDLE','error':type(exc).__name__}
    prior,prior_audit=_v55_miner_prior_market_context(bq_client,views,seasons,at,teams,held,complete_sources)
    prior_audit['complete_cfbd_source_bundle']=bundle_audit
    readiness=defaultdict(Counter)
    for idx,quote in out.iterrows():
        gid=_v55_live_id(quote.get('V55_Quote_Game_ID'))
        outcome=_norm_team(quote.get('Outcome'))
        home=_norm_team(quote.get('Home_Team_Norm')); away=_norm_team(quote.get('Away_Team_Norm'))
        side='HOME' if outcome and outcome==home else 'AWAY' if outcome and outcome==away else None
        fixture=views.get((gid,side))
        if not fixture:continue
        _,_,_,kickoff,_,_=_v55_board_fixture_identity(fixture)
        canonical_id=_v55_live_id(fixture.get('CFBD_Game_ID'))
        line=num(quote.get('Value'))
        if not canonical_id or not kickoff or line is None:continue
        context=_v55_miner_score_fields(fixture,canonical_id,teams,held,at)
        context.update(prior.get((gid,side),{}))
        context.update(_v55_miner_rivalry_fields(meetings,fixture,canonical_id,kickoff,at))
        phase=num(quote.get('V55_Is_Regular_Season'))
        phase_cfbd=num(schedule.get(gid,{}).get('Is_Regular_Season'))
        if phase_cfbd in (0,1) and phase in (0,1) and phase!=phase_cfbd:
            phase=None
        elif phase_cfbd in (0,1):
            phase=phase_cfbd
        context['Is_Regular_Season']=phase
        out.at[idx,'V55_Is_Regular_Season']=phase
        context['Current_Spread']=line
        sched=schedule.get(gid,{})
        if num(sched.get('Neutral_Site'))==0:
            context['Is_Home']=int(side=='HOME')
        if num(sched.get('Is_Conference_Game')) in (0,1):
            context['Is_Conference_Game']=sched['Is_Conference_Game']
        flags=_v55_miner_bigal_inputs(context)
        for name in names:
            if name in flags:
                out.at[idx,name]=flags[name];out.at[idx,name+'_DataReady']=1
                readiness[name]['TRUE' if flags[name] else 'FALSE']+=1
                if (name=='BigAl_CF3_Fade19PlusFavoriteUpsetLoss' and flags[name]
                        and context.get('Opp_CFBD_Prev_Spread_Archive_Reference_Used')):
                    # Report the reconstructed flag but cannot publish an
                    # execution-ready event based on an untimestamped /lines reference.
                    out.at[idx,name+'_DataReady']=0
                    readiness[name]['ARCHIVED_REFERENCE_RESEARCH_ONLY']+=1
            else:
                readiness[name]['MISSING']+=1
    return out, {'status':'PASS_CFBD_BIGAL_RULE_EVALUATION','source':'CFBD_FINALS_AND_VERIFIED_SCORES_WITH_FEATURES',
                 'legacy_context_used':False,'prior_market_history':prior_audit,
                 'completed_game_history':counts,'held_team_seasons':len(held),
                 'by_rule':{k:dict(v) for k,v in readiness.items()},
                 'r26d_rule_readiness':{name:('FULLY_EVALUATED_NO_FIRE' if readiness[name]['FALSE'] and not readiness[name]['TRUE'] and not readiness[name]['MISSING'] else 'FIRED' if readiness[name]['TRUE'] else 'INPUTS_INCOMPLETE') for name in names},'bet_authority':0}


def produce_v55_verified_expert_signals(board, book_quotes, *, storage_client,
                                         bucket, now=None, log_func=None,
                                         bq_client=None, horizon_days=14):
    """Capture attested live firings and exact research-only expert observations."""
    from ncaaf_v55_board import (_v55_direct_current_quote_rows,
        derive_v55_other_qualified_events)
    import pandas as pd
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    audit={'status':'NOT_STARTED','producer':V55_PROSPECTIVE_PRODUCER_TAG,
        'families_eligible_for_production':['PATHI','BIG_AL'],
        'other_family_producer_status':{'STAT':'REQUIRES_EXACT_ATTESTED_DIRECTIONAL_RECIPE',
            'PREDICTION_TRACKER':'SEPARATE_SHARED_SCORE_SNAPSHOT_PRODUCER',
            'CORE':'FORECAST_ONLY_REQUIRES_ATTESTED_DIRECTIONAL_RECIPE'},
        'full_history_miner_status':'REQUIRES_V5_FROZEN_RULE_LIVE_FIRING_PRODUCER_NOT_LEGACY_V2',
        'core_status':'ML_RESEARCH_SHADOW_NOT_AUTOMATIC_ORIGINAL_SELECTION',
        'market_rich_status':'DESCRIPTIVE_MARKET_FEATURES_NOT_AUTOMATIC_DIRECTIONAL_RULES',
        'source_capture_before_authority':True,'bet_authority':0}
    frozen,lookup=discover_v55_qualified_registry(storage_client,bucket,now=at)
    frozen=frozen or {}
    live_rules={k:v for k,v in frozen.get('rules',{}).items() if k[0]!='SYSTEM_MINER'}
    audit.update(qualification_lookup=lookup,
        qualification_registry_uri=lookup.get('selected_uri') or lookup.get('configured_uri'),
        qualification_systems=lookup.get('qualified_rule_count',0),
        historical_shadow_executable_rules=lookup.get('executable_shadow_rule_count',0),
        historical_research_not_live_approved=bool(frozen.get('historical_screen_only') or not frozen),
        qualified_expert_rule_count=len(live_rules))
    live_rows,qa=_v55_direct_current_quote_rows(board,book_quotes,now=at,exact_pair=True)
    audit['paired_quote_audit']=qa
    if live_rows.empty:
        audit['status']='NO_ORIGINAL_PAIRED_QUOTE_ROWS';return [],audit

    source=live_rows.copy()
    verified_phase=pd.to_numeric(source['V55_Is_Regular_Season'],errors='coerce')
    if 'Is_Regular_Season' in source:
        source['Is_Regular_Season']=verified_phase.fillna(
            pd.to_numeric(source['Is_Regular_Season'],errors='coerce'))
    else:
        source['Is_Regular_Season']=verified_phase
    import ncaaf_v55_research as expert_kernel
    try:
        if bq_client is None:
            from google.cloud import bigquery
            bq_client=bigquery.Client(project='sharplogger')
        enriched,audit['cfbd_bigal_inputs']=_v55_cfbd_expert_bigal_rows(
            source,board,bq_client=bq_client,storage_client=storage_client,bucket=bucket,at=at)
        if (not isinstance(enriched,pd.DataFrame) or len(enriched)!=len(source)
                or not {'V55_Quote_Game_ID','Snapshot_Timestamp'}.issubset(enriched)):
            raise RuntimeError('FROZEN_FEATURE_PRODUCER_CHANGED_QUOTE_ROWS')
    except Exception as exc:
        enriched=source.iloc[:0]
        audit['expert_feature_hold']=type(exc).__name__+':'+str(exc)[:240]
    try:
        pathi_rows,audit['pathi_recorded_openers']=_v55_expert_pathi_key_rows(
            source,board,expert_kernel,bq_client=bq_client,at=at,horizon_days=horizon_days)
    except Exception as exc:
        pathi_rows=source.iloc[:0]
        audit['pathi_recorded_openers']={'status':'HOLD_PATHI_OPENER_OR_FEATURE_SOURCE',
                                        'error':type(exc).__name__+':'+str(exc)[:240]}

    # Stamp the time after feature evaluation. The original quote stays intact.
    evaluated_at=datetime.now(timezone.utc)
    both=[]
    for row in board.to_dict('records'):
        match=s(row.get('Matchup'))
        if ' @ ' not in match:continue
        away,home=match.split(' @ ',1)
        for side,name in (('Home',home),('Away',away)):
            line=num(row.get('Backend_'+side+'_Spread'))
            if line is not None:
                both.append(dict(row,Selected_Team=name,Current_Spread=line))
    if not both:
        audit['status']='NO_UNAMBIGUOUS_TWO_SIDED_GAME_MATCHUP';return [],audit
    sides=pd.DataFrame(both)
    fresh=sides.loc[sides['Backend_Quote_Timestamp'].map(lambda x:
        bool((t:=clock(x)) and timedelta(0)<=evaluated_at-t<=V55_EXECUTION_QUOTE_MAX_AGE))]
    audit['fresh_verified_regular_season_games']=fresh.loc[
        pd.to_numeric(fresh['V55_Is_Regular_Season'],errors='coerce').eq(1),'Game_ID'].nunique() if 'V55_Is_Regular_Season' in fresh else 0
    audit['research_reference_games']=qa['games']
    research_rules,audit['saved_expert_catalog']=_v55_saved_expert_recipes(storage_client,bucket,expert_kernel)
    audit['historical_grading_rule_ids']=[rule['id'] for rule in research_rules.values()]
    prepared=[]
    scored_keys=set()
    for label,reference,eligible,rules in (
        ('execution',False,fresh,live_rules),('research',True,sides,research_rules)):
        audit[label+'_rules']={}
        key_rules={k:v for k,v in rules.items() if k[0]=='PATHI'
                   and (k[1] in V55_PATHI_MOVEMENT_RECIPE_IDS
                        or v['signal'] in V55_PATHI_MOVEMENT_RECIPE_IDS)}
        for name,rows,scoped_rules in (
            ('expert',enriched,{k:v for k,v in rules.items() if k[0]=='BIG_AL' and k not in key_rules}),
            ('pathi_key',pathi_rows,key_rules)):
            if eligible.empty or rows.empty or not scoped_rules:
                continue
            rows=rows.copy()
            rows['V55_Original_Quote_Timestamp']=rows['Snapshot_Timestamp']
            rows['Snapshot_Timestamp']=pd.Timestamp(evaluated_at)
            rows['V55_Live_Computed_On_Current_Quote']=True
            registry=dict(frozen,rules=scoped_rules)
            observed,derived=derive_v55_other_qualified_events(
                eligible,rows,registry,now=evaluated_at,reference_quote=reference,
                max_quote_age=V55_EXECUTION_QUOTE_MAX_AGE)
            normalized,validation=normalize_v55_producer_events(
                observed,board,registry,now=evaluated_at,reference_quote=reference)
            audit[label+'_rules'][name]={'derivation':derived,'normalization':validation}
            for event in normalized:
                identity=tuple(event[k] for k in (
                    'game_id','source_family','system_id','side','quote_observed_at_utc'))
                if identity not in scored_keys:
                    prepared.append(event)
                    scored_keys.add(identity)
    if not prepared:
        audit['status']='NO_VERIFIED_CURRENT_FROZEN_RULE_FIRINGS';return [],audit
    try:
        captured,capture=persist_v55_prospective_events(prepared,storage_client,bucket,now=evaluated_at)
        audit.update(status='PASS_PROSPECTIVE_CAPTURED',accepted_events=len(captured),
                     by_brain=dict(Counter(e['source_family'] for e in captured)),
                     research_reference_events=sum(e.get('research_reference_quote') is True for e in captured),
                     capture_audit=capture)
        return captured,audit
    except Exception as exc:
        audit.update(status='HOLD_PROSPECTIVE_IMMUTABLE_CAPTURE_WRITE_FAILED',
                     error=type(exc).__name__+':'+str(exc)[:240])
        return [],audit


def run_v55_prospective_producer_pass(board, book_quotes, feature_rows, *,
                                      storage_client, bucket, now=None, log_func=None,
                                      bq_client=None, horizon_days=14):
    """Evaluate ONLY currently attested frozen live rules; persist genuine firings.

    Called by the existing train-job integration audit. Attested live rules
    and exact expert research rules write immutable prospective captures.
    Research captures cannot confer betting authority.
    """
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    audit={'status':'HOLD_NO_PROSPECTIVE_EVENTS','bet_authority':0,
           'original_events_persisted':0,'producer_executed':True,
           'historical_replay_promoted':False,'by_family':{}}
    events=[]
    try:
        produced,expert_audit=produce_v55_verified_expert_signals(
            board,book_quotes,storage_client=storage_client,bucket=bucket,
            now=at,log_func=log_func,bq_client=bq_client,horizon_days=horizon_days)
        events.extend(produced)
        audit['expert_producer']=expert_audit
    except Exception as exc:
        audit['expert_producer']={'status':'HOLD_PRODUCER_EXCEPTION',
           'error':type(exc).__name__+':'+str(exc)[:250]}
    try:
        qualified,lookup_audit=discover_v55_qualified_registry(storage_client,bucket,now=at)
    except Exception as exc:
        qualified=None;lookup_audit={'status':'HOLD_RULE_REGISTRY_LOOKUP','reason':type(exc).__name__+':'+str(exc)[:240]}
    audit['rule_registry']={'status':lookup_audit.get('status'),
        'selected_uri':lookup_audit.get('selected_uri'),
        'configured_uri':lookup_audit.get('configured_uri'),
        'qualified_rule_count':0 if (qualified or {}).get('historical_screen_only') else len((qualified or {}).get('rules') or {}),
        'executable_shadow_rule_count':len((qualified or {}).get('rules') or {}) if (qualified or {}).get('historical_screen_only') else 0,
        'historical_screen_only':bool((qualified or {}).get('historical_screen_only')),
        'validation_hold':lookup_audit.get('reason') if (qualified or {}).get('historical_screen_only') else (None if qualified else lookup_audit.get('reason') or lookup_audit.get('status')),
        'lookup':lookup_audit}
    if qualified is not None:
        try:
            miner,miner_audit=produce_v55_full_history_miner(
                board,feature_rows,qualified,storage_client=storage_client,
                bucket=bucket,now=at)
            events.extend(miner)
            audit['miner_producer']=miner_audit
        except Exception as exc:
            audit['miner_producer']={'status':'HOLD_MINER_PRODUCER_EXCEPTION',
                'error':type(exc).__name__+':'+str(exc)[:250]}
    else:
        audit['miner_producer']={'status':'HOLD_NO_ATTESTED_V5_FROZEN_RULES'}
    # Distinct capture references are mandatory. Never count a duplicated
    # system firing from two readers as another independent vote.
    refs=set();unique=[]
    for e in events:
        ref=s(e.get('signal_capture_ref'))
        if not ref or ref in refs:
            audit['invalid_or_duplicate_capture_refs']=audit.get('invalid_or_duplicate_capture_refs',0)+1
            continue
        refs.add(ref);unique.append(e)
    audit['original_events_persisted']=len(unique)
    audit['by_family']=dict(Counter(family(e.get('source_family')) for e in unique))
    if unique:audit['status']='PASS_ORIGINAL_PROSPECTIVE_CAPTURES_PERSISTED'
    elif (qualified or {}).get('historical_screen_only'):
        audit['status']=audit['miner_producer']['status']
    elif audit.get('rule_registry',{}).get('validation_hold'):
        audit['status']='HOLD_FROZEN_RULE_ATTESTATION_REQUIRED'
    elif audit['expert_producer'].get('status','').startswith('HOLD'):
        audit['status']='HOLD_EXPERT_PRODUCER'
    else:audit['status']='NO_CURRENT_VERIFIABLE_RULE_FIRINGS'
    return unique,audit


def _v55_r20_reference_capture_valid(ev):
    """Accept persisted PT/MR *research* captures, not executable proof."""
    if (ev.get('r18_unqualified_reference') is not True or ev.get('research_only') is not True
            or ev.get('research_reference_quote') is not True or ev.get('bet_authority') != 0
            or ev.get('qualification_level') != 'HISTORICAL_SCREEN_ONLY'
            or ev.get('original_event_created_prospectively') is not True
            or ev.get('prospective_evaluation_after_quote') is not True
            or len(s(ev.get('frozen_definition_sha256'))) != 64):return False
    source=s(ev.get('source_capture_ref')); fam=family(ev.get('source_family')); mk=market(ev.get('market'))
    side=s(ev.get('side')).upper(); sys=s(ev.get('system_id')); line=num(ev.get('line'))
    observed=clock(ev.get('signal_observed_at_utc')); quoted=clock(ev.get('quote_observed_at_utc'))
    if not observed or not quoted or not timedelta(0)<=observed-quoted<=V55_EXECUTION_QUOTE_MAX_AGE:return False
    if fam=='PREDICTION_TRACKER' and ev.get('producer')==V55_R18_PT_PRODUCER:
        if mk not in ('spreads','h2h') or side not in ('HOME','AWAY') or not source.startswith('gs://') or '/prediction_tracker/' not in source or not source.rsplit('#',1)[-1].isdigit():return False
        vals=ev.get('forecast_components') or {}; expected={'PI_RATE_BIAS','KEEPER','ESPN_FPI','MASSEY','SAGARIN_PREDICTOR'}
        if not isinstance(vals,dict) or set(vals)!=expected:return False
        available=[num(v) for v in vals.values() if num(v) is not None]; n=len(available)
        if n<3 or num(ev.get('available_component_count'))!=n:return False
        if sys!=('PT_CURRENT_FIVE_EQUAL_WEIGHT_DIRECTION_V1' if n==5 else 'PT_STABLE5_MIN3_AVAILABLE_SHADOW_DIRECTION_V1'):return False
        try:
            from ncaaf_v55_research import PT_STABLE_FIVE_SHADOW_SOURCES
            definition=sha((V55_R18_PT_PRODUCER,sys,sorted(PT_STABLE_FIVE_SHADOW_SOURCES.items()),mk,'CURRENT_QUOTE_POINT_DIRECTION'))
        except Exception:return False
        if ev['frozen_definition_sha256']!=definition:return False
        forecast=sum(available)/n; actual=num(ev.get('forecast_home_margin')); edge=num(ev.get('forecast_point_edge'))
        if actual is None or edge is None or abs(forecast-actual)>1e-5 or (mk=='spreads' and line is None):return False
        implied=(forecast if side=='HOME' else -forecast)+(line if mk=='spreads' else 0.)
        return implied>1e-7 and abs(implied-edge)<1e-5 and len(s(ev.get('pt_forecast_row_sha256')))==64
    if fam=='MARKET_RICH' and ev.get('producer')==V55_R18_MARKET_PRODUCER:
        if mk not in ('spreads','totals') or side not in (('HOME','AWAY') if mk=='spreads' else ('OVER','UNDER')):return False
        h=s(ev.get('model_artifact_sha256')); ref=num(ev.get('reference_line')); prob=num(ev.get('reference_probability'))
        return bool(sys=='MARKET_RICH_REFERENCE_'+mk.upper() and len(h)==64 and source.startswith('gs://') and source.endswith('#'+h)
            and ev.get('feature_vintage_certified') is False and ref is not None and line is not None
            and abs((-line if mk=='spreads' and side=='AWAY' else line)-ref)<1e-7 and prob is not None and .5<prob<=1
            and isinstance(ev.get('model_input_values'),dict) and bool(ev['model_input_values']) and isinstance(ev.get('missing_features'),list))
    return False


def read_recent_v55_prospective_captures(storage_client, bucket, *, now=None,
                                         hours=24, max_objects=300,
                                         include_reference_quotes=False):
    """Read actual immutable prospective captures, never retrospective events.

    A missing capture is missing evidence, not a synthetic no-fire. Only objects
    from the existing live producer prefix and exact capture references qualify.
    No GCS writes occur here.
    """
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    if at is None:raise ValueError('INVALID_CAPTURE_READ_TIME')
    from datetime import timedelta
    prefix='research/ncaaf/v55/live/prospective_events/'
    dates=sorted({(at-timedelta(days=i)).strftime('%Y%m%d') for i in range(2)})
    files=[]
    for day in dates:
        files.extend(storage_client.list_blobs(bucket,prefix=prefix+day+'/'))
    files=sorted((b for b in files if b.name.endswith('.jsonl')),
                 key=lambda b:b.name,reverse=True)[:max_objects]
    accepted=[];seen=set();holds=Counter();by_family=Counter()
    for blob in files:
        uri='gs://'+bucket+'/'+blob.name
        try:payload=blob.download_as_text()
        except Exception as exc:
            holds['CAPTURE_DOWNLOAD_'+type(exc).__name__]+=1;continue
        for line in payload.splitlines():
            if not line.strip():continue
            try:ev=json.loads(line)
            except (ValueError,TypeError):holds['INVALID_CAPTURE_JSON']+=1;continue
            if not isinstance(ev,dict):holds['INVALID_CAPTURE_ROW']+=1;continue
            fam=family(ev.get('source_family'))
            signal_time=clock(ev.get('signal_observed_at_utc'))
            quote_time=clock(ev.get('quote_observed_at_utc'))
            kickoff=clock(ev.get('kickoff_utc'))
            capture=s(ev.get('signal_capture_ref'))
            quote_ref=s(ev.get('quote_capture_ref'))
            ident=s(ev.get('capture_id'))
            reference_quote=(include_reference_quotes and
                ev.get('qualification_level')=='HISTORICAL_SCREEN_ONLY' and
                ev.get('bet_authority')==0 and (
                    (ev.get('producer')==V55_LIBRARY_MINER_PRODUCER and fam=='SYSTEM_MINER')
                    or (ev.get('producer')==V55_HISTORICAL_EXPERT_PRODUCER_TAG
                        and ev.get('research_reference_quote') is True
                        and ((fam,s(ev.get('system_id'))) in V55_EXPERT_REFERENCE_RULES
                             or (ev.get('r20_exact_builtin_research_rule') is True and fam=='BIG_AL' and s(ev.get('system_id')) in ('BigAl_CF1_Week2Home42Win','BigAl_CF2_LateSeasonRevengeDog','BigAl_CF3_Fade19PlusFavoriteUpsetLoss'))
                             or (ev.get('saved_directional_catalog') is True
                                 and ((fam=='BIG_AL' and s(ev.get('system_id')).startswith(
                                     ('BigAl_CF1_','BigAl_CF2_','BigAl_CF3_')))
                                      or (fam=='PATHI' and s(ev.get('system_id')) in
                                          V55_PATHI_MOVEMENT_RECIPE_IDS))))
                        and (fam!='PATHI' or num(ev.get('trigger_opening_spread')) is not None))))
            reference_quote=reference_quote or (include_reference_quotes and _v55_r20_reference_capture_valid(ev))
            if (fam not in BRAINS or not ident or capture!=uri+'#'+ident
                or not quote_ref or not truth(ev.get('direction_verified'))
                or not signal_time or not quote_time or not kickoff
                or not quote_time<=signal_time<=at<kickoff
                or (ev.get('research_reference_quote') is True and not reference_quote)
                or (not reference_quote and signal_time-quote_time>V55_EXECUTION_QUOTE_MAX_AGE)
                or (at-signal_time).total_seconds()>hours*3600
                or not s(ev.get('game_id')) or not s(ev.get('system_id'))):
                holds['INVALID_OR_EXPIRED_ORIGINAL_CAPTURE']+=1;continue
            if capture in seen:holds['DUPLICATE_CAPTURE_REF']+=1;continue
            seen.add(capture);accepted.append(ev);by_family[fam]+=1
    return accepted,{'status':'PASS' if accepted else 'NO_VALID_RECENT_PROSPECTIVE_EVENTS',
        'scanned_objects':len(files),'accepted_events':len(accepted),
        'by_family':dict(by_family),'rejected':dict(holds),
        'source':'IMMUTABLE_V55_LIVE_PROSPECTIVE_CAPTURES',
        'original_capture_only':True,'bet_authority':0}


def read_current_other_market_quotes(bq_client, board_rows, *, now=None,
                                     horizon_days=14, minutes=V55_EXECUTION_QUOTE_MAX_AGE_MINUTES):
    """Read and pair real NCAAF H2H/totals from the existing scanner table.

    Require exact normalized home and away and a compatible market kickoff.
    Returns quote_normal-compatible rows with no assumed outcomes or prices.
    """
    from google.cloud import bigquery
    from ncaaf_v55_board import _norm_team
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    if at is None:raise ValueError('INVALID_MARKET_READ_TIME')
    table='sharplogger.sharp_data.sharp_moves_master'
    fields={f.name for f in bq_client.get_table(table).schema}
    need={'Sport','Market','Game_Start','Home_Team_Norm','Away_Team_Norm',
          'Outcome','Value','Odds_Price','Bookmaker','Book','Snapshot_Timestamp'}
    if not need.issubset(fields):raise ValueError('OTHER_MARKETS_SOURCE_SCHEMA_MISSING:'+str(sorted(need-fields)))
    sql=f"""SELECT Market,Game_Start,Home_Team_Norm,Away_Team_Norm,Outcome,
            Value,Odds_Price,Bookmaker,Book,Snapshot_Timestamp
        FROM `{table}` WHERE UPPER(TRIM(CAST(Sport AS STRING)))='NCAAF'
        AND LOWER(TRIM(CAST(Market AS STRING))) IN ('h2h','moneyline','moneylines','totals','total')
        AND Game_Start > @now AND Game_Start <= TIMESTAMP_ADD(@now, INTERVAL @horizon DAY)
        AND Snapshot_Timestamp BETWEEN TIMESTAMP_SUB(@now, INTERVAL @minutes MINUTE) AND @now
        AND Snapshot_Timestamp < Game_Start
        AND SAFE_CAST(Odds_Price AS FLOAT64) IS NOT NULL"""
    cfg=bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter('now','TIMESTAMP',at),
        bigquery.ScalarQueryParameter('horizon','INT64',int(horizon_days)),
        bigquery.ScalarQueryParameter('minutes','INT64',int(minutes))])
    raw=[dict(r.items()) for r in bq_client.query(sql,job_config=cfg).result()]
    games={}
    for r in board_rows:
        gid=s(r.get('Game_ID') or r.get('game_id'))
        home=_norm_team(r.get('Home_Team') or r.get('Home'))
        away=_norm_team(r.get('Away_Team') or r.get('Away'))
        kick=clock(r.get('Game_Start_UTC'))
        if gid and home and away and home!=away and kick and kick>at:
            games[(home,away, gid)]=kick
    candidates=defaultdict(list);holds=Counter()
    for r in raw:
        home=_norm_team(r.get('Home_Team_Norm'));away=_norm_team(r.get('Away_Team_Norm'))
        kick=clock(r.get('Game_Start'));stamp=clock(r.get('Snapshot_Timestamp'))
        if not kick or not stamp or stamp>at or stamp>=kick:
            holds['INVALID_MARKET_CAPTURE_TIME']+=1;continue
        matches=[(gid,cfbd_kick) for (h,a,gid),cfbd_kick in games.items()
                 if (h,a)==(home,away) and abs((kick-cfbd_kick).total_seconds())<=3600]
        if len(matches)!=1:holds['NO_UNIQUE_CFBD_FIXTURE_MATCH']+=1;continue
        gid,cfbd_kick=matches[0]
        m=market(r.get('Market'))
        if m in ('moneylines','money_line'):m='h2h'
        if m not in ('h2h','totals'):holds['UNSUPPORTED_MARKET']+=1;continue
        outcome=s(r.get('Outcome')).upper()
        side=('HOME' if _norm_team(r.get('Outcome'))==home else
              'AWAY' if _norm_team(r.get('Outcome'))==away else '') if m=='h2h' else (
              'OVER' if outcome.startswith('OVER') else 'UNDER' if outcome.startswith('UNDER') else '')
        book=s(r.get('Bookmaker') or r.get('Book')).lower()
        odds=num(r.get('Odds_Price'))
        ln=num(r.get('Value')) if m=='totals' else None
        if (not side or not book or profit(odds) is None
            or (m=='totals' and (ln is None or ln*2!=round(ln*2)))):
            holds['INVALID_MARKET_SIDE_LINE_OR_ODDS']+=1;continue
        line_key=ln if m=='totals' else None
        candidates[(gid,m,book,line_key)].append({
            'game_id':gid,'market':m,'side':side,'book':book,'line':ln,'odds':odds,
            'kickoff_utc':cfbd_kick.isoformat(),
            'quote_observed_at_utc':stamp.isoformat(),'_timestamp':stamp,
            'paired_source_verified':True,
            'quote_capture_ref':'bq://'+table+'#'+sha((gid,m,book,side,ln,stamp.isoformat(),odds))})
    result=[]
    for key,items in candidates.items():
        best={}
        for item in sorted(items,key=lambda x:x['_timestamp'],reverse=True):
            best.setdefault(item['side'],item)
        expected={'OVER','UNDER'} if key[1]=='totals' else {'HOME','AWAY'}
        if set(best)!=expected:
            holds['MISSING_OPPOSITE_SIDE']+=1;continue
        a,b=(best[x] for x in sorted(expected))
        if abs((a['_timestamp']-b['_timestamp']).total_seconds())>120:
            holds['PAIR_SNAPSHOT_MISMATCH']+=1;continue
        for item in (a,b):
            item.pop('_timestamp');result.append(item)
    return result,{'status':'PASS' if result else 'NO_VERIFIED_OTHER_MARKET_QUOTES',
        'read_source_rows':len(raw),'paired_quote_rows':len(result),
        'market_counts':dict(Counter(x['market'] for x in result)),
        'holds':dict(holds),'bet_authority':0}


def _v55_historical_training_lines(bq, games, native_ids, team_map):
    """Read explicitly labeled historical line references from the training view."""
    table='sharplogger.sharp_data.ncaaf_historical_core_training_vw'
    fields={f.name for f in bq.get_table(table).schema}
    id_fields=[c for c in ('Source_Game_ID','Game_Key','Game_ID') if c in fields]
    groups={
        'opening_total':('Consensus_Open_Total','Opening_Total'),
        'closing_spread':('Consensus_Close_Spread_Audit','Consensus_Close_Spread','Closing_Spread'),
        'closing_total':('Consensus_Close_Total_Audit','Consensus_Close_Total','Closing_Total'),
    }
    line_fields=[c for columns in groups.values() for c in columns if c in fields]
    team_fields=['Canonical_Team_Norm','Opponent_Canonical_Team_Norm']
    if not id_fields or not line_fields or not {'Season',*team_fields}<=fields:
        return {},{'status':'HISTORICAL_TRAINING_LINE_COLUMNS_UNAVAILABLE','source':table}
    columns=','.join(f'`{c}`' for c in ['Season',*id_fields,*line_fields,*team_fields])
    rows=bq.query(f'SELECT {columns} FROM `{table}` '
                  'WHERE SAFE_CAST(Season AS INT64) BETWEEN 2013 AND 2025').result()
    seen=defaultdict(set)
    for row in rows:
        year=num(row['Season'])
        if year is None or year!=int(year):
            continue
        year=int(year)
        candidates=set()
        for c in id_fields:
            raw=_v55_live_id(row[c])
            if (year,raw) in games:
                candidates.add(raw)
            if resolved:=native_ids.get((year,raw)):
                candidates.add(resolved)
        if len(candidates)!=1:
            continue
        game=(year,next(iter(candidates)))
        if games[game].get('role_verification_status')!='HOME_AWAY_VERIFIED':
            continue
        names=[_v55_cfbd_school_key(row[c]) for c in team_fields]
        sides=team_map[game]
        roles=[]
        for key in names:
            matches=[s(entry.get('is_home_verified')) for name,entry in sides.items()
                     if key and key in {_v55_cfbd_school_key(name),_v55_cfbd_school_key(entry.get('source_team_label'))}]
            roles.append(matches[0] if len(matches)==1 else '')
        if set(roles)!={'0','1'}:
            continue
        for kind,columns in groups.items():
            line=next((v for c in columns if c in fields and (v:=num(row[c])) is not None),None)
            if line is None:
                continue
            if kind=='closing_spread':
                # Use the home-side row, whose spread uses the same sign
                # convention as Opening_Spread in this view.
                if roles[0]=='1' and abs(line)<=100:
                    seen[(kind,game)].add(line)
            elif 1<=line<=150:
                seen[(kind,game)].add(line)
    lines=defaultdict(dict)
    for (kind,game),values in seen.items():
        if len(values)==1:
            lines[kind][game]=next(iter(values))
    return dict(lines),{'status':'HISTORICAL_TRAINING_LINES_READ' if lines else 'NO_MATCHED_HISTORICAL_TRAINING_LINES',
                        'source':table,'games_by_line':{k:len(v) for k,v in lines.items()},
                        'conflicting_games_by_line':dict(Counter(k for (k,_),v in seen.items() if len(v)>1))}


def _v55_historical_grade_references(bq, canonical, games, native_ids, team_map, markets):
    """Load outcome references without using fallback prices as rule inputs."""
    import ncaaf_v55_research as research

    sources={}
    refs={'spreads':{},'totals':{}}
    training={}
    if bq is None or not set(refs)&markets:
        return training,refs,sources
    try:
        training,sources['training_lines']=_v55_historical_training_lines(bq,games,native_ids,team_map)
    except Exception as exc:
        sources['training_lines']={'status':'HOLD_HISTORICAL_TRAINING_LINES','error':str(exc)[:200]}
    manifest,sides,audit=canonical
    read_args={'client':bq,'canonical_manifest':manifest,'canonical_sides':sides,'canonical_audit':audit}
    try:
        rows,sources['pregame_snapshots']=research.ml_historical_market_rows(**read_args)
        for row in rows:
            game=(row['season'],str(row['game_id']))
            for mkt,field,low,high in (('spreads','spread_home_line',-100,100),('totals','total_over_line',1,150)):
                line=num(row.get(field))
                if mkt in markets and game in games and line is not None and low<=line<=high:
                    refs[mkt][game]=(line,'HISTORICAL_PREGAME_SNAPSHOT')
    except Exception as exc:
        sources['pregame_snapshots']={'status':'HOLD_HISTORICAL_PREGAME_SNAPSHOTS','error':str(exc)[:200]}
    for mkt,kind in (('spreads','closing_spread'),('totals','closing_total')):
        if mkt in markets:
            for game,line in training.get(kind,{}).items():
                refs[mkt].setdefault(game,(line,'HISTORICAL_CLOSING_REFERENCE'))
    if 'totals' in markets:
        try:
            rows,sources['archived_totals']=research.ml_archived_reference_line_rows(**read_args)
            archived={}
            for row in rows:
                game=(row['season'],str(row['game_id']))
                line=num(row.get('total_over_line_research'))
                if game in games and line is not None and 1<=line<=150:
                    archived[game]=line
                    refs['totals'].setdefault(game,(line,'ARCHIVED_PROVIDER_TOTAL'))
            # Retain the reference basis of already saved totals grades.
            training['saved_total']=archived
        except Exception as exc:
            sources['archived_totals']={'status':'HOLD_ARCHIVED_TOTALS','error':str(exc)[:200]}
    return training,refs,sources


def _v55_replay_miner_history(bq, games, team_map, rules, evaluate_atoms, grades, conflicts,
                              open_totals, grade_refs):
    """Fill game-level gaps using exact frozen rules and the live home-side inputs."""
    import numpy as np
    import pandas as pd
    from ncaaf_v55_research import grade

    coverage=Counter()
    # The original Miner warehouse includes shifted pregame priors alongside
    # final stats. Select only prior columns, with the same field names as live.
    tables=('sharplogger.sharp_data.ncaaf_cfbd_miner_features_postgame_v1',
            'sharplogger.sharp_data.ncaaf_cfbd_archive_research_v1')
    source_audits={}
    by_game={}
    for table in tables:
        try:
            fields={f.name:f.field_type.upper() for f in bq.get_table(table).schema}
            required={'Game_ID','Game_Date','Team_Key'}
            columns=sorted(c for c,t in fields.items()
                           if (c.startswith('CFBD_') and c.endswith('_Prior') or c in V55_MINER_PREGAME_FIELDS
                               or c in V55_MINER_MATCHUP_INPUTS or c in V55_MINER_ADDITIONAL_PRIORS)
                           and t in ('FLOAT','FLOAT64','INTEGER','INT64','NUMERIC','BIGNUMERIC','BOOLEAN','BOOL'))
            if not required<=fields.keys() or not columns:
                source_audits[table]={'status':'HISTORICAL_PRIOR_COLUMNS_UNAVAILABLE'}
                continue
            selected=','.join(f'`{c}`' for c in sorted(required)+[c for c in ('Season','Week') if c in fields]+columns)
            year_sql='SAFE_CAST(Season AS INT64)' if 'Season' in fields else 'EXTRACT(YEAR FROM Game_Date)'
            rows=bq.query(f'SELECT {selected} FROM `{table}` '
                          f'WHERE {year_sql} BETWEEN 2013 AND 2025').result()
            observed={}
            duplicate_conflicts=set()
            for rr in rows:
                row=dict(rr.items())
                year=num(row.get('Season') if 'Season' in fields else s(row['Game_Date'])[:4])
                if year is None or year!=int(year):
                    continue
                game=(int(year),_v55_live_id(row['Game_ID']))
                fixture=games.get(game)
                if not fixture or fixture.get('role_verification_status')!='HOME_AWAY_VERIFIED':
                    continue
                if s(row['Game_Date'])[:10]!=s(fixture.get('game_date'))[:10]:
                    coverage['CANONICAL_GAME_DATE_MISMATCH']+=1
                    continue
                sides=team_map[game]
                key=_v55_cfbd_school_key(row['Team_Key'])
                matches=[name for name,side in sides.items() if key and key in {
                    _v55_cfbd_school_key(name),_v55_cfbd_school_key(side.get('source_team_label'))}]
                if len(matches)!=1 or s(sides[matches[0]].get('is_home_verified'))!='1':
                    continue
                values={c:v for c in columns if (v:=num(row.get(c))) is not None}
                if not values:
                    continue
                if 'Week' in row and (week:=num(row['Week'])) is not None:
                    values['Week']=week
                if game in observed and observed[game]!=values:
                    duplicate_conflicts.add(game)
                observed[game]=values
            for game,values in observed.items():
                if game not in duplicate_conflicts:
                    # Keep the original research source's value when both
                    # warehouses supply the same prior. Fill only absent cells.
                    by_game[game]={**values,**by_game.get(game,{})}
            source_audits[table]={'status':'HISTORICAL_PRIORS_READ','matched_home_games':len(observed)-len(duplicate_conflicts),
                                  'conflicting_home_games':len(duplicate_conflicts)}
        except Exception as exc:
            source_audits[table]={'status':'HOLD_HISTORICAL_PRIOR_SOURCE',
                                  'error':type(exc).__name__+':'+str(exc)[:200]}

    inputs=[]
    results=[]
    for game,fixture in sorted(games.items()):
        year,gid=game
        if not 2013<=year<=2025 or fixture.get('role_verification_status')!='HOME_AWAY_VERIFIED':
            continue
        sides=team_map[game]
        home=[(k,r) for k,r in sides.items() if s(r.get('is_home_verified'))=='1']
        away=[(k,r) for k,r in sides.items() if s(r.get('is_home_verified'))=='0']
        if len(home)!=1 or len(away)!=1:
            continue
        hk,hr=home[0];ak,ar=away[0]
        h,a=num(hr.get('team_score')),num(ar.get('team_score'))
        if (h is None or a is None or h<0 or a<0 or h!=int(h) or a!=int(a)
                or h==a or h!=num(ar.get('opponent_score')) or a!=num(hr.get('opponent_score'))):
            coverage['CANONICAL_FINAL_SCORE_UNAVAILABLE']+=1
            continue
        spread=num(hr.get('retrospective_open_spread'))
        mirror=num(ar.get('retrospective_open_spread'))
        if spread is not None and (abs(spread)>100 or (mirror is not None and abs(spread+mirror)>1e-7)):
            spread=None
        total=open_totals.get(game)
        inputs.append({**by_game.get(game,{}),'Season':year,'Game_Start':fixture.get('game_date'),
                       'Team_Norm':hr.get('source_team_label') or hk,'Opponent_Norm':ar.get('source_team_label') or ak})
        results.append((game,hk,ak,h,a,spread,total))

    additions={origin:{} for origin in rules}
    rule_audit={}
    if inputs:
        frame=pd.DataFrame(inputs)
        for mkt in {origin[2] for origin in rules}:
            # These are original opening lines. A later or untimed quote may
            # not stand in for the opener or imply opening-to-current movement.
            source=frame.assign(Opening_Spread=[r[5] for r in results],
                                Opening_Total=[r[6] for r in results])
            atoms={row['name']:row['mask'] for row in evaluate_atoms(
                source.dropna(axis=1,how='all'),for_live=True,market=mkt,enforce_support_floor=False)}
            for origin,rule in rules.items():
                if origin[2]!=mkt:
                    continue
                absent=sorted(set(rule['atoms'])-atoms.keys())
                stats={'missing_atoms':absent,'rule_fires':0,'missing_result_line':0,
                       'already_graded':0,'excluded_conflicts':0,'added_games_by_season':Counter(),
                       'added_games_by_line_source':Counter(),'fallback_grades_by_season':Counter()}
                rule_audit[origin[1]]=stats
                if absent:
                    continue
                mask=np.logical_and.reduce([atoms[name] for name in rule['atoms']])
                stats['rule_fires']=int(mask.sum())
                on=rule['direction']=='PLAY_ON'
                for idx in np.flatnonzero(mask):
                    game,hk,ak,h,a,spread,total=results[idx]
                    if (origin,game) in conflicts:
                        stats['excluded_conflicts']+=1
                        continue
                    if game in grades[origin]:
                        stats['already_graded']+=1
                        continue
                    side=('OVER' if on else 'UNDER') if mkt=='totals' else ('HOME' if on else 'AWAY')
                    line=total if mkt=='totals' else spread
                    line_source='HISTORICAL_OPENING_REFERENCE'
                    if mkt=='h2h':
                        line,line_source=None,'FINAL_SCORE'
                    elif line is None:
                        line,line_source=grade_refs[mkt].get(game,(None,''))
                    if mkt=='spreads' and not on and line is not None:
                        line=-line
                    outcome=grade(mkt,side,line,h,a)
                    if not outcome:
                        stats['missing_result_line']+=1
                        continue
                    target=side if mkt=='totals' else hk if on else ak
                    additions[origin][game]=(target,outcome)
                    stats['added_games_by_season'][str(game[0])]+=1
                    stats['added_games_by_line_source'][line_source]+=1
                    if line_source not in ('HISTORICAL_OPENING_REFERENCE','FINAL_SCORE'):
                        stats['fallback_grades_by_season'][str(game[0])]+=1
    added=sum(map(len,additions.values()))
    return additions,{'status':'HISTORICAL_GAME_GRADES_ADDED' if added else 'NO_ADDITIONAL_HISTORICAL_GAME_GRADES',
                      'eligible_final_games_by_season':dict(Counter(str(row[0][0]) for row in results)),
                      'matched_prior_games_by_season':dict(Counter(str(year) for year,_ in by_game)),
                      'added_system_games':added,'by_rule':rule_audit,'historical_priors':source_audits,
                      'holds':dict(coverage),
                      'history_type':'FIXED_RULE_RETROSPECTIVE_HOME_PERSPECTIVE','bet_authority':0}


def grade_v55_live_picks_from_history(gcs, bucket, signals, verified_quotes, *,
                                       bq_client=None):
    """Price captured systems from saved grades and fixed-rule historical replay."""
    import ncaaf_v55_research as research

    def quote_key(row):
        return (str(row.get('game_id') or ''), market(row.get('market')),
                str(row.get('book') or '').lower(), str(row.get('side') or '').upper(),
                num(row.get('line')), num(row.get('odds')),
                clock(row.get('quote_observed_at_utc')),
                clock(row.get('kickoff_utc')))

    current_quotes={quote_key(row) for row in verified_quotes}
    picks={}
    dependencies={}
    quote_sides={}
    miner_definitions=defaultdict(set)
    for event in signals:
        if event.get('producer')==V55_RECOVERED_MARKET_PRODUCER:
            continue
        key=quote_key(event)
        origin=(family(event.get('source_family')),
                str(event.get('system_id') or ''),key[1])
        pick=(origin,key)
        observed=clock(event.get('signal_observed_at_utc'))
        if (key not in current_quotes or origin[0] not in BRAINS or not origin[1]
                or not observed or not key[6] or not key[7] or observed>=key[7]
                or not truth(event.get('direction_verified'))
                or not (event.get('signal_capture_ref') or event.get('source_capture_ref'))):
            continue
        if pick not in picks or observed<picks[pick]:
            picks[pick]=observed
        if event.get('producer')==V55_LIBRARY_MINER_PRODUCER and origin[0]=='SYSTEM_MINER':
            miner_definitions[origin].add((s(event.get('rule_registry_sha256')),
                                          s(event.get('frozen_definition_sha256'))))
        dependencies.setdefault(pick,set()).add(
            str(event.get('independence_group') or event.get('evidence_family_key') or ''))
        quote_sides.setdefault((key[0], key[1]),set()).add(key[3])
    if not picks:
        return {'status':'NO_CURRENT_CAPTURED_PICKS_WITH_EXACT_VERIFIED_QUOTE','picks':[]}

    root=f'gs://{bucket}/research/ncaaf/v55/'
    canonical=root+'canonical_stage1/v5_2/'
    history_uri=root+'two_engine_roi/frozen_brain_canonical_events_latest.jsonl'
    manifest,sides,audit=(research._obj_bytes(canonical+name,gcs) for name in (
        'historical_cfbd_game_manifest_v5.csv','historical_cfbd_game_sides_v5.csv',
        'stage1_canonical_ledger_v5_audit.json'))
    _,games,native_ids,team_map,_=research._checked_canonical(manifest,sides,audit)
    origins={origin for origin,_ in picks}
    grades={origin:{} for origin in origins}
    conflicts=set()
    training_lines,grade_refs,grade_sources=_v55_historical_grade_references(
        bq_client,(manifest,sides,audit),games,native_ids,team_map,{origin[2] for origin in origins})
    opening_totals=training_lines.get('opening_total',{})
    saved_totals=training_lines.get('saved_total',{})
    saved_line_fallbacks={}
    history=research._obj_bytes(history_uri,gcs)
    for raw in history.splitlines():
        if not raw.strip():
            continue
        row=json.loads(raw)
        origin=(row.get('brain'),row.get('system_id'),row.get('market'))
        if origin not in origins:
            continue
        year=int(row['season'])
        game=(year,str(row['cfbd_game_id']))
        # The Stage 1 historical ledger is a retrospective source. Any future
        # 2026 extension needs a verified final-availability time per game.
        if not 2013<=year<=2025 or game not in games:
            continue
        selected=row.get('target')
        game_sides=team_map.get(game,{})
        line_source=None
        if origin[2]=='totals':
            side=next(iter(game_sides.values()),{})
            line=saved_totals.get(game,opening_totals.get(game))
            if line is None:
                line,line_source=grade_refs['totals'].get(game,(None,None))
            outcome=research.grade('totals',selected,line,
                                  side.get('team_score'),side.get('opponent_score'))
        else:
            side=game_sides.get(selected,{})
            line=num(side.get('retrospective_open_spread')) if origin[2]=='spreads' else None
            if origin[2]=='spreads' and line is None and s(side.get('is_home_verified')) in ('0','1'):
                line,line_source=grade_refs['spreads'].get(game,(None,None))
                if line is not None and s(side.get('is_home_verified'))=='0':
                    line=-line
            outcome=research.grade(origin[2],'HOME',line,side.get('team_score'),
                                  side.get('opponent_score'))
        if not outcome:
            continue
        entry=(selected,outcome)
        if game in grades[origin] and grades[origin][game]!=entry:
            conflicts.add((origin,game))
        grades[origin][game]=entry
        if line_source:
            saved_line_fallbacks[(origin,game)]=line_source

    replay={'status':'NO_CURRENT_MINER_LIBRARY_PICKS','bet_authority':0}
    reconstructed={}
    if miner_definitions:
        replay['status']='HOLD_NO_HISTORICAL_WAREHOUSE_CLIENT'
        if bq_client is not None:
            try:
                library,_,uri,digest,evaluate_atoms=_v55_published_miner_library(gcs,bucket)
                rules={}
                for rule in library:
                    origin=('SYSTEM_MINER',rule['rule_id'],rule['market'])
                    expected=(digest,sha((digest,rule['rule_id'])))
                    if miner_definitions.get(origin)=={expected}:
                        rules[origin]=rule
                replay={'status':'NO_EXACT_FROZEN_LIBRARY_MATCH','bet_authority':0}
                if rules:
                    reconstructed,replay=_v55_replay_miner_history(
                        bq_client,games,team_map,rules,evaluate_atoms,grades,conflicts,opening_totals,grade_refs)
                replay.update(library_uri=uri,library_sha256=digest,matched_rule_count=len(rules),
                              unmatched_rule_ids=sorted(origin[1] for origin in miner_definitions.keys()-rules.keys()))
            except Exception as exc:
                replay={'status':'HOLD_FROZEN_RULE_HISTORICAL_SCORING',
                        'error':type(exc).__name__+':'+str(exc)[:240],'bet_authority':0}

    # The next-season captures use the same frozen IDs as the archive. Only an
    # independently observed final timestamp can make one eligible at pick time.
    extension_uri=os.getenv('NCAAF_V55_GRADED_2026_EVENTS_URI','').strip()
    extension={origin:{} for origin in origins}
    extension_conflicts=set()
    extension_status='NOT_CONFIGURED'
    if extension_uri:
        for row in read_rows(extension_uri):
            origin=(family(row.get('source_family')),str(row.get('system_id') or ''),
                    market(row.get('market')))
            gid=_v55_live_id(row.get('cfbd_game_id') or row.get('game_id'))
            kick=clock(row.get('kickoff_utc'))
            observed=clock(row.get('signal_observed_at_utc'))
            quoted=clock(row.get('quote_observed_at_utc'))
            final=clock(row.get('final_observed_at_utc'))
            side=str(row.get('side') or '').upper()
            if (origin not in origins or str(row.get('season'))!='2026' or not gid
                    or not all((kick,observed,quoted,final)) or max(observed,quoted)>=kick or kick>=final
                    or not all(row.get(k) is True for k in (
                        'original_pregame_signal_verified','original_pregame_quote_verified','final_score_verified'))
                    or not all(row.get(k) for k in ('signal_capture_ref','quote_capture_ref','final_score_ref'))):
                continue
            target=side if origin[2]=='totals' else str(row.get('selected_team_key') or '').strip()
            outcome=research.grade(origin[2],side,row.get('line'),row.get('home_score'),row.get('away_score'))
            if not target or not outcome:
                continue
            entry=(target,outcome,final)
            existing=extension[origin].get(gid)
            if existing and existing[:2]!=entry[:2]:
                extension_conflicts.add((origin,gid))
            if existing is None or final<existing[2]:
                extension[origin][gid]=entry
        extension_status='SOURCE_READ'

    def summarize(history_by_game):
        counts={}
        for year,_ in history_by_game:
            counts.setdefault(str(year),Counter())
        for (year,_),(_,outcome) in history_by_game.items():
            counts[str(year)][outcome]+=1
        yearly={year:{'wins':c['WIN'],'losses':c['LOSS'],'pushes':c['PUSH']}
                for year,c in sorted(counts.items())}
        screen=v55_full_history_statistical_screen(yearly,last_season=2026)
        wins,losses=screen['wins'],screen['losses']
        return {'by_season':yearly,'wins':wins,'losses':losses,
            'pushes':sum(c['pushes'] for c in yearly.values()),
            'cover_rate_excluding_pushes':wins/(wins+losses) if wins+losses else None,
            'stability_posterior_above_50pct':screen['posterior_prob'],
            'stability_pass':screen['pass']}

    for origin,history_by_game in grades.items():
        for game in list(history_by_game):
            if (origin,game) in conflicts:
                del history_by_game[game]

    def asof_grades(origin, observed, current_gid):
        return {**grades[origin],**reconstructed.get(origin,{}),**{
            (2026,gid):(target,outcome) for gid,(target,outcome,final) in extension[origin].items()
            if gid!=current_gid and final<=observed and (origin,gid) not in extension_conflicts}}

    def price_evidence(evidence, odds):
        gain=profit(odds)
        n=evidence['wins']+evidence['losses']+evidence['pushes']
        return ((evidence['wins']*gain-evidence['losses'])/n
                if n and gain is not None else None)

    result=[]
    for (origin,key),observed in sorted(picks.items(),key=lambda item:str(item[0])):
        gid,market_name,book,side,line,odds,quoted,_=key
        evidence=summarize(asof_grades(origin,observed,gid))
        season_2026=evidence['by_season'].get('2026',{})
        gain=profit(odds)
        rate=evidence['cover_rate_excluding_pushes']
        ev=price_evidence(evidence,odds)
        result.append({'game_id':gid,'market':market_name,'side':side,'book':book,
            'line':line,'odds':odds,'source_family':origin[0],'system_id':origin[1],
            'observed_at_utc':observed.isoformat(),'quote_observed_at_utc':quoted.isoformat(),
            'break_even_excluding_pushes':1/(1+gain) if gain is not None else None,
            'historical_cover_rate':rate,'estimated_ev_per_unit':ev,
            'history':evidence,'grade_status':'GRADED' if ev is not None else 'NO_MATCHED_HISTORICAL_GRADES',
            'saved_historical_games':len(grades[origin]),
            'reconstructed_historical_games':len(reconstructed.get(origin,{})),
            'eligible_2026_historical_games':sum(season_2026.values()),
            'bet_authority':0})
    # Exact independent pairwise cross-brain research intersections. Multiple
    # same-family systems do not invalidate an otherwise independent pair.
    from itertools import combinations as choose_pairs
    combination_truncated=0
    combination_limit=50000
    by_quote=defaultdict(list)
    for origin,key in picks:
        by_quote[key].append(origin)
    combinations=[]
    for key,origins_at_quote in by_quote.items():
        gid,market_name,book,side,line,odds,quoted,_=key
        from itertools import product
        groups=defaultdict(list)
        for origin in sorted(set(origins_at_quote)):
            d=dependencies[(origin,key)]
            if len(d)==1 and '' not in d:groups[origin[0]].append(origin)
        subsets=(components for n in range(2,len(groups)+1)
                 for families in choose_pairs(sorted(groups),n)
                 for components in product(*(groups[f] for f in families)))
        for components in subsets:
            dep=[dependencies[(origin,key)] for origin in components]
            if len(set().union(*dep))!=len(components):continue
            if len(combinations)>=combination_limit:
                combination_truncated+=1;break
            observed=max(picks[(origin,key)] for origin in components)
            histories=[asof_grades(origin,observed,gid) for origin in components]
            first,*rest=sorted(histories,key=len)
            shared={game:entry for game,entry in first.items() if all(h.get(game)==entry for h in rest)}
            evidence=summarize(shared)
            combinations.append({'game_id':gid,'market':market_name,'book':book,'side':side,
                'line':line,'odds':odds,'quote_observed_at_utc':quoted.isoformat(),
                'components':components,'history':evidence,
                'conflicting_current_sides':len(quote_sides[(gid,market_name)])!=1,
                'research_only':True,'estimated_ev_per_unit':price_evidence(evidence,odds),'bet_authority':0})
    graded_picks=sum(row['grade_status']=='GRADED' for row in result)
    family_coverage={fam:{'exact_current_picks':sum(r['source_family']==fam for r in result),
                          'graded_current_picks':sum(r['source_family']==fam and r['grade_status']=='GRADED'
                                                     for r in result)} for fam in sorted(BRAINS)}
    return {'status':('GRADED_AVAILABLE_CANONICAL_HISTORY' if graded_picks
                      else 'HOLD_NO_MATCHED_HISTORICAL_GRADES'),
            'graded_picks':graded_picks,'history_uri':history_uri,
            'history_sha256':hashlib.sha256(history).hexdigest(),
            'requested_seasons':list(range(2013,2027)),
            'canonical_archive_seasons':sorted({year for year,_ in games}),
            '2026_status':extension_status,'2026_source':extension_uri or None,
            '2026_source_matched_system_games':sum(len(rows) for rows in extension.values()),
            '2026_conflicting_system_games_excluded':len(extension_conflicts),
            'fixed_rule_history':replay,
            'historical_totals_source':grade_sources.get('archived_totals',{}),
            'historical_grade_line_sources':grade_sources,
            'saved_historical_grades_using_fallback':dict(Counter(
                source for key,source in saved_line_fallbacks.items() if key not in conflicts)),
            'exact_combinations':combinations,
            'combination_order_counts':dict(Counter(str(len(c['components'])) for c in combinations)),
            'combination_truncated_quote_groups':combination_truncated,
            'combination_limit':combination_limit,
            'by_family':family_coverage,
            'conflicting_system_game_grades_excluded':len(conflicts),
            'picks':result,'bet_authority':0}


def evaluate_v55_grade_handoff(board, signals, registry, grades, *, extra_quotes=None,
                               now=None, allow_authority=False):
    """Run the existing authority evaluator and reconcile its decisions to graded picks."""
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    rows,audit=evaluate(board,signals,registry,extra_quotes=extra_quotes,now=at,
                        allow_authority=allow_authority)
    def price_key(row, *, candidate=False):
        return (s(row.get('game_id')),market(row.get('market')),s(row.get('side')).upper(),
                s(row.get('price_book' if candidate else 'book')).lower(),
                num(row.get('price_spread' if candidate else 'line')),
                num(row.get('price_odds' if candidate else 'odds')),
                clock(row.get('quote_utc' if candidate else 'quote_observed_at_utc')))

    candidates={}
    for row in rows:
        for candidate in json.loads(row['V55_Unified_Candidates_JSON']):
            for component in candidate['system_ids']:
                candidates[(component,price_key(candidate,candidate=True))]=candidate
    event_types=defaultdict(set)
    for event in signals:
        component=family(event.get('source_family'))+'|'+s(event.get('system_id'))
        event_types[(component,price_key(event))].add(
            event.get('producer') in (V55_LIBRARY_MINER_PRODUCER,V55_RECOVERED_MARKET_PRODUCER,
                                      V55_HISTORICAL_EXPERT_PRODUCER_TAG)
            or event.get('qualification_level')=='HISTORICAL_SCREEN_ONLY')
    by_family=defaultdict(Counter)
    traced=[]
    for pick in (grades or {}).get('picks',[]):
        fam=pick['source_family'];sid=pick['system_id']
        component=fam+'|'+sid
        key=price_key(pick)
        cand=candidates.get((component,key))
        if cand:
            if cand['certificate_id'] and component not in cand['qualified_family_keys']:
                decision='COMPONENT_NOT_IN_MATCHED_CERTIFICATE'
            else:
                decision=cand['status']
        elif event_types.get((component,key))=={True}:
            decision='SHADOW_ONLY_ORIGINAL_CAPTURE'
        elif not key[-1] or not timedelta(0)<=at-key[-1]<=V55_EXECUTION_QUOTE_MAX_AGE:
            decision='EXECUTION_QUOTE_OUTSIDE_FRESHNESS_WINDOW'
        else:
            decision='NO_EXACT_AUTHORITY_CANDIDATE'
        counts=by_family[fam]
        counts['traced_picks']+=1
        if pick.get('grade_status')=='GRADED':
            counts['graded_picks']+=1
        if (pick.get('history') or {}).get('stability_pass') and (num(pick.get('estimated_ev_per_unit')) or 0)>0:
            counts['historical_screen_and_positive_estimated_ev']+=1
        counts[decision]+=1
        traced.append({**{k:pick[k] for k in ('game_id','source_family','system_id','market','side','book',
                                             'line','odds','quote_observed_at_utc','grade_status')},
                       'authority_status':decision,
                       'certificate_id':cand['certificate_id'] if cand
                       and component in cand['qualified_family_keys'] else None})
    audit['graded_pick_authority_handoff']={
        'status':'AUTHORITY_EVALUATOR_RAN',
        'authority_enabled_for_call':allow_authority,
        'registry_status':(registry or {}).get('status') if isinstance(registry,dict) else None,
        'validated_certificates':audit['v55_validated_edge_certificates'],
        'authority_candidates':audit['v55_candidate_rows'],
        'authorized_bets':audit['v55_authorized_bet_rows'],
        'authority_signal_rejections':audit['v55_live_signal_rejections'],
        'by_family':{fam:dict(by_family[fam]) for fam in sorted(BRAINS)},
        'picks':traced}
    return rows,audit


def v55_reconcile_seven_brain_captures(events, *, now=None):
    """R13 capture-level reconciliation; no qualification or authority promotion."""
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    if at is None:raise ValueError('INVALID_RECONCILIATION_TIME')
    accepted=[]; seen=set(); refs=set(); counts=Counter(); games=defaultdict(set); holds=Counter()
    for e in events:
        if not isinstance(e,dict):holds['INVALID_EVENT']+=1;continue
        f=family(e.get('source_family') or e.get('Source_Family'))
        gid=s(e.get('game_id') or e.get('Game_ID'))
        sid=s(e.get('system_id') or e.get('Signal_Family') or e.get('Rule_ID'))
        ref=s(e.get('signal_capture_ref') or e.get('source_capture_ref') or e.get('original_capture_id'))
        observed=clock(e.get('signal_observed_at_utc') or e.get('Observed_At_UTC'))
        kick=clock(e.get('kickoff_utc') or e.get('Game_Start_UTC'))
        if f not in BRAINS or not gid or not sid or not ref or not observed or not kick or not observed<=at<kick or not truth(e.get('direction_verified',e.get('Direction_Verified'))):
            holds['MISSING_OR_INVALID_CURRENT_CAPTURE']+=1;continue
        key=(f,sid,gid,market(e.get('market') or e.get('Market')),s(e.get('side') or e.get('Signal_Side')).upper(),s(e.get('book') or e.get('Observed_Book')).lower(),num(e.get('line',e.get('Observed_Spread'))),num(e.get('odds')),clock(e.get('quote_observed_at_utc') or e.get('Observed_Quote_UTC')),s(e.get('frozen_definition_sha256') or e.get('Rule_Definition_SHA256')))
        if key in seen or ref in refs:holds['DUPLICATE_CAPTURE']+=1;continue
        seen.add(key);refs.add(ref);accepted.append(e);counts[f]+=1;games[f].add(gid)
    return accepted,{'status':'FINAL_CAPTURE_RECONCILED','input_rows':len(events),'accepted_events':len(accepted),
        'by_family':{f:{'captured_events':counts[f],'distinct_games':len(games[f]),'status':'CAPTURE_PRESENT' if counts[f] else 'NO_CAPTURE__CHECK_PRODUCER_AUDIT'} for f in sorted(BRAINS)},
        'holds':dict(holds),'bet_authority_granted_by_reconciliation':False}


def seven_brain_live_combination_audit(signals, *, max_examples=150):
    """Enumerate cross-family live evidence without approving it by count.

    All seven brain families may originate. A single family contributes at most
    one independent unit even with many correlated systems. Opposing directions
    and missing dependency evidence remain explicit holds. This function NEVER
    changes `evaluate` or certified ROI authority.
    """
    import itertools
    by_market=defaultdict(lambda:defaultdict(lambda:defaultdict(set)))
    by_system=defaultdict(lambda:defaultdict(lambda:defaultdict(set)))
    invalid=Counter();family_events=Counter();family_games=defaultdict(set)
    for record in signals:
        if not isinstance(record,dict):continue
        gid=s(record.get('game_id') or record.get('Game_ID'))
        fam=family(record.get('source_family') or record.get('Source_Family'))
        mk=market(record.get('market') or record.get('Market'))
        side=s(record.get('side') or record.get('Side')).upper()
        system=s(record.get('system_id') or record.get('System_ID'))
        dependency=s(record.get('evidence_family_key') or record.get('Evidence_Family_Key'))
        if not gid or fam not in BRAINS or mk not in ('spreads','h2h','totals') or not system or side not in (('OVER','UNDER') if mk=='totals' else ('HOME','AWAY')):
            invalid['INVALID_SIGNAL_IDENTITY']+=1;continue
        key=(gid,mk)
        family_events[fam]+=1;family_games[fam].add(key)
        by_market[key][side][fam].add(dependency if dependency else fam)
        by_system[key][side][fam].add(system)
    examples=[];counts=Counter()
    for (gid,mk),sides in sorted(by_market.items()):
        sides_present=set(sides)
        opposite=bool(('HOME' in sides_present and 'AWAY' in sides_present) or ('OVER' in sides_present and 'UNDER' in sides_present))
        for side,families in sorted(sides.items()):
            names=sorted(families)
            counts['candidate_sides']+=1
            if opposite:counts['opposed_candidate_sides']+=1
            # All subsets of distinct families (up to 127 for 7 families).
            combos=[]
            for n in range(1,len(names)+1):
                for parts in itertools.combinations(names,n):
                    dependencies=[next(iter(families[f])) if len(families[f])==1 else '' for f in parts]
                    if not all(dependencies) or len(set(dependencies))!=len(parts):
                        counts['dependent_or_ambiguous_combinations']+=1;continue
                    combos.append(parts)
            counts['independent_family_combinations']+=len(combos)
            if len(examples)<max_examples:
                examples.append({'game_id':gid,'market':mk,'side':side,
                    'families':names,'system_counts':{f:len(by_system[(gid,mk)][side][f]) for f in names},
                    'opposing_family_evidence':opposite,
                    'distinct_family_combo_count':len(combos),
                    'largest_independent_combo_size':max(map(len,combos),default=0),
                    'status':'COMBINATION_RESEARCH_ONLY__NEEDS_OOS_CERTIFIED_EV',
                    'bet_authority':0})
    return {'status':'SEVEN_BRAIN_COMBINATION_AUDIT','families':sorted(BRAINS),
            'family_signal_events':dict(sorted(family_events.items())),
            'family_game_market_coverage':{f:len(family_games[f]) for f in sorted(BRAINS)},
            'families_with_zero_live_signals':sorted(BRAINS-set(family_events)),
            'source_family_presence_is_not_authority':True,
            'counts':dict(counts),'invalid':dict(invalid),'examples':examples,
            'truncated_examples':counts['candidate_sides']>len(examples),
            'automatic_authority':False}

def read_current_cfbd_fixture_slate(bq_client, *, now=None, horizon_days=14):
    """Read complete home/away upcoming games without the retired weekly module.

    Uses the same approved CFBD forward source and source role verification as
    the ML feature adapter. Does not synthesize CORE forecasts, betting picks,
    quote timestamps, or model feature values.
    """
    import pandas as pd
    at=clock(now or datetime.now(timezone.utc))
    if at is None:raise ValueError('INVALID_NOW')
    if not 1<=int(horizon_days)<=45:raise ValueError('INVALID_HORIZON')
    table='sharplogger.sharp_data.ncaaf_cfbd_miner_features_v1'
    source=read_live_cfbd_rows_from_bq(bq_client,table,(),now=at)
    groups=defaultdict(list)
    for item in source:
        gid=_v55_live_id(item.get('Game_ID'))
        if gid:groups[gid].append(item)
    fixtures=[];holds=Counter();corrections=[]
    def regular_season_flag(row):
        explicit=num(row.get('Is_Regular_Season'))
        if explicit in (0,1):
            return int(explicit)
        stages={slug(row.get(c)) for c in ('Season_Type','Game_Type','Season_Stage')}
        regular=bool(stages&{'regular','regularseason'})
        postseason=bool(stages&{'postseason','bowl','bowls','playoff','playoffs','conferencechampionship'})
        return int(regular) if regular!=postseason else None

    for gid,records in sorted(groups.items()):
        if len(records)!=2:
            holds['NOT_EXACTLY_TWO_SIDES']+=1;continue
        hr=[r for r in records if num(r.get('Is_Home'))==1.0]
        ar=[r for r in records if num(r.get('Is_Home'))==0.0]
        if len(hr)!=1 or len(ar)!=1:
            holds['INVALID_HOME_AWAY_ROLE']+=1;continue
        h,a=hr[0],ar[0]
        home=s(h.get('Team_Key'));away=s(a.get('Team_Key'))
        hk=_v55_cfbd_school_key(home);ak=_v55_cfbd_school_key(away)
        ht=clock(h.get('Game_Date'));at_away=clock(a.get('Game_Date'))
        if not hk or not ak or hk==ak or not ht or not at_away or abs((ht-at_away).total_seconds())>900:
            holds['TEAM_OR_KICKOFF_CONFLICT']+=1;continue
        # Unknown-time CFBD midnight placeholders are allowed for the price
        # bridge's unique paired-market kickoff verification only.
        is_placeholder=(ht.astimezone(ZoneInfo('America/New_York')).hour==0
                        and ht.astimezone(ZoneInfo('America/New_York')).minute==0)
        if ht>at+timedelta(days=horizon_days) or (ht<=at and not
                (is_placeholder and ht>=at-timedelta(hours=26))):
            holds['OUTSIDE_UPCOMING_WINDOW']+=1;continue
        original_kickoff=clock(h.get('Original_Game_Date'))
        if original_kickoff:
            corrections.append({'game_id':gid,'matchup':away+' @ '+home,
                'original_kickoff_utc':original_kickoff.isoformat(),
                'corrected_kickoff_utc':ht.isoformat(),'source':'WYOMING_ATHLETICS'})
        known_phase={flag for r in records if (flag:=regular_season_flag(r)) is not None}
        fixtures.append({'Game_ID':gid,'CFBD_Game_ID':gid,'Season':int(num(h.get('Season'))),
            'Game_Start_UTC':ht.isoformat(),'Home':home,'Away':away,'Week':h.get('Week'),
            'Home_Team':home,'Away_Team':away,
            'V55_Is_Regular_Season':next(iter(known_phase)) if len(known_phase)==1 else None,
            'Matchup':away+' @ '+home,
            'Selected_Team':None,
            'CORE_Projected_Home_Margin':None,
            'CORE_Residual_SD':None,
            'CORE_Provenance':'NOT_SCORED__RETIRED_WEEKLY_MODULE_REMOVED',
            'V55_Bet_Authority':0})
    frame=pd.DataFrame(fixtures,columns=['Game_ID','CFBD_Game_ID','Season','Game_Start_UTC',
       'Home','Away','Home_Team','Away_Team','Matchup','Selected_Team','Week','V55_Is_Regular_Season',
       'CORE_Projected_Home_Margin','CORE_Residual_SD','CORE_Provenance','V55_Bet_Authority'])
    if frame['Game_ID'].duplicated().any():raise RuntimeError('DUPLICATE_CANONICAL_CFBD_SLATE_GAME')
    audit={'status':'PASS_CFBD_UPCOMING_FIXTURES' if len(frame) else 'HOLD_NO_CFBD_UPCOMING_FIXTURES',
        'source_table':table,'source_rows':len(source),'games':len(frame),
        'invalid_or_excluded':dict(holds),'kickoff_corrections':corrections,
        'retired_weekly_module_used':False,
        'core_forecasts_synthesized':False,'bet_authority':0}
    if frame.empty:raise RuntimeError('NO_CURRENT_CANONICAL_CFBD_FIXTURES:'+json.dumps(audit,sort_keys=True))
    return frame,audit


def _v55_r21_compact_qualification(history, shadow):
    q=(history or {}).get('r4_qualification') or {}; direct=q.get('r18_direct_historical_qualification') or {}
    meth=q.get('r21_existing_methodology') or {}
    return {'backend_revision':q.get('backend_revision'), 'history_status':(history or {}).get('status'),
        'verified_reference_systems':direct.get('verified_reference_systems',0),
        'statistically_qualified_reference_systems':direct.get('statistically_qualified_reference_systems',0),
        'exact_definition_linked_systems':direct.get('exact_definition_linked_systems',0),
        'current_reference_screen_passes':direct.get('current_reference_screen_passes',0),
        'historical_proof_ready':q.get('historical_proof_ready',0),
        'qualified_current_edges':q.get('qualified_current_edges',0),
        'verified_methodology_count':meth.get('verified_methodology_count',0),
        'historical_hold_counts':q.get('hold_counts',{}),
        'exact_current_capture_counts':(shadow.get('r20_final_seven_brain_reconciliation') or {}).get('exact_current_capture_counts',{}),
        'scored_market_sides':shadow.get('scored_market_sides',0),
        'scored_games':shadow.get('scored_games',0)}


def _v55_r21_publish_research_rows(rows,audit,history,shadow,*,client=None):
    """Explicit research publication; no wager or authority promotion.

    The COMPLETE marker is written by the existing board publisher only after
    a DATA readback. Keep full research in the normal audit, not in BigQuery's
    small board metadata row. A missing legacy ROI registry is not a failure
    for a verified current research board.
    """
    if s(os.getenv('NCAAF_V55_BET_AUTHORITY_MODE','OFF')).upper()!='OFF':
        raise RuntimeError('R21_RESEARCH_BOARD_REQUIRES_AUTHORITY_OFF')
    if not rows or not shadow.get('scored_market_sides') or (history or {}).get('status')!='PINNED_HISTORY_READ' or not isinstance((history or {}).get('r4_qualification'),dict):
        raise RuntimeError('R21_RESEARCH_BOARD_INCOMPLETE_SCORE_OR_HISTORY')
    if audit.get('v55_bet_authority') or audit.get('v55_authorized_bet_rows') or any(r.get('V55_Bet_Authority') for r in rows):
        raise RuntimeError('R21_RESEARCH_PUBLICATION_AUTHORITY_NONZERO')
    from ncaaf_v55_board import publish_dataframe
    keep=('status','production_v1_probabilities_used','v55_bet_authority','v55_authorized_bet_rows','v55_strong_bet_rows',
          'v55_candidate_rows','v55_validated_edge_certificates','v55_authority_policy_id','v55_authority_policy_status',
          'v55_authority_probability_basis','v55_r4_qualified_edges_at_paired_quotes','v55_authority_evaluable',
          'v55_conflict_veto_rows','v55_unified_live_research_by_brain','v55_unified_candidate_sides','engine')
    compact={k:audit[k] for k in keep if k in audit}
    compact.update({'r21_board_mode':'RESEARCH_BOARD_AUTHORITY_OFF','r21_qualification':_v55_r21_compact_qualification(history,shadow),
        'priced_games':shadow.get('scored_games',0),'v55_automatic_wager_execution':False})
    # Reject invalid nested authority rather than merely clearing its label.
    bygame=defaultdict(list)
    for c in (history or {}).get('r4_candidates',[]):
        if not isinstance(c,dict):continue
        bygame[s(c.get('game_id'))].append({k:c.get(k) for k in ('market','side','book','line','odds','quote_observed_at_utc','kickoff_utc','components','status','eligible','holds','historical_price_screen','expected_current_return','r6_reference_diagnostic','r18_direct_reference_qualification')})
    forecasts=defaultdict(list)
    for f in shadow.get('records',[]):
        forecasts[s(f.get('game_id'))].append({k:f.get(k) for k in ('market','side','book','quoted_line','quoted_odds','quote_observed_at_utc','oldest_pair_quote_observed_at_utc','models','brain_signal_families')})
    display_rows=[]
    for r in rows:
        if r.get('V55_Bet_Decision') in ('BET','STRONG BET'):raise RuntimeError('R21_RESEARCH_ROW_HAS_BET_ACTION')
        for c in json.loads(r.get('V55_Unified_Candidates_JSON') or '[]'):
            if c.get('bet_authority'):raise RuntimeError('R21_RESEARCH_CANDIDATE_AUTHORITY_NONZERO')
        display={k:v for k,v in r.items() if k not in ('V55_ML_Full_History_Shadow_JSON','V55_Current_Pick_Historical_Grades_JSON','V55_R21_Historical_Candidates_JSON')}
        display['V55_R21_Historical_Candidates_JSON']=json.dumps(bygame.get(s(r.get('Game_ID') or r.get('game_id')),[]),sort_keys=True,allow_nan=False,default=str)
        display['V55_R22_Forecasts_JSON']=json.dumps(forecasts.get(s(r.get('Game_ID') or r.get('game_id')),[]),sort_keys=True,allow_nan=False,default=str)
        display_rows.append(display)
    frame=pd.DataFrame(display_rows)
    return publish_dataframe(frame,compact,bq_client=client,publication_type='MARKET_REFRESH')


def _v55_r21_publish_from_completed_score(inputs, quotes, events, history, shadow, *, now, client=None):
    """Publish the same completed audit scoring result, never re-score/refit.

    Read canonical upcoming CFBD fixtures independently of the feature payload.
    Exact current quote and game kickoff still have to agree; no invented sides.
    """
    if s(os.getenv('NCAAF_V55_BET_AUTHORITY_MODE','OFF')).upper()!='OFF':
        raise RuntimeError('R21_RESEARCH_BOARD_REQUIRES_AUTHORITY_OFF')
    if client is None:
        from google.cloud import bigquery
        client=bigquery.Client(project='sharplogger')
    at=clock(now); frame,_=read_current_cfbd_fixture_slate(client,now=at,horizon_days=14)
    boards=frame.to_dict('records'); byid={s(r.get('Game_ID')):r for r in boards}
    valid_quotes=[]
    for q in quotes:
        r=byid.get(s(q.get('game_id')))
        if r is None:continue
        k=clock(q.get('kickoff_utc')); original=clock(r.get('Game_Start_UTC'))
        if k is None or k!=original or k<=at:continue
        if quote_normal(q,at) is not None:valid_quotes.append(q)
    valid_quotes,_=v55_validate_shadow_quote_pairs(valid_quotes)
    if not valid_quotes:raise RuntimeError('R21_NO_CURRENT_QUOTES_MATCH_CANONICAL_FIXTURE')
    priced_ids={s(q.get('game_id')) for q in valid_quotes}
    if priced_ids!={s(q.get('game_id')) for q in quotes}:raise RuntimeError('R21_CANONICAL_FIXTURE_OR_QUOTE_DRIFT')
    boards=[r for r in boards if clock(r.get('Game_Start_UTC')) and clock(r['Game_Start_UTC'])>at]
    # Same R4 final decision engine, explicitly authority OFF.
    rows,audit=evaluate(boards,events,None,now=at,extra_quotes=valid_quotes,
        historical_candidates=(history or {}).get('r4_candidates',[]),allow_authority=False,r4_authority_ready=False)
    for r in rows:r['V55_R21_Priced_Game']=s(r.get('Game_ID')) in priced_ids
    return _v55_r21_publish_research_rows(rows,audit,history,shadow,client=client)

def run_backend_refresh(*,storage_client=None,bq_client=None,bucket_name=None,log_func=None):
    """Production scanner dispatch. ONE NCAAF authority/publisher.

    Existing frozen weekly forecasts and BigQuery paired quotes are data
    readers only. NO legacy V55 board decisions, candidate selector, or writer
    executes. Requires separately captured live directional signals; missing
    feed is clearly held and cannot become certified betting evidence.
    """
    import logging
    from google.cloud import storage,bigquery
    from google.api_core.exceptions import NotFound
    # No retired weekly CORE module. Current fixture identity comes from CFBD.
    from ncaaf_v55_board import read_scanner_quotes,attach_verified_backend_quotes
    log=log_func or logging.info
    bucket=bucket_name or os.environ.get('MODEL_BUCKET','sharp-models')
    gcs=storage_client or storage.Client()
    bq=bq_client or bigquery.Client(project='sharplogger')
    mode=s(os.environ.get('NCAAF_V55_CUTOVER_MODE','SHADOW')).upper()
    if mode not in ('SHADOW','LIVE','RESEARCH_BOARD'):
        raise RuntimeError('INVALID_NCAAF_TWO_ENGINE_CUTOVER_MODE')
    if mode=='RESEARCH_BOARD' and s(os.getenv('NCAAF_V55_BET_AUTHORITY_MODE','OFF')).upper()!='OFF':
        raise RuntimeError('R21_RESEARCH_BOARD_REQUIRES_AUTHORITY_OFF')

    # Construct the two-sided upcoming fixture slate directly from canonical CFBD
    # future rows. The separate historical seven-brain and ML artifacts remain
    # independent; do not reconstruct a retired CORE weekly prediction.
    weekly,source_audit=read_current_cfbd_fixture_slate(bq)
    log('[NCAAF-V55-CANONICAL-FIXTURE-SOURCE] '+json.dumps(source_audit,sort_keys=True))
    # Clear older authority and candidate fields from input before the new
    # engine writes a fresh canonical record. Preserve CORE's original pick.
    base=weekly.copy()
    # Weekly Selected_Team is chosen using a former CORE probability/EV
    # market scan and is NOT a certified ROI system's original selection.
    # Never attribute it to CORE. Allow the verified quote matcher to return
    # both sides with no selected-side shortcut.
    base['Selected_Team']=None
    legacy=[c for c in base.columns if c.startswith(('V55_','V7_','Confirm_','Oppose_'))
            and c!='V55_Is_Regular_Season']
    for c in legacy:base.drop(columns=[c],inplace=True)
    # Market source and current prices are always the scanner's BigQuery feed.
    book_quotes=read_scanner_quotes(bq,minutes=V55_EXECUTION_QUOTE_MAX_AGE_MINUTES,horizon_days=14)
    board,pricing=attach_verified_backend_quotes(
        base,book_quotes,max_age_minutes=V55_EXECUTION_QUOTE_MAX_AGE_MINUTES)
    pricing["reference_quote_max_age_minutes"]=V55_EXECUTION_QUOTE_MAX_AGE_MINUTES
    pricing["execution_quote_max_age_minutes"]=V55_EXECUTION_QUOTE_MAX_AGE_MINUTES
    pricing["reference_quote_never_grants_bet_authority"]=True
    # Source-specific signal timestamps and frozen hashes are mandatory.
    # Never infer a "directional signal" from CORE probabilities, names, or
    # a descriptive Pathi/Big Al context-only display overlay.
    signals_uri=s(os.environ.get('NCAAF_V55_LIVE_SIGNALS_URI'))
    signals_table=s(os.environ.get('NCAAF_V55_LIVE_SIGNALS_BQ_TABLE'))
    sources_manifest=s(os.environ.get('NCAAF_V55_SEVEN_BRAIN_MANIFEST_URI'))
    source_hold=None
    seven_brain_input_audit={'status':'NOT_CONFIGURED','accepted_events':0}
    try:
        if not (sources_manifest or signals_uri or signals_table):
            default_blob=gcs.bucket(bucket).blob(V55_DEFAULT_LIVE_MANIFEST_KEY)
            if default_blob.exists():
                sources_manifest='gs://'+bucket+'/'+V55_DEFAULT_LIVE_MANIFEST_KEY
        if sources_manifest:
            signals,seven_brain_input_audit=read_seven_brain_signal_sources(sources_manifest,bq,storage_client=gcs)
            if seven_brain_input_audit['status']!='PASS':
                source_hold='LIVE_SEVEN_BRAIN_SOURCE_VALIDATION_HOLD'
        elif signals_uri:
            signals=read_rows(signals_uri)
            seven_brain_input_audit={'status':'SINGLE_SOURCE_LEGACY_URI','source':signals_uri,
                                     'accepted_events':len(signals) if isinstance(signals,list) else 0}
        elif signals_table:
            signals=read_original_live_signals_from_bq(bq,signals_table)
            seven_brain_input_audit={'status':'SINGLE_SOURCE_LEGACY_BQ','source':signals_table,
                                     'accepted_events':len(signals)}
        else:
            signals=[];source_hold='LIVE_ORIGINAL_DIRECTIONAL_SIGNAL_FEED_NOT_CONFIGURED'
    except (NotFound,FileNotFoundError) as exc:
        signals=[];source_hold='LIVE_DIRECTIONAL_SIGNAL_FEED_MISSING:'+type(exc).__name__
    except Exception as exc:
        signals=[];source_hold='LIVE_DIRECTIONAL_SIGNAL_FEED_INVALID:'+type(exc).__name__+':'+str(exc)
    if not isinstance(signals,list):
        raise RuntimeError('INVALID_LIVE_SIGNAL_FEED_SCHEMA')
    # Read existing immutable current-game captures without requiring a
    # separate manually maintained source manifest. Old research replay is
    # explicitly excluded. This is independent of CORE origination.
    try:
        saved,capture_read_audit=read_recent_v55_prospective_captures(
            gcs,bucket,include_reference_quotes=True)
        ids={s(x.get('signal_capture_ref')) for x in signals}
        signals.extend(x for x in saved if s(x.get('signal_capture_ref')) not in ids)
        if saved and source_hold=='LIVE_ORIGINAL_DIRECTIONAL_SIGNAL_FEED_NOT_CONFIGURED':
            source_hold=None
    except Exception as exc:
        capture_read_audit={'status':'HOLD_CAPTURE_READ_ERROR',
                            'error':type(exc).__name__+':'+str(exc)[:180]}
    seven_brain_input_audit['existing_prospective_capture_reader']=capture_read_audit
    # The existing frozen expert feature evaluators are now a producer of
    # prospectively captured original decisions. This runs in the SAME backend
    # scan and enters the SAME seven-brain evaluator; no additional service or
    # permanent Python file. It may yield zero when a family has no qualified
    # current rule, and NEVER imports the retired Miner V2 executor.
    producer_audit={'status':'DISABLED_BY_OPERATOR','accepted_events':0}
    if s(os.getenv('NCAAF_V55_PRODUCER_BRIDGE_ENABLED','1')).lower() not in ('0','off','false','no'):
        try:
            newly_captured,producer_audit=produce_v55_verified_expert_signals(
                board,book_quotes,storage_client=gcs,bucket=bucket,log_func=log,bq_client=bq)
            if newly_captured:
                signals.extend(newly_captured)
                if source_hold=='LIVE_ORIGINAL_DIRECTIONAL_SIGNAL_FEED_NOT_CONFIGURED':
                    source_hold=None
        except Exception as exc:
            producer_audit={'status':'HOLD_PRODUCER_BRIDGE_EXCEPTION',
                 'error':type(exc).__name__+':'+str(exc)[:240], 'accepted_events':0}
    log('[NCAAF-V55-SEVEN-BRAIN-PRODUCER-AUDIT] '+json.dumps(producer_audit,sort_keys=True,default=str))
    seven_brain_input_audit['prospective_producer']=producer_audit
    seven_brain_input_audit['total_original_events_including_new_capture']=len(signals)
    seven_brain_input_audit['prospectively_captured_new_events']=int(producer_audit.get('accepted_events',0) or 0)
    if (producer_audit.get('status')=='PASS_PROSPECTIVE_CAPTURED' and
            seven_brain_input_audit.get('status')=='NOT_CONFIGURED'):
        seven_brain_input_audit['status']='PASS_PROSPECTIVE_PRODUCER_CAPTURE'
    log('[NCAAF-V55-SEVEN-BRAIN-INPUT-AUDIT] '+json.dumps(seven_brain_input_audit,sort_keys=True))
    registry_uri=s(os.environ.get('NCAAF_V55_ROI_REGISTRY_URI')) or (
        'gs://'+bucket+'/research/ncaaf/v55/two_engine_roi/current_registry.json')
    try:
        registry=read_registry(registry_uri)
    except (NotFound,FileNotFoundError) as exc:
        registry=None
        source_hold=(source_hold+';' if source_hold else '')+'ROI_REGISTRY_MISSING:'+type(exc).__name__
    # Certified ROI is a separate, existing research contract. A large
    # retrospective sample with zero certificates is never a betting edge.
    registry_audit={'registry_uri':registry_uri,
                    'status':s((registry or {}).get('status')) if isinstance(registry,dict) else 'UNAVAILABLE',
                    'certification_status':s((registry or {}).get('edge_certification_status')) if isinstance(registry,dict) else '',
                    'certified_edge_count':len(checked_registry(registry,datetime.now(timezone.utc))),
                    'research_only':bool((registry or {}).get('research_only',False)) if isinstance(registry,dict) else None}
    registry_audit['raw_rows']=int((registry or {}).get('raw_rows') or 0) if isinstance(registry,dict) else 0
    registry_audit['clean_rows']=int((registry or {}).get('clean_rows') or 0) if isinstance(registry,dict) else 0
    registry_audit['source_handoff_status']=s((registry or {}).get('source_handoff_status')) if isinstance(registry,dict) else ''
    registry_audit['needs_original_event_ledger']=bool(registry_audit['clean_rows']==0)
    log('[NCAAF-V55-SEVEN-BRAIN-ROI-READINESS] '+json.dumps(registry_audit,sort_keys=True))

    ml_uri=s(os.environ.get('NCAAF_V55_ML_MANIFEST_URI')) or (
        'gs://'+bucket+'/research/ncaaf/v55/ml/current_manifest.json')
    try:
        active_manifest=read_registry(ml_uri)
        ml_audit=audit_ml_research_manifest(active_manifest)
    except Exception as exc:
        active_manifest=None
        ml_audit={'status':'HOLD_ML_MANIFEST_UNAVAILABLE',
                  'error':type(exc).__name__+':'+str(exc),'bet_authority':0}
    log('[NCAAF-V55-ML-SHADOW-MANIFEST] '+json.dumps(ml_audit,sort_keys=True))
    # Full-history score-regression research artifacts are loaded only when
    # current pregame CFBD feature records are supplied with exact provenance.
    # No hidden feature inference from the weekly board or postgame warehouse.
    feature_uri=s(os.environ.get('NCAAF_V55_ML_LIVE_FEATURES_URI'))
    feature_table=s(os.environ.get('NCAAF_V55_ML_LIVE_FEATURES_BQ_TABLE')) or 'sharplogger.sharp_data.ncaaf_cfbd_miner_features_v1'
    ml_feature_rows=[]
    feature_audit={'status':'HOLD_NO_FORWARD_FEATURE_SOURCE','bet_authority':0}
    try:
        if feature_uri:
            ml_feature_rows=read_rows(feature_uri)
            if not isinstance(ml_feature_rows,list):raise ValueError('INVALID_ML_FEATURE_ROWS')
            feature_audit={'status':'LIVE_FEATURE_ROWS_LOADED','source':feature_uri,
                           'feature_rows':len(ml_feature_rows),'bet_authority':0}
        elif feature_table:
            try:
                manifest=active_manifest or {}
            except Exception:
                manifest={}
            wanted={c for key,spec in (manifest.get('artifacts') or {}).items()
                    if key.startswith('FULL_') for c in spec.get('features',[])}
            # Only explicit qualified Miner prior-field recipes extend the
            # existing forward CFBD read. No guessing from atom names.
            try:
                qreg,q_lookup=discover_v55_qualified_registry(gcs,bucket)
                if qreg:
                    for (fam,_),rule in qreg['rules'].items():
                        if fam!='SYSTEM_MINER':continue
                        for condition in rule.get('conditions') or []:
                            field=s(condition['field'])
                            if field.endswith('_Prior'):
                                wanted.add('CFBD_DIFF_'+field)
            except Exception:
                # Still score frozen ML features; Miner audit will show hold.
                pass
            source=read_live_cfbd_rows_from_bq(bq,feature_table,wanted,include_miner_priors=True)
            ml_feature_rows,feature_audit=build_live_cfbd_feature_snapshots(
                board.to_dict('records'),source,wanted)
            feature_audit['source']=feature_table
            feature_audit['feature_contract']='READ_TIME_SHADOW_ONLY_NO_ORIGINAL_CAPTURE_CLAIM'
            feature_audit['source_adapter_version']='20261110_CFBD_MINER_FORWARD_V2_BOARD_MATCHUP'
        else:
            feature_audit['status']='LIVE_FEATURES_URI_OR_BQ_TABLE_NOT_CONFIGURED'
    except Exception as exc:
        ml_feature_rows=[]
        feature_audit={'status':'HOLD_LIVE_CFBD_FEATURE_SOURCE',
                       'error':type(exc).__name__+':'+str(exc),'bet_authority':0}
    log('[NCAAF-V55-FULL-HISTORY-FEATURE-AUDIT] '+json.dumps(feature_audit,sort_keys=True))
    # Full-history Miner V5 evaluates side-specific, audited pregame feature
    # records; no V2 votes and no retrospective replay promoted to live.
    try:
        miner_registry,miner_lookup=discover_v55_qualified_registry(gcs,bucket)
    except Exception as exc:
        miner_registry=None
        miner_lookup={'status':'HOLD_MINER_REGISTRY_READ','reason':type(exc).__name__+':'+str(exc)[:240]}
    miner_registry_hold=None if miner_registry else miner_lookup.get('reason') or miner_lookup.get('status')
    miner_audit={'status':'HOLD_QUALIFICATION_REGISTRY', 'reason':miner_registry_hold,
                 'captured':0}
    if miner_registry is not None:
        try:
            new_miner,miner_audit=produce_v55_full_history_miner(
                board,ml_feature_rows,miner_registry,storage_client=gcs,bucket=bucket)
            signals.extend(new_miner)
            if new_miner and source_hold=='LIVE_ORIGINAL_DIRECTIONAL_SIGNAL_FEED_NOT_CONFIGURED':
                source_hold=None
        except Exception as exc:
            miner_audit={'status':'HOLD_MINER_PRODUCER_EXCEPTION','captured':0,
                         'error':type(exc).__name__+':'+str(exc)[:240]}
    log('[NCAAF-V55-FULL-HISTORY-MINER-PRODUCER-AUDIT] '+json.dumps(
        miner_audit,sort_keys=True,default=str))
    seven_brain_input_audit['full_history_miner_producer']=miner_audit
    board_rows=board.to_dict('records')
    extras_uri=s(os.environ.get('NCAAF_V55_OTHER_MARKET_QUOTES_URI'))
    extra_quotes=list(read_rows(extras_uri)) if extras_uri else []
    try:
        extra_market,extra_market_audit=read_current_other_market_quotes(bq,board_rows,horizon_days=14)
        extra_quotes.extend(extra_market)
        log('[NCAAF-V55-H2H-TOTAL-QUOTE-SOURCE] '+json.dumps(extra_market_audit,sort_keys=True))
    except Exception as exc:
        log('[NCAAF-V55-H2H-TOTAL-QUOTE-HOLD] '+type(exc).__name__+':'+str(exc)[:240])
    quote_clock=datetime.now(timezone.utc)
    qrows=[]
    for raw in row_quotes(board_rows)+extra_quotes:
        q=quote_normal(raw,quote_clock,age_limit=None if market(raw.get('market'))=='spreads'
                       else V55_EXECUTION_QUOTE_MAX_AGE_MINUTES)
        if q:
            qrows.append({**q,'kickoff_utc':q['kickoff'].isoformat(),
                          'quote_observed_at_utc':q['quote'].isoformat(),
                          'quote_capture_ref':raw.get('quote_capture_ref')})
    verified_pairs,_=v55_validate_shadow_quote_pairs(qrows)
    pt_audit={'status':'NO_VERIFIED_MARKET_PAIRS','bet_authority':0}
    if verified_pairs:
        try:
            new_pt,pt_audit=_v55_r18_pt_producer(board_rows,verified_pairs,gcs,bucket,at=quote_clock)
            signals.extend(new_pt)
        except Exception as exc:
            pt_audit={'status':'HOLD_PT_PRODUCER','error':type(exc).__name__+':'+str(exc)[:240],'bet_authority':0}
    seven_brain_input_audit['r18_pt_producer']=pt_audit
    library_audit={'status':'NO_MARKET_PAIRS_FOR_PUBLISHED_MINER'}
    if verified_pairs:
        try:
            new_library,library_audit=produce_v55_library_signals(
                board,ml_feature_rows,verified_pairs,storage_client=gcs,bucket=bucket,
                bq_client=bq,horizon_days=14,now=quote_clock)
            signals.extend(new_library)
        except Exception as exc:
            library_audit={'status':'HOLD_PUBLISHED_MINER_LIBRARY',
                           'error':type(exc).__name__+':'+str(exc)[:240]}
    log('[NCAAF-V55-PUBLISHED-MINER-LIBRARY] '+json.dumps(library_audit,sort_keys=True))
    signals=[event for event in signals
             if isinstance(event,dict) and event.get('producer')!=V55_RECOVERED_MARKET_PRODUCER]
    signals,live_identity_audit=canonicalize_live_signal_game_ids(signals,board)
    if signals and source_hold=='LIVE_ORIGINAL_DIRECTIONAL_SIGNAL_FEED_NOT_CONFIGURED':
        source_hold=None
    combination_audit=seven_brain_live_combination_audit(signals)
    log('[NCAAF-V55-SEVEN-BRAIN-LIVE-COMBINATIONS] '+json.dumps(
        {k:v for k,v in combination_audit.items() if k!='examples'},sort_keys=True))
    history={}
    try:
        history=grade_v55_live_picks_from_history(gcs,bucket,signals,verified_pairs,bq_client=bq)
    except Exception as exc:
        history={'status':'HOLD_HISTORICAL_GRADE_SOURCE','error':type(exc).__name__+':'+str(exc)[:200]}
    history_summary={k:v for k,v in history.items() if k not in ('picks','exact_combinations')}
    log('[NCAAF-V55-CURRENT-PICK-HISTORICAL-GRADES] '+json.dumps(history_summary,sort_keys=True))
    output,audit=evaluate_v55_grade_handoff(
        board_rows,signals,registry,history,extra_quotes=extra_quotes,allow_authority=(mode=='LIVE'))
    handoff=audit['graded_pick_authority_handoff']
    handoff.pop('picks')
    log('[NCAAF-V55-GRADED-PICK-AUTHORITY-HANDOFF] '+json.dumps(handoff,sort_keys=True))
    audit['two_engine_live_identity_matching']=live_identity_audit
    audit['seven_brain_live_combinations']={k:v for k,v in combination_audit.items() if k!='examples'}
    seven_brain_input_audit['total_original_events_including_new_capture']=len(signals)
    audit['seven_brain_source_input_audit']=seven_brain_input_audit
    audit['seven_brain_roi_registry_audit']=registry_audit
    audit['ml_shadow_manifest']=ml_audit
    audit['published_miner_library']=library_audit
    audit['current_pick_historical_grades']=history_summary
    history_by_game=defaultdict(list)
    for grade in history.get('picks',[])+history.get('exact_combinations',[]):
        history_by_game[grade['game_id']].append(grade)
    for row in output:
        row['V55_Current_Pick_Historical_Grades_JSON']=json.dumps(
            history_by_game.get(s(row.get('Game_ID') or row.get('game_id')),[]),allow_nan=False)
    shadow={'status':'HOLD_ML_FEATURE_SOURCE_OR_MANIFEST','bet_authority':0}
    if (ml_feature_rows or verified_pairs) and ml_audit.get('status')=='ML_SHADOW_MANIFEST_PRESENT':
        try:
            import joblib
            import io
            md=active_manifest
            specs={}
            artifact_holds={}
            for name,ref in sorted((md.get('artifacts') or {}).items()):
                if not name.startswith(('FULL_','MARKET_RICH_')):continue
                try:
                    uri=s(ref.get('uri'))
                    if not uri.startswith('gs://'):continue
                    b,k=uri[5:].split('/',1)
                    blob=gcs.bucket(b).blob(k).download_as_bytes()
                    if hashlib.sha256(blob).hexdigest()!=s(ref.get('sha256')):
                        raise ValueError('ML_ARTIFACT_SHA256_MISMATCH:'+name)
                    spec=joblib.load(io.BytesIO(blob))
                    if list(spec.get('features',[]))!=list(ref.get('features',[])):
                        raise ValueError('ML_ARTIFACT_FEATURE_SCHEMA_MISMATCH:'+name)
                    if name.startswith('MARKET_RICH_'):
                        spec=_v55_r20_market_artifact_contract(spec,ref,md,name)
                    elif spec.get('bet_authority')!=0 or spec.get('forward_eligible') is not False:
                        raise ValueError('ML_SHADOW_ONLY_ARTIFACT_REQUIRED:'+name)
                    specs[name]=spec
                except Exception as exc:
                    artifact_holds[name]=type(exc).__name__+':'+str(exc)[:200]
            shadow=score_snapshot(specs,md,ml_feature_rows,qrows,signals,storage_client=gcs,
                                  capture_model_origins=not bool(feature_uri),defer_history=True)
            signals.extend(shadow.pop('_r10_captured_model_events',[]))
            shadow['r18_artifact_load_holds']=artifact_holds
            per_game=defaultdict(list)
            for record in shadow.get('records',[]):
                per_game[record['game_id']].append(record)
            for row in output:
                gid=s(row.get('Game_ID') or row.get('game_id'))
                row['V55_ML_Full_History_Shadow_JSON']=json.dumps(per_game.get(gid,[]),sort_keys=True,allow_nan=False)
                row['V55_ML_Full_History_Shadow_Status']=shadow['status'] if gid in per_game else 'NO_MATCHED_ML_SHADOW'
            log('[NCAAF-V55-FULL-HISTORY-LIVE-SCORING] '+json.dumps(
                {k:v for k,v in shadow.items() if k!='records'},sort_keys=True))
        except Exception as exc:
            shadow={'status':'HOLD_FULL_HISTORY_SCORING_EXCEPTION',
                    'error':type(exc).__name__+':'+str(exc),'bet_authority':0}
            log('[NCAAF-V55-FULL-HISTORY-SCORING-HOLD] '+json.dumps(shadow,sort_keys=True))
    # R13: reconcile all producer outputs AFTER model capture, not the early input-only audit.
    signals,live_identity_audit=canonicalize_live_signal_game_ids(signals,board)
    signals,final_capture_audit=v55_reconcile_seven_brain_captures(signals,now=datetime.now(timezone.utc))
    combination_audit=seven_brain_live_combination_audit(signals)
    audit['two_engine_live_identity_matching']=live_identity_audit
    audit['seven_brain_live_combinations']={k:v for k,v in combination_audit.items() if k!='examples'}
    seven_brain_input_audit['total_original_events_including_new_capture']=len(signals)
    seven_brain_input_audit['final_capture_reconciliation']=final_capture_audit
    seven_brain_input_audit['published_miner_library']=library_audit
    seven_brain_input_audit['model_capture']=shadow.get('r4_prospective_model_capture',{})
    log('[NCAAF-V55-R13-FINAL-SEVEN-BRAIN-CAPTURE] '+json.dumps(final_capture_audit,sort_keys=True))
    if signals and source_hold=='LIVE_ORIGINAL_DIRECTIONAL_SIGNAL_FEED_NOT_CONFIGURED':source_hold=None
    # R4: final decision is made here, AFTER scoring. Legacy and R4 inputs
    # share one selection, conflict veto, emergency switch and game cap.
    # The expert-only branch works even if no CORE/STAT model was available.
    r4_history=shadow.get('saved_historical_direction_research') or {}
    if r4_history.get('status')!='PINNED_HISTORY_READ' and (s(os.getenv('NCAAF_V55_SAVED_HISTORY_URI')) or os.getenv('NCAAF_V55_SAVED_HISTORY_REBUILD_R2','0')=='1'):
        try:
            r4_history=v55_saved_history_live_research(signals,shadow.get('model_directional_shadow_candidates',[]),verified_quotes=verified_pairs,storage_client=gcs,
                                                     boards=board_rows,now=datetime.now(timezone.utc),active_manifest=active_manifest)
        except Exception as exc:r4_history={'status':'HOLD_SAVED_HISTORICAL_LIBRARY','error':type(exc).__name__+':'+str(exc)[:180]}
    shadow['saved_historical_direction_research']=r4_history
    r4_active=r4_history.get('status')=='PINNED_HISTORY_READ' and isinstance(r4_history.get('r4_qualification'),dict)
    if r4_active:
        final_rows,final_audit=evaluate(board_rows,signals,registry,extra_quotes=extra_quotes+qrows,
            historical_candidates=r4_history.get('r4_candidates',[]),now=datetime.now(timezone.utc),
            allow_authority=(mode=='LIVE'),r4_authority_ready=_v55_r4_reader_ready())
        # Preserve scoring/grade display payloads, but replace every authority
        # field from the single final evaluator, not from the earlier legacy run.
        old_rows={s(r.get('Game_ID') or r.get('game_id')):r for r in output}
        for row in final_rows:
            old=old_rows.get(s(row.get('Game_ID') or row.get('game_id')),{})
            for field in ('V55_Current_Pick_Historical_Grades_JSON','V55_ML_Full_History_Shadow_JSON','V55_ML_Full_History_Shadow_Status'):
                if field in old:row[field]=old[field]
        output=final_rows;audit.update(final_audit)
        unified=(r4_history.get('r4_qualification') or {}).get('r16_unified_handoff') or {}
        if unified:
            audit['legacy_graded_pick_authority_handoff']=audit.get('graded_pick_authority_handoff',{})
            audit['graded_pick_authority_handoff']={k:v for k,v in unified.items() if k!='picks'}
            audit['current_pick_historical_grades']={'status':unified['status'],'by_family':unified['by_family'],'research_only':True,'bet_authority':0}
            final_grades=defaultdict(list)
            for grade in unified['picks']:final_grades[grade['game_id']].append(grade)
            for row in output:
                row['V55_Current_Pick_Historical_Grades_JSON']=json.dumps(final_grades.get(s(row.get('Game_ID') or row.get('game_id')),[]),allow_nan=False)

    audit['r18_seven_brain_readiness']=_v55_r18_readiness(signals,verified_pairs,r4_history,now=datetime.now(timezone.utc))
    audit['r4_production_decision_path']={'status':'R4_UNIFIED_FINAL_DECISION_EXECUTED' if r4_active else 'R4_HISTORICAL_SOURCE_NOT_READY',
        'history_status':r4_history.get('status'),'legacy_roi_required_for_r4':False,
        'qualification':{k:v for k,v in (r4_history.get('r4_qualification') or {}).items() if k!='systems'},
        'r10_production_controls':{'cutover_mode':mode,'authority_switch':os.getenv('NCAAF_V55_BET_AUTHORITY_MODE','OFF'),
            'board_reader_switch':os.getenv('NCAAF_V55_R5_BOARD_READER_DEPLOYED','OFF'),
            'market_aware_ui_switch':os.getenv('NCAAF_V55_MARKET_AWARE_UI_READY','OFF')},
        'reader_policy_ready':_v55_r4_reader_ready(),'authorized':audit.get('v55_authorized_bet_rows',0)}
    log('[NCAAF-V55-R4-FINAL-DECISION] '+json.dumps(audit['r4_production_decision_path'],sort_keys=True,default=str))
    # Do not let the separate combined-model publisher bypass the single R4
    # decision cap or opposing-side veto. Retain legacy behavior if R4 is off.
    combined_cert_uri=s(os.getenv('NCAAF_V55_COMBINED_CERT_URI'))
    combined_audit={'status':'NO_INDEPENDENT_COMBINED_CERT_CONFIGURED','bet_authority':0}
    if combined_cert_uri and r4_active:
        combined_audit={'status':'R4_SINGLE_ENGINE__SEPARATE_COMBINED_AUTHORITY_NOT_APPLIED','bet_authority':0}
    elif combined_cert_uri:
        try:
            combined_attest=read_registry(combined_cert_uri)
            output,combined_audit=v55_apply_combined_model_authority(
                output,shadow,combined_attest,
                secret=s(os.getenv('NCAAF_V55_COMBINED_ATTESTATION_SECRET')),
                max_bets=3)
        except Exception as exc:
            combined_audit={'status':'HOLD_COMBINED_CERT_BRIDGE_ERROR',
                'error':type(exc).__name__+':'+str(exc)[:240], 'bet_authority':0}
    audit['combined_model_authority_path']=combined_audit
    if combined_audit.get('combined_authorized'):
        audit['v55_authorized_bet_rows']=sum(int(bool(r.get('V55_Bet_Authority'))) for r in output)
        audit['v55_bet_authority']=1
        audit['v55_policy_status']='VERIFIED_COMBINED_ML_EDGES_PUBLISHED'
    log('[NCAAF-V55-COMBINED-MODEL-AUTHORITY] '+json.dumps(combined_audit,sort_keys=True))
    audit['ml_full_history_live_handoff']={k:v for k,v in shadow.items() if k!='records'}
    audit['ml_full_history_forward_feature_source']=feature_audit

    # Deployment kill switch also controls PUBLICATION of authority. Keep
    # research candidates but never place BET / STRONG BET on the board in OFF.
    auth_on=os.getenv('NCAAF_V55_BET_AUTHORITY_MODE','OFF').upper()=='ON'
    if not auth_on:
        would_bet=int(audit.get('v55_authorized_bet_rows',0))
        for row in output:
            cand=json.loads(row.get('V55_Unified_Candidates_JSON') or '[]')
            for c in cand:
                if c.get('bet_authority'):
                    c['bet_authority']=0
                    c['hold']='BET_AUTHORITY_OPERATOR_OFF'
                    c['status']='RESEARCH_ONLY__BET_AUTHORITY_OFF'
            row['V55_Unified_Candidates_JSON']=json.dumps(cand,sort_keys=True)
            row['V55_Bet_Authority']=0
            row['V55_Bet_Decision']='CANDIDATE' if cand else 'PASS'
            row['V55_Authority_State']=None
            row['V55_Authority_Hold_Reason']='BET_AUTHORITY_OPERATOR_OFF' if cand else row.get('V55_Authority_Hold_Reason')
            for field in ('V55_Validated_Edge_Certificate_ID','V55_Validated_Edge_ROI','V55_Validated_Edge_Lower_ROI',
                          'V55_Bet_Key','V55_Qualified_Evidence_Detail_JSON','V55_Independent_Support_Keys'):
                row[field]=None
        audit['two_engine_operator_disabled_authority_candidates']=would_bet
        audit['v55_bet_authority']=0
        audit['v55_authorized_bet_rows']=0
        audit['v55_strong_bet_rows']=0
    # Sanitization is SERIALIZATION only: never turn a missing numeric
    # feature into an authorized decision or a synthetic price.
    def clean_for_json(value):
        if isinstance(value,dict):return {str(k):clean_for_json(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)):return [clean_for_json(v) for v in value]
        if value is None:return None
        if hasattr(value,'item'):
            try:return clean_for_json(value.item())
            except (ValueError,TypeError):pass
        if isinstance(value,float) and not math.isfinite(value):return None
        if not isinstance(value,(str,int,float,bool)):
            try:
                import pandas as pd
                if pd.isna(value):return None
            except (ValueError,TypeError):pass
            if isinstance(value,(datetime,)) and value.tzinfo:
                return value.isoformat()
            return str(value)
        return value
    output=clean_for_json(output)
    audit.update({'two_engine_source_status':'PASS' if not source_hold else 'HOLD',
                  'two_engine_source_hold':source_hold,
                  'two_engine_original_signal_rows':len(signals),
                  'two_engine_live_signal_families':dict(Counter(family(x.get('source_family') or x.get('Source_Family')) for x in signals)),
                  'two_engine_registry_uri':registry_uri,
                  'two_engine_source_forecast_run':source_audit.get('run_prefix'),
                  'two_engine_quote_ingestion':pricing,
                  'two_engine_cutover_mode':mode})
    # No public BET authority in SHADOW regardless of certificates.
    if mode=='SHADOW':
        audit['two_engine_shadow_authority_would_qualify']=audit.get('v55_authorized_bet_rows',0)
        audit['two_engine_shadow_status']='PUBLISH_BLOCKED_UNTIL_EXPLICIT_LIVE_CUTOVER'
        log('[NCAAF-V55-TWO-ENGINE-SHADOW] '+json.dumps({
            'games':len(output),'prices':pricing.get('priced_games'),
            'live_signal_rows':len(signals),'certificates':audit.get('v55_validated_edge_certificates'),
            'would_authorize':audit.get('v55_authorized_bet_rows'),
            'hold':source_hold,'old_authority_executed':False},sort_keys=True))
        return {'status':'SHADOW_NO_PUBLICATION','rows':len(output),
                'signals':len(signals),'authority':0,'hold':source_hold}

    # LIVE is an explicit cutover, never a fallback to the old NCAAF publisher.
    # Missing original signal capture cannot be published as a deceptively
    # complete candidate board. It is safe to show a source HOLD via logs.
    if mode=='RESEARCH_BOARD':
        return _v55_r21_publish_research_rows(output,audit,r4_history,shadow,client=bq)
    if source_hold:
        log('[NCAAF-V55-TWO-ENGINE-LIVE-HOLD] '+str(source_hold))
        return {'status':'HOLD_NO_PUBLICATION','hold':source_hold,'authority':0}
    result=publish_snapshot(output,audit,client=bq)
    log('[NCAAF-V55-TWO-ENGINE-BACKEND-PUBLISH] '+json.dumps({
        **result,'signals':len(signals),'certificates':audit.get('v55_validated_edge_certificates'),
        'source_holds':source_hold,'old_authority_executed':False},sort_keys=True))
    return result

def main(argv=None):
    p=argparse.ArgumentParser(description='Single NCAAF seven-brain ROI-only live betting backend')
    p.add_argument('--board',required=True,help='Existing V55 same-book, two-sided board JSON or CSV')
    p.add_argument('--signals',required=True,help='Original timestamped seven-brain live signal observations')
    p.add_argument('--registry',required=True,help='Research ROI registry (local or gs://)')
    p.add_argument('--quotes',help='Additional actual two-sided h2h / totals quote rows')
    p.add_argument('--out',required=True,help='Output game board JSON local or gs://')
    p.add_argument('--audit',required=True,help='Output authority audit JSON local or gs://')
    p.add_argument('--publish',action='store_true',help='Publish only after existing dashboard reader contract is migrated')
    args=p.parse_args(argv)
    try:
        out,audit=evaluate(read_rows(args.board),read_rows(args.signals),read_registry(args.registry),
                           extra_quotes=read_rows(args.quotes) if args.quotes else None)
        write_json(args.out,out);write_json(args.audit,audit)
        if args.publish:print(json.dumps(publish_snapshot(out,audit),sort_keys=True))
        print(json.dumps({'status':'PASS','candidates':audit['v55_candidate_rows'],
                          'certified_edges':audit['v55_validated_edge_certificates'],
                          'authorized':audit['v55_authorized_bet_rows']},sort_keys=True))
        return 0
    except Exception as exc:
        print('NCAAF_BACKEND_ERROR:'+type(exc).__name__+':'+str(exc),file=sys.stderr)
        return 3

# BEGIN INLINED NCAAF V5.5 FULL-HISTORY ENGINE (no third-module dependency)
from collections import Counter, defaultdict
from datetime import datetime, timezone
from statistics import NormalDist
import hashlib, json, math
_V55_FH_FAMILIES=('SYSTEM_MINER','BIG_AL','PATHI','PREDICTION_TRACKER')
_V55_FH_TARGETS={'margin':'HOME_SCORE_MINUS_AWAY_SCORE','total':'HOME_SCORE_PLUS_AWAY_SCORE'}
_V55_FH_VERSION='NCAAF_V55_FULL_HISTORY_V1_RESEARCH_SHADOW'
def _v55_fh_finite(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else float('nan')
    except (TypeError, ValueError):return float('nan')

def v55_shadow_residual_cdf_probability(point_forecast, target, payload):
    """Empirical OOF residual distribution: SHADOW, never signed-authority p."""
    import bisect
    q=payload.get('quantiles') if isinstance(payload,dict) else None
    if not isinstance(q,list) or len(q)!=101 or payload.get('method')!=            'OOF_RESIDUAL_EMPIRICAL_QUANTILES_101_SHADOW':return None
    if int(payload.get('oof_residual_games') or 0)<240:return None
    try:
        vals=[float(x) for x in q]
        x=float(target)-float(point_forecast)
        if any(not math.isfinite(v) for v in vals) or vals!=sorted(vals) or not math.isfinite(x):return None
        pos=bisect.bisect_right(vals,x)
        if pos==0:cdf=0.
        elif pos>=len(vals):cdf=1.
        else:
            low=vals[pos-1];high=vals[pos]
            frac=(x-low)/(high-low) if high>low else 0.5
            cdf=(pos-1+frac)/100.
        return max(0.,min(1.,1.-cdf))
    except (ValueError,TypeError,OverflowError):return None


def v55_validate_shadow_quote_pairs(quotes):
    """Veto missing/ambiguous sides, stale-mismatched twins and broken lines.

    A paired_source_verified flag on ONE row does not prove the presence of
    an actual same-book opposite side. Do not synthesize the missing twin.
    """
    by=defaultdict(list)
    for q in quotes:
        if not isinstance(q,dict):continue
        key=(str(q.get('game_id') or ''),str(q.get('market') or ''),
             str(q.get('book') or '').strip().lower())
        by[key].append(q)
    approved=[];holds=Counter()
    for (gid,mkt,book),items in by.items():
        if not gid or not book or mkt not in ('spreads','h2h','totals'):
            holds['INVALID_QUOTE_PAIR_KEY']+=len(items);continue
        expected={'OVER','UNDER'} if mkt=='totals' else {'HOME','AWAY'}
        if len(items)!=2 or {str(x.get('side') or '').upper() for x in items}!=expected:
            holds['NO_UNIQUE_TWO_SIDED_SAME_BOOK_QUOTE']+=len(items);continue
        try:
            a,b=items
            ak=clock(a.get('kickoff_utc'));bk=clock(b.get('kickoff_utc'))
            aq=clock(a.get('quote_observed_at_utc'));bq=clock(b.get('quote_observed_at_utc'))
            if not all((ak,bk,aq,bq)) or ak!=bk or abs((aq-bq).total_seconds())>120:
                holds['QUOTE_PAIR_KICKOFF_OR_CAPTURE_TIME_CONFLICT']+=2;continue
            if profit(a.get('odds')) is None or profit(b.get('odds')) is None:
                holds['INVALID_QUOTE_PAIR_ODDS']+=2;continue
            if mkt=='spreads':
                av=_v55_fh_finite(a.get('line'));bv=_v55_fh_finite(b.get('line'))
                if not all(math.isfinite(v) for v in (av,bv)) or abs(av+bv)>1e-6:
                    holds['QUOTE_PAIR_OPPOSITE_SPREAD_INVALID']+=2;continue
            if mkt=='totals':
                av=_v55_fh_finite(a.get('line'));bv=_v55_fh_finite(b.get('line'))
                if not all(math.isfinite(v) for v in (av,bv)) or abs(av-bv)>1e-6:
                    holds['QUOTE_PAIR_TOTAL_MISMATCH']+=2;continue
        except (ValueError,TypeError,KeyError,OverflowError):
            holds['INVALID_QUOTE_PAIR_SOURCE']+=2;continue
        approved.extend(items)
    return approved,holds



def v55_live_market_rich_quote_features(paired_quotes, *, now=None):
    """Current bookmaker-observed features, preserving training orientation.

    Quotes are prevalidated two-sided same-book pairs. Use per-book HOME
    spreads and OVER totals (the exact historical model orientations).
    Distinct book snapshots are not opening captures; do NOT infer movements.
    Data is research shadow only and never creates a directional vote.
    """
    at=clock(now) if now is not None else datetime.now(timezone.utc)
    grouped=defaultdict(lambda:defaultdict(dict))
    for q in paired_quotes:
        gid=s(q.get('game_id'));mk=market(q.get('market'))
        book=s(q.get('book')).lower();side=s(q.get('side')).upper()
        observed=clock(q.get('quote_observed_at_utc'))
        kickoff=clock(q.get('kickoff_utc'))
        if (not gid or not book or mk not in ('spreads','h2h','totals')
            or observed is None or kickoff is None
            or observed>at or at>=kickoff):continue
        value=num(q.get('line')) if mk!='h2h' else num(q.get('odds'))
        if value is None:continue
        if mk=='spreads' and side!='HOME':continue
        if mk=='totals' and side!='OVER':continue
        if mk=='h2h' and side!='HOME':continue
        key=(mk,book)
        prev=grouped[gid][mk].get(book)
        if prev is None or observed>prev[0]:
            grouped[gid][mk][book]=(observed,value)
    by_game={}
    for gid,markets in grouped.items():
        features={}
        for mk,latest,books in (
            ('spreads','MARKET_SPREAD_LATEST','MARKET_SPREAD_BOOKS'),
            ('totals','MARKET_TOTAL_LATEST','MARKET_TOTAL_BOOKS')):
            values=[entry[1] for entry in markets.get(mk,{}).values()]
            if values:
                features[latest]=float(sum(values)/len(values))
                features[books]=float(len(values))
        # Historical H2H Value encoding is not independently verified
        # equivalent to current American odds. Leave that feature unknown.
        # Count actual verified HOME/OVER observations, not virtual open rows.
        count=sum(len(book_map) for book_map in markets.values())
        if count:features['MARKET_SNAPSHOT_COUNT']=float(count)
        by_game[gid]=features
    return by_game



# Persistent retrospective evidence, separate from original live capture.
V55_HISTORICAL_LIBRARY_SCHEMA='V55-HISTORICAL-DIRECTION-LIBRARY-20261203-R1'

def build_v55_saved_history(archive_path):
    """Build from the operator's saved research export; never train or discover rules."""
    import zipfile,gzip
    from ncaaf_v55_research import grade
    root='v55_historical_evidence/'
    receipts={}
    with zipfile.ZipFile(archive_path) as z:
        def read(name):
            raw=z.read(root+name);receipts[name]=hashlib.sha256(raw).hexdigest()
            return gzip.decompress(raw) if name.endswith('.gz') else raw
        def rows(name):
            return csv.DictReader(io.StringIO(read(name).decode('utf-8-sig')))
        def key(r):return int(r['season']),str(r['canonical_game_id'])
        fixtures={};bad=set();spread_refs=defaultdict(set)
        for r in rows('combined_edge_game_audit_latest.csv.gz'):
            k=key(r)
            if not 2013<=k[0]<=2025:continue
            h,a=num(r['home_final_score']),num(r['away_final_score'])
            if h is None or a is None or min(h,a)<0 or h!=int(h) or a!=int(a):continue
            v=(r['home_team'],r['away_team'],h,a)
            if k in fixtures and fixtures[k]!=v:bad.add(k)
            fixtures[k]=v
            line=num(r['home_spread_as_interpreted'])
            if r['market_source']=='VERIFIED_PREKICK_SNAPSHOT' and r['orientation']=='AS_RECORDED_HOME_SPREAD' and line is not None:
                spread_refs[k].add(line)
        fixtures={k:v for k,v in fixtures.items() if k not in bad}
        events={};conflicts=set();source_counts=Counter();excluded=Counter()
        def add(fam,sid,m,k,side,source):
            if fam not in BRAINS or not sid or k not in fixtures:return
            ht,at,h,a=fixtures[k]
            if m=='totals':excluded['TOTAL_REFERENCE_NOT_IN_EXPORT']+=1;return
            if side not in ('HOME','AWAY') or m not in ('spreads','h2h'):return
            line=None
            if m=='spreads':
                refs=spread_refs.get(k,set())
                if len(refs)!=1:excluded['SPREAD_REFERENCE_UNVERIFIED_OR_AMBIGUOUS']+=1;return
                line=next(iter(refs))*(1 if side=='HOME' else -1)
            outcome=grade(m,side,line,h,a)
            if not outcome:return
            ek=(fam,sid,m,*k);value=(side,line,outcome)
            if ek in events and events[ek][0]!=value:conflicts.add(ek)
            if ek not in events:events[ek]=(value,set())
            events[ek][1].add(source);source_counts[source]+=1
        for raw in read('frozen_brain_canonical_events_latest.jsonl').splitlines():
            r=json.loads(raw);k=(int(r['season']),str(r['cfbd_game_id']))
            if k not in fixtures:continue
            ht,at,_,_=fixtures[k];target=r['target']
            side='HOME' if target==ht else 'AWAY' if target==at else target if r['market']=='totals' else None
            add(r['brain'],r['system_id'],r['market'],k,side,'CANONICAL_SAVED_OCCURRENCE')
        for r in rows('seven_brain_game_input_audit_latest.csv.gz'):
            k=key(r)
            if k not in fixtures:continue
            ht,at,h,a=fixtures[k]
            if (r['home_team'],r['away_team'])!=(ht,at) or num(r['final_home_margin'])!=h-a:
                excluded['OOF_IDENTITY_OR_FINAL_MISMATCH']+=1;continue
            for fam in ('CORE','STAT'):
                margin=num(r[fam.lower()+'_margin_oof'])
                if margin is None:continue
                for m in ('spreads','h2h'):
                    refs=spread_refs.get(k,set())
                    if m=='spreads' and len(refs)!=1:continue
                    edge=margin+(next(iter(refs)) if m=='spreads' else 0)
                    if abs(edge)<=1e-7:continue
                    add(fam,'OOF_MARGIN_DIRECTION_V1',m,k,'HOME' if edge>0 else 'AWAY','SAVED_OOF_DIRECTION_NOT_EV_POLICY')
        # Preserve other saved evidence receipts without pretending their grades
        # share the same reference or prove original capture.
        for name in ('stage2_frozen_brain_events.csv','frozen_rule_evidence_v3.csv',
                     'expert_system_occurrences_canonical_v2.csv','current_manifest.json',
                     'qualified_independent_brains_v55_current.json','recovery_queue_latest.json',
                     'pregame_events_latest.jsonl.gz'):
            raw=z.read(root+name);receipts[name]=hashlib.sha256(raw).hexdigest()
    ledger=[];counts=defaultdict(lambda:defaultdict(Counter))
    for ek,(v,src) in sorted(events.items()):
        if ek in conflicts:continue
        fam,sid,m,year,gid=ek;side,line,outcome=v
        ledger.append([fam,sid,m,year,gid,side,line,outcome,sorted(src)])
        counts[(fam,sid,m)][str(year)][outcome]+=1
    summaries=[]
    for (fam,sid,m),years in sorted(counts.items()):
        yearly={y:{'wins':c['WIN'],'losses':c['LOSS'],'pushes':c['PUSH']} for y,c in years.items()}
        summaries.append({'family':fam,'system_id':sid,'market':m,'by_season':yearly,
                          'screen':v55_full_history_statistical_screen(yearly)})
    return {'schema':V55_HISTORICAL_LIBRARY_SCHEMA,'research_only':True,'bet_authority':0,
            'seasons':[2013,2025],'source_sha256':receipts,'source_counts':dict(source_counts),
            'excluded':dict(excluded),'conflicts_excluded':len(conflicts),'ledger':ledger,'systems':summaries,
            'limitations':['OOF_DIRECTION_NOT_HISTORICAL_POSITIVE_EV_POLICY','TOTALS_REFERENCE_NOT_IN_EXPORT',
                'FROZEN_DEFINITION_AND_FEATURE_VINTAGE_NOT_ATTESTED','MARKET_RICH_DIRECTION_NOT_VALIDATED',
                'EXPERT_AND_MINER_DEPENDENCIES_NOT_CERTIFIED']}

def _v55_r2_merge_history(games, team_map, refs, saved_events, oof_rows, replay_events, *, allowed):
    """One reference per game/market; no invented price or opener; dedup by exact identity."""
    from ncaaf_v55_research import grade
    fixtures={}; ledger={}; conflicts=set(); rejected=Counter(); reference_counts=Counter()
    for k,g in games.items():
        if not 2013<=k[0]<=2025 or g.get('role_verification_status')!='HOME_AWAY_VERIFIED':continue
        sides=team_map[k]
        h=[(t,r) for t,r in sides.items() if s(r.get('is_home_verified'))=='1']
        a=[(t,r) for t,r in sides.items() if s(r.get('is_home_verified'))=='0']
        if len(h)!=1 or len(a)!=1:continue
        hk,hr=h[0];ak,ar=a[0];hs,as_=num(hr.get('team_score')),num(ar.get('team_score'))
        if None in (hs,as_) or min(hs,as_)<0 or hs!=int(hs) or as_!=int(as_) or hs!=num(ar.get('opponent_score')) or as_!=num(hr.get('opponent_score')):continue
        fixtures[k]=(hk,ak,hs,as_)
    def add(fam,sid,m,k,target,source):
        if fam not in BRAINS or not sid or m not in ('spreads','h2h','totals') or k not in fixtures:
            rejected['INVALID_OR_UNMATCHED_IDENTITY']+=1;return
        if fam=='SYSTEM_MINER' and (sid,m) not in allowed:
            rejected['MINER_NOT_IN_CURRENT_LIBRARY']+=1;return
        hk,ak,h,a=fixtures[k]
        side=(target if target in ('OVER','UNDER') else None) if m=='totals' else ('HOME' if target==hk else 'AWAY' if target==ak else None)
        if side is None:rejected['TARGET_NOT_CANONICAL']+=1;return
        line,kind=(None,'FINAL_SCORE') if m=='h2h' else refs.get(m,{}).get(k,(None,None))
        if m!='h2h' and line is None:rejected['MISSING_REFERENCE_'+m]+=1;return
        if m=='spreads' and side=='AWAY':line=-line
        result=grade(m,side,line,h,a)
        if not result:rejected['UNGRADEABLE']+=1;return
        key=(fam,sid,m,*k);value=(side,line,result)
        if key in ledger and ledger[key][0]!=value:conflicts.add(key)
        if key not in ledger:ledger[key]=(value,set(),kind)
        ledger[key][1].add(source)
    for r in saved_events:
        add(family(r.get('brain')),s(r.get('system_id')),market(r.get('market')),(int(r['season']),s(r.get('cfbd_game_id'))),r.get('target'),r.get('_r2_source','CANONICAL_SAVED_OCCURRENCE'))
    for origin,rows in replay_events.items():
        for k,(target,_) in rows.items():add(*origin,k,target,'FIXED_RULE_REPLAY_REGRADING')
    for r in oof_rows:
        k=(int(r['season']),s(r['canonical_game_id']))
        if k not in fixtures:continue
        hk,ak,h,a=fixtures[k]
        if (r.get('home_team'),r.get('away_team'))!=(hk,ak) or num(r.get('final_home_margin'))!=h-a:
            rejected['OOF_IDENTITY_OR_FINAL_MISMATCH']+=1;continue
        for fam in ('CORE','STAT'):
            for m in ('spreads','h2h','totals'):
                pred=num(r.get(fam.lower()+('_total_oof' if m=='totals' else '_margin_oof')))
                if pred is None:rejected['MISSING_OOF_'+fam+'_'+m]+=1;continue
                line=refs.get(m,{}).get(k,(None,None))[0] if m!='h2h' else 0
                if line is None:continue
                edge=pred-line if m=='totals' else pred+line
                if abs(edge)<=1e-7:continue
                target=('OVER' if edge>0 else 'UNDER') if m=='totals' else (hk if edge>0 else ak)
                add(fam,'OOF_TOTAL_DIRECTION_V1' if m=='totals' else 'OOF_MARGIN_DIRECTION_V1',m,k,target,'SAVED_OOF_DIRECTION_NOT_EV_POLICY')
    output=[];counts=defaultdict(lambda:defaultdict(Counter))
    for key,(value,src,kind) in sorted(ledger.items()):
        if key in conflicts:continue
        output.append([*key,*value,sorted(src|{'REFERENCE:'+kind})]);counts[key[:3]][str(key[3])][value[2]]+=1;reference_counts[key[2]+':'+kind]+=1
    systems=[]
    for origin,years in sorted(counts.items()):
        yearly={y:{'wins':c['WIN'],'losses':c['LOSS'],'pushes':c['PUSH']} for y,c in years.items()}
        systems.append(dict(zip(('family','system_id','market'),origin),by_season=yearly,screen=v55_full_history_statistical_screen(yearly)))
    return {'ledger':output,'systems':systems,'excluded':dict(rejected),'conflicts_excluded':len(conflicts),'reference_counts':dict(reference_counts)}


def _v55_r2_qualification(doc, prior, receipts, attestations, *, now=None):
    """Link full history to proof review, without treating descriptive grades as attestations."""
    import ncaaf_v55_research as research
    old={(r.get('family'),r.get('system_id'),r.get('market','spreads')):r for r in (prior.get('candidate_diagnostics') or [])}
    occurrence_rows=defaultdict(list)
    for row in doc['ledger']:occurrence_rows[tuple(row[:3])].append(row[3:8])
    rows=[]
    for r in doc['systems']:
        key=(r['family'],r['system_id'],r['market']); prev=old.get(key,{})
        proof,holds=research._v55_qualification_evidence(key[0],key[1],receipts,attestations,r['by_season'])
        holds=set(holds)
        if not r['screen']['pass']:holds.add(r['screen']['reason'])
        if key[2]!='spreads':holds.add('MARKET_SPECIFIC_QUALIFICATION_CONTRACT_REQUIRED')
        # Existing proof is tied to its own reference and exact sample. A new
        # descriptive reference policy is not interchangeable with that proof.
        sample_matches_prior=bool(prev) and all({f:int(v.get(f,0)) for f in ('wins','losses','pushes')}==r['by_season'].get(str(y)) for y,v in (prev.get('by_season') or {}).items()) and set(map(str,(prev.get('by_season') or {})))==set(r['by_season'])
        occurrence_sha=sha(sorted(occurrence_rows[key]))
        if proof.get('historical_occurrence_sha256')!=occurrence_sha:holds.add('EXACT_HISTORICAL_OCCURRENCE_PROOF_LINK_MISSING')
        rows.append({**r,'historical_occurrence_sha256':occurrence_sha,'existing_registry_match':bool(prev),'sample_counts_match_prior':sample_matches_prior,'existing_proof_present':bool(proof),'qualification_holds':sorted(holds),'historical_qualification_ready':not holds,'original_execution_price_certified':False,'bet_authority':0})
    return {'schema':'V55_UNIFIED_HISTORICAL_QUALIFICATION_HANDOFF_R2','created_utc':(now or datetime.now(timezone.utc)).isoformat(),'status':'RESEARCH_EVIDENCE_LINKED_PROOF_REVIEW_REQUIRED','uses_2026_outcomes':False,'operator_approved':False,'bet_authority':0,'systems':rows,'candidate_count':len(rows),'statistical_pass_count':sum(r['screen']['pass'] for r in rows),'existing_registry_matches':sum(r['existing_registry_match'] for r in rows),'existing_proofs_present':sum(r['existing_proof_present'] for r in rows),'historical_qualification_ready_count':sum(r['historical_qualification_ready'] for r in rows),'hold_counts':dict(Counter(h for r in rows for h in r['qualification_holds']))}


def _v55_r2_provider_references(bq,games,team_map):
    """CFBD /lines only, exact ordered school identities; no timestamp inference."""
    import statistics
    table='sharplogger.sharp_data.ncaaf_archive_market_provider_quotes_v1'
    required={'season','game_id','home_team','away_team','provider','source_endpoint','spread_open','spread_quoted','total_open','total_quoted'}
    fields={f.name for f in bq.get_table(table).schema}
    if not required<=fields:raise ValueError('CFBD_PROVIDER_REFERENCE_SCHEMA:'+str(sorted(required-fields)))
    sql='SELECT '+','.join(sorted(required))+f' FROM `{table}` WHERE SAFE_CAST(season AS INT64) BETWEEN 2013 AND 2025 AND source_endpoint=\'/lines\''
    observed=defaultdict(lambda:defaultdict(set));holds=Counter()
    for rr in bq.query(sql).result(page_size=10000):
        r=dict(rr.items());y=num(r.get('season'))
        if y is None or y!=int(y):continue
        k=(int(y),_v55_live_id(r.get('game_id')));g=games.get(k)
        if not g or g.get('role_verification_status')!='HOME_AWAY_VERIFIED':continue
        ss=team_map[k]; h=[(t,v) for t,v in ss.items() if s(v.get('is_home_verified'))=='1'];a=[(t,v) for t,v in ss.items() if s(v.get('is_home_verified'))=='0']
        if len(h)!=1 or len(a)!=1:continue
        for names,field in ((h,'home_team'),(a,'away_team')):
            team,rec=names[0];name=_v55_cfbd_school_key(r.get(field))
            if not name or name not in {_v55_cfbd_school_key(team),_v55_cfbd_school_key(rec.get('source_team_label'))}:break
        else:
            provider=s(r.get('provider')).lower()
            if not provider:continue
            for field,low,high in (('spread_open',-100,100),('spread_quoted',-100,100),('total_open',1,150),('total_quoted',1,150)):
                v=num(r.get(field))
                if v is not None and low<=v<=high:observed[k,field][provider].add(v)
            continue
        holds['ORDERED_SCHOOL_IDENTITY_MISMATCH']+=1
    result=defaultdict(dict)
    for (k,field),books in observed.items():
        good={b:next(iter(v)) for b,v in books.items() if len(v)==1}
        holds['CONFLICTING_PROVIDER_VALUES']+=len(books)-len(good)
        vals=[v for b,v in good.items() if 'consensus' in b] or list(good.values())
        if not vals or max(vals)-min(vals)>7:
            holds['MISSING_OR_DISPERSED_PROVIDER_VALUES']+=1;continue
        result[field][k]=float(statistics.median(vals))
    return dict(result),{'status':'READ_CFBD_PROVIDER_REFERENCES','source':table,'games_by_field':{k:len(v) for k,v in result.items()},'holds':dict(holds),'original_capture_certified':False}


def build_v55_saved_history_r2(gcs,bq,bucket):
    """Explicit one-time recovery from existing CFBD sources and saved forecasts; no refit."""
    import gzip
    import ncaaf_v55_research as research
    root=f'gs://{bucket}/research/ncaaf/v55/'
    receipts={}
    def read(path):
        if path==V55_R12_HISTORICAL_REGISTRY_NAME:
            raw,receipts[path]=_v55_r12_historical_registry(gcs,bucket);return raw
        raw=research._obj_bytes(root+path,gcs);receipts[path]={'uri':root+path,'sha256':hashlib.sha256(raw).hexdigest()};return raw
    canonical=tuple(read('canonical_stage1/v5_2/'+n) for n in ('historical_cfbd_game_manifest_v5.csv','historical_cfbd_game_sides_v5.csv','stage1_canonical_ledger_v5_audit.json'))
    _,games,native,team_map,_=research._checked_canonical(*canonical)
    training,refs,source_audit=_v55_historical_grade_references(bq,canonical,games,native,team_map,{'spreads','totals'})
    # Prefer verified snapshots, then paired canonical opener, then existing
    # historical closing/archived references. Never use a fallback as a rule input.
    for k,ss in team_map.items():
        if games[k].get('role_verification_status')!='HOME_AWAY_VERIFIED':continue
        home=[r for r in ss.values() if s(r.get('is_home_verified'))=='1'];away=[r for r in ss.values() if s(r.get('is_home_verified'))=='0']
        if len(home)!=1 or len(away)!=1:continue
        l=num(home[0].get('retrospective_open_spread'));a=num(away[0].get('retrospective_open_spread'))
        if l is not None and a is not None and abs(l)<=100 and abs(l+a)<1e-7 and refs['spreads'].get(k,(None,None))[1]!='HISTORICAL_PREGAME_SNAPSHOT':refs['spreads'][k]=(l,'CANONICAL_PAIRED_OPEN_REFERENCE')
    try:
        provider,source_audit['cfbd_provider_references']=_v55_r2_provider_references(bq,games,team_map)
        for field,m,kind in (('spread_quoted','spreads','CFBD_PROVIDER_QUOTED_REFERENCE'),('spread_open','spreads','CFBD_PROVIDER_OPEN_REFERENCE'),('total_quoted','totals','CFBD_PROVIDER_QUOTED_REFERENCE'),('total_open','totals','CFBD_PROVIDER_OPEN_REFERENCE')):
            for k,line in provider.get(field,{}).items():refs[m].setdefault(k,(line,kind))
        # Original opener field only. Never substitute an untimed latest quote.
        for k,line in provider.get('total_open',{}).items():training.setdefault('opening_total',{}).setdefault(k,line)
    except Exception as exc:source_audit['cfbd_provider_references']={'status':'HOLD','error':str(exc)[:200]}
    for k,l in training.get('opening_total',{}).items():refs['totals'].setdefault(k,(l,'HISTORICAL_OPENING_REFERENCE'))
    # Preserve the R1 verified pregame reference when a warehouse snapshot is no
    # longer present. Check both canonical schools and final scores before use.
    try:
        values=defaultdict(set)
        for r in csv.DictReader(io.StringIO(gzip.decompress(read('ml/combined_edge_game_audit_latest.csv.gz')).decode('utf-8-sig'))):
            k=(int(r['season']),s(r['canonical_game_id']))
            if k not in games or games[k].get('role_verification_status')!='HOME_AWAY_VERIFIED':continue
            if r.get('market_source')!='VERIFIED_PREKICK_SNAPSHOT' or r.get('orientation')!='AS_RECORDED_HOME_SPREAD':continue
            ht,at=r.get('home_team'),r.get('away_team');ss=team_map[k]
            if ht not in ss or at not in ss or s(ss[ht].get('is_home_verified'))!='1' or s(ss[at].get('is_home_verified'))!='0':continue
            if num(r.get('home_final_score'))!=num(ss[ht].get('team_score')) or num(r.get('away_final_score'))!=num(ss[at].get('team_score')):continue
            l=num(r.get('home_spread_as_interpreted'))
            if l is not None and abs(l)<=100:values[k].add(l)
        for k,lines in values.items():
            if len(lines)==1 and refs['spreads'].get(k,(None,None))[1]!='HISTORICAL_PREGAME_SNAPSHOT':refs['spreads'][k]=(next(iter(lines)),'SAVED_VERIFIED_PREGAME_SNAPSHOT')
        source_audit['saved_r1_reference']={'status':'READ','unique_games':sum(len(v)==1 for v in values.values())}
    except Exception as exc:source_audit['saved_r1_reference']={'status':'HOLD','error':str(exc)[:200]}
    rules,_,uri,digest,evaluator=_v55_published_miner_library(gcs,bucket)
    receipts['CURRENT_EXECUTABLE_MINER']={'uri':uri,'sha256':digest}
    rulemap={('SYSTEM_MINER',r['rule_id'],r['market']):r for r in rules}
    events=[json.loads(line) for line in read('two_engine_roi/frozen_brain_canonical_events_latest.jsonl').splitlines() if line.strip()]
    oof=list(csv.DictReader(io.StringIO(gzip.decompress(read('ml/seven_brain_game_input_audit_latest.csv.gz')).decode('utf-8-sig'))))
    # Recover already-saved reconstructed Miner and expert occurrences before
    # evaluating any missing fixed-rule occurrences. Do not trust saved grades
    # at an unknown reference; use the original side and recompute at common line.
    recovery_sources={}
    def csv_source(path):
        return csv.DictReader(io.StringIO(read(path).decode('utf-8-sig')))
    def canonical_target(k,side):
        role={'HOME':'1','AWAY':'0'}.get(side)
        if role is None:return side if side in ('OVER','UNDER') else None
        names=[t for t,r in team_map.get(k,{}).items() if s(r.get('is_home_verified'))==role]
        return names[0] if len(names)==1 else None
    def append_event(fam,sid,m,k,target,source):
        if target and k in games and 2013<=k[0]<=2025:
            events.append({'brain':fam,'system_id':sid,'market':m,'season':k[0],'cfbd_game_id':k[1],'target':target,'_r2_source':source})
    try:
        accepted=0
        for r in csv_source('reconstructed_walkforward_evidence_v3/runs/20261104T164151703990Z/frozen_rule_evidence_v3.csv'):
            if r.get('identity_status') not in ('CFBD_EXACT_SOURCE_IDENTIFIER','CFBD_VERIFIED_METADATA_CROSSWALK'):continue
            key=('SYSTEM_MINER',s(r.get('rule_id')),market(r.get('market')))
            if key not in rulemap:continue
            k=(int(r['season']),s(r['cfbd_game_id']))
            if k not in games or games[k].get('role_verification_status')!='HOME_AWAY_VERIFIED':continue
            side=s(r['side']).upper();rule=rulemap[key]
            expected=('OVER' if rule['direction']=='PLAY_ON' else 'UNDER') if key[2]=='totals' else ('HOME' if rule['direction']=='PLAY_ON' else 'AWAY')
            # Historical rule must have the same direction contract as live.
            if side!=expected:continue
            target=canonical_target(k,side)
            if target:append_event(*key,k,target,'SAVED_RECONSTRUCTED_WALKFORWARD');accepted+=1
        recovery_sources['reconstructed_miner']={'status':'READ','matched_occurrences':accepted}
    except Exception as exc:recovery_sources['reconstructed_miner']={'status':'HOLD','error':str(exc)[:200]}
    try:
        accepted=0
        for r in csv_source('expert_occurrence_canonical_research_v2/runs/20261104T185841798046Z/expert_system_occurrences_canonical_v2.csv'):
            if r.get('identity_status')!='CFBD_VERIFIED_TWO_SCHOOL_DATE':continue
            k=(int(r['season']),s(r['cfbd_game_id'])); fam=family(r.get('expert_family'));sid=s(r.get('system_id'));m=market(r.get('market'))
            if k not in games or s(r.get('occurrence_game_date'))[:10]!=s(games[k].get('game_date'))[:10] or fam not in ('PATHI','BIG_AL') or m!='spreads':continue
            # Require recorded selected school and its opponent to map uniquely.
            names=[]
            for col in ('recommended_team','opponent'):
                name=_v55_cfbd_school_key(r.get(col)); hits=[t for t,v in team_map[k].items() if name and name in {_v55_cfbd_school_key(t),_v55_cfbd_school_key(v.get('source_team_label'))}]
                names.append(hits[0] if len(hits)==1 else None)
            if None in names or names[0]==names[1]:continue
            if canonical_target(k,s(r.get('selection_side')).upper())!=names[0]:continue
            append_event(fam,sid,m,k,names[0],'SAVED_CANONICAL_EXPERT_OCCURRENCE');accepted+=1
        recovery_sources['canonical_experts']={'status':'READ','matched_occurrences':accepted}
    except Exception as exc:recovery_sources['canonical_experts']={'status':'HOLD','error':str(exc)[:200]}
    # Reuse valid saved identities first; replay only gaps of the existing
    # frozen predicates. Same library evaluator, no discovery or model fitting.
    present={k:{} for k in rulemap}; conflict=set()
    for r in events:
        key=(family(r.get('brain')),s(r.get('system_id')),market(r.get('market')))
        if key not in rulemap:continue
        k=(int(r['season']),s(r['cfbd_game_id'])); target=r.get('target')
        if k not in games or (target not in team_map.get(k,{}) if key[2]!='totals' else target not in ('OVER','UNDER')):continue
        if key[2]!='h2h' and k not in refs[key[2]]:continue
        if k in present[key] and present[key][k][0]!=target:conflict.add((key,k))
        present[key][k]=(target,None)
    replay,replay_audit=_v55_replay_miner_history(bq,games,team_map,rulemap,evaluator,present,conflict,training.get('opening_total',{}),refs)
    doc=_v55_r2_merge_history(games,team_map,refs,events,oof,replay,allowed={(k[1],k[2]) for k in rulemap})
    doc.update(schema=V55_HISTORICAL_LIBRARY_SCHEMA,revision='R2',research_only=True,bet_authority=0,seasons=[2013,2025],source_sha256=receipts,miner_library_sha256=digest,reference_source_audit=source_audit,saved_occurrence_recovery=recovery_sources,replay_audit=replay_audit,limitations=['COMMON_RESEARCH_REFERENCE_NOT_ORIGINAL_EXECUTABLE_PRICE','OOF_DIRECTION_NOT_HISTORICAL_POSITIVE_EV_POLICY','CORE_STAT_TOTAL_OOF_REQUIRED_IF_NOT_EXPORTED','MARKET_RICH_DIRECTION_NOT_VALIDATED','EXPERT_AND_MINER_DEPENDENCIES_NOT_CERTIFIED'])
    prior=json.loads(read('qualified_independent_brains_v55_current.json'))
    # Source receipts from prior registry are not automatically trusted: check bytes.
    proof_receipts=dict(receipts)
    for name,rec in (prior.get('source_audit',{}).get('source_receipts') or {}).items():
        if not isinstance(rec,dict) or not s(rec.get('uri')).startswith('gs://'):continue
        try:
            raw=research._obj_bytes(rec['uri'],gcs)
            if hashlib.sha256(raw).hexdigest()==rec.get('sha256'):proof_receipts[name]=rec
        except Exception:continue
    try:attestations=json.loads(read('qualification_evidence/current.json'))
    except Exception:attestations={}
    if not isinstance(attestations,dict):attestations={}
    qualification=_v55_r2_qualification(doc,prior,proof_receipts,attestations)
    doc['qualification_handoff']=qualification
    raw=gzip.compress(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0);digest=hashlib.sha256(raw).hexdigest()
    path='research/ncaaf/v55/unified_historical_evidence/r2/'+digest+'.json.gz'
    store=gcs.bucket(bucket);store.blob(path).upload_from_string(raw,content_type='application/gzip')
    qualification.update(library_uri='gs://'+bucket+'/'+path,library_sha256=digest)
    qraw=json.dumps(qualification,sort_keys=True,allow_nan=False).encode();qhash=hashlib.sha256(qraw).hexdigest();qpath='research/ncaaf/v55/qualification_evidence/r2/'+qhash+'.json'
    store.blob(qpath).upload_from_string(qraw,content_type='application/json')
    return doc,{'status':'R2_PUBLISHED_RESEARCH_ONLY','uri':'gs://'+bucket+'/'+path,'sha256':digest,'qualification_uri':'gs://'+bucket+'/'+qpath,'qualification_sha256':qhash,'qualification_summary':{k:v for k,v in qualification.items() if k!='systems'},'ledger_count':len(doc['ledger']),'reference_counts':doc['reference_counts'],'excluded':doc['excluded'],'conflicts_excluded':doc['conflicts_excluded'],'replay_added_system_games':replay_audit.get('added_system_games',0),'saved_occurrence_recovery':recovery_sources,'reference_source_audit':source_audit,'bet_authority':0}


def _v55_r3_refresh_qualification(doc, gcs, bucket, *, now):
    """Reconcile immutable R2 grades with current proof, without rebuilding history.

    An approved older registry is independently valid for its own evidence;
    do not transplant its approval onto a different R2 sample.
    """
    root='research/ncaaf/v55/'
    store=gcs.bucket(bucket)
    def read(key):
        if key==V55_R12_HISTORICAL_REGISTRY_NAME:
            raw,_=_v55_r12_historical_registry(gcs,bucket)
        else:raw=store.blob(root+key).download_as_bytes()
        return json.loads(raw),hashlib.sha256(raw).hexdigest()
    prior={};attestations={};issues={};receipts={}
    try:prior,prior_sha=read('qualified_independent_brains_v55_current.json')
    except Exception as exc:issues['prior_registry']=type(exc).__name__;prior_sha=None
    try:
        attestations,proof_sha=read('qualification_evidence/current.json')
        if not isinstance(attestations,dict):raise ValueError('INVALID_PROOF_MAP')
    except Exception as exc:issues['proof_source']=type(exc).__name__;attestations={};proof_sha=None
    # Re-read only receipts actually referenced by an available proof. No API,
    # BQ replay or model fitting. Do not trust an unverified receipt in JSON.
    candidates=dict((prior.get('source_audit') or {}).get('source_receipts') or {})
    candidates.update(doc.get('source_sha256') or {})
    requested={s(r.get('pinned_source_name')) for r in attestations.values() if isinstance(r,dict)}
    for name in sorted(requested):
        rec=candidates.get(name) or {};uri=s(rec.get('uri'))
        if not uri.startswith('gs://'):continue
        try:
            b,k=uri[5:].split('/',1);raw=gcs.bucket(b).blob(k).download_as_bytes()
            if hashlib.sha256(raw).hexdigest()==rec.get('sha256'):receipts[name]=rec
            else:issues['receipt:'+name]='HASH_MISMATCH'
        except Exception as exc:issues['receipt:'+name]=type(exc).__name__
    report=_v55_r2_qualification(doc,prior,receipts,attestations,now=now)
    approved,hold=validate_v55_current_qualification(prior,raw_sha=prior_sha or '',now=now)
    report.update(prior_registry_sha256=prior_sha,proof_source_sha256=proof_sha,
        source_issues=issues,prior_registry_hold=hold,
        independently_approved_legacy_rule_count=len((approved or {}).get('rules') or {}),
        legacy_approval_not_transferred_to_r2=True)
    return report


def _v55_r3_engine_handoff(results, qualification, signals, quotes, boards, gcs, bucket, *, now):
    """Join R2 candidate identities to the existing guarded decision engine.

    All decisions are audit-only. The existing exact ROI certificate, original
    capture, opposing-side and live price safeguards remain authoritative.
    """
    uri=s(os.getenv('NCAAF_V55_ROI_REGISTRY_URI')) or 'gs://'+bucket+'/research/ncaaf/v55/two_engine_roi/current_registry.json'
    registry=None;registry_sha=None;registry_error=None
    try:
        if not uri.startswith('gs://'):raise ValueError('INVALID_ROI_REGISTRY_URI')
        b,k=uri[5:].split('/',1);raw=gcs.bucket(b).blob(k).download_as_bytes()
        registry=json.loads(raw);registry_sha=hashlib.sha256(raw).hexdigest()
    except Exception as exc:registry_error=type(exc).__name__
    # Reuse the authority implementation rather than a second approval engine.
    # Empty board price fields are fine: verified exact quotes are supplied.
    rows,engine=evaluate(boards,signals,registry,extra_quotes=list(quotes),now=now,allow_authority=False)
    def key(r,engine_row=False):
        return (s(r.get('game_id')),market(r.get('market')),s(r.get('side')).upper(),
            s(r.get('price_book' if engine_row else 'book')).lower(),
            num(r.get('price_spread' if engine_row else 'line')),
            num(r.get('price_odds' if engine_row else 'odds')),
            clock(r.get('quote_utc' if engine_row else 'quote_observed_at_utc')))
    decisions={}
    for row in rows:
        for c in json.loads(row.get('V55_Unified_Candidates_JSON') or '[]'):
            decisions[key(c,True)]=c
    qmap={(r['family'],r['system_id'],r['market']):r for r in qualification['systems']}
    counts=Counter();trace=[]
    for r in results:
        components=[tuple(c) for c in r['components']]
        holds=set();screen=r['historical_direction_screen']['screen']
        if not screen['pass']:holds.add('HISTORICAL_COMBINATION_SCREEN_NOT_PASSED')
        for component in components:
            q=qmap.get(component)
            if not q or not q.get('historical_qualification_ready'):
                holds.add('COMPONENT_PROOF_NOT_READY')
        c=decisions.get(key(r));expected={a+'|'+b for a,b,_ in components}
        certified=bool(c and c.get('certificate_id') and set(c.get('qualified_family_keys') or [])==expected)
        if not certified:holds.add('NO_EXACT_COMPONENT_ROI_CERTIFICATE')
        if not c:holds.add('NO_ORIGINAL_AUTHORITY_CANDIDATE_AT_EXACT_QUOTE')
        elif c.get('status')=='CERTIFIED_OPPOSING_SIDE_VETO':holds.add('CERTIFIED_OPPOSING_SIDE_VETO')
        status='HOLD' if holds else 'MATCHED_CERTIFICATE_AUDIT_ONLY'
        counts[status]+=1
        trace.append({'game_id':r['game_id'],'market':r['market'],'book':r['book'],'side':r['side'],'line':r['line'],'odds':r['odds'],
            'quote_observed_at_utc':r['quote_observed_at_utc'],'components':components,
            'historical_screen_pass':screen['pass'],'status':status,'holds':sorted(holds),
            'engine_status':c.get('status') if c else None,'certificate_id':c.get('certificate_id') if certified else None,'bet_authority':0})
    return {'status':'R3_DECISION_ENGINE_RECONCILED_AUDIT_ONLY','registry_uri':uri,'registry_sha256':registry_sha,
        'registry_error':registry_error,'registry_status':(registry or {}).get('status'),
        'engine_validated_certificates':engine['v55_validated_edge_certificates'],
        'engine_candidate_rows':engine['v55_candidate_rows'],'engine_authorized_bets':engine['v55_authorized_bet_rows'],
        'counts':dict(counts),'hold_counts':dict(Counter(h for r in trace for h in r['holds'])),
        'results':trace,'bet_authority':0,'authority_enabled_for_call':False}


# === R4: one guarded, market-specific historical decision input ===
# The R2 ledger is descriptive. Qualification consumes independently reviewed
# proof; it never manufactures a proof from a screen result or source hash.
V55_R4_POLICY = 'V55-UNIFIED-SEVEN-BRAIN-FULL-HISTORY-REPRICING-R4'
V55_R4_POLICY_STATUS = 'VERIFIED_FULL_HISTORY_CURRENT_PRICE_AUTHORITY'
V55_R4_PROBABILITY_BASIS = 'AUDITED_HISTORICAL_CONDITIONAL_WIN_RATE_REPRICED_AT_LIVE_ODDS'
V55_R4_MODEL_PRODUCER = 'V55_R4_ORIGINAL_POINT_FORECAST_CAPTURE'
V55_R4_MIN_EV = .02


def _v55_r4_quote_key(row, *, proposal=False):
    """Exact price identity. Normalized and raw quotes share the same key."""
    m=market(row.get('market'))
    return (s(row.get('game_id') or row.get('Game_ID')),m,s(row.get('side')).upper(),
            s(row.get('book')).lower(),None if m=='h2h' else num(row.get('quoted_line' if proposal else 'line')),
            num(row.get('quoted_odds' if proposal else 'odds')),
            clock(row.get('quote_observed_at_utc') or row.get('quote')))


def _v55_r4_occurrence_rows(history):
    return sorted([[int(y),s(g),v[0],v[1],v[2]] for (y,g),v in history.items()])


def _v55_r4_history_screen(history, *, odds=None):
    """Existing 80% stability screen for ATS/totals; price baseline for ML.

    A moneyline winner rate above 50% is not a betting edge. Use only the
    independently reviewed price-conditioned sample, not all ML winners.
    """
    years=defaultdict(Counter)
    for (year,_),(_,_,outcome) in history.items():years[str(year)][outcome]+=1
    by_year={y:{'wins':c['WIN'],'losses':c['LOSS'],'pushes':c['PUSH']} for y,c in years.items()}
    screen=v55_full_history_statistical_screen(by_year)
    if odds is not None:
        from scipy.special import betainc
        net=profit(odds)
        if net is None:raise ValueError('INVALID_MONEYLINE_PRICE')
        w,l=screen.get('wins',0),screen.get('losses',0)
        baseline=1/(1+net)
        sufficient=(w+l>=V55_HISTORY_MIN_DECISIONS and screen.get('participating_seasons',0)>=V55_HISTORY_MIN_SEASONS)
        posterior=float(betainc(l+1,w+1,1-baseline)) if sufficient else None
        screen=dict(screen,policy='V55-R4-PRICE-CONDITIONED-BETA11-80PCT',baseline_rate=baseline,
                    posterior_prob=posterior,reason='PASS_PRICE_CONDITIONED_SCREEN' if posterior is not None and posterior>=.8 else
                    'INSUFFICIENT_FULL_HISTORY_COVERAGE' if not sufficient else 'PRICE_CONDITIONED_POSTERIOR_BELOW_THRESHOLD')
        screen['pass']=posterior is not None and posterior>=.8
    return by_year,screen


def _v55_r4_current_ev(history, odds):
    """Expected return, not an assertion of realized historical sportsbook ROI.

    Beta(1,1) conditional win posterior; empirical decisive proportion retains
    pushes. 20th percentile is the agreed 80% one-sided uncertainty level.
    """
    from scipy.special import betaincinv
    w=sum(v[2]=='WIN' for v in history.values());l=sum(v[2]=='LOSS' for v in history.values())
    p=sum(v[2]=='PUSH' for v in history.values());n=w+l+p;net=profit(odds)
    if not n or not w+l or net is None:return None
    decisive=(w+l)/n
    mean=(w+1)/(w+l+2);lower=float(betaincinv(w+1,l+1,.20))
    return {'repriced_roi':decisive*(mean*net-(1-mean)),
            'repriced_lower_roi':decisive*(lower*net-(1-lower)),
            'win_probability':decisive*mean,'push_probability':p/n,
            'lose_probability':decisive*(1-mean),'conditional_win_probability':mean,
            'conditional_win_lower_80':lower,'wins':w,'losses':l,'pushes':p,'n':n}


def _v55_r4_proof_history(history, proof):
    """Use exact full ledger or a previously validated exact subset.

    R2 coverage expansion does not invalidate a reviewed earlier sample.
    A mere equality of aggregate W/L counts is not proof of row identity.
    """
    expected=s(proof.get('historical_occurrence_sha256'))
    if len(expected)!=64:return {},'EXACT_HISTORICAL_OCCURRENCE_PROOF_LINK_MISSING'
    if expected==sha(_v55_r4_occurrence_rows(history)):return history,None
    rows=proof.get('historical_occurrences')
    if not isinstance(rows,list) or not rows:return {},'HISTORICAL_SAMPLE_NOT_LINKED_TO_R2'
    try:
        subset={}
        for row in rows:
            if not isinstance(row,(list,tuple)) or len(row)!=5:raise ValueError('shape')
            y,g,side,line,outcome=row;k=(int(y),s(g));v=(s(side),num(line),s(outcome))
            if k in subset or history.get(k)!=v:raise ValueError('not exact subset')
            subset[k]=v
        if sha(_v55_r4_occurrence_rows(subset))!=expected:raise ValueError('hash')
    except (TypeError,ValueError,KeyError):return {},'HISTORICAL_SUBSET_IDENTITY_OR_HASH_MISMATCH'
    return subset,None


def _v55_r4_proof_validity(proof, history, m, receipts, *, combo=False):
    """Reusable existing reviewed full-history or chronological proof.

    Does not require a new season-forward retest for an already valid sample.
    Sources are checked against their pinned bytes before entry here. No R2
    research record or producer flag can substitute for independent review.
    """
    if not isinstance(proof,dict):return {},{'MISSING_INDEPENDENT_SYSTEM_ATTESTATION' if not combo else 'MISSING_COMBINATION_VALIDATION_PROOF'}
    holds=set();subset,err=_v55_r4_proof_history(history,proof)
    if err:holds.add(err)
    if proof.get('uses_2026_outcomes') is not False:holds.add('UNVERIFIED_2026_OUTCOME_EXCLUSION')
    receipt=receipts.get(s(proof.get('pinned_source_name'))) or {}
    if len(s(proof.get('pinned_source_sha256')))!=64 or receipt.get('sha256')!=proof.get('pinned_source_sha256'):
        holds.add('PINNED_SOURCE_HASH_NOT_VERIFIED')
    if proof.get('market','spreads')!=m:holds.add('MARKET_PROOF_MISMATCH')
    if proof.get('operator_approved') is not True:holds.add('QUALIFICATION_REVIEW_NOT_APPROVED')
    mode=proof.get('validation_type');hist=proof.get('historical_validation_audit') or {}
    if mode=='HISTORICAL_FULL_RECORD':
        if not (hist.get('status')=='PASS' and hist.get('audit_ref') and hist.get('discovery_controls_ref')
                and hist.get('source_sha256')==proof.get('pinned_source_sha256') and hist.get('selection_bias_reviewed') is True):
            holds.add('EXISTING_FULL_HISTORY_VALIDATION_EVIDENCE_NOT_LINKED')
    elif mode=='INDEPENDENT_ROLLING_FOLDS' and not combo:
        years,_=_v55_r4_history_screen(subset)
        rolling=v55_validate_rolling_folds(proof.get('rolling_folds'),years,proof.get('frozen_definition_sha256'))
        # Every decisive season in the selected sample must be covered by the
        # verified fold set, not just a favorable subset of the sample.
        if not rolling['pass'] or set(rolling.get('test_seasons',[]))!={int(y) for y,v in years.items() if v['wins']+v['losses']}:
            holds.add('INDEPENDENT_CHRONOLOGICAL_FOLDS_NOT_ATTESTED')
    else:
        # Retain the existing legacy proof contract only if it really describes
        # this exact evaluated sample. An older frozen date alone is not proof.
        frozen=clock(proof.get('definition_frozen_at_utc'));years={y for y,_ in subset}
        end=num(proof.get('selection_end_season'))
        if (not years or not frozen or frozen>=datetime(min(years),1,1,tzinfo=timezone.utc)
                or end is None or end>=min(years) or not proof.get('independent_preholdout_freeze_ref')
                or not proof.get('locked_holdout_ref') or combo):holds.add('INDEPENDENT_RULE_FREEZE_NOT_ATTESTED')
    fv=proof.get('pregame_feature_audit') or {}
    if not (fv.get('status')=='PASS' and fv.get('source_ref') and fv.get('leakage_audit_ref')
            and fv.get('all_features_available_before_game') is True):holds.add('PREGAME_FEATURE_VINTAGE_NOT_ATTESTED')
    multiple=proof.get('multiple_testing_audit') or {};ind=proof.get('source_independence_audit') or {}
    if not (multiple.get('status')=='PASS' and multiple.get('audit_ref') and
            (bool(multiple.get('historical_search_adjustment_ref')) if mode=='HISTORICAL_FULL_RECORD'
             else multiple.get('selection_without_holdout_outcomes') is True)):
        holds.add('MULTIPLE_TESTING_REVIEW_NOT_ATTESTED')
    if (combo or proof.get('source_independence_audit') is not None) and not (ind.get('status')=='PASS' and ind.get('audit_ref') and isinstance(ind.get('dependency_groups'),list) and any(s(v) for v in ind['dependency_groups'])):holds.add('SOURCE_INDEPENDENCE_NOT_ATTESTED')
    if not combo:
        recipe=proof.get('live_recipe') or {}
        definition=s(proof.get('live_definition_sha256') or proof.get('frozen_definition_sha256'))
        if not (recipe.get('role')=='directional' and recipe.get('market')==m and recipe.get('feature_parity_ref')
                and len(definition)==64):holds.add('LIVE_RULE_FIELD_RECIPE_NOT_ATTESTED')
    return subset,holds


def _v55_r4_intersection(samples):
    if not samples:return {}
    samples=sorted(samples,key=len)
    return {g:v for g,v in samples[0].items() if all(h.get(g)==v for h in samples[1:])}


def _v55_r23_original_reference_evidence(gcs,bucket,doc,bundle,receipt):
    """Read and persist original prekick reference evidence, no model work.

    Optional first-run warehouse source read. A subsequent refresh can reuse
    the checksum-pinned content-addressed result, without requerying history.
    The pointer is create-only and scoped to the pinned R2/R7 generations.
    """
    import gzip
    import ncaaf_v55_research as research
    if not receipt or len(s(receipt.get('sha256')))!=64:return {},{'status':'HOLD_R23_REFERENCE_PIN_REQUIRED'}
    scope={'history_sha256':bundle['history_sha256'],'r7_sha256':receipt['sha256'],'schema':'V55_R23_ORIGINAL_PREGAME_REFERENCE_V1'}
    root=V55_R7_ROOT+'r23_original_reference/';pointer=root+'by_scope/'+sha(scope)+'.json'
    store=gcs.bucket(bucket)
    try:
        raw=store.blob(pointer).download_as_bytes();ptr=json.loads(raw)
    except Exception:
        ptr=None
    def read_payload(p):
        if p.get('scope')!=scope:raise ValueError('R23_SOURCE_SCOPE_MISMATCH')
        checksum=s(p.get('sha256'));uri=s(p.get('uri'))
        if len(checksum)!=64 or uri!='gs://'+bucket+'/'+root+checksum+'.json.gz':raise ValueError('R23_SOURCE_PIN_MISMATCH')
        data=store.blob(root+checksum+'.json.gz').download_as_bytes()
        if hashlib.sha256(data).hexdigest()!=checksum:raise ValueError('R23_SOURCE_CHECKSUM_MISMATCH')
        out=json.loads(gzip.decompress(data))
        if out.get('scope')!=scope or out.get('uses_2026_outcomes') is not False or out.get('bet_authority')!=0:raise ValueError('R23_SOURCE_PAYLOAD_SCOPE_MISMATCH')
        refs={}
        for r in out['records']:
            y,g,m,line,proof=r;k=(int(y),s(g),m)
            if not 2013<=k[0]<=2025 or m not in ('spreads','totals') or k in refs or proof.get('line')!=line or proof.get('source')!='scores_with_features' or not proof.get('paired_books'):raise ValueError('R23_SOURCE_REFERENCE_INVALID')
            # Recompute pair arithmetic and prekick chronology from persisted
            # evidence; do not rely only on a PASS flag in the cache.
            books=set();vals=[];kickoffs=set()
            for book,home_at,away_at,kickoff,a,b in proof['paired_books']:
                h=clock(home_at);v=clock(away_at);kick=clock(kickoff);a=num(a);b=num(b)
                if not s(book) or book in books or not(h and v and kick and h<kick and v<kick and kick.year==k[0]) or a is None or b is None or abs(a+b if m=='spreads' else a-b)>1e-7:raise ValueError('R23_SOURCE_PAIR_INVALID')
                books.add(book);vals.append(a);kickoffs.add(kick)
            if not vals or len(kickoffs)!=1 or num(line) is None or abs(sum(vals)/len(vals)-line)>1e-9:raise ValueError('R23_SOURCE_REFERENCE_MEAN_MISMATCH')
            refs[k]=line
        return refs,{'status':'PASS_R23_ORIGINAL_REFERENCE_READBACK','receipt':{'uri':uri,'sha256':checksum},'source_audit':out['source_audit'],'game_market_references':len(refs)}
    if ptr is not None:
        try:return read_payload(ptr)
        except Exception as exc:return {},{'status':'HOLD_R23_REFERENCE_CACHE_INVALID','error':type(exc).__name__+':'+str(exc)[:200]}
    if os.getenv('NCAAF_V55_R23_VERIFY_ORIGINAL_INPUTS','0')!='1':return {},{'status':'R23_ORIGINAL_REFERENCE_READ_NOT_REQUESTED'}
    try:
        from google.cloud import bigquery
        pins=doc.get('source_sha256') or {};canonical=tuple(_v55_r7_read_source(gcs,pins,n) for n in V55_R7_CANONICAL)
        rows,audit=research.ml_historical_market_rows(client=bigquery.Client(project='sharplogger'),canonical_manifest=canonical[0],canonical_sides=canonical[1],canonical_audit=canonical[2],capture_reference_evidence=True)
        records=[]
        for row in rows:
            for m,proof in sorted((row.get('r23_exact_reference_evidence') or {}).items()):
                records.append([int(row['season']),s(row['game_id']),m,proof['line'],proof])
        if not records:return {},{'status':'HOLD_R23_NO_PAIRED_PREKICK_REFERENCE','source_audit':audit}
        payload={'scope':scope,'source_audit':audit,'records':records,'uses_2026_outcomes':False,'bet_authority':0}
        data=gzip.compress(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0);checksum=hashlib.sha256(data).hexdigest()
        rec=_v55_r7_write_immutable(gcs,bucket,root+checksum+'.json.gz',data,'application/gzip')
        ptr={**rec,'scope':scope};_v55_r7_write_immutable(gcs,bucket,pointer,json.dumps(ptr,sort_keys=True,separators=(',',':')).encode(),'application/json')
        return read_payload(ptr)
    except Exception as exc:return {},{'status':'HOLD_R23_ORIGINAL_REFERENCE_READ','error':type(exc).__name__+':'+str(exc)[:240]}


def _v55_r23_verified_reference_rows(origin, history, bundle, original_refs=None):
    """Return exact rows with independently checked prekick reference lines.

    R7 was checksum-verified and its occurrence hashes checked by the caller.
    An untimed archive, canonical opener alone, and R12 totals overlay alone
    are not evidence of prekick reference timing. Never filter by outcome.
    """
    record=(bundle.get('records') or {}).get('|'.join(origin),{})
    if (origin[2] not in ('spreads','totals') or not record.get('grade_integrity_verified')
            or record.get('uses_2026_outcomes') is not False
            or record.get('historical_occurrence_sha256')!=sha(_v55_r4_occurrence_rows(history))
            or record.get('record_sha256')!=sha({k:v for k,v in record.items() if k!='record_sha256'})):
        return {},{}
    rows={}; seen=set(); basis=Counter()
    for r in record.get('reference_row_checks') or []:
        if not isinstance(r,list) or len(r)!=7:return {},{}
        y,g,side,line,outcome,kind,flags=r; k=(y,g); v=(side,line,outcome)
        if k in seen or history.get(k)!=v:return {},{}
        seen.add(k); basis[kind]+=1
        if (origin[2]=='spreads' and kind=='SAVED_VERIFIED_PREGAME_SNAPSHOT'
                and 'SAVED_PREKICK_REFERENCE_MATCH' in flags):rows[k]=v
        # Match the actual recovered prekick market reference, never the final
        # score or a favorable alternate reference. Any original grade-line
        # basis can be independently corroborated by the exact observed line.
        original=(original_refs or {}).get((y,g,origin[2]));expected=line if side in ('HOME','OVER','UNDER') else -line if line is not None else None
        if original is not None and expected is not None and abs(original-expected)<=1e-9:rows[k]=v
    if seen!=set(history):return {},{}
    return rows,dict(basis)


def _v55_r23_direct_reference_scope(proof, origin, history, verified, bundle, receipt, receipts, *, original_refs=None, original_receipt=None):
    """Complete the exact-price gate from original regraded reference rows.

    All non-price methodology gates must independently pass the unchanged
    production validator. Do not invent approvals, historical odds, timing,
    or a pooled scope. Never override an existing price review (including HOLD).
    """
    if not isinstance(proof,dict) or proof.get('reference_repricing_audit') is not None:return proof,False
    if not receipt or len(s(receipt.get('sha256')))!=64 or not s(receipt.get('uri')):return proof,False
    if not _v55_r26f_reviewed_grade_scope(origin,history,proof,verified,bundle):return proof,False
    sample,holds=_v55_r4_proof_validity(proof,history,origin[2],receipts)
    if holds or not sample:return proof,False
    if original_refs and not (original_receipt and len(s(original_receipt.get('sha256')))==64 and s(original_receipt.get('uri'))):return proof,False
    rows,_=_v55_r23_verified_reference_rows(origin,history,bundle,original_refs)
    if verified.get(origin)!=history:
        # Only rows from the already approved exact subset can enter this scope.
        # R7 row integrity is checked above; independently observed prekick line required.
        for y,g,side,line,outcome,kind,flags in bundle['records']['|'.join(origin)]['reference_row_checks']:
            k=(y,g);v=(side,line,outcome)
            if sample.get(k)!=v:continue
            home_line=-line if origin[2]=='spreads' and side=='AWAY' else line
            obs=(original_refs or {}).get((y,g,origin[2]))
            if (origin[2]=='spreads' and kind=='SAVED_VERIFIED_PREGAME_SNAPSHOT' and 'SAVED_PREKICK_REFERENCE_MATCH' in flags) or (obs is not None and home_line is not None and abs(obs-home_line)<=1e-9):rows[k]=v
    rows={k:v for k,v in rows.items() if sample.get(k)==v}
    if not rows:return proof,False
    # A stratum with incomplete reference verification is not silently pruned.
    # Retain a side/line only when ALL rows in the reviewed sample match.
    strata=defaultdict(set); checked=defaultdict(set)
    for k,v in sample.items():strata[v[:2]].add(k)
    for k,v in rows.items():checked[v[:2]].add(k)
    good={sl for sl,keys in strata.items() if keys==checked.get(sl)}
    rows={k:v for k,v in rows.items() if v[:2] in good}
    if not rows:return proof,False
    out=dict(proof)
    out['reference_repricing_audit']={'status':'PASS','scope':'R23_DIRECT_VERIFIED_EXACT_SIDE_LINE',
        'audit_ref':receipt['uri']+'#'+ '|'.join(origin), 'reference_lines_eligible_for_repricing':True,
        'sides':sorted({v[0] for v in rows.values()}),'reference_receipt_sha256':receipt['sha256'],
        'reference_record_sha256':bundle['records']['|'.join(origin)]['record_sha256'],
        'original_reference_receipt':original_receipt,
        'reviewed_sample_sha256':sha(_v55_r4_occurrence_rows(sample)),
        'verified_reference_occurrences':_v55_r4_occurrence_rows(rows),
        'verified_reference_occurrence_sha256':sha(_v55_r4_occurrence_rows(rows)),
        'historical_odds_inferred':False,'realized_historical_roi_claimed':False,
        'r25_fixed_band_policy':'KEY_SAFE_TWO_SUBBANDS_V1'}
    return out,True


def _v55_r25_complete_model_method(proof, origin, history, verified, recipe_audit, receipts):
    """Complete only the historical validation portion of an existing reviewed
    CORE/STAT OOF record using the actual verified recipe and fold matrices.
    A model is not a mined rule; no separate Miner discovery receipt is needed.
    Multiplicity and pregame feature lineage remain independent gates.
    """
    if not isinstance(proof,dict) or proof.get('historical_validation_audit') is not None:return proof,False
    fam,sid,m=origin
    if fam not in ('CORE','STAT') or m not in ('spreads','totals') or sid!=('OOF_TOTAL_DIRECTION_V1' if m=='totals' else 'OOF_MARGIN_DIRECTION_V1') or proof.get('validation_type')!='HISTORICAL_FULL_RECORD':return proof,False
    if proof.get('operator_approved') is not True or proof.get('uses_2026_outcomes') is not False or verified.get(origin)!=history:return proof,False
    key='|'.join(origin); link=(recipe_audit.get('links') or {}).get(key) or {}; matrix=recipe_audit.get('r23_original_matrix_readback') or {}; oof=recipe_audit.get('oof_receipt') or {}
    name=f'FULL_{fam}_{"total" if m=="totals" else "margin"}'
    checked=(matrix.get('models') or {}).get(name) or {}
    if (recipe_audit.get('status')!='R11_RECIPE_EXPORT_VERIFIED' or link.get('status')!='RECIPE_AND_REFERENCE_SAMPLE_LINKED' or link.get('historical_occurrence_sha256')!=sha(_v55_r4_occurrence_rows(history)) or link.get('expected_live_definition_sha256')!=s(proof.get('live_definition_sha256') or proof.get('frozen_definition_sha256')) or checked.get('status')!='PASS_EXACT_ORIGINAL_FOLD_MATRICES' or matrix.get('r24_cache_status') not in ('PASS_REUSED_VERIFIED_MATRIX','PASS_PERSISTED_VERIFIED_MATRIX') or len(s(oof.get('sha256')))!=64 or not oof.get('uri')):return proof,False
    multiple=proof.get('multiple_testing_audit') or {}
    if multiple.get('status')!='PASS' or not multiple.get('audit_ref') or not multiple.get('historical_search_adjustment_ref'):return proof,False
    out=dict(proof)
    out['historical_validation_audit']={'status':'PASS','audit_ref':oof['uri'],'discovery_controls_ref':multiple['historical_search_adjustment_ref'],
        'source_sha256':proof.get('pinned_source_sha256'),'selection_bias_reviewed':True,
        'method':'R25_ORIGINAL_OOF_RECIPE_AND_MATRIX','oof_sha256':oof['sha256'],'recipe_sha256':link['recipe_sha256']}
    out['r25_oof_method_completed']=True
    # No feature, multiplicity, independence, price or approval flags invented.
    return out,True


def _v55_r25_price_band(market,line):
    """Predeclared market bands; never tune boundaries to observed wins.
    Spreads preserve favorite/dog direction and isolate common key numbers.
    Totals use fixed five-point bands. Current prices cannot extrapolate.
    """
    v=num(line)
    if v is None:return None
    if market=='totals':return ('TOTAL',math.floor(v/5)*5)
    if market!='spreads':return None
    a=abs(v);sgn=0 if v==0 else 1 if v>0 else -1
    keys=(0.,3.,7.,10.,14.,17.,21.,24.,28.)
    if a in keys:return ('SPREAD_KEY',sgn,a)
    for lo,hi in zip(keys,keys[1:]):
        if lo<a<hi:return ('SPREAD_INTERVAL',sgn,lo,hi)
    return ('SPREAD_INTERVAL',sgn,28.,100.) if 28<a<100 else None


def _v55_r25_pooled_price_sample(history, verified, q):
    """Conservative fixed-band pooling of complete verified reference cohorts.
    Every row in the band must be verified; no favorable subset, no extrapolation.
    For non-singleton bands, lower/upper half strata must each pass the existing
    80% posterior, EV and lower-EV checks. This is a conservative conditional
    scope, not a claim of historical realized ROI or proof of exact-line equality.
    """
    m=q['market'];line=num(q['line']);side=q['side'];band=_v55_r25_price_band(m,line)
    if band is None:return {},'R25_NO_SUPPORTED_REFERENCE_BAND'
    cohort={k:v for k,v in history.items() if v[0]==side and _v55_r25_price_band(m,v[1])==band}
    if not cohort or any(verified.get(k)!=v for k,v in cohort.items()):return {},'R25_INCOMPLETE_VERIFIED_REFERENCE_BAND'
    lines=[v[1] for v in cohort.values()]
    if not min(lines)<=line<=max(lines):return {},'R25_CURRENT_LINE_OUTSIDE_OBSERVED_SUPPORT'
    if band[0]=='SPREAD_KEY':return cohort,None
    mid=(band[1]+2.5 if band[0]=='TOTAL' else (band[2]+band[3])/2)
    x=lambda v:v[1] if m=='totals' else abs(v[1])
    halves=[{k:v for k,v in cohort.items() if (x(v)<mid)==lower} for lower in (True,False)]
    for h in halves:
        _,screen=_v55_r4_history_screen(h);ev=_v55_r4_current_ev(h,q['odds'])
        if not screen['pass'] or not ev or ev['repriced_roi']<V55_R4_MIN_EV or ev['repriced_lower_roi']<=0:return {},'R25_POOLED_SUBBAND_SUPPORT_OR_EV_INSUFFICIENT'
    return cohort,None


def _v55_r23_direct_qualification(histories,verified,bundle,receipt,recovery,recipe_audit,proofs,receipts, *, original_refs=None, original_audit=None):
    """Compute remaining qualification gates on the retained original sample.

    The actual proof compiler consumes completed exact-line scopes. Descriptive
    multiplicity across retained hypotheses is not a discovery-universe proof.
    No new training, discovery, future outcomes, or automatic review approval.
    """
    from scipy.stats import binomtest
    links={(r['family'],r['system_id'],r['market']):r for r in recovery.get('records',[])}
    tests=[];reports=[];completed=[]
    for o,h in sorted(histories.items()):
        if o[2] not in ('spreads','totals'):continue
        _,sc=_v55_r4_history_screen(h); w,l=sc['wins'],sc['losses']
        tests.append((float(binomtest(w,w+l,.5,alternative='greater').pvalue) if w+l else 1.,o))
    adjusted={};running=0.
    for i,(pv,o) in enumerate(sorted(tests)):
        running=max(running,min(1.,pv*(len(tests)-i)));adjusted[o]=(pv,running)
    for o,h in sorted(histories.items()):
        if o[2] not in ('spreads','totals'):continue
        key='|'.join(o);link=links.get(o,{})
        existing=proofs.get(key)
        scoped=_v55_r26f_reviewed_grade_scope(o,h,existing,verified,bundle)
        if verified.get(o)!=h and not scoped:continue
        review_sample,_err=_v55_r4_proof_history(h,existing) if scoped else (h,None)
        _,sc=_v55_r4_history_screen(review_sample)
        if not sc['pass'] and not existing:continue
        rows,basis=_v55_r23_verified_reference_rows(o,h,bundle,original_refs)
        stratum_total=Counter(v[:2] for v in h.values()); stratum_verified=Counter(v[:2] for v in rows.values())
        complete_strata=[{'side':sl[0],'line':sl[1],'games':n} for sl,n in sorted(stratum_total.items()) if n==stratum_verified.get(sl)]
        p=proofs.get(key)
        p2,changed=_v55_r23_direct_reference_scope(p,o,h,verified,bundle,receipt,receipts,original_refs=original_refs,original_receipt=(original_audit or {}).get('receipt'))
        if changed:proofs[key]=p2;completed.append(key)
        p=p2; _,holds=_v55_r4_proof_validity(p,h,o[2],receipts)
        r=(bundle.get('records') or {}).get(key,{})
        model=(recipe_audit.get('links') or {}).get(key,{})
        provenance=r.get('saved_prior_selection_evidence') or {}
        # R11 checks actual fold membership/forecast hashes and earlier-season
        # training. This does not establish that historical inputs were pregame.
        chronology={'model_oof_recipe_and_fold_membership_verified':model.get('status')=='RECIPE_AND_REFERENCE_SAMPLE_LINKED',
                    'saved_prior_selection_matches':provenance.get('matched_occurrences',0),
                    'historical_feature_vintage_certified':False}
        missing=[]
        if not link.get('expected_live_definition_sha256'):missing.append('EXACT_HISTORICAL_LIVE_PREDICATE_REQUIRED')
        if not p or 'PREGAME_FEATURE_VINTAGE_NOT_ATTESTED' in holds:missing.append('HISTORICAL_FEATURE_INPUT_LINEAGE_REQUIRED')
        if not p or holds & {'MULTIPLE_TESTING_REVIEW_NOT_ATTESTED','EXISTING_FULL_HISTORY_VALIDATION_EVIDENCE_NOT_LINKED','INDEPENDENT_CHRONOLOGICAL_FOLDS_NOT_ATTESTED','INDEPENDENT_RULE_FREEZE_NOT_ATTESTED'}:missing.append('ORIGINAL_SEARCH_SCOPE_AND_SELECTION_CONTROL_REQUIRED')
        if p and 'SOURCE_INDEPENDENCE_NOT_ATTESTED' in holds:missing.append('ORIGINAL_SOURCE_DEPENDENCY_REVIEW_FAILED')
        if not p or not (p.get('reference_repricing_audit') or {}).get('status')=='PASS':missing.append('EXACT_PREKICK_PRICE_SCOPE_OR_EXISTING_REVIEW_REQUIRED')
        reports.append({'family':o[0],'system_id':o[1],'market':o[2],'sample_sha256':sha(_v55_r4_occurrence_rows(h)),
            'statistical_screen':sc,'exact_definition_sha256':link.get('expected_live_definition_sha256'),
            'reference_basis_counts':basis,'direct_verified_prekick_reference_rows':len(rows),'fully_verified_reference_strata':complete_strata,
            'chronology':chronology,'retained_universe_raw_p':adjusted[o][0], 'retained_universe_holm_p':adjusted[o][1],
            'missing_evidence':missing,'remaining_proof_holds':sorted(holds), 'direct_price_scope_completed':changed})
    return {'status':'R23_DIRECT_REFERENCE_PRICE_AND_METHOD_GATE_COMPILER','systems':reports,
        'retained_universe_hypotheses':len(tests),'retained_universe_not_original_search_scope':True,'binomial_independence_assumption_not_certified':True,
        'direct_price_scopes_completed':completed,'proofs_created_from_unreviewed_statistics':0,
        'original_reference_source_recovery':original_audit or {},
        'uses_2026_outcomes':False,'new_discovery_or_refit':False,'bet_authority':0}


def _v55_r4_price_sample(history, proof, q):
    """No synthetic historical prices. Use a reviewed line/price contract.

    For spreads/totals the current side/line stratum is safe to reprice only
    if the reference grading policy was independently reviewed. A reviewed
    pooled policy is accepted if it explicitly covers the current line.
    ML requires verified actual historical odds joined to exact ledger rows.
    """
    m=q['market'];side=q['side'];line=q['line'];odds=q['odds']
    scope=proof.get('reference_repricing_audit') or {}
    if not (scope.get('status')=='PASS' and scope.get('audit_ref')):return {},'REFERENCE_REPRICING_NOT_REVIEWED'
    sides=scope.get('sides') or []
    if side not in sides:return {},'SIDE_OUTSIDE_REVIEWED_PRICE_SCOPE'
    if m=='h2h':
        if scope.get('scope')!='VERIFIED_HISTORICAL_MONEYLINE_PRICE_BAND' or scope.get('historical_odds_verified') is not True:
            return {},'MONEYLINE_PRICE_CONDITIONED_HISTORY_REQUIRED'
        if not scope.get('historical_price_source_ref') or not isinstance(scope.get('price_conditioned_occurrences'),list):
            return {},'MONEYLINE_ORIGINAL_PRICE_EVIDENCE_MISSING'
        lo=num(scope.get('min_american_odds'));hi=num(scope.get('max_american_odds'))
        if lo is None or hi is None or lo>hi or not lo<=odds<=hi:return {},'MONEYLINE_OUTSIDE_REVIEWED_PRICE_BAND'
        # Each historical price must be in the reviewed band and join exactly
        # to the same historical game, side, and outcome. A price-ref attestation
        # is pinned through the record's independently reviewed source receipt.
        sampled={}
        for r in scope['price_conditioned_occurrences']:
            try:
                y,g,hside,outcome,historical_odds=r;k=(int(y),s(g));v=(s(hside),None,s(outcome));ho=num(historical_odds)
                if k in sampled or history.get(k)!=v or profit(ho) is None or not lo<=ho<=hi:raise ValueError('bad price row')
                sampled[k]=v
            except (ValueError,TypeError,KeyError):return {},'MONEYLINE_HISTORICAL_PRICE_JOIN_INVALID'
        return {k:v for k,v in sampled.items() if v[0]==side},None
    if scope.get('reference_lines_eligible_for_repricing') is not True:return {},'REFERENCE_LINE_POLICY_NOT_ATTESTED'
    if scope.get('scope')=='R23_DIRECT_VERIFIED_EXACT_SIDE_LINE':
        if scope.get('reviewed_sample_sha256')!=sha(_v55_r4_occurrence_rows(history)):
            return {},'R23_REVIEWED_SAMPLE_HASH_DRIFT'
        verified={}
        try:
            for y,g,hs,hl,result in scope['verified_reference_occurrences']:
                k=(int(y),s(g));v=(hs,num(hl),result)
                if k in verified or history.get(k)!=v:raise ValueError('reference row mismatch')
                verified[k]=v
            if sha(_v55_r4_occurrence_rows(verified))!=scope.get('verified_reference_occurrence_sha256'):raise ValueError('reference hash mismatch')
        except (KeyError,TypeError,ValueError):return {},'R23_REFERENCE_SCOPE_INTEGRITY_FAILURE'
        exact={k:v for k,v in history.items() if v[0]==side and v[1]==line}
        if exact and any(verified.get(k)!=v for k,v in exact.items()):return {},'R23_EXACT_REFERENCE_STRATUM_NOT_VERIFIED'
        # Pool only for insufficient sample coverage, never to rescue a failing
        # exact-line edge. Scope includes all verified reference rows, and the
        # entire band must be verified. No historical odds are invented.
        _,exact_screen=_v55_r4_history_screen(exact)
        if exact and exact_screen.get('decisive_n',0)>=V55_HISTORY_MIN_DECISIONS and exact_screen.get('participating_seasons',0)>=V55_HISTORY_MIN_SEASONS:return exact,None
        if scope.get('r25_fixed_band_policy')=='KEY_SAFE_TWO_SUBBANDS_V1':return _v55_r25_pooled_price_sample(history,verified,q)
        if not exact:return {},'R23_EXACT_REFERENCE_STRATUM_NOT_VERIFIED'
        return exact,None
    if scope.get('scope')=='EXACT_SIDE_LINE':
        return {k:v for k,v in history.items() if v[0]==side and v[1]==line},None
    if scope.get('scope')=='AUDITED_POOLED_REFERENCE_LINES':
        lo=num(scope.get('min_line'));hi=num(scope.get('max_line'))
        if lo is None or hi is None or line is None or not lo<=line<=hi:return {},'LINE_OUTSIDE_REVIEWED_SCOPE'
        return {k:v for k,v in history.items() if v[0]==side and v[1] is not None and lo<=v[1]<=hi},None
    return {},'UNKNOWN_REFERENCE_REPRICING_SCOPE'


def _v55_r4_dependency_groups(origin, proof, event, miner_rules):
    """Conservative dependency lineage: labels are not independent votes."""
    fam,sid,_=origin
    supplied=(proof.get('source_independence_audit') or {}).get('dependency_groups')
    groups={s(x).upper() for x in supplied if s(x)} if isinstance(supplied,list) else set()
    if not groups:return set()  # no independence promotion from unreviewed labels
    for name in ('evidence_family_key','independence_group'):
        if s(event.get(name)):groups.add(s(event[name]).upper())
    groups.add('BRAIN:'+fam)
    if fam in ('CORE','STAT'):groups.add('CFBD_CORE_STAT_SHARED_MODELS')
    if fam=='SYSTEM_MINER':
        groups.add('SYSTEM_MINER_SHARED_FROZEN_DISCOVERY')
        for atom in (miner_rules.get(sid) or {}).get('atoms',[]):
            a=s(atom).upper()
            if 'PATHI' in a:groups.add('BRAIN:PATHI')
            if 'BIGAL' in a or 'BIG_AL' in a:groups.add('BRAIN:BIG_AL')
            if 'PTIDX' in a or 'META_PT' in a or 'PREDICTION_TRACKER' in a:groups.add('BRAIN:PREDICTION_TRACKER')
        if event.get('prediction_tracker_snapshot_ref'):groups.add('BRAIN:PREDICTION_TRACKER')
        if event.get('expert_context_capture_refs'):
            # Source references do not always identify which expert was used.
            groups.update(('BRAIN:PATHI','BRAIN:BIG_AL'))
    return groups


def _v55_r4_event_hold(event, origin, q, proof, at):
    if not event:return 'NO_ORIGINAL_LIVE_DIRECTIONAL_CAPTURE'
    if event.get('r18_unqualified_reference') is True:return 'R18_REFERENCE_RECIPE_NOT_HISTORICALLY_QUALIFIED'
    if event.get('producer')==V55_RECOVERED_MARKET_PRODUCER:return 'RECOVERED_MARKET_CONTEXT_NOT_ORIGINAL_DIRECTION'
    if not truth(event.get('direction_verified')) or not s(event.get('signal_capture_ref') or event.get('source_capture_ref')):
        return 'ORIGINAL_LIVE_SIGNAL_PROVENANCE_MISSING'
    obs=clock(event.get('signal_observed_at_utc'));quoted=clock(event.get('quote_observed_at_utc'));kick=clock(event.get('kickoff_utc'))
    if _v55_r4_quote_key(event)!=_v55_r4_quote_key(q) or kick!=clock(q.get('kickoff_utc') or q.get('kickoff')):
        return 'LIVE_SIGNAL_EXACT_PRICE_OR_KICKOFF_MISMATCH'
    if not _v55_signal_quote_sequence(event,obs,quoted,q,at):return 'LIVE_SIGNAL_CHRONOLOGY_INVALID'
    if not s(event.get('quote_capture_ref')) and event.get('original_event_created_prospectively') is not True:
        return 'LIVE_QUOTE_CAPTURE_PROVENANCE_MISSING'
    if origin[0]=='PATHI' and origin[1] in V55_PATHI_MOVEMENT_RECIPE_IDS and num(event.get('trigger_opening_spread')) is None:
        return 'PATHI_RECORDED_OPENER_REQUIRED'
    observed_definition=s(event.get('frozen_definition_sha256'))
    expected_definition=s(proof.get('live_definition_sha256') or proof.get('frozen_definition_sha256'))
    if len(observed_definition)!=64:return 'LIVE_RULE_DEFINITION_MISSING'
    if not expected_definition:return 'HISTORICAL_RULE_DEFINITION_NOT_LINKED'
    if observed_definition!=expected_definition:return 'LIVE_RULE_DEFINITION_DRIFT'
    # A model proposal is not a capture. Only the immutable R4 producer or a
    # verified original external model event may execute. The proof must bind
    # its exact model definition, not a different historical model recipe.
    if event.get('producer')==V55_R4_MODEL_PRODUCER:
        if event.get('original_event_created_prospectively') is not True or len(s(event.get('model_input_sha256')))!=64:
            return 'MODEL_FORECAST_CAPTURE_NOT_VERIFIED'
    return None


def _v55_r11_validate_recipe_export(manifest, rows):
    """Verify the per-fold prediction population, chronology and recipe identity.

    A reproducible training-recipe link is not pregame-vintage or selection-bias certification.
    """
    full=manifest.get('full_history_score_research') or {};meta=full.get('models') or {}
    indexed={};issues={};records={}
    for r in rows:
        key=(int(r['season']),s(r['canonical_game_id']))
        if not 2013<=key[0]<=2025 or not key[1] or key in indexed:raise ValueError('R11_OOF_DUPLICATE_OR_NONHISTORICAL_GAME')
        indexed[key]=r
    for fam in ('CORE','STAT'):
        for target in ('margin','total'):
            name=f'FULL_{fam}_{target}';m=meta.get(name) or {};a=(manifest.get('artifacts') or {}).get(name) or {}
            recipe=m.get('recipe') or {};d=s(m.get('recipe_sha256'));field=f'{fam.lower()}_{target}_oof'
            if (len(d)!=64 or sha(recipe)!=d or a.get('recipe_sha256')!=d or recipe.get('schema')!='V55_SCORE_RECIPE_R11'
                or recipe.get('model_name')!=name or recipe.get('target')!=m.get('target')
                or recipe.get('features')!=a.get('features') or recipe.get('fold_policy')!='TRAIN_STRICTLY_EARLIER_SEASONS'
                or recipe.get('season_max')!=2025 or recipe.get('season_min')!=2013 or len(s(a.get('sha256')))!=64):
                issues[name]='RECIPE_OR_ARTIFACT_IDENTITY_NOT_VERIFIED';continue
            byyear=defaultdict(list);bad=False
            for key,r in indexed.items():
                value=num(r.get(field))
                if value is None:continue
                end=num(r.get(name+'_train_end_season'))
                if r.get(name+'_recipe_sha256')!=d or end is None or not 2013<=end<key[0] or end!=int(end):bad=True;break
                byyear[key[0]].append([key[0],key[1],value])
            folds={}
            for f in m.get('folds') or []:
                y=int(f['season'])
                if y in folds:bad=True;break
                folds[y]=f
            if bad or not byyear or set(folds)!=set(byyear):issues[name]='OOF_FOLD_MEMBERSHIP_MISMATCH';continue
            for y,items in byyear.items():
                f=folds[y];items.sort(key=lambda r:r[1]);end=num(f.get('train_end_season'))
                if (end is None or not 2013<=end<y or len(items)!=f.get('test_games')
                    or sha(items)!=f.get('test_forecasts_sha256') or sha([r[:2] for r in items])!=f.get('test_ids_sha256')
                    or any(num(indexed[y,r[1]].get(name+'_train_end_season'))!=end for r in items)
                    or len(s(f.get('train_ids_sha256')))!=64 or len(s(f.get('train_matrix_sha256')))!=64):bad=True;break
            if bad or sum(map(len,byyear.values()))!=m.get('oof_games'):issues[name]='OOF_FORECAST_HASH_OR_CHRONOLOGY_MISMATCH';continue
            records[name]={'recipe_sha256':d,'model_artifact_sha256':a['sha256'],'features':a['features'],
                           'oof_games':sum(map(len,byyear.values())),'folds':len(folds)}
    return indexed,records,issues


def _v55_r14_recipe_manifest(gcs,bucket,current_manifest):
    """Read the existing isolated R11 export only for identical model artifacts.

    The selected manifest is evidence metadata, not a model replacement.
    Hash and feature order must match all four CORE/STAT score artifacts.
    """
    def has_export(m):
        return ((m.get('full_history_score_research') or {}).get('seven_brain_game_audit') or {}).get('schema')=='V55_SEVEN_BRAIN_GAME_INPUT_AUDIT_R11'
    if has_export(current_manifest):return current_manifest,{'status':'CURRENT_R11_EXPORT_PRESENT'}
    uri=s(os.getenv('NCAAF_V55_R14_RECIPE_MANIFEST_URI'))
    if not uri:return current_manifest,{'status':'HOLD_ACTIVE_GENERATION_RECIPE_EXPORT_REQUIRED','bet_authority':0}
    if not uri.startswith('gs://'):return current_manifest,{'status':'HOLD_INVALID_R14_RECIPE_URI'}
    try:
        b,k=uri[5:].split('/',1);raw=gcs.bucket(b).blob(k).download_as_bytes();candidate=json.loads(raw)
        pin=s(os.getenv('NCAAF_V55_R14_RECIPE_MANIFEST_SHA256'))
        digest=hashlib.sha256(raw).hexdigest()
        if pin and digest!=pin:raise ValueError('RECIPE_MANIFEST_CHECKSUM_MISMATCH')
        if not has_export(candidate):raise ValueError('ISOLATED_R11_EXPORT_REQUIRED')
        original=current_manifest.get('artifacts') or {};recovered=candidate.get('artifacts') or {}
        mismatches=[]
        for fam in ('CORE','STAT'):
            for target in ('margin','total'):
                name=f'FULL_{fam}_{target}';a=original.get(name) or {};c=recovered.get(name) or {}
                if (len(s(a.get('sha256')))!=64 or a.get('sha256')!=c.get('sha256') or not a.get('features') or a.get('features')!=c.get('features')):mismatches.append(name)
        if mismatches:return current_manifest,{'status':'HOLD_ISOLATED_RECIPE_MODEL_ARTIFACT_MISMATCH','uri':uri,'sha256':digest,'models':mismatches,'bet_authority':0}
        return candidate,{'status':'R14_ISOLATED_RECIPE_MANIFEST_EXACT_ARTIFACT_MATCH','uri':uri,'sha256':digest,'bet_authority':0}
    except Exception as exc:return current_manifest,{'status':'HOLD_ISOLATED_RECIPE_MANIFEST','uri':uri,'error':type(exc).__name__+':'+str(exc)[:200],'bet_authority':0}


def _v55_r14_model_reference_capture_valid(event,q,at):
    """Exact quote, point direction and actual captured artifact; no recipe approval."""
    if event.get('producer')!=V55_R4_MODEL_PRODUCER or event.get('original_event_created_prospectively') is not True:return False
    if not truth(event.get('direction_verified')) or not s(event.get('signal_capture_ref') or event.get('source_capture_ref')):return False
    if not s(event.get('quote_capture_ref')) or len(s(event.get('model_artifact_sha256')))!=64 or len(s(event.get('model_input_sha256')))!=64:return False
    if _v55_r4_quote_key(event)!=_v55_r4_quote_key(q):return False
    obs=clock(event.get('signal_observed_at_utc'));quoted=clock(event.get('quote_observed_at_utc'));kick=clock(event.get('kickoff_utc'))
    if not (obs and quoted and kick and quoted<=obs<=at<kick and kick==clock(q.get('kickoff_utc') or q.get('kickoff'))):return False
    m=market(event.get('market'));side=s(event.get('side')).upper();fam=family(event.get('source_family'))
    if fam not in ('CORE','STAT') or m not in ('spreads','totals','h2h'):return False
    if event.get('system_id')!=('OOF_TOTAL_DIRECTION_V1' if m=='totals' else 'OOF_MARGIN_DIRECTION_V1'):return False
    p=num(event.get('predicted_home_margin_or_total'));line=num(event.get('line'))
    if p is None or (m!='h2h' and line is None):return False
    if m=='totals':return side in ('OVER','UNDER') and (p-line)*(1 if side=='OVER' else -1)>1e-7
    return side in ('HOME','AWAY') and p*(1 if side=='HOME' else -1)+(line if m=='spreads' else 0)>1e-7


def _v55_r14_capture_reference_grades(histories,signals,quotes,*,at,recipe_audit=None):
    """Reuse pinned historical reference grades after all current captures exist.

    No new history SQL, replay, approved proof or executable ROI inferred.
    Separate exact original captures from positive-EV proposals and old quotes.
    """
    qmap={(_v55_r4_quote_key(q),clock(q.get('kickoff_utc') or q.get('kickoff'))):q for q in quotes}
    links=(recipe_audit or {}).get('links') or {};counts={f:Counter() for f in sorted(BRAINS)};picks={};rejected=Counter()
    for e in signals:
        if not isinstance(e,dict):continue
        fam=family(e.get('source_family'));m=market(e.get('market'));sid=s(e.get('system_id'));o=(fam,sid,m)
        if fam not in BRAINS or not sid:continue
        q=qmap.get((_v55_r4_quote_key(e),clock(e.get('kickoff_utc'))))
        obs=clock(e.get('signal_observed_at_utc'));quoted=clock(e.get('quote_observed_at_utc'));kick=clock(e.get('kickoff_utc'))
        if not q or not(obs and quoted and kick and max(obs,quoted)<=at<kick) or not truth(e.get('direction_verified')) or not s(e.get('signal_capture_ref') or e.get('source_capture_ref')):
            rejected['NOT_EXACT_CURRENT_ORIGINAL_CAPTURE']+=1;continue
        if e.get('producer')==V55_RECOVERED_MARKET_PRODUCER:continue
        if fam in ('CORE','STAT') and sid in ('OOF_MARGIN_DIRECTION_V1','OOF_TOTAL_DIRECTION_V1') and not _v55_r14_model_reference_capture_valid(e,q,at):
            rejected['MODEL_REFERENCE_CAPTURE_INVALID']+=1;continue
        key=(o,_v55_r4_quote_key(e),kick)
        old=picks.get(key)
        if old is None or obs>clock(old.get('signal_observed_at_utc')):picks[key]=e
    rows=[]
    for (o,k,kick),e in sorted(picks.items(),key=lambda kv:str(kv[0])):
        fam,sid,m=o;h=histories.get(o) or {};counts[fam]['exact_current_picks']+=1
        link=links.get('|'.join(o)) or {};linked=(link.get('status')=='RECIPE_AND_REFERENCE_SAMPLE_LINKED' and e.get('model_artifact_sha256')==link.get('model_artifact_sha256') and e.get('model_recipe_sha256')==link.get('recipe_sha256') and e.get('frozen_definition_sha256')==link.get('expected_live_definition_sha256'))
        q=qmap[k,kick];norm=quote_normal(q,at)
        diag=_v55_r6_reference_diagnostic(h,norm) if h and norm is not None else {'status':'HOLD_NO_CURRENT_REFERENCE_SAMPLE' if h else 'HOLD_NO_SAVED_DIRECTION_HISTORY','research_only':True,'bet_authority':0}
        if h:counts[fam]['saved_history_matched_picks']+=1
        if linked:counts[fam]['recipe_linked_picks']+=1
        counts[fam][diag['status']]+=1
        rows.append({'source_family':fam,'system_id':sid,'market':m,'game_id':k[0],'side':k[2],'book':k[3],'line':k[4],'odds':k[5],'quote_observed_at_utc':k[6].isoformat(),'kickoff_utc':kick.isoformat(),'signal_capture_ref':s(e.get('signal_capture_ref') or e.get('source_capture_ref')),'historical_reference_games':len(h),'reference_status':diag['status'],'reference_diagnostic':diag,'model_recipe_linked':linked if fam in ('CORE','STAT') else None,'research_only':True,'bet_authority':0})
    return {'status':'R14_ORIGINAL_CAPTURE_REFERENCE_HANDOFF','by_family':{f:dict(c) for f,c in counts.items()},'rejected':dict(rejected),'picks':rows,'history_is_reference_not_approved_proof':True,'bet_authority':0}


V55_R25_R24_AUDIT_SHA='1da4b11a0a4c0a75832334ca7958fc6655c23dab718a9b6d0dc58e0d8ef2ed62'
V55_R25_R24_AUDIT_PATH='research/ncaaf/v55/live_scoring_audit/runs/20261210T141749281808Z/audit.json'


def _v55_r25_migrate_matrix_audit(raw, manifest, canonical_pins):
    """Migrate only the exact reviewed R24 audit bytes supplied by the operator.

    R24 JSON default=str serialized a numpy.bool_ as 'True'. Normalize only
    that known field in the pinned audit, independently checking the fold's
    original train_end_season, recipe identity, artifact identity and matrix hash.
    This is historical readback reuse, NOT historical feature vintage proof.
    """
    import copy
    if hashlib.sha256(raw).hexdigest()!=V55_R25_R24_AUDIT_SHA:raise ValueError('R25_R24_AUDIT_PIN_MISMATCH')
    d=json.loads(raw);q=d['scoring']['saved_historical_direction_research']['r4_qualification'];r=q['r11_model_recipe_linkage']
    if d.get('bet_authority')!=0 or q.get('backend_revision')!='R24_MATRIX_CACHE_AND_DIRECTIONAL_DEPENDENCY_GATE' or r.get('status')!='R11_RECIPE_EXPORT_VERIFIED':raise ValueError('R25_WRONG_ORIGINAL_AUDIT')
    pins=q['r5_recovered_history_links']['source_receipts_from_pinned_r2']
    if any(pins.get(n)!=v or not v or len(s(v.get('sha256')))!=64 for n,v in canonical_pins.items()) or set(canonical_pins)!=set(V55_R7_CANONICAL):raise ValueError('R25_CANONICAL_PINS_CHANGED')
    src=r['r23_original_matrix_readback'];out=copy.deepcopy(src)
    models=manifest['full_history_score_research']['models'];arts=manifest['artifacts']
    oof=manifest['full_history_score_research']['seven_brain_game_audit']; tr=oof['transport_verification']
    if r.get('oof_receipt')!={'uri':oof['uri'],'sha256':tr['sha256']} or tr.get('verified') is not True:raise ValueError('R25_OOF_EXPORT_CHANGED')
    if out.get('status')!='R23_EXACT_FOLD_MATRIX_READBACK' or out.get('source_audit',{}).get('status')!='CFBD_PRIOR_MATRIX_BUILT' or out.get('source_audit',{}).get('matched_games')!=out.get('canonical_games'):raise ValueError('R25_ORIGINAL_MATRIX_SOURCE_NOT_VERIFIED')
    for n,entry in out['models'].items():
        meta=models[n]; original=r['models'][n];a=arts[n]
        if original['recipe_sha256']!=meta['recipe_sha256'] or original['model_artifact_sha256']!=a['sha256'] or original['features']!=a['features'] or sha(meta['recipe'])!=meta['recipe_sha256']:raise ValueError('R25_ORIGINAL_RECIPE_CHANGED')
        expected={int(f['season']):f for f in meta['folds']}
        if len(entry['folds'])!=len(expected) or original['folds']!=len(expected):raise ValueError('R25_ORIGINAL_FOLD_SET_CHANGED')
        for f in entry['folds']:
            ef=expected[f['season']]; checks=f['checks']
            if checks.get('earlier_train_seasons') not in (True,'True') or not 2013<=int(ef['train_end_season'])<int(f['season'])<=2025:raise ValueError('R25_ORIGINAL_TRAIN_CHRONOLOGY_INVALID')
            checks['earlier_train_seasons']=True
            if any(v is not True for v in checks.values()) or f.get('pass') is not True or f.get('train_matrix_sha256')!=ef.get('train_matrix_sha256'):raise ValueError('R25_ORIGINAL_FOLD_CHECK_FAILED')
    out.pop('r24_cache_status',None);out['r25_migration']={'audit_sha256':V55_R25_R24_AUDIT_SHA,'audit_path':V55_R25_R24_AUDIT_PATH,'normalization':'PINNED_R24_NUMPY_BOOL_JSON_ONLY','model_refit':False}
    return out


def _v55_r24_matrix_cache(gcs,bucket,manifest,canonical_pins,build):
    """Immutable matrix verification receipt, scoped to exact recipes and CFBD pins.

    A cache hit proves historical matrix identity only, not pregame availability.
    Explicit original-input verification forces a fresh read; ordinary refresh reuses
    the immutable receipt. No training, publication of authority, or inferred vintage.
    """
    names=[f'FULL_{fam}_{target}' for fam in ('CORE','STAT') for target in ('margin','total')]
    models=(manifest.get('full_history_score_research') or {}).get('models') or {}
    scope={'schema':'V55_R25_MATRIX_CACHE_V1','canonical':canonical_pins,
           'models':{n:sha(models.get(n) or {}) for n in names}}
    root=V55_R7_ROOT+'r25_matrix_verification/'; path=root+sha(scope)+'.json'
    def validate(out):
        if out.get('feature_vintage_inferred') is not False or out.get('training_or_refit_performed') is not False or out.get('bet_authority')!=0:return False
        if set(out.get('models',{}))!=set(names):return False
        for n in names:
            expected={int(f['season']):f for f in models.get(n,{}).get('folds',[])}
            actual=out['models'][n]; folds=actual.get('folds',[])
            if not expected or len(folds)!=len(expected) or {f['season'] for f in folds}!=set(expected):return False
            if actual.get('status')!='PASS_EXACT_ORIGINAL_FOLD_MATRICES':return False
            for f in folds:
                if f.get('pass') is not True or set(f.get('checks',{}))!={'train_ids','train_matrix','test_ids','train_count','test_count','earlier_train_seasons'} or not all(v is True for v in f['checks'].values()) or f.get('train_matrix_sha256')!=expected[f['season']].get('train_matrix_sha256'):return False
        return True
    # Prefer existing immutable verification on every refresh.
    try:
        raw=gcs.bucket(bucket).blob(path).download_as_bytes(); payload=json.loads(raw)
        if payload.get('scope')!=scope or payload.get('audit_sha256')!=sha(payload['audit']) or not validate(payload['audit']):raise ValueError('R25_MATRIX_CACHE_INVALID')
        return dict(payload['audit'],r24_cache_status='PASS_REUSED_VERIFIED_MATRIX',r24_receipt={'uri':'gs://'+bucket+'/'+path,'sha256':hashlib.sha256(raw).hexdigest()})
    except Exception as cache_exc:
        cache_error=type(cache_exc).__name__+':'+str(cache_exc)[:180]
    try:
        old=gcs.bucket(bucket).blob(V55_R25_R24_AUDIT_PATH).download_as_bytes()
        out=_v55_r25_migrate_matrix_audit(old,manifest,canonical_pins)
        if not validate(out):raise ValueError('R25_MIGRATED_FOLD_CHECKS_INCOMPLETE')
    except Exception as exc:
        if build is None:return {'status':'HOLD_R25_MATRIX_CACHE_NOT_AVAILABLE','error':cache_error,'migration_error':type(exc).__name__+':'+str(exc)[:180]}
        out=build()
    if not validate(out):return dict(out,r24_cache_status='HOLD_MATRIX_CHECKS_INCOMPLETE')
    payload={'scope':scope,'audit':out,'audit_sha256':sha(out)}
    raw=json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    try:
        receipt=_v55_r7_write_immutable(gcs,bucket,path,raw,'application/json')
        return dict(out,r24_cache_status='PASS_PERSISTED_VERIFIED_MATRIX',r24_receipt=receipt)
    except Exception as exc:return dict(out,r24_cache_status='HOLD_MATRIX_CACHE_WRITE',r24_cache_error=type(exc).__name__+':'+str(exc)[:180])


def _v55_r24_directional_dependency(samples):
    """Detect identical directional game sets despite differing line/grade values.

    No arbitrary correlation threshold or inference of independence from low overlap.
    """
    fingerprints=[sha(sorted((int(y),str(g),v[0]) for (y,g),v in h.items())) for h in samples if h]
    return len(fingerprints)!=len(set(fingerprints))


def _v55_r11_model_history_links(gcs,bucket,doc,histories,signals,recovery,verified_reference_history=None, *, active_manifest=None):
    """Attach actual model-recipe evidence to the saved CFBD occurrence sample.

    Never overwrite the original pinned ledger; new totals are a separately identified
    reference overlay. No inferred independence, review, or production certificate.
    """
    import gzip
    import ncaaf_v55_research as research
    uri=s(os.getenv('NCAAF_V55_ML_MANIFEST_URI')) or f'gs://{bucket}/research/ncaaf/v55/ml/current_manifest.json'
    def read_uri(u):
        if not u.startswith('gs://'):raise ValueError('R11_INVALID_SOURCE_URI')
        b,k=u[5:].split('/',1);return gcs.bucket(b).blob(k).download_as_bytes()
    if active_manifest is None:
        manifest_raw=read_uri(uri);manifest=json.loads(manifest_raw)
    else:
        manifest=active_manifest
        manifest_raw=json.dumps(manifest,sort_keys=True,default=str,allow_nan=False).encode()
        uri='IN_MEMORY_SCORING_MANIFEST'
    manifest,manifest_recovery=_v55_r14_recipe_manifest(gcs,bucket,manifest)
    manifest_digest=manifest_recovery.get('sha256') if manifest_recovery['status']=='R14_ISOLATED_RECIPE_MANIFEST_EXACT_ARTIFACT_MATCH' else hashlib.sha256(manifest_raw).hexdigest()
    if manifest_recovery['status']=='R14_ISOLATED_RECIPE_MANIFEST_EXACT_ARTIFACT_MATCH':uri=manifest_recovery['uri']
    audit=(manifest.get('full_history_score_research') or {}).get('seven_brain_game_audit') or {}
    if audit.get('schema')!='V55_SEVEN_BRAIN_GAME_INPUT_AUDIT_R11':
        return {'status':'HOLD_HISTORICAL_RECIPE_EXPORT_REQUIRED','manifest_uri':uri,'r14_manifest_recovery':manifest_recovery,'bet_authority':0}, {}, {}
    rec=audit.get('transport_verification') or {};raw=read_uri(s(audit.get('uri')))
    if hashlib.sha256(raw).hexdigest()!=rec.get('sha256') or not rec.get('verified'):raise ValueError('R11_OOF_AUDIT_HASH_MISMATCH')
    indexed,models,issues=_v55_r11_validate_recipe_export(manifest,csv.DictReader(io.StringIO(gzip.decompress(raw).decode('utf-8-sig'))))
    # Canonical role and score verification uses the actual pinned R2 receipts.
    receipts=doc.get('source_sha256') or {}
    canonical=tuple(_v55_r7_read_source(gcs,receipts,n) for n in V55_R7_CANONICAL)
    _,games,_,team_map,_=research._checked_canonical(*canonical)
    fixtures=_v55_r7_canonical_fixtures(games,team_map)
    refs=defaultdict(set)
    for h in (verified_reference_history or {}).values():
        for k,(side,line,outcome) in h.items():
            if side in ('OVER','UNDER') and line is not None:refs[k].add(line)
    old={}
    try:
        original=_v55_r7_read_source(gcs,receipts,V55_R7_OOF)
        old={(int(r['season']),s(r['canonical_game_id'])):r for r in csv.DictReader(io.StringIO(gzip.decompress(original).decode('utf-8-sig')))}
    except Exception as exc:issues['original_oof']=type(exc).__name__+':'+str(exc)[:120]
    def forecast(k,fam,m):
        r=indexed.get(k);f=fixtures.get(k)
        if not r or not f or (r.get('home_team'),r.get('away_team'))!=(f['home'],f['away']) or num(r.get('final_home_margin'))!=f['hp']-f['ap']:return None
        return num(r.get(fam.lower()+('_total_oof' if m=='totals' else '_margin_oof')))
    links={(r['family'],r['system_id'],r['market']):r for r in recovery.get('records',[])}
    overlays={};summary={}
    for fam in ('CORE','STAT'):
        for m in ('spreads','h2h','totals'):
            target='total' if m=='totals' else 'margin';name=f'FULL_{fam}_{target}';model=models.get(name)
            o=(fam,'OOF_TOTAL_DIRECTION_V1' if m=='totals' else 'OOF_MARGIN_DIRECTION_V1',m);key='|'.join(o)
            if not model:summary[key]={'status':'HOLD_VERIFIED_RECIPE_NOT_AVAILABLE'};continue
            h=histories.get(o) or {};new={};mismatch=0
            if not h and m=='totals':
                for k,lines in refs.items():
                    if len(lines)!=1:continue
                    p=forecast(k,fam,m);line=next(iter(lines))
                    if p is None or abs(p-line)<=1e-7:continue
                    side='OVER' if p>line else 'UNDER';grade=_v55_r7_grade(m,side,line,fixtures[k])
                    if grade:new[k]=(side,line,grade)
                if new:overlays[o]=new;h=new
            elif h:
                for k,(side,line,outcome) in h.items():
                    p=forecast(k,fam,m);previous=num((old.get(k) or {}).get(fam.lower()+('_total_oof' if m=='totals' else '_margin_oof')))
                    if p is None or previous is None or abs(p-previous)>1e-9 or _v55_r7_grade(m,side,line,fixtures[k])!=outcome:
                        mismatch+=1;continue
                    edge=(p-line)*(1 if side=='OVER' else -1) if m=='totals' else p*(1 if side=='HOME' else -1)+(line or 0)
                    if edge<=1e-7:mismatch+=1
            if not h or mismatch:
                summary[key]={'status':'HOLD_SAVED_FORECAST_SAMPLE_NOT_REPRODUCED','sample_games':len(h),'mismatches':mismatch};continue
            definition=sha((V55_R4_MODEL_PRODUCER,name,model['model_artifact_sha256'],sha(model['features']),m,'POINT_DIRECTION'))
            observed=[e for e in signals if family(e.get('source_family'))==fam and market(e.get('market'))==m and e.get('producer')==V55_R4_MODEL_PRODUCER and e.get('model_artifact_sha256')==model['model_artifact_sha256']]
            matching=[e for e in observed if e.get('frozen_definition_sha256')==definition and e.get('model_recipe_sha256')==model['recipe_sha256']]
            # Old null-recipe captures are never rewritten. Exclude them individually
            # instead of letting them veto the verified recipe and newer exact events.
            mismatched=len(observed)-len(matching)
            record={**model,'status':'RECIPE_AND_REFERENCE_SAMPLE_LINKED','sample_games':len(h),'historical_occurrence_sha256':sha(_v55_r4_occurrence_rows(h)),
                    'expected_live_definition_sha256':definition,'live_matching_captures':len(matching),'r14_stale_or_unlinked_captures':mismatched,'overlay_reference_only':o in overlays,'bet_authority':0}
            summary[key]=record
            link=links.get(o)
            if link is None:
                link={'family':o[0],'system_id':o[1],'market':o[2],'occurrences':len(h),'statistical_screen':_v55_r4_history_screen(h)[1],
                      'historical_occurrence_sha256':record['historical_occurrence_sha256'],'source_occurrence_counts':{'R11_VERIFIED_OOF_REFERENCE_OVERLAY':len(h)},'operator_approved':False,'bet_authority':0}
                recovery['records'].append(link);links[o]=link
            link.update(identity_status='R11_MODEL_RECIPE_REFERENCE_SAMPLE_MATCH',expected_live_definition_sha256=definition,
                        historical_recipe_sha256=model['recipe_sha256'],model_artifact_sha256=model['model_artifact_sha256'])
    recovery['identity_counts']=dict(Counter(r['identity_status'] for r in recovery['records']))
    def build_matrix():
        from google.cloud import bigquery
        matrix,source=research.ml_cfbd_prior_training_rows(client=bigquery.Client(project='sharplogger'),canonical_manifest=canonical[0],canonical_sides=canonical[1],canonical_audit=canonical[2])
        out=research.v55_r23_verify_core_stat_fold_matrices(matrix,manifest);out['source_audit']=source
        return out
    try:
        matrix_audit=_v55_r24_matrix_cache(gcs,bucket,manifest,{n:receipts.get(n) for n in V55_R7_CANONICAL},build_matrix if os.getenv('NCAAF_V55_R23_VERIFY_ORIGINAL_INPUTS','0')=='1' else None)
    except Exception as exc:matrix_audit={'status':'HOLD_R24_ORIGINAL_MATRIX_READ','error':type(exc).__name__+':'+str(exc)[:200],'training_or_refit_performed':False}
    chronology={'status':'R25_CHRONOLOGY_READ_NOT_REQUESTED','bet_authority':0}
    if os.getenv('NCAAF_V55_R25_VERIFY_CFBD_CHRONOLOGY','0')=='1' and os.getenv('NCAAF_V55_R26_RECOVER_HISTORY','0')!='1':
        try:
            from google.cloud import bigquery
            chronology=research.v55_r25_cfbd_prior_chronology_read(bigquery.Client(project='sharplogger'),manifest)
        except Exception as exc:chronology={'status':'HOLD_R25_CFBD_CHRONOLOGY_READ','error':type(exc).__name__+':'+str(exc)[:200],'bet_authority':0}
    estimator_scope=_v55_r26g_read_estimator_scope(gcs,bucket,manifest,models)
    return {'status':'R11_RECIPE_EXPORT_VERIFIED','r26g_estimator_scope':estimator_scope,'manifest_uri':uri,'manifest_sha256':manifest_digest,'manifest_digest_kind':('CANONICAL_JSON' if active_manifest is not None and manifest_recovery['status']!='R14_ISOLATED_RECIPE_MANIFEST_EXACT_ARTIFACT_MATCH' else 'TRANSPORT_BYTES'),'r14_manifest_recovery':manifest_recovery,
            'oof_receipt':{'uri':audit['uri'],'sha256':rec['sha256']},'models':models,'links':summary,'issues':issues,
            'original_pregame_vintage_certified':False,'r23_original_matrix_readback':matrix_audit,'r25_cfbd_prior_chronology':chronology,'bet_authority':0},overlays,links


def _v55_r12_overlay_records(overlays, recipe_audit, base_verified):
    """A reference integrity supplement, not an independent qualification proof."""
    records={}; verified={}
    for origin,h in sorted(overlays.items()):
        key='|'.join(origin); link=(recipe_audit.get('links') or {}).get(key) or {}
        if (origin in base_verified or origin[0] not in ('CORE','STAT') or origin[2]!='totals'
                or link.get('status')!='RECIPE_AND_REFERENCE_SAMPLE_LINKED'
                or link.get('historical_occurrence_sha256')!=sha(_v55_r4_occurrence_rows(h))
                or link.get('sample_games')!=len(h) or not h):continue
        records[key]={'historical_occurrences':_v55_r4_occurrence_rows(h),
                      'historical_occurrence_sha256':link['historical_occurrence_sha256'],
                      'recipe_sha256':link['recipe_sha256'],'grade_integrity_verified':True,
                      'operator_approved':False,'bet_authority':0}
        verified[origin]=h
    return records,verified


def _v55_r12_reconcile_model_captures(signals, recipe_audit):
    """Only the current verified model artifact may originate its OOF signal.
    Leave nonmodel families intact, and do not rewrite any captured event."""
    links=recipe_audit.get('links') or {}; kept=[]; excluded=Counter()
    for e in signals:
        if not isinstance(e,dict):continue
        fam=family(e.get('source_family')); sid=s(e.get('system_id')); m=market(e.get('market'))
        if fam not in ('CORE','STAT') or sid not in ('OOF_MARGIN_DIRECTION_V1','OOF_TOTAL_DIRECTION_V1'):
            kept.append(e);continue
        link=links.get('|'.join((fam,sid,m))) or {}
        if link.get('status')!='RECIPE_AND_REFERENCE_SAMPLE_LINKED':
            excluded['UNVERIFIED_CURRENT_RECIPE']+=1;continue
        if (e.get('producer')!=V55_R4_MODEL_PRODUCER
                or e.get('model_artifact_sha256')!=link.get('model_artifact_sha256')
                or e.get('model_recipe_sha256')!=link.get('recipe_sha256')
                or e.get('frozen_definition_sha256')!=link.get('expected_live_definition_sha256')):
            excluded['INCOMPATIBLE_OR_STALE_MODEL_CAPTURE']+=1;continue
        kept.append(e)
    return kept,dict(excluded)


def _v55_r5_recover_history_links(doc, histories, library, digest, signals):
    """Recover verifiable identity/occurrence links from pinned R2 bytes.

    A rule-id match proves identity of the declared predicate, not historical
    feature vintage, search adjustment, or reference repricing. Keep these
    separate from approval. No historical discovery or refitting.
    """
    live_defs=defaultdict(set); lineage=defaultdict(Counter)
    for e in signals:
        if not isinstance(e,dict):continue
        o=(family(e.get('source_family')),s(e.get('system_id')),market(e.get('market')))
        d=s(e.get('frozen_definition_sha256'))
        if len(d)==64 and e.get('producer')!=V55_RECOVERED_MARKET_PRODUCER:live_defs[o].add(d)
    for fam,sid,m,y,gid,side,line,outcome,src in doc['ledger']:
        o=(fam,sid,m)
        if o in histories:
            for name in (src if isinstance(src,list) else [src]):lineage[o][s(name)]+=1
    rules={(r['rule_id'],r['market']):r for r in library}
    records=[]
    for o,h in sorted(histories.items()):
        fam,sid,m=o;rule=rules.get((sid,m)) if fam=='SYSTEM_MINER' else None
        expected=sha((digest,sid)) if rule else None
        observed=sorted(live_defs[o]); _,screen=_v55_r4_history_screen(h)
        identity='NO_HISTORICAL_PREDICATE_CONTRACT'
        if rule:identity=('CURRENT_LIBRARY_IDENTITY_MATCH' if not observed or observed==[expected] else 'ACTUAL_LIVE_LIBRARY_DEFINITION_MISMATCH')
        records.append({'family':fam,'system_id':sid,'market':m,'historical_occurrence_sha256':sha(_v55_r4_occurrence_rows(h)),
                        'occurrences':len(h),'source_occurrence_counts':dict(lineage[o]),'statistical_screen':screen,
                        'identity_status':identity,'expected_live_definition_sha256':expected,'observed_live_definitions':observed,
                        'frozen_atoms':rule.get('atoms',[]) if rule else [],'frozen_direction':rule.get('direction') if rule else None,
                        'operator_approved':False,'bet_authority':0})
    return {'schema':'NCAAF_V55_R5_RECOVERED_HISTORY_LINKS_V1','research_only':True,'bet_authority':0,
            'miner_library_sha256':digest,'source_receipts_from_pinned_r2':doc.get('source_sha256',{}),
            'records':records,'identity_counts':dict(Counter(r['identity_status'] for r in records)),
            'historical_review_not_inferred':True}


def _v55_r18_direct_reviewed_records(obj):
    """Extract explicit existing reviewed records; never convert grades to approval.

    Accept only a reviewed release or qualified registry, not descriptive records,
    reference bundles, manifests or candidate diagnostics. Record-level approval
    can be inherited solely from an explicitly approved enclosing release.
    """
    if not isinstance(obj,dict) or obj.get('operator_approved') is not True or obj.get('uses_2026_outcomes') is not False:
        return {}
    if obj.get('schema')=='NCAAF_V55_REVIEWED_HISTORICAL_PROOF_RELEASE_R7':
        rows=obj.get('records') or {}
        if not isinstance(rows,dict):return {}
        pairs=rows.items()
    elif obj.get('status')=='FROZEN_OOS_QUALIFIED':
        pairs=[('|'.join((family(r.get('family')),s(r.get('system_id')),market(r.get('market','spreads')))),r)
               for r in obj.get('systems',[]) if isinstance(r,dict)]
    else:return {}
    out={}
    for key,r in pairs:
        if not isinstance(key,str) or not isinstance(r,dict) or r.get('operator_approved',True) is not True:continue
        if len(s(r.get('historical_occurrence_sha256')))!=64 or not r.get('pinned_source_name'):continue
        # Subsequent existing proof validator checks exact sample, source pin,
        # leakage, multiplicity, dependence, recipe and price scope.
        out[key]=dict(r,operator_approved=True)
    return out


def _v55_r18_read_direct_proof_sources(gcs,source_receipts,proofs,*,issues):
    """Read already pinned original JSON sources, not a new discovery/replay.

    No required current.json. Conflicting records are withheld rather than
    resolving by arbitrary source priority. Existing proof objects are unchanged.
    """
    found={};blocked=set();sources={};attempted=[]
    for name,rec in sorted(source_receipts.items()):
        if not isinstance(rec,dict):continue
        uri=s(rec.get('uri'));expected=s(rec.get('sha256'))
        if not uri.startswith('gs://') or len(expected)!=64 or not uri.endswith('.json'):continue
        # Only already pinned JSON evidence/registry sources. Skip large generic
        # manifests and executable libraries: they cannot be reviewed releases.
        if name=='CURRENT_EXECUTABLE_MINER' or uri.endswith('/library.json') or uri.endswith('/current_manifest.json'):continue
        attempted.append(name)
        try:
            raw=_v55_r7_read_source(gcs,source_receipts,name)
            if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('ORIGINAL_SOURCE_HASH_MISMATCH')
            if name==V55_R12_HISTORICAL_REGISTRY_NAME and expected==V55_R12_HISTORICAL_REGISTRY_SHA:
                _,archived=_v55_r12_historical_registry(gcs,uri[5:].split('/',1)[0]);uri=archived['uri']
            obj=json.loads(raw);records=_v55_r18_direct_reviewed_records(obj)
            if records:sources[name]={'uri':uri,'sha256':expected,'records':len(records)}
            for key,record in records.items():
                if key in blocked:continue
                old=found.get(key,proofs.get(key))
                if old is not None and old!=record:
                    blocked.add(key);found.pop(key,None);proofs.pop(key,None)
                    issues['direct_proof_conflict:'+key]='CONFLICTING_PINNED_REVIEWED_RECORDS'
                else:found[key]=record
        except Exception as exc:issues['direct_original_source:'+name]=type(exc).__name__+':'+str(exc)[:150]
    proofs.update(found)
    return {'attempted_sources':attempted,'reviewed_source_receipts':sources,'direct_reviewed_records':len(found),
            'conflicting_records_withheld':sorted(blocked),'required_current_json':False}


def _v55_r20_original_evidence_review(gcs, doc, bundle, histories, verified, recovery, proofs, receipts, *, bucket):
    """Read original pinned research evidence directly, not a mandatory alias.

    R7 regrading/identity is not evidence of selection controls or feature vintage.
    Explicit complete prior reviews can be recovered from any already-pinned
    research JSON; never synthesize approval or trust an unbound PASS label.
    Return specific gate results for all verified statistical candidates.
    """
    source_receipts=dict(doc.get('source_sha256') or {})
    source_receipts.update((bundle or {}).get('source_receipts') or {})
    try:
        raw,_=_v55_r12_historical_registry(gcs,bucket); prior=json.loads(raw)
        for n,r in ((prior.get('source_audit') or {}).get('source_receipts') or {}).items():source_receipts.setdefault(n,r)
    except Exception:pass
    inspected={}; errors={}; recovered={}; conflicted=set(); original_documents=[]
    # The R7 source read receipts can contain previously completed review JSON
    # not present in the old registry's source list. Read only pinned JSON,
    # not replays, model fitting, or a mutable filename without a digest.
    for name,rec in sorted(source_receipts.items()):
        if not isinstance(rec,dict) or not s(rec.get('uri')).endswith(('.json','.json.gz')):continue
        try:
            raw=_v55_r7_read_source(gcs,source_receipts,name)
            if rec['uri'].endswith('.gz'):
                import gzip
                raw=gzip.decompress(raw)
            data=json.loads(raw)
            if not isinstance(data,dict):continue
            resolved=dict(rec)
            if name==V55_R12_HISTORICAL_REGISTRY_NAME and rec.get('sha256')==V55_R12_HISTORICAL_REGISTRY_SHA:
                _,resolved=_v55_r12_historical_registry(gcs,s(rec['uri'])[5:].split('/',1)[0])
            receipts[name]=resolved
            inspected[name]={'uri':resolved['uri'],'sha256':resolved['sha256'],'schema':data.get('schema'),'status':data.get('status')}
            original_documents.append((name,data))
            complete_fields=('pregame_feature_audit','multiple_testing_audit','live_recipe')
            found={k:p for k,p in _v55_r18_direct_reviewed_records(data).items() if all(isinstance(p.get(f),dict) for f in complete_fields)}
            # Existing per-system review records may be stored in an original
            # audit rather than a separate approved release. Require explicit
            # per-record approval and all existing proof-contract checks.
            for field in ('records','systems','qualification_records','reviewed_systems'):
                rows=data.get(field)
                if isinstance(rows,dict):pairs=rows.items()
                elif isinstance(rows,list):pairs=[('|'.join((family(x.get('family')),s(x.get('system_id')),market(x.get('market','spreads')))),x) for x in rows if isinstance(x,dict)]
                else:continue
                for k,p in pairs:
                    if isinstance(p,dict) and isinstance(k,str) and p.get('operator_approved') is True and p.get('uses_2026_outcomes') is False and p.get('historical_occurrence_sha256') and p.get('pinned_source_name') and all(isinstance(p.get(f),dict) for f in complete_fields):
                        if k in found and found[k]!=p:conflicted.add(k)
                        else:found[k]=p
            for k,p in found.items():
                if not all(isinstance(p.get(field),dict) for field in ('pregame_feature_audit','multiple_testing_audit','live_recipe')):continue
                if k in conflicted:continue
                old=recovered.get(k,proofs.get(k))
                if old is not None and not all(isinstance(old.get(f),dict) for f in complete_fields):
                    old=None
                if old is not None and old!=p:conflicted.add(k);recovered.pop(k,None)
                else:recovered[k]=p
        except Exception as exc:errors[name]=type(exc).__name__+':'+str(exc)[:180]
    from ncaaf_v55_research import v55_assemble_existing_qualification_fragments
    linked={(r['family'],r['system_id'],r['market']):r.get('expected_live_definition_sha256') for r in recovery.get('records',[])}
    scope={'|'.join(o):(sha(_v55_r4_occurrence_rows(h)),linked.get(o)) for o,h in histories.items() if (verified or {}).get(o)==h}
    assembled,assembly_audit=v55_assemble_existing_qualification_fragments(original_documents,scope,allow_direct_price=True,allow_singleton_dependency=True)
    conflicted.update(assembly_audit['conflicting_systems'])
    for k,p in assembled.items():
        if k not in conflicted and k not in recovered:
            existing=proofs.get(k)
            if not existing or not all(isinstance(existing.get(f),dict) for f in ('pregame_feature_audit','multiple_testing_audit','live_recipe')):
                recovered[k]=p
    for k in conflicted:proofs.pop(k,None);recovered.pop(k,None)
    # Verify any referenced original source (including CSVs) against the pinned
    # bytes before permitting the existing proof validator to consume it.
    for name in sorted({s(p.get('pinned_source_name')) for p in recovered.values()}):
        if name in receipts:continue
        try:
            _v55_r7_read_source(gcs,source_receipts,name);receipts[name]=dict(source_receipts[name])
        except Exception as exc:errors['review_source:'+name]=type(exc).__name__+':'+str(exc)[:180]
    links={(r['family'],r['system_id'],r['market']):r for r in recovery.get('records',[])}
    accepted={}; rejected={}; gates=[]
    for o,h in sorted(histories.items()):
        k='|'.join(o); link=links.get(o,{})
        p=recovered.get(k,proofs.get(k)); r=((bundle or {}).get('records') or {}).get(k,{})
        scoped=_v55_r26f_reviewed_grade_scope(o,h,p,verified,bundle)
        if not scoped and (o not in (verified or {}) or verified[o]!=h):continue
        sample,_err=_v55_r4_proof_history(h,p) if scoped else (h,None)
        _,screen=_v55_r4_history_screen(sample)
        if not p and (not screen.get('pass') or o[2]=='h2h'):continue
        if p is not None:
            subset,holds=_v55_r4_proof_validity(p,h,o[2],receipts)
            expected=s(link.get('expected_live_definition_sha256'))
            if expected and expected!=s(p.get('live_definition_sha256') or p.get('frozen_definition_sha256')):holds.add('EXACT_LIVE_DEFINITION_CONFLICT')
            if not holds:
                accepted[k]=p
            else:
                rejected[k]=sorted(holds)
                # Preserve authentic partial reviews for later direct OOF/price completion.
                # Conflicting or unapproved records cannot be repaired/promoted.
                if holds & {'EXACT_LIVE_DEFINITION_CONFLICT','QUALIFICATION_REVIEW_NOT_APPROVED','UNVERIFIED_2026_OUTCOME_EXCLUSION','PINNED_SOURCE_HASH_NOT_VERIFIED','MARKET_PROOF_MISMATCH'}:proofs.pop(k,None)
                else:proofs[k]=p
        else:
            holds=set()
            if not link.get('expected_live_definition_sha256'):holds.add('HISTORICAL_LIVE_PREDICATE_NOT_LINKED')
            fv=r.get('saved_prior_selection_evidence') or {}
            if fv.get('feature_vintage_certified') is not True:holds.add('PREGAME_FEATURE_VINTAGE_NOT_VERIFIED_IN_ORIGINAL_RESEARCH')
            if r.get('selection_bias_certified') is not True:holds.add('SELECTION_BIAS_CONTROL_NOT_VERIFIED_IN_ORIGINAL_RESEARCH')
            if r.get('source_independence_certified') is not True:holds.add('DEPENDENCY_REVIEW_NOT_VERIFIED_IN_ORIGINAL_RESEARCH')
            if r.get('reference_not_original_executable_price') is not False:holds.add('ORIGINAL_REFERENCE_PRICE_SCOPE_NOT_REVIEWED')
            holds.add('NO_COMPLETE_APPROVED_ORIGINAL_REVIEW_RECORD')
        gates.append({'family':o[0],'system_id':o[1],'market':o[2],'sample_sha256':sha(_v55_r4_occurrence_rows(sample)),
                      'definition_sha256':link.get('expected_live_definition_sha256'),'direct_review_holds':sorted(holds),
                      'verified_historical_grades':True,'statistical_screen_pass':bool(screen.get('pass')),'complete_proof_contract':not holds and (o[2]=='h2h' or bool(screen.get('pass')))})
    # Existing R7 compiler validates all reviews again, including price scope,
    # ML odds and combination dependencies. Never publish current.json here.
    proofs.update(accepted)
    return {'status':'ORIGINAL_RESEARCH_REVIEW_EXECUTED','source_documents_verified':inspected,'source_read_errors':errors,
            'explicit_review_records_recovered':len(recovered),'complete_direct_proofs':len(accepted),'rejected_review_records':rejected,
            'r21_original_fragment_assembly':assembly_audit,
            'conflicting_records_withheld':sorted(conflicted),'systems':gates,'standalone_current_json_required':False,'bet_authority':0}


def _v55_r4_read_proofs(doc,gcs,bucket):
    """Read existing proof; never write current.json or infer approval."""
    root='research/ncaaf/v55/';store=gcs.bucket(bucket);issues={};proofs={};receipts={};proof_sha=None
    try:
        raw=store.blob(root+'qualification_evidence/current.json').download_as_bytes()
        proof_sha=hashlib.sha256(raw).hexdigest();obj=json.loads(raw)
        if not isinstance(obj,dict):raise ValueError('INVALID_PROOF_MAP')
        # Optional pin for a reviewed qualification release. Fail closed on drift.
        expected=s(os.getenv('NCAAF_V55_R4_PROOF_SHA256'))
        if expected and expected!=proof_sha:raise ValueError('QUALIFICATION_PROOF_HASH_MISMATCH')
        records=obj.get('records') if isinstance(obj.get('records'),dict) else obj
        approved=obj.get('operator_approved') is True
        proofs={k:dict(v,operator_approved=v.get('operator_approved',approved)) for k,v in records.items() if isinstance(v,dict)}
    except Exception as exc:
        # A missing optional index is not a qualification failure. An explicit
        # pin mismatch/read failure is still reported and cannot supply records.
        issues['optional_qualification_index']=type(exc).__name__+':'+str(exc)[:180]
    source_receipts=dict(doc.get('source_sha256') or {})
    try:
        prior_raw,prior_receipt=_v55_r12_historical_registry(gcs,bucket)
        prior=json.loads(prior_raw)
        for k,v in ((prior.get('source_audit') or {}).get('source_receipts') or {}).items():source_receipts.setdefault(k,v)
        # R16: independently inspect the current legacy registry, not just the
        # historical archive. Its approval still must pass exact-sample validation.
        try:
            current_raw=store.blob(root+'qualified_independent_brains_v55_current.json').download_as_bytes()
            current=json.loads(current_raw)
            current_pin=s(os.getenv('NCAAF_V55_CURRENT_QUALIFICATION_REGISTRY_SHA256'))
            if current_pin and hashlib.sha256(current_raw).hexdigest()!=current_pin:
                raise ValueError('CURRENT_QUALIFICATION_REGISTRY_PIN_MISMATCH')
            if current_pin and current.get('operator_approved') is True and current.get('status')=='FROZEN_OOS_QUALIFIED':
                for k,v in ((current.get('source_audit') or {}).get('source_receipts') or {}).items():
                    source_receipts.setdefault(k,v)
                for r in current.get('systems') or []:
                    if isinstance(r,dict) and r.get('historical_occurrence_sha256'):
                        k='|'.join((family(r.get('family')),s(r.get('system_id')),market(r.get('market','spreads'))))
                        proofs.setdefault(k,dict(r,operator_approved=True))
        except Exception as exc:issues['current_legacy_registry']=type(exc).__name__+':'+str(exc)[:120]
        # Reuse a genuinely approved legacy record with matching R2 sample,
        # where it carries the actual proof fields, never transplant approval.
        if prior.get('operator_approved') is True and prior.get('status')=='FROZEN_OOS_QUALIFIED':
            for r in prior.get('systems') or []:
                if isinstance(r,dict) and r.get('historical_occurrence_sha256'):
                    k='|'.join((family(r.get('family')),s(r.get('system_id')),market(r.get('market','spreads'))))
                    proofs.setdefault(k,dict(r,operator_approved=True))
    except Exception as exc:issues['prior_registry']=type(exc).__name__+':'+str(exc)[:180]
    direct_audit=_v55_r18_read_direct_proof_sources(gcs,source_receipts,proofs,issues=issues)
    # Only fetch sources actually requested by a proof. Missing proof causes no
    # replay, training, historical query, or bulk data download.
    requested={s(r.get('pinned_source_name')) for r in proofs.values()}
    if (os.getenv('NCAAF_V55_R5_VERIFY_HISTORY_RECEIPTS','0')=='1' or
            os.getenv('NCAAF_V55_R7_BUILD_QUALIFICATION','0')=='1' or
            s(os.getenv('NCAAF_V55_R7_REVIEWED_PROOF_URI'))):
        requested.update(source_receipts)
    for name in sorted(requested):
        rec=source_receipts.get(name) or {}
        if not isinstance(rec,dict):continue
        uri=s(rec.get('uri'))
        if not uri.startswith('gs://'):continue
        try:
            if name==V55_R12_HISTORICAL_REGISTRY_NAME and rec.get('sha256')==V55_R12_HISTORICAL_REGISTRY_SHA:
                raw,archived=_v55_r12_historical_registry(gcs,bucket);uri=archived['uri']
            else:
                b,k=uri[5:].split('/',1);raw=gcs.bucket(b).blob(k).download_as_bytes()
            if hashlib.sha256(raw).hexdigest()==rec.get('sha256'):receipts[name]={**rec,'uri':uri}
            else:issues['receipt:'+name]='HASH_MISMATCH'
        except Exception as exc:issues['receipt:'+name]=type(exc).__name__+':'+str(exc)[:120]
    return proofs,receipts,{'proof_sha256':proof_sha,'proof_records':len(proofs),'verified_source_receipts':len(receipts),'verified_receipt_names':sorted(receipts),'source_issues':issues,'r18_original_reviewed_sources':direct_audit,'standalone_proof_index_required':False}


def _v55_r6_reference_diagnostic(history, q):
    """Numerical research only: exact side/line reference, never historical ROI.

    No moneyline inference from winner-only history, no line extrapolation.
    The reviewed authority route remains separate.
    """
    if q['market']=='h2h':
        return {'status':'HOLD_MONEYLINE_HISTORICAL_ODDS_REQUIRED','research_only':True,'bet_authority':0}
    if q['line'] is None:
        return {'status':'HOLD_MISSING_LINE','research_only':True,'bet_authority':0}
    h={k:v for k,v in history.items() if v[0]==q['side'] and v[1]==q['line']}
    _,screen=_v55_r4_history_screen(h)
    metrics=_v55_r4_current_ev(h,q['odds'])
    passed=bool(screen['pass'] and metrics and metrics['repriced_roi']>=V55_R4_MIN_EV and metrics['repriced_lower_roi']>0)
    return {'status':'PASS_REFERENCE_NUMERICAL_SCREEN' if passed else 'HOLD_REFERENCE_NUMERICAL_SCREEN',
            'sample_sha256':sha(_v55_r4_occurrence_rows(h)), 'sample_games':len(h),
            'screen':screen,'hypothetical_current_price_return':metrics,
            'reference_not_executable_historical_price':True,'research_only':True,'bet_authority':0}


# R7: persistent, independently regraded reference qualification records.
# These records are executable research inputs, not fabricated authority proofs.
V55_R7_SCHEMA='NCAAF_V55_VERIFIED_HISTORICAL_QUALIFICATION_RECORDS_R7'
V55_R7_ROOT='research/ncaaf/v55/qualification_evidence/'
V55_R7_CANONICAL=('canonical_stage1/v5_2/historical_cfbd_game_manifest_v5.csv',
    'canonical_stage1/v5_2/historical_cfbd_game_sides_v5.csv',
    'canonical_stage1/v5_2/stage1_canonical_ledger_v5_audit.json')
V55_R7_WALKFORWARD='reconstructed_walkforward_evidence_v3/runs/20261104T164151703990Z/frozen_rule_evidence_v3.csv'
V55_R7_EVENTS='two_engine_roi/frozen_brain_canonical_events_latest.jsonl'
V55_R7_EXPERT='expert_occurrence_canonical_research_v2/runs/20261104T185841798046Z/expert_system_occurrences_canonical_v2.csv'
V55_R7_OOF='ml/seven_brain_game_input_audit_latest.csv.gz'
V55_R7_SPREAD='ml/combined_edge_game_audit_latest.csv.gz'


def _v55_r7_read_source(gcs,receipts,name):
    rec=receipts.get(name) or {}
    uri=s(rec.get('uri'));expected=s(rec.get('sha256'))
    if not uri.startswith('gs://') or len(expected)!=64:
        raise ValueError('R7_UNPINNED_SOURCE:'+name)
    b,k=uri[5:].split('/',1)
    if name==V55_R12_HISTORICAL_REGISTRY_NAME and expected==V55_R12_HISTORICAL_REGISTRY_SHA:
        raw,_=_v55_r12_historical_registry(gcs,b)
    else:
        raw=gcs.bucket(b).blob(k).download_as_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected:
        raise ValueError('R7_SOURCE_CHECKSUM_MISMATCH:'+name)
    return raw


def _v55_r7_canonical_fixtures(games,team_map):
    """Independently verify both directions of canonical CFBD final scores."""
    fixtures={}
    for key,g in games.items():
        if not 2013<=key[0]<=2025 or g.get('role_verification_status')!='HOME_AWAY_VERIFIED':continue
        sides=team_map.get(key,{})
        h=[(t,r) for t,r in sides.items() if s(r.get('is_home_verified'))=='1']
        a=[(t,r) for t,r in sides.items() if s(r.get('is_home_verified'))=='0']
        if len(sides)!=2 or len(h)!=1 or len(a)!=1:continue
        ht,hr=h[0];at,ar=a[0]
        hp,ap=num(hr.get('team_score')),num(ar.get('team_score'))
        if None in (hp,ap) or min(hp,ap)<0 or hp!=int(hp) or ap!=int(ap):continue
        if hp!=num(ar.get('opponent_score')) or ap!=num(hr.get('opponent_score')):continue
        op,opp=num(hr.get('retrospective_open_spread')),num(ar.get('retrospective_open_spread'))
        if op is None or opp is None or abs(op)>100 or abs(op+opp)>1e-7:op=None
        fixtures[key]={'home':ht,'away':at,'hp':int(hp),'ap':int(ap),'open_spread':op,
                       'date':s(g.get('game_date'))[:10]}
    return fixtures


def _v55_r7_grade(mkt,side,line,f):
    """Independent arithmetic, not the saved grade or an imported outcome label."""
    h,a=f['hp'],f['ap'];l=num(line)
    if mkt=='h2h' and side in ('HOME','AWAY') and line is None:
        x=(h-a)*(1 if side=='HOME' else -1)
    elif mkt=='spreads' and side in ('HOME','AWAY') and l is not None and abs(l)<=100:
        x=(h-a)*(1 if side=='HOME' else -1)+l
    elif mkt=='totals' and side in ('OVER','UNDER') and l is not None and 1<=l<=150:
        x=(h+a-l)*(1 if side=='OVER' else -1)
    else:return None
    return 'WIN' if x>1e-7 else 'LOSS' if x< -1e-7 else 'PUSH'


def _v55_r7_history_evidence(doc,histories,library,fixtures,source_rows,*,digest,library_digest):
    """Create row-bound, reusable historical qualification records.

    The saved R2 sample is not silently repaired: any bad grade invalidates the
    entire origin for this qualification release. Prior-selection metadata is
    recorded separately from actual freeze/vintage/multiplicity certification.
    No system is promoted from raw retrospective accuracy to betting authority.
    """
    rules={(r['rule_id'],r['market']):r for r in library}
    ledger=defaultdict(dict);bad=defaultdict(Counter);global_holds=Counter()
    for row in doc.get('ledger',[]):
        if not isinstance(row,(tuple,list)) or len(row)!=9:raise ValueError('R7_INVALID_LEDGER_ROW')
        fam,sid,m,y,g,side,line,outcome,src=row;o=(fam,sid,m);k=(y,g)
        if o not in histories:continue
        if not isinstance(y,int) or not 2013<=y<=2025:raise ValueError('R7_NONHISTORICAL_OUTCOME')
        if k in ledger[o]:bad[o]['DUPLICATE_LEDGER_GAME']+=1;continue
        ledger[o][k]=(side,line,outcome,tuple(src) if isinstance(src,list) else (src,))
    # Source membership is keyed on exact system, game, and direction. It is
    # not sufficient to match aggregate W/L counts, aliases, or model families.
    canonical_members=defaultdict(set);expert_members=defaultdict(set)
    fold_members=defaultdict(set);fold_conflicts=set();fold_rows=Counter()
    oof_predictions=defaultdict(set);saved_lines=defaultdict(set)
    for r in source_rows.get('events',()):
        try:k=(int(r['season']),s(r['cfbd_game_id']))
        except (TypeError,ValueError,KeyError):continue
        f=fixtures.get(k);o=(family(r.get('brain')),s(r.get('system_id')),market(r.get('market')))
        if not f or o not in histories or s(r.get('game_date'))[:10]!=f['date']:continue
        target=s(r.get('target'))
        side=target if o[2]=='totals' and target in ('OVER','UNDER') else 'HOME' if target==f['home'] else 'AWAY' if target==f['away'] else None
        if side:canonical_members[o,k].add(side)
    for r in source_rows.get('experts',()):
        try:k=(int(r['season']),s(r['cfbd_game_id']))
        except (TypeError,ValueError,KeyError):continue
        f=fixtures.get(k);o=(family(r.get('expert_family')),s(r.get('system_id')),market(r.get('market')))
        if (not f or o not in histories or o[0] not in ('PATHI','BIG_AL') or o[2]!='spreads'
                or r.get('identity_status')!='CFBD_VERIFIED_TWO_SCHOOL_DATE'
                or s(r.get('occurrence_game_date'))[:10]!=f['date']):continue
        side=s(r.get('selection_side')).upper()
        if side in ('HOME','AWAY'):
            # R2 checked branded school aliases against the full two-school
            # canonical map. This second check accepts exact canonical names
            # only; unknown aliases remain unverified here, not false.
            target=f['home'] if side=='HOME' else f['away'];opp=f['away'] if side=='HOME' else f['home']
            if (_v55_cfbd_school_key(r.get('recommended_team'))==_v55_cfbd_school_key(target)
                    and _v55_cfbd_school_key(r.get('opponent'))==_v55_cfbd_school_key(opp)):
                expert_members[o,k].add(side)
    for r in source_rows.get('walkforward',()):
        try:k=(int(r['season']),s(r['cfbd_game_id']));train=int(r['train_end_season']);test=int(r['test_season'])
        except (TypeError,ValueError,KeyError):continue
        o=('SYSTEM_MINER',s(r.get('rule_id')),market(r.get('market')))
        if o not in histories or k not in fixtures:continue
        if r.get('identity_status') not in ('CFBD_EXACT_SOURCE_IDENTIFIER','CFBD_VERIFIED_METADATA_CROSSWALK'):continue
        side=s(r.get('side')).upper();fold_rows[o]+=1
        if not (2013<=train<test==k[0]<=2025 and truth(r.get('selected_on_prior_seasons_only'))):
            fold_conflicts.add((o,k));continue
        if s(r.get('brain_producer'))!='UNIFIED_MINER':continue
        fold_members[o,k].add((side,train,test))
    for r in source_rows.get('oof',()):
        try:k=(int(r['season']),s(r['canonical_game_id']))
        except (TypeError,ValueError,KeyError):continue
        f=fixtures.get(k)
        if not f or (r.get('home_team'),r.get('away_team'))!=(f['home'],f['away']) or num(r.get('final_home_margin'))!=f['hp']-f['ap']:continue
        for fam in ('CORE','STAT'):
            for kind in ('margin','total'):
                v=num(r.get(fam.lower()+'_'+kind+'_oof'))
                if v is not None:oof_predictions[fam,kind,k].add(v)
    for r in source_rows.get('spread',()):
        try:k=(int(r['season']),s(r['canonical_game_id']))
        except (TypeError,ValueError,KeyError):continue
        f=fixtures.get(k)
        if not f or (r.get('home_team'),r.get('away_team'))!=(f['home'],f['away']):continue
        if num(r.get('home_final_score'))!=f['hp'] or num(r.get('away_final_score'))!=f['ap']:continue
        if r.get('market_source')!='VERIFIED_PREKICK_SNAPSHOT' or r.get('orientation')!='AS_RECORDED_HOME_SPREAD':continue
        if (l:=num(r.get('home_spread_as_interpreted'))) is not None and abs(l)<=100:saved_lines[k].add(l)
    records={};verified={};counts=Counter()
    for o,h in sorted(histories.items()):
        fam,sid,m=o;issues=bad[o];membership=Counter();references=Counter();folds=defaultdict(list);checks=[]
        rule=rules.get((sid,m)) if fam=='SYSTEM_MINER' else None
        if fam=='SYSTEM_MINER' and not rule:issues['FROZEN_RULE_MISSING']+=1
        if set(ledger[o])!=set(h):issues['LEDGER_MEMBERSHIP_MISMATCH']+=1
        expected=('OVER' if rule['direction']=='PLAY_ON' else 'UNDER') if rule and m=='totals' else ('HOME' if rule['direction']=='PLAY_ON' else 'AWAY') if rule else None
        for k,v in sorted(h.items()):
            side,line,outcome=v;raw=ledger[o].get(k);f=fixtures.get(k);row_flags=[]
            if not raw or raw[:3]!=v:issues['EXACT_LEDGER_ROW_MISMATCH']+=1;continue
            if not f or _v55_r7_grade(m,side,line,f)!=outcome:issues['CFBD_FINAL_GRADE_MISMATCH_OR_MISSING']+=1;continue
            if expected and side!=expected:issues['FROZEN_DIRECTION_MISMATCH']+=1;continue
            sources={s(x) for x in raw[3]};kinds={x[10:] for x in sources if x.startswith('REFERENCE:')}
            if len(kinds)!=1:issues['REFERENCE_BASIS_MISSING_OR_AMBIGUOUS']+=1;continue
            kind=next(iter(kinds));references[kind]+=1
            if m=='h2h':
                if kind!='FINAL_SCORE':issues['WRONG_MONEYLINE_REFERENCE_BASIS']+=1;continue
                row_flags.append('CANONICAL_FINAL_SCORE')
            elif kind=='CANONICAL_PAIRED_OPEN_REFERENCE' and m=='spreads':
                op=f['open_spread']
                if op is None or abs(line-(op if side=='HOME' else -op))>1e-7:
                    issues['CANONICAL_OPEN_REFERENCE_MISMATCH']+=1;continue
                row_flags.append('CANONICAL_PAIRED_OPEN_REFERENCE_MATCH')
            elif kind=='SAVED_VERIFIED_PREGAME_SNAPSHOT' and m=='spreads':
                home_line=line if side=='HOME' else -line
                if saved_lines[k]!={home_line}:issues['SAVED_PREKICK_REFERENCE_MISMATCH_OR_MISSING']+=1;continue
                row_flags.append('SAVED_PREKICK_REFERENCE_MATCH')
            else:
                # R2 pins these reference values. It does not prove the exact
                # historical sportsbook quote time or independent line parity.
                row_flags.append('PINNED_R2_REFERENCE_ONLY')
            if canonical_members[o,k]=={side}:row_flags.append('CANONICAL_SAVED_OCCURRENCE_MATCH')
            if expert_members[o,k]=={side}:row_flags.append('EXACT_EXPERT_OCCURRENCE_MATCH')
            fset=fold_members[o,k]
            if len(fset)==1 and (o,k) not in fold_conflicts:
                fs,train,test=next(iter(fset))
                if fs==side:
                    row_flags.append('SAVED_PRIOR_SEASON_SELECTION_MATCH')
                    folds[str(test)].append([k[0],k[1],side,line,outcome,train])
            if fam in ('CORE','STAT') and sid==('OOF_TOTAL_DIRECTION_V1' if m=='totals' else 'OOF_MARGIN_DIRECTION_V1'):
                preds=oof_predictions[fam,'total' if m=='totals' else 'margin',k]
                if len(preds)==1:
                    pred=next(iter(preds));edge=(pred-line)*(1 if side=='OVER' else -1) if m=='totals' else pred*(1 if side=='HOME' else -1)+(line or 0)
                    if edge>1e-7:row_flags.append('SAVED_OOF_DIRECTION_MATCH')
                    else:issues['SAVED_OOF_DIRECTION_MISMATCH']+=1
            membership.update(row_flags)
            checks.append([k[0],k[1],side,line,outcome,kind,sorted(row_flags)])
        grade_ready=not issues and len(checks)==len(h) and bool(h)
        by_year,screen=_v55_r4_history_screen(h)
        if grade_ready:verified[o]=h
        ref_qualified=bool(grade_ready and m in ('spreads','totals') and screen.get('pass'))
        fold_sample={(r[0],r[1]):tuple(r[2:5]) for rows in folds.values() for r in rows}
        _,fold_screen=_v55_r4_history_screen(fold_sample)
        status=('VERIFIED_REFERENCE_STATISTICAL_QUALIFICATION' if ref_qualified else
                'VERIFIED_MONEYLINE_DIRECTION_ONLY' if grade_ready and m=='h2h' else
                'VERIFIED_REFERENCE_GRADE_SCREEN_FAILED' if grade_ready else 'HOLD_REFERENCE_INTEGRITY')
        rec={'family':fam,'system_id':sid,'market':m,'status':status,'uses_2026_outcomes':False,
             'history_sha256':digest,'historical_occurrence_sha256':sha(_v55_r4_occurrence_rows(h)),
             'historical_occurrences':_v55_r4_occurrence_rows(h),'reference_row_checks':checks,
             'grade_integrity_verified':grade_ready,'reference_statistically_qualified':ref_qualified,
             'by_season':by_year,'statistical_screen':screen,'reference_basis_counts':dict(references),
             'source_membership_counts':dict(membership),'grade_integrity_holds':dict(issues),
             'saved_prior_selection_evidence':{'source_name':V55_R7_WALKFORWARD,'source_rows_seen':fold_rows[o],
                 'matched_occurrences':len(fold_sample),'sample_sha256':sha(_v55_r4_occurrence_rows(fold_sample)),
                 'folds_by_test_season':dict(folds),'statistical_screen':fold_screen,
                 'actual_independent_freeze_certified':False,'feature_vintage_certified':False},
             'frozen_rule_identity':{'atoms':rule['atoms'],'direction':rule['direction'],'live_definition_sha256':sha((library_digest,sid))} if rule else None,
             'reference_not_original_executable_price':True,'selection_bias_certified':False,
             'source_independence_certified':False,'operator_approved':False,'bet_authority':0}
        rec['record_sha256']=sha(rec);records['|'.join(o)]=rec;counts[status]+=1
        global_holds.update(issues)
    return {'schema':V55_R7_SCHEMA,'history_sha256':digest,'miner_library_sha256':library_digest,
            'uses_2026_outcomes':False,'operator_approved':False,'bet_authority':0,
            'records':records,'record_count':len(records),'status_counts':dict(counts),
            'reference_integrity_holds':dict(global_holds),'verified_grade_systems':len(verified),
            'verified_reference_statistical_qualifications':sum(r['reference_statistically_qualified'] for r in records.values()),
            'validated_occurrence_count':sum(len(h) for h in verified.values()),
            'saved_prior_selection_matches':sum(r['saved_prior_selection_evidence']['matched_occurrences'] for r in records.values()),
            'independent_production_certification_inferred':False},verified


def _v55_r7_write_immutable(gcs,bucket,path,raw,content_type):
    expected=hashlib.sha256(raw).hexdigest();blob=gcs.bucket(bucket).blob(path)
    try:blob.upload_from_string(raw,content_type=content_type,if_generation_match=0)
    except Exception:
        if hashlib.sha256(blob.download_as_bytes()).hexdigest()!=expected:raise
    # Read after write, not just the upload response, before declaring success.
    if hashlib.sha256(blob.download_as_bytes()).hexdigest()!=expected:raise ValueError('R7_PERSISTENCE_HASH_MISMATCH')
    return {'uri':'gs://'+bucket+'/'+path,'sha256':expected}


def _v55_r7_build_or_read(doc,histories,library,digest,library_digest,gcs,bucket,receipts):
    """One-time build; a subsequent pinned release is read without replay/refit."""
    import gzip
    uri=s(os.getenv('NCAAF_V55_R7_QUALIFICATION_URI'));expected=s(os.getenv('NCAAF_V55_R7_QUALIFICATION_SHA256'))
    build=os.getenv('NCAAF_V55_R7_BUILD_QUALIFICATION','0')=='1'
    if (os.getenv('NCAAF_V55_R8_COMPONENT_QUALIFICATION','0')=='1' or os.getenv('NCAAF_V55_R9_MARKET_RECOVERY','0')=='1'
            or os.getenv('NCAAF_V55_R10_REUSE_R9_MARKET','0')=='1'):
        if build:raise ValueError('R8_REQUIRES_PINNED_R7_NOT_REBUILD')
        if not uri and not expected:
            expected=V55_R8_R7_SHA;uri='gs://'+bucket+'/'+V55_R7_ROOT+'r7/'+expected+'.json.gz'
    if not build and not uri and not expected:return None,None,{'status':'R7_NOT_CONFIGURED'}
    if build:
        import ncaaf_v55_research as research
        canonical=tuple(_v55_r7_read_source(gcs,receipts,n) for n in V55_R7_CANONICAL)
        _,games,_,team_map,_=research._checked_canonical(*canonical)
        fixtures=_v55_r7_canonical_fixtures(games,team_map)
        raw={};used={};missing={}
        for alias,name in (('events',V55_R7_EVENTS),('walkforward',V55_R7_WALKFORWARD),('experts',V55_R7_EXPERT),('oof',V55_R7_OOF),('spread',V55_R7_SPREAD)):
            try:
                data=_v55_r7_read_source(gcs,receipts,name)
                if alias=='events':raw[alias]=(json.loads(x) for x in data.splitlines() if x.strip())
                else:raw[alias]=csv.DictReader(io.StringIO((gzip.decompress(data) if name.endswith('.gz') else data).decode('utf-8-sig')))
                used[name]=receipts[name]
            except Exception as exc:missing[name]=type(exc).__name__+':'+str(exc)[:160]
        bundle,verified=_v55_r7_history_evidence(doc,histories,library,fixtures,raw,digest=digest,library_digest=library_digest)
        bundle['source_receipts']={**{n:receipts[n] for n in V55_R7_CANONICAL},**used}
        bundle['source_read_holds']=missing
        payload=gzip.compress(json.dumps(bundle,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0)
        checksum=hashlib.sha256(payload).hexdigest()
        receipt=_v55_r7_write_immutable(gcs,bucket,V55_R7_ROOT+'r7/'+checksum+'.json.gz',payload,'application/gzip')
        status='R7_REFERENCE_QUALIFICATION_RECORDS_WRITTEN'
    else:
        if not uri.startswith('gs://') or len(expected)!=64:raise ValueError('R7_QUALIFICATION_PIN_REQUIRED')
        b,k=uri[5:].split('/',1);payload=gcs.bucket(b).blob(k).download_as_bytes()
        if hashlib.sha256(payload).hexdigest()!=expected:raise ValueError('R7_QUALIFICATION_CHECKSUM_MISMATCH')
        bundle=json.loads(gzip.decompress(payload));receipt={'uri':uri,'sha256':expected};status='R7_PINNED_QUALIFICATION_RECORDS_READ'
        if bundle.get('schema')!=V55_R7_SCHEMA or bundle.get('history_sha256')!=digest or bundle.get('miner_library_sha256')!=library_digest or bundle.get('uses_2026_outcomes') is not False or bundle.get('bet_authority')!=0 or bundle.get('operator_approved') is not False:
            raise ValueError('R7_QUALIFICATION_RELEASE_DRIFT_OR_INVALID_SCHEMA')
        verified={}
        if set(bundle['records'])!={'|'.join(o) for o in histories}:raise ValueError('R7_QUALIFICATION_SYSTEM_SET_DRIFT')
        for o,h in histories.items():
            r=bundle['records']['|'.join(o)]
            if r.get('record_sha256')!=sha({k:v for k,v in r.items() if k!='record_sha256'}):raise ValueError('R7_QUALIFICATION_RECORD_HASH_MISMATCH')
            if r.get('historical_occurrence_sha256')!=sha(_v55_r4_occurrence_rows(h)) or r.get('historical_occurrences')!=_v55_r4_occurrence_rows(h):raise ValueError('R7_QUALIFICATION_OCCURRENCE_DRIFT')
            if r.get('grade_integrity_verified') is True:verified[o]=h
    summary={k:v for k,v in bundle.items() if k not in ('records','source_receipts')}
    summary.update(status=status,receipt=receipt,record_sha256_by_system={k:r['record_sha256'] for k,r in bundle['records'].items()})
    return bundle,verified,summary


def _v55_r26f_reviewed_grade_scope(origin, history, proof, verified, bundle=None):
    """Verify only a previously reviewed exact sample; never pick winning rows.

    Whole-system R7 verification remains the default. Partial R7 is usable only
    for an explicitly approved, exact Miner subset and only where other rows
    failed local score/line checks. Global identity or ledger conflicts block it.
    The caller has verified the immutable R7 source and all proof source pins.
    """
    if not isinstance(proof,dict):return False
    sample,err=_v55_r4_proof_history(history,proof)
    if err or not sample or any(not 2013<=k[0]<=2025 for k in sample):return False
    if all((verified or {}).get(origin,{}).get(k)==v for k,v in sample.items()):return True
    if origin[0]!='SYSTEM_MINER' or origin[2] not in ('spreads','totals') or proof.get('operator_approved') is not True or proof.get('uses_2026_outcomes') is not False or not isinstance(proof.get('historical_occurrences'),list) or len(sample)>=len(history):return False
    r=((bundle or {}).get('records') or {}).get('|'.join(origin),{})
    if (r.get('uses_2026_outcomes') is not False or r.get('historical_occurrence_sha256')!=sha(_v55_r4_occurrence_rows(history))
        or r.get('record_sha256')!=sha({k:v for k,v in r.items() if k!='record_sha256'}) or r.get('historical_occurrences')!=_v55_r4_occurrence_rows(history)):return False
    local={'CFBD_FINAL_GRADE_MISMATCH_OR_MISSING','CANONICAL_OPEN_REFERENCE_MISMATCH','SAVED_PREKICK_REFERENCE_MISMATCH_OR_MISSING','REFERENCE_BASIS_MISSING_OR_AMBIGUOUS'}
    issues=r.get('grade_integrity_holds')
    if not isinstance(issues,dict) or set(issues)-local:return False
    identity=r.get('frozen_rule_identity') or {}
    if not identity.get('live_definition_sha256') or identity['live_definition_sha256']!=s(proof.get('live_definition_sha256') or proof.get('frozen_definition_sha256')):return False
    checked={}
    for row in r.get('reference_row_checks',[]):
        if not isinstance(row,list) or len(row)!=7:return False
        y,g,side,line,outcome,kind,flags=row;k=(y,g);v=(side,line,outcome)
        if k in checked or history.get(k)!=v:return False
        checked[k]=v
    return all(checked.get(k)==v for k,v in sample.items())


def _v55_r7_compile_reviewed_proofs(proofs,histories,verified,gcs,bucket,receipts,*,digest,library_digest,r9_prices=None,r23_scopes=None,r25_methods=None,r26f_bundle=None,r26f_defect_holds=None):
    """Publish actual reviewed proofs, never substitute reference records.

    Optional external reviewed bundle is explicitly pinned. Existing approved
    legacy proofs are also considered. Recheck exact sample + existing proof
    contract against regraded CFBD history. Create-only current.json avoids
    overwriting an existing independent qualification release.
    """
    uri=s(os.getenv('NCAAF_V55_R7_REVIEWED_PROOF_URI'));checksum=s(os.getenv('NCAAF_V55_R7_REVIEWED_PROOF_SHA256'))
    candidate=dict(proofs);issues={}
    if uri or checksum:
        if not uri.startswith('gs://') or len(checksum)!=64:raise ValueError('R7_REVIEWED_PROOF_PIN_REQUIRED')
        b,k=uri[5:].split('/',1);raw=gcs.bucket(b).blob(k).download_as_bytes()
        if hashlib.sha256(raw).hexdigest()!=checksum:raise ValueError('R7_REVIEWED_PROOF_CHECKSUM_MISMATCH')
        supplied=json.loads(raw)
        if (supplied.get('operator_approved') is not True or supplied.get('uses_2026_outcomes') is not False
                or supplied.get('history_sha256')!=digest or supplied.get('miner_library_sha256')!=library_digest
                or not isinstance(supplied.get('records'),dict)):
            raise ValueError('R7_REVIEWED_PROOF_SCOPE_OR_APPROVAL_INVALID')
        for key,p in supplied['records'].items():
            if not isinstance(p,dict):raise ValueError('R7_INVALID_REVIEWED_PROOF_RECORD')
            if key in candidate and candidate[key]!=p:raise ValueError('R7_CONFLICTING_REVIEWED_PROOF:'+key)
            candidate[key]=p
    accepted={};samples={}
    for o,h in histories.items():
        key='|'.join(o);p=candidate.get(key)
        if p is None and o[2]=='spreads':p=candidate.get('|'.join(o[:2]))
        if p is None:continue
        if not _v55_r26f_reviewed_grade_scope(o,h,p,verified,r26f_bundle):issues[key]=['R7_REFERENCE_INTEGRITY_NOT_VERIFIED'];continue
        sample,holds=_v55_r4_proof_validity(p,h,o[2],receipts)
        if (r26f_defect_holds or {}).get(o):holds.add(r26f_defect_holds[o])
        if p.get('r25_oof_method_completed') is True and (not r25_methods or r25_methods.get(key)!=sha(p.get('historical_validation_audit'))):holds.add('R25_OOF_METHOD_NOT_RECOMPUTED_THIS_RUN')
        if (p.get('reference_repricing_audit') or {}).get('scope')=='R23_DIRECT_VERIFIED_EXACT_SIDE_LINE':
            if not r23_scopes or r23_scopes.get(key)!=sha(p):holds.add('R23_DIRECT_SCOPE_NOT_RECOMPUTED_THIS_RUN')
        if not holds:
            from ncaaf_v55_research import v55_verify_existing_qualification_methodology
            method=v55_verify_existing_qualification_methodology(o,sample,p,receipts)
            holds.update(method['holds'])
        if not holds:
            _,screen=_v55_r4_history_screen(sample)
            if o[2]!='h2h' and not screen['pass']:holds.add(screen['reason'])
            price=p.get('reference_repricing_audit') or {}
            if price.get('status')!='PASS' or not price.get('audit_ref'):holds.add('REFERENCE_REPRICING_NOT_REVIEWED')
            if o[2]=='h2h' and (price.get('scope')!='VERIFIED_HISTORICAL_MONEYLINE_PRICE_BAND' or price.get('historical_odds_verified') is not True or not price.get('price_conditioned_occurrences')):
                holds.add('MONEYLINE_PRICE_CONDITIONED_HISTORY_REQUIRED')
        if not holds and o[2]=='h2h':
            ph=_v55_r11_verify_ml_proof_prices(p,r9_prices)
            if ph:holds.add(ph)
        if holds:issues[key]=sorted(holds);continue
        accepted[key]=p;samples[o]=sample
    for key,p in candidate.items():
        if not key.startswith('COMBO|'):continue
        try:components=tuple(sorted(tuple(x) for x in p['components']))
        except (TypeError,KeyError):issues[key]=['INVALID_COMBINATION_IDENTITY'];continue
        if (len(components)<2 or len({o[0] for o in components})!=len(components)
                or key!='COMBO|'+sha(components) or any(o not in samples for o in components)):
            issues[key]=['COMBINATION_COMPONENT_PROOF_MISSING'];continue
        if any(not (accepted['|'.join(o)].get('source_independence_audit') or {}).get('dependency_groups') for o in components):
            issues[key]=['COMBINATION_COMPONENT_DEPENDENCY_REVIEW_MISSING'];continue
        if _v55_r24_directional_dependency([samples[o] for o in components]):
            issues[key]=['R24_IDENTICAL_DIRECTIONAL_GAME_MEMBERSHIP'];continue
        fingerprints=[sha(_v55_r4_occurrence_rows(samples[o])) for o in components]
        if len(fingerprints)!=len(set(fingerprints)):
            issues[key]=['IDENTICAL_REVIEWED_COMPONENT_SAMPLES'];continue
        joint=_v55_r4_intersection([samples[o] for o in components]);m=components[0][2]
        if any(o[2]!=m for o in components):issues[key]=['COMBINATION_MARKET_MISMATCH'];continue
        _,holds=_v55_r4_proof_validity(p,joint,m,receipts,combo=True)
        if (p.get('reference_repricing_audit') or {}).get('scope')=='R23_DIRECT_VERIFIED_EXACT_SIDE_LINE':
            holds.add('R23_DIRECT_SCOPE_NOT_SUPPORTED_FOR_COMBINATION_PROOF')
        if not holds and m=='h2h':
            ph=_v55_r11_verify_ml_proof_prices(p,r9_prices)
            if ph:holds.add(ph)
        if holds:issues[key]=sorted(holds);continue
        accepted[key]=p
    audit={'status':'R7_NO_COMPLETE_REVIEWED_PROOFS' if not accepted else 'R7_REVIEWED_PROOFS_VALIDATED',
           'reviewed_input_records':len(candidate),'accepted_proof_records':len(accepted),'rejected_proof_records':issues,
           'current_json_written':False,'bet_authority':0}
    if accepted and os.getenv('NCAAF_V55_R7_PUBLISH_REVIEWED_PROOFS','0')=='1' and not r23_scopes and not r25_methods:
        # Never silently publish a partial replacement of a reviewed release.
        if issues or len(accepted)!=len(candidate):
            audit['status']='R7_REVIEWED_PROOF_RELEASE_INCOMPLETE_NOT_PUBLISHED'
        else:
            envelope={'schema':'NCAAF_V55_REVIEWED_HISTORICAL_PROOF_RELEASE_R7','operator_approved':True,
                      'uses_2026_outcomes':False,'history_sha256':digest,'miner_library_sha256':library_digest,
                      'records':accepted,'bet_authority':0}
            raw=json.dumps(envelope,sort_keys=True,separators=(',',':'),allow_nan=False).encode();d=hashlib.sha256(raw).hexdigest()
            audit['immutable_proof_receipt']=_v55_r7_write_immutable(gcs,bucket,V55_R7_ROOT+'r7_reviewed/'+d+'.json',raw,'application/json')
            try:
                audit['current_proof_receipt']=_v55_r7_write_immutable(gcs,bucket,V55_R7_ROOT+'current.json',raw,'application/json')
                audit['current_json_written']=True;audit['status']='R7_REVIEWED_PROOF_RELEASE_PUBLISHED'
            except Exception as exc:
                audit['status']='R7_EXISTING_CURRENT_PROOF_PRESERVED';audit['publish_hold']=type(exc).__name__+':'+str(exc)[:160]
    # Only complete validated proofs enter the authority evaluator. Reference
    # records are never passed off as review attestations. A supplied new
    # reviewed bundle becomes effective only after successful publication.
    # A checksum-pinned, explicitly reviewed release that passes all checks is usable
    # directly; publishing an alias is not an integrity requirement.
    audit['standalone_current_json_required']=False
    audit['validated_proofs_used_directly']=len(accepted)
    return accepted,audit


# R8: actual reusable component evidence, not a self-approved production proof.
V55_R8_R7_SHA='d36306ec1ecfe7558ff3735a87f8710fffcc07ed2ad8ab064e2162834aa03280'


def _v55_r8_component_evidence(bundle, histories, verified, receipt):
    """Recompute exact saved prior-selection subsets and multiplicity within
    the entire retained spread/total family (including failed systems).
    Holm controls multiplicity among these retained hypotheses only; it cannot
    repair unknown upstream search/selection or missing point-in-time features.
    """
    from scipy.stats import binomtest
    records={}; groups=defaultdict(list); tests=[]
    for o,h in sorted(histories.items()):
        key='|'.join(o); r=bundle['records'][key]
        fp=sha(_v55_r4_occurrence_rows(h)); groups[(o[2],fp)].append(key)
        if r.get('historical_occurrence_sha256')!=fp:raise ValueError('R8_HISTORY_HASH_DRIFT')
        f=r.get('saved_prior_selection_evidence') or {}; subset={}; issues=[]
        for year,rows in (f.get('folds_by_test_season') or {}).items():
            for y,g,side,line,outcome,train in rows:
                k=(int(y),s(g)); v=(side,line,outcome)
                if not (2013<=int(train)<int(y)==int(year)<=2025) or k in subset or h.get(k)!=v:
                    raise ValueError('R8_INVALID_PRIOR_SELECTION_SUBSET:'+key)
                subset[k]=v
        fhash=sha(_v55_r4_occurrence_rows(subset))
        if fhash!=f.get('sample_sha256') or len(subset)!=f.get('matched_occurrences'):
            raise ValueError('R8_PRIOR_SELECTION_HASH_DRIFT:'+key)
        _,screen=_v55_r4_history_screen(h); _,fscreen=_v55_r4_history_screen(subset)
        if o not in verified:issues.append('REFERENCE_INTEGRITY_NOT_VERIFIED')
        w,l=screen['wins'],screen['losses']; fw,fl=fscreen['wins'],fscreen['losses']
        # Include every retained ATS/totals hypothesis, not just the winners.
        if o[2] in ('spreads','totals'):
            pv=float(binomtest(w,w+l,.5,alternative='greater').pvalue) if w+l else 1.0
            tests.append((pv,key))
        else:pv=None
        records[key]={'family':o[0],'system_id':o[1],'market':o[2],
            'historical_occurrence_sha256':fp,'r7_record_sha256':r['record_sha256'],
            'reference_statistical_screen':screen,'reference_grade_verified':o in verified,
            'prior_selection_occurrences':_v55_r4_occurrence_rows(subset),
            'prior_selection_sha256':fhash,'prior_selection_screen':fscreen,
            'prior_selection_binomial_p':float(binomtest(fw,fw+fl,.5,alternative='greater').pvalue) if fw+fl and o[2] in ('spreads','totals') else None,
            'retained_universe_raw_p':pv,'retained_universe_holm_p':None,
            'frozen_rule_identity':r.get('frozen_rule_identity'),
            'qualification_holds':issues+['UPSTREAM_SEARCH_MULTIPLICITY_NOT_CERTIFIED','PREGAME_FEATURE_VINTAGE_NOT_CERTIFIED','REVIEWED_PRODUCTION_PROOF_REQUIRED'],
            'operator_approved':False,'bet_authority':0}
        if o[2]=='h2h':records[key]['qualification_holds'].append('HISTORICAL_MONEYLINE_ODDS_REQUIRED')
    running=0.; n=len(tests)
    for rank,(pv,key) in enumerate(sorted(tests)):
        running=max(running,min(1.,pv*(n-rank)))
        records[key]['retained_universe_holm_p']=running
    duplicates={}
    for (m,fp),keys in groups.items():
        if len(keys)>1:duplicates[m+'|'+fp]=sorted(keys)
        for key in keys:
            records[key]['historical_dependency_group']='EXACT_HISTORY:'+m+':'+fp
            records[key]['identical_history_systems']=sorted(keys)
            records[key]['record_sha256']=sha(records[key])
    return {'schema':'NCAAF_V55_R8_COMPONENT_QUALIFICATION_EVIDENCE_V1',
        'r7_receipt':receipt,'history_sha256':bundle['history_sha256'],'miner_library_sha256':bundle['miner_library_sha256'],
        'uses_2026_outcomes':False,'operator_approved':False,'bet_authority':0,
        'retained_universe_hypotheses':n,'multiplicity_scope':'RETAINED_HYPOTHESES_ONLY_NOT_ORIGINAL_DISCOVERY_UNIVERSE',
        'binomial_assumption':'INDEPENDENT_BERNOULLI_REFERENCE_OUTCOMES_NOT_ATTESTED',
        'records':records,'duplicate_history_groups':duplicates,
        'production_proof_created':False}


def _v55_r8_persist_component_evidence(bundle,histories,verified,receipt,gcs,bucket):
    import gzip
    evidence=_v55_r8_component_evidence(bundle,histories,verified,receipt)
    payload=gzip.compress(json.dumps(evidence,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    d=hashlib.sha256(payload).hexdigest()
    saved=_v55_r7_write_immutable(gcs,bucket,V55_R7_ROOT+'r8/'+d+'.json.gz',payload,'application/gzip')
    records=evidence['records']
    return {'status':'R8_COMPONENT_EVIDENCE_PERSISTED','receipt':saved,'record_count':len(records),
        'retained_universe_hypotheses':evidence['retained_universe_hypotheses'],
        'duplicate_history_groups':evidence['duplicate_history_groups'],
        'prior_selection_screen_passes':sum(r['prior_selection_screen']['pass'] for r in records.values() if r['market']!='h2h'),
        'retained_universe_holm_below_005':sum(r['retained_universe_holm_p'] is not None and r['retained_universe_holm_p']<=.05 for r in records.values()),
        'production_proof_created':False,'bet_authority':0}


# R9: recover actual market reference inputs, not new discovery or synthetic approval.
V55_R9_R8_SHA='227758dca79625c499d8be5f7fe9c7fc153406f4cf92470991e13c2a00b2274d'
V55_R9_MARKET_ATOMS=frozenset(('FAV_7_10','FAV_10_14','DOG_3_7','DOG_10_14',
    'TOTAL_58_PLUS','TOTAL_55_PLUS','TOTAL_60_99','IMPLIED_OPP_SCORE_LE_10',
    'IMPLIED_OPP_SCORE_LE_14','SPREAD_TOTAL_RATIO_25P_PLUS','SPREAD_TOTAL_RATIO_35P_PLUS',
    'BIG_FAVORITE_LOW_IMPLIED_OPP'))
V55_R9_MARKET_TABLE='sharplogger.sharp_data.ncaaf_archive_market_provider_quotes_v1'


def _v55_r9_read_r8(gcs,bucket,bundle,histories,verified):
    import gzip
    uri='gs://'+bucket+'/'+V55_R7_ROOT+'r8/'+V55_R9_R8_SHA+'.json.gz'
    raw=gcs.bucket(bucket).blob(uri.split('/',3)[3]).download_as_bytes()
    if hashlib.sha256(raw).hexdigest()!=V55_R9_R8_SHA:raise ValueError('R9_R8_PIN_MISMATCH')
    doc=json.loads(gzip.decompress(raw))
    if (doc.get('schema')!='NCAAF_V55_R8_COMPONENT_QUALIFICATION_EVIDENCE_V1'
        or doc.get('history_sha256')!=bundle['history_sha256']
        or doc.get('miner_library_sha256')!=bundle['miner_library_sha256']
        or doc.get('uses_2026_outcomes') is not False or doc.get('bet_authority')!=0
        or doc.get('operator_approved') is not False
        or (doc.get('r7_receipt') or {}).get('sha256')!=V55_R8_R7_SHA):
        raise ValueError('R9_R8_SCOPE_MISMATCH')
    if set(doc['records'])!={'|'.join(o) for o in histories}:raise ValueError('R9_R8_SYSTEM_SET_MISMATCH')
    priority={}
    for o,h in histories.items():
        key='|'.join(o); r=doc['records'][key]; prior=bundle['records'][key]
        if (r.get('record_sha256')!=sha({k:v for k,v in r.items() if k!='record_sha256'})
            or r.get('r7_record_sha256')!=prior['record_sha256']
            or r.get('historical_occurrence_sha256')!=sha(_v55_r4_occurrence_rows(h))
            or r.get('frozen_rule_identity')!=prior.get('frozen_rule_identity')):
            raise ValueError('R9_R8_RECORD_DRIFT:'+key)
        subset={}
        for y,g,side,line,outcome in r['prior_selection_occurrences']:
            k=(int(y),s(g)); v=(side,line,outcome)
            if not 2013<=k[0]<=2025 or k in subset or h.get(k)!=v:raise ValueError('R9_R8_BAD_SUBSET:'+key)
            subset[k]=v
        if r.get('prior_selection_sha256')!=sha(_v55_r4_occurrence_rows(subset)):raise ValueError('R9_R8_SUBSET_HASH_DRIFT:'+key)
        if o in verified and o[2]!='h2h' and r['reference_statistical_screen']['pass'] and r['prior_selection_screen']['pass']:
            priority[o]=subset
    return doc,priority,{'uri':uri,'sha256':V55_R9_R8_SHA}


def _v55_r9_provider_market_rows(rows,fixtures,team_map):
    """CFBD /lines: paired reference prices, exact ordered names, no timestamp invention.
    Reject conflicting versions for the same provider/game. All observations are
    reference-only; original executable price and actual capture time remain unknown.
    """
    import statistics
    seen=defaultdict(lambda:defaultdict(set)); counts=Counter()
    for raw in rows:
        r=dict(raw.items()); counts['rows_read']+=1
        y=num(r.get('season')); gid=_v55_live_id(r.get('game_id'))
        if y is None or y!=int(y) or not 2013<=y<=2025:continue
        k=(int(y),gid); f=fixtures.get(k)
        if not f or s(r.get('source_endpoint'))!='/lines':continue
        ss=team_map.get(k,{})
        for side,field in (('home','home_team'),('away','away_team')):
            name=f[side]; source=ss.get(name,{})
            if _v55_cfbd_school_key(r.get(field)) not in {_v55_cfbd_school_key(name),_v55_cfbd_school_key(source.get('source_team_label'))}- {''}:break
        else:
            book=s(r.get('provider')).strip().lower()
            if not book:continue
            d=seen[k,book]; counts['identity_matched_rows']+=1
            for fld,lo,hi in (('spread_open',-100,100),('total_open',1,150)):
                v=num(r.get(fld))
                if v is not None and lo<=v<=hi:d[fld].add(v)
            h,a=num(r.get('home_ml_quoted')),num(r.get('away_ml_quoted'))
            if profit(h) is not None:d['home_ml'].add(h)
            if profit(a) is not None:d['away_ml'].add(a)
            # Both sides must occur in the same source row; never assemble a pair
            # from separate incomplete historical rows.
            if profit(h) is not None and profit(a) is not None:d['paired_ml'].add((h,a))
            continue
        counts['ordered_identity_mismatch']+=1
    opens=defaultdict(lambda:defaultdict(dict)); prices=defaultdict(dict)
    for (k,book),d in seen.items():
        for fld in ('spread_open','total_open'):
            v=d.get(fld,set())
            if len(v)==1:opens[k][fld][book]=next(iter(v))
            elif len(v)>1:counts['conflicting_'+fld]+=1
        if len(d.get('paired_ml',()))==len(d.get('home_ml',()))==len(d.get('away_ml',()))==1:
            prices[k][book]=next(iter(d['paired_ml']))
        elif d.get('paired_ml'):counts['conflicting_ml_provider_pair']+=1
    refs={}
    for k,fields in opens.items():
        refs[k]={}
        for fld,books in fields.items():
            vals=[v for b,v in books.items() if 'consensus' in b] or list(books.values())
            if vals and max(vals)-min(vals)<=7:refs[k][fld]=float(statistics.median(vals))
            else:counts['dispersed_'+fld]+=1
    return dict(prices),refs,dict(counts)


def _v55_r9_market_replay(priority,histories,library,fixtures,opening_refs,evaluator):
    """Run the actual hash-verified frozen evaluator on opener-only inputs.
    Check all canonical games with required inputs, not just winning occurrences.
    Never replace an opener with its closing/quoted line. No discovery/refit.
    """
    import pandas as pd
    rules={(r['rule_id'],r['market']):r for r in library}
    groups={o:rules[o[1],o[2]] for o in priority if o[0]=='SYSTEM_MINER'
            and (o[1],o[2]) in rules and set(rules[o[1],o[2]]['atoms'])<=V55_R9_MARKET_ATOMS}
    out={}
    for m in sorted({o[2] for o in groups}):
        keys=sorted(fixtures); rows=[]
        for k in keys:
            f=fixtures[k]; op=opening_refs.get(k,{})
            rows.append({'Season':k[0],'Game_Start':f['date'],'Is_Home':1,
                         'Team_Norm':f['home'],'Opponent_Norm':f['away'],
                         'Opening_Spread':f['open_spread'] if f['open_spread'] is not None else op.get('spread_open'),
                         'Opening_Total':op.get('total_open')})
        frame=pd.DataFrame(rows)
        if frame.empty:continue
        atoms={a['name']:a['mask'] for a in evaluator(frame,for_live=True,market=m,enforce_support_floor=False)}
        for o,r in groups.items():
            if o[2]!=m:continue
            names=r['atoms']; available=set(); fires=set(); exact=[]; mismatches=[]; missing=[]
            need_sp=any(not x.startswith('TOTAL_') for x in names)
            need_tot=any(not x.startswith(('DOG_','FAV_')) for x in names)
            side=('OVER' if r['direction']=='PLAY_ON' else 'UNDER') if m=='totals' else ('HOME' if r['direction']=='PLAY_ON' else 'AWAY')
            for i,k in enumerate(keys):
                v=rows[i]
                if (need_sp and num(v['Opening_Spread']) is None) or (need_tot and num(v['Opening_Total']) is None) or any(x not in atoms for x in names):continue
                available.add(k)
                if all(bool(atoms[x][i]) for x in names):fires.add(k)
            for k,v in priority[o].items():
                if k not in available:missing.append(list(k))
                elif k not in fires or v[0]!=side:mismatches.append(list(k))
                else:exact.append([k[0],k[1],*v])
            out['|'.join(o)]={'atoms':names,'direction':r['direction'],'priority_occurrences':len(priority[o]),
                'reproduced_prior_occurrences':exact,'missing_input_games':missing,'predicate_mismatch_games':mismatches,
                'available_canonical_games':len(available),'fired_canonical_games':len(fires),
                'fires_absent_from_full_saved_history':len(fires-set(histories[o])),
                'all_prior_predicates_reproduced':len(exact)==len(priority[o]) and bool(exact),
                'feature_source':'CANONICAL_PAIRED_SPREAD_AND_CFBD_PROVIDER_OPEN_FIELDS',
                'historical_capture_timestamp_certified':False,'selection_bias_certified':False,'bet_authority':0}
    return out


def _v55_r9_ml_reference_diagnostic(history,q,prices):
    """Comparable archived American price bands; one game, one provider.
    Prefer exact current provider; otherwise use a fixed lexicographic provider
    policy chosen before looking at its price or outcome. Explicitly research-only.
    """
    target=profit(q['odds'])
    if target is None:return {'status':'HOLD_INVALID_LIVE_ODDS','research_only':True,'bet_authority':0}
    # Fixed 5-percentage-point implied-probability bins, not tuned to results.
    band=min(19,int((1/(1+target))*20)); selected={}; returns=[]; books=Counter(); source_rows=[]
    for k,v in sorted(history.items()):
        if v[0]!=q['side'] or v[1] is not None:continue
        choices=prices.get(k,{})
        # Prefer the actual current book. Consensus is not a bookmaker.
        choices={b:p for b,p in choices.items() if 'consensus' not in b}
        if not choices:continue
        book=q['book'] if q['book'] in choices else min(choices)
        h,a=choices[book]; price=h if v[0]=='HOME' else a; net=profit(price)
        if net is None or min(19,int((1/(1+net))*20))!=band:continue
        selected[k]=v;books[book]+=1;source_rows.append([k[0],k[1],v[0],v[2],book,price])
        returns.append(net if v[2]=='WIN' else -1. if v[2]=='LOSS' else 0.)
    _,screen=_v55_r4_history_screen(selected,odds=q['odds']);metrics=_v55_r4_current_ev(selected,q['odds'])
    passed=bool(screen['pass'] and metrics and metrics['repriced_roi']>=V55_R4_MIN_EV and metrics['repriced_lower_roi']>0)
    return {'status':'PASS_ARCHIVED_MONEYLINE_REFERENCE_SCREEN' if passed else 'HOLD_ARCHIVED_MONEYLINE_REFERENCE_SCREEN',
            'research_only':True,'bet_authority':0,'sample_games':len(selected),'sample_sha256':sha(_v55_r4_occurrence_rows(selected)),
            'price_sample_sha256':sha(source_rows),'price_band_implied_probability':[band/20,(band+1)/20],
            'provider_counts':dict(books),'archived_reference_roi':sum(returns)/len(returns) if returns else None,
            'screen':screen,'hypothetical_current_price_return':metrics,
            'historical_price_source':V55_R9_MARKET_TABLE,'historical_executable_price_certified':False,
            'provider_policy':'EXACT_CURRENT_BOOK_ELSE_LEXICOGRAPHIC_NONCONSENSUS_BEFORE_PRICE_FILTER'}


def _v55_r9_recover_market_evidence(gcs,bq,bucket,bundle,histories,verified,library,evaluator,receipts):
    import gzip
    import ncaaf_v55_research as research
    r8,priority,r8_receipt=_v55_r9_read_r8(gcs,bucket,bundle,histories,verified)
    canonical=tuple(_v55_r7_read_source(gcs,receipts,n) for n in V55_R7_CANONICAL)
    _,games,_,team_map,_=research._checked_canonical(*canonical)
    fixtures=_v55_r7_canonical_fixtures(games,team_map)
    fields={f.name for f in bq.get_table(V55_R9_MARKET_TABLE).schema}
    required={'season','game_id','home_team','away_team','provider','source_endpoint','spread_open','total_open','home_ml_quoted','away_ml_quoted'}
    if not required<=fields:raise ValueError('R9_CFBD_PROVIDER_SCHEMA_MISSING:'+str(sorted(required-fields)))
    sql='SELECT '+','.join(sorted(required))+f' FROM `{V55_R9_MARKET_TABLE}` WHERE SAFE_CAST(season AS INT64) BETWEEN 2013 AND 2025 AND source_endpoint=\'/lines\''
    prices,openers,counts=_v55_r9_provider_market_rows(bq.query(sql).result(page_size=10000),fixtures,team_map)
    replay=_v55_r9_market_replay(priority,histories,library,fixtures,openers,evaluator)
    # Exact normalized references become reusable data rather than merely a count.
    payload={'schema':'NCAAF_V55_R9_CFBD_MARKET_REFERENCE_RECOVERY','r8_receipt':r8_receipt,
        'history_sha256':bundle['history_sha256'],'miner_library_sha256':bundle['miner_library_sha256'],
        'source':V55_R9_MARKET_TABLE,'query_sha256':sha(sql),'source_counts':counts,
        'price_pairs':[[y,g,b,h,a] for (y,g),p in sorted(prices.items()) for b,(h,a) in sorted(p.items())],
        'opening_references':[[y,g,v] for (y,g),v in sorted(openers.items())],
        'priority_market_replay':replay,'uses_2026_outcomes':False,'bet_authority':0,'operator_approved':False}
    raw=gzip.compress(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    checksum=hashlib.sha256(raw).hexdigest()
    receipt=_v55_r7_write_immutable(gcs,bucket,V55_R7_ROOT+'r9_market_recovery/'+checksum+'.json.gz',raw,'application/gzip')
    ml_histories={o:h for o,h in verified.items() if o[2]=='h2h'}
    return prices,{'status':'R9_CFBD_MARKET_REFERENCES_RECOVERED' if prices or openers else 'HOLD_NO_CFBD_MARKET_REFERENCES',
        'receipt':receipt,'r8_receipt':r8_receipt,'priority_systems':len(priority),'market_predicates_replayed':len(replay),
        'market_predicate_results':{k:{x:(len(y) if x in ('reproduced_prior_occurrences','missing_input_games','predicate_mismatch_games') else y) for x,y in v.items()} for k,v in replay.items()},
        'games_with_paired_ml_reference':len(prices),'provider_pairs':sum(map(len,prices.values())),
        'ml_systems_with_reference_prices':sum(any(k in prices for k in h) for h in ml_histories.values()),
        'ml_occurrences_with_reference_prices':sum(sum(k in prices for k in h) for h in ml_histories.values()),
        'source_counts':counts,'production_proof_created':False,'bet_authority':0}


V55_R10_R9_MARKET_SHA='fb298864587568af04ef65b2b57628fa7e70a824cca8312ade04c487a1f60434'


def _v55_r10_load_r9_market_references(gcs,bucket,bundle,histories,verified):
    """Consume the immutable actual R9 market references; do not rerun archive SQL."""
    import gzip
    checksum=s(os.getenv('NCAAF_V55_R10_R9_MARKET_SHA256')) or V55_R10_R9_MARKET_SHA
    if len(checksum)!=64 or any(c not in '0123456789abcdef' for c in checksum):raise ValueError('R10_INVALID_R9_PIN')
    path=V55_R7_ROOT+'r9_market_recovery/'+checksum+'.json.gz'
    raw=gcs.bucket(bucket).blob(path).download_as_bytes()
    if hashlib.sha256(raw).hexdigest()!=checksum:raise ValueError('R10_R9_MARKET_HASH_MISMATCH')
    d=json.loads(gzip.decompress(raw))
    if (d.get('schema')!='NCAAF_V55_R9_CFBD_MARKET_REFERENCE_RECOVERY'
        or d.get('history_sha256')!=bundle['history_sha256']
        or d.get('miner_library_sha256')!=bundle['miner_library_sha256']
        or d.get('uses_2026_outcomes') is not False or d.get('operator_approved') is not False
        or d.get('bet_authority')!=0 or d.get('source')!=V55_R9_MARKET_TABLE
        or (d.get('r8_receipt') or {}).get('sha256')!=V55_R9_R8_SHA):
        raise ValueError('R10_R9_MARKET_SCOPE_MISMATCH')
    prices=defaultdict(dict)
    for y,g,book,h,a in d['price_pairs']:
        y=int(y);g=s(g);book=s(book).lower();h=num(h);a=num(a)
        if not 2013<=y<=2025 or not g or not book or profit(h) is None or profit(a) is None or book in prices[y,g]:
            raise ValueError('R10_INVALID_R9_PROVIDER_PRICE_PAIR')
        prices[y,g][book]=(h,a)
    ml={o:h for o,h in verified.items() if o[2]=='h2h'}
    return prices,{'status':'R10_REUSED_PINNED_R9_MARKET_REFERENCES','receipt':{'uri':'gs://'+bucket+'/'+path,'sha256':checksum},
        'games_with_paired_ml_reference':len(prices),'provider_pairs':sum(map(len,prices.values())),
        'ml_systems_with_reference_prices':sum(any(k in prices for k in h) for h in ml.values()),
        'ml_occurrences_with_reference_prices':sum(sum(k in prices for k in h) for h in ml.values()),
        'source_counts':d.get('source_counts',{}),'production_proof_created':False,'bet_authority':0}


def _v55_r11_verify_ml_proof_prices(proof, prices):
    """Check reviewed price rows against the pinned R9 paired-provider archive.
    This verifies reference price identity, not executable historical timing.
    """
    if prices is None:return 'R11_PINNED_MONEYLINE_REFERENCE_REQUIRED'
    scope=proof.get('reference_repricing_audit') or {}
    rows=scope.get('price_conditioned_occurrences')
    if not isinstance(rows,list) or not rows:return 'R11_MONEYLINE_PRICE_ROWS_MISSING'
    for row in rows:
        try:
            y,g,side,outcome,odds=row
            if side not in ('HOME','AWAY'):raise ValueError('side')
            pairs=prices.get((int(y),s(g)),{})
            if not any('consensus' not in book and num(pair[0 if side=='HOME' else 1])==num(odds)
                       for book,pair in pairs.items()):return 'R11_REVIEWED_PRICE_NOT_IN_PINNED_ARCHIVE'
        except (ValueError,TypeError,IndexError):return 'R11_INVALID_REVIEWED_PRICE_ROW'
    return None


def _v55_r18_direct_reference_qualification(histories, verified, recovery, candidates, signals, quotes, *, at, reference_receipts):
    """Qualify the already verified reference samples directly, independently of
    the optional proof index. This is not a production certificate.

    R7 verifies exact occurrence membership, CFBD grades and release hashes;
    R12 verifies the two totals supplements. The caller passes only samples
    verified by those readers. An exact live-definition link is required to
    connect a historical system to a current original capture. The unchanged
    production proof/price/dependence checks remain the authority boundary.
    """
    links={(r['family'],r['system_id'],r['market']):r for r in (recovery or {}).get('records',[])}
    qmap={_v55_r4_quote_key(q):q for raw in quotes if (q:=quote_normal(raw,at)) is not None}
    systems={};by_family={f:Counter() for f in sorted(BRAINS)}
    for o,h in sorted(histories.items()):
        v=(verified or {}).get(o);digest=sha(_v55_r4_occurrence_rows(h));link=links.get(o,{})
        verified_sample=bool(h and v is not None and v==h and reference_receipts.get('r7'))
        if o[2]=='totals' and link.get('source_occurrence_counts',{}).get('R11_VERIFIED_OOF_REFERENCE_OVERLAY'):
            verified_sample=verified_sample and bool(reference_receipts.get('totals_overlay'))
        definition=s(link.get('expected_live_definition_sha256'))
        identity=bool(verified_sample and len(definition)==64 and link.get('historical_occurrence_sha256')==digest and
            link.get('identity_status') in ('CURRENT_LIBRARY_IDENTITY_MATCH','R11_MODEL_RECIPE_REFERENCE_SAMPLE_MATCH','REVIEWED_EXACT_HISTORICAL_LIVE_DEFINITION'))
        _,screen=_v55_r4_history_screen(h)
        status=('HOLD_REFERENCE_SAMPLE_NOT_VERIFIED' if not verified_sample else
                'VERIFIED_MONEYLINE_DIRECTION_HISTORY' if o[2]=='h2h' else
                'REFERENCE_STATISTICALLY_QUALIFIED' if screen['pass'] else 'REFERENCE_STATISTICAL_SCREEN_FAILED')
        row={'family':o[0],'system_id':o[1],'market':o[2],'status':status,'historical_occurrence_sha256':digest,
             'historical_games':len(h),'grade_integrity_verified':verified_sample,'live_definition_linked':identity,
             'expected_live_definition_sha256':definition if identity else None,'statistical_screen':screen,
             'research_only':True,'bet_authority':0}
        systems[o]=row;by_family[o[0]][status]+=1
        if identity:by_family[o[0]]['exact_definition_links']+=1
    current=defaultdict(list)
    for e in signals:
        if not isinstance(e,dict):continue
        key=_v55_r4_quote_key(e);o=(family(e.get('source_family')),s(e.get('system_id')),key[1]);r=systems.get(o,{})
        if key in qmap and r.get('live_definition_linked') and not _v55_r4_event_hold(e,o,qmap[key],{'live_definition_sha256':r['expected_live_definition_sha256']},at):
            current[key,o].append(e)
    counts=Counter();qualified=[]
    for c in candidates:
        key=_v55_r4_quote_key(c);components=tuple(tuple(o) for o in c.get('components',[]));reasons=[]
        if not components or key not in qmap:reasons.append('NO_EXACT_CURRENT_QUOTE')
        for o in components:
            r=systems.get(o,{})
            if not r.get('grade_integrity_verified'):reasons.append('UNVERIFIED_REFERENCE_SAMPLE')
            if not r.get('live_definition_linked'):reasons.append('HISTORICAL_LIVE_DEFINITION_NOT_LINKED')
            if not current.get((key,o)):reasons.append('NO_EXACT_ORIGINAL_LINKED_CAPTURE')
        # Preserve actual event/definition conflicts and dependencies. Research
        # combinations do not become independent just because samples overlap.
        for hold in c.get('holds',[]):
            if hold in ('DEPENDENT_OR_UNATTESTED_COMBINATION_SOURCES','IDENTICAL_HISTORICAL_COMPONENT_SAMPLES',
                        'IDENTICAL_REVIEWED_COMPONENT_SAMPLES','CONFLICTING_LIVE_COMPONENT_DEFINITION',
                        'HISTORICAL_COMBINATION_ENUMERATION_INCOMPLETE'):
                reasons.append(hold)
        diagnostic=c.get('r6_reference_diagnostic') or {}
        if not s(diagnostic.get('status')).startswith('PASS_'):reasons.append('CURRENT_REFERENCE_PRICE_SCREEN_NOT_PASSED')
        status='DIRECT_REFERENCE_CURRENT_SCREEN_PASS' if not reasons else 'DIRECT_REFERENCE_CURRENT_HOLD'
        c['r18_direct_reference_qualification']={'status':status,'holds':sorted(set(reasons)),
            'historical_reference_sample_sha256':diagnostic.get('sample_sha256'),'research_only':True,'bet_authority':0}
        counts[status]+=1
        if not reasons:
            qualified.append({'game_id':c['game_id'],'market':c['market'],'side':c['side'],'book':c['book'],'line':c['line'],
                              'odds':c['odds'],'components':components,'sample_sha256':diagnostic.get('sample_sha256'),
                              'research_only':True,'bet_authority':0})
    return {'status':'DIRECT_PINNED_HISTORICAL_REFERENCE_QUALIFICATION_EVALUATED','standalone_proof_index_required':False,
            'reference_receipts':reference_receipts,'systems':list(systems.values()),'by_family':{f:dict(c) for f,c in by_family.items()},
            'verified_reference_systems':sum(r['grade_integrity_verified'] for r in systems.values()),
            'statistically_qualified_reference_systems':sum(r['status']=='REFERENCE_STATISTICALLY_QUALIFIED' for r in systems.values()),
            'exact_definition_linked_systems':sum(r['live_definition_linked'] for r in systems.values()),
            'current_reference_status_counts':dict(counts),'current_reference_screen_passes':qualified,
            'production_certification_inferred':False,'research_only':True,'bet_authority':0}


def _v55_r26g_estimator_streak_scope(spec, expected_features, expected_recipe):
    """Inspect the fitted final HGB tree structures, not feature importance.
    Only the known direct numeric estimator is supported; no pipeline guessing.
    This certifies final-estimator invariance, not historical OOF fold parity.
    """
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor
    cols=list(spec.get('features',[])); model=spec.get('model')
    if cols!=list(expected_features) or not cols or len(set(cols))!=len(cols) or spec.get('recipe_sha256')!=expected_recipe or len(s(expected_recipe))!=64:
        raise ValueError('R26G_ESTIMATOR_RECIPE_MISMATCH')
    if type(model) is not HistGradientBoostingRegressor or model.n_features_in_!=len(cols):
        raise ValueError('R26G_UNSUPPORTED_ESTIMATOR')
    if getattr(model,'feature_names_in_',None) is not None and list(model.feature_names_in_)!=cols:
        raise ValueError('R26G_ESTIMATOR_FEATURE_ORDER_MISMATCH')
    affected={i for i,f in enumerate(cols) if 'Conference_Game_Streak_Prior' in f}
    counts=Counter(); trees=0; tree_digests=[]
    for iteration in model._predictors:
        if len(iteration)!=1:raise ValueError('R26G_UNSUPPORTED_TREE_LAYOUT')
        for tree in iteration:
            nodes=tree.nodes
            if not {'is_leaf','feature_idx'}<=set(nodes.dtype.names or ()):raise ValueError('R26G_UNKNOWN_NODE_SCHEMA')
            if not len(nodes):raise ValueError('R26G_EMPTY_TREE')
            for n in nodes:
                if int(n['is_leaf']) not in (0,1):raise ValueError('R26G_INVALID_LEAF_FLAG')
                if not n['is_leaf']:
                    idx=int(n['feature_idx'])
                    if not 0<=idx<len(cols):raise ValueError('R26G_INVALID_SPLIT_INDEX')
                    counts[idx]+=1
            tree_digests.append(hashlib.sha256(nodes.tobytes()+str(nodes.dtype.descr).encode()).hexdigest())
            trees+=1
    if not trees or trees!=int(model.n_iter_):raise ValueError('R26G_INCOMPLETE_TREE_SCAN')
    used=sorted(affected & set(counts)); checks=0; max_delta=None
    if not used:
        # Structural non-use is the proof; perturbation is an additional sanity check.
        rng=np.random.default_rng(2607)
        X=rng.normal(size=(12,len(cols))); X[::3,:]=np.nan
        base=model.predict(X); max_delta=0.0
        if not np.isfinite(base).all():raise ValueError('R26G_NONFINITE_PREDICTION')
        for val in (np.nan,-1000.,0.,1.,6.,1000.):
            variant=X.copy()
            for idx in affected:variant[:,idx]=val
            result=model.predict(variant)
            if not np.isfinite(result).all():raise ValueError('R26G_NONFINITE_PERTURBED_PREDICTION')
            max_delta=max(max_delta,float(np.max(np.abs(result-base))));checks+=len(X)
            if not np.array_equal(result,base):raise ValueError('R26G_PREDICTION_INVARIANCE_FAILED')
    return {'status':'HOLD_R26G_STREAK_SPLITS_USED' if used else 'PASS_R26G_FINAL_ESTIMATOR_STREAK_INVARIANT',
            'recipe_sha256':expected_recipe,'feature_count':len(cols),'tree_count':trees,'split_count':sum(counts.values()),
            'tree_structure_sha256':sha([tree_digests,model._baseline_prediction.tolist()]),'used_feature_count':len(counts),'streak_fields':[cols[i] for i in sorted(affected)],
            'streak_split_counts':{cols[i]:counts[i] for i in used},'used_features':[cols[i] for i in sorted(counts)],
            'prediction_checks':checks,'max_prediction_delta':max_delta,'historical_fold_invariance_inferred':False,'bet_authority':0}


def _v55_r26g_read_estimator_scope(gcs,bucket,manifest,recipe_models):
    """Read hash-pinned deployed estimator bytes for each independently scoped model."""
    import joblib
    out={}
    for name in ('FULL_CORE_margin','FULL_CORE_total','FULL_STAT_margin','FULL_STAT_total'):
        try:
            record=recipe_models[name]; ref=(manifest.get('artifacts') or {})[name]
            expected=record['model_artifact_sha256'];uri=s(ref.get('uri'))
            if len(expected)!=64 or ref.get('sha256')!=expected or not uri.startswith('gs://'):raise ValueError('R26G_MODEL_ARTIFACT_NOT_LINKED')
            b,k=uri[5:].split('/',1);raw=gcs.bucket(b).blob(k).download_as_bytes()
            if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('R26G_MODEL_ARTIFACT_HASH_MISMATCH')
            spec=joblib.load(io.BytesIO(raw))
            result=_v55_r26g_estimator_streak_scope(spec,record['features'],record['recipe_sha256'])
            out[name]={**result,'model_artifact_sha256':expected,'uri':uri,'artifact_bytes_verified':True}
        except Exception as exc:
            out[name]={'status':'HOLD_R26G_ESTIMATOR_INSPECTION','error':type(exc).__name__+':'+str(exc)[:180],'bet_authority':0}
    return out


def _v55_r26g_invariant_model_record(record, model):
    return bool(record and model and record.get('status')=='PASS_R26G_FINAL_ESTIMATOR_STREAK_INVARIANT' and record.get('artifact_bytes_verified') is True
                and record.get('model_artifact_sha256')==model.get('model_artifact_sha256') and record.get('recipe_sha256')==model.get('recipe_sha256')
                and len(s(model.get('model_artifact_sha256')))==64 and len(s(model.get('recipe_sha256')))==64
                and record.get('streak_split_counts')=={} and record.get('max_prediction_delta')==0.0 and record.get('prediction_checks',0)>0)


def _v55_r26f_defect_hold(origin, miner_rules, recipe_audit=None):
    """The confirmed streak defect is local to its consumers, never a global veto."""
    fam,sid,m=origin
    if fam=='SYSTEM_MINER':
        r=(miner_rules or {}).get(sid) or {}
        if r.get('market')==m and 'CFBD_CONFERENCE_STREAK_2PLUS' in r.get('atoms',[]):
            return 'R26F_LEGACY_CONFERENCE_STREAK_RULE_REQUIRES_TARGETED_REVIEW'
    if fam in ('CORE','STAT') and sid==('OOF_TOTAL_DIRECTION_V1' if m=='totals' else 'OOF_MARGIN_DIRECTION_V1'):
        name=f'FULL_{fam}_{"total" if m=="totals" else "margin"}'
        model=((recipe_audit or {}).get('models') or {}).get(name) or {}
        if any('Conference_Game_Streak_Prior' in f for f in model.get('features',[])):
            scope=((recipe_audit or {}).get('r26g_estimator_scope') or {}).get(name)
            if not _v55_r26g_invariant_model_record(scope,model):
                return 'R26F_LEGACY_CONFERENCE_STREAK_MODEL_REQUIRES_TARGETED_REVIEW'
        if fam=='CORE' and not model.get('features'):
            # Both existing OOF CORE recipes are known affected. Missing recipe
            # metadata is not a reason to allow the frozen CORE release.
            return 'R26F_CORE_RECIPE_SCOPE_NOT_VERIFIED'
    return None


def _v55_r4_build_candidates(histories, proofs, receipts, signals, proposals, quotes, results, miner_rules, *, at, truncated=False, recovered_links=None, r7_verified=None, r9_prices=None, observed_signals=(), r26f_bundle=None, r26f_recipe_audit=None):
    """Build actual decision candidates directly from reviewed history and live
    signals. No prior ROI candidate or legacy ROI certificate is a prerequisite.
    Missing evidence generates an explicit candidate HOLD, not disappearance.
    """
    qmap={};ambiguous=set()
    for raw in quotes:
        q=quote_normal(raw,at)
        if q is None:continue
        key=_v55_r4_quote_key(q)
        if key in qmap and qmap[key]['kickoff']!=q['kickoff']:ambiguous.add(key)
        qmap[key]=q
    for k in ambiguous:qmap.pop(k,None)
    events=defaultdict(dict);conflicts=set();raw_origins=defaultdict(set)
    for e in signals:
        if not isinstance(e,dict):continue
        key=_v55_r4_quote_key(e);origin=(family(e.get('source_family')),s(e.get('system_id')),key[1])
        if key not in qmap or origin[0] not in BRAINS or not origin[1]:continue
        raw_origins[key].add(origin)
        if e.get('producer')==V55_RECOVERED_MARKET_PRODUCER:continue
        old=events[key].get(origin)
        if old and (s(old.get('frozen_definition_sha256')),s(old.get('evidence_family_key')))!=(s(e.get('frozen_definition_sha256')),s(e.get('evidence_family_key'))):
            conflicts.add((key,origin));continue
        if old is None or (clock(e.get('signal_observed_at_utc')) or datetime.min.replace(tzinfo=timezone.utc))>(clock(old.get('signal_observed_at_utc')) or datetime.min.replace(tzinfo=timezone.utc)):
            events[key][origin]=e
    # R14: retain genuine but recipe-held model origins as explicit HOLD candidates.
    # They never enter the validated event map and cannot receive authority.
    reference_captures=defaultdict(set)
    for e in observed_signals:
        if not isinstance(e,dict) or e.get('producer')!=V55_R4_MODEL_PRODUCER:continue
        key=_v55_r4_quote_key(e);origin=(family(e.get('source_family')),s(e.get('system_id')),key[1])
        if key not in qmap or origin[0] not in ('CORE','STAT'):continue
        if not _v55_r14_model_reference_capture_valid(e,qmap[key],at):continue
        raw_origins[key].add(origin)
        reference_captures[key,origin].add(s(e.get('signal_capture_ref') or e.get('source_capture_ref')))
    for r in proposals:
        key=_v55_r4_quote_key(r,proposal=True);fam=family(r.get('source_family'))
        if key in qmap and fam in ('CORE','STAT'):
            raw_origins[key].add((fam,'OOF_TOTAL_DIRECTION_V1' if key[1]=='totals' else 'OOF_MARGIN_DIRECTION_V1',key[1]))
    # All individual origins plus the exact historical combinations already
    # produced by the R2 intersection path. No CORE gate, no duplicate quote votes.
    combos=defaultdict(set)
    for key,origins in raw_origins.items():combos[key].update((o,) for o in origins)
    for r in results:
        key=_v55_r4_quote_key(r);component=tuple(sorted(tuple(x) for x in r['components']))
        if key in qmap and all(o in raw_origins.get(key,set()) for o in component):combos[key].add(component)
    links={(r['family'],r['system_id'],r['market']):r for r in (recovered_links or {}).get('records',[])}
    valid={};reports=[]
    for origin,history in sorted(histories.items()):
        proof=proofs.get('|'.join(origin))
        if proof is None and origin[2]=='spreads':proof=proofs.get('|'.join(origin[:2]))
        subset,holds=_v55_r4_proof_validity(proof,history,origin[2],receipts)
        if r7_verified is not None and (origin not in r7_verified or proof is not None) and not _v55_r26f_reviewed_grade_scope(origin,history,proof,r7_verified,r26f_bundle):
            holds.add('R7_REFERENCE_INTEGRITY_NOT_VERIFIED')
        defect_hold=_v55_r26f_defect_hold(origin,miner_rules,r26f_recipe_audit)
        if defect_hold:holds.add(defect_hold)
        by_year,screen=_v55_r4_history_screen(history)
        # This is proof readiness, not a ML price-qualified probability.
        # Identity can be linked independently of approval. Do not pass this
        # identity-only record into the proof validator or grant authority.
        link=links.get(origin) or {}
        identity_only={}
        if (((origin[0]=='SYSTEM_MINER' and link.get('identity_status')=='CURRENT_LIBRARY_IDENTITY_MATCH' and 'CURRENT_EXECUTABLE_MINER' in receipts)
                or link.get('identity_status') in ('R11_MODEL_RECIPE_REFERENCE_SAMPLE_MATCH','REVIEWED_EXACT_HISTORICAL_LIVE_DEFINITION'))
                and link.get('historical_occurrence_sha256')==sha(_v55_r4_occurrence_rows(history))):
            identity_only={'live_definition_sha256':link['expected_live_definition_sha256']}
        valid[origin]=(proof or {},subset,holds,identity_only)
        reports.append({'family':origin[0],'system_id':origin[1],'market':origin[2],
                        'historical_occurrence_sha256':sha(_v55_r4_occurrence_rows(history)),
                        'statistical_screen':screen,'proof_holds':sorted(holds),
                        'historical_proof_ready':not holds,'reviewed_sample_games':len(subset),
                        'r6_identity_linked':bool(identity_only), 'r6_identity_only_not_approval':bool(identity_only and not proof),
                        'r7_reference_grade_verified':None if r7_verified is None else origin in r7_verified})
    full_history_fingerprints={o:sha(_v55_r4_occurrence_rows(h)) for o,h in histories.items()}
    reviewed_history_fingerprints={o:sha(_v55_r4_occurrence_rows(v[1])) for o,v in valid.items() if v[1]}
    decisions=[];cache={};hold_counts=Counter();reference_cache={};reference_counts=Counter()
    for key,items in sorted(combos.items(),key=lambda x:str(x[0])):
        q=qmap[key]
        for components in sorted(items):
            holds=set();samples=[];component_proofs=[];deps=set();captures=[]
            if truncated:holds.add('HISTORICAL_COMBINATION_ENUMERATION_INCOMPLETE')
            for origin in components:
                if origin not in valid:holds.add('NO_SAVED_DIRECTION_HISTORY');continue
                proof,sample,ph,identity_only=valid[origin];holds.update(ph);component_proofs.append(proof);samples.append(sample)
                e=events[key].get(origin)
                if (key,origin) in conflicts:holds.add('CONFLICTING_LIVE_COMPONENT_DEFINITION')
                eh=_v55_r4_event_hold(e,origin,q,proof or identity_only,at)
                if eh:holds.add(eh)
                if not e and reference_captures.get((key,origin)):
                    holds.add('R14_ORIGINAL_MODEL_CAPTURE_PRESENT_RECIPE_NOT_LINKED')
                if e:
                    captures.append(s(e.get('signal_capture_ref') or e.get('source_capture_ref')))
                    groups=_v55_r4_dependency_groups(origin,proof,e,miner_rules)
                    if len(components)>1 and (not groups or groups&deps):holds.add('DEPENDENT_OR_UNATTESTED_COMBINATION_SOURCES')
                    deps.update(groups)
            if len(components)>1 and _v55_r24_directional_dependency([histories[o] for o in components if o in histories]):
                holds.add('R24_IDENTICAL_DIRECTIONAL_GAME_MEMBERSHIP')
            full_fingerprints=[full_history_fingerprints[o] for o in components if o in full_history_fingerprints]
            if len(full_fingerprints)!=len(set(full_fingerprints)):
                holds.add('IDENTICAL_HISTORICAL_COMPONENT_SAMPLES')
            reviewed_fingerprints=[reviewed_history_fingerprints[o] for o in components if o in reviewed_history_fingerprints]
            if len(reviewed_fingerprints)!=len(set(reviewed_fingerprints)):
                holds.add('IDENTICAL_REVIEWED_COMPONENT_SAMPLES')
            proof=component_proofs[0] if len(components)==1 and component_proofs else {}
            sample=samples[0] if len(samples)==1 else {}
            if len(components)>1 and not holds:
                if len({o[0] for o in components})!=len(components):holds.add('DUPLICATE_BRAIN_IN_COMBINATION')
                ck='COMBO|'+sha(components);proof=proofs.get(ck) or {}
                if tuple(sorted(tuple(x) for x in proof.get('components',[])))!=components:holds.add('MISSING_COMBINATION_VALIDATION_PROOF')
                if not holds:
                    joint=_v55_r4_intersection(samples)
                    sample,ch=_v55_r4_proof_validity(proof,joint,q['market'],receipts,combo=True);holds.update(ch)
            metrics=None;screen=None;sample_id=None
            if not holds and q['market']=='h2h':
                for pp in [*component_proofs,proof]:
                    ph=_v55_r11_verify_ml_proof_prices(pp,r9_prices)
                    if ph:holds.add(ph)
            if not holds:
                # Price scope is evaluated for the *joint* sample, not averaged
                # or multiplied across overlapping historical systems.
                ck=(components,q['side'],q['line'],q['odds'])
                if ck not in cache:
                    priced,ph=_v55_r4_price_sample(sample,proof,q)
                    if ph:cache[ck]=(None,None,None,ph)
                    else:
                        _,sc=_v55_r4_history_screen(priced,odds=q['odds'] if q['market']=='h2h' else None)
                        met=_v55_r4_current_ev(priced,q['odds']);sample_id=sha(_v55_r4_occurrence_rows(priced))
                        cache[ck]=(sc,met,sample_id,None)
                screen,metrics,sample_id,ph=cache[ck]
                if ph:holds.add(ph)
                if screen and not screen['pass']:holds.add(screen['reason'])
                if metrics is None or metrics['repriced_roi']<V55_R4_MIN_EV:holds.add('CURRENT_EXPECTED_EV_BELOW_THRESHOLD')
                if metrics is None or metrics['repriced_lower_roi']<=0:holds.add('CURRENT_EXPECTED_EV_LOWER_BOUND_NOT_POSITIVE')
            rk=(components,q['side'],q['line'],q['odds'],q['book'] if r9_prices is not None and q['market']=='h2h' else None)
            if rk not in reference_cache:
                numerical_history=histories if r7_verified is None else r7_verified
                raw_samples=[numerical_history[o] for o in components if o in numerical_history]
                reference_cache[rk]=((_v55_r9_ml_reference_diagnostic(_v55_r4_intersection(raw_samples),q,r9_prices)
                    if q['market']=='h2h' and r9_prices is not None else _v55_r6_reference_diagnostic(_v55_r4_intersection(raw_samples),q))
                    if len(raw_samples)==len(components) else {'status':'HOLD_MISSING_COMPONENT_HISTORY','research_only':True,'bet_authority':0})
            diagnostic=reference_cache[rk];reference_counts[diagnostic['status']]+=1
            ready=not holds
            rid=sha((V55_R4_POLICY,components,sample_id,sha(proof))) if ready else None
            record={'game_id':q['game_id'],'market':q['market'],'side':q['side'],'book':q['book'],'line':q['line'],'odds':q['odds'],
                'quote_observed_at_utc':q['quote'].isoformat(),'kickoff_utc':q['kickoff'].isoformat(),
                'components':components,'historical_qualification_id':rid,'historical_sample_sha256':sample_id,
                'historical_price_screen':screen,'expected_current_return':metrics,'r6_reference_diagnostic':diagnostic,
                'dependency_groups':sorted(deps),'capture_refs':sorted(set(captures)),
                'r14_unqualified_original_model_capture_refs':sorted(set().union(*(reference_captures.get((key,o),set()) for o in components)) - set(captures)),
                'eligible':ready,'status':'QUALIFIED_CURRENT_EDGE' if ready else 'HOLD','holds':sorted(holds),'bet_authority':0}
            decisions.append(record);hold_counts.update(holds)
    return decisions,{'status':'R4_DIRECT_QUALIFICATION_EVALUATED','historical_systems':len(reports),
        'historical_proof_ready':sum(r['historical_proof_ready'] for r in reports),
        'statistical_screen_passes':sum(r['statistical_screen']['pass'] for r in reports),
        'candidate_rows':len(decisions),'qualified_current_edges':sum(r['eligible'] for r in decisions),
        'hold_counts':dict(hold_counts),'systems':reports,'bet_authority':0,
        'r6_reference_screen_counts':dict(reference_counts),'r6_identity_linked_systems':sum(r['r6_identity_linked'] for r in reports)}


def _v55_r4_reader_ready():
    """Do not publish new authority under the old OOS-only reader contract."""
    if os.getenv('NCAAF_V55_R5_BOARD_READER_DEPLOYED','OFF').upper()!='ON':return False
    try:
        from ncaaf_v55_board import _verify_audit, _verify_authorized_rows, V55_BOARD_READER_REVISION
        if V55_BOARD_READER_REVISION!='R10':return False
        test={'status':'COMPLETE_V55_INDEPENDENT_WEEKLY_SHADOW','production_v1_probabilities_used':False,
              'v55_bet_authority':1,'v55_authorized_bet_rows':1,'v55_authority_policy_id':V55_R4_POLICY,
              'v55_authority_policy_status':V55_R4_POLICY_STATUS,'v55_authority_probability_basis':V55_R4_PROBABILITY_BASIS}
        return _verify_audit(test) is True
    except Exception:return False


def _v55_r16_exact_history_combinations(histories, signals, quotes, *, at, limit=50000):
    """Single post-reconciliation history population. No proposals or stale captures vote."""
    from itertools import combinations, product
    current={(_v55_r4_quote_key(q),clock(q.get('kickoff_utc') or q.get('kickoff'))):q for q in quotes}
    groups=defaultdict(set); rejected=Counter(); cache={}; results=[]
    for e in signals:
        if not isinstance(e,dict):continue
        key=_v55_r4_quote_key(e); kick=clock(e.get('kickoff_utc')); q=current.get((key,kick))
        o=(family(e.get('source_family')),s(e.get('system_id')),key[1])
        if o not in histories:rejected['NO_SAVED_DIRECTION_HISTORY']+=1;continue
        if not q or not kick or not clock(e.get('signal_observed_at_utc')):
            rejected['NO_EXACT_CURRENT_CAPTURE']+=1;continue
        norm=quote_normal(q,at)
        definition=s(e.get('frozen_definition_sha256'))
        if norm is None or _v55_r4_event_hold(e,o,norm,{'live_definition_sha256':definition},at):
            rejected['CAPTURE_CONTRACT_NOT_MET']+=1;continue
        groups[key,kick].add(o)
    for (key,kick),origins in sorted(groups.items(),key=lambda x:str(x[0])):
        fg=defaultdict(list)
        for o in sorted(origins):fg[o[0]].append(o)
        for n in range(1,len(fg)+1):
            for combo in (c for fs in combinations(sorted(fg),n) for c in product(*(fg[f] for f in fs))):
                if len(results)>=limit:return results,True,dict(rejected)
                if combo not in cache:
                    h=_v55_r4_intersection([histories[o] for o in combo]); years,screen=_v55_r4_history_screen(h)
                    cache[combo]={'by_season':years,'screen':screen}
                results.append({'game_id':key[0],'market':key[1],'side':key[2],'book':key[3],'line':key[4],'odds':key[5],
                    'quote_observed_at_utc':key[6].isoformat(),'kickoff_utc':kick.isoformat(),'components':combo,
                    'historical_direction_screen':cache[combo],'independence_certified':False,'research_only':True,'bet_authority':0})
    return results,False,dict(rejected)


def _v55_r16_handoff_report(reference, candidates):
    """Trace the same current capture population through R4 decisions; no legacy grade gate."""
    index={(_v55_r4_quote_key(c),clock(c.get('kickoff_utc')),tuple(c['components'][0])):c for c in candidates if len(c.get('components',[]))==1}
    counts={f:Counter() for f in sorted(BRAINS)};rows=[]
    for p in reference.get('picks',[]):
        o=(p['source_family'],p['system_id'],p['market']); c=index.get((_v55_r4_quote_key(p),clock(p.get('kickoff_utc')),o))
        a=counts[o[0]];a['traced_picks']+=1
        if p.get('historical_reference_games',0)>0:a['graded_picks']+=1
        if p.get('model_recipe_linked'):a['recipe_linked_picks']+=1
        status=c['status'] if c else 'HOLD_NO_EXACT_R4_CANDIDATE';a[status]+=1
        rows.append({**p,'authority_status':status,'qualification_holds':c.get('holds',[]) if c else ['NO_EXACT_R4_CANDIDATE'],
            'historical_qualification_id':c.get('historical_qualification_id') if c else None,'bet_authority':0})
    return {'status':'R16_UNIFIED_REFERENCE_TO_QUALIFICATION','by_family':{f:dict(a) for f,a in counts.items()},'picks':rows,
        'reference_grading_is_not_authority':True,'bet_authority':0}


# R26 source recovery is a separate, immutable research lane. It never changes
# the R2/R7 pinned population, the R25 reviewed proof compiler or live authority.
_V55_R26_ORIGINAL_RESEARCH_ROOT='research/ncaaf/v2/miner_exact_path_shadow/runs/20261114T145033482785Z/'
_V55_R26_ORIGINAL_RESEARCH_SHA={
 'new_full_history_paths_v5.csv':'5edd205f969a4a0fc76a47ae7410384587bb02ba6dbc296e74a00a639930848b',
 'season_forward_windows_v5.csv':'db29ae0f16a7928029db948d96ea382ed926ef95ed97f829e4e1bca9560a2845',
 'season_forward_frozen_rules_v5.csv':'435e4c145e834417aba103337a707cfc8650381c120ec17db2e38b5fbfa27e9b',
 'retrospective_game_decision_ledger_v5.csv':'6c1c4a467072ec550d8418001922382feb871e69f059b406155adc3f4b60b7e5',
 'v65_system_universe_leaderboard.csv':'c921c007c29267d5923a346d1eb38082b6a6eb11749dc392e32ff08f0acab31a',
 'source_dependency_components_v4.csv':'9155b172aadf13f16c66d5e38d35f5f93d76334e0a6a0a6380630c4ef20bac68',
 'source_dependency_game_states_v4.csv':'b170819aadaa6f26a53dbd9a644cd97d35fe89e35d50f7b51d2272912d3ebde8',
}



# R26B: persistent, content-addressed source catalog. Source identity is
# separate from statistical qualification. Aliases are accepted only if the
# bytes match the previously recorded full digest.
_V55_R26B_2022_SHA='1351ba3408142e36538cdd9723bff479a7b7b7641b9653723be86cab3b633599'
_V55_R26B_2022_PATHS=(
    'research/ncaaf/cfbd_api_recovery/2022/lines_20261029T155310Z_1351ba3408142e36.json',
    'research/ncaaf/cfbd_api_recovery/2022/lines_20261029T155408Z_1351ba3408142e36.json',
)
_V55_R26B_PREVIOUS_RECOVERY_SHA='ede211851c14ab303436cd9b63df7ea992c06ab935b50653b7fd1c0e0e7dc155'


_V55_R26C_BASELINE_SHA='e4ded4f7e49d055c385b8c4820d00424df1f3ea47da2be8fc7e31e97731d1f21'
_V55_R26D_BASELINE_SHA='a44188fb8eedf2017853a2cd4b9abb68998708dd4cb431bb47953a5cbc362429'
_V55_R26E_BASELINE_SHA='e01f01e512d856eb2420c795e1c689d95a8304f60ea38c4b3b136e20ef5aa930'
_V55_R26F_BASELINE_SHA='e0aeb473295d912716025ed2976c853d25fd0a0c1ff6a47840e33541e0681292'
_V55_R26F_CORRECTED_PRIORS_SHA='218ade5a0c4e23db0f4c21007d761e1fc33ba4570337b37882ece3d50a411a68'
_V55_R26F_ADVANCED_PINS={'2023': 'ba8fbf2ef752be26d8fa7b84b761f5b2f4499df4d4b41be98b5cb47421310881', '2025': 'd5881097d7e96ed0001395daa560051e0b02b14f0012573e1ec35cf31a9a6e0c'}


def _v55_r26b_source_catalog(bucket, source_pins):
    # Preserve exact existing source receipts, never replace their hashes.
    entries={}
    for name,rec in sorted(source_pins.items()):
        if isinstance(rec,dict) and s(rec.get('uri')).startswith('gs://') and len(s(rec.get('sha256')))==64:
            entries['original:'+name]={'uris':[rec['uri']],'sha256':rec['sha256'],'kind':'PINNED_ORIGINAL_SOURCE'}
    for name,sha in sorted(_V55_R26_ORIGINAL_RESEARCH_SHA.items()):
        entries['miner:'+name]={'uris':['gs://'+bucket+'/'+_V55_R26_ORIGINAL_RESEARCH_ROOT+name],'sha256':sha,'kind':'PINNED_MINER_RESEARCH'}
    entries['cfbd:2022:/lines']={'uris':['gs://'+bucket+'/'+p for p in _V55_R26B_2022_PATHS],
        'sha256':_V55_R26B_2022_SHA,'kind':'CFBD_ORIGINAL_API_RECOVERY','season':2022,'endpoint':'/lines',
        'expected_games':1463,'expected_quoted_games':1459,'expected_provider_rows':4310,
        'recovered_on':'2026-10-29','price_timing':'ARCHIVE_QUOTE_NOT_VERIFIED_CLOSING'}
    sha=_V55_R26B_PREVIOUS_RECOVERY_SHA
    entries['r26a:historical_reference_research']={'uris':['gs://'+bucket+'/'+V55_R7_ROOT+'r26_historical_reference_recovery/'+sha+'.json.gz'],
        'sha256':sha,'kind':'PERSISTED_RESEARCH_ONLY','seasons':[2013,2025]}
    sha=_V55_R26C_BASELINE_SHA
    entries['r26b:historical_reference_research']={'uris':['gs://'+bucket+'/'+V55_R7_ROOT+'r26_historical_reference_recovery/'+sha+'.json.gz'],'sha256':sha,'kind':'PERSISTED_RESEARCH_ONLY','seasons':[2013,2025]}
    sha=_V55_R26D_BASELINE_SHA
    entries['r26c:historical_reference_research']={'uris':['gs://'+bucket+'/'+V55_R7_ROOT+'r26_historical_reference_recovery/'+sha+'.json.gz'],'sha256':sha,'kind':'PERSISTED_RESEARCH_ONLY','seasons':[2013,2025]}
    sha=_V55_R26E_BASELINE_SHA
    entries['r26d:historical_reference_research']={'uris':['gs://'+bucket+'/'+V55_R7_ROOT+'r26_historical_reference_recovery/'+sha+'.json.gz'],'sha256':sha,'kind':'PERSISTED_RESEARCH_ONLY','seasons':[2013,2025]}
    sha=_V55_R26F_BASELINE_SHA
    entries['r26e:historical_reference_research']={'uris':['gs://'+bucket+'/'+V55_R7_ROOT+'r26_historical_reference_recovery/'+sha+'.json.gz'],'sha256':sha,'kind':'PERSISTED_RESEARCH_ONLY','seasons':[2013,2025]}
    sha=_V55_R26F_CORRECTED_PRIORS_SHA
    entries['r26e:corrected_priors']={'uris':['gs://'+bucket+'/'+V55_R7_ROOT+'r26e_corrected_priors/'+sha+'.json.gz'],'sha256':sha,'kind':'CORRECTED_PRIORS_RESEARCH_ONLY','seasons':[2013,2025]}
    for year,sha in sorted(_V55_R26F_ADVANCED_PINS.items()):
        entries['cfbd:'+year+':/stats/game/advanced:excludeGarbageTime=true']={'uris':['gs://'+bucket+'/'+V55_R7_ROOT+'r26e_advanced_source/'+year+'/'+sha+'.json'],'sha256':sha,'kind':'CFBD_EXACT_REQUEST_RECOVERY','season':int(year),'endpoint':'/stats/game/advanced'}
    entries['r26h:original_git_source_archive']={'uris':['gs://'+bucket+'/'+V55_R7_ROOT+'original_source_recovery/'+_V55_R26H_SOURCE_SHA+'.zip'],'sha256':_V55_R26H_SOURCE_SHA,'kind':'RECOVERED_GIT_SOURCE_ARCHIVE_NOT_EXECUTION_ATTESTATION'}
    return {'schema':'NCAAF_V55_HISTORICAL_SOURCE_CATALOG_V1','entries':entries,'historical_scope':[2013,2025],
        'warehouse_sources':{
            'api_archive':{'table':'sharplogger.sharp_data.ncaaf_cfbd_api_archive','role':'ORIGINAL_CFBD_PAYLOADS','mutable':True},
            'raw_build':{'table':'sharplogger.sharp_data.ncaaf_cfbd_archive_research_build_20261019_232359','role':'RAW_GAME_METRICS_RECONSTRUCTION','mutable':True},
            'training_archive':{'table':'sharplogger.sharp_data.ncaaf_cfbd_archive_research_v1','role':'FROZEN_MODEL_INPUT_COMPARISON','mutable':True},
            'provider_quotes':{'table':'sharplogger.sharp_data.ncaaf_archive_market_provider_quotes_v1','role':'ARCHIVED_REFERENCE_NOT_EXECUTABLE_PRICE','mutable':True}},
        'catalog_is_not_qualification':True,'bet_authority':0}


def _v55_r26b_catalog_receipt(gcs,bucket,catalog,*,publish=False):
    raw=json.dumps(catalog,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    sha=hashlib.sha256(raw).hexdigest();path=V55_R7_ROOT+'historical_source_catalog/'+sha+'.json'
    if publish:receipt=_v55_r7_write_immutable(gcs,bucket,path,raw,'application/json')
    else:
        if gcs.bucket(bucket).blob(path).download_as_bytes()!=raw:raise ValueError('R26B_CATALOG_CONTENT_MISMATCH')
        receipt={'uri':'gs://'+bucket+'/'+path,'sha256':sha}
    return {'status':'PASS_R26B_SOURCE_CATALOG','receipt':receipt,'entries':len(catalog['entries']),
        'catalog_bytes_verified':True,'source_payloads_require_separate_validation':True,'bet_authority':0}


def _v55_r26b_read_catalog_entry(gcs,entry):
    issues={}
    for uri in entry['uris']:
        try:
            bucket,path=uri[5:].split('/',1)
            raw=gcs.bucket(bucket).blob(path).download_as_bytes()
            if hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('R26B_ORIGINAL_SOURCE_HASH_MISMATCH')
            return raw,{'uri':uri,'sha256':entry['sha256'],'alias_issues':issues}
        except Exception as exc:issues[uri]=type(exc).__name__+':'+str(exc)[:160]
    raise ValueError('R26B_NO_VERIFIED_SOURCE_ALIAS:'+json.dumps(issues,sort_keys=True))


def _v55_r26_reconcile_saved_reference_history(histories,verified,source,library=()):
    """Corroborate original side/line/grade, never change a saved predicate or
    regrade it at a different market line. Applies to all seven brain families."""
    from ncaaf_v55_research import grade
    indexed=defaultdict(set)
    for r in source['provider_ledger']:
        if not r['stage1_identity_and_final_match']:continue
        m='spreads' if r['field'].startswith('spread') else 'totals'
        k=(r['season'],r['game_id'],m)
        indexed[k].update(v for _,v in r['provider_values'])
    expected={(r['rule_id'],r['market']):('OVER' if r['direction']=='PLAY_ON' else 'UNDER') if r['market']=='totals' else ('HOME' if r['direction']=='PLAY_ON' else 'AWAY') for r in library}
    recovered={};reports=[]
    for origin,h in sorted(histories.items()):
        matched={};by_year=defaultdict(Counter)
        for k,v in h.items():
            side,line,result=v;y,gid=k;by_year[str(y)]['original_occurrences']+=1
            if verified.get(origin,{}).get(k)!=v:continue
            if origin[0]=='SYSTEM_MINER' and (origin[1],origin[2]) in expected and side!=expected[origin[1],origin[2]]:
                by_year[str(y)]['held_saved_side_differs_from_current_home_predicate']+=1;continue
            if origin[2] not in ('spreads','totals') or k not in source['stage1_matches']:continue
            if line is None:continue
            home_line=-line if origin[2]=='spreads' and side=='AWAY' else line
            if home_line not in indexed.get((y,gid,origin[2]),set()):continue
            game=source['games'][k]
            if grade(origin[2],side,line,game['home_score'],game['away_score'])!=result:continue
            matched[k]=v;by_year[str(y)]['content_matched_reference']+=1
        recovered[origin]=matched
        reports.append({'family':origin[0],'system_id':origin[1],'market':origin[2],'original_occurrences':len(h),
            'content_matched_occurrences':len(matched),'original_history_preserved':True,
            'by_season':{y:dict(c) for y,c in by_year.items()},'pregame_timestamp_verified':False,'bet_authority':0})
    return recovered,reports


def _v55_r26_research_candidate_samples(histories,verified,replay,recovered,candidates):
    """Use the whole selected cohort and existing R25 exact/pooled arithmetic.
    A reconstructed Miner lane is NOT an independent test, nor an authority
    sample. No outcome-driven selection between the original and replay lanes.
    """
    reports=[];cache={}
    for candidate in candidates:
        m=candidate['market']
        if m not in ('spreads','totals'):continue
        origins=tuple(tuple(x) for x in candidate['components'])
        # Always preserve the saved lane. Use the replay lane only as a separate
        # scenario where all components are from that fixed-rule replay.
        modes=[('ORIGINAL_SAVED_EXACT_REFERENCE',histories,recovered)]
        if origins and all(o in replay and replay[o] for o in origins):modes.append(('R26_FROZEN_RULE_RETROSPECTIVE',replay,replay))
        for mode,base,checked in modes:
            key=(origins,m,candidate['side'],candidate['line'],candidate['odds'],mode)
            if key not in cache:
                if not all(o in base and o in checked for o in origins):continue
                # For combination samples, identical game, side, line and grade
                # are required by the established R4 intersection function.
                full=_v55_r4_intersection([base[o] for o in origins]);valid=_v55_r4_intersection([checked[o] for o in origins])
                if not full or not valid:continue
                q={k:candidate[k] for k in ('market','side','line','odds')}
                exact={k:v for k,v in full.items() if v[:2]==(q['side'],q['line'])}
                _,sc=_v55_r4_history_screen(exact);met=None;sample={};reason=None
                if exact and any(valid.get(k)!=v for k,v in exact.items()):reason='R26_INCOMPLETE_EXACT_COHORT'
                elif exact and sc.get('decisive_n',0)>=V55_HISTORY_MIN_DECISIONS and sc.get('participating_seasons',0)>=V55_HISTORY_MIN_SEASONS:sample=exact
                else:sample,reason=_v55_r25_pooled_price_sample(full,valid,q)
                if sample:
                    _,sc=_v55_r4_history_screen(sample);met=_v55_r4_current_ev(sample,q['odds'])
                passed=bool(sample and sc['pass'] and met and met['repriced_roi']>=V55_R4_MIN_EV and met['repriced_lower_roi']>0)
                cache[key]={'status':'PASS_R26_NUMERICAL_REFERENCE_RESEARCH' if passed else 'HOLD_R26_NUMERICAL_REFERENCE_RESEARCH',
                    'mode':mode,'sample_games':len(sample),'full_reference_games':len(full),'content_matched_reference_games':len(valid),
                    'pre2022_sample_games':sum(y<2022 for y,_ in sample),'sample_sha256':sha(_v55_r4_occurrence_rows(sample)) if sample else None,
                    'screen':sc,'hypothetical_current_price_return':met,'hold_reason':reason,'combination_independence_certified':False,
                    'historical_roi_certified':False,'research_only':True,'bet_authority':0}
            if key in cache:
                reports.append({**{k:candidate[k] for k in ('game_id','market','side','line','odds','book','quote_observed_at_utc','components')},**cache[key]})
    return reports


def _v55_r26d_research_scope(recipe_audit,library_digest,history_digest):
    scope={'pinned_history_sha256':history_digest,'miner_library_sha256':library_digest,'model_manifest_sha256':recipe_audit.get('manifest_sha256')}
    if any(len(s(x))!=64 for x in scope.values()):raise ValueError('R26D_INVALID_RESEARCH_SCOPE')
    return scope


def _v55_r26d_read_research_doc(gcs,bucket,scope,checksum):
    import gzip
    if not isinstance(checksum,str) or len(checksum)!=64 or any(c not in '0123456789abcdef' for c in checksum):raise ValueError('R26D_INVALID_RESEARCH_PIN')
    uri='gs://'+bucket+'/'+V55_R7_ROOT+'r26_historical_reference_recovery/'+checksum+'.json.gz'
    raw,receipt=_v55_r26b_read_catalog_entry(gcs,{'uris':[uri],'sha256':checksum})
    d=json.loads(gzip.decompress(raw))
    if (d.get('schema')!='NCAAF_V55_R26_HISTORICAL_REFERENCE_RESEARCH_V1' or d.get('historical_scope')!=[2013,2025] or any(d.get(k)!=v for k,v in scope.items()) or d.get('research_only') is not True or d.get('uses_2026_outcomes') is not False or d.get('bet_authority')!=0 or d.get('production_proofs_created')!=0):raise ValueError('R26D_RESEARCH_SCOPE_OR_IDENTITY_MISMATCH')
    return d,receipt


def _v55_r26d_pointer_blob(gcs,bucket,scope):
    return gcs.bucket(bucket).blob(V55_R7_ROOT+'historical_source_catalog/current_research/'+sha(scope)+'.json')


def _v55_r26d_pointer_read(gcs,bucket,scope):
    blob=_v55_r26d_pointer_blob(gcs,bucket,scope)
    try:
        blob.reload();generation=int(blob.generation)
        raw=blob.download_as_bytes(if_generation_match=generation)
    except Exception as exc:
        if type(exc).__name__=='NotFound':return None,0
        raise
    ptr=json.loads(raw)
    if ptr.get('schema')!='R26D_CURRENT_VERIFIED_RESEARCH_V1' or ptr.get('scope')!=scope or ptr.get('research_only') is not True or ptr.get('bet_authority')!=0:raise ValueError('R26D_INVALID_CURRENT_POINTER')
    return ptr,generation


def _v55_r26d_latest_research(gcs,bucket,scope,expected=None):
    if expected:return (*_v55_r26d_read_research_doc(gcs,bucket,scope,expected),'EXPLICIT_PIN')
    ptr,_=_v55_r26d_pointer_read(gcs,bucket,scope)
    checksum=ptr['receipt']['sha256'] if ptr else _V55_R26F_BASELINE_SHA
    d,receipt=_v55_r26d_read_research_doc(gcs,bucket,scope,checksum)
    if ptr and ptr['receipt']!=receipt: # compare exact uri and digest; alias diagnostics are not identity
        if any(ptr['receipt'].get(k)!=receipt.get(k) for k in ('uri','sha256')):raise ValueError('R26D_POINTER_RECEIPT_MISMATCH')
    return d,receipt,'CURRENT_VALIDATED_POINTER' if ptr else 'PINNED_R26E_BASELINE'


def _v55_r26e_regression(old,new):
    """Exact preserved occurrence checks and baseline feature counts. No silent promotion."""
    issues=[]; differences={}; oldc=old['audit']['chronology'];newc=new['audit']['chronology']
    for key in ('target_side_count','raw_side_rows','exact_stage1_games','requested_features'):
        if newc.get(key,0)<oldc.get(key,0):issues.append('COVERAGE_REGRESSION:'+key)
    for field,entry in oldc.get('fields',{}).items():
        a=entry['counts'];b=newc.get('fields',{}).get(field,{}).get('counts',{})
        delta={k:b.get(k,0)-a.get(k,0) for k in set(a)|set(b)}
        if any(delta.values()):differences[field]=delta
        if delta.get('matched_finite',0)<0:issues.append('MATCHED_CELL_COUNT_REGRESSION:'+field)
    for k,v in oldc.get('r26e_matched_cell_fingerprints',{}).items():
        nv=newc.get('r26e_matched_cell_fingerprints',{}).get(k)
        if not nv or nv!=v:issues.append('CELL_FINGERPRINT_CHANGED_REVIEW_REQUIRED:'+k)
    occurrence={}
    for lane in ('replay_records','saved_exact_reference_matches','r26d_original_replay_exact_matches','r26e_original_away_anchor_matches'):
        a=_v55_r26d_decode_occurrences(old.get(lane,{}));b=_v55_r26d_decode_occurrences(new.get(lane,{}));removed=changed=added=0
        for o,h in a.items():
            nh=b.get(o,{})
            removed+=sum(k not in nh for k in h);changed+=sum(k in nh and nh[k]!=v for k,v in h.items())
        for o,h in b.items():added+=sum(k not in a.get(o,{}) for k in h)
        occurrence[lane]={'removed':removed,'changed':changed,'added':added}
        if removed or changed:issues.append('OCCURRENCE_REGRESSION:'+lane)
    # provider ledger exact key/value identities; additions allowed, replacement requires review.
    def refs(d):return {(r['season'],r['game_id'],r['field']):sha(r) for r in d.get('reference_rows',[])}
    a,b=refs(old),refs(new);ref_missing=sum(k not in b for k in a);ref_changed=sum(k in b and b[k]!=v for k,v in a.items())
    if ref_missing or ref_changed:issues.append('REFERENCE_LEDGER_REGRESSION')
    if any(new.get('original_research_receipts',{}).get(k)!=v for k,v in old.get('original_research_receipts',{}).items()):issues.append('ORIGINAL_RECEIPT_CHANGE')
    return {'status':'PASS_R26E_NO_HISTORICAL_REGRESSION' if not issues else 'HOLD_R26E_HISTORICAL_REGRESSION',
            'issues':issues,'feature_count_changes':differences,'occurrences':occurrence,'reference_removed':ref_missing,'reference_changed':ref_changed,
            'exact_cell_comparison_available':bool(oldc.get('r26e_matched_cell_fingerprints')),'research_only':True,'bet_authority':0}


def _v55_r26d_publish_current(gcs,bucket,scope,receipt,*,started_at):
    """Publish only an integrity-checked research receipt; never an authority index."""
    doc,checked=_v55_r26d_read_research_doc(gcs,bucket,scope,receipt['sha256'])
    if any(receipt.get(k)!=checked.get(k) for k in ('uri','sha256')):raise ValueError('R26D_CURRENT_RECEIPT_MISMATCH')
    sel=doc.get('selection') or {}; src=doc.get('audit') or {}
    if ((src.get('recovered_2022_lines') or {}).get('status')!='PASS_R26B_ORIGINAL_2022_LINES' or sel.get('current_rules_exact_match',0)<343 or len(sel.get('recorded_windows',[]))!=27 or sum(sel.get('recorded_evaluations_by_market',{}).values())!=22129 or sel.get('frozen_rule_season_records')!=1220 or not doc.get('replay_records')):raise ValueError('R26D_CURRENT_RESEARCH_BASELINE_INCOMPLETE')
    for name,h in _V55_R26_ORIGINAL_RESEARCH_SHA.items():
        if (doc.get('original_research_receipts',{}).get(name) or {}).get('sha256')!=h:raise ValueError('R26D_CURRENT_RESEARCH_ORIGINAL_RECEIPT_MISSING:'+name)
    ptr,generation=_v55_r26d_pointer_read(gcs,bucket,scope)
    if ptr:
        old,_=_v55_r26d_read_research_doc(gcs,bucket,scope,ptr['receipt']['sha256'])
        if clock(ptr.get('started_at')) is None or clock(ptr['started_at'])>started_at:return {'status':'R26D_NEWER_RESEARCH_PRESERVED','receipt':ptr['receipt']}
        if ptr['receipt']['sha256']==receipt['sha256']:return {'status':'PASS_R26D_CURRENT_RESEARCH_ALREADY_REGISTERED','receipt':ptr['receipt']}
    baseline=old if ptr else _v55_r26d_read_research_doc(gcs,bucket,scope,_V55_R26F_BASELINE_SHA)[0]
    regression=_v55_r26e_regression(baseline,doc)
    if regression['issues']:return {'status':'HOLD_R26E_HISTORICAL_REGRESSION','regression':regression,'receipt_preserved':ptr['receipt'] if ptr else {'sha256':_V55_R26F_BASELINE_SHA},'bet_authority':0}
    body={'schema':'R26D_CURRENT_VERIFIED_RESEARCH_V1','scope':scope,'receipt':{k:receipt[k] for k in ('uri','sha256')},'started_at':started_at.isoformat(),'research_only':True,'bet_authority':0}
    raw=json.dumps(body,sort_keys=True,separators=(',',':')).encode()
    blob=_v55_r26d_pointer_blob(gcs,bucket,scope)
    blob.upload_from_string(raw,content_type='application/json',if_generation_match=generation)
    if blob.download_as_bytes()!=raw:raise ValueError('R26D_CURRENT_POINTER_READBACK_MISMATCH')
    return {'status':'PASS_R26D_CURRENT_RESEARCH_REGISTERED','receipt':body['receipt'],'prior_pointer_generation':generation,'regression':regression,'research_only':True,'bet_authority':0}


def _v55_r26d_decode_occurrences(records):
    result={}
    for origin,rows in records.items():
        o=tuple(origin.split('|'))
        if len(o)!=3 or o[0] not in BRAINS or not o[1] or o[2] not in ('spreads','totals','h2h'):raise ValueError('R26D_INVALID_ORIGIN')
        h={}
        for y,g,side,line,outcome in rows:
            if type(y) is not int or not 2013<=y<=2025 or not str(g).isdigit() or outcome not in ('WIN','LOSS','PUSH') or side not in (('OVER','UNDER') if o[2]=='totals' else ('HOME','AWAY')) or (o[2]=='h2h' and line is not None) or (o[2]!='h2h' and (not isinstance(line,(int,float)) or isinstance(line,bool) or not math.isfinite(line))) or (y,str(g)) in h:raise ValueError('R26D_INVALID_HISTORICAL_OCCURRENCE')
            h[y,str(g)]=(side,line,outcome)
        result[o]=h
    return result


def _v55_r26d_reference_union(histories,verified,recovered,bundle,original_refs,library):
    """Combine independent checks of the SAME recorded grade line, not grades
    from a different line. Preserve whole cohorts. Row-level partial checks
    are research-only; the R7 production full-system integrity map is untouched.
    """
    valid={};details=[];row_verified={};timed={};expected={(r['rule_id'],r['market']):('OVER' if r['direction']=='PLAY_ON' else 'UNDER') if r['market']=='totals' else ('HOME' if r['direction']=='PLAY_ON' else 'AWAY') for r in library}
    for o,h in sorted(histories.items()):
        if o[2] not in ('spreads','totals'):continue
        record=(bundle.get('records') or {}).get('|'.join(o),{}) if bundle else {}
        checks={};bad=False
        if record.get('historical_occurrence_sha256')==sha(_v55_r4_occurrence_rows(h)) and record.get('record_sha256')==sha({k:v for k,v in record.items() if k!='record_sha256'}) and record.get('uses_2026_outcomes') is False:
            for row in record.get('reference_row_checks') or []:
                if not isinstance(row,list) or len(row)!=7:bad=True;break
                y,g,side,line,outcome,kind,flags=row;k=(y,g)
                if k in checks or h.get(k)!=(side,line,outcome):bad=True;break
                checks[k]=(kind,set(flags))
        if bad:checks={}
        verified_rows={};out={};pre={};counts=Counter()
        for k,v in h.items():
            side,line,_=v
            if line is None or (o[0]=='SYSTEM_MINER' and expected.get((o[1],o[2]))!=side):continue
            if k not in checks and (verified or {}).get(o,{}).get(k)!=v:continue
            verified_rows[k]=v
            kind,flags=checks.get(k,('',set()));home_line=-line if o[2]=='spreads' and side=='AWAY' else line
            reasons=set()
            if (recovered or {}).get(o,{}).get(k)==v:reasons.add('EXACT_CFBD_ARCHIVE_CONTENT')
            if kind=='CANONICAL_PAIRED_OPEN_REFERENCE' and 'CANONICAL_PAIRED_OPEN_REFERENCE_MATCH' in flags:reasons.add('EXACT_CANONICAL_PAIRED_OPEN')
            if kind=='SAVED_VERIFIED_PREGAME_SNAPSHOT' and 'SAVED_PREKICK_REFERENCE_MATCH' in flags:reasons.add('EXACT_SAVED_PREKICK_REFERENCE');pre[k]=v
            if num((original_refs or {}).get((*k,o[2]))) is not None and abs(original_refs[*k,o[2]]-home_line)<=1e-9:reasons.add('EXACT_R23_PREKICK_REFERENCE');pre[k]=v
            if reasons:
                out[k]=v;counts.update(reasons)
        row_verified[o]=verified_rows;valid[o]=out;timed[o]=pre
        details.append({'family':o[0],'system_id':o[1],'market':o[2],'full_cohort_games':len(h),'grade_checked_rows':len(verified_rows),'reference_checked_rows':len(out),'pre_kick_reference_rows':len(pre),'source_counts':dict(counts),'sample_sha256':sha(_v55_r4_occurrence_rows(out))})
    return valid,row_verified,timed,{'status':'R26D_REFERENCE_COHORTS_UNION_RECONCILED','systems':details,'reference_checked_rows':sum(map(len,valid.values())),'reference_coverage_by_source':dict(sum((Counter(x['source_counts']) for x in details),Counter())),'whole_cohort_required':True,'research_only':True,'bet_authority':0}


def _v55_r26d_attach_candidate_evidence(candidates,research):
    def key(r):return (s(r.get('game_id')),r.get('market'),r.get('side'),r.get('line'),r.get('odds'),s(r.get('book')),s(r.get('quote_observed_at_utc')),tuple(tuple(o) for o in r.get('components',[])))
    index=defaultdict(list)
    for r in research.get('candidate_reference_research',[]):index[key(r)].append({k:r.get(k) for k in ('mode','status','sample_sha256','sample_games','screen','hypothetical_current_price_return','hold_reason','r26e_sample_dependency')})
    n=0
    for c in candidates:
        if key(c) in index:
            c['r26d_reference_evidence']={'evaluations':index[key(c)],'research_receipt':research.get('receipt'),'authority_unchanged':True,'research_only':True};n+=1
    return {'status':'R26D_RECOVERED_EVIDENCE_ATTACHED_TO_QUALIFICATION_CANDIDATES','linked_candidates':n,'production_proofs_created':0,'bet_authority':0}


def _v55_r26e_recover_advanced(gcs,bucket,bq,*,reader=None):
    """Resolve exact 2023/25 request populations; explicit API opt-in, immutable cache.
    Newly retrieved historical values are not original-vintage evidence.
    """
    import ncaaf_v55_research as research
    endpoint='/stats/game/advanced'; rows=[]; report={}
    for year in (2023,2025):
        calls=0
        params={'year':year,'seasonType':'both','excludeGarbageTime':'true'}
        try:
            sql=("SELECT Season, Endpoint, Params_JSON, Payload_JSON, Source_Tag, Retrieved_At FROM `sharplogger.sharp_data.ncaaf_cfbd_api_archive` "
                 f"WHERE Season={year} AND Endpoint='/stats/game/advanced'")
            existing=[dict(r.items()) for r in bq.query(sql).result()]
            exact=[r for r in existing if research._v55_r26d_advanced_request(r)=='true']
            if exact:
                _,_,keys,check=research._v55_r26_api_game_records(exact)
                if keys and not check['holds']['CONFLICTING_ADVANCED_KEYS']:
                    report[str(year)]={'status':'EXACT_REQUEST_IN_WAREHOUSE','records':len(exact),'api_calls':0};continue
            prefix=V55_R7_ROOT+'r26e_advanced_source/'+str(year)+'/'
            candidates=sorted(b.name for b in gcs.list_blobs(bucket,prefix=prefix) if b.name.endswith('.json'))
            cached=None
            for name in candidates:
                raw=gcs.bucket(bucket).blob(name).download_as_bytes();checksum=name.rsplit('/',1)[-1][:-5]
                if hashlib.sha256(raw).hexdigest()!=checksum:continue
                doc=json.loads(raw)
                if doc.get('endpoint')==endpoint and doc.get('params')==params and doc.get('schema')=='R26E_CFBD_ADVANCED_RESPONSE_V1':cached=(doc,{'uri':'gs://'+bucket+'/'+name,'sha256':checksum});break
            # Also inspect existing complete-response bundles for the exact request before API use.
            if not cached:
                for blob in gcs.list_blobs(bucket,prefix=V55_CFBD_FULL_SOURCE_PREFIX+str(year)+'/'):
                    if not blob.name.endswith('.json'):continue
                    raw=blob.download_as_bytes();check=blob.name.rsplit('_',1)[-1][:-5]
                    if hashlib.sha256(raw).hexdigest()!=check:continue
                    bundle=json.loads(raw)
                    for item in bundle.get('responses',[]):
                        if item.get('endpoint')==endpoint and item.get('params')==params and item.get('status')=='SUCCESS' and sha(item.get('rows'))==item.get('payload_sha256'):
                            cached=({'schema':'R26E_CFBD_ADVANCED_RESPONSE_V1','endpoint':endpoint,'params':params,'retrieved_at':item['retrieved_at'],'rows':item['rows']},{'uri':'gs://'+bucket+'/'+blob.name,'sha256':check});break
                    if cached:break
            calls=0
            if not cached:
                token=os.getenv('CFBD_API_KEY','')
                if os.getenv('NCAAF_V55_R26E_FETCH_ADVANCED','0')!='1' or not token:
                    report[str(year)]={'status':'HOLD_EXACT_REQUEST_NOT_LOCATED_API_NOT_ENABLED','api_calls':0};continue
                calls=1;payload=(reader or _v55_qb_cfbd_read)(endpoint,params,token)
                doc={'schema':'R26E_CFBD_ADVANCED_RESPONSE_V1','endpoint':endpoint,'params':params,'retrieved_at':datetime.now(timezone.utc).isoformat(),'rows':payload}
                receipt=None
            else:doc,receipt=cached
            payload=doc.get('rows');retrieved=clock(doc.get('retrieved_at'))
            if not retrieved or not isinstance(payload,list) or not payload or not all(isinstance(r,dict) and r.get('season')==year and r.get('gameId') is not None and r.get('team') and r.get('opponent') for r in payload):raise ValueError('INVALID_ADVANCED_RESPONSE')
            batch=[{'Season':year,'Endpoint':endpoint,'Params_JSON':json.dumps(params,sort_keys=True),'Payload_JSON':json.dumps(r,sort_keys=True,allow_nan=False),'Source_Tag':'CFBD_R26E_EXACT_REQUEST_RECOVERY','Retrieved_At':retrieved.isoformat()} for r in payload]
            _,_,keys,check=research._v55_r26_api_game_records(batch)
            if len(keys)!=len(payload) or check['holds']['CONFLICTING_ADVANCED_KEYS']:raise ValueError('ADVANCED_RESPONSE_DUPLICATE_OR_INVALID_KEYS')
            if receipt is None:
                raw=json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False).encode();checksum=hashlib.sha256(raw).hexdigest()
                receipt=_v55_r7_write_immutable(gcs,bucket,prefix+checksum+'.json',raw,'application/json')
            rows.extend(batch);report[str(year)]={'status':'PASS_R26E_EXACT_ADVANCED_RESPONSE','records':len(batch),'receipt':receipt,'api_calls':calls,'retrieved_at':retrieved.isoformat(),'original_vintage_certified':False}
        except Exception as exc:report[str(year)]={'status':'HOLD_R26E_ADVANCED_SOURCE','error_type':type(exc).__name__,'error':str(exc)[:180],'api_calls':calls}
    return rows,report


def _v55_r26e_deduplicate_research(reports):
    # Exact sample identity is a dependency, not an additional independent vote.
    groups=defaultdict(list)
    for i,r in enumerate(reports):
        if r.get('sample_sha256'):
            key=(str(r.get('game_id')),r.get('market'),r.get('side'),r.get('line'),r['sample_sha256'])
            groups[key].append(i)
    for key,indices in groups.items():
        component_sets={tuple(sorted(tuple(o) for o in reports[i].get('components',[]))) for i in indices}
        for i in indices:
            reports[i]['r26e_sample_dependency']={'group_sha256':sha(key),'distinct_component_sets':len(component_sets),'same_sample_not_independent':len(component_sets)>1}
    passing=[r for r in reports if r.get('status')=='PASS_R26_NUMERICAL_REFERENCE_RESEARCH']
    return {'passing_evaluations':len(passing),'distinct_passing_samples':len({r['sample_sha256'] for r in passing if r.get('sample_sha256')}),'shared_sample_groups':sum(len({tuple(sorted(tuple(o) for o in reports[i].get('components',[]))) for i in v})>1 for v in groups.values()),'bet_authority':0}


def _v55_r26_historical_recovery(gcs,bucket,receipts,recipe_audit,library,evaluator,library_digest,history_digest,histories,verified,candidates,*,bq_client=None,r7_bundle=None,original_refs=None):
    import gzip
    import ncaaf_v55_research as research
    started_at=datetime.now(timezone.utc)
    if recipe_audit.get('status')!='R11_RECIPE_EXPORT_VERIFIED':raise ValueError('R26_VERIFIED_ORIGINAL_MODEL_RECIPE_REQUIRED')
    models=recipe_audit.get('models',{})
    if set(models)!={'FULL_CORE_margin','FULL_CORE_total','FULL_STAT_margin','FULL_STAT_total'} or not all(m.get('features') and len(s(m.get('recipe_sha256')))==64 for m in models.values()):raise ValueError('R26_ORIGINAL_MODEL_FEATURE_RECIPE_MISSING')
    manifest={'full_history_score_research':{'models':{name:{'recipe':{'features':m['features']}} for name,m in models.items()}}}
    canonical=tuple(_v55_r7_read_source(gcs,receipts,n) for n in V55_R7_CANONICAL)
    if bq_client is None:
        from google.cloud import bigquery
        bq_client=bigquery.Client(project='sharplogger')
    catalog=_v55_r26b_source_catalog(bucket,receipts)
    catalog_audit=_v55_r26b_catalog_receipt(gcs,bucket,catalog,publish=True)
    recovery_rows=[];recovery_audit={}
    try:
        entry=catalog['entries']['cfbd:2022:/lines']
        original,original_receipt=_v55_r26b_read_catalog_entry(gcs,entry)
        recovery_rows=research.v55_r26b_parse_recovered_lines(original,entry)
        recovery_audit={'status':'PASS_R26B_ORIGINAL_2022_LINES','receipt':original_receipt,'payload_rows':len(recovery_rows)}
    except Exception as exc:
        recovery_audit={'status':'HOLD_R26B_ORIGINAL_2022_LINES','error':type(exc).__name__+':'+str(exc)[:1000]}
    advanced_rows,advanced_audit=_v55_r26e_recover_advanced(gcs,bucket,bq_client)
    source=research.v55_r26_read_historical_sources(bq_client,manifest,canonical,recovered_api_rows=recovery_rows,recovered_advanced_rows=advanced_rows)
    source['audit']['r26e_advanced_recovery']=advanced_audit
    # Store corrected derived data separately, never overwrite frozen matrices.
    corrected=source.pop('r26e_corrected_priors')
    corrected_raw=gzip.compress(json.dumps(corrected,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    corrected_sha=hashlib.sha256(corrected_raw).hexdigest()
    corrected_receipt=_v55_r7_write_immutable(gcs,bucket,V55_R7_ROOT+'r26e_corrected_priors/'+corrected_sha+'.json.gz',corrected_raw,'application/gzip')
    source['audit']['r26e_corrected_prior_receipt']={'receipt':corrected_receipt,'rows':len(corrected['rows']),'rows_by_season':corrected['rows_by_season'],'feature_columns':corrected['feature_columns'],'advanced_seasons':corrected['advanced_seasons'],'production_inputs_modified':False,'research_only':True}
    catalog['entries']['r26e:corrected_priors']={'uris':[corrected_receipt['uri']],'sha256':corrected_receipt['sha256'],'kind':'CORRECTED_PRIORS_RESEARCH_ONLY','seasons':[2013,2025]}
    for year,entry in advanced_audit.items():
        pin=entry.get('receipt')
        if pin:catalog['entries']['cfbd:'+year+':/stats/game/advanced:excludeGarbageTime=true']={'uris':[pin['uri']],'sha256':pin['sha256'],'kind':'CFBD_EXACT_REQUEST_RECOVERY','season':int(year),'endpoint':'/stats/game/advanced'}
    catalog_audit=_v55_r26b_catalog_receipt(gcs,bucket,catalog,publish=True)
    del corrected,corrected_raw
    source['audit']['source_catalog']=catalog_audit
    source['audit']['recovered_2022_lines']=recovery_audit
    # The user's uploaded original research supplies content pins. Read back
    # the actual immutable archived files before claiming selection scope.
    files={};original_receipts={};issues={}
    for name,expected in _V55_R26_ORIGINAL_RESEARCH_SHA.items():
        try:
            raw,original_receipt=_v55_r26b_read_catalog_entry(gcs,catalog['entries']['miner:'+name])
            files[name]=raw;original_receipts[name]={'uri':original_receipt['uri'],'sha256':expected}
        except Exception as exc:issues[name]=type(exc).__name__+':'+str(exc)[:160]
    try:
        selection=research.v55_r26_original_selection_records(files,library)
    except Exception as exc:selection={'status':'HOLD_R26_SELECTION_RECORD_LINK','error':type(exc).__name__+':'+str(exc)[:160],'bet_authority':0}
    selection.update(original_receipts=original_receipts,source_issues=issues,discovery_universe_complete=False)
    # Read the actual original game-level decision records and dependency
    # artifacts. Counts alone are not proof of independence or freeze.
    for name in ('retrospective_game_decision_ledger_v5.csv','v65_system_universe_leaderboard.csv','source_dependency_components_v4.csv','source_dependency_game_states_v4.csv'):
        if name in files:
            rows=research._csv_bytes(files[name]);selection.setdefault('additional_records',{})[name]={'rows':len(rows),'columns':sorted(rows[0]) if rows else []}
    replay,replay_audit=research.v55_r26_replay_frozen_rules(source,library,evaluator)
    away_rows={}
    try:
        away_fires,away_audit=research.v55_r26e_away_anchor_replay(source,library,evaluator)
        selection['r26e_away_anchor_replay']=away_audit
    except Exception as exc:
        away_fires={};selection['r26e_away_anchor_replay']={'status':'HOLD_R26E_AWAY_ANCHOR_REPLAY','error':type(exc).__name__+':'+str(exc)[:200]}
    try:
        original_rows,direction_audit=research.v55_r26d_reconcile_original_decisions(files,library,selection,source,canonical,replay,away_fires=away_fires)
        away_rows=direction_audit.pop('r26e_away_anchor_verified_occurrences',{})
        selection['r26d_original_direction_reconciliation']=direction_audit
        selection['r26e_away_anchor_reconciled_games']=sum(map(len,away_rows.values()))
    except Exception as exc:
        original_rows={};selection['r26d_original_direction_reconciliation']={'status':'HOLD_R26D_ORIGINAL_DIRECTION_RECONCILIATION','error':type(exc).__name__+':'+str(exc)[:300]}
    del files
    _,checked_rows,_,_=_v55_r26d_reference_union(histories,verified,{},r7_bundle,original_refs,library)
    recovered,existing=_v55_r26_reconcile_saved_reference_history(histories,checked_rows,source,library)
    union,_,_,union_audit=_v55_r26d_reference_union(histories,verified,recovered,r7_bundle,original_refs,library)
    for r in replay_audit['rules']:
        origin=(r['family'],r['system_id'],r['market']);h=replay.get(origin,{})
        _,r['statistical_screen']=_v55_r4_history_screen(h)
        old=histories.get(origin,{})
        r['pinned_original_games']=len(old);r['pinned_pre2022_games']=sum(y<2022 for y,_ in old)
        r['additional_pre2022_games_not_in_pinned_history']=sum(y<2022 and (y,g) not in old for y,g in h)
        r['same_game_original_exact_grade_matches']=sum(old.get(k)==v for k,v in h.items())
        r['same_game_original_different_line_or_direction']=sum(k in old and old[k]!=v for k,v in h.items())
    candidate_research=_v55_r26_research_candidate_samples(histories,verified,replay,union,candidates)
    dedup=_v55_r26e_deduplicate_research(candidate_research)
    # Persist the actual reconstructed rows (not only aggregate diagnostics) in
    # a content-addressed GCS object. Do not change the pinned R2/R7 release.
    envelope={'schema':'NCAAF_V55_R26_HISTORICAL_REFERENCE_RESEARCH_V1','historical_scope':[2013,2025],
        'pinned_history_sha256':history_digest,'miner_library_sha256':library_digest,'model_manifest_sha256':recipe_audit['manifest_sha256'],
        'original_research_receipts':original_receipts,'reference_rows':source['provider_ledger'],
        'replay_records':{'|'.join(o):_v55_r4_occurrence_rows(h) for o,h in sorted(replay.items()) if h},
        'saved_exact_reference_matches':{'|'.join(o):_v55_r4_occurrence_rows(h) for o,h in sorted(recovered.items()) if h},
        'r26d_original_replay_exact_matches':{'|'.join(o):_v55_r4_occurrence_rows(h) for o,h in sorted(original_rows.items()) if h},
        'r26e_original_away_anchor_matches':away_rows,
        'r26d_reference_union_audit':union_audit,
        'audit':source['audit'],'selection':selection,'replay_audit':replay_audit,
        'research_only':True,'original_quote_timestamp_verified':False,'production_proofs_created':0,'uses_2026_outcomes':False,'bet_authority':0}
    data=json.dumps(envelope,sort_keys=True,separators=(',',':'),allow_nan=False).encode();raw=gzip.compress(data,mtime=0);checksum=hashlib.sha256(raw).hexdigest()
    receipt=_v55_r7_write_immutable(gcs,bucket,V55_R7_ROOT+'r26_historical_reference_recovery/'+checksum+'.json.gz',raw,'application/gzip')
    try:registered=_v55_r26d_publish_current(gcs,bucket,_v55_r26d_research_scope(recipe_audit,library_digest,history_digest),receipt,started_at=started_at)
    except Exception as exc:registered={'status':'HOLD_R26D_CURRENT_RESEARCH_REGISTRATION','error':type(exc).__name__+':'+str(exc)[:300],'bet_authority':0}
    return {'status':'R26_RESEARCH_EVIDENCE_PERSISTED','receipt':receipt,'source':source['audit'],'selection':selection,'replay':replay_audit,
        'r26d_current_registry':registered,'r26d_reference_union':union_audit,'r26e_sample_dependencies':dedup,
        'saved_exact_reference_matches':existing,'candidate_reference_research':candidate_research,
        'candidate_numerical_passes':sum(r['status']=='PASS_R26_NUMERICAL_REFERENCE_RESEARCH' for r in candidate_research),
        'pinned_history_modified':False,'production_proofs_created':0,'research_only':True,'bet_authority':0}


def _v55_r26c_read_persisted_research(gcs,bucket,source_pins,recipe_audit,library_digest,history_digest,histories,verified,candidates,*,expected=None,r7_bundle=None,original_refs=None,library=()):
    scope=_v55_r26d_research_scope(recipe_audit,library_digest,history_digest)
    doc,receipt,mode=_v55_r26d_latest_research(gcs,bucket,scope,expected)
    replay=_v55_r26d_decode_occurrences(doc['replay_records']);recovered=_v55_r26d_decode_occurrences(doc['saved_exact_reference_matches'])
    recovered={o:{k:v for k,v in h.items() if histories.get(o,{}).get(k)==v} for o,h in recovered.items()}
    union,_,_,union_audit=_v55_r26d_reference_union(histories,verified,recovered,r7_bundle,original_refs,library)
    reports=_v55_r26_research_candidate_samples(histories,verified,replay,union,candidates)
    dedup=_v55_r26e_deduplicate_research(reports)
    return {'status':'R26C_PERSISTED_RESEARCH_REUSED','receipt':receipt,'receipt_resolution':mode,'source':doc['audit'],'selection':doc['selection'],'replay':doc['replay_audit'],'r26d_reference_union':union_audit,'candidate_reference_research':reports,'r26e_sample_dependencies':dedup,'candidate_numerical_passes':sum(r['status']=='PASS_R26_NUMERICAL_REFERENCE_RESEARCH' for r in reports),'research_only':True,'production_proofs_created':0,'bet_authority':0}


def _v55_r26g_bigal_historical_samples(histories,games,stage1_matches,reference_union,original_refs,*,conflict_teams=()):
    """Reconstruct original saved Big Al occurrences with the actual live predicate.
    Historical CFBD final/metadata observations are retrospective. Missing games,
    ambiguous chronology and missing prior spread references are not a negative flag.
    The saved sample is not selected again using the results of this review.
    """
    names={'BigAl_CF1_Week2Home42Win','BigAl_CF2_LateSeasonRevengeDog','BigAl_CF3_Fade19PlusFavoriteUpsetLoss'}
    team_games=defaultdict(list); meetings=defaultdict(list); conflicts=set(conflict_teams)
    for k,g in games.items():
        if not g or not 2013<=k[0]<=2025:continue
        kick=clock(g.get('kick'))
        if not kick:continue
        for t,o,pf,pa in ((g['home'],g['away'],g.get('home_score'),g.get('away_score')),(g['away'],g['home'],g.get('away_score'),g.get('home_score'))):
            team_games[k[0],t].append((kick,k,pf,pa,g.get('completed') is True))
        meetings[frozenset((g['home'],g['away']))].append((kick,k,g))
    records=[]
    for o,h in sorted(histories.items()):
        if o[0]!='BIG_AL' or o[1] not in names or o[2]!='spreads':continue
        rows=[];counts=Counter()
        for k,v in sorted(h.items()):
            side,line,grade=v;g=games.get(k);ctx={};holds=[];flag=None
            if k not in stage1_matches or not g or side not in ('HOME','AWAY'):
                holds.append('CANONICAL_RAW_GAME_NOT_LINKED')
            else:
                kick=clock(g['kick']);team,opp=(g['home'],g['away']) if side=='HOME' else (g['away'],g['home'])
                ctx['Is_Regular_Season']=int(g['season_type']=='regular') if g.get('season_type') in ('regular','postseason') else None
                ctx['Is_Home']=int(side=='HOME') if g.get('neutral') is False else None
                ctx['Is_Conference_Game']=int(g['conference_game']) if type(g.get('conference_game')) is bool else None
                # Use only independently corroborated saved reference, not an arbitrary current spread.
                if reference_union.get(o,{}).get(k)==v:ctx['Current_Spread']=line
                else:holds.append('SAVED_REFERENCE_NOT_CORROBORATED')
                for t,prefix in ((team,''),(opp,'Opp_')):
                    prior=sorted((r for r in team_games[k[0],t] if r[0]<kick),key=lambda r:r[0],reverse=True)
                    tied=bool(prior and len(prior)>1 and prior[0][0]==prior[1][0]);all_complete=bool(prior and all(r[4] and r[2] is not None and r[3] is not None for r in prior))
                    if (k[0],t) in conflicts or tied or not all_complete:
                        holds.append(prefix+'PRIOR_GAMES_INCOMPLETE_OR_CONFLICTING');continue
                    last=prior[0];ctx[prefix+'Pregame_Prev_SU_Margin']=last[2]-last[3];ctx[prefix+'Prev_Points_For']=last[2]
                    if not prefix:ctx['Team_Game_Number_Prior']=len(prior)
                    else:
                        # An independently paired recorded prekick reference is required for CF3.
                        ref=num(original_refs.get((*last[1],'spreads')))
                        prev=games.get(last[1])
                        if ref is not None and prev and last[1] in stage1_matches:
                            ctx['Opp_Prev_Spread_Value']=ref if prev['home']==t else -ref if prev['away']==t else None
                prior_meetings=sorted((r for r in meetings[frozenset((team,opp))] if r[0]<kick),key=lambda r:r[0],reverse=True)
                if prior_meetings and (len(prior_meetings)==1 or prior_meetings[0][0]!=prior_meetings[1][0]):
                    _,mk,mg=prior_meetings[0]
                    if mg.get('completed') is True and not any((y,t) in conflicts for y in range(max(2013,k[0]-1),k[0]+1) for t in (team,opp)):
                        margin=mg['home_score']-mg['away_score'];margin=margin if mg['home']==team else -margin
                        ctx['Revenge_Flag']=int(margin<0)
                        # Older last meetings do not prove absence of a recent meeting in an incomplete archive.
                        if mk[0] in (k[0],k[0]-1):ctx['Opp_Revenge_Flag_CurrentOrPriorSeason']=int(margin>0)
                flag=_v55_miner_bigal_inputs(ctx).get(o[1])
            status=('PREDICATE_REFERENCE_MATCH' if flag==1 and reference_union.get(o,{}).get(k)==v else
                    'PREDICATE_TRUE_REFERENCE_UNVERIFIED' if flag==1 else
                    'PREDICATE_REFERENCE_FALSE' if flag==0 else 'PREDICATE_INPUT_UNAVAILABLE')
            counts[status]+=1
            rows.append({'season':k[0],'game_id':k[1],'side':side,'line':line,'grade':grade,'status':status,'observed_context':ctx,'input_holds':holds})
        records.append({'family':o[0],'system_id':o[1],'market':o[2],'saved_sample_games':len(h),'sample_sha256':sha(_v55_r4_occurrence_rows(h)),
                        'counts':dict(counts),'rows':rows,'complete_schedule_vintage_certified':False,'original_expert_selection_certified':False,'reference_predicate_review_only':True,'bet_authority':0})
    return records


def _v55_r26g_read_bigal_samples(gcs,bucket,source_pins,histories,reference_union,original_refs):
    from google.cloud import bigquery
    import ncaaf_v55_research as research
    canonical=tuple(_v55_r7_read_source(gcs,source_pins,n) for n in V55_R7_CANONICAL)
    query="SELECT Season, Endpoint, Payload_JSON FROM `sharplogger.sharp_data.ncaaf_cfbd_api_archive` WHERE Season BETWEEN 2013 AND 2025 AND Endpoint='/games'"
    rows=[dict(r.items()) for r in bigquery.Client(project='sharplogger').query(query).result()]
    games,_,_,audit=research._v55_r26_api_game_records(rows)
    matches=research._v55_r26_stage1_matches(games,canonical)
    records=_v55_r26g_bigal_historical_samples(histories,games,matches,reference_union,original_refs,conflict_teams=[tuple(x) for x in audit.get('conflicting_schedule_team_keys',[])])
    return {'status':'R26G_BIG_AL_SAVED_PREDICATES_RECHECKED','systems':records,'raw_game_records':len(rows),'canonical_game_matches':len(matches),'raw_game_audit':audit,'research_only':True,'bet_authority':0}


def _v55_r26g_review_existing_samples(gcs,bucket,scope,receipt,histories,verified,library,r7_bundle,original_refs,source_pins,proofs):
    """Actual per-system sample comparisons against pinned replay and original ledger.
    Review all current rules, not just winning samples. Never promote a partial
    review to a production proof. Store evidence for later source/control review.
    """
    doc,_=_v55_r26d_read_research_doc(gcs,bucket,scope,receipt['sha256'])
    replay=_v55_r26d_decode_occurrences(doc['replay_records']);original=_v55_r26d_decode_occurrences(doc['r26d_original_replay_exact_matches'])
    recovered=_v55_r26d_decode_occurrences(doc['saved_exact_reference_matches'])
    union,_,_,_=_v55_r26d_reference_union(histories,verified,recovered,r7_bundle,original_refs,library)
    exact={tuple(x) for x in doc['selection']['rule_identity_reconciliation']['exact_rule_keys']}
    rules={('SYSTEM_MINER',r['rule_id'],r['market']):r for r in library}
    selection=doc['selection']; records=[]
    for o in sorted(set(rules)|set(histories)):
        h=histories.get(o,{});rr=replay.get(o,{});old=original.get(o,{});refs=union.get(o,{})
        overlap={k:v for k,v in h.items() if rr.get(k)==v and old.get(k)==v and refs.get(k)==v}
        screen=_v55_r4_history_screen(h)[1]; r=rules.get(o);holds=[]
        if not h:holds.append('NO_SAVED_HISTORY')
        if o[0]=='SYSTEM_MINER':
            if (o[2],o[1]) not in exact:holds.append('ORIGINAL_RULE_DEFINITION_NOT_LINKED')
            if len(overlap)!=len(h) or not h:holds.append('ORIGINAL_CURRENT_REPLAY_REFERENCE_SAMPLE_NOT_FULLY_MATCHED')
            if selection.get('complete_original_discovery_universe_certified') is not True or selection.get('independent_selection_certified') is not True:holds.append('ORIGINAL_SELECTION_CONTROLS_NOT_CERTIFIED')
        if o[2] in ('spreads','totals') and (not h or refs!=h):holds.append('SAVED_REFERENCE_COHORT_INCOMPLETE')
        if o[2] in ('spreads','totals') and not screen['pass']:holds.append(screen['reason'])
        if '|'.join(o) not in proofs:holds.append('NO_COMPLETE_APPROVED_PRODUCTION_PROOF')
        records.append({'family':o[0],'system_id':o[1],'market':o[2],'atoms':r.get('atoms',[]) if r else [],
            'saved_games':len(h),'saved_sample_sha256':sha(_v55_r4_occurrence_rows(h)),
            'replay_games':len(rr),'original_reconciled_games':len(old),'reference_games':len(refs),
            'exact_three_way_saved_games':len(overlap),'exact_three_way_sample_sha256':sha(_v55_r4_occurrence_rows(overlap)),
            'exact_three_way_rows':_v55_r4_occurrence_rows(overlap),'statistical_screen':screen,'holds':sorted(set(holds)),
            'existing_production_proof_present':('|'.join(o) in proofs),'operator_approved':False,'bet_authority':0})
    bigal={'status':'NOT_REQUESTED','bet_authority':0}
    if os.getenv('NCAAF_V55_R26G_VERIFY_BIGAL','0')=='1':
        try:bigal=_v55_r26g_read_bigal_samples(gcs,bucket,source_pins,histories,union,original_refs)
        except Exception as exc:bigal={'status':'HOLD_R26G_BIG_AL_HISTORICAL_REVIEW','error':type(exc).__name__+':'+str(exc)[:240],'bet_authority':0}
    envelope={'schema':'NCAAF_V55_R26G_SYSTEM_EVIDENCE_REVIEW_V1','scope':scope,'historical_receipt':receipt,
        'systems':records,'big_al':bigal,'uses_2026_outcomes':False,'operator_approved':False,'bet_authority':0}
    import gzip
    raw=gzip.compress(json.dumps(envelope,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    checksum=hashlib.sha256(raw).hexdigest();saved=_v55_r7_write_immutable(gcs,bucket,V55_R7_ROOT+'r26g_system_evidence_review/'+checksum+'.json.gz',raw,'application/gzip')
    return {'status':'R26G_SYSTEM_SAMPLE_REVIEW_PERSISTED','receipt':saved,'historical_receipt':receipt,
        'system_count':len(records),'systems':[{k:v for k,v in r.items() if k!='exact_three_way_rows'} for r in records],
        'big_al':{**bigal,'systems':[{k:v for k,v in r.items() if k!='rows'} for r in bigal.get('systems',[])]},
        'production_proofs_created':0,'bet_authority':0}



# R26H immutable recovered source archive, including exact Git commit identities.
_V55_R26H_SOURCE_SHA='ec52ebbbde4744c5854e5223408ae659f3d9fc5a072a7cc740bae2983c6b8ec1'


def _v55_r26h_qb_archive_priors(rows,fixtures,features,at):
    """Recover missing QB season priors using exact game phase, teams and kickoff.
    The archived endpoint can repeat week numbers in postseason. Never mix
    differing observations for the same athlete/game, or future outcomes.
    Require an observation for each prior completed team game for a recovered
    metric; partial coverage remains held. No new API calls.
    """
    from statistics import mean,median
    games={};bad=set();players={};bad_metrics=set();counts=Counter();pending=[]
    for r in rows:
        try:
            y=int(r['Season']);ep=r['Endpoint'];q=json.loads(r['Params_JSON']);p=json.loads(r['Payload_JSON']);seen=clock(r['Retrieved_At'])
            if not seen or seen>at or int(q.get('year',-1))!=y or not isinstance(p,dict):continue
            if ep=='/games':
                gid=_v55_live_id(p.get('id'));kick=clock(p.get('startDate'));week=num(p.get('week'));phase=s(p.get('seasonType')).lower()
                h,a=(_v55_cfbd_school_key(p.get(k)) for k in ('homeTeam','awayTeam'))
                if not gid or not kick or week is None or phase not in ('regular','postseason') or not h or not a or h==a:continue
                key=(y,gid);value=(kick,week,phase,h,a,p.get('completed') is True)
                if key in games and games[key][:5]!=value[:5]:bad.add(key)
                if key in games and games[key][5] and not value[5]:continue
                games[key]=value
            elif ep in ('/ppa/players/games','/stats/player/success/game'):
                if str(q.get('excludeGarbageTime')).lower()!='true' or s(q.get('seasonType')).lower()!='both' or s(p.get('position')).upper()!='QB':continue
                if ep=='/ppa/players/games' and s(q.get('position')).upper()!='QB':continue
                if num(p.get('season'))!=y or num(p.get('week'))!=num(q.get('week')):continue
                pending.append((y,ep,p))
        except (TypeError,ValueError,KeyError):counts['invalid_archive_rows']+=1
    index=defaultdict(set);team_schedule=defaultdict(list)
    for (y,gid),(kick,week,phase,h,a,complete) in games.items():
        for team,opp in ((h,a),(a,h)):
            index[y,week,phase,team,opp].add(gid)
            team_schedule[y,team].append((kick,gid,complete))
    for y,ep,p in pending:
        team=_v55_cfbd_school_key(p.get('team'));opp=_v55_cfbd_school_key(p.get('opponent'));phase=s(p.get('seasonType')).lower();week=num(p.get('week'))
        candidates=index.get((y,week,phase,team,opp),set());explicit=_v55_live_id(p.get('gameId'))
        # The success endpoint has a native game ID; PPA may not.
        if explicit:candidates=candidates & {explicit}
        if len(candidates)!=1:counts['unmatched_player_game']+=1;continue
        gid=next(iter(candidates));g=games[y,gid]
        if (y,gid) in bad or not g[5] or g[0]>=at:continue
        pid=s(p.get('id') or p.get('playerId') or p.get('athleteId'))
        if not pid:counts['missing_player_id']+=1;continue
        kind='ppa' if ep=='/ppa/players/games' else 'success'
        if kind=='ppa':
            raw=p.get('averagePPA') or {};v=num(raw.get('all',raw.get('total'))) if isinstance(raw,dict) else None
        else:
            raw=p.get('passing') or {};plays=num(raw.get('plays')) if isinstance(raw,dict) else None;success=num(raw.get('successes')) if isinstance(raw,dict) else None
            v=(plays,success) if plays is not None and success is not None and 0<=success<=plays else None
        key=(y,gid,team,kind,pid)
        if key in players and players[key]!=v:bad_metrics.add(key[:4])
        players[key]=v
    grouped=defaultdict(list)
    for k,v in players.items():
        if v is not None:grouped[k[:4]].append(v)
        else:bad_metrics.add(k[:4])
    out={}
    for gid,f in fixtures.items():
        _,h,a,kick,_,_=_v55_board_fixture_identity(f);y=num(f.get('Season'));native=_v55_live_id(features.get(gid,{}).get('cfbd_game_id')) or _v55_live_id(f.get('CFBD_Game_ID'))
        g=games.get((y,native))
        if not g or not kick or at>=kick or (y,native) in bad or g[0]!=kick or g[3:5]!=(h,a) or g[5]:continue
        for team in (h,a):
            past=[(k,n,c) for k,n,c in team_schedule[y,team] if k<kick]
            if not past or any(not c or k>=at or (y,n) in bad for k,n,c in past) or len({k for k,_,_ in past})!=len(past):continue
            for kind,field in (('ppa','CFBD_QB_Game_PPA_SeasonPrior'),('success','CFBD_QB_Game_Pass_Success_SeasonPrior')):
                vals=[]
                for _,n,_ in past:
                    key=(y,n,team,kind);v=grouped.get(key,[])
                    if key in bad_metrics or not v:break
                    if kind=='ppa':vals.append(median(v))
                    else:
                        den=sum(z[0] for z in v)
                        if den<=0:break
                        vals.append(sum(z[1] for z in v)/den)
                if len(vals)==len(past):out.setdefault((gid,team),{})[field]=float(mean(vals));counts['recovered_team_metrics']+=1
                else:counts['incomplete_prior_game_metrics']+=1
    return out,{'status':'R26H_QB_CHRONOLOGICAL_ARCHIVE_RECOVERY','counts':dict(counts),'conflicting_game_keys':len(bad),'conflicting_player_metrics':len(bad_metrics),'target_team_sides':len(out),'requires_all_recorded_prior_games':True,'complete_original_response_attested':False,'bet_authority':0}


def _v55_r26h_read_qb_archive(bq,fixtures,features,seasons,at):
    from google.cloud import bigquery
    cfg=bigquery.QueryJobConfig(query_parameters=[bigquery.ArrayQueryParameter('years','INT64',sorted(seasons)),bigquery.ScalarQueryParameter('at','TIMESTAMP',at)])
    sql="""SELECT Season,Endpoint,Params_JSON,Payload_JSON,Retrieved_At FROM `sharplogger.sharp_data.ncaaf_cfbd_api_archive` WHERE Season IN UNNEST(@years) AND Retrieved_At<=@at AND Endpoint IN ('/games','/ppa/players/games','/stats/player/success/game')"""
    return _v55_r26h_qb_archive_priors(bq.query(sql,job_config=cfg).result(),fixtures,features,at)

def _v55_r26h_source_index(raw):
    import io, zipfile, re
    if hashlib.sha256(raw).hexdigest()!=_V55_R26H_SOURCE_SHA:raise ValueError('R26H_SOURCE_ARCHIVE_HASH_MISMATCH')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):raise ValueError('R26H_DUPLICATE_ARCHIVE_MEMBER')
        entries=json.loads(z.read('git_source_manifest.json'))['records'];seen=set();counts=Counter()
        for rec in entries:
            expected=rec['sha256'];member=rec['file'];path=rec['path']
            if not re.fullmatch(r'[a-f0-9]{64}',expected) or not re.fullmatch(r'[a-f0-9]{40}',rec['commit']) or member!='files/'+expected+'_'+path or '/' in path or member in seen:raise ValueError('R26H_INVALID_GIT_SOURCE_RECORD')
            if hashlib.sha256(z.read(member)).hexdigest()!=expected:raise ValueError('R26H_SOURCE_MEMBER_HASH_MISMATCH')
            seen.add(member);counts[path]+=1
        if len(seen)!=110 or seen!={n for n in names if n.startswith('files/') and not n.endswith('/')}:raise ValueError('R26H_SOURCE_MEMBERSHIP_MISMATCH')
    return {'schema':'NCAAF_V55_R26H_ORIGINAL_SOURCE_INDEX_V1','archive_sha256':_V55_R26H_SOURCE_SHA,'records':entries,'module_counts':dict(counts),'artifact_generating_commit_certified':False,'bet_authority':0}


def _v55_r26h_register_sources(gcs,bucket):
    path=V55_R7_ROOT+'original_source_recovery/'+_V55_R26H_SOURCE_SHA+'.zip'
    raw,_=_v55_r26b_read_catalog_entry(gcs,{'uris':['gs://'+bucket+'/'+path],'sha256':_V55_R26H_SOURCE_SHA})
    index=_v55_r26h_source_index(raw); payload=json.dumps(index,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    digest=hashlib.sha256(payload).hexdigest();receipt=_v55_r7_write_immutable(gcs,bucket,V55_R7_ROOT+'original_source_recovery/'+digest+'.json',payload,'application/json')
    return {'status':'PASS_R26H_ORIGINAL_SOURCE_ARCHIVE_REGISTERED','receipt':receipt,'archive_sha256':_V55_R26H_SOURCE_SHA,'source_versions':len(index['records']),'module_counts':index['module_counts'],'generating_commit_certified':False,'bet_authority':0}


def _v55_r26h_original_build_comparison(client):
    """Compare actual archived build inputs to the frozen target, not a guessed
    reconstruction. Exact key membership, per-field finite/null comparison.
    Stored-value agreement is not pregame vintage certification."""
    import re
    a='sharplogger.sharp_data.ncaaf_cfbd_archive_research_build_20261019_232359';b='sharplogger.sharp_data.ncaaf_cfbd_archive_research_v1'
    cols=lambda t:{f.name for f in client.get_table(t).schema}
    ac,bc=cols(a),cols(b);keys=['Season','Game_ID','Game_Date','Team_Key','Opponent_Key','Is_Home']
    if not set(keys)<=ac&bc:raise ValueError('R26H_BUILD_IDENTITY_COLUMNS_MISSING')
    fields=sorted(c for c in ac&bc if c.endswith('Prior') and re.fullmatch(r'[A-Za-z0-9_]+',c));reports=[]
    if not fields:raise ValueError('R26H_BUILD_PRIOR_FIELDS_MISSING')
    key=','.join('`'+c+'`' for c in keys); join=' AND '.join('a.`'+c+'`=b.`'+c+'`' for c in keys)
    def one(sql):return dict(next(iter(client.query(sql).result())).items())
    membership={}
    for t in (a,b):
        r=one(f'SELECT COUNT(*) AS distinct_keys, COUNTIF(n!=1) AS duplicate_keys, SUM(n) AS total_rows FROM (SELECT {key}, COUNT(*) n FROM `{t}` WHERE SAFE_CAST(Season AS INT64) BETWEEN 2013 AND 2025 GROUP BY {key})')
        if r['duplicate_keys']:raise ValueError('R26H_BUILD_DUPLICATE_IDENTITIES:'+t)
        membership[t]=r
    for i in range(0,len(fields),40):
        fs=fields[i:i+40]; expressions=[]
        for j,c in enumerate(fs):
            x=f'SAFE_CAST(a.`{c}` AS FLOAT64)';y=f'SAFE_CAST(b.`{c}` AS FLOAT64)';finite=lambda v:f'({v} IS NOT NULL AND NOT IS_NAN({v}) AND NOT IS_INF({v}))';fx,fy=finite(x),finite(y)
            expressions.extend([f'COUNTIF({fx} AND {fy} AND ABS({x}-{y})<=1e-8+1e-8*GREATEST(ABS({x}),ABS({y}))) AS match_{j}',f'COUNTIF({fx} AND {fy}) AS comparable_{j}',f'COUNTIF({fx} != {fy}) AS missing_{j}'])
        q=f'SELECT a.Season AS season, COUNT(*) AS joined_rows, '+','.join(expressions)+f' FROM `{a}` a JOIN `{b}` b ON {join} WHERE SAFE_CAST(a.Season AS INT64) BETWEEN 2013 AND 2025 GROUP BY a.Season ORDER BY a.Season'
        for row in client.query(q).result():
            for j,c in enumerate(fs):reports.append({'season':int(row['season']),'field':c,'joined_rows':int(row['joined_rows']),'matching':int(row[f'match_{j}']),'comparable':int(row[f'comparable_{j}']),'one_missing':int(row[f'missing_{j}'])})
    return {'status':'R26H_ORIGINAL_BUILD_VALUE_PARITY_COMPARED','membership':membership,'fields':len(fields),'comparisons':reports,'stored_value_comparison_only':True,'historical_vintage_certified':False,'bet_authority':0}


def _v55_r26h_review_original(gcs,bucket,scope,receipt,source_pins,library):
    import gzip
    import ncaaf_v55_research as research
    doc,_=_v55_r26d_read_research_doc(gcs,bucket,scope,receipt['sha256'])
    catalog=_v55_r26b_source_catalog(bucket,source_pins)
    files={name:_v55_r26b_read_catalog_entry(gcs,catalog['entries']['miner:'+name])[0] for name in _V55_R26_ORIGINAL_RESEARCH_SHA}
    canonical=tuple(_v55_r7_read_source(gcs,source_pins,n) for n in V55_R7_CANONICAL)
    _,games,native,teams,_=research._checked_canonical(*canonical)
    review=research.v55_r26h_original_window_evidence(files,library,native,_v55_r7_canonical_fixtures(games,teams),doc['reference_rows'])
    review['historical_receipt']=receipt;review['scope']=scope
    review['methodology']={'original_vote_contract':'ONE_PHYSICAL_GAME_CONFLICT_ABSTAIN','historical_archive_build_contract':'ARCHIVE_V2_PARTIAL_RESEARCH_ONLY','archived_advanced_game_request':'WEEKLY_WITHOUT_EXCLUDE_GARBAGE_TIME_TRUE','candidate_count_is_complete_discovery_universe':False,'generating_commit_certified':False,'multiple_testing_certified':False,'historical_vintage_certified':False}
    raw=gzip.compress(json.dumps(review,sort_keys=True,separators=(',',':'),allow_nan=False).encode(),mtime=0);digest=hashlib.sha256(raw).hexdigest()
    saved=_v55_r7_write_immutable(gcs,bucket,V55_R7_ROOT+'r26h_original_window_review/'+digest+'.json.gz',raw,'application/gzip')
    return {'status':review['status'],'receipt':saved,'totals':review['totals'],'windows':review['windows'],'original_frozen_rule_fingerprints':review['original_frozen_rule_fingerprints'],'original_unique_decisions':review['original_unique_decisions'],'methodology':review['methodology'],'production_proofs_created':0,'bet_authority':0}

def v55_saved_history_live_research(signals, proposals, *, verified_quotes=(), storage_client=None, boards=(), now=None, active_manifest=None):
    """Read a pinned library, match exact current quotes; no authority mutation."""
    uri=os.getenv('NCAAF_V55_SAVED_HISTORY_URI','').strip()
    digest=os.getenv('NCAAF_V55_SAVED_HISTORY_SHA256','').strip()
    refresh=os.getenv('NCAAF_V55_SAVED_HISTORY_REBUILD_R2','0')=='1'
    if not uri and not refresh:return {'status':'NOT_CONFIGURED','bet_authority':0}
    if not refresh and (not uri.startswith('gs://') or len(digest)!=64):raise ValueError('PINNED_HISTORY_REQUIRED')
    import gzip
    if storage_client is None:
        from google.cloud import storage
        storage_client=storage.Client()
    gcs=storage_client;build_receipt=None
    if refresh:
        from google.cloud import bigquery
        bucket='sharp-models'
        doc,build_receipt=build_v55_saved_history_r2(gcs,bigquery.Client(project='sharplogger'),bucket)
        digest=build_receipt['sha256']
    else:
        bucket,path=uri[5:].split('/',1)
        raw=gcs.bucket(bucket).blob(path).download_as_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('HISTORY_CHECKSUM_MISMATCH')
        doc=json.loads(gzip.decompress(raw))
    if doc.get('schema')!=V55_HISTORICAL_LIBRARY_SCHEMA or doc.get('bet_authority')!=0 or doc.get('research_only') is not True:
        raise ValueError('INVALID_HISTORY_SCHEMA')
    library,_,library_uri,current_digest,r9_evaluator=_v55_published_miner_library(gcs,bucket)
    if doc.get('miner_library_sha256') and doc['miner_library_sha256']!=current_digest:raise ValueError('R2_FROZEN_LIBRARY_DRIFT')
    allowed={(r['rule_id'],r['market']) for r in library}
    histories=defaultdict(dict)
    for fam,sid,m,y,gid,side,line,outcome,src in doc['ledger']:
        if not 2013<=y<=2025:raise ValueError('HISTORY_SEASON_OUTSIDE_SCOPE')
        if fam=='SYSTEM_MINER' and (sid,m) not in allowed:continue
        h=histories[(fam,sid,m)];k=(y,gid)
        if k in h:raise ValueError('DUPLICATE_PINNED_HISTORICAL_OCCURRENCE')
        h[k]=(side,line,outcome)
    results=[];truncated=False;unmatched={}
    if doc.get('revision')!='R2':
        results,truncated,unmatched=_v55_r16_exact_history_combinations(histories,signals,verified_quotes,at=now or datetime.now(timezone.utc))
    qualification=None;handoff=None;r4_candidates=[]
    if doc.get('revision')=='R2':
        at=now or datetime.now(timezone.utc)
        proofs,receipts,proof_audit=_v55_r4_read_proofs(doc,gcs,bucket)
        # The library reader already checked the exact bytes and atom evaluator.
        # Reuse this actual receipt for identity linkage; no guessed receipt.
        receipts['CURRENT_EXECUTABLE_MINER']={'uri':library_uri,'sha256':current_digest}
        recovery=_v55_r5_recover_history_links(doc,histories,library,current_digest,signals)
        try:
            r7_bundle,r7_verified,r7_audit=_v55_r7_build_or_read(doc,histories,library,digest,current_digest,gcs,bucket,receipts)
        except Exception as exc:
            # Fail closed for qualification if a requested reference release is unavailable.
            r7_bundle=None;r7_verified={};r7_audit={'status':'HOLD_R7_PINNED_REFERENCE_READ','error':type(exc).__name__+':'+str(exc)[:240],'bet_authority':0}
            proofs={}

        r7_review={'status':'R7_NOT_CONFIGURED','accepted_proof_records':0,'bet_authority':0}
        r9_prices=None;r9_audit={'status':'R9_NOT_CONFIGURED','bet_authority':0}
        if os.getenv('NCAAF_V55_R10_REUSE_R9_MARKET','0')=='1':
            try:
                if r7_bundle is None or r7_verified is None:raise ValueError('R10_PINNED_R7_REQUIRED')
                r9_prices,r9_audit=_v55_r10_load_r9_market_references(gcs,bucket,r7_bundle,histories,r7_verified)
            except Exception as exc:
                r9_audit={'status':'HOLD_PINNED_R9_MARKET_REFERENCES','error':type(exc).__name__+':'+str(exc)[:300],'bet_authority':0}
        elif os.getenv('NCAAF_V55_R9_MARKET_RECOVERY','0')=='1':
            try:
                if r7_bundle is None or r7_verified is None:raise ValueError('R9_PINNED_R7_REQUIRED')
                from google.cloud import bigquery
                r9_prices,r9_audit=_v55_r9_recover_market_evidence(gcs,bigquery.Client(project='sharplogger'),bucket,
                    r7_bundle,histories,r7_verified,library,r9_evaluator,receipts)
            except Exception as exc:
                r9_audit={'status':'HOLD_R9_MARKET_RECOVERY','error':type(exc).__name__+':'+str(exc)[:300],'bet_authority':0}
        try:
            recipe_audit,recipe_overlay,_=_v55_r11_model_history_links(gcs,bucket,doc,histories,signals,recovery,r7_verified,active_manifest=active_manifest)
        except Exception as exc:
            recipe_audit={'status':'HOLD_R11_RECIPE_EVIDENCE','error':type(exc).__name__+':'+str(exc)[:240],'bet_authority':0};recipe_overlay={}
        # Extend only the in-memory verified reference map, never mutate R7 bytes.
        overlay_audit={'status':'NO_VERIFIED_OVERLAY','bet_authority':0}
        if r7_bundle is not None and r7_verified is not None and recipe_overlay:
            records,verified_overlay=_v55_r12_overlay_records(recipe_overlay,recipe_audit,r7_verified)
            recipe_overlay=verified_overlay
            if records:
                envelope={'schema':'V55_R12_VERIFIED_TOTALS_REFERENCE_OVERLAY','history_sha256':digest,
                          'r7_receipt':r7_audit['receipt'],'manifest_sha256':recipe_audit['manifest_sha256'],
                          'oof_receipt':recipe_audit['oof_receipt'],'records':records,
                          'operator_approved':False,'uses_2026_outcomes':False,'bet_authority':0}
                raw=json.dumps(envelope,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
                checksum=hashlib.sha256(raw).hexdigest()
                try:
                    receipt=_v55_r7_write_immutable(gcs,bucket,V55_R7_ROOT+'r12_totals/'+checksum+'.json',raw,'application/json')
                    receipts['R12_TOTALS_REFERENCE_OVERLAY']=receipt
                    r7_verified={**r7_verified,**verified_overlay}
                    overlay_audit={'status':'VERIFIED_REFERENCE_OVERLAY_PERSISTED','receipt':receipt,'systems':len(records),'bet_authority':0}
                except Exception as exc:
                    recipe_overlay={};overlay_audit={'status':'HOLD_OVERLAY_PERSISTENCE','error':str(exc)[:240],'bet_authority':0}
        else:recipe_overlay={}
        observed_signals=list(signals)
        signals,excluded_model_captures=_v55_r12_reconcile_model_captures(signals,recipe_audit)
        if recipe_overlay:histories.update(recipe_overlay)
        results,truncated,unmatched=_v55_r16_exact_history_combinations(histories,signals,verified_quotes,at=at)
        r23_direct={'status':'HOLD_R7_VERIFIED_REFERENCE_REQUIRED','bet_authority':0}
        r20_review={'status':'HOLD_R7_VERIFIED_REFERENCE_REQUIRED','bet_authority':0}
        if r7_bundle is not None and r7_verified is not None:
            r20_review=_v55_r20_original_evidence_review(gcs,doc,r7_bundle,histories,r7_verified,recovery,proofs,receipts,bucket=bucket)
            r25_methods={}
            for origin,history in histories.items():
                key='|'.join(origin)
                if key in r20_review.get('conflicting_records_withheld',[]):continue
                completed,changed=_v55_r25_complete_model_method(proofs.get(key),origin,history,r7_verified,recipe_audit,receipts)
                if changed:
                    proofs[key]=completed;r25_methods[key]=sha(completed['historical_validation_audit'])
            r23_refs,r23_source=_v55_r23_original_reference_evidence(gcs,bucket,doc,r7_bundle,r7_audit.get('receipt'))
            r23_direct=_v55_r23_direct_qualification(histories,r7_verified,r7_bundle,r7_audit.get('receipt'),recovery,recipe_audit,proofs,receipts,original_refs=r23_refs,original_audit=r23_source)
            r23_scopes={k:sha(proofs[k]) for k in r23_direct['direct_price_scopes_completed']}
            proofs,r7_review=_v55_r7_compile_reviewed_proofs(proofs,histories,r7_verified,gcs,bucket,receipts,
                digest=digest,library_digest=current_digest,r9_prices=r9_prices,r23_scopes=r23_scopes,r25_methods=r25_methods,r26f_bundle=r7_bundle,
                r26f_defect_holds={o:_v55_r26f_defect_hold(o,{r['rule_id']:r for r in library},recipe_audit) for o in histories})
        # Reviewed exact-definition proofs can link any family, but only when the proof
        # has passed the existing source, sample, vintage and selection review checks.
        for link in recovery.get('records',[]):
            o=(link['family'],link['system_id'],link['market']);proof=proofs.get('|'.join(o))
            if proof and o in histories:
                _,ph=_v55_r4_proof_validity(proof,histories[o],o[2],receipts)
                if not ph:
                    d=s(proof.get('live_definition_sha256') or proof.get('frozen_definition_sha256'))
                    if link.get('expected_live_definition_sha256') not in (None,d):continue
                    link.update(identity_status='REVIEWED_EXACT_HISTORICAL_LIVE_DEFINITION',expected_live_definition_sha256=d)
        recovery['identity_counts']=dict(Counter(r['identity_status'] for r in recovery['records']))
        r4_candidates,qualification=_v55_r4_build_candidates(histories,proofs,receipts,signals,proposals,verified_quotes,results,
            {r['rule_id']:r for r in library},at=at,truncated=truncated,recovered_links=recovery,r7_verified=r7_verified,r9_prices=r9_prices,observed_signals=observed_signals,r26f_bundle=r7_bundle,r26f_recipe_audit=recipe_audit)
        qualification['r14_original_capture_reference_grades']=_v55_r14_capture_reference_grades(histories,observed_signals,verified_quotes,at=at,recipe_audit=recipe_audit)
        qualification.update(proof_audit)
        qualification['backend_revision']='R26H_ORIGINAL_SOURCE_AND_SELECTED_WINDOW_RECONCILIATION'
        try:
            qualification['r26b_source_catalog']=_v55_r26b_catalog_receipt(gcs,bucket,_v55_r26b_source_catalog(bucket,doc.get('source_sha256') or {}),publish=True)
        except Exception as exc:
            qualification['r26b_source_catalog']={'status':'HOLD_R26B_SOURCE_CATALOG','error':type(exc).__name__+':'+str(exc)[:300],'bet_authority':0}
        if os.getenv('NCAAF_V55_R26_RECOVER_HISTORY','0')=='1':
            try:
                if r7_verified is None or r7_bundle is None:raise ValueError('R26_PINNED_R7_REQUIRED')
                recovered_source=_v55_r26_historical_recovery(gcs,bucket,doc.get('source_sha256') or {},recipe_audit,library,r9_evaluator,current_digest,digest,histories,r7_verified,r4_candidates,r7_bundle=r7_bundle,original_refs=locals().get('r23_refs',{}))
                qualification['r26_historical_source_recovery']=recovered_source
                recipe_audit['r26_cfbd_prior_chronology']=recovered_source['source']['chronology']
            except Exception as exc:
                qualification['r26_historical_source_recovery']={'status':'HOLD_R26_SOURCE_RECOVERY','error':type(exc).__name__+':'+str(exc)[:400],'bet_authority':0}
        else:
            try:
                qualification['r26_historical_source_recovery']=_v55_r26c_read_persisted_research(gcs,bucket,doc.get('source_sha256') or {},recipe_audit,current_digest,digest,histories,r7_verified,r4_candidates,expected=os.getenv('NCAAF_V55_R26C_RESEARCH_SHA256','').strip() or None,r7_bundle=r7_bundle,original_refs=locals().get('r23_refs',{}),library=library)
            except Exception as exc:
                qualification['r26_historical_source_recovery']={'status':'HOLD_R26C_PERSISTED_RESEARCH_READ','error':type(exc).__name__+':'+str(exc)[:400],'bet_authority':0}
        qualification['r26d_candidate_evidence_handoff']=_v55_r26d_attach_candidate_evidence(r4_candidates,qualification.get('r26_historical_source_recovery',{}))
        if os.getenv('NCAAF_V55_R26G_REVIEW_SYSTEMS','0')=='1':
            try:
                receipt=qualification['r26_historical_source_recovery']['receipt']
                qualification['r26g_system_evidence_review']=_v55_r26g_review_existing_samples(gcs,bucket,_v55_r26d_research_scope(recipe_audit,current_digest,digest),receipt,histories,r7_verified,library,r7_bundle,locals().get('r23_refs',{}),doc.get('source_sha256') or {},proofs)
            except Exception as exc:qualification['r26g_system_evidence_review']={'status':'HOLD_R26G_SYSTEM_EVIDENCE_REVIEW','error':type(exc).__name__+':'+str(exc)[:240],'bet_authority':0}

        if os.getenv('NCAAF_V55_R26H_REVIEW_ORIGINAL','0')=='1':
            try:qualification['r26h_original_source_registry']=_v55_r26h_register_sources(gcs,bucket)
            except Exception as exc:qualification['r26h_original_source_registry']={'status':'HOLD_R26H_SOURCE_REGISTRATION','error':type(exc).__name__+':'+str(exc)[:300],'bet_authority':0}
            try:qualification['r26h_original_windows']=_v55_r26h_review_original(gcs,bucket,_v55_r26d_research_scope(recipe_audit,current_digest,digest),qualification['r26_historical_source_recovery']['receipt'],doc.get('source_sha256') or {},library)
            except Exception as exc:qualification['r26h_original_windows']={'status':'HOLD_R26H_ORIGINAL_WINDOWS','error':type(exc).__name__+':'+str(exc)[:300],'bet_authority':0}
            try:
                from google.cloud import bigquery
                qualification['r26h_build_parity']=_v55_r26h_original_build_comparison(bigquery.Client(project='sharplogger'))
            except Exception as exc:qualification['r26h_build_parity']={'status':'HOLD_R26H_BUILD_PARITY','error':type(exc).__name__+':'+str(exc)[:300],'bet_authority':0}

        qualification['r25_completed_oof_methods']=sorted(locals().get('r25_methods',{}))
        qualification['r23_direct_qualification']=r23_direct
        from ncaaf_v55_research import v55_r22_direct_history_checks
        qualification['r22_direct_history_checks']=v55_r22_direct_history_checks(histories,r7_verified or {},recovery['records'])
        qualification['r20_original_evidence_review']=r20_review
        from ncaaf_v55_research import v55_r26f_system_feature_scope
        qualification['r26f_system_specific_qualification']=v55_r26f_system_feature_scope(qualification,recipe_audit,library,r4_candidates)
        from ncaaf_v55_research import v55_verify_existing_qualification_methodology
        method_results=[]
        for o,h in sorted(histories.items()):
            if o not in (r7_verified or {}) or o[2]=='h2h' or not _v55_r4_history_screen(h)[1].get('pass'):continue
            p=proofs.get('|'.join(o)); sample=h
            if p is not None:
                sample,err=_v55_r4_proof_history(h,p)
                if err:sample=h
            method_results.append(v55_verify_existing_qualification_methodology(o,sample,p,receipts))
        qualification['r21_existing_methodology']={'status':'EXISTING_RESEARCH_METHOD_USED_IN_PRODUCTION_COMPILER',
            'systems':method_results,'verified_methodology_count':sum(not r['holds'] for r in method_results),
            'no_new_discovery_or_refit':True,'standalone_proof_index_required':False,'bet_authority':0}
        qualification['r18_direct_historical_qualification']=_v55_r18_direct_reference_qualification(
            histories,r7_verified,recovery,r4_candidates,signals,verified_quotes,at=at,
            reference_receipts={'r7':r7_audit.get('receipt'),'totals_overlay':overlay_audit.get('receipt'),
                'r9_market':r9_audit.get('receipt'),'model_recipe':recipe_audit.get('oof_receipt'),
                'miner_library':receipts['CURRENT_EXECUTABLE_MINER']})
        direct=qualification['r18_direct_historical_qualification']
        eligible=[r for r in direct['systems'] if r['live_definition_linked'] and r['status']=='REFERENCE_STATISTICALLY_QUALIFIED']
        proof_index={(r['family'],r['system_id'],r['market']):r for r in qualification['systems']}
        qualification['r19_production_evidence_gap']={'status':'DIRECT_EVIDENCE_REVIEW_REQUIRED' if not proofs else 'DIRECT_REVIEWED_PROOFS_PRESENT',
            'standalone_current_json_required':False,'linked_statistical_systems':len(eligible),
            'systems':[{'family':r['family'],'system_id':r['system_id'],'market':r['market'],
                'sample_sha256':r['historical_occurrence_sha256'],'definition_sha256':r['expected_live_definition_sha256'],
                'production_holds':proof_index.get((r['family'],r['system_id'],r['market']),{}).get('proof_holds',[])} for r in eligible],
            'missing_review_is_not_missing_history':True,'bet_authority':0}
        qualification['r16_unified_handoff']=_v55_r16_handoff_report(_v55_r14_capture_reference_grades(histories,signals,verified_quotes,at=at,recipe_audit=recipe_audit),r4_candidates)
        qualification['r12_totals_integrity']=overlay_audit
        qualification['r12_excluded_model_captures']=excluded_model_captures
        qualification['r11_model_recipe_linkage']=recipe_audit
        qualification['r11_totals_reference_overlay']={'systems':len(recipe_overlay),'occurrences':sum(map(len,recipe_overlay.values())),
            'pinned_r7_population_changed':False,'research_only':True,'bet_authority':0}
        qualification['r9_market_recovery']=r9_audit
        if os.getenv('NCAAF_V55_R8_COMPONENT_QUALIFICATION','0')=='1':
            if r7_bundle is None or r7_verified is None:raise ValueError('R8_PINNED_R7_REQUIRED')
            qualification['r8_component_evidence']=_v55_r8_persist_component_evidence(r7_bundle,{o:h for o,h in histories.items() if '|'.join(o) in r7_bundle['records']},{o:h for o,h in r7_verified.items() if '|'.join(o) in r7_bundle['records']},r7_audit['receipt'],gcs,bucket)
        qualification['r20_historical_recipe_inventory']={
            'prediction_tracker':{'saved_systems':[{'system_id':o[1],'market':o[2],'statistical_screen':_v55_r4_history_screen(h)[1]} for o,h in histories.items() if o[0]=='PREDICTION_TRACKER'],
                'live_systems':sorted({s(e.get('system_id')) for e in observed_signals if family(e.get('source_family'))=='PREDICTION_TRACKER'}),
                'historical_average_not_current_five_recipe':True,'aliasing_permitted':False},
            'expert':{'historical_directional_and_context_records':[{'family':o[0],'system_id':o[1],'market':o[2],'statistical_screen':_v55_r4_history_screen(h)[1],
                'role':'DIRECTIONAL_FLAG' if (o[0]=='BIG_AL' and o[1] in ('BigAl_CF1_Week2Home42Win','BigAl_CF2_LateSeasonRevengeDog','BigAl_CF3_Fade19PlusFavoriteUpsetLoss')) or (o[0]=='PATHI' and o[1] in V55_PATHI_MOVEMENT_RECIPE_IDS) else 'CONTEXT_NOT_INDEPENDENT_VOTE'} for o,h in histories.items() if o[0] in ('BIG_AL','PATHI')],
                'exact_predicate_certification_requires_original_recipe':True},'bet_authority':0}
        qualification['r7_reference_qualification']=r7_audit
        qualification['r7_reviewed_proof_release']=r7_review
        qualification['r10_production_qualification']={'status':'REVIEWED_PROOFS_AVAILABLE' if proofs else 'HOLD_NO_SUPPORTED_REVIEWED_PROOFS',
            'proof_count':len(proofs),'reader_policy_ready':_v55_r4_reader_ready(),
            'reference_records_are_not_production_certificates':True}
        if r7_verified is not None:qualification['proof_records']=len(proofs)
        qualification['r11_review_queue']={
            'status':'REVIEW_REQUIRED' if not proofs else 'REVIEWED_PROOFS_PRESENT',
            'reference_only':True,'bet_authority':0,
            'current_numerical_passes':[{'components':r['components'],'game_id':r['game_id'],
                'market':r['market'],'side':r['side'],'book':r['book'],'line':r['line'],'odds':r['odds'],
                'holds':r['holds'],'diagnostic':r['r6_reference_diagnostic']} for r in r4_candidates
                if s(r['r6_reference_diagnostic'].get('status')).startswith('PASS_')],
            'history_sha256':digest,'miner_library_sha256':current_digest,
            'required_review_evidence':['historical recipe parity','selection bias controls','pregame feature lineage',
                'source dependency review','price scope review'],
            'review_is_not_inferred_from_statistical_pass':True}
        qualification['r5_recovered_history_links']=recovery
        if os.getenv('NCAAF_V55_R5_PERSIST_RECOVERY','0')=='1':
            payload=json.dumps(recovery,sort_keys=True,allow_nan=False,default=str).encode()
            recovery_sha=hashlib.sha256(payload).hexdigest()
            path='research/ncaaf/v55/qualification_evidence/r5_recovery/'+recovery_sha+'.json'
            try:
                blob=gcs.bucket(bucket).blob(path)
                try:blob.upload_from_string(payload,content_type='application/json',if_generation_match=0)
                except Exception:
                    if hashlib.sha256(blob.download_as_bytes()).hexdigest()!=recovery_sha:raise
                qualification['r5_recovery_receipt']={'uri':'gs://'+bucket+'/'+path,'sha256':recovery_sha}
            except Exception as exc:qualification['r5_recovery_write_error']=type(exc).__name__+':'+str(exc)[:180]
        registry=None
        try:
            ru=s(os.getenv('NCAAF_V55_ROI_REGISTRY_URI')) or 'gs://'+bucket+'/research/ncaaf/v55/two_engine_roi/current_registry.json'
            b,k=ru[5:].split('/',1);registry=json.loads(gcs.bucket(b).blob(k).download_as_bytes())
        except Exception:pass # R4 qualification is not conditional on legacy ROI availability.
        _,engine=evaluate(boards,signals,registry,extra_quotes=list(verified_quotes),now=at,allow_authority=False,
                         historical_candidates=r4_candidates,r4_authority_ready=_v55_r4_reader_ready())
        handoff={'status':'R4_DIRECT_DECISION_ENGINE_EVALUATED',**engine,'bet_authority':0,'authority_enabled_for_call':False}
    return {'status':'PINNED_HISTORY_READ','sha256':digest,'r2_build_receipt':build_receipt,'eligible_saved_systems':len(histories),
            'r4_qualification':qualification,'r4_decision_engine':handoff,'r4_candidates':r4_candidates,
            'combination_order_counts':dict(Counter(str(len(r['components'])) for r in results)),
            'truncated':truncated,'by_family':dict(Counter(k[0] for k in histories)),
            'unmatched_proposals':dict(unmatched),
            'limitations':doc['limitations'],'results':results,'bet_authority':0}


def _v55_r20_market_artifact_contract(spec, ref, manifest, name):
    """Check actual V3 historical classifier publisher schema; no authority inference."""
    if not isinstance(spec,dict) or not isinstance(ref,dict):raise ValueError('MARKET_ARTIFACT_NOT_MAPPING')
    if manifest.get('registry_policy')!='ML_SHADOW_ONLY_NO_BET_AUTHORITY' or manifest.get('bet_authority')!=0 or ref.get('forward_eligible') is not False:
        raise ValueError('MARKET_MANIFEST_SHADOW_POLICY_MISMATCH')
    if ('bet_authority' in spec and spec['bet_authority']!=0) or ('forward_eligible' in spec and spec['forward_eligible'] is not False):
        raise ValueError('MARKET_ARTIFACT_EXPLICIT_AUTHORITY_CONFLICT')
    target=name.removeprefix('MARKET_RICH_'); expected={'spreads':'HOME_COVER','h2h':'HOME_WIN','totals':'OVER'}.get(target)
    cols=spec.get('features'); model=spec.get('model')
    if not expected or spec.get('prediction_target')!=expected:raise ValueError('MARKET_ARTIFACT_TARGET_MISMATCH')
    if spec.get('source')!='HISTORICAL_SCORES_WITH_FEATURES_STAGE1_V52':raise ValueError('MARKET_ARTIFACT_SOURCE_MISMATCH')
    if not isinstance(cols,list) or not cols or len(set(cols))!=len(cols) or cols!=ref.get('features'):
        raise ValueError('MARKET_ARTIFACT_FEATURE_SCHEMA_MISMATCH')
    if not callable(getattr(model,'predict_proba',None)) or set(getattr(model,'classes_',()))!={0,1}:
        raise ValueError('MARKET_ARTIFACT_CLASSIFIER_CONTRACT_MISMATCH')
    if getattr(model,'n_features_in_',len(cols))!=len(cols):raise ValueError('MARKET_ARTIFACT_ESTIMATOR_FEATURE_COUNT_MISMATCH')
    return dict(spec,bet_authority=0,forward_eligible=False)


def _v55_r18_market_classifier(spec, features, target, side):
    """Research inference only: aggregate-reference target, not exact-book EV."""
    import numpy as np
    expected={'spreads':'HOME_COVER','h2h':'HOME_WIN','totals':'OVER'}[target]
    if spec.get('prediction_target')!=expected:
        raise ValueError('MARKET_RICH_TARGET_MISMATCH')
    cols=list(spec['features'])
    if not cols or len(set(cols))!=len(cols):raise ValueError('MARKET_RICH_SCHEMA_INVALID')
    # The live snapshot count is not the historical count of all events.
    # Do not substitute it or assume American odds match historical Value.
    excluded={'MARKET_SNAPSHOT_COUNT','MARKET_H2H_HOME_PRICE'}
    vals=[_v55_fh_finite(features.get(c)) if c not in excluded else float('nan') for c in cols]
    if not any(math.isfinite(v) for v in vals):raise ValueError('MARKET_RICH_NO_INPUTS')
    model=spec['model']; classes=list(model.classes_)
    if set(classes)!={0,1}:raise ValueError('MARKET_RICH_CLASS_CONTRACT')
    p=float(model.predict_proba(np.asarray([vals],float))[0][classes.index(1)])
    if not math.isfinite(p) or not 0<=p<=1:raise ValueError('MARKET_RICH_INVALID_PROBABILITY')
    return {'aggregate_reference_probability':p if side in ('HOME','OVER') else 1-p,
            'reference_direction':('OVER' if target=='totals' else 'HOME') if p>0.5 else (('UNDER' if target=='totals' else 'AWAY') if p<0.5 else None),
            'missing_features':[c for c,v in zip(cols,vals) if not math.isfinite(v)],
            'status':'HOLD_FEATURE_VINTAGE_AND_REFERENCE_PARITY','research_only':True,'bet_authority':0}


def _v55_r18_market_quote_inference(models, manifest, q, live_market, *, capture, observed, holds):
    """Market-only inference; never require a CORE/STAT feature row or forecast."""
    target=market(q.get('market')); per={}; model_capture_rows=[]
    if target not in ('spreads','h2h','totals'):
        return per,model_capture_rows
    mr=models.get('MARKET_RICH_'+target)
    if mr is not None:
        try:
            per['MARKET_RICH']=_v55_r18_market_classifier(mr,live_market,target,s(q.get('side')).upper())
            holds['R18_MARKET_RICH_RESEARCH_INFERENCE']+=1
            mr_result=per['MARKET_RICH']; qside=s(q.get('side')).upper()
            line_field={'spreads':'MARKET_SPREAD_LATEST','totals':'MARKET_TOTAL_LATEST'}.get(target)
            ref_line=num(live_market.get(line_field)) if line_field else None
            qline=num(q.get('line')); art=(manifest.get('artifacts') or {}).get('MARKET_RICH_'+target) or {}
            model_sha=s(art.get('sha256')); p_ref=num(mr_result.get('aggregate_reference_probability'))
            # H2H historical Value encoding is not certified; no H2H capture.
            # Aggregate reference classification is not a book-specific forecast at other lines.
            if (capture and ref_line is not None and qline is not None
                    and abs(((-qline if qside=='AWAY' and target=='spreads' else qline))-ref_line)<1e-7
                    and qside==mr_result.get('reference_direction') and p_ref is not None and p_ref>0.5
                    and len(model_sha)==64 and list(art.get('features') or [])==list(mr['features'])):
                definition=sha((V55_R18_MARKET_PRODUCER,model_sha,list(mr['features']),target,'AGGREGATE_REFERENCE_DIRECTION'))
                event=_v55_r18_reference_event(q,family_name='MARKET_RICH',system='MARKET_RICH_REFERENCE_'+target.upper(),
                    producer=V55_R18_MARKET_PRODUCER,definition=definition,source_ref=s(art.get('uri'))+'#'+model_sha,
                    observed=observed,payload={'model_artifact_sha256':model_sha,
                        'reference_probability':p_ref,'reference_line':ref_line,
                        'model_input_values':{k:num(live_market.get(k)) for k in mr['features'] if k not in mr_result['missing_features']},
                        'missing_features':mr_result['missing_features'],'feature_vintage_certified':False})
                if event:model_capture_rows.append(event)

        except Exception as exc:
            holds['R18_MARKET_RICH_INFERENCE_HOLD:'+type(exc).__name__]+=1
    return per,model_capture_rows


def score_snapshot(models, manifest, inputs, quotes, signals=(), *,now=None,storage_client=None,
                   capture_model_origins=None, defer_history=False):
    """Score audited forward feature snapshots and actual fresh paired quotes.

    No probability or odds is synthesized if a required feature or current quote
    is absent. Outputs never change production authority fields.
    """
    import numpy as np
    if capture_model_origins is None:
        capture_model_origins=(os.getenv('NCAAF_V55_R5_CAPTURE_MODEL_ORIGINS','0')=='1')
    if capture_model_origins and storage_client is None:
        from google.cloud import storage
        storage_client=storage.Client(project='sharplogger')
    now=now or datetime.now(timezone.utc)
    if now.tzinfo is None:raise ValueError('NAIVE_NOW')
    r14_capture_recipe_audit={'status':'NOT_REQUESTED'};r14_capture_recipe_models={}
    if capture_model_origins and storage_client is not None:
        try:
            import gzip
            candidate,r14_capture_recipe_audit=_v55_r14_recipe_manifest(storage_client,os.getenv('MODEL_BUCKET','sharp-models'),manifest)
            export=(candidate.get('full_history_score_research') or {}).get('seven_brain_game_audit') or {}
            if export.get('schema')=='V55_SEVEN_BRAIN_GAME_INPUT_AUDIT_R11':
                ref=s(export.get('uri'));receipt=export.get('transport_verification') or {}
                if not ref.startswith('gs://') or not receipt.get('verified'):raise ValueError('R14_OOF_EXPORT_RECEIPT_REQUIRED')
                b,k=ref[5:].split('/',1);raw=storage_client.bucket(b).blob(k).download_as_bytes()
                if hashlib.sha256(raw).hexdigest()!=receipt.get('sha256'):raise ValueError('R14_OOF_EXPORT_CHECKSUM_MISMATCH')
                _,r14_capture_recipe_models,issues=_v55_r11_validate_recipe_export(candidate,csv.DictReader(io.StringIO(gzip.decompress(raw).decode('utf-8-sig'))))
                r14_capture_recipe_audit.update(verified_models=sorted(r14_capture_recipe_models),validation_issues=issues)
        except Exception as exc:r14_capture_recipe_audit={'status':'HOLD_R14_RECIPE_CAPTURE_LINK','error':type(exc).__name__+':'+str(exc)[:180]};r14_capture_recipe_models={}
    r26g_capture_estimator_scope={};r26g_in_memory_scope={}
    if capture_model_origins and storage_client is not None:
        r26g_capture_estimator_scope=_v55_r26g_read_estimator_scope(storage_client,os.getenv('MODEL_BUCKET','sharp-models'),manifest,r14_capture_recipe_models)
    by_id={str(r.get('game_id') or r.get('Game_ID')):r for r in inputs if isinstance(r,dict)}
    # The input may contain one quote claiming paired_source_verified without
    # its other side. Accept only genuinely same-book paired line/odds rows.
    quotes,quote_holds=v55_validate_shadow_quote_pairs(quotes)
    oldest_by_pair={}
    for q in quotes:
        key=(q['game_id'],q['market'],q['book'])
        oldest=clock(q.get('oldest_pair_quote_observed_at_utc')) or clock(q['quote_observed_at_utc'])
        oldest_by_pair[key]=min(oldest,oldest_by_pair.get(key,oldest))
    current_market_by_game=v55_live_market_rich_quote_features(quotes,now=now)
    models=dict(models); shared_artifact_audit={}; shared_pt_audit={'status':'NOT_REQUESTED','bet_authority':0}; shared_pt=[]
    if storage_client is not None:
        import joblib
        for name in ('MARKET_RICH_spreads','MARKET_RICH_totals','MARKET_RICH_h2h'):
            ref=(manifest.get('artifacts') or {}).get(name) or {}
            try:
                uri=s(ref.get('uri')); expected=s(ref.get('sha256'))
                if not uri.startswith('gs://') or len(expected)!=64:raise ValueError('PINNED_MARKET_ARTIFACT_ABSENT')
                b,k=uri[5:].split('/',1); raw=storage_client.bucket(b).blob(k).download_as_bytes()
                if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('MARKET_ARTIFACT_HASH_MISMATCH')
                spec=joblib.load(io.BytesIO(raw))
                spec=_v55_r20_market_artifact_contract(spec,ref,manifest,name)
                models[name]=spec;shared_artifact_audit[name]={'status':'PASS_HASH_SCHEMA_SHADOW','sha256':expected,'uri':uri,'feature_vintage_certified':False,'production_authority':0}
            except Exception as exc:
                models.pop(name,None);shared_artifact_audit[name]={'status':'HOLD','error':type(exc).__name__+':'+str(exc)[:180]}
    if capture_model_origins and storage_client is not None and not defer_history:
        try:
            shared_pt,shared_pt_audit=_v55_r18_pt_producer(inputs,quotes,storage_client,os.getenv('MODEL_BUCKET','sharp-models'),at=datetime.now(timezone.utc))
            signals=list(signals)+shared_pt
        except Exception as exc:shared_pt_audit={'status':'HOLD_PT_PRODUCER','error':type(exc).__name__+':'+str(exc)[:200],'bet_authority':0}
    signal_counts=defaultdict(set)
    directional_counts=Counter()
    # Exact accepted event kickoff by game. Do not attribute stale, fabricated
    # or postgame expert evidence to the live prospective shadow.
    kickoffs={str(q['game_id']):clock(q.get('kickoff_utc')) for q in quotes}
    market_prices={(s(q.get('game_id')),market(q.get('market')),s(q.get('side')).upper(),s(q.get('book')).lower(),
                    num(q.get('line')),num(q.get('odds')),clock(q.get('quote_observed_at_utc')))
                   for q in quotes}
    signal_holds=Counter()
    for ev in signals:
        if not isinstance(ev,dict):continue
        if ev.get('producer')==V55_RECOVERED_MARKET_PRODUCER or ev.get('r18_unqualified_reference') is True:
            continue
        key=str(ev.get('game_id') or ev.get('Game_ID') or '')
        fam=family(ev.get('source_family') or ev.get('Source_Family'))
        signal_time=clock(ev.get('signal_observed_at_utc') or ev.get('Signal_Observed_At_UTC'))
        kickoff=kickoffs.get(key)
        if not key or not kickoff or not signal_time or not signal_time<=now<kickoff:
            signal_holds['NO_VERIFIABLE_CURRENT_PREGAME_EXPERT_CAPTURE']+=1;continue
        if not truth(ev.get('direction_verified')):
            signal_holds['EXPERT_DIRECTION_NOT_VERIFIED']+=1;continue
        # Original captures must have provenance. A source adapter may use
        # 'source_capture_ref', while the immutable GCS writer uses
        # 'signal_capture_ref'. A bare direction_verified flag is insufficient.
        if not (s(ev.get('signal_capture_ref')) or s(ev.get('source_capture_ref'))):
            signal_holds['EXPERT_ORIGINAL_CAPTURE_PROVENANCE_MISSING']+=1;continue
        if ev.get('producer')==V55_LIBRARY_MINER_PRODUCER:
            quoted=clock(ev.get('quote_observed_at_utc'))
            price=(key,market(ev.get('market')),s(ev.get('side')).upper(),s(ev.get('book')).lower(),
                   num(ev.get('line')),num(ev.get('odds')),quoted)
            if not (quoted and quoted<=signal_time and
                    clock(ev.get('kickoff_utc'))==kickoff and price in market_prices):
                signal_holds['RECOVERED_SIGNAL_QUOTE_NO_LONGER_CURRENT']+=1;continue
        if fam in ('CORE','STAT','SYSTEM_MINER','BIG_AL','PATHI','PREDICTION_TRACKER','MARKET_RICH'):
            signal_counts[key].add(fam)
        mkt=market(ev.get('market') or ev.get('Market'))
        side=str(ev.get('side') or ev.get('Side') or '').upper()
        if (key and fam in _V55_FH_FAMILIES and mkt in ('spreads','h2h','totals')
                and side in (('OVER','UNDER') if mkt=='totals' else ('HOME','AWAY'))):
            # A duplicated system-id must not count twice as independent support.
            ident=str(ev.get('system_id') or ev.get('System_ID') or '').strip()
            if not ident:
                signal_holds['EXPERT_MISSING_UNIQUE_SYSTEM_ID']+=1;continue
            directional_counts[(key,mkt,side,fam,ident)]=1
    result=[];holds=Counter(quote_holds);holds.update(signal_holds);records=[];model_capture_rows=[]
    model_family_audit={f:Counter() for f in ('CORE','STAT','COMBINED')}
    market_only_records=[]
    for q in quotes:
        gid=str(q.get('game_id') or '')
        qt=clock(q.get('quote_observed_at_utc')); kickoff=clock(q.get('kickoff_utc'))
        if not qt or not kickoff or not qt<=now<kickoff:
            holds['MARKET_QUOTE_CHRONOLOGY_INVALID']+=1;continue
        market_per,market_events=_v55_r18_market_quote_inference(models,manifest,q,current_market_by_game.get(gid,{}),
            capture=capture_model_origins,observed=datetime.now(timezone.utc) if capture_model_origins else now,holds=holds)
        model_capture_rows.extend(market_events)
        if market_per:
            market_only_records.append({'game_id':gid,'market':q['market'],'side':q['side'],'book':q['book'],
                'quote_observed_at_utc':qt.isoformat(),'kickoff_utc':kickoff.isoformat(),
                'quoted_line':q.get('line'),'quoted_odds':q.get('odds'),'models':market_per,
                'expert_first_without_core_value':False,'expert_origin_families':[],
                'market_only_inference':True,'status':'SHADOW_NOT_AUTHORIZED','bet_authority':0})
        r=by_id.get(gid)
        if not r:holds['NO_EXACT_LIVE_FEATURE_GAME_ID']+=1;continue
        try:
            kick=datetime.fromisoformat(str(q['kickoff_utc']).replace('Z','+00:00'))
            asof=datetime.fromisoformat(str(r['feature_asof_utc']).replace('Z','+00:00'))
            quoted=datetime.fromisoformat(str(q['quote_observed_at_utc']).replace('Z','+00:00'))
            if any(t.tzinfo is None for t in (kick,asof,quoted)) or not asof<=now<kick or not quoted<=now<kick:
                holds['FEATURE_OR_QUOTE_CHRONOLOGY_INVALID']+=1;continue
        except (ValueError,TypeError,KeyError):holds['MISSING_VERIFIABLE_FEATURE_TIME']+=1;continue
        raw=r.get('core_features')
        if not isinstance(raw,dict):holds['NO_EXPLICIT_FEATURE_SCHEMA']+=1;continue
        raw=dict(raw)
        # Stage2/V6 expert counts are explicit in training. For live records,
        # construct the same *capped directional difference* from the captured
        # seven-brain signal stream; never use historical signals for new games.
        for mkt in ('spreads','h2h','totals'):
            left,right=('OVER','UNDER') if mkt=='totals' else ('HOME','AWAY')
            for fam in _V55_FH_FAMILIES:
                nleft=len({ident for (game,market,side,family,ident) in directional_counts
                           if (game,market,side,family)==(gid,mkt,left,fam)})
                nright=len({ident for (game,market,side,family,ident) in directional_counts
                            if (game,market,side,family)==(gid,mkt,right,fam)})
                prefix='EVIDENCE_'+mkt+'_'+fam
                raw[prefix+'_NET']=(float(min(3,nleft)-min(3,nright))
                                    if nleft+nright else float('nan'))
                # Exact parity with the full-history frozen-brain representation.
                # Zero recorded events is UNKNOWN source coverage, not a
                # source-certified NO_FIRE. The stacked research model uses
                # explicit NaN for direction when nothing was recorded.
                raw[prefix+'_RECORDED_FIRE']=(1.0 if nleft+nright else float('nan'))
                raw[prefix+'_OPPOSING_FIRE']=float(bool(nleft and nright)) if nleft+nright else float('nan')
                raw[prefix+'_LOG_FIRE_IMBALANCE']=(float(math.log1p(nleft)-math.log1p(nright))
                                                    if nleft+nright else float('nan'))
                raw[prefix+'_LOG_FIRE_VOLUME']=(float(math.log1p(nleft+nright))
                                                 if nleft+nright else float('nan'))
            nets=[raw['EVIDENCE_'+mkt+'_'+fam+'_NET'] for fam in _V55_FH_FAMILIES]
            known=[v for v in nets if math.isfinite(v)]
            for field,value in (('SUPPORT_HOME',sum(v>0 for v in known)),
                                ('SUPPORT_AWAY',sum(v<0 for v in known)),
                                ('CONFLICT',int(any(v>0 for v in known) and any(v<0 for v in known))),
                                ('INDEPENDENT_FAMILIES',sum(v!=0 for v in known))):
                raw['CONFLUENCE_'+mkt+'_'+field]=(float(value) if known else float('nan'))
        # Market Rich: populate only verifiable AS-OF pregame quotes using
        # historical HOME/OVER feature orientation and bookmaker means.
        # Opening/movement remain unknown when no same-book opener exists.
        # This is numeric market context, not a manufactured brain firing.
        live_market=current_market_by_game.get(gid,{})
        for field,value in live_market.items():
            if field not in ('MARKET_SNAPSHOT_COUNT','MARKET_H2H_HOME_PRICE'):
                raw[field]=value
        raw['MARKET_SNAPSHOT_COUNT']=float('nan')
        raw['MARKET_H2H_HOME_PRICE']=float('nan')
        raw['MARKET_RICH_HIST_PRESENT']=(1.0 if any(
            math.isfinite(_v55_fh_finite(raw.get(k)))
            for k in ('MARKET_SPREAD_LATEST','MARKET_TOTAL_LATEST'))
            else float('nan'))
        for col in ('MARKET_SPREAD_OPEN','MARKET_SPREAD_LATEST','MARKET_SPREAD_MOVE',
                    'MARKET_TOTAL_OPEN','MARKET_TOTAL_LATEST','MARKET_TOTAL_MOVE',
                    'MARKET_H2H_HOME_PRICE','MARKET_SPREAD_BOOKS',
                    'MARKET_TOTAL_BOOKS','MARKET_SNAPSHOT_COUNT'):
            raw.setdefault(col,float('nan'))
        # The historical combined schema includes named expert-context and
        # Market Rich feature columns that the forward CFBD source does not
        # contain. Explicitly represent unavailable input as NaN, NOT a 0
        # (which would falsely claim a verified no-fire). Never invent signals.
        # Model inference can run in shadow and disclose missing evidence.
        missing_context=set()
        for model_name in ('FULL_COMBINED_margin','FULL_COMBINED_total'):
            spec=models.get(model_name)
            if spec:
                for field in spec.get('features',[]):
                    if field not in raw:
                        if field.startswith('CFBD_DIFF_'):
                            holds['MISSING_REQUIRED_CFBD_PRIOR_FIELD']+=1
                        else:
                            raw[field]=float('nan');missing_context.add(field)
        if missing_context:holds['SHADOW_UNKNOWN_EXPERT_CONTEXT_COLUMNS']+=len(missing_context)
        target=str(q.get('market') or '')
        if target not in ('spreads','h2h','totals'):continue
        model_target='total' if target=='totals' else 'margin'
        per=dict(market_per)
        independent_base_point={}
        for brain in ('CORE','STAT','COMBINED'):
            name=f'FULL_{brain}_{model_target}';spec=models.get(name)
            if spec is None:
                model_family_audit[brain]['artifact_missing']+=1;continue
            model_family_audit[brain]['attempted_quote_sides']+=1
            cols=spec['features']
            # Exact parity: missing columns != zero, and all numeric nonfinite
            # source values are preserved as explicitly present NaN only.
            if any(k not in raw for k in cols):
                holds['FEATURE_SCHEMA_PARITY_MISSING_COLUMNS']+=1;model_family_audit[brain]['missing_schema']+=1;continue
            x=np.asarray([[_v55_fh_finite(raw[k]) for k in cols]],float)
            if not np.isfinite(x).any():
                holds['NO_NUMERIC_LIVE_FEATURES']+=1;model_family_audit[brain]['missing_numeric_features']+=1;continue
            try:
                p=float(spec['model'].predict(x)[0]);sigma=_v55_fh_finite(spec.get('residual_sigma'))
                if not math.isfinite(p):raise ValueError('NONFINITE_FORECAST')
            except Exception:
                model_family_audit[brain]['prediction_error']+=1;continue
            model_family_audit[brain]['point_forecasts']+=1
            # Independent stack needs point forecasts, not CORE/STAT's own
            # Gaussian residual calibrators. Missing base sigma should not
            # veto an otherwise valid stacked research observation.
            if brain in ('CORE','STAT') and model_target=='margin':
                independent_base_point[brain]=p
            if not math.isfinite(sigma) or sigma<=0:holds['MISSING_OOF_RESIDUAL_CALIBRATION']+=1;continue
            line=_v55_fh_finite(q.get('line'))
            if target=='spreads':threshold=-line if str(q.get('side')).upper()=='HOME' else line
            elif target=='h2h':threshold=0
            else:threshold=line
            if not math.isfinite(threshold):holds['NO_CURRENT_MARKET_LINE']+=1;continue
            p_over=NormalDist(mu=p,sigma=sigma).cdf(threshold)
            higher=1-p_over
            side=str(q.get('side') or '').upper()
            probability=(higher if side in ('HOME','OVER') else p_over)
            if target=='spreads' and side=='AWAY':probability=1-higher
            if target=='h2h' and side=='AWAY':probability=1-higher
            # ML price-screening only. Never turn this expected value into
            # authority without independent OOS proof, source capture and a
            # qualified ROI/EV contract. Prices are the exact current quote.
            net=profit(q.get('odds'))
            estimated_ev=(probability*net-(1-probability)) if net is not None else None
            empirical=v55_shadow_residual_cdf_probability(p,threshold,spec.get('residual_cdf_shadow'))
            if empirical is not None:
                if side in ('AWAY','UNDER'):empirical=1.-empirical
                gaussian=1-NormalDist(mu=p,sigma=sigma).cdf(threshold)
                weight=float(spec['residual_cdf_shadow'].get('gaussian_shrink_weight',0.25))
                hybrid=(1.-weight)*empirical+weight*(gaussian if side in ('HOME','OVER') else 1.-gaussian)
                # H2H and totals likewise use the exact priced side. These
                # variants are diagnostics until independently validated.
            else:hybrid=None
            per[brain]={'predicted_home_margin_or_total':round(p,5),
                        'shadow_probability':round(probability,6),
                        'shadow_ev_per_unit':round(estimated_ev,6) if estimated_ev is not None else None,
                        'positive_ev_shadow':estimated_ev is not None and estimated_ev>0,
                        'sigma':sigma,
                        'research_residual_cdf_probability':round(hybrid,6) if hybrid is not None else None,
                        'research_residual_cdf_ev_per_unit':round(hybrid*net-(1-hybrid),6) if hybrid is not None and net is not None else None,
                        'research_calibration_status':'OOF_RESIDUAL_DISTRIBUTION_SHADOW_NOT_ATS_CERTIFIED' if hybrid is not None else 'NO_RESIDUAL_CDF_ARTIFACT'}
            streak_dependency=any('Conference_Game_Streak_Prior' in f for f in cols)
            if streak_dependency and brain in ('CORE','STAT') and _v55_r26g_invariant_model_record(r26g_capture_estimator_scope.get(name),r14_capture_recipe_models.get(name)):
                # Confirm that the estimator actually used for scoring also has
                # the same verified recipe and structural non-use. Fail closed.
                try:
                    current=_v55_r26g_estimator_streak_scope(spec,cols,r14_capture_recipe_models[name]['recipe_sha256']) if name not in r26g_in_memory_scope else r26g_in_memory_scope[name]
                    r26g_in_memory_scope[name]=current
                    if current['status']=='PASS_R26G_FINAL_ESTIMATOR_STREAK_INVARIANT' and current['tree_structure_sha256']==r26g_capture_estimator_scope[name]['tree_structure_sha256']:
                        streak_dependency=False
                        per[brain]['r26g_feature_parity']='PASS_R26G_FINAL_ESTIMATOR_STREAK_INVARIANT'
                except Exception:
                    pass
            if streak_dependency:
                per[brain]['r26f_feature_parity']='HOLD_LEGACY_STREAK_MODEL_REQUIRES_TARGETED_REPAIR'
                per[brain]['r26f_live_streak_contract']=r.get('r26f_conference_streak_snapshot','UNVERIFIED')
                model_family_audit[brain]['r26f_streak_dependent_shadow_scores']+=1
            if capture_model_origins and brain in ('CORE','STAT') and streak_dependency:
                holds['R26F_AFFECTED_MODEL_ORIGINAL_CAPTURE_WITHHELD']+=1
            if capture_model_origins and brain in ('CORE','STAT') and not streak_dependency:
                holds['R13_MODEL_CAPTURE_POINT_DIRECTION_EVALUATIONS']+=1
                if estimated_ev is not None and estimated_ev>0:
                    holds['R5_MODEL_CAPTURE_POSITIVE_EV_PROPOSALS']+=1
                point_edge=(p-threshold)*(1 if side in ('HOME','OVER') else -1)
                art=(manifest.get('artifacts') or {}).get(name) or {};model_sha=s(art.get('sha256'))
                # This is the actual new forward observation, not an assertion
                # that untimestamped historical CFBD rows were captured then.
                if (point_edge>1e-7 and len(model_sha)==64 and list(art.get('features') or [])==list(cols)
                        and r.get('source')=='EXISTING_CFBD_MINER_PREKICK_PRIORS_READ_TIME_SHADOW'
                        and s(r.get('cfbd_game_id')) and s(r.get('identity_match_method'))
                        and clock(r.get('feature_read_at_utc')) and clock(r.get('feature_read_at_utc'))<=now
                        and clock(r.get('verified_sportsbook_kickoff_utc'))==kick):
                    vals=[num(v) for v in x[0]];input_sha=sha((list(cols),vals))
                    definition=sha((V55_R4_MODEL_PRODUCER,name,model_sha,sha(list(cols)),target,'POINT_DIRECTION'))
                    evaluated=datetime.now(timezone.utc)
                    holds['R5_MODEL_CAPTURE_FEATURE_CONTRACT_PASS']+=1
                    if quoted<=evaluated<kick and timedelta(0)<=evaluated-oldest_by_pair[(q['game_id'],q['market'],q['book'])]<=V55_EXECUTION_QUOTE_MAX_AGE:
                        event={k:q[k] for k in ('game_id','market','side','book','line','odds','quote_observed_at_utc','kickoff_utc')}
                        event.update(source_family=brain,system_id='OOF_TOTAL_DIRECTION_V1' if target=='totals' else 'OOF_MARGIN_DIRECTION_V1',
                            evidence_family_key='CFBD_CORE_STAT_SHARED_MODELS',independence_group='CFBD_CORE_STAT_SHARED_MODELS',
                            frozen_definition_sha256=definition,model_artifact_sha256=model_sha,model_feature_schema=list(cols),model_input_values=vals,
                            model_recipe_sha256=(r14_capture_recipe_models.get(name) or {}).get('recipe_sha256') or art.get('recipe_sha256'),
                            model_input_sha256=input_sha,model_artifact_name=name,feature_read_at_utc=r['feature_read_at_utc'],
                            signal_observed_at_utc=evaluated.isoformat(),predicted_home_margin_or_total=p,forecast_probability=probability,
                            producer=V55_R4_MODEL_PRODUCER,direction_verified=True,original_event_created_prospectively=True,
                            prospective_evaluation_after_quote=True,qualification_level='HISTORICAL_SCREEN_ONLY',bet_authority=0,
                            quote_capture_ref=q.get('quote_capture_ref') or 'bq://sharplogger.sharp_data.moves_with_features_merged#'+sha(_v55_r4_quote_key(q)))
                        event['capture_id']=sha((definition,input_sha,_v55_r4_quote_key(q),event['signal_observed_at_utc']))
                        model_capture_rows.append(event)
                    else:holds['R5_MODEL_CAPTURE_QUOTE_CHRONOLOGY_HOLD']+=1
                else:holds['R5_MODEL_CAPTURE_POINT_OR_FEATURE_CONTRACT_HOLD']+=1
        # Independent CORE/STAT OOF-trained stack. This additional model was
        # fit on earlier-season base OOF predictions, not overlapping raw CORE
        # features. All specialist data and Market Rich are optional. It is
        # evaluated ONLY as a live shadow against the exact current quote.
        # The signed/OOS authority gate above remains completely unchanged.
        stack=models.get('FULL_STACKED_margin') if target=='spreads' else None
        if stack is not None:
            if 'CORE' not in independent_base_point or 'STAT' not in independent_base_point:
                holds['STACK_BASE_CORE_STAT_SCORE_MISSING']+=1
            else:
                c=float(independent_base_point['CORE'])
                st=float(independent_base_point['STAT'])
                stack_input=dict(raw)
                stack_input['STACK_CORE_MARGIN_OOF']=c
                stack_input['STACK_STAT_MARGIN_OOF']=st
                stack_input['STACK_CORE_STAT_DIFFERENCE']=c-st
                for fam in _V55_FH_FAMILIES:
                    prefix='EVIDENCE_spreads_'+fam
                    if stack_input.get(prefix+'_RECORDED_FIRE')!=1.:
                        for suffix in ('_NET','_LOG_FIRE_IMBALANCE','_LOG_FIRE_VOLUME'):
                            stack_input[prefix+suffix]=float('nan')
                if raw.get('MARKET_RICH_HIST_PRESENT')!=1.:
                    for field in ('MARKET_SPREAD_OPEN','MARKET_SPREAD_LATEST','MARKET_SPREAD_MOVE',
                                  'MARKET_TOTAL_OPEN','MARKET_TOTAL_LATEST','MARKET_TOTAL_MOVE',
                                  'MARKET_H2H_HOME_PRICE','MARKET_SPREAD_BOOKS',
                                  'MARKET_TOTAL_BOOKS','MARKET_SNAPSHOT_COUNT'):
                        stack_input[field]=float('nan')
                stack_fields=list(stack['features'])
                if any(f not in stack_input for f in stack_fields):
                    holds['STACK_FEATURE_SCHEMA_PARITY_MISSING_COLUMNS']+=1
                else:
                    arr=np.asarray([[_v55_fh_finite(stack_input[f]) for f in stack_fields]],float)
                    if np.isfinite(arr).any():
                        predicted=float(stack['model'].predict(arr)[0])
                        sigma=_v55_fh_finite(stack.get('residual_sigma'))
                        qline=_v55_fh_finite(q.get('line'))
                        if math.isfinite(sigma) and sigma>0 and math.isfinite(qline):
                            side=str(q.get('side') or '').upper()
                            home_p=1-NormalDist(mu=predicted,sigma=sigma).cdf(-qline if side=='HOME' else qline)
                            # For AWAY quote qline is already AWAY-oriented.
                            # Away cover = P(home margin < away line).
                            p_side=home_p if side=='HOME' else 1-home_p
                            gain=profit(q.get('odds'))
                            edge=p_side*gain-(1-p_side) if gain is not None else None
                            ep=v55_shadow_residual_cdf_probability(predicted,(-qline if side=='HOME' else qline),
                                                                      stack.get('residual_cdf_shadow'))
                            if ep is not None:
                                if side=='AWAY':ep=1.-ep
                                wt=float(stack['residual_cdf_shadow'].get('gaussian_shrink_weight',0.25))
                                ep=(1.-wt)*ep+wt*p_side
                            per['STACKED']={'predicted_home_margin_or_total':round(predicted,5),
                                'shadow_probability':round(p_side,6),
                                'shadow_ev_per_unit':round(edge,6) if edge is not None else None,
                                'positive_ev_shadow':edge is not None and edge>0,
                                'sigma':sigma,'independent_oof_stack':True,
                                'research_residual_cdf_probability':round(ep,6) if ep is not None else None,
                                'research_residual_cdf_ev_per_unit':round(ep*gain-(1-ep),6) if ep is not None and gain is not None else None,
                                'research_calibration_status':'OOF_RESIDUAL_DISTRIBUTION_SHADOW_NOT_ATS_CERTIFIED' if ep is not None else 'NO_RESIDUAL_CDF_ARTIFACT',
                                'bet_authority':0}
                        else:holds['STACK_MISSING_VERIFIED_LINE_OR_OOF_SIGMA']+=1
                    else:holds['STACK_NO_NUMERIC_LIVE_FEATURES']+=1
        if per:
            # Current-book break-even probability, not a fictitious -110.
            # Source-specific expert origination is allowed to disagree with
            # CORE; never turn this descriptive conflict into automatic BET.
            net=profit(q.get('odds'))
            fair_break_even=1./(1.+net) if net is not None else None
            side=str(q.get('side') or '').upper()
            expert_origins=[]
            for fam in _V55_FH_FAMILIES:
                if any(k[0]==gid and k[1]==target and k[2]==side and k[3]==fam
                       for k in directional_counts):expert_origins.append(fam)
            core_prob=(per.get('CORE') or {}).get('shadow_probability')
            expert_first=bool(expert_origins and (core_prob is None or core_prob<=fair_break_even))
            oldest=oldest_by_pair[(q['game_id'],q['market'],q['book'])]
            records.append({'game_id':gid,'market':target,'side':q.get('side'), 'book':q.get('book'),
                            'quote_observed_at_utc':quoted.isoformat(),'kickoff_utc':q['kickoff_utc'],
                            'oldest_pair_quote_observed_at_utc':oldest.isoformat(),
                            'quoted_line':q.get('line'),'quoted_odds':q.get('odds'),
                            'quote_break_even_probability':round(fair_break_even,6) if fair_break_even is not None else None,
                            'expert_origin_families':sorted(expert_origins),
                            'expert_first_without_core_value':expert_first,
                            'expert_origin_is_descriptive_not_certified':True,
                            'price_comparison_contract':'EXACT_BOOK_SIDE_LINE_ODDS_AND_OBSERVATION',
                            'quote_age_minutes':round((now-quoted).total_seconds()/60.0,2),
                            'shadow_price_status':('REFERENCE_QUOTE_NOT_EXECUTABLE__OVER_24_HOURS'
                                                   if now-oldest>V55_EXECUTION_QUOTE_MAX_AGE
                                                   else 'REFERENCE_QUOTE_WITHIN_24_HOURS__NO_AUTHORITY'),
                            'models':per,
                            'combined_model_sha256':(manifest.get('artifacts') or {}).get('FULL_COMBINED_'+model_target,{}).get('sha256'),
                            'stacked_model_sha256':(manifest.get('artifacts') or {}).get('FULL_STACKED_margin',{}).get('sha256') if target=='spreads' else None,
                            'stacked_feature_schema_sha256':sha((manifest.get('artifacts') or {}).get('FULL_STACKED_margin',{}).get('features',[])) if target=='spreads' else None,
                            'combined_feature_schema_sha256':sha((manifest.get('artifacts') or {}).get('FULL_COMBINED_'+model_target,{}).get('features',[])),
                            'missing_context_feature_count':len(missing_context),
                            'verified_live_market_rich_fields':sorted(k for k,v in live_market.items()
                                if math.isfinite(_v55_fh_finite(v))),
                            'evidence_capture_complete':bool(signal_counts.get(gid)),
                            'feature_original_capture_certified':r.get('original_feature_capture_verified') is True,
                            'brain_signal_families':sorted(signal_counts.get(gid,set())),
                            'status':'SHADOW_NOT_AUTHORIZED','bet_authority':0})
    # Keep the ordinary full record when available; otherwise publish the
    # independent market result instead of dropping it with the CFBD row.
    existing={(r['game_id'],r['market'],r['side'],r['book']) for r in records}
    records.extend(r for r in market_only_records if (r['game_id'],r['market'],r['side'],r['book']) not in existing)
    model_origins=[]
    for record in records:
        for fam in ('CORE','STAT'):
            model=record['models'].get(fam) or {}
            ev=num(model.get('shadow_ev_per_unit'));prob=num(model.get('shadow_probability'))
            if ev is None or prob is None or ev<=0:continue
            model_origins.append({k:record[k] for k in ('game_id','market','side','book','quote_observed_at_utc','kickoff_utc','quoted_line','quoted_odds','quote_age_minutes') } |
                {'source_family':fam,'probability':prob,'estimated_ev_per_unit':ev,
                 'predicted_home_margin_or_total':model.get('predicted_home_margin_or_total'),
                 'existing_expert_families':record['expert_origin_families'],
                 'source_is_model_forecast_not_frozen_directional_rule':True,
                 'research_only':True,'bet_authority':0})
    model_capture_audit={'status':'NO_NEW_MODEL_CAPTURE_REQUESTED','captured':0};captured=[]
    if capture_model_origins:
        try:
            if storage_client is None:raise ValueError('MODEL_CAPTURE_REQUIRES_VERIFIED_STORAGE_CLIENT')
            at=datetime.now(timezone.utc)
            model_capture_rows=[e for e in model_capture_rows if clock(e['signal_observed_at_utc'])<=at<clock(e['kickoff_utc'])]
            captured,model_capture_audit=persist_v55_prospective_events(model_capture_rows,storage_client,
                os.getenv('MODEL_BUCKET','sharp-models'),now=at)
        except Exception as exc:model_capture_audit={'status':'HOLD_ORIGINAL_MODEL_CAPTURE_FAILED','captured':0,'error':type(exc).__name__+':'+str(exc)[:180]}
    model_capture_audit['r19_shared_pt_producer']=shared_pt_audit
    model_capture_audit['r19_market_artifacts']=shared_artifact_audit
    captured=list(captured)+shared_pt
    model_capture_audit['r14_recipe_manifest_recovery']=r14_capture_recipe_audit
    model_capture_audit['r26g_estimator_scope']=r26g_capture_estimator_scope
    model_capture_audit['attempted']=bool(capture_model_origins)
    model_capture_audit['by_family']=dict(Counter(e.get('source_family') for e in captured))
    model_capture_audit['contract_counts']={k:v for k,v in holds.items() if k.startswith(('R5_MODEL_CAPTURE_','R13_MODEL_CAPTURE_'))}
    model_capture_audit['by_family_evaluation']={f:dict(c) for f,c in model_family_audit.items()}
    # The legacy train_job audit counts its inputs before this function. Return
    # authoritative post-producer counts, and annotate exact quote-level board
    # records, without feeding unqualified reference events to trained models.
    reconcile_at=datetime.now(timezone.utc) if capture_model_origins else now
    combined_events,post_capture=v55_reconcile_seven_brain_captures(list(signals)+captured,now=reconcile_at)
    exact_quotes={(_v55_r4_quote_key(q),clock(q.get('kickoff_utc'))):q for q in quotes}
    exact_by_key=defaultdict(set); exact_counts=Counter()
    for e in combined_events:
        key=(_v55_r4_quote_key(e),clock(e.get('kickoff_utc')))
        if key not in exact_quotes:continue
        fam=family(e.get('source_family'))
        if e.get('producer')==V55_RECOVERED_MARKET_PRODUCER:continue
        if e.get('r18_unqualified_reference') is True and not _v55_r20_reference_capture_valid(e):continue
        exact_by_key[key].add(fam);exact_counts[fam]+=1
    for record in records:
        key=(_v55_r4_quote_key(record,proposal=True),clock(record.get('kickoff_utc')))
        record['r20_exact_current_capture_families']=sorted(exact_by_key.get(key,set()))
        record['brain_signal_families']=sorted(set(record.get('brain_signal_families',[]))|exact_by_key.get(key,set()))
    post_capture['exact_current_capture_counts']=dict(exact_counts)
    post_capture['exact_current_quote_sides_by_family']={f:sum(f in fs for fs in exact_by_key.values()) for f in sorted(BRAINS)}
    post_capture['reference_capture_is_not_qualification']=True
    post_capture['legacy_outer_counts_may_precede_producers']=True
    post_capture['all_combinations']=seven_brain_live_combination_audit([e for e in combined_events if (_v55_r4_quote_key(e),clock(e.get('kickoff_utc'))) in exact_quotes])
    saved_history={'status':'DEFERRED_TO_FINAL_RECONCILED_BOARD','bet_authority':0}
    if not defer_history:
        try:
            saved_history=v55_saved_history_live_research(combined_events,model_origins,verified_quotes=quotes,boards=inputs,
                storage_client=storage_client,now=datetime.now(timezone.utc) if capture_model_origins else now,active_manifest=manifest)
        except Exception as exc:
            saved_history={'status':'HOLD_SAVED_HISTORICAL_LIBRARY','error':type(exc).__name__+':'+str(exc)[:240],'bet_authority':0}
    research_publication={'status':'NOT_REQUESTED','bet_authority':0}
    if not defer_history and os.getenv('NCAAF_V55_R21_PUBLISH_RESEARCH_BOARD','0')=='1':
        try:
            research_publication=_v55_r21_publish_from_completed_score(inputs,quotes,combined_events,saved_history,
                {'scored_market_sides':len(records),'scored_games':len({r['game_id'] for r in records}),
                 'r20_final_seven_brain_reconciliation':post_capture,'records':records},now=datetime.now(timezone.utc))
        except Exception as exc:
            research_publication={'status':'HOLD_R21_RESEARCH_BOARD_PUBLICATION','error':type(exc).__name__+':'+str(exc)[:500],'bet_authority':0}
        print('[NCAAF-V55-R21-RESEARCH-BOARD] '+json.dumps(research_publication,sort_keys=True,default=str))
    expert_first_rows=sum(bool(r['expert_first_without_core_value']) for r in records)
    paired_games={(r['game_id'],r['market'],r['book']) for r in records}
    return {'status':'SHADOW_SCORED' if records else 'HOLD_LIVE_SCORING_INPUTS',
            'valid_same_book_market_pairs':len(paired_games),
            'expert_first_shadow_sides':expert_first_rows,
            'live_probability_policy':'GAUSSIAN_AUTHORITY_PATH_UNCHANGED__RESIDUAL_CDF_RESEARCH_PARALLEL',
            'scored_market_sides':len(records),'scored_games':len(set(r['game_id'] for r in records)),
            'holds':dict(holds),'records':records,'bet_authority':0,
            'saved_historical_direction_research':saved_history,
            'r4_prospective_model_capture':model_capture_audit,
            'r20_final_seven_brain_reconciliation':post_capture,
            'r21_research_board_publication':research_publication,
            '_r10_captured_model_events':captured,
            'model_directional_shadow_candidates':model_origins,
            'model_directional_shadow_counts':dict(Counter(c['source_family'] for c in model_origins)),
            'model_directional_shadow_policy':'POSITIVE_MODEL_EV_RESEARCH_ONLY_NOT_ORIGINAL_RULE_CAPTURE'}

# END INLINED FULL-HISTORY SCORER


# === V5.5 VERIFIED SOURCE DISCOVERY AND GUARDED ACTIVATION ===
# Kept in the existing backend: no additional application Python module.
# Run: python3 ncaaf_v55_backend.py activate --auto-source [--apply-shadow]
# Default backend CLI and production scanner refresh remain unchanged.
import re, subprocess, tempfile

_ACTIVATION_PROJECT='sharplogger'
_ACTIVATION_DEFAULT_REGISTRY='gs://sharp-models/research/ncaaf/v55/two_engine_roi/current_registry.json'
_ACTIVATION_REQUIRED_FIELDS={'game_id','market','side','source_family','signal_observed_at_utc','kickoff_utc'}
_ACTIVATION_EVIDENCE_FIELDS={'quote_observed_at_utc','direction_verified','system_id','evidence_family_key','frozen_definition_sha256'}
_ACTIVATION_CAPTURE_FIELDS={'signal_capture_ref','source_capture_ref','original_capture_id'}


def activation_discover(client):
    sql='SELECT table_name, column_name FROM `sharplogger.sharp_data.INFORMATION_SCHEMA.COLUMNS` ORDER BY table_name,column_name'
    schemas=defaultdict(set)
    for row in client.query(sql).result():
        x=dict(row.items())
        schemas[x['table_name']].add(x['column_name'])
    potential=[]
    for name,fields in schemas.items():
        if 'ncaaf' not in name.lower() and 'signal' not in name.lower() and 'brain' not in name.lower():
            continue
        match=_ACTIVATION_REQUIRED_FIELDS&fields
        if len(match)<3:continue
        missing=sorted(_ACTIVATION_EVIDENCE_FIELDS-fields)
        if not _ACTIVATION_CAPTURE_FIELDS&fields:missing.append('ORIGINAL_CAPTURE_REF_REQUIRED')
        potential.append({'table':f'{_ACTIVATION_PROJECT}.sharp_data.{name}',
                          'required_fields_present':len(match),
                          'required_fields_missing':sorted(_ACTIVATION_REQUIRED_FIELDS-fields),
                          'provenance_fields_missing':missing,
                          'original_capture_certified':False})
    potential.sort(key=lambda x:(len(x['required_fields_missing'])+len(x['provenance_fields_missing']),x['table']))
    return potential[:50]


def activation_inspect(manifest_uri,registry_uri,client):
    result={'at_utc':datetime.now(timezone.utc).isoformat(),
            'project':_ACTIVATION_PROJECT,'seven_brains_supported':sorted(BRAINS),
            'configuration_only':True,'bets_not_placed_by_this_tool':True,
            'manifest_uri':manifest_uri,'roi_registry_uri':registry_uri}
    try:
        registry=read_registry(registry_uri)
        certs=checked_registry(registry,datetime.now(timezone.utc))
        result['registry']={'status':registry.get('status'),
                            'edge_certification_status':registry.get('edge_certification_status'),
                            'valid_oos_roi_certificates':len(certs),
                            'historical_brain_observations':(registry.get('historical_seven_brain_replay') or {}).get('attached_observations'),
                            'no_retroactive_certification':True}
    except Exception as exc:
        result['registry']={'status':'UNAVAILABLE','error':type(exc).__name__+':'+str(exc)[:240],
                            'valid_oos_roi_certificates':0}
    if manifest_uri:
        try:
            events,audit=read_seven_brain_signal_sources(manifest_uri,client)
            result['signal_sources']=audit
            result['original_live_signal_rows']=len(events)
        except Exception as exc:
            result['signal_sources']={'status':'HOLD','error':type(exc).__name__+':'+str(exc)[:240]}
            result['original_live_signal_rows']=0
    else:
        result['signal_sources']={'status':'MANIFEST_NOT_CONFIGURED'}
        result['original_live_signal_rows']=0
        result['discovered_bq_candidates']=activation_discover(client)
    ready=(result['original_live_signal_rows']>0 and
           result['signal_sources']['status']=='PASS' and
           result['registry']['valid_oos_roi_certificates']>0)
    result['authority_preflight']='READY_TO_ENABLE_CONFIRMED_OOS_ONLY' if ready else 'HOLD_EVIDENCE_OR_SOURCE_NOT_READY'
    return result


def activation_main(argv=None):
    parser=argparse.ArgumentParser(description='NCAAF V5.5 seven-brain guarded enablement')
    source_select=parser.add_mutually_exclusive_group()
    source_select.add_argument('--manifest',help='gs:// source manifest with ORIGINAL live directional signals for available brains')
    source_select.add_argument('--auto-source',action='store_true',help='Find one existing independently captured BQ live event ledger (no historical replay)')
    parser.add_argument('--registry',default=_ACTIVATION_DEFAULT_REGISTRY)
    parser.add_argument('--report',default='ncaaf_v55_unified_readiness.json')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--apply-shadow',action='store_true',help='Connect configured live sources but leave bet authority OFF')
    group.add_argument('--apply-live',action='store_true',help='Enable unified LIVE publisher only with valid sources + OOS ROI certificates')
    args=parser.parse_args(argv)
    from google.cloud import bigquery
    client=bigquery.Client(project=_ACTIVATION_PROJECT)
    selected_manifest=None
    if args.auto_source:
        candidates=[c for c in activation_discover(client) if not c['required_fields_missing']
                    and not c['provenance_fields_missing']
                    and not any(word in c['table'].lower() for word in
                                ('historical','retrospective','postgame','archive','research','replay'))]
        qualified=[]
        for cand in candidates:
            candidate_manifest={'schema':SEVEN_BRAIN_MANIFEST_SCHEMA,
                  'sources':[{'family':'ALL','uri':'bq://'+cand['table']}],
                  'declaration':'Existing original, captured pregame evidence only'}
            with tempfile.NamedTemporaryFile(mode='w',suffix='.json',delete=True) as tmp:
                json.dump(candidate_manifest,tmp);tmp.flush()
                try:
                    events,audit=read_seven_brain_signal_sources(tmp.name,client)
                    if audit['status']=='PASS' and events:
                        qualified.append((cand['table'],candidate_manifest,len(events),set(audit['by_family'])))
                except Exception:continue
        # One combined seven-brain original feed OR distinct independent
        # per-family feeds are accepted. Ambiguous overlapping sources HOLD.
        selected=qualified
        if len(qualified)>1:
            all_brains=set().union(*(r[3] for r in qualified))
            supersets=[r for r in qualified if r[3]==all_brains]
            if len(supersets)==1:
                selected=supersets
            else:
                seen_families=set();disjoint=True
                for r in qualified:
                    if seen_families & r[3]:disjoint=False;break
                    seen_families|=r[3]
                if not disjoint:selected=[]
        if selected:
            selected_manifest={'schema':SEVEN_BRAIN_MANIFEST_SCHEMA,
                'sources':[e for r in selected for e in r[1]['sources']],
                'declaration':'Verified original live directional signal sources, no historical replay'}
            with tempfile.NamedTemporaryFile(mode='w',suffix='.json',delete=True) as tmp:
                json.dump(selected_manifest,tmp);tmp.flush()
                status=activation_inspect(tmp.name,args.registry,client)
            status['auto_source_tables']=[r[0] for r in selected]
            status['auto_source_rows']=sum(r[2] for r in selected)
            status['manifest_uri_for_deployment']='gs://sharp-models/research/ncaaf/v55/live/seven_brain_sources_verified_auto_v1.json'
        else:
            status=activation_inspect(None,args.registry,client)
            status['auto_source_status']='HOLD_NONE_OR_AMBIGUOUS_VALID_ORIGINAL_LIVE_LEDGER'
            status['auto_source_candidates_qualified']=[x[0] for x in qualified]
    else:
        status=activation_inspect(args.manifest,args.registry,client)
    Path(args.report).write_text(json.dumps(status,indent=2,sort_keys=True,default=str)+'\n')
    print(json.dumps({'authority_preflight':status['authority_preflight'],
                      'original_live_signal_rows':status['original_live_signal_rows'],
                      'valid_roi_certificates':status['registry']['valid_oos_roi_certificates'],
                      'discovered_bq_candidates':status.get('discovered_bq_candidates',[])[:15],
                      'report':args.report},indent=2))
    if not (args.apply_shadow or args.apply_live):return 0
    if not (args.manifest or selected_manifest) or status['signal_sources']['status']!='PASS' or not status['original_live_signal_rows']:
        print('HOLD: no valid original live signal source manifest; Cloud Run unchanged',file=sys.stderr)
        return 2
    if args.apply_live and status['authority_preflight']!='READY_TO_ENABLE_CONFIRMED_OOS_ONLY':
        print('HOLD: no certified OOS ROI edge registry; Cloud Run unchanged',file=sys.stderr)
        return 2
    manifest_to_deploy=args.manifest or status['manifest_uri_for_deployment']
    if not re.fullmatch(r'gs://[a-zA-Z0-9_.-]+/[a-zA-Z0-9_./-]+',manifest_to_deploy):
        print('HOLD: manifest GCS URI invalid; Cloud Run unchanged',file=sys.stderr)
        return 2
    if selected_manifest:
        # Only upload a source manifest after the BQ schema and real event
        # rows have been read and verified, and the user chose --apply-*.
        from google.cloud import storage
        bucket,key=manifest_to_deploy[5:].split('/',1)
        storage.Client().bucket(bucket).blob(key).upload_from_string(
            json.dumps(selected_manifest,sort_keys=True),content_type='application/json')
    mode='LIVE' if args.apply_live else 'SHADOW'
    auth='ON' if args.apply_live else 'OFF'
    # Existing CFBD/price readers are untouched. One publisher only.
    cmd=['gcloud','run','services','update','sharp-detection-trigger',
         '--project='+_ACTIVATION_PROJECT,'--region=us-east4',
         '--update-env-vars='+','.join((
             'NCAAF_V55_SEVEN_BRAIN_MANIFEST_URI='+manifest_to_deploy,
             'NCAAF_V55_CUTOVER_MODE='+mode,
             'NCAAF_V55_BET_AUTHORITY_MODE='+auth))]
    print('APPLYING_UNIFIED_ENGINE_MODE='+mode+' BET_AUTHORITY_MODE='+auth,flush=True)
    subprocess.run(cmd,check=True)
    return 0



V55_QB_LIVE_COLUMNS=(
    'CFBD_QB_Game_PPA_SeasonPrior','CFBD_Opp_QB_Game_PPA_SeasonPrior',
    'CFBD_QB_Game_Pass_Success_SeasonPrior','CFBD_Opp_QB_Game_Pass_Success_SeasonPrior',
)


def _v55_qb_cfbd_read(path,params,token):
    from urllib.parse import urlencode
    from urllib.request import Request,urlopen
    request=Request('https://api.collegefootballdata.com'+path+'?'+urlencode(params),
                    headers={'Authorization':'Bearer '+token,'Accept':'application/json'})
    import time
    from urllib.error import HTTPError
    from email.utils import parsedate_to_datetime
    for attempt in range(3):
        try:
            with urlopen(request,timeout=45) as response:
                payload=json.load(response)
            break
        except HTTPError as exc:
            if exc.code not in (429,502,503,504) or attempt==2:raise
            retry=exc.headers.get('Retry-After') if exc.headers else None
            delay=2**(attempt+1)
            if retry:
                try:delay=max(delay,float(retry))
                except ValueError:
                    try:delay=max(delay,(parsedate_to_datetime(retry)-datetime.now(timezone.utc)).total_seconds())
                    except (ValueError,TypeError,OverflowError):pass
            if delay>30:raise # do not retry earlier than requested
            time.sleep(delay)
    if isinstance(payload,dict):
        payload=payload.get('data')
    if not isinstance(payload,list):
        raise ValueError('UNRECOGNIZED_CFBD_RESPONSE:'+path)
    return payload


def _v55_qb_forward_values(games,ppa_rows,success_rows,at):
    from statistics import mean,median

    games_by_week=defaultdict(set)
    future={}
    for game in games:
        gid=_v55_live_id(game.get('id'))
        kickoff=clock(game.get('startDate'))
        week=num(game.get('week'))
        home,away=(_v55_cfbd_school_key(game.get(key)) for key in ('homeTeam','awayTeam'))
        if not gid or not kickoff or week is None or not home or not away or home==away:
            continue
        completed=game.get('completed') is True
        for team in (home,away):
            games_by_week[week,team].add((gid,kickoff,completed))
        if at<kickoff<=at+timedelta(days=7) and game.get('completed') is False:
            future[gid]=(home,away)
    ppa=defaultdict(list)
    passing=defaultdict(list)
    for rows,kind in ((ppa_rows,'ppa'),(success_rows,'success')):
        for row in rows:
            if s(row.get('position')).upper()!='QB':
                continue
            key=(num(row.get('week')),_v55_cfbd_school_key(row.get('team')))
            candidates=games_by_week.get(key,())
            if len(candidates)!=1:
                continue
            _,kickoff,completed=next(iter(candidates))
            if not completed or kickoff>=at:
                continue
            if kind=='ppa':
                raw=row.get('averagePPA') or {}
                if isinstance(raw,dict) and (value:=num(raw.get('all',raw.get('total')))) is not None:
                    ppa[key].append(value)
            else:
                raw=row.get('passing') or {}
                if isinstance(raw,dict):
                    plays,successes=num(raw.get('plays')),num(raw.get('successes'))
                    if plays is not None and successes is not None and 0<=successes<=plays and plays>0:
                        passing[key].append((plays,successes))
    ppa_by_team=defaultdict(list)
    success_by_team=defaultdict(list)
    for (_,team),values in ppa.items():
        ppa_by_team[team].append(median(values))
    for (_,team),values in passing.items():
        success_by_team[team].append(sum(suc for _,suc in values)/sum(plays for plays,_ in values))
    ppa_prior={team:mean(values) for team,values in ppa_by_team.items()}
    success_prior={team:mean(values) for team,values in success_by_team.items()}
    return {(gid,team):dict(zip(V55_QB_LIVE_COLUMNS,(
                ppa_prior.get(team),ppa_prior.get(opp),success_prior.get(team),success_prior.get(opp))))
            for gid,(home,away) in future.items() for team,opp in ((home,away),(away,home))}


def refresh_qb_main(argv=None):
    parser=argparse.ArgumentParser(description='Refresh QB priors for upcoming NCAAF games')
    parser.add_argument('--season',type=int,default=datetime.now(timezone.utc).year)
    parser.add_argument('--apply',action='store_true',help='Refresh QB values in BigQuery for the next seven days')
    args=parser.parse_args(argv)
    token=os.getenv('CFBD_API_KEY','')
    if not token:
        parser.error('CFBD_API_KEY is required')
    from google.cloud import bigquery
    at=datetime.now(timezone.utc)
    scope={'year':args.season,'seasonType':'both'}
    games=_v55_qb_cfbd_read('/games',{**scope,'classification':'fbs'},token)
    weeks=sorted({int(w) for row in games if row.get('completed') is True
                  and (kick:=clock(row.get('startDate'))) and kick<at
                  and (w:=num(row.get('week'))) is not None})
    ppa,success=[],[]
    failed=set()
    for week in weeks:
        params={**scope,'week':week,'excludeGarbageTime':'true'}
        for path,extra,output in (
            ('/ppa/players/games',{'position':'QB'},ppa),
            ('/stats/player/success/game',{},success),
        ):
            try:
                output.extend(_v55_qb_cfbd_read(path,{**params,**extra},token))
            except (OSError,ValueError) as exc:
                failed.add(path)
                print(json.dumps({'source':path,'week':week,'fetch_error':type(exc).__name__,
                                  'http_status':getattr(exc,'code',None)}),file=sys.stderr)
    # Keep any prior stored value when a source returned an incomplete batch.
    priors=_v55_qb_forward_values(
        games,[] if '/ppa/players/games' in failed else ppa,
        [] if '/stats/player/success/game' in failed else success,at)
    table='sharplogger.sharp_data.ncaaf_cfbd_miner_features_v1'
    client=bigquery.Client(project='sharplogger')
    params=[bigquery.ScalarQueryParameter('season','INT64',args.season)]
    config=bigquery.QueryJobConfig(query_parameters=params)
    targets=client.query(f"""SELECT Game_ID, Team_Key FROM `{table}`
                            WHERE Season=@season AND Game_Date>CURRENT_TIMESTAMP()""",
                         job_config=config).result()
    payload={}
    for row in targets:
        gid=_v55_live_id(row['Game_ID'])
        team=row['Team_Key']
        values=priors.get((gid,_v55_cfbd_school_key(team)),{})
        if values and any(v is not None for v in values.values()):
            payload[gid,team]={'game_id':gid,'team_key':team,**values}
    rows=list(payload.values())
    report={'ppa_input_rows':len(ppa),'success_input_rows':len(success),
            'matched_future_sides':len(rows),'held_sources':sorted(failed),'field_coverage':{
                k:sum(r.get(k) is not None for r in rows) for k in V55_QB_LIVE_COLUMNS}}
    print(json.dumps(report,sort_keys=True))
    if not rows:
        return 1
    if not args.apply:
        return 0
    fields=V55_QB_LIVE_COLUMNS
    casts={k:f'SAFE_CAST(JSON_VALUE(j,"$.{k}") AS FLOAT64)' for k in fields}
    assignments=', '.join(f'{k}=COALESCE({casts[k]},t.{k})' for k in fields)
    changed=' OR '.join(f'({casts[k]} IS NOT NULL AND t.{k} IS DISTINCT FROM {casts[k]})' for k in fields)
    sql=f"""UPDATE `{table}` AS t SET {assignments}
            FROM UNNEST(JSON_QUERY_ARRAY(@rows)) AS j
            WHERE t.Season=@season AND t.Game_Date>CURRENT_TIMESTAMP()
              AND CAST(t.Game_ID AS STRING)=JSON_VALUE(j,'$.game_id')
              AND t.Team_Key=JSON_VALUE(j,'$.team_key') AND ({changed})"""
    config=bigquery.QueryJobConfig(query_parameters=[
        *params,bigquery.ScalarQueryParameter('rows','STRING',json.dumps(rows,allow_nan=False))])
    job=client.query(sql,job_config=config)
    job.result()
    print(json.dumps({'updated_game_sides':job.num_dml_affected_rows}))
    return 0



# V55_CONSOLIDATED_EXPERT_LIVE_IO_20261130: only shared research kernel + injected BQ I/O.
import logging
import time
import pandas as pd
from ncaaf_v55_research import (
    SHARP_BOOKS, build_pathi_bigal_team_game_state,
    attach_pathi_bigal_features_to_market_rows, add_pathi_football_key_features,
)

GCP_PROJECT_ID = "sharplogger"

SPORTS = {
    "NBA": "basketball_nba",
    "MLB": "baseball_mlb",
    "CFL": "americanfootball_cfl",
    "WNBA": "basketball_wnba",
    "NCAAF": "americanfootball_ncaaf",
    "NFL": "americanfootball_nfl", 
    "NCAAB": "basketball_ncaab",  # ✅ was "basketball_NCAAB"
   
}

SPORT_ALIASES = {
    "MLB":   ["MLB", "BASEBALL_MLB", "BASEBALL-MLB", "BASEBALL"],
    "NFL":   ["NFL", "AMERICANFOOTBALL_NFL", "FOOTBALL_NFL"],
    "NCAAF": ["NCAAF", "AMERICANFOOTBALL_NCAAF", "FOOTBALL_NCAAF", "CFB", "COLLEGE_FOOTBALL"],
    "NBA":   ["NBA", "BASKETBALL_NBA"],
    "WNBA":  ["WNBA", "BASKETBALL_WNBA"],
    "CFL":   ["CFL", "CANADIANFOOTBALL", "CANADIAN_FOOTBALL"],
    "NCAAB": ["NCAAB", "BASKETBALL_NCAAB", "BASKETBALL_NCAAM", "NCAAM", "COLLEGE_BASKETBALL"],
}

def normalize_team(t):
    return str(t).strip().lower().replace('.', '').replace('&', 'and')

def build_merge_key(home, away, game_start):
    return f"{normalize_team(home)}_{normalize_team(away)}_{game_start.floor('h').strftime('%Y-%m-%d %H:%M:%S')}"

_TOT_SCORE_COLS = (
    "Sport, Game_Start, Home_Team, Away_Team, "
    "SAFE_CAST(Score_Home_Score AS FLOAT64) AS Score_Home_Score, "
    "SAFE_CAST(Score_Away_Score AS FLOAT64) AS Score_Away_Score, "
    "Merge_Key_Short"
)

def _downcast_scores_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df["Game_Start"] = pd.to_datetime(df["Game_Start"], errors="coerce", utc=True)
    for c in ("Score_Home_Score", "Score_Away_Score"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in ("Sport", "Home_Team", "Away_Team"):
        if c in df.columns:
            df[c] = df[c].astype("string").astype("category")
    if "Merge_Key_Short" in df.columns:
        df["Merge_Key_Short"] = df["Merge_Key_Short"].astype("string")
    return df

def _bq_pull_scores_noseason(
    table_fq: str,
    *,
    sport: str | None,
    days_back: int | None, bq_client=None  # None => no time filter
) -> pd.DataFrame:
    from google.cloud import bigquery
    bq = bq_client if bq_client is not None else bigquery.Client(project=GCP_PROJECT_ID)

    filters = []
    params = []

    if days_back is not None:
        filters.append("Game_Start >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @days_back DAY)")
        params.append(bigquery.ScalarQueryParameter("days_back", "INT64", int(days_back)))

    if sport:
        filters.append("UPPER(Sport) = UPPER(@sport)")
        params.append(bigquery.ScalarQueryParameter("sport", "STRING", sport))

    where_clause = ""
    if filters:
        where_clause = "WHERE " + " AND ".join(filters)

    query = f"""
      SELECT {_TOT_SCORE_COLS}
      FROM `{table_fq}`
      {where_clause}
    """

    job_config = bigquery.QueryJobConfig(query_parameters=params or None)
    df = bq.query(query, job_config=job_config).to_dataframe(create_bqstorage_client=True)
    return _downcast_scores_df(df)

def load_scores_history_cached_backend(
    *,
    sport: str | None = None,
    days_back: int | None = 365,   # ✅ no seasons; set None for all-time if you want
    table_fq: str = "sharplogger.sharp_data.game_scores_final",
    ttl_seconds: int = 3600,
    cache_dir: str = "/tmp", bq_client=None
) -> pd.DataFrame:
    """
    Low-memory, season-free loader for Cloud Run/Functions.
    Caches a Parquet in /tmp keyed by (sport, days_back, table).
    """
    os.makedirs(cache_dir, exist_ok=True)
    sport_key = (sport or "ALL").upper()
    range_key = f"{int(days_back)}d" if days_back is not None else "ALLTIME"
    safe_table = table_fq.replace(".", "__")
    cache_path = os.path.join(cache_dir, f"scores_hist__{safe_table}__{sport_key}__{range_key}.parquet")

    if os.path.exists(cache_path):
        age = time.time() - os.path.getmtime(cache_path)
        if age < ttl_seconds:
            return pd.read_parquet(cache_path)

    df = _bq_pull_scores_noseason(table_fq, sport=sport, days_back=days_back, bq_client=bq_client)
    df.to_parquet(cache_path, index=False)
    return df

PATHI_BIGAL_FEATURE_VERSION = "2026-09-13-v13.2.26-core-handicapper-isolated-feature-state"

BIGAL_CONTEXT_VIEW = "sharplogger.sharp_data.bigal_game_context_enriched"

_BIGAL_CONTEXT_COLUMNS = [
    "Merge_Key_Short", "Sport", "Season", "Game_Start",
    "Home_Team_Norm", "Away_Team_Norm",
    "Home_Context_Team_Norm", "Away_Context_Team_Norm",
    "Is_Neutral_Site",
    "Home_Use_For_Context", "Away_Use_For_Context",
    "Home_Conference", "Home_Division", "Home_Subdivision", "Home_League_Group",
    "Away_Conference", "Away_Division", "Away_Subdivision", "Away_League_Group",
    "Is_Conference_Game", "Is_Division_Game",
    "Week_Number",
]

_BIGAL_CONTEXT_SCHEMA_CACHE = None

def enrich_bigal_context_from_bq(df_rows: pd.DataFrame, *, bq_client) -> pd.DataFrame:
    """Fill Big Al schedule/team context from the optional BigQuery context view.

    Existing non-null row values always win.  The helper is fail-open so the
    model still trains/scores before the reference tables are populated.
    """
    from google.cloud import bigquery
    global _BIGAL_CONTEXT_SCHEMA_CACHE
    if df_rows is None or df_rows.empty:
        return df_rows.copy()
    out = df_rows.copy()
    if "Merge_Key_Short" not in out.columns:
        return out

    keys = (
        out["Merge_Key_Short"].astype("string").str.lower().str.strip()
    )
    valid_keys = sorted({
        str(x) for x in keys.dropna().tolist()
        if str(x).strip() and str(x).lower() not in {"nan", "none", "<na>"}
    })
    if not valid_keys:
        return out

    try:
        if _BIGAL_CONTEXT_SCHEMA_CACHE is None:
            _BIGAL_CONTEXT_SCHEMA_CACHE = {f.name for f in bq_client.get_table(BIGAL_CONTEXT_VIEW).schema}
        present = set(_BIGAL_CONTEXT_SCHEMA_CACHE)
        wanted = [c for c in _BIGAL_CONTEXT_COLUMNS if c in present]
        if "Merge_Key_Short" not in wanted:
            return out

        # Key-based lookup is exact and cheap for live batches.  Chunk large
        # training sets to stay comfortably below query-parameter limits.
        parts = []
        chunk_size = 5000
        for start in range(0, len(valid_keys), chunk_size):
            chunk = valid_keys[start:start + chunk_size]
            sql = (
                "SELECT " + ", ".join(f"`{c}`" for c in wanted) +
                f" FROM `{BIGAL_CONTEXT_VIEW}` "
                "WHERE LOWER(TRIM(CAST(Merge_Key_Short AS STRING))) IN UNNEST(@keys)"
            )
            cfg = bigquery.QueryJobConfig(query_parameters=[
                bigquery.ArrayQueryParameter("keys", "STRING", chunk)
            ])
            part = bq_client.query(sql, job_config=cfg).to_dataframe(create_bqstorage_client=True)
            if part is not None and not part.empty:
                parts.append(part)
        if not parts:
            return out

        ctx = pd.concat(parts, ignore_index=True, sort=False)
        ctx["Merge_Key_Short"] = ctx["Merge_Key_Short"].astype("string").str.lower().str.strip()
        ctx = ctx.sort_values("Game_Start" if "Game_Start" in ctx.columns else "Merge_Key_Short")
        ctx = ctx.drop_duplicates("Merge_Key_Short", keep="last")

        # Merge with suffix and use BQ context only to fill missing values.
        before = len(out)
        out["Merge_Key_Short"] = keys
        payload = [c for c in wanted if c not in {"Merge_Key_Short", "Sport", "Game_Start"}]
        merge_cols = ["Merge_Key_Short"] + payload
        out = out.merge(ctx[merge_cols], on="Merge_Key_Short", how="left", suffixes=("", "__bigalctx"), validate="many_to_one")
        if len(out) != before:
            raise RuntimeError(f"BigAl context merge changed row count {before}->{len(out)}")
        for c in payload:
            alt = c + "__bigalctx"
            if alt not in out.columns:
                continue
            if c in out.columns:
                base = out[c]
                # blank strings are missing context too.
                if pd.api.types.is_object_dtype(base) or pd.api.types.is_string_dtype(base):
                    missing = base.isna() | base.astype("string").str.strip().isin(["", "nan", "None", "<NA>"])
                    out.loc[missing, c] = out.loc[missing, alt]
                else:
                    out[c] = base.combine_first(out[alt])
            else:
                out[c] = out[alt]
            out.drop(columns=[alt], inplace=True, errors="ignore")
        return out
    except Exception as e:
        logging.info("BigAl context view unavailable/incomplete; using row-local context: %s", e)
        return out

_PATHI_BIGAL_HISTORY_CACHE = {}

_PATHI_BIGAL_HISTORY_TTL_SECONDS = 20 * 60

_PATHI_BIGAL_DEFAULT_DAYS_BACK = None  # Production: ALL available seasons; positive value = diagnostic override only.

_PATHI_BIGAL_HISTORY_DESIRED_COLS = [
    "Sport", "Market", "Outcome", "Outcome_Norm", "Bookmaker", "Book",
    "Value", "Odds_Price", "First_Odds", "First_Line_Value", "Open_Odds", "Open_Value",
    "Snapshot_Timestamp", "Game_Start", "feat_Game_Start", "Commence_Hour",
    "Merge_Key_Short", "Game_Key", "Home_Team_Norm", "Away_Team_Norm", "Home_Team", "Away_Team",
    "SHARP_HIT_BOOL", "ATS_Cover_Margin", "Score_Home_Score", "Score_Away_Score",
    "Season", "Week", "Week_Number", "Game_Week", "Season_Type", "Game_Type",
    "Is_Preseason", "Is_Postseason", "Is_Playoffs", "Is_Regular_Season", "Is_Finals",
    "Is_Conference_Game", "Home_Conference", "Away_Conference",
    "Season_Stage", "Tournament_Type", "Round_Name",
    "Is_Cup", "Is_PlayIn", "Is_Bowl", "Is_Conference_Tournament", "Is_Neutral_Site",
    "Is_Division_Game", "Home_Division", "Away_Division",
    "Home_Subdivision", "Away_Subdivision", "Home_League_Group", "Away_League_Group",
    "Regular_Season_Final_Week",
    "Home_Is_Defending_Champion", "Away_Is_Defending_Champion",
    "Home_Prior_Season_Playoff", "Away_Prior_Season_Playoff",
    "Home_Is_Final_Home_Game", "Away_Is_Final_Home_Game", "Is_Final_Home_Game",
    "Home_Eliminated_With_Loss", "Away_Eliminated_With_Loss",
    "Home_Would_Be_Eliminated_With_Loss", "Away_Would_Be_Eliminated_With_Loss",
    "Series_Game_Number", "Home_Series_Wins", "Away_Series_Wins", "Revenge_Flag",
]

def _canon_system_sport(sport: str | None) -> str:
    s = str(sport or "").strip().upper()
    if not s:
        return ""
    # Canonical key may arrive as API sport key or friendly alias.
    try:
        return normalize_sport(s)
    except Exception:
        pass
    for canon, aliases in (SPORT_ALIASES or {}).items():
        all_aliases = {str(canon).upper(), *[str(a).upper() for a in (aliases or [])]}
        if s in all_aliases:
            return str(canon).upper()
    return s

def _system_sport_aliases(canon: str) -> list[str]:
    canon = _canon_system_sport(canon)
    vals = {canon}
    for a in SPORT_ALIASES.get(canon, []) if 'SPORT_ALIASES' in globals() else []:
        vals.add(str(a).upper())
    if canon in SPORTS:
        vals.add(str(SPORTS[canon]).upper())
    return sorted(v for v in vals if v)

def _ensure_merge_key_short_for_systems(df: pd.DataFrame) -> pd.DataFrame:
    """Add Merge_Key_Short without altering the backend's line/outcome Game_Key."""
    out = df.copy()
    if "Home_Team_Norm" not in out.columns and "Home_Team" in out.columns:
        out["Home_Team_Norm"] = out["Home_Team"].astype(str).str.lower().str.strip()
    if "Away_Team_Norm" not in out.columns and "Away_Team" in out.columns:
        out["Away_Team_Norm"] = out["Away_Team"].astype(str).str.lower().str.strip()
    # View-backed feature sources use feat_Game_Start as the canonical event time.
    # Prefer it whenever present; current live rows normally do not carry it.
    if "feat_Game_Start" in out.columns:
        out["Game_Start"] = out["feat_Game_Start"]
    elif "Game_Start" not in out.columns and "Commence_Hour" in out.columns:
        out["Game_Start"] = out["Commence_Hour"]
    out["Game_Start"] = pd.to_datetime(out.get("Game_Start"), errors="coerce", utc=True)
    if "Commence_Hour" not in out.columns:
        out["Commence_Hour"] = out["Game_Start"].dt.floor("h")
    else:
        out["Commence_Hour"] = pd.to_datetime(out["Commence_Hour"], errors="coerce", utc=True).dt.floor("h")

    if "Merge_Key_Short" not in out.columns:
        out["Merge_Key_Short"] = pd.NA
    mks = out["Merge_Key_Short"].astype("string")
    need = mks.isna() | mks.str.strip().isin(["", "nan", "none", "<na>"])
    if need.any() and {"Home_Team_Norm", "Away_Team_Norm"}.issubset(out.columns):
        h = out.loc[need, "Home_Team_Norm"].astype(str).str.lower().str.strip()
        a = out.loc[need, "Away_Team_Norm"].astype(str).str.lower().str.strip()
        ts = out.loc[need, "Commence_Hour"]
        out.loc[need, "Merge_Key_Short"] = [
            build_merge_key(hh, aa, tt) if pd.notna(tt) else None
            for hh, aa, tt in zip(h, a, ts)
        ]
    out["Merge_Key_Short"] = out["Merge_Key_Short"].astype("string").str.lower().str.strip()
    return out

def _physicalize_system_game_key(df: pd.DataFrame) -> pd.DataFrame:
    """Temporary system frame: Game_Key becomes the physical-game Merge_Key_Short."""
    out = _ensure_merge_key_short_for_systems(df)
    if "Game_Key" in out.columns:
        out["__Backend_Line_Game_Key"] = out["Game_Key"].astype("string")
    else:
        out["__Backend_Line_Game_Key"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["Game_Key"] = out["Merge_Key_Short"].astype("string").str.lower().str.strip()
    return out

_BQ_SCHEMA_COL_CACHE: dict[str, tuple[float, set[str]]] = {}

_BQ_SCHEMA_COL_TTL_SECONDS = 6 * 60 * 60

def _fetch_bq_table_columns(table_fq: str, *, bq_client) -> set[str]:
    now = time.time()
    hit = _BQ_SCHEMA_COL_CACHE.get(table_fq)
    if hit is not None and (now - hit[0]) < _BQ_SCHEMA_COL_TTL_SECONDS:
        return set(hit[1])
    try:
        tbl = bq_client.get_table(table_fq)
        cols = {f.name for f in tbl.schema}
        _BQ_SCHEMA_COL_CACHE[table_fq] = (now, cols)
        return set(cols)
    except Exception as e:
        logging.warning("⚠️ Pathi/BigAl schema lookup failed for %s: %s", table_fq, e)
        return set()

def _query_pathi_bigal_history_table(table_fq: str, sport: str, days_back: int | None, *, bq_client) -> pd.DataFrame:
    from google.cloud import bigquery
    cols_present = _fetch_bq_table_columns(table_fq, bq_client=bq_client)
    if not cols_present:
        return pd.DataFrame()
    cols = [c for c in _PATHI_BIGAL_HISTORY_DESIRED_COLS if c in cols_present]
    required = {"Sport", "Market", "Outcome"}
    if not required.issubset(cols_present):
        return pd.DataFrame()

    # Both *scores_with_features objects are view-style in this project and use
    # feat_Game_Start as their canonical event timestamp.
    _is_feature_view = "scores_with_features" in table_fq
    _time_candidates = ("feat_Game_Start", "Game_Start", "Commence_Hour", "Snapshot_Timestamp") if _is_feature_view \
        else ("Game_Start", "feat_Game_Start", "Commence_Hour", "Snapshot_Timestamp")
    time_col = next((c for c in _time_candidates if c in cols_present), None)
    aliases = _system_sport_aliases(sport)
    where = ["UPPER(CAST(Sport AS STRING)) IN UNNEST(@sport_aliases)"]
    params = [bigquery.ArrayQueryParameter("sport_aliases", "STRING", aliases)]
    if time_col and days_back is not None and int(days_back) > 0:
        where.append(f"TIMESTAMP({time_col}) >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @days_back DAY)")
        params.append(bigquery.ScalarQueryParameter("days_back", "INT64", int(days_back)))
    if "SHARP_HIT_BOOL" in cols_present:
        where.append("SHARP_HIT_BOOL IS NOT NULL")

    q = f"SELECT {', '.join('`'+c+'`' for c in cols)} FROM `{table_fq}` WHERE " + " AND ".join(where)
    # The state builder ultimately keeps ONE representative row per physical
    # game/market/outcome, preferring a sharp book and then the latest snapshot.
    # Do that collapse in BigQuery so we do not download 5-15 duplicate book
    # rows for every historical outcome across all available seasons.
    if "Merge_Key_Short" in cols_present and "Snapshot_Timestamp" in cols_present:
        _book_col = "Bookmaker" if "Bookmaker" in cols_present else ("Book" if "Book" in cols_present else None)
        _parts = [
            "LOWER(TRIM(CAST(Merge_Key_Short AS STRING)))",
            "LOWER(TRIM(CAST(Market AS STRING)))",
            "LOWER(TRIM(CAST(Outcome AS STRING)))",
        ]
        _order = "TIMESTAMP(Snapshot_Timestamp) DESC"
        if _book_col:
            sharp_vals = sorted({str(x).lower().strip() for x in (SHARP_BOOKS or []) if str(x).strip()})
            params.append(bigquery.ArrayQueryParameter("system_sharp_books", "STRING", sharp_vals))
            _order = (
                f"CASE WHEN LOWER(TRIM(CAST({_book_col} AS STRING))) IN UNNEST(@system_sharp_books) "
                f"THEN 1 ELSE 0 END DESC, TIMESTAMP(Snapshot_Timestamp) DESC"
            )
        q += " QUALIFY ROW_NUMBER() OVER (PARTITION BY " + ", ".join(_parts) + " ORDER BY " + _order + ") = 1"
    return bq_client.query(q, job_config=bigquery.QueryJobConfig(query_parameters=params)).to_dataframe(create_bqstorage_client=True)

def _attach_final_scores_to_system_history(hist: pd.DataFrame, sport: str, days_back: int | None, *, bq_client) -> pd.DataFrame:
    if hist is None or hist.empty:
        return hist
    h = _ensure_merge_key_short_for_systems(hist)
    if {"Score_Home_Score", "Score_Away_Score"}.issubset(h.columns):
        if pd.to_numeric(h["Score_Home_Score"], errors="coerce").notna().any() and pd.to_numeric(h["Score_Away_Score"], errors="coerce").notna().any():
            return h
    try:
        sc = load_scores_history_cached_backend(
            sport=_canon_system_sport(sport), days_back=days_back,
            table_fq="sharplogger.sharp_data.game_scores_final", ttl_seconds=_PATHI_BIGAL_HISTORY_TTL_SECONDS, bq_client=bq_client
        )
    except Exception as e:
        logging.warning("⚠️ Pathi/BigAl final-score history unavailable: %s", e)
        return h
    if sc is None or sc.empty:
        return h
    sc = _ensure_merge_key_short_for_systems(sc)
    sc = sc.drop_duplicates("Merge_Key_Short", keep="last")
    add = [c for c in ["Merge_Key_Short", "Score_Home_Score", "Score_Away_Score", "Game_Start", "Home_Team", "Away_Team"] if c in sc.columns]
    for c in ["Score_Home_Score", "Score_Away_Score"]:
        if c in h.columns:
            h = h.drop(columns=[c], errors="ignore")
    h = h.merge(sc[add], on="Merge_Key_Short", how="left", suffixes=("", "__score"), validate="many_to_one")
    for base in ["Game_Start", "Home_Team", "Away_Team"]:
        scn = base + "__score"
        if scn in h.columns:
            if base not in h.columns:
                h[base] = h[scn]
            else:
                h[base] = h[base].combine_first(h[scn])
            h.drop(columns=[scn], inplace=True)
    return h

def fetch_pathi_bigal_history_backend(sport: str, days_back: int | None = _PATHI_BIGAL_DEFAULT_DAYS_BACK, *, bq_client) -> pd.DataFrame:
    """Backend history with primary-view + scored-table fallback; cached per process.

    Production default is ALL available seasons. A positive ``days_back`` exists
    only for an explicit diagnostic override.
    """
    canon = _canon_system_sport(sport)
    if canon == 'NCAAF':
        raise RuntimeError('NCAAF_LEGACY_EXPERT_HISTORY_DISABLED_USE_CANONICAL_CFBD_PRODUCER')
    if not canon:
        return pd.DataFrame()
    key = (str(getattr(bq_client, "project", GCP_PROJECT_ID)), canon, "ALL" if days_back is None else int(days_back))
    now = time.time()
    hit = _PATHI_BIGAL_HISTORY_CACHE.get(key)
    if hit is not None and (now - hit[0]) < _PATHI_BIGAL_HISTORY_TTL_SECONDS:
        return hit[1].copy()

    hist = pd.DataFrame()
    for table_fq in (
        "sharplogger.sharp_data.scores_with_features",
        "sharplogger.sharp_data.sharp_scores_full",
    ):
        try:
            candidate = _query_pathi_bigal_history_table(table_fq, canon, days_back, bq_client=bq_client)
            if candidate is not None and not candidate.empty:
                hist = candidate
                logging.info("✅ Pathi/BigAl history source=%s rows=%d sport=%s", table_fq, len(hist), canon)
                break
        except Exception as e:
            logging.warning("⚠️ Pathi/BigAl history source failed %s: %s", table_fq, e)

    if hist is None or hist.empty:
        _PATHI_BIGAL_HISTORY_CACHE[key] = (now, pd.DataFrame())
        return pd.DataFrame()

    hist = _attach_final_scores_to_system_history(hist, canon, days_back, bq_client=bq_client)
    hist = _ensure_merge_key_short_for_systems(hist)
    hist = enrich_bigal_context_from_bq(hist, bq_client=bq_client)
    if "Sport" in hist.columns:
        hist["Sport"] = canon
    _PATHI_BIGAL_HISTORY_CACHE[key] = (now, hist.copy())
    return hist

def attach_pathi_bigal_backend_features(current_rows: pd.DataFrame, sport: str | None, days_back: int | None = _PATHI_BIGAL_DEFAULT_DAYS_BACK, *, bq_client) -> pd.DataFrame:
    """
    Add system state to current backend rows without changing Game_Key semantics.
    State/schema failures propagate to the V5.5 producer audit; no stale expert flags are promoted.
    """
    if current_rows is None or current_rows.empty:
        return current_rows.copy()
    requested_sport=_canon_system_sport(sport or (current_rows['Sport'].iloc[0] if 'Sport' in current_rows.columns else 'NCAAF'))
    if requested_sport=='NCAAF':
        raise RuntimeError('NCAAF_LEGACY_EXPERT_ENRICHMENT_DISABLED_USE_CANONICAL_CFBD_PRODUCER')
    original = _ensure_merge_key_short_for_systems(current_rows)
    original = enrich_bigal_context_from_bq(original, bq_client=bq_client)
    original = add_pathi_football_key_features(original)
    canon = _canon_system_sport(sport or (original["Sport"].iloc[0] if "Sport" in original.columns and len(original) else ""))
    if not canon:
        return original
    try:
        cur_sys = _physicalize_system_game_key(original)
        cur_sys["Sport"] = canon
        hist = fetch_pathi_bigal_history_backend(canon, days_back=days_back, bq_client=bq_client)
        hist_sys = _physicalize_system_game_key(hist) if hist is not None and not hist.empty else pd.DataFrame()
        if not hist_sys.empty:
            hist_sys["Sport"] = canon
            combo = pd.concat([hist_sys, cur_sys], ignore_index=True, sort=False)
        else:
            combo = cur_sys.copy()
        state = build_pathi_bigal_team_game_state(combo)
        current_keys = set(cur_sys["Game_Key"].dropna().astype(str).str.lower().str.strip())
        state_now = state[state["Game_Key"].astype(str).str.lower().str.strip().isin(current_keys)].copy() if not state.empty else state
        enriched = attach_pathi_bigal_features_to_market_rows(cur_sys, state_now)
        # Restore backend's line/outcome Game_Key exactly; keep Merge_Key_Short as system game id.
        if "__Backend_Line_Game_Key" in enriched.columns:
            enriched["Game_Key"] = enriched["__Backend_Line_Game_Key"].astype("string")
            enriched.drop(columns=["__Backend_Line_Game_Key"], inplace=True, errors="ignore")
        enriched["System_Feature_Version"] = PATHI_BIGAL_FEATURE_VERSION
        enriched.drop(columns=["Team"], inplace=True, errors="ignore")
        if len(enriched) != len(original):
            raise RuntimeError(f"system enrichment changed row count {len(original)} -> {len(enriched)}")
        return enriched
    except Exception as e:
        logging.warning("V55 Pathi/BigAl backend enrichment unavailable: %s", e, exc_info=True)
        raise

def normalize_sport(sport_key: str) -> str:
    s = str(sport_key).strip().lower()
    mapping = {
        "baseball_mlb": "MLB",
        "americanfootball_nfl": "NFL",
        "americanfootball_ncaaf": "NCAAF",
        "basketball_nba": "NBA",
        "basketball_wnba": "WNBA",
        "canadianfootball_cfl": "CFL",
        "basketball_ncaab": "NCAAB",
        "basketball_ncaam": "NCAAB",   # ✅ new
        # Friendly aliases
        "mlb": "MLB", "nfl": "NFL", "ncaaf": "NCAAF",
        "nba": "NBA", "wnba": "WNBA", "cfl": "CFL",
        "ncaab": "NCAAB", "ncaam": "NCAAB",  # ✅ new
    }
    return mapping.get(s, s.upper() or "MLB")

def _v55_r18_readiness(signals, quotes, history, *, now):
    """Evidence-based readiness; absence of a firing is not certification or failure."""
    paired,_=v55_validate_shadow_quote_pairs(quotes)
    exact={(_v55_r4_quote_key(q),clock(q.get('kickoff_utc'))) for q in paired}
    events,_=v55_reconcile_seven_brain_captures(signals,now=now)
    counts=Counter(); systems=defaultdict(set); qualified=defaultdict(set); proof_counts=Counter()
    for e in events:
        if (_v55_r4_quote_key(e),clock(e.get('kickoff_utc'))) in exact:
            f=family(e.get('source_family'));counts[f]+=1;systems[f].add(s(e.get('system_id')))
    qh=(history or {}).get('r4_qualification') or {}
    for row in qh.get('systems',[]):
        if row.get('historical_proof_ready') is True:proof_counts[row['family']]+=1
    for row in (history or {}).get('r4_candidates',[]):
        if row.get('eligible') is not True or not row.get('historical_qualification_id'):continue
        if len(row.get('components',[]))!=1:continue
        if (_v55_r4_quote_key(row),clock(row.get('kickoff_utc'))) not in exact:continue
        f,sid,m=row['components'][0]; qualified[f].add(sid)
    by={f:{'exact_current_capture_count':counts[f],'captured_systems':sorted(systems[f]),
        'reviewed_historical_systems':proof_counts[f],'qualified_current_systems':sorted(qualified[f]),
        'status':('CURRENT_QUALIFIED_EDGE_OBSERVED' if qualified[f] else 'CAPTURED_NOT_QUALIFIED' if counts[f]
            else 'NO_CURRENT_CAPTURE_CHECK_PRODUCER_AUDIT')} for f in sorted(BRAINS)}
    return {'schema':'R18_SEVEN_BRAIN_READINESS_V1','by_family':by,
        'families_with_exact_current_capture':sum(bool(counts[f]) for f in BRAINS),
        'families_with_reviewed_history':sum(bool(proof_counts[f]) for f in BRAINS),
        'families_with_qualified_current_edge':sum(bool(qualified[f]) for f in BRAINS),
        'full_production_certification':'NOT_ASSERTED_BY_THIS_AUDIT','bet_authority':0}


def integration_test_main(argv=None):
    """Read-only deterministic software tests; never publish fixtures or authority."""
    p=argparse.ArgumentParser(description='R17 isolated seven-brain handoff tests')
    p.add_argument('--audit',help='Existing local or gs:// live audit (read only)')
    p.add_argument('--out',help='Optional LOCAL JSON report')
    p.add_argument('--require-complete',action='store_true',help='Exit nonzero if any producer is not exercised')
    args=p.parse_args(argv)
    checks=[]
    def test(name, fn):
        try:
            details=fn(); checks.append(dict(test=name,status='PASS',details=details))
        except Exception as exc:
            checks.append(dict(test=name,status='FAIL',details=type(exc).__name__+': '+str(exc)))
    def require(ok, msg):
        if not ok: raise AssertionError(msg)
    at=datetime(2026,12,8,12,tzinfo=timezone.utc)
    qt=(at-timedelta(minutes=2)).isoformat(); kick=(at+timedelta(days=1)).isoformat()
    def quote(side='HOME'):
        return dict(game_id='R17-ISOLATED-FIXTURE',market='spreads',side=side,book='fixture',line=3.5 if side=='HOME' else -3.5,odds=-110,kickoff_utc=kick,quote_observed_at_utc=qt,paired_source_verified=True,quote_capture_ref='fixture://quote/'+side)
    quotes=[quote(),quote('AWAY')]
    def event(f,side='HOME'):
        return dict(quote(side),source_family=f,system_id='R17_FIXTURE_'+f,direction_verified=True,signal_capture_ref='fixture://event/'+f+'/'+side,signal_observed_at_utc=(at-timedelta(minutes=1)).isoformat(),prospective_evaluation_after_quote=True,original_event_created_prospectively=True,frozen_definition_sha256=sha(f),evidence_family_key='FIXTURE_'+f)
    events=[event(f) for f in sorted(BRAINS)]
    histories={(e['source_family'],e['system_id'],'spreads'):{(y,'fixture-'+str(i)):('HOME',3.5,'WIN' if i<8 else 'LOSS') for y in (2023,2024,2025) for i in range(12)} for e in events}
    def candidates(es,qs=quotes):
        results,truncated,rejected=_v55_r16_exact_history_combinations(histories,es,qs,at=at)
        require(not truncated,'combination enumeration truncated')
        decisions,report=_v55_r4_build_candidates(histories,{}, {},es,[],qs,results,{},at=at)
        return results,decisions,report,rejected
    def individual(f):
        es=[event(f)]; r,d,_,_=candidates(es)
        require(len(r)==len(d)==1,'expected one singleton')
        require(d[0]['capture_refs']==[es[0]['signal_capture_ref']],'capture not attached')
        require(d[0]['status']=='HOLD' and not d[0]['eligible'] and d[0]['bet_authority']==0,'unreviewed fixture promoted')
        ref=_v55_r14_capture_reference_grades(histories,es,quotes,at=at)
        trace=_v55_r16_handoff_report(ref,d)
        require(len(trace['picks'])==1 and trace['picks'][0]['authority_status']=='HOLD','reference handoff missing')
        return 'Synthetic original event -> exact candidate -> historical reference -> HOLD; no CORE gate'
    for f in sorted(BRAINS):test('handoff_'+f,lambda f=f:individual(f))
    def combinations_test():
        r,d,_,_=candidates(events+events)
        require(len(r)==len(d)==127,'expected 2^7-1 unique combinations')
        require(all(not x['eligible'] and x['bet_authority']==0 for x in d),'unapproved promotion')
        require(all('IDENTICAL_HISTORICAL_COMPONENT_SAMPLES' in x['holds'] for x in d if len(x['components'])>1),'duplicate sample not held')
        return {'unique_combinations':len(r),'duplicates_removed':True,'shared_samples_held':True}
    test('all_combinations_and_dependencies',combinations_test)
    def negatives():
        e=event('PATHI'); q=quote_normal(quotes[0],at); o=('PATHI',e['system_id'],'spreads'); proof={'live_definition_sha256':e['frozen_definition_sha256']}
        for patch,expected in [({'direction_verified':False},'ORIGINAL_LIVE_SIGNAL_PROVENANCE_MISSING'),({'odds':-120},'LIVE_SIGNAL_EXACT_PRICE_OR_KICKOFF_MISMATCH'),({'signal_observed_at_utc':kick},'LIVE_SIGNAL_CHRONOLOGY_INVALID'),({'frozen_definition_sha256':sha('different')},'LIVE_RULE_DEFINITION_DRIFT')]:
            require(_v55_r4_event_hold(dict(e,**patch),o,q,proof,at)==expected,expected)
        require(len(v55_validate_shadow_quote_pairs(quotes)[0])==2,'valid pair rejected')
        require(not v55_validate_shadow_quote_pairs(quotes[:1])[0],'unpaired quote accepted')
        require(not v55_validate_shadow_quote_pairs([quotes[0],dict(quotes[1],line=-4)])[0],'invalid spread twin accepted')
        return 'Direction, price, chronology, definition and quote pair rejection verified'
    test('invalid_capture_and_quote_rejection',negatives)
    def bigal():
        row=dict(Is_Regular_Season=1,Team_Game_Number_Prior=9,Revenge_Flag=1,Prev_Points_For=55,Current_Spread=3.5)
        k='BigAl_CF2_LateSeasonRevengeDog'
        require(_v55_miner_bigal_inputs(row).get(k)==1,'positive rule')
        require(_v55_miner_bigal_inputs(dict(row,Prev_Points_For=40)).get(k)==0,'negative rule')
        row.pop('Prev_Points_For');require(k not in _v55_miner_bigal_inputs(row),'missing input treated as known')
        return 'CF2 positive, negative and missing feature cases; not full producer'
    test('big_al_feature_rule',bigal)
    def pathi():
        from ncaaf_v55_research import add_pathi_football_key_features
        k='Pathi_FB_Crossed_Key_Toward_Team';row=dict(Current_Spread=2.5,Opening_Spread=3.5,Neutral_Site=0)
        require(_v55_miner_pathi_inputs(row,add_pathi_football_key_features).get(k)==1,'positive crossing')
        require(_v55_miner_pathi_inputs(dict(row,Current_Spread=3.5),add_pathi_football_key_features).get(k)==0,'negative crossing')
        require(k not in _v55_miner_pathi_inputs(dict(row,Opening_Spread=None),add_pathi_football_key_features),'missing opener')
        return 'Recorded opener positive, negative, missing cases; not full producer'
    test('pathi_feature_rule',pathi)
    def pt():
        w={k:1 for k in ('PI_RATE_BIAS','KEEPER','ESPN_FPI','MASSEY','SAGARIN_PREDICTOR')}; v={k:i+1 for i,k in enumerate(w)};v['meta_margin_home']=3
        a=_v55_miner_pt_fields(v,-2,w);b=_v55_miner_pt_fields(v,None,w)
        require(a.get('_V210_PT_META_EDGE_POINTS')==1 and b.get('_V210_PT_META_SYSTEM_COUNT')==5,'PT edge or count')
        require('_V210_PT_META_EDGE_POINTS' not in b,'invented opener')
        return 'PT feature calculation only; no source matching or directional producer exercised'
    test('pt_feature_calculation',pt)
    def pt_direction():
        components={k:k for k in ('PI_RATE_BIAS','KEEPER','ESPN_FPI','MASSEY','SAGARIN_PREDICTOR')}
        row={k:4. for k in components};row.update(pt_header_contract='CURRENT_FIVE_VERIFIED',meta_system_count=5,meta_margin_home=4.)
        matches={'R17-ISOLATED-FIXTURE':(row,'gs://fixture/pt.csv#1',None)}
        es,diag=_v55_r18_pt_events(matches,quotes,components,at=at)
        require(len(es)==1 and es[0]['side']=='HOME','PT positive side')
        require(es[0]['r18_unqualified_reference'] and es[0]['bet_authority']==0,'PT authority')
        es[0]['signal_capture_ref']='fixture://pt/capture'
        require(len(v55_reconcile_seven_brain_captures(es,now=at)[0])==1,'PT reconciliation')
        require(_v55_r4_event_hold(es[0],('PREDICTION_TRACKER',es[0]['system_id'],'spreads'),quote_normal(quotes[0],at),{},at)=='R18_REFERENCE_RECIPE_NOT_HISTORICALLY_QUALIFIED','PT authority veto')
        row['meta_margin_home']=9.
        require(not _v55_r18_pt_events(matches,quotes,components,at=at)[0],'inconsistent PT forecast accepted')
        row['meta_margin_home']=4.;row.pop('KEEPER')
        require(not _v55_r18_pt_events(matches,quotes,components,at=at)[0],'incomplete PT forecast accepted')
        return 'Independent PT direction, immutable-reference contract, reconciliation and explicit authority veto'
    test('r18_pt_directional_producer',pt_direction)

    def rich():
        a=v55_live_market_rich_quote_features(quotes,now=at)['R17-ISOLATED-FIXTURE']
        require(a.get('MARKET_SPREAD_LATEST')==3.5 and a.get('MARKET_SPREAD_BOOKS')==1,'spread orientation')
        require('MARKET_SPREAD_OPEN' not in a,'invented opener')
        return 'Market Rich quote context only; no directional ML producer exercised'
    test('market_rich_quote_context',rich)
    def rich_classifier():
        import numpy as np
        class FixtureClassifier:
            classes_=[1,0]
            def predict_proba(self,x):
                require(x.shape==(1,2) and np.isnan(x[0,1]),'snapshot count substituted')
                return [[0.65,0.35]]
        spec=dict(model=FixtureClassifier(),features=['MARKET_SPREAD_LATEST','MARKET_SNAPSHOT_COUNT'],prediction_target='HOME_COVER')
        features=dict(MARKET_SPREAD_LATEST=3.5,MARKET_SNAPSHOT_COUNT=2)
        a=_v55_r18_market_classifier(spec,features,'spreads','HOME')
        b=_v55_r18_market_classifier(spec,features,'spreads','AWAY')
        require(abs(a['aggregate_reference_probability']-0.65)<1e-9 and abs(b['aggregate_reference_probability']-0.35)<1e-9,'class orientation')
        require(a['bet_authority']==0 and a['research_only'],'authority leak')
        return 'R18 classifier adapter exercised with synthetic estimator; actual model not replayed'
    test('r18_market_rich_classifier_adapter',rich_classifier)
    def market_independent():
        class FixtureClassifier:
            classes_=[0,1]
            def predict_proba(self,x):return [[0.25,0.75]]
        spec=dict(model=FixtureClassifier(),features=['MARKET_SPREAD_LATEST'],prediction_target='HOME_COVER')
        models={'MARKET_RICH_spreads':spec}
        manifest={'artifacts':{}}
        report=score_snapshot(models,manifest,[],quotes,now=at,capture_model_origins=False,defer_history=True)
        require(report['scored_market_sides']==2,'market-only quotes dropped without CFBD features')
        require(all(r['market_only_inference'] and 'MARKET_RICH' in r['models'] for r in report['records']),'market-only scoring absent')
        require(report['saved_historical_direction_research']['status']=='DEFERRED_TO_FINAL_RECONCILED_BOARD','history not deferred')
        require(report['bet_authority']==0,'authority leak')
        return 'Actual score_snapshot path with no CORE/STAT models or feature rows; both sides scored'
    test('r18_market_independent_score_path',market_independent)
    def readiness_test():
        a=_v55_r18_readiness(events,quotes,{},now=at)
        require(a['families_with_exact_current_capture']==7,'capture counts')
        require(a['families_with_reviewed_history']==0 and a['families_with_qualified_current_edge']==0,'synthetic certification')
        require(a['full_production_certification']=='NOT_ASSERTED_BY_THIS_AUDIT','certification leak')
        return 'All seven exact captures alone do not certify any family'
    test('r18_seven_brain_readiness_no_false_certification',readiness_test)
    def direct_reference_test():
        o=('CORE','R17_FIXTURE_CORE','spreads');h=histories[o];e=event('CORE')
        r,d,_,_=candidates([e]);before=[(x['eligible'],x['status'],x['bet_authority']) for x in d]
        links={'records':[{'family':o[0],'system_id':o[1],'market':o[2],
              'historical_occurrence_sha256':sha(_v55_r4_occurrence_rows(h)),
              'identity_status':'R11_MODEL_RECIPE_REFERENCE_SAMPLE_MATCH','expected_live_definition_sha256':e['frozen_definition_sha256']}]}
        receipts={'r7':{'uri':'fixture://verified','sha256':sha('fixture')}}
        a=_v55_r18_direct_reference_qualification({o:h},{o:h},links,d,[e],quotes,at=at,reference_receipts=receipts)
        require(a['statistically_qualified_reference_systems']==1 and a['exact_definition_linked_systems']==1,'direct verified sample not qualified')
        require(not a['standalone_proof_index_required'],'optional index required')
        require(before==[(x['eligible'],x['status'],x['bet_authority']) for x in d],'authority changed')
        b=_v55_r18_direct_reference_qualification({o:h},{},links,d,[e],quotes,at=at,reference_receipts=receipts)
        require(b['verified_reference_systems']==0 and b['exact_definition_linked_systems']==0,'unverified sample promoted')
        bad=dict(links['records'][0],historical_occurrence_sha256=sha('wrong'))
        b=_v55_r18_direct_reference_qualification({o:h},{o:h},{'records':[bad]},d,[e],quotes,at=at,reference_receipts=receipts)
        require(b['exact_definition_linked_systems']==0,'sample hash mismatch linked')
        return 'Verified reference qualification independent of current.json; missing or mismatched evidence withheld; production authority unchanged'
    test('r18_direct_reference_qualification',direct_reference_test)
    def direct_reviewed_source_test():
        proof={'historical_occurrence_sha256':sha('sample'),'pinned_source_name':'source','operator_approved':True}
        key='CORE|SYSTEM|spreads'; envelope={'schema':'NCAAF_V55_REVIEWED_HISTORICAL_PROOF_RELEASE_R7','operator_approved':True,'uses_2026_outcomes':False,'records':{key:proof}}
        require(_v55_r18_direct_reviewed_records(envelope)=={key:proof},'explicit reviewed source not recovered')
        require(not _v55_r18_direct_reviewed_records(dict(envelope,operator_approved=False)),'reference promoted')
        require(not _v55_r18_direct_reviewed_records(dict(envelope,uses_2026_outcomes=True)),'2026 contamination')
        raw=json.dumps(envelope).encode()
        class Blob:
            def download_as_bytes(self):return raw
        class Bucket:
            def blob(self,key):return Blob()
        class GCS:
            def bucket(self,name):return Bucket()
        proofs={};issues={};rec={'uri':'gs://fixture/original.json','sha256':hashlib.sha256(raw).hexdigest()}
        report=_v55_r18_read_direct_proof_sources(GCS(),{'source':rec},proofs,issues=issues)
        require(proofs=={key:proof} and report['direct_reviewed_records']==1,'pinned source read failed')
        proofs={};issues={};_v55_r18_read_direct_proof_sources(GCS(),{'source':dict(rec,sha256=sha('bad'))},proofs,issues=issues)
        require(not proofs and issues,'bad source hash accepted')
        proofs={key:dict(proof,pinned_source_name='different')};issues={}
        _v55_r18_read_direct_proof_sources(GCS(),{'source':rec},proofs,issues=issues)
        require(not proofs and 'direct_proof_conflict:'+key in issues,'conflicting review accepted')
        return 'Pinned original reviewed record recovered; unapproved, contaminated, hash-drifted and conflicting records rejected'
    test('r18_direct_original_reviewed_source',direct_reviewed_source_test)
    def r20_classifier_publisher_contract():
        class FixtureClassifier:
            classes_=[0,1];n_features_in_=1
            def predict_proba(self,x):return [[.25,.75]]
        spec={'model':FixtureClassifier(),'features':['MARKET_SPREAD_LATEST'],'source':'HISTORICAL_SCORES_WITH_FEATURES_STAGE1_V52','prediction_target':'HOME_COVER'}
        ref={'features':spec['features'],'forward_eligible':False}; manifest={'registry_policy':'ML_SHADOW_ONLY_NO_BET_AUTHORITY','bet_authority':0}
        loaded=_v55_r20_market_artifact_contract(spec,ref,manifest,'MARKET_RICH_spreads')
        require(loaded['bet_authority']==0 and loaded['forward_eligible'] is False,'legacy publisher contract rejected')
        for bad in (dict(spec,bet_authority=1),dict(spec,forward_eligible=True),dict(spec,prediction_target='OVER'),dict(spec,features=['WRONG'])):
            try:_v55_r20_market_artifact_contract(bad,ref,manifest,'MARKET_RICH_spreads')
            except ValueError:continue
            raise AssertionError('conflicting artifact accepted')
        return 'Original publisher payload without optional flags accepted; explicit conflicts rejected'
    test('r20_market_publisher_schema',r20_classifier_publisher_contract)
    def r20_reference_reader_contract():
        from ncaaf_v55_research import PT_STABLE_FIVE_SHADOW_SOURCES as components
        row={v:4. for v in components.values()};row.update(pt_header_contract='CURRENT_FIVE_VERIFIED',meta_system_count=5,meta_margin_home=4.)
        matches={'R17-ISOLATED-FIXTURE':(row,'gs://fixture/prediction_tracker/raw/ncaapredictions.csv#123',None)}
        es,_=_v55_r18_pt_events(matches,quotes,components,at=at)
        require(len(es)==1 and _v55_r20_reference_capture_valid(es[0]),'original PT reader rejects valid reference')
        require(not _v55_r20_reference_capture_valid(dict(es[0],forecast_home_margin=99)),'tampered PT accepted')
        require(not _v55_r20_reference_capture_valid(dict(es[0],bet_authority=1)),'authority leak')
        e=es[0];e['signal_capture_ref']='gs://fixture/research/ncaaf/v55/live/prospective_events/20260101/test.jsonl#'+e['capture_id']
        # Reconciliation itself accepts exactly one persisted identity.
        require(len(v55_reconcile_seven_brain_captures([e,e],now=at)[0])==1,'reference duplicate counted')
        return 'Exact original PT reference capture read contract and dedup; tampering rejected'
    test('r20_reference_capture_contract',r20_reference_reader_contract)
    def r20_original_review_no_fake_approval():
        o=('CORE','R17_FIXTURE_CORE','spreads'); h=histories[o]
        class GCS:
            def bucket(self,name):raise RuntimeError('fixture no cloud')
        links={'records':[{'family':o[0],'system_id':o[1],'market':o[2],'expected_live_definition_sha256':event('CORE')['frozen_definition_sha256']}]}
        proofs={}; r=_v55_r20_original_evidence_review(GCS(),{}, {'records':{'|'.join(o):{'grade_integrity_verified':True,'selection_bias_certified':False,'source_independence_certified':False}}},{o:h},{o:h},links,proofs,{},bucket='fixture')
        require(not proofs and r['complete_direct_proofs']==0 and 'SELECTION_BIAS_CONTROL_NOT_VERIFIED_IN_ORIGINAL_RESEARCH' in r['systems'][0]['direct_review_holds'],'reference promoted')
        return 'Regraded sample and exact hash do not manufacture historical review'
    test('r20_original_evidence_review_no_fabrication',r20_original_review_no_fake_approval)
    def r21_methodology_and_fragments():
        from ncaaf_v55_research import v55_verify_existing_qualification_methodology, v55_assemble_existing_qualification_fragments
        from unittest.mock import patch
        o=('CORE','R17_FIXTURE_CORE','spreads'); h=histories[o]; key='|'.join(o); fp=sha(_v55_r4_occurrence_rows(h)); definition=event('CORE')['frozen_definition_sha256']
        source_bytes=b'fixture original methodology source'; pin=hashlib.sha256(source_bytes).hexdigest()
        receipts={'method':{'sha256':pin,'uri':'gs://fixture/method.csv'}}
        base={'historical_occurrence_sha256':fp,'live_definition_sha256':definition,'frozen_definition_sha256':definition,'pinned_source_name':'method','pinned_source_sha256':pin,'operator_approved':True,'uses_2026_outcomes':False,'market':'spreads','validation_type':'HISTORICAL_FULL_RECORD'}
        a=dict(base,historical_validation_audit={'status':'PASS','audit_ref':'fixture://audit','discovery_controls_ref':'fixture://discovery','source_sha256':pin,'selection_bias_reviewed':True},pregame_feature_audit={'status':'PASS','source_ref':'fixture://features','leakage_audit_ref':'fixture://leakage','all_features_available_before_game':True})
        z=dict(base,multiple_testing_audit={'status':'PASS','audit_ref':'fixture://multiple','historical_search_adjustment_ref':'fixture://adjustment'},source_independence_audit={'status':'PASS','audit_ref':'fixture://dependency','dependency_groups':['FIXTURE_CORE']},live_recipe={'role':'directional','market':'spreads','feature_parity_ref':'fixture://parity'},reference_repricing_audit={'status':'PASS','audit_ref':'fixture://price','scope':'EXACT_SIDE_LINE','reference_lines_eligible_for_repricing':True,'sides':['HOME']})
        docs=[('a',{'records':{key:a}}),('z',{'records':{key:z}})]
        assembled,report=v55_assemble_existing_qualification_fragments(docs,{key:(fp,definition)})
        require(report['assembled_records']==1,'split methodology not recovered')
        require(not v55_verify_existing_qualification_methodology(o,h,assembled[key],receipts)['holds'],'existing exact method rejected')
        require(v55_verify_existing_qualification_methodology(o,h,None,receipts)['holds'],'missing evidence passed')
        require(v55_verify_existing_qualification_methodology(o,h,dict(assembled[key],uses_2026_outcomes=True),receipts)['holds'],'2026 evidence accepted')
        require(not v55_assemble_existing_qualification_fragments(docs[:1],{key:(fp,definition)})[0],'partial review promoted')
        require(not v55_assemble_existing_qualification_fragments(docs+[('conflict',{'records':{key:dict(z,source_independence_audit={'status':'FAIL'})}})],{key:(fp,definition)})[0],'conflicting review accepted')
        require(not v55_assemble_existing_qualification_fragments(docs,{key:(sha('other'),definition)})[0],'wrong historical sample accepted')
        with patch.dict(os.environ,{'NCAAF_V55_R7_REVIEWED_PROOF_URI':'','NCAAF_V55_R7_REVIEWED_PROOF_SHA256':'','NCAAF_V55_R7_PUBLISH_REVIEWED_PROOFS':'0'}):
            accepted,audit=_v55_r7_compile_reviewed_proofs(assembled,{o:h},{o:h},None,'fixture',receipts,digest=sha('history'),library_digest=sha('library'))
        require(key in accepted and audit['accepted_proof_records']==1,'shared production compiler rejected complete fixture')
        return 'Complete existing review fragments feed the production compiler; missing, conflicting, contaminated and mismatched evidence held. Synthetic proof only.'
    test('r21_shared_existing_methodology_and_fragments',r21_methodology_and_fragments)
    def r23_direct_reference_gate():
        from unittest.mock import patch
        from ncaaf_v55_research import v55_assemble_existing_qualification_fragments
        o=('CORE','R17_FIXTURE_CORE','spreads'); key='|'.join(o);h=histories[o];e=event('CORE');fp=sha(_v55_r4_occurrence_rows(h));definition=e['frozen_definition_sha256']
        pin=sha('method');receipts={'method':{'sha256':pin,'uri':'gs://fixture/method.json'}}
        proof={'historical_occurrence_sha256':fp,'live_definition_sha256':definition,'frozen_definition_sha256':definition,'pinned_source_name':'method','pinned_source_sha256':pin,'operator_approved':True,'uses_2026_outcomes':False,'market':'spreads','validation_type':'HISTORICAL_FULL_RECORD',
            'historical_validation_audit':{'status':'PASS','audit_ref':'fixture://audit','discovery_controls_ref':'fixture://scope','source_sha256':pin,'selection_bias_reviewed':True},
            'pregame_feature_audit':{'status':'PASS','source_ref':'fixture://features','leakage_audit_ref':'fixture://leakage','all_features_available_before_game':True},
            'multiple_testing_audit':{'status':'PASS','audit_ref':'fixture://multiple','historical_search_adjustment_ref':'fixture://adjustment'},
            'source_independence_audit':{'status':'PASS','audit_ref':'fixture://dependency','dependency_groups':['FIXTURE_CORE']},
            'live_recipe':{'role':'directional','market':'spreads','feature_parity_ref':'fixture://parity'}}
        def bundle_for(rows):
            record={'grade_integrity_verified':True,'uses_2026_outcomes':False,'historical_occurrence_sha256':fp,'reference_row_checks':rows}
            record['record_sha256']=sha(record);return {'records':{key:record}}
        rows=[r+['SAVED_VERIFIED_PREGAME_SNAPSHOT',['SAVED_PREKICK_REFERENCE_MATCH']] for r in _v55_r4_occurrence_rows(h)]
        bundle=bundle_for(rows);receipt={'uri':'gs://fixture/reference.json.gz','sha256':sha('reference')}
        links={'records':[{'family':o[0],'system_id':o[1],'market':o[2],'expected_live_definition_sha256':definition}]}
        docs=[('method',{'records':{key:proof}})]
        require(not v55_assemble_existing_qualification_fragments(docs,{key:(fp,definition)})[0],'legacy partial gate changed')
        assembled,_=v55_assemble_existing_qualification_fragments(docs,{key:(fp,definition)},allow_direct_price=True)
        require(key in assembled,'original non-price methodology not recovered')
        report=_v55_r23_direct_qualification({o:h},{o:h},bundle,receipt,links,{},assembled,receipts)
        require(report['direct_price_scopes_completed']==[key],'direct price completion missing')
        scope=assembled[key]['reference_repricing_audit'];q=quote_normal(quotes[0],at)
        require(_v55_r4_price_sample(h,assembled[key],q)==(h,None),'exact side line not handed off')
        require(_v55_r4_price_sample(h,assembled[key],dict(q,line=4.5))[1] is not None,'unverified line accepted')
        bad=dict(proof,pregame_feature_audit={'status':'FAIL'})
        require(not _v55_r23_direct_reference_scope(bad,o,h,{o:h},bundle,receipt,receipts)[1],'missing vintage bypassed')
        require(not _v55_r23_direct_reference_scope(dict(proof,operator_approved=False),o,h,{o:h},bundle,receipt,receipts)[1],'unreviewed statistics promoted')
        require(not _v55_r23_direct_reference_scope(dict(proof,uses_2026_outcomes=True),o,h,{o:h},bundle,receipt,receipts)[1],'2026 outcomes accepted')
        require(not _v55_r23_direct_reference_scope(dict(proof,reference_repricing_audit={'status':'FAIL'}),o,h,{o:h},bundle,receipt,receipts)[1],'explicit hold overwritten')
        altered=[list(r) for r in rows];altered[0]=altered[0][:5]+['CANONICAL_PAIRED_OPEN_REFERENCE',['CANONICAL_PAIRED_OPEN_REFERENCE_MATCH']]
        require(not _v55_r23_direct_reference_scope(proof,o,h,{o:h},bundle_for(altered),receipt,receipts)[1],'incomplete stratum cherry-picked')
        require(not _v55_r23_direct_reference_scope(proof,o,h,{},bundle,receipt,receipts)[1],'unverified grade promoted')
        tampered=dict(scope,verified_reference_occurrences=scope['verified_reference_occurrences'][1:]);require(_v55_r4_price_sample(h,dict(assembled[key],reference_repricing_audit=tampered),q)[1] is not None,'tampered scope accepted')
        with patch.dict(os.environ,{'NCAAF_V55_R7_REVIEWED_PROOF_URI':'','NCAAF_V55_R7_REVIEWED_PROOF_SHA256':'','NCAAF_V55_R7_PUBLISH_REVIEWED_PROOFS':'0'}):
            kw=dict(digest=sha('history'),library_digest=sha('library'))
            accepted,_=_v55_r7_compile_reviewed_proofs(assembled,{o:h},{o:h},None,'fixture',receipts,**kw)
            require(not accepted,'unrecomputed scope accepted')
            accepted,_=_v55_r7_compile_reviewed_proofs(assembled,{o:h},{o:h},None,'fixture',receipts,r23_scopes={key:sha(assembled[key])},**kw)
        require(key in accepted,'computed scope failed production compiler')
        results,truncated,_=_v55_r16_exact_history_combinations({o:h},[e],quotes,at=at)
        decisions,_=_v55_r4_build_candidates({o:h},accepted,receipts,[e],[],quotes,results,{},at=at,truncated=truncated,r7_verified={o:h})
        require(len(decisions)==1 and decisions[0]['eligible'] and decisions[0]['bet_authority']==0,'computed scope failed candidate eligibility handoff')
        return 'Synthetic existing non-price review + verified exact prekick rows -> compiler -> eligible candidate; missing vintage, unapproved, contaminated, incomplete strata, explicit holds, tampering and unrecomputed scope rejected.'
    test('r23_direct_reference_gate',r23_direct_reference_gate)
    def r23_original_source_checks():
        import numpy as np
        from ncaaf_v55_research import v55_r23_paired_reference_evidence, v55_r23_verify_core_stat_fold_matrices
        base=datetime(2025,10,1,20,tzinfo=timezone.utc);obs=base-timedelta(hours=1)
        events=[(obs,base,'spreads','home',3.5,'a'),(obs,base,'spreads','away',-3.5,'a'),(obs,base,'totals','over',48.5,'a'),(obs,base,'totals','under',48.5,'a')]
        ref={'spread_home_line':3.5,'total_over_line':48.5}
        both=v55_r23_paired_reference_evidence(events,ref);require(set(both)=={'spreads','totals'},'paired historical source not recovered')
        require('spreads' not in v55_r23_paired_reference_evidence(events[1:],ref),'unpaired historical line accepted')
        require('spreads' not in v55_r23_paired_reference_evidence(events+[(obs,base,'spreads','away',-4.5,'a')],ref),'conflicting historical line accepted')
        require('spreads' not in v55_r23_paired_reference_evidence(events,dict(ref,spread_home_line=4.5)),'wrong reference line accepted')
        require('spreads' not in v55_r23_paired_reference_evidence([(base,base,*events[0][2:]),*events[1:]],ref),'postkick line accepted')
        o=('SYSTEM_MINER','R23_FIXTURE','totals');h={(2025,'g'):('UNDER',48.5,'LOSS')};key='|'.join(o)
        r={'grade_integrity_verified':True,'uses_2026_outcomes':False,'historical_occurrence_sha256':sha(_v55_r4_occurrence_rows(h)), 'reference_row_checks':[[2025,'g','UNDER',48.5,'LOSS','HISTORICAL_PREGAME_SNAPSHOT',['PINNED_R2_REFERENCE_ONLY']]]};r['record_sha256']=sha(r);bundle={'records':{key:r}}
        require(_v55_r23_verified_reference_rows(o,h,bundle,{(2025,'g','totals'):48.5})[0]==h,'original total line not independently recovered')
        require(not _v55_r23_verified_reference_rows(o,h,bundle,{(2025,'g','totals'):49.5})[0],'alternate historical grade reference accepted')
        cols=['CFBD_DIFF_CFBD_Games_Prior'];raw=[{'season':2013,'game_id':'g1','core_features':{cols[0]:2.},'home_score':24.,'away_score':10.},{'season':2014,'game_id':'g2','core_features':{cols[0]:3.},'home_score':14.,'away_score':21.}]
        recipe={'features':cols};fold={'season':2014,'train_games':1,'test_games':1,'train_end_season':2013,'train_ids_sha256':sha([[2013,'g1']]),'test_ids_sha256':sha([[2014,'g2']]),'train_matrix_sha256':hashlib.sha256(np.array([[2.]],dtype='<f8').tobytes()+np.array([14.],dtype='<f8').tobytes()).hexdigest()}
        manifest={'full_history_score_research':{'models':{'FULL_CORE_margin':{'recipe':recipe,'recipe_sha256':sha(recipe),'folds':[fold]}}}}
        check=v55_r23_verify_core_stat_fold_matrices(raw,manifest);require(check['models']['FULL_CORE_margin']['status']=='PASS_EXACT_ORIGINAL_FOLD_MATRICES' and not check['feature_vintage_inferred'],'original training matrix check failed')
        raw[0]['core_features'][cols[0]]=4.
        require(v55_r23_verify_core_stat_fold_matrices(raw,manifest)['models']['FULL_CORE_margin']['status']=='HOLD_ORIGINAL_FOLD_MATRIX_DRIFT','changed training matrix accepted')
        return 'Synthetic paired spread/total timestamp checks, conflicting or unmatched source rejection, exact total-line recovery, original fold matrix hash and drift checks; no fitting or cloud writes.'
    test('r23_original_source_checks',r23_original_source_checks)
    def r21_archive_source_resolution():
        import base64,gzip
        raw=gzip.decompress(base64.b85decode(_V55_R12_REGISTRY_SEED)); calls=[]
        class Blob:
            def __init__(self,key):self.key=key
            def download_as_bytes(self):
                calls.append(self.key)
                return raw if self.key==V55_R12_HISTORICAL_REGISTRY_KEY else b'changed mutable bytes'
        class Bucket:
            def blob(self,key):return Blob(key)
        class GCS:
            def bucket(self,name):return Bucket()
        receipts={V55_R12_HISTORICAL_REGISTRY_NAME:{'uri':'gs://fixture/research/ncaaf/v55/'+V55_R12_HISTORICAL_REGISTRY_NAME,'sha256':V55_R12_HISTORICAL_REGISTRY_SHA}}
        from unittest.mock import patch
        with patch.dict(os.environ,{'NCAAF_V55_R12_PINNED_REGISTRY_URI':''}):
            require(_v55_r7_read_source(GCS(),receipts,V55_R12_HISTORICAL_REGISTRY_NAME)==raw,'original archive not read')
            require(calls==[V55_R12_HISTORICAL_REGISTRY_KEY],'mutable original registry accessed')
            try:_v55_r7_read_source(GCS(),{V55_R12_HISTORICAL_REGISTRY_NAME:dict(receipts[V55_R12_HISTORICAL_REGISTRY_NAME],sha256=sha('wrong'))},V55_R12_HISTORICAL_REGISTRY_NAME)
            except ValueError:pass
            else:raise AssertionError('hash mismatch accepted')
        require(hashlib.sha256(raw).hexdigest()==V55_R12_HISTORICAL_REGISTRY_SHA,'archive bytes drifted')
        return 'Existing embedded original archive is read at its checksum-addressed URI; a changed mutable registry is not trusted.'
    test('r21_archive_pin_resolution',r21_archive_source_resolution)
    def r21_research_publication_and_board():
        from unittest.mock import patch
        from types import SimpleNamespace
        import google.cloud as cloud
        import ncaaf_v55_board as boardmod
        import ncaaf_v55_backend as backendmod
        class FakeBQ:
            def __init__(self):self.rows=[];self.calls=[]
            def insert_rows_json(self,table,rows,row_ids=None):
                self.calls.append(rows[0]['record_kind']); self.rows.extend(dict(x) for x in rows);return []
            def query(self,q,job_config=None):
                self.calls.append('READ'); chosen=self.rows if "record_kind='DATA'" not in q else [x for x in self.rows if x['record_kind']=='DATA']
                # read_published_latest uses COMPLETE subquery, so the newest full pair is returned.
                return SimpleNamespace(result=lambda:[SimpleNamespace(**x) for x in chosen])
        fake_module=SimpleNamespace(QueryJobConfig=lambda **kw:kw,ScalarQueryParameter=lambda *a:a)
        fake=FakeBQ(); fixture=pd.DataFrame([{'Game_ID':'R17-ISOLATED-FIXTURE','Game_Start_UTC':kick,'Home_Team':'Home','Away_Team':'Away','Matchup':'Away @ Home'}])
        e=event('CORE'); h={'status':'PINNED_HISTORY_READ','r4_qualification':{'backend_revision':'R21_TEST','historical_proof_ready':0},'r4_candidates':candidates([e])[1]}
        shadow={'scored_market_sides':2,'scored_games':1,'r20_final_seven_brain_reconciliation':{'exact_current_capture_counts':{'CORE':1}}}
        with patch.dict(os.environ,{'NCAAF_V55_BET_AUTHORITY_MODE':'OFF'}),patch.object(cloud,'bigquery',fake_module,create=True),patch.object(boardmod,'_ensure_table',lambda client:None),patch.object(boardmod,'_utcnow',lambda:at),patch.object(sys.modules[__name__],'read_current_cfbd_fixture_slate',lambda client,**kwargs:(fixture,{})):
            result=_v55_r21_publish_from_completed_score([],quotes,[e],h,shadow,now=at,client=fake)
            require(result['status']=='PASS' and result['authorized_bets']==0 and fake.calls==['DATA','READ','COMPLETE'],'publication sequencing or authority leak')
            frame,meta=boardmod.read_published_latest(bq_client=fake)
            require(meta['r21_board_mode']=='RESEARCH_BOARD_AUTHORITY_OFF' and meta['publication_status']=='PASS','snapshot readback failed')
            slate,view=boardmod.r21_dashboard_rows(frame,meta,now=at)
            require(len(slate)==1 and len(view)==1 and view[0]['Status']=='RESEARCH ONLY','research candidate display failed')
            stale_slate,stale_view=boardmod.r21_dashboard_rows(frame,meta,now=at+timedelta(hours=4))
            require(not stale_view and stale_slate[0]['Action']=='STALE','expired publication visible')
            # Publication reader also masks stale nested research payloads.
            with patch.object(boardmod,'_utcnow',lambda:at+timedelta(hours=4)):
                stale_frame,stale_meta=boardmod.read_published_latest(bq_client=fake)
                require(stale_meta['publication_status']=='STALE_MARKET' and stale_frame.iloc[0]['V55_Unified_Candidates_JSON']=='[]','stale nested quote data retained')
            with patch.dict(os.environ,{'NCAAF_V55_BET_AUTHORITY_MODE':'ON'}):
                try:_v55_r21_publish_from_completed_score([],quotes,[e],h,shadow,now=at,client=fake)
                except RuntimeError:pass
                else:raise AssertionError('authority ON allowed in research publisher')
        return 'Mock BigQuery DATA/readback/COMPLETE, actual board reader, research-only rendering and stale masking; no live writes.'
    test('r21_research_publication_and_board_readback',r21_research_publication_and_board)
    coverage={f:{'producer':'NOT_EXERCISED','handoff_fixture':next(c['status'] for c in checks if c['test']=='handoff_'+f)} for f in sorted(BRAINS)}
    if args.audit:
        def archived():
            if args.audit.startswith('gs://'):
                from google.cloud import storage
                b,k=args.audit[5:].split('/',1); doc=json.loads(storage.Client().bucket(b).blob(k).download_as_bytes())
            else:doc=json.loads(Path(args.audit).read_bytes())
            require(doc.get('bet_authority')==0,'expected shadow audit')
            h=doc['scoring']['saved_historical_direction_research']; q=h['r4_qualification']; ref=q['r14_original_capture_reference_grades']; trace=_v55_r16_handoff_report(ref,h['r4_candidates'])
            require(all(x['authority_status']!='HOLD_NO_EXACT_R4_CANDIDATE' for x in trace['picks']),'archived candidate mismatch')
            for f in coverage:
                c=trace['by_family'].get(f,{})
                coverage[f]['archived_handoff_picks']=c.get('traced_picks',0)
                coverage[f]['archived_graded_picks']=c.get('graded_picks',0)
                coverage[f]['archived_recipe_linked_picks']=c.get('recipe_linked_picks',0)
            return {'audit_created_at':doc.get('created_at_utc'),'audit_revision':q.get('backend_revision'),'traced_picks':len(trace['picks']),'not_a_producer_replay':True}
        test('archived_original_capture_handoff',archived)
    failures=sum(c['status']=='FAIL' for c in checks)
    report=dict(schema='R17_ISOLATED_INTEGRATION_TEST_V1',status='FAIL' if failures else 'PASS_HANDOFF_TESTS_ONLY',checks=checks,by_family=coverage,full_integration='NOT_EXERCISED',bet_authority=0,live_writes=0,limitations=['No live producer end-to-end execution or actual cloud connectivity; positive proof and board publication tests use isolated fixtures.','Synthetic fixtures cannot certify real signals or qualification.'])
    output=json.dumps(report,indent=2,sort_keys=True)
    if args.out:
        if '://' in args.out:raise ValueError('LOCAL_OUTPUT_ONLY')
        Path(args.out).write_text(output+'\n')
    print(output)
    return 1 if failures else (2 if args.require_complete else 0)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='refresh-research-board':
        os.environ['NCAAF_V55_CUTOVER_MODE']='RESEARCH_BOARD'
        os.environ['NCAAF_V55_BET_AUTHORITY_MODE']='OFF'
        result=run_backend_refresh()
        print(json.dumps(result,sort_keys=True,default=str))
        raise SystemExit(0 if result.get('status')=='PASS' else 1)
    if len(sys.argv)>1 and sys.argv[1]=='integration-test':
        raise SystemExit(integration_test_main(sys.argv[2:]))
    if len(sys.argv)>1 and sys.argv[1]=='recover-cfbd-sources':
        raise SystemExit(recover_cfbd_sources_main(sys.argv[2:]))
    if len(sys.argv)>1 and sys.argv[1]=='refresh-qb':
        raise SystemExit(refresh_qb_main(sys.argv[2:]))
    if len(sys.argv)>1 and sys.argv[1]=='activate':
        raise SystemExit(activation_main(sys.argv[2:]))
    raise SystemExit(main())



def render_v55_miner_live_screen(audit_document, *, st=None):
    """Optional Streamlit research diagnostics panel for an existing V55 app.

    Pass the complete live-scoring audit JSON or its published_miner_library
    stage. This function displays evidence only, and never modifies any picks.
    In the Streamlit dashboard, call:
        backend.render_v55_miner_live_screen(latest_audit_json)
    """
    if st is None:
        import streamlit as st
    report=(audit_document or {}).get('stages',{}).get('published_miner_library')
    if report is None:
        report=audit_document or {}
    screen=report.get('live_screen_inputs') or {}
    st.subheader('NCAAF V5.5 · Frozen Miner atoms & seven-brain inputs')
    st.caption('Research diagnostics only. Missing inputs are never interpreted as FALSE or as a betting recommendation.')
    if screen.get('schema')!='NCAAF_V55_LIVE_SCREEN_ATOMS_V1':
        st.info('Per-game atom coverage is not in this audit. Deploy the updated backend and run the live audit.')
        return
    markets=report.get('by_market') or {}
    st.write('Frozen library rules:',screen.get('rules_in_frozen_library',0),
             '· evaluated game/markets:',screen.get('game_markets_evaluated',0))
    with st.expander('Coverage across all frozen atoms and systems',expanded=False):
        for market_name in ('spreads','h2h','totals'):
            details=markets.get(market_name,{})
            st.markdown('**'+market_name.upper()+'**')
            atoms=details.get('atom_coverage') or {}
            if atoms:
                st.dataframe([{'atom':name,**counts} for name,counts in sorted(atoms.items())],
                             use_container_width=True,hide_index=True)
            else:
                st.info('No evaluated atoms for this market')
            systems=details.get('system_coverage') or {}
            if systems:
                st.dataframe([{'frozen_system_id':name,**counts} for name,counts in sorted(systems.items())],
                             use_container_width=True,hide_index=True)
    sources=screen.get('source_evidence') or {}
    with st.expander('Seven-brain and source coverage',expanded=False):
        for fam in screen.get('all_seven_brains_expected') or []:
            st.write(fam,':',sources.get('original_events_by_brain',{}).get(fam,0),
                     'accepted original events in configured manifest')
        st.json({k:v for k,v in sources.items() if k!='original_events_by_brain'},expanded=False)
    games=screen.get('game_markets') or {}
    if not games:
        st.warning('No eligible priced game/market pairs were evaluated in this audit.')
        return
    choice=st.selectbox('Game · market',sorted(games),key='v55_live_atom_game_market')
    game=games[choice]
    st.write(game.get('matchup') or (
        game.get('away_team','')+' @ '+game.get('home_team','')),
        '·',game.get('market'),'·',game.get('book'))
    st.json(game.get('source_status') or {},expanded=False)
    values=game.get('atom_values') or {}
    st.markdown('**Frozen atom inputs**')
    st.dataframe([{'atom':name,'status':value} for name,value in sorted(values.items())],
                 use_container_width=True,hide_index=True)
    st.markdown('**Frozen system evaluations**')
    statuses=game.get('system_status') or {}
    st.dataframe([{'system_id':name,'status':value} for name,value in sorted(statuses.items())],
                 use_container_width=True,hide_index=True)
    with st.expander('Available input field names (not values)'):
        st.write(game.get('available_source_fields') or [])
