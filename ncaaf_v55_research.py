#!/usr/bin/env python3
"""NCAAF V5.5 canonical research: evidence/ROI and expanding-origin ML training.

Input is the ORIGINAL, PRE-GAME captured seven-brain bet-event ledger. This file
never infers original signals/quotes from retrospective context. It discovers
hypotheses ONLY from discovery-period events, verifies rule freeze provenance,
tests audited chronological folds or 2026+ OOS, calculates realized per-unit betting ROI, and
publishes a hash-checked registry only when the capture audit is independently
attested. ML training is research-only, produces separately versioned artifacts,
and cannot bypass the original ROI certification or live betting safeguards.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, itertools, json, math, os, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SCHEMA='NCAAF-V55-TWO-ENGINE-ROI-REGISTRY-V1'
BRAINS=frozenset(('CORE','STAT','SYSTEM_MINER','PATHI','BIG_AL','PREDICTION_TRACKER','MARKET_RICH'))
MARKETS=frozenset(('spreads','h2h','totals'))
CERT_STATUS='VALIDATED_OOS_BETTING_ROI'
REQUIRED=('game_id','season','market','side','book','odds','kickoff_utc','quote_observed_at_utc',
          'signal_observed_at_utc','feature_asof_utc','source_family','system_id',
          'evidence_family_key','home_score','away_score','signal_capture_ref','quote_capture_ref',
          'definition_frozen_at_utc','selection_end_season','frozen_definition_sha256')
AUDIT_BOOL=('original_signal_capture_verified','original_price_capture_verified',
            'feature_vintage_verified','final_score_identity_verified',
            'all_signal_occurrences_accounted_for','no_retroactive_signal_reconstruction',
            'selection_freeze_verified','test_universe_complete')

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False,default=str).encode()).hexdigest()

def clock(v):
    try:
        d=datetime.fromisoformat(str(v).replace('Z','+00:00'))
        return d.astimezone(timezone.utc) if d.tzinfo else None
    except (TypeError, ValueError, OverflowError):return None

def num(v):
    try:
        n=float(v);return n if math.isfinite(n) else None
    except (TypeError,ValueError):return None

def yes(v):return v is True or str(v).strip().lower() in ('true','1','yes')

def normal_market(v):
    s=str(v or '').lower().strip()
    return {'spread':'spreads','ats':'spreads','moneyline':'h2h','ml':'h2h','total':'totals'}.get(s,s)

def normal_family(v):
    s=str(v or '').upper().strip()
    return {'PT':'PREDICTION_TRACKER','MINER':'SYSTEM_MINER','BIGAL':'BIG_AL'}.get(s,s)

def odds_profit(odds):
    v=num(odds)
    if v is None or (-100<v<100):return None
    return v/100 if v>=100 else 100/(-v)

def grade(market,side,line,home,away):
    h,a=num(home),num(away)
    if h is None or a is None or h<0 or a<0 or h!=int(h) or a!=int(a):return None
    m=normal_market(market);s=str(side or '').upper();l=num(line)
    if m=='h2h':score=h-a if s=='HOME' else a-h if s=='AWAY' else None
    elif m=='spreads':score=(h-a if s=='HOME' else a-h if s=='AWAY' else 0)+l if l is not None and s in ('HOME','AWAY') else None
    elif m=='totals':score=(h+a-l)*(1 if s=='OVER' else -1) if l is not None and s in ('OVER','UNDER') else None
    else:score=None
    if score is None:return None
    return 'WIN' if score>1e-7 else 'LOSS' if score< -1e-7 else 'PUSH'

def row_normal(raw):
    miss=[x for x in REQUIRED if x not in raw or raw[x] is None or str(raw[x]).strip()=='']
    if miss:raise ValueError('MISSING_FIELDS:'+','.join(miss[:8]))
    fam=normal_family(raw['source_family']);m=normal_market(raw['market']);side=str(raw['side']).upper().strip()
    if fam not in BRAINS or m not in MARKETS or side not in (('OVER','UNDER') if m=='totals' else ('HOME','AWAY')):
        raise ValueError('INVALID_BRAIN_MARKET_SIDE')
    kick,quote,obs,feat,freeze=[clock(raw[k]) for k in ('kickoff_utc','quote_observed_at_utc','signal_observed_at_utc','feature_asof_utc','definition_frozen_at_utc')]
    if None in (kick,quote,obs,feat,freeze) or not feat<=obs<=quote<kick or (quote-obs).total_seconds()>5400:
        raise ValueError('POSTGAME_OR_UNVERIFIED_TIMESTAMP')
    season=int(raw['season']);select_end=int(raw['selection_end_season'])
    if not (2013<=season<=2026 and 2013<=select_end<=2025 and kick.year in (season,season+1)):
        raise ValueError('INVALID_SEASON')
    if freeze>obs or select_end>=season:
        raise ValueError('RULE_NOT_FROZEN_BEFORE_ORIGINAL_GAME_SIGNAL')
    if len(str(raw['frozen_definition_sha256']).strip())!=64 or any(c not in '0123456789abcdef' for c in str(raw['frozen_definition_sha256']).lower()):
        raise ValueError('MISSING_FROZEN_DEFINITION_HASH')
    for k in ('original_pregame_signal_verified','original_pregame_quote_verified','feature_vintage_verified'):
        if not yes(raw.get(k)):raise ValueError('SOURCE_CAPTURE_NOT_VERIFIED:'+k)
    line=num(raw.get('line'))
    if m!='h2h' and (line is None or line*2!=round(line*2)):
        raise ValueError('INVALID_HALF_POINT_LINE')
    if m=='h2h':line=None
    odds=num(raw['odds']);gain=odds_profit(odds)
    if gain is None:raise ValueError('INVALID_PRICE')
    res=grade(m,side,line,raw['home_score'],raw['away_score'])
    if res is None:raise ValueError('INVALID_SCORES')
    game=str(raw['game_id']).strip();book=str(raw['book']).lower().strip()
    if not game or not book:raise ValueError('MISSING_GAME_OR_BOOK')
    return dict(game_id=game,season=season,market=m,side=side,book=book,line=line,odds=odds,
        kickoff=kick,quote=quote,observed=obs,feature=feat,freeze=freeze,selection_end=select_end,
        family=fam,system_id=str(raw['system_id']).strip(),dependency=str(raw['evidence_family_key']).upper().strip(),
        component=fam+'|'+str(raw['system_id']).strip(),hash=str(raw['frozen_definition_sha256']).lower(),
        signal_ref=str(raw['signal_capture_ref']).strip(),price_ref=str(raw['quote_capture_ref']).strip(),
        home=int(float(raw['home_score'])),away=int(float(raw['away_score'])),result=res,
        profit=(gain if res=='WIN' else -1.0 if res=='LOSS' else 0.0))

def line_movement_research(groups, *, movement_points=(0.5, 1.0, 2.0, 3.0, 4.0, 6.0)):
    """Measure how existing betting results change at *hypothetical* tougher lines.

    Each recorded final score allows exact ATS/push settlement at another line,
    independent of whether a book ever quoted it. These are line-sensitivity
    outcomes, NEVER a claim that the alternative was a priced/executable bet.

    Independently, inspect *actual captured quote sequences* to describe
    opening-to-later line movement. A movement is observed only if two original
    pregame quote snapshots exist for the same game/market/side/book; a final
    outcome by itself is never labeled an 'overmove'.
    """
    unique={}
    for g in groups:
        r=g['record']
        key=(r['game_id'],r['market'],r['side'],r['book'],r['line'],r['quote'],r['odds'])
        unique[key]=r
    graded=list(unique.values())
    simulations={}
    for points in movement_points:
        if points<=0 or int(points*2)!=points*2:raise ValueError('INVALID_MOVEMENT_STEP')
        counters=Counter()
        games=set()
        for r in graded:
            if r['market'] not in ('spreads','totals'):continue
            # Moving the offer against the selected position always makes
            # the bet harder to win. For spreads, fewer awarded points is
            # harder for HOME or AWAY; for totals, OVER needs a higher total
            # and UNDER needs a lower total.
            alternate=(r['line']-points if r['market']=='spreads' or r['side']=='UNDER'
                       else r['line']+points)
            result=grade(r['market'],r['side'],alternate,r['home'],r['away'])
            counters[r['result']+'->'+result]+=1
            games.add(r['game_id'])
        if counters:
            simulations[str(points)]={
                'original_quote_rows':sum(counters.values()),
                'unique_games':len(games),
                'wins_turning_into_push_or_loss':sum(v for k,v in counters.items()
                                                    if k.startswith('WIN->') and k!='WIN->WIN'),
                'graded_outcome_transitions':dict(sorted(counters.items())),
                'alternative_line_executable_quote_claimed':False,
                'alternative_line_roi_certified':False}
    chains=defaultdict(list)
    for r in graded:
        if r['market'] in ('spreads','totals'):
            chains[(r['game_id'],r['market'],r['side'],r['book'])].append(r)
    observed=Counter()
    movement_examples=[]
    for key,chain in chains.items():
        chain.sort(key=lambda x:(x['quote'],x['price_ref']))
        first,last=chain[0],chain[-1]
        if first['quote']==last['quote'] or first['line']==last['line']:continue
        # Opening/last in this chain mean earliest/latest *captured*, not
        # necessarily the market's official opening/closing line.
        adverse=(first['line']-last['line'] if first['market']=='spreads' or first['side']=='UNDER'
                 else last['line']-first['line'])
        direction='ADVERSE' if adverse>0 else 'FAVORABLE'
        band='3_PLUS' if abs(adverse)>=3 else '1_TO_UNDER_3' if abs(adverse)>=1 else 'UNDER_1'
        observed[direction+'_'+band]+=1
        before=grade(first['market'],first['side'],first['line'],first['home'],first['away'])
        after=grade(last['market'],last['side'],last['line'],last['home'],last['away'])
        observed['ACTUAL_OBSERVED_QUOTES_'+before+'_TO_'+after]+=1
        if len(movement_examples)<20:
            movement_examples.append({'game_id':key[0], 'market':key[1], 'side':key[2],
                'book':key[3], 'earliest_captured_line':first['line'],
                'latest_captured_line':last['line'], 'adverse_points':adverse,
                'earliest_capture_utc':first['quote'].isoformat(),
                'latest_capture_utc':last['quote'].isoformat(),
                'earliest_grade':before,'latest_grade':after})
    return {'method':'REGRADING_AT_ALTERNATIVE_LINES_AND_CAPTURED_MARKET_MOVES',
            'alternative_spread_totals_scenarios':simulations,
            'observed_original_quote_movement_counts':dict(sorted(observed.items())),
            'observed_move_examples':movement_examples,
            'status':'DESCRIPTIVE_ONLY_REQUIRES_FROZEN_DISCOVERY_AND_OOS_VALIDATION',
            'not_a_certified_betting_edge':True}

def _stratum(r):
    # Executed-wager ROI uses its original sportsbook line and odds. A -3
    # historical result ALSO contributes to hypothetical -6 line sensitivity
    # in line_movement_research(), but not as a fabricated -6 priced wager.
    return (r['market'],r['side'],r['book'],r['line'])

def _group(rows):
    """One original quote per game/side/book/line, containing fired systems.

    Conflicting grade, timestamp, or prices for a purported shared quote HOLD
    the entire ledger. One historical event never counts twice in a system.
    """
    out={}
    for r in rows:
        key=(r['game_id'],)+_stratum(r)
        g=out.setdefault(key,{'components':{},'record':r})
        p=g['record']
        if (p['home'],p['away'],p['kickoff'])!=(r['home'],r['away'],r['kickoff']):
            raise ValueError('CONFLICTING_FINAL_OR_KICKOFF:'+r['game_id'])
        if abs(p['odds']-r['odds'])>1e-6 or p['quote']!=r['quote']:
            # Do not combine systems fired at different quotes/prices.
            # Preserve disjoint quote observations by keying on actual quote.
            key=key+(r['quote'].isoformat(),r['odds'])
            g=out.setdefault(key,{'components':{},'record':r})
        existing=g['components'].get(r['component'])
        if existing and existing['dependency']!=r['dependency']:
            raise ValueError('INCONSISTENT_EVIDENCE_DEPENDENCY')
        if existing is None or r['observed']<existing['observed']:
            g['components'][r['component']]=r
    return list(out.values())

def _return_lower(profits,alpha):
    # Hoeffding's one-sided conservative bound on actual per-dollar returns.
    # Unlike a sample-variance t interval, this does not report zero uncertainty
    # when every observed wager wins. Bonferroni adjusts all tested rules.
    n=len(profits)
    if n<2 or not 0<alpha<1:return None
    lo=-1.0;hi=max(0.0,max(profits))
    return sum(profits)/n-(hi-lo)*math.sqrt(math.log(1/alpha)/(2*n))

def _audit_ok(audit,source_sha):
    return (isinstance(audit,dict) and audit.get('status')=='PASS'
        and audit.get('observations_sha256')==source_sha
        and all(yes(audit.get(k)) for k in AUDIT_BOOL)
        and bool(audit.get('independent_capture_audit_ref')))

def candidate_combinations(eligible,max_combo=7):
    """Enumerate all 1..7 distinct-brain-family combinations, no CORE gate.

    Different systems in one brain are not automatically independent support.
    They remain alternative choices within that family; a rule may already
    encode multi-system Miner confluence in its frozen definition.
    """
    families=defaultdict(list)
    for system,rec in eligible.items():
        families[rec['family']].append(system)
    names=sorted(families)
    for n in range(1,min(max_combo,len(names))+1):
        for fams in itertools.combinations(names,n):
            for parts in itertools.product(*(sorted(families[f]) for f in fams)):
                if len({eligible[k]['dependency'] for k in parts})==len(parts):
                    yield parts

def research(records,*, capture_audit=None, source_sha256=None, holdout_start=2024,
             min_train_games=20,min_oos_games=100,min_year_games=25,min_roi=.02,max_combo=7):
    """Discover all observed single/pair hypotheses from TRAIN only, then OOS.

    A rule discovered/frozen in 2025 cannot be independently certified on 2024
    or 2025. We require pre-holdout freeze proof for each component; new 2025
    rules must await independently locked 2026+ evidence.
    """
    if hasattr(records,'to_dict'):records=records.to_dict('records')
    if not isinstance(records,list):records=list(records)
    source_sha256=source_sha256 or digest(records)
    diag=Counter();clean=[]
    for raw in records:
        try:clean.append(row_normal(raw))
        except (ValueError,TypeError) as e:diag[str(e)]+=1
    root={'schema':SCHEMA,'policy':'HISTORICAL_BETTING_ROI_NOT_PREDICTIVE_PROBABILITY',
          'version':'two-authoritative-engines-r1','created_utc':datetime.now(timezone.utc).isoformat(),
          'source_sha256':source_sha256,'capture_audit_sha256':digest(capture_audit) if capture_audit else None,
          'holdout_start':holdout_start,'raw_rows':len(records),'clean_rows':len(clean),
          'invalid_rows':dict(diag),'certificates':[],'rejected':{},'research_only':True,
          'historical_price_scope':'EXACT_SPORTSBOOK_AND_LINE'}
    if diag:
        root['status']='HOLD_INVALID_OR_INCOMPLETE_ORIGINAL_CAPTURE';return _seal(root)
    if not clean:
        root['status']='HOLD_NO_ORIGINAL_PREGAME_BET_EVENTS';return _seal(root)
    try:
        identities={}
        for r in clean:
            identity=(r['home'],r['away'],r['kickoff'])
            old=identities.setdefault(r['game_id'],identity)
            if identity!=old:raise ValueError('CONFLICTING_FINALS_OR_KICKOFF:'+r['game_id'])
        groups=_group(clean)
    except ValueError as e:
        root['status']='HOLD_CONFLICTING_SOURCE';root['error']=str(e);return _seal(root)
    # Actual unit-stake ROI from independently provided original game/price
    # observations. This descriptive result is NOT an OOS certificate. It lets
    # research expose prices, graded outcomes, and available betting ROI even
    # when an external source-capture attestation is still missing.
    descriptive={}
    sample_quotes={}
    for g in groups:
        r=g['record']
        key=(r['game_id'],r['market'],r['side'],r['book'],r['line'],r['quote'],r['odds'])
        sample_quotes[key]=r
    for m in sorted(MARKETS):
        ms=[r for r in sample_quotes.values() if r['market']==m]
        if ms:
            descriptive[m]={'unique_graded_bet_quotes':len(ms),
                            'wins':sum(r['result']=='WIN' for r in ms),
                            'losses':sum(r['result']=='LOSS' for r in ms),
                            'pushes':sum(r['result']=='PUSH' for r in ms),
                            'descriptive_realized_roi':sum(r['profit'] for r in ms)/len(ms),
                            'independent_out_of_sample':False}
    root['historical_roi_diagnostics']=descriptive
    root['line_movement_research']=line_movement_research(groups)
    if not _audit_ok(capture_audit,source_sha256):
        root['status']='HOLD_INDEPENDENT_ORIGINAL_CAPTURE_AUDIT_REQUIRED';return _seal(root)
    # Train-only selection from components that were demonstrably frozen before
    # 2024. No OOS outcome can create a new candidate or price stratum.
    train=[g for g in groups if g['record']['season']<holdout_start]
    counts=Counter();meta={};train_seen=set()
    for g in train:
        r=g['record'];stratum=_stratum(r)
        eligible={k:v for k,v in g['components'].items()
                  if v['selection_end']<holdout_start and v['freeze']<datetime(holdout_start,1,1,tzinfo=timezone.utc)}
        for pair in candidate_combinations(eligible,max_combo):
            hypo=(stratum,pair)
            if (hypo,r['game_id']) not in train_seen:
                counts[hypo]+=1
                train_seen.add((hypo,r['game_id']))
            proof=tuple((k,eligible[k]['hash'],eligible[k]['selection_end'],eligible[k]['freeze'].isoformat(),eligible[k]['dependency']) for k in pair)
            if hypo in meta and meta[hypo]!=proof:raise ValueError('SYSTEM_DEFINITION_CHANGED_INSIDE_DISCOVERY')
            meta[hypo]=proof
            if len(meta)>250000:
                root['status']='HOLD_EXHAUSTIVE_HYPOTHESIS_BUDGET_EXCEEDED'
                root['explored_hypotheses']=len(meta)
                return _seal(root)
    hypotheses=sorted((h for h,n in counts.items() if n>=min_train_games),key=str)
    root['train_games']=len({g['record']['game_id'] for g in train})
    root['tested_hypotheses']=len(hypotheses)
    root['historical_source_seasons']=sorted(set(x['season'] for x in clean))
    if not hypotheses:
        root['status']='HOLD_NO_FROZEN_PRE_HOLDOUT_HYPOTHESES';return _seal(root)
    # Frozen selection universe includes ALL train-selected combinations, not
    # merely combinations that happened to be profitable later.
    half={} ;hset=set(hypotheses)
    oos_groups=[g for g in groups if g['record']['season']>=holdout_start]
    for g in oos_groups:
        r=g['record'];stratum=_stratum(r);eligible=g['components']
        for pair in candidate_combinations(eligible,max_combo):
            hypo=(stratum,pair)
            if hypo not in hset:continue
            proof=tuple((k,eligible[k]['hash'],eligible[k]['selection_end'],eligible[k]['freeze'].isoformat(),eligible[k]['dependency']) for k in pair)
            if proof!=meta[hypo] or any(eligible[k]['selection_end']>=r['season'] or eligible[k]['freeze']>=r['observed'] for k in pair):
                continue
            key=(hypo,r['game_id'])
            prev=half.get(key)
            # Earliest original quote wins; no outcome-based price shopping.
            if prev is None or (r['quote'],r['book'])<(prev['quote'],prev['book']):half[key]=r
    alpha=.05/len(hypotheses)
    for hypo in hypotheses:
        (market,side,book,line),parts=hypo
        matches=sorted((r for (h,_),r in half.items() if h==hypo),key=lambda r:(r['kickoff'],r['game_id']))
        n=len(matches);profits=[r['profit'] for r in matches];yrs=defaultdict(list)
        for r in matches:yrs[r['season']].append(r['profit'])
        roi=sum(profits)/n if n else None
        lower=_return_lower(profits,alpha) if n>1 else None
        problems=[]
        if n<min_oos_games:problems.append('OOS_GAME_SAMPLE_INSUFFICIENT')
        if len(yrs)<2:problems.append('OOS_SEASONS_INSUFFICIENT')
        if any(len(v)<min_year_games or sum(v)<=0 for v in yrs.values()):problems.append('OOS_SEASON_STABILITY_FAILED')
        if roi is None or roi<min_roi:problems.append('OOS_REALIZED_ROI_BELOW_MIN')
        if lower is None or lower<=0:problems.append('MULTIPLICITY_ADJUSTED_OOS_ROI_BOUND_NOT_POSITIVE')
        identifier=digest((market,side,book,line,parts))[:24]
        if problems:
            root['rejected'][identifier]={'holds':problems,'market':market,'side':side,'book':book,'line':line,
                                          'components':list(parts),'oos_games':n,'roi':roi,'roi_lower':lower}
            continue
        proof=meta[hypo]
        cert={'id':identifier,'market':market,'side':side,'book':book,'line':line,
              'components':list(parts),'dependencies':{c[0]:c[4] for c in proof},
              'definition_hashes':{c[0]:c[1] for c in proof},
              'freeze_utc':{c[0]:c[3] for c in proof},'selection_end':{c[0]:c[2] for c in proof},
              'oos_unique_games':n,'holdout_seasons':sorted(yrs),
              'by_season':{str(y):{'n':len(v),'roi':sum(v)/len(v)} for y,v in yrs.items()},
              'wins':sum(x['result']=='WIN' for x in matches),
              'losses':sum(x['result']=='LOSS' for x in matches),
              'pushes':sum(x['result']=='PUSH' for x in matches),
              'realized_roi':roi,'oos_roi_lower_adjusted':lower,
              'min_historical_odds':min(x['odds'] for x in matches),
              'observed_odds':sorted({x['odds'] for x in matches}),
              'tested_hypotheses':len(hypotheses),'source_sha256':source_sha256,
              'confidence_method':'ONE_SIDED_BONFERRONI_HOEFFDING_RETURN_BOUND',
              'status':CERT_STATUS}
        root['certificates'].append(cert)
    root['certificates']=sorted(root['certificates'],key=lambda c:c['id'])
    root['status']='PASS_CERTIFIED_ROI_REGISTRY' if root['certificates'] else 'HOLD_NO_OOS_POSITIVE_ROI_EDGES'
    root['research_only']=not bool(root['certificates'])
    root['accepted_edges']=len(root['certificates'])
    return _seal(root)

def _seal(doc):
    doc['certificates_sha256']=digest(doc['certificates'])
    return doc

def _bq_dict(record):
    return dict(record.items()) if hasattr(record,'items') else dict(record)


def _entity_key(name):
    import re
    return re.sub(r'[^a-z0-9]', '', str(name or '').lower())


def _source_research_rows(sql, bq, *, limit=None):
    result=bq.query(sql).result(page_size=10000)
    for idx,row in enumerate(result):
        if limit is not None and idx>=limit:
            break
        yield _bq_dict(row)


def warehouse_replay_existing_sources(*, client=None, project='sharplogger',
                                      dataset='sharp_data', max_quote_rows=200000):
    """Research directly from the EXISTING NCAAF warehouse, no new manifest.

    Three independently labeled lanes:
      A. 2013-25 historically graded ATS at source OPEN/CLOSE spreads, with
         hypothetical movement re-grades. No bookmaker ROI is claimed.
      B. Originally logged sportsbook snapshots with timestamps, odds, and
         verified matching home/away scores; one earliest quote per wager.
         Returns are OBSERVED-PRICE DESCRIPTIVE, NOT certified signal ROI.
      C. CFBD provider archive historical coverage. The provider table has
         no recorded original quote timestamp or spread/totals wager odds,
         so it does not become certified executable ROI.

    A historical snapshot and a score match do NOT establish an originally
    fired betting brain. That requires source-specific signals and freeze proof.
    No BET certificate can be produced from this function alone.
    """
    import re
    from google.cloud import bigquery
    for name,kind in ((project,'project'),(dataset,'dataset')):
        pattern=r'[A-Za-z][A-Za-z0-9_-]*' if kind=='project' else r'[A-Za-z_][A-Za-z0-9_]*'
        if not re.fullmatch(pattern,name):raise ValueError('INVALID_'+kind.upper())
    if max_quote_rows<=0 or max_quote_rows>1000000:raise ValueError('INVALID_REPLAY_ROW_LIMIT')
    bq=client or bigquery.Client(project=project)
    fq=lambda t: '`'+project+'.'+dataset+'.'+t+'`'
    meta=f'`{project}.{dataset}.INFORMATION_SCHEMA.COLUMNS`'
    schema=defaultdict(set)
    for row in _source_research_rows('SELECT table_name,column_name FROM '+meta,bq):
        schema[str(row['table_name'])].add(str(row['column_name']))
    report={'status':'RESEARCH_WAREHOUSE_REPLAY_DIAGNOSTIC_ONLY',
        'source_tables':{},'graded_games':0,'priced_game_wagers':0,
        'unmatched_snapshot_game_keys':0,'rejected_snapshot_rows':dict(),
        'original_brain_signal_provenance_certified':False,
        'historical_executable_roi_certified':False,'bet_authority':0,
        'source_role':'CFBD games/results; historical quotes from original provider/source tables',
        'roi_policy':'RECORDED_PREGAME_PRICE_ROI_DESCRIPTIVE_ONLY; NO_SYNTHETIC_BOOK_PRICES',
        'historical_range':'2013-2025', 'brain_families_requested':sorted(BRAINS),
        'cfbd_role_crosswalk_v5_applied':False,
        'verification_note':'Only source Is_Home team-role rows are graded; independent CFBD stage1 role-crosswalk is NOT claimed by this replay.'}
    hist='ncaaf_historical_core_training_vw'
    hist_need={'Season','Game_Key','Is_Home','Team_Score','Opponent_Score','Opening_Spread',
               'Canonical_Team_Norm','Opponent_Canonical_Team_Norm'}
    hist_missing=sorted(hist_need-schema.get(hist,set()))
    report['source_tables'][hist]={'present':hist in schema,'missing_required_columns':hist_missing}
    games={};summary=defaultdict(Counter);movement=defaultdict(Counter)
    if not hist_missing:
        # One GAME per canonical Game_Key. The HOME side is not inferred from
        # score margin or quote outcomes. Conflicting same-key rows are held.
        close='SAFE_CAST(Consensus_Close_Spread_Audit AS FLOAT64)' if 'Consensus_Close_Spread_Audit' in schema[hist] else 'CAST(NULL AS FLOAT64)'
        sql=(f'SELECT Season,Game_Key,Team_Score,Opponent_Score,Opening_Spread,'
             f'Canonical_Team_Norm,Opponent_Canonical_Team_Norm,{close} AS closing_spread '
             f"FROM {fq(hist)} WHERE CAST(Is_Home AS STRING) IN ('1','true','TRUE') AND Season BETWEEN 2013 AND 2025 "
             f'AND Game_Key IS NOT NULL ORDER BY Season,Game_Key')
        conflicts=set()
        for x in _source_research_rows(sql,bq):
            key=str(x['Game_Key']).strip();year=num(x['Season'])
            h,a=num(x['Team_Score']),num(x['Opponent_Score'])
            if not key or year is None or h is None or a is None:continue
            info={'season':int(year),'home':h,'away':a,
                  'home_team':_entity_key(x['Canonical_Team_Norm']),
                  'away_team':_entity_key(x['Opponent_Canonical_Team_Norm']),
                  'open_spread':num(x['Opening_Spread']),
                  'close_spread':num(x['closing_spread'])}
            if key in games and games[key]!=info:conflicts.add(key)
            else:games[key]=info
        for k in conflicts:games.pop(k,None)
        report['conflicting_result_keys_excluded']=len(conflicts)
        report['graded_games']=len(games)
        for x in games.values():
            yr=x['season']; opening=x['open_spread']; closing=x['close_spread']
            if opening is None:continue
            res=grade('spreads','HOME',opening,x['home'],x['away'])
            summary[yr]['games_with_open_spread']+=1
            summary[yr][f'OPEN_{res}']+=1
            for points in (0.5,1.0,2.0,3.0,4.0,6.0):
                tougher=grade('spreads','HOME',opening-points,x['home'],x['away'])
                movement[str(points)][f'{res}_TO_{tougher}']+=1
            if closing is not None:
                res2=grade('spreads','HOME',closing,x['home'],x['away'])
                summary[yr]['games_with_reference_close']+=1
                summary[yr][f'CLOSE_{res2}']+=1
                summary[yr]['open_to_close_home_spread_changed']+=int(closing!=opening)
        report['historical_spread_ats_by_season']={str(y):dict(v) for y,v in sorted(summary.items())}
        report['counterfactual_tougher_spreads']={p:dict(v) for p,v in sorted(movement.items())}
        report['historical_spread_ats_caveat']='Reference consensus open/close grades are NOT priced book wagers or certified system-edge ROI.'
    # This provider archive was already recovered; do not lose 2013-2025
    # historical line movement coverage just because per-book prices were not
    # captured with independently attested timestamps.
    arc='ncaaf_archive_market_provider_quotes_v1'
    arc_need={'season','game_id','provider','spread_quoted','total_quoted',
              'home_ml_quoted','away_ml_quoted'}
    arc_missing=sorted(arc_need-schema.get(arc,set()))
    report['source_tables'][arc]={'present':arc in schema,'missing_required_columns':arc_missing,
        'original_quote_timestamp_column_present':False,
        'spread_total_odds_columns_present':False}
    if not arc_missing:
        sql=(f'SELECT season,provider,COUNT(*) AS n,COUNT(DISTINCT game_id) AS games, '
             f'COUNTIF(spread_quoted IS NOT NULL) AS spread_quotes, '
             f'COUNTIF(total_quoted IS NOT NULL) AS total_quotes, '
             f'COUNTIF(home_ml_quoted IS NOT NULL OR away_ml_quoted IS NOT NULL) AS ml_quotes '
             f'FROM {fq(arc)} WHERE season BETWEEN 2013 AND 2025 '
             f'GROUP BY season,provider ORDER BY season,provider')
        rows=list(_source_research_rows(sql,bq))
        report['archived_provider_coverage']=[{k:(int(v) if k in ('season','n','games','spread_quotes','total_quotes','ml_quotes') and v is not None else v)
                                              for k,v in r.items()} for r in rows]
        report['archived_provider_quote_rows']=sum(r['n'] for r in report['archived_provider_coverage'])
        report['archived_provider_quote_limitation']='Archive has provider lines and ML quotes but no original observed-at timestamp or spread/totals bet odds: not executable ROI.'
    # Only an actually timestamped pre-kick market quote is allowed into the
    # OBSERVED-PRICE research return lane. Require both normalized team names,
    # exact historical Game_Key, and home/away score from CFBD-derived history.
    snaps='sharp_scores_full'
    snap_need={'Game_Key','Sport','Market','Outcome','Book','Value','Odds_Price',
               'Snapshot_Timestamp','Commence_Hour','Home_Team_Norm','Away_Team_Norm'}
    snap_missing=sorted(snap_need-schema.get(snaps,set()))
    report['source_tables'][snaps]={'present':snaps in schema,'missing_required_columns':snap_missing}
    # Only explicitly named historical expert flags. These are retrospective
    # audit inputs, NEVER fresh Miner mechanism certifications. Exclude
    # DataReady, trusted-rate, context and computed-score fields.
    retro_flags=sorted(c for c in schema.get(snaps,set()) if
         (c.startswith('BigAl_CF') or c.startswith('Pathi_M'))
         and not c.endswith(('_DataReady','_Match_Ratio'))
         and all(token not in c for token in ('Context','Historical','Probability','Posterior','Count')))
    report['retrospective_expert_flag_columns']=retro_flags
    report['seven_brain_status']={
        'CORE':'HISTORICAL_FEATURES_NOT_VERIFIED_ORIGINAL_CORE_PICK',
        'STAT':'CFBD_FEATURES_INPUT_NOT_DIRECTIONAL_EVENT',
        'SYSTEM_MINER':'FROZEN_DEFINITIONS_REQUIRE_POINT_IN_TIME_REPLAY',
        'PATHI':'RETROSPECTIVE_FLAGS_PRESENT_NOT_VINTAGE_CERTIFIED' if any(c.startswith('Pathi_') for c in retro_flags) else 'NO_FLAG_SOURCE',
        'BIG_AL':'RETROSPECTIVE_FLAGS_PRESENT_NOT_VINTAGE_CERTIFIED' if any(c.startswith('BigAl_') for c in retro_flags) else 'NO_FLAG_SOURCE',
        'PREDICTION_TRACKER':'EXTERNAL_ORIGINAL_TRACKER_SIGNAL_JOIN_REQUIRED',
        'MARKET_RICH':'PROVIDER_QUOTES_CONTEXT_NOT_AUTOMATIC_DIRECTIONAL_VOTE'}
    if not snap_missing and games:
        extra_flags=','+','.join('`'+c+'`' for c in retro_flags) if retro_flags else ''
        sql=(f'SELECT Game_Key,Market,Outcome,Book,Value,Odds_Price,Snapshot_Timestamp,'
             f'Commence_Hour,Home_Team_Norm,Away_Team_Norm{extra_flags} '
             f"FROM {fq(snaps)} WHERE UPPER(Sport)='NCAAF' "
             f'AND Snapshot_Timestamp IS NOT NULL AND Commence_Hour IS NOT NULL '
             f'AND Snapshot_Timestamp < Commence_Hour '
             f"AND Snapshot_Timestamp >= TIMESTAMP('2013-01-01') "
             f"AND Snapshot_Timestamp < TIMESTAMP('2026-01-01') "
             f'ORDER BY Snapshot_Timestamp,Game_Key')
        # Enforce a strict practical export budget; report truncation instead
        # of certifying partial tests. Research may still use partial diagnostics.
        rejected=Counter();wagers={};all_quotes=[];expert_events={};count=0
        # A source's Game_Key need not equal its canonical CFBD identifier.
        # Only accept an explicit canonical ID or an exact prior verified
        # native source ID; do not rematch by team/score/date heuristics.
        aliases=defaultdict(set)
        for canonical_id,canonical_game in games.items():
            season=canonical_game.get('season')
            source_id=str(canonical_game.get('source_game_id') or '').strip()
            if source_id and season is not None:
                aliases[(str(season),source_id)].add(canonical_id)
        # Reuse Stage 1 V5.2 identities. Do not create a second fuzzy matcher.
        identity_index={}
        try:
            existing=_source_inventory('sharp-models',None)
            original=[_obj_bytes(existing[n]) for n in (
                'historical_cfbd_game_manifest_v5.csv',
                'historical_cfbd_game_sides_v5.csv',
                'stage1_canonical_ledger_v5_audit.json')]
            identity_index=_verified_snapshot_identity_index(*original)
            report['stage1_identity_reuse']='VERIFIED_HASHED_V5_2'
        except Exception as exc:
            report['stage1_identity_reuse']='HOLD_STAGE1_IDENTITY_UNAVAILABLE:'+type(exc).__name__
        # Canonical-side lookup must corroborate warehouse historical results.
        # Match only unique season, same teams and roles: no score matching.
        game_pair_index=defaultdict(set)
        for hist_key, hist_game in games.items():
            game_pair_index[(hist_game['season'],hist_game['home_team'],hist_game['away_team'])].add(hist_key)
        report['snapshot_key_mapping_policy']='EXACT_NATIVE_OR_VERIFIED_V5_2_DATE_TEAM_ROLE_CROSSWALK'
        report['snapshot_unmatched_key_examples']=[]
        for q in _source_research_rows(sql,bq,limit=max_quote_rows+1):
            count+=1
            if count>max_quote_rows:break
            key=str(q.get('Game_Key') or '').strip()
            g=games.get(key)
            if not g:
                kick=clock(q.get('Commence_Hour'))
                possible=aliases.get((str(kick.year),key),set()) if kick else set()
                if len(possible)==1:
                    g=games[next(iter(possible))]
                    rejected['VERIFIED_NATIVE_GAME_KEY_RECOVERED']+=1
                else:
                    stage1_id,reason=_resolve_exact_snapshot_identity(q,identity_index)
                    # A valid canonical key by itself is not a scored warehouse
                    # game. Confirm exactly one historical result with same year,
                    # teams and roles before allowing grading.
                    hk=game_pair_index.get((kick.year,_entity_key(q.get('Home_Team_Norm')),
                                               _entity_key(q.get('Away_Team_Norm'))),set()) if kick else set()
                    if stage1_id and len(hk)==1:
                        g=games[next(iter(hk))]
                        rejected['VERIFIED_V5_2_ROLE_DATE_CROSSWALK_RECOVERED']+=1
                    else:
                        if stage1_id and len(hk)>1:reason='AMBIGUOUS_HISTORICAL_RESULT_FOR_CANONICAL_GAME'
                        if stage1_id and not hk:reason='NO_MATCHED_HISTORICAL_RESULT_FOR_CANONICAL_GAME'
                        rejected[reason if identity_index else 'NO_EXACT_CANONICAL_GAME_KEY']+=1
                        if len(report['snapshot_unmatched_key_examples'])<12:
                            report['snapshot_unmatched_key_examples'].append({
                                'key':key,'home':str(q.get('Home_Team_Norm') or ''),
                                'away':str(q.get('Away_Team_Norm') or ''),
                                'kickoff':str(q.get('Commence_Hour') or '')})
                        continue
            if (_entity_key(q.get('Home_Team_Norm'))!=g['home_team'] or
                _entity_key(q.get('Away_Team_Norm'))!=g['away_team']):
                rejected['HOME_AWAY_NAMES_OR_ROLE_MISMATCH']+=1;continue
            book=str(q.get('Book') or '').lower().strip()
            market=normal_market(q.get('Market'))
            outcome=_entity_key(q.get('Outcome'))
            if market not in MARKETS or not book:
                rejected['UNKNOWN_MARKET_OR_BOOK']+=1;continue
            if market=='totals':side='OVER' if outcome=='over' else 'UNDER' if outcome=='under' else None
            else:side='HOME' if outcome in ('home',g['home_team']) else 'AWAY' if outcome in ('away',g['away_team']) else None
            if not side:
                rejected['UNMAPPED_QUOTE_SIDE']+=1;continue
            observed=clock(q.get('Snapshot_Timestamp'));kickoff=clock(q.get('Commence_Hour'))
            if not observed or not kickoff or observed>=kickoff:
                rejected['INVALID_PREGAME_CAPTURE_TIME']+=1;continue
            odds=num(q.get('Odds_Price'));line=num(q.get('Value'))
            if odds_profit(odds) is None:
                rejected['MISSING_EXECUTABLE_PRICE']+=1;continue
            if market!='h2h' and line is None:
                rejected['MISSING_BET_LINE']+=1;continue
            res=grade(market,side,line,g['home'],g['away'])
            if res is None:
                rejected['UNGRADABLE_QUOTE']+=1;continue
            profit=odds_profit(odds) if res=='WIN' else -1.0 if res=='LOSS' else 0.0
            entry={'game_id':str(g.get('cfbd_game_id') or key),'market':market,'side':side,'line':line if market!='h2h' else None,
                   'book':book,'odds':odds,'quote':observed,'result':res,'profit':profit,
                   'home':g['home'],'away':g['away'],'season':g['season'],
                   'price_ref':key+'|'+book+'|'+observed.isoformat()}
            all_quotes.append({'record':entry})
            for flag in retro_flags:
                if num(q.get(flag)) != 1.0:continue
                syskey=(flag,key,market,side,book)
                prior=expert_events.get(syskey)
                if prior is None or entry['quote']<prior['quote']:
                    expert_events[syskey]=entry
            wk=(key,market,side,book)
            prev=wagers.get(wk)
            if prev is None or (entry['quote'],entry['line'] or 0)<(prev['quote'],prev['line'] or 0):
                wagers[wk]=entry
        report['source_tables'][snaps]['query_rows_scanned']=min(count,max_quote_rows)
        report['source_tables'][snaps]['hit_row_limit']=count>max_quote_rows
        report['rejected_snapshot_rows']=dict(rejected)
        report['unmatched_snapshot_game_keys']=rejected['NO_EXACT_CANONICAL_GAME_KEY']
        report['priced_game_wagers']=len(wagers)
        by_season_market=defaultdict(list)
        for v in wagers.values():by_season_market[(v['season'],v['market'])].append(v)
        report['observed_price_roi_by_year_market']=[
            {'season':year,'market':market,'unique_wagers':len(ws),
             'wins':sum(x['result']=='WIN' for x in ws),
             'losses':sum(x['result']=='LOSS' for x in ws),
             'pushes':sum(x['result']=='PUSH' for x in ws),
             'unit_stake_roi':sum(x['profit'] for x in ws)/len(ws),
             'hypothesis_selection':'NONE: market-wide descriptive, not a betting strategy',
             'original_brain_signal_matched':False,
             'bet_authority':0} for (year,market),ws in sorted(by_season_market.items())]
        expert_returns=defaultdict(list)
        for (system,game,market,side,book),rec in expert_events.items():
            expert_returns[(system,market)].append(rec)
        report['retrospective_expert_flag_roi']=[
            {'system':system,'family':'BIG_AL' if system.startswith('BigAl_') else 'PATHI',
             'market':market,'unique_game_wagers':len({r['game_id'] for r in ws}),
             'wins':sum(r['result']=='WIN' for r in ws),
             'losses':sum(r['result']=='LOSS' for r in ws),
             'pushes':sum(r['result']=='PUSH' for r in ws),
             'descriptive_unit_stake_roi':sum(r['profit'] for r in ws)/len(ws),
             'original_signal_capture_verified':False,'bet_authority':0}
            for (system,market),ws in sorted(expert_returns.items())]
        if all_quotes:
            report['observed_price_line_movement']=line_movement_research(all_quotes)
            report['observed_price_line_movement']['description']='Within-book pregame quote-to-quote movement and counterfactual cover regrading; NOT an overmove strategy certificate.'
    report['status']='RESEARCH_WAREHOUSE_REPLAY_READY_FOR_BRAIN_RETROSPECTIVE_JOIN' if report['graded_games'] else 'HOLD_NO_VERIFIED_HOME_AWAY_RESULTS'
    return report



# ----------------- Existing Stage 1 / Stage 2 seven-brain replay -----------------
# Consume immutable V5.2 canonical game IDs and existing frozen observations.
# The matching algorithm was executed and audited on November 5; do NOT
# repeat fuzzy/heuristic matching or promote retrospective events to authority.

def _canonical_name(value):
    import re
    return re.sub(r'[^a-z0-9]', '', str(value or '').lower())


def _csv_bytes(content):
    if isinstance(content, str):content=content.encode()
    return list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))


def _obj_bytes(uri, storage_client=None):
    if uri.startswith('gs://'):
        from google.cloud import storage
        bucket, key=uri[5:].split('/',1)
        return (storage_client or storage.Client()).bucket(bucket).blob(key).download_as_bytes()
    return Path(uri).read_bytes()


def _discover_verified_stage2_uri(bucket, storage_client=None):
    """Locate the one already-built Stage 2 event ledger; never regenerate it.

    An explicit URI is authoritative. Automatic lookup accepts only the exact
    published artifact filename, never a similarly named raw research file.
    """
    explicit=(os.getenv('NCAAF_V55_STAGE2_V3_FROZEN_EVENTS_URI','').strip()
              or os.getenv('NCAAF_V55_FROZEN_EVENTS_URI','').strip())
    if explicit:
        return explicit, 'EXPLICIT_PREVIOUS_STAGE2_URI'
    expected='research/ncaaf/v55/previously_verified_stage2_v3/stage2_frozen_brain_events.csv'
    if storage_client is None:
        from google.cloud import storage
        storage_client=storage.Client()
    if storage_client.bucket(bucket).blob(expected).exists():
        return 'gs://'+bucket+'/'+expected, 'AUTO_DISCOVERED_VERIFIED_STAGE2_URI'
    return '', 'HOLD_STAGE2_EVENT_LEDGER_NOT_PUBLISHED'


def _verified_snapshot_identity_index(manifest_bytes, sides_bytes, audit_bytes):
    """Exact date and two named team roles from already hash-verified V5.2.

    No score fitting, fuzzy aliases, or inference from sportsbook lines.
    Returns a unique canonical game only; ambiguous identities remain held.
    """
    _, bygame, _, sides, _ = _checked_canonical(manifest_bytes,sides_bytes,audit_bytes)
    candidates=defaultdict(set)
    for (season,gid), game in bygame.items():
        date=str(game.get('game_date') or '')[:10]
        if not date or len(date)!=10:continue
        members=sides.get((season,gid),{})
        home=[x for x in members.values() if str(x.get('is_home_verified') or '').lower() in ('true','1','yes')]
        away=[x for x in members.values() if str(x.get('is_home_verified') or '').lower() in ('false','0','no')]
        if len(home)!=1 or len(away)!=1:continue
        for hn in (home[0].get('cfbd_team_key'),home[0].get('source_team_label')):
            for an in (away[0].get('cfbd_team_key'),away[0].get('source_team_label')):
                if _entity_key(hn) and _entity_key(an):
                    candidates[(season,date,_entity_key(hn),_entity_key(an))].add(gid)
    return candidates


def _resolve_exact_snapshot_identity(row, index):
    kickoff=clock(row.get('Commence_Hour'))
    if not kickoff:return None, 'NO_KICKOFF_FOR_CANONICAL_IDENTITY'
    h=_entity_key(row.get('Home_Team_Norm'))
    a=_entity_key(row.get('Away_Team_Norm'))
    # No calendar-day shifting: only exact previously verified game date.
    keys=(kickoff.year,kickoff.date().isoformat(),h,a)
    options=index.get(keys,set())
    if len(options)==1:return next(iter(options)), 'VERIFIED_STAGE1_DATE_AND_TEAM_ROLES'
    return None, 'AMBIGUOUS_STAGE1_DATE_AND_ROLES' if len(options)>1 else 'NO_VERIFIED_STAGE1_DATE_AND_ROLES'


def _source_inventory(bucket, storage_client, *, canonical_prefix=None):
    """No directory-wide alias rediscovery. Find existing V5.2 artifact bundle.

    Default GCS location is a *staging location*, not a claim it has been
    published. A local path from prior Cloud Shell Stage 1 work also works.
    """
    prefix=canonical_prefix or os.environ.get('NCAAF_V55_CANONICAL_LEDGER_URI','').strip() or (
        'gs://'+bucket+'/research/ncaaf/v55/canonical_stage1/v5_2/')
    prefix=prefix.rstrip('/')+'/'
    names=['historical_cfbd_game_manifest_v5.csv',
           'historical_cfbd_game_sides_v5.csv','stage1_canonical_ledger_v5_audit.json']
    return {n:prefix+n for n in names}


def _checked_canonical(manifest_bytes,sides_bytes,audit_bytes):
    audit=json.loads(audit_bytes)
    if not isinstance(audit,dict) or audit.get('bet_authority')!=0:
        raise ValueError('CANONICAL_LEDGER_AUTHORITY_OR_SCHEMA_INVALID')
    if audit.get('v4_reconciliation',{}).get('status')!='PASS_EXACT_V4_GAME_MEMBERSHIP_REPLAY':
        raise ValueError('CANONICAL_V4_MEMBERSHIP_NOT_REPLAYED')
    # Explicit neutral V5.2 correction, not obsolete V5 where 768 were held.
    if audit.get('stage1_neutral_v5_2',{}).get('status')!='PASS_SOURCE_NEUTRAL_TWO_SIDED_RECONCILIATION':
        raise ValueError('CANONICAL_NEUTRAL_V5_2_NOT_VERIFIED')
    for nm,content in [('historical_cfbd_game_manifest_v5.csv',manifest_bytes),
                       ('historical_cfbd_game_sides_v5.csv',sides_bytes)]:
        if hashlib.sha256(content).hexdigest()!=audit.get('outputs_sha256',{}).get(nm):
            raise ValueError('CANONICAL_SOURCE_HASH_MISMATCH:'+nm)
    games=_csv_bytes(manifest_bytes);sides=_csv_bytes(sides_bytes)
    if (len(games)!=audit.get('cfbd_games_linked_identity_only') or
            len(sides)!=2*len(games)):
        raise ValueError('CANONICAL_SOURCE_COUNT_MISMATCH')
    bygame={};bynative={};teams=defaultdict(dict);names=defaultdict(set)
    for g in games:
        yr=int(g['season']);gid=str(g['cfbd_game_id']).strip();sid=str(g['source_game_id']).strip()
        if not gid or not sid or (yr,gid) in bygame or (yr,sid) in bynative:
            raise ValueError('CANONICAL_GAME_COLLISION')
        bygame[(yr,gid)]=g;bynative[(yr,sid)]=gid
    for r in sides:
        yr=int(r['season']);gid=str(r['cfbd_game_id']).strip();team=str(r['cfbd_team_key']).strip()
        if (yr,gid) not in bygame or not team or team in teams[(yr,gid)]:
            raise ValueError('CANONICAL_SIDE_MISSING_OR_COLLISION')
        teams[(yr,gid)][team]=r
        for n in (team,r.get('source_team_label')):
            norm=_canonical_name(n)
            if norm:names[(yr,gid,norm)].add(team)
    if len(teams)!=len(bygame) or any(len(ss)!=2 for ss in teams.values()):
        raise ValueError('CANONICAL_NOT_TWO_SIDED')
    return audit,bygame,bynative,teams,names


def verified_frozen_market(family, record, *, research_assumption=''):
    """Recover only a market explicitly evidenced by a frozen source row.

    A forecast and a HOME/AWAY direction do not establish spreads vs H2H.
    """
    existing=normal_market(record.get('market'))
    if existing in MARKETS:
        return existing
    # STAT's recorded spread and ATS result are explicit spread evidence.
    if family=='STAT' and num(record.get('open_home_spread')) is not None and \
            str(record.get('descriptive_ats_result') or '').strip().upper() in \
            ('WIN','LOSS','PUSH','W','L'):
        return 'spreads'
    # Stage 2 V3 supported an EXPLICIT research-only combined-market assumption.
    # Never promote this assumption to source truth or original betting authority.
    if family in ('STAT','PREDICTION_TRACKER') and research_assumption in MARKETS:
        return research_assumption
    # External PT evidence can only declare its own market, not inherit STAT.
    explicit=str(record.get('evidence_type') or '').strip().upper()
    declared={'ATS':'spreads','SPREAD':'spreads','SPREADS':'spreads',
              'H2H':'h2h','MONEYLINE':'h2h','ML':'h2h',
              'TOTAL':'totals','TOTALS':'totals','OVER_UNDER':'totals'}
    return declared.get(explicit)


def replay_existing_frozen_brains(manifest_bytes,sides_bytes,audit_bytes, *,
                                  stage2_events=None, raw_sources=None,
                                  expert_cache=None, source_receipts=None,
                                  combined_research_assumption=''):
    """Attach ALL available frozen brains to previously matched game identities.

    Frozen outputs and original raw source artifacts share the exact CFBD IDs.
    No new Miner discovery, score-based identity guessing, or fake original
    signal timestamps. Returns research evidence + auditable missing families.
    """
    audit,games,native,team_map,name_map=_checked_canonical(
        manifest_bytes,sides_bytes,audit_bytes)
    rows=[];holds=Counter();source_counts=Counter();uniq={};examples=[]
    def attach(yr,gid,brain,system,market,direction,*,team='',source=''):
        brain=normal_family(brain);market=normal_market(market)
        if brain not in BRAINS or market not in MARKETS or not system:
            holds['INVALID_BRAIN_MARKET_OR_SYSTEM']+=1;return
        if (yr,gid) not in games:
            holds['NO_VERIFIED_CFBD_GAME']+=1;return
        cand=games[(yr,gid)]; two=team_map[(yr,gid)]
        if market=='totals':
            if direction not in ('OVER','UNDER'):
                holds['BAD_TOTALS_DIRECTION']+=1;return
            selected=direction
        else:
            selection=str(team or '').strip()
            if selection:
                options=name_map.get((yr,gid,_canonical_name(selection)),set())
                if len(options)!=1:
                    holds['NAMED_SIDE_NOT_UNIQUELY_MATCHED']+=1;return
                selected=next(iter(options))
            elif direction in ('HOME','AWAY','ROAD'):
                if cand.get('role_verification_status')!='HOME_AWAY_VERIFIED':
                    holds['NEUTRAL_OR_UNVERIFIED_VENUE_ROLE']+=1;return
                desired='1' if direction=='HOME' else '0'
                options=[k for k,r in two.items() if str(r.get('is_home_verified','')).strip()==desired]
                if len(options)!=1:
                    holds['UNIQUE_HOME_AWAY_ROLE_NOT_PRESENT']+=1;return
                selected=options[0]
            else:
                holds['MISSING_NAMED_DIRECTION']+=1;return
        key=(yr,gid,brain,str(system).strip(),market,selected)
        existing=uniq.get(key)
        if existing:
            source_counts['DUPLICATE_FIRES_SUPPRESSED']+=1
            return
        rec={'season':yr,'cfbd_game_id':gid,'source_game_id':cand['source_game_id'],
             'game_date':cand.get('game_date'),'brain':brain,'system_id':str(system).strip(),
             'market':market,'target':selected,'role_status':cand.get('role_verification_status'),
             'source':source,'original_signal_capture_certified':False,
             'original_quote_capture_certified':False,'bet_authority':0}
        uniq[key]=rec;rows.append(rec);source_counts[brain]+=1
    def verify_named_pair(y,gid,home,away):
        if not home and not away:return True
        if not home or not away or (y,gid) not in team_map:
            holds['MISSING_VERIFIED_TWO_TEAM_NAMES']+=1;return False
        hh=name_map.get((y,gid,_canonical_name(home)),set())
        aa=name_map.get((y,gid,_canonical_name(away)),set())
        if len(hh)!=1 or len(aa)!=1 or hh==aa:
            holds['SOURCE_NAMED_PAIR_NOT_MATCHED_TO_CANONICAL']+=1;return False
        return True
    def yyear(r,key='season'):
        try:return int(float(r.get(key)))
        except (ValueError,TypeError):return 0
    def resolve(y,r,key='game_id',native_only=False):
        x=str(r.get(key) or '').strip()
        if native_only:return native.get((y,x),'')
        if (y,x) in games:return x
        return native.get((y,x),'')
    # Already combined, source-attached Stage 2 observations (preferred).
    for r in stage2_events or []:
        y=yyear(r);gid=resolve(y,r,'cfbd_game_id') or resolve(y,r,'game_id')
        sid=str(r.get('source_game_id') or '').strip()
        if sid and native.get((y,sid))!=gid:
            holds['SOURCE_CFBD_ID_CONTRADICTION']+=1;continue
        if not verify_named_pair(y,gid,r.get('home_team') or r.get('home_team_key'),
                                 r.get('away_team') or r.get('away_team_key')):
            continue
        market=normal_market(r.get('market'));direction=str(r.get('direction') or '').upper()
        selected=str(r.get('target') or r.get('side_cfbd_team_key') or r.get('team') or '').strip()
        if market=='totals':
            direction=str(r.get('direction') or r.get('target') or '').upper()
            selected=''
        elif direction in ('HOME','AWAY','ROAD') and not selected:pass
        elif direction not in ('PLAY_ON_TEAM','PLAY_ON_NAMED_TEAM','TEAM','') and not selected:
            holds['STAGE2_DIRECTION_NOT_EXPLICIT']+=1;continue
        # Stage2 output cannot grant original pregame certification on its own.
        if yes(r.get('authority_eligible')) or yes(r.get('signal_capture_certified')) or yes(r.get('bet_authority')):
            raise ValueError('UNEXPECTED_RETROSPECTIVE_BET_AUTHORITY')
        attach(y,gid,r.get('brain'),r.get('system_id'),market,direction,
               team=selected,source='STAGE2_FROZEN_EVENT')
    # The already published 2013-2025 raw brain artifacts from Stage 2 V3:
    # never re-mine systems, only attach frozen exact FIRE observations.
    raw=raw_sources or {}
    if raw.get('CORE'):
        for r in raw['CORE']:
            y=yyear(r);gid=resolve(y,r);direction=str(r.get('pick_side') or '').upper()
            if direction not in ('HOME','AWAY'):
                holds['CORE_NO_EXPLICIT_SIDE']+=1;continue
            h,a=r.get('home_team'),r.get('away_team')
            if not verify_named_pair(y,gid,h,a):continue
            # Exact named-team role match even on neutral games; otherwise
            # the V5.2 neutral hold applies.
            team=h if direction=='HOME' else a
            attach(y,gid,'CORE',r.get('model_version') or r.get('model') or 'CORE_V55_RETROSPECTIVE',
                   'spreads',direction,team=team,source='CORE_FROZEN_REPLAY')
    if raw.get('SYSTEM_MINER'):
        rules={(yyear(r,'test_season'),normal_market(r.get('market')),str(r.get('rule_id') or ''))
               for r in raw.get('FROZEN_MINER',[])}
        for r in raw['SYSTEM_MINER']:
            y=yyear(r,'test_season');gid=resolve(y,r,'source_game_id',native_only=True)
            m=normal_market(r.get('market'));rid=str(r.get('rule_id') or '')
            if not yes(r.get('rule_selected_before_test_year')) or (y,m,rid) not in rules:
                holds['MINER_NOT_FROZEN_BEFORE_TEST']+=1;continue
            d=str(r.get('rule_decision_side') or '').upper()
            attach(y,gid,'SYSTEM_MINER',rid,m,d,source='FULL_HISTORY_MINER_FROZEN_YEAR')
    for fam in ('STAT','PREDICTION_TRACKER','MARKET_RICH'):
        for r in raw.get(fam,[]):
            if normal_family(r.get('brain') or fam)!=fam:continue
            if str(r.get('evaluation_status') or '').upper() not in ('FIRE','FIRED'):
                holds['NOT_EXPLICIT_SOURCE_FIRE']+=1;continue
            y=yyear(r);gid=resolve(y,r);d=str(r.get('direction') or '').upper()
            m=verified_frozen_market(fam,r,research_assumption=combined_research_assumption)
            if not verify_named_pair(y,gid,r.get('home_team') or r.get('home_team_key'),
                                     r.get('away_team') or r.get('away_team_key')):
                continue
            # Never invent the market from an unqualified combined replay.
            if m not in MARKETS:
                holds['UNVERIFIABLE_MARKET_'+fam]+=1;continue
            name=r.get('team') or r.get('team_key') or r.get('pick_team') or ''
            if d in ('HOME','AWAY','ROAD') and r.get('home_team') and r.get('away_team'):
                name=r['home_team'] if d=='HOME' else r['away_team']
            attach(y,gid,fam,r.get('system_id'),m,d,team=name,source='FROZEN_COMBINED_REPLAY')
    # Pathi/Big Al original frozen occurrence cache. Exact season, date,
    # team AND opponent identity, never heuristic score/name joins.
    if isinstance(expert_cache,dict):
        cache=next((expert_cache[k] for k in ('systems','cache','directional_cache','historical_system_cache')
                    if isinstance(expert_cache.get(k),dict)),expert_cache)
        named=defaultdict(set)
        for (yr,gid),sides in team_map.items():
            for tm,r in sides.items():
                for a in (r.get('cfbd_team_key'),r.get('source_team_label')):
                    for b in (r.get('cfbd_opponent_key'),r.get('source_opponent_label')):
                        if a and b:
                            date=str(r.get('game_date') or games[(yr,gid)].get('game_date') or '')[:10]
                            named[(yr,date,_canonical_name(a),_canonical_name(b))].add((gid,tm))
        for system,item in cache.items():
            if not isinstance(item,dict) or str(item.get('role','')).lower()!='directional':continue
            fam={'Pathi':'PATHI','BigAl':'BIG_AL'}.get(str(item.get('family') or ''))
            if fam is None:continue
            for occ in item.get('occurrences') or []:
                if not isinstance(occ,dict):holds['EXPERT_RECORD_INVALID']+=1;continue
                y=yyear(occ);date=str(occ.get('date') or '')[:10]
                k=(y,date,_canonical_name(occ.get('team')),_canonical_name(occ.get('opponent')))
                candidate=named.get(k,set())
                if len(candidate)!=1:
                    holds['EXPERT_GAME_AND_SIDE_NOT_UNIQUE']+=1;continue
                gid,tm=next(iter(candidate))
                attach(y,gid,fam,system,'spreads','PLAY_ON_TEAM',team=tm,source='V143_EXPERT_CACHE')
    family_set=sorted(set(x['brain'] for x in rows))
    overlaps=defaultdict(lambda:defaultdict(set));dupesides=Counter()
    for x in rows:overlaps[(x['season'],x['cfbd_game_id'],x['market'])][x['target']].add(x['brain'])
    groups=[]
    # Verify outcomes against the CANONICAL Stage 1 game-side scores. These are
    # ATS/straight-up research grades at the historical reference spread; they
    # are not captured executable sportsbook returns.
    research_ats=defaultdict(Counter)
    for r in rows:
        k=(r['season'],r['cfbd_game_id']);m=r['market'];t=r['target']
        if m=='totals':research_ats[(r['brain'],m)]['TOTAL_REQUIRES_ORIGINAL_QUOTE']+=1;continue
        selected=team_map[k].get(t)
        if selected is None:raise ValueError('CANONICAL_SELECTED_TEAM_MISSING')
        home=num(selected.get('team_score'));away=num(selected.get('opponent_score'))
        spread=num(selected.get('retrospective_open_spread'))
        if home is None or away is None or (m=='spreads' and spread is None):
            research_ats[(r['brain'],m)]['UNGRADABLE']+=1;continue
        edge=home-away+(spread if m=='spreads' else 0)
        result='WIN' if edge>1e-7 else 'LOSS' if edge< -1e-7 else 'PUSH'
        research_ats[(r['brain'],m)][result]+=1
        research_ats[(r['brain'],m)][str(r['season'])+'_'+result]+=1
    for (yr,gid,m),tgts in sorted(overlaps.items()):
        for side,fams in sorted(tgts.items()):
            oppose=sorted({f for t,fs in tgts.items() if t!=side for f in fs})
            groups.append({'season':yr,'cfbd_game_id':gid,'market':m,'target':side,
                           'families':sorted(fams),'independent_family_count_descriptive':len(fams),
                           'opposing_families':oppose,'conflict':bool(oppose),'bet_authority':0})
    summary={'status':'CANONICAL_SEVEN_BRAIN_RETROSPECTIVE_REPLAY_UNCERTIFIED',
             'canonical_games':len(games),'canonical_sides':sum(len(x) for x in team_map.values()),
             'neutral_site_games':sum('NEUTRAL_SITE' in str(x.get('role_verification_status')) for x in games.values()),
             'source_identity_mismatches_held':audit.get('held_identity_after_v3'),
             'by_brain':{fam:source_counts[fam] for fam in sorted(BRAINS)},
             'brain_families_present':family_set,
             'brain_families_unavailable':sorted(BRAINS-set(family_set)),
             'distinct_games_with_brain':len({(r['season'],r['cfbd_game_id']) for r in rows}),
             'attached_observations':len(rows),'candidate_sides':len(groups),
             'cross_brain_groups':sum(len(g['families'])>=2 for g in groups),
             'conflicted_groups':sum(g['conflict'] for g in groups),
             'holds':dict(holds),'duplicate_suppressed':source_counts['DUPLICATE_FIRES_SUPPRESSED'],
             'canonical_output_sha256':audit.get('outputs_sha256'),
             'source_receipts':source_receipts or {},
             'historical_reference_ats_by_brain_market':{
                 family+'|'+market:dict(counts)
                 for (family,market),counts in sorted(research_ats.items())},
             'historical_reference_ats_roi_certified':False,
             'original_signal_capture_certified':False,
             'original_quote_capture_certified':False,'bet_authority':0,
             'replay_frozen_miner_rebuilt':False}
    return summary,rows,groups



def canonical_replay_edge_diagnostics(events, games, team_map, groups, *, top_n=100):
    """Analyze ALL attached canonical firings without pretending original prices.

    Discovery (2013-23) and retrospective confirmation (2024-25) are reported
    separately. Neither is called OOS/certified absent original pregame freeze,
    quote capture and an untouched post-selection test window. No win-prob model.
    """
    if top_n<1 or top_n>1000:raise ValueError('INVALID_REPORT_LIMIT')
    singles=defaultdict(Counter); families=defaultdict(Counter)
    combos=defaultdict(Counter); line_sensitivity=defaultdict(Counter)
    invalid=Counter(); graded=0; observed=Counter(); excluded_conflict_groups=0
    for r in events:
        season=r['season']; market=r['market']; team=r['target']
        observed[r['brain']]+=1
        if market=='totals':
            invalid['TOTAL_NO_VERIFIED_REFERENCE_TOTAL']+=1
            continue
        rec=team_map.get((season,r['cfbd_game_id']),{}).get(team)
        if rec is None:invalid['UNKNOWN_CANONICAL_SIDE']+=1;continue
        team_score=num(rec.get('team_score')); opponent=num(rec.get('opponent_score'))
        line=num(rec.get('retrospective_open_spread')) if market=='spreads' else None
        if team_score is None or opponent is None or (market=='spreads' and line is None):
            invalid['NO_GRADABLE_REFERENCE_LINE_OR_FINAL']+=1;continue
        # Re-grade named team as a virtual HOME orientation; the actual venue
        # role is deliberately not inferred (neutral-site safe).
        result=grade(market,'HOME',line,team_score,opponent)
        if result is None:invalid['NO_GRADABLE_OUTCOME']+=1;continue
        partition='DISCOVERY_2013_2023' if season<=2023 else 'RETROSPECTIVE_2024_2025'
        singles[(r['brain'],r['system_id'],market,partition)][result]+=1
        singles[(r['brain'],r['system_id'],market,partition)]['games']+=1
        families[(r['brain'],market,partition)][result]+=1
        families[(r['brain'],market,partition)]['occurrences']+=1
        graded+=1
        if market=='spreads':
            for shift in (0.5,1,3,6):
                alt=grade(market,'HOME',line-shift,team_score,opponent)
                line_sensitivity[(r['brain'],market,str(shift))][result+'->'+alt]+=1
    for g in groups:
        yr=g['season'];m=g['market'];ts=g['target']
        if m=='totals':continue
        if g['conflict']:
            excluded_conflict_groups+=1
            continue
        sides=team_map.get((yr,g['cfbd_game_id']),{})
        rec=sides.get(ts)
        if rec is None:continue
        tsco=num(rec.get('team_score'));osco=num(rec.get('opponent_score'))
        ln=num(rec.get('retrospective_open_spread')) if m=='spreads' else None
        if tsco is None or osco is None or (m=='spreads' and ln is None):continue
        outcome=grade(m,'HOME',ln,tsco,osco)
        if outcome is None:continue
        partition='DISCOVERY_2013_2023' if yr<=2023 else 'RETROSPECTIVE_2024_2025'
        fs=g['families']
        for a,b in itertools.combinations(fs,2):
            k=(a,b,m,partition)
            combos[k][outcome]+=1
            combos[k]['unique_game_sides']+=1
            if g['conflict']:combos[k]['has_opposing_source_families']+=1
    def summarize(k,c):
        n=c['WIN']+c['LOSS']+c['PUSH']
        return {'key':list(k),'n':n,'wins':c['WIN'],'losses':c['LOSS'],
                'pushes':c['PUSH'],'ats_cover_rate_excluding_pushes':
                    round(c['WIN']/(c['WIN']+c['LOSS']),6) if c['WIN']+c['LOSS'] else None}
    systems=[summarize(k,c) for k,c in singles.items()]
    systems.sort(key=lambda r:(-r['n'],r['key']))
    pairs=[dict(summarize(k,c),opposing_family_present=c['has_opposing_source_families']>0)
           for k,c in combos.items()]
    pairs.sort(key=lambda r:(-r['n'],r['key']))
    return {'status':'DESCRIPTIVE_CANONICAL_ATS__NOT_CERTIFIED_BETTING_ROI',
            'canonical_observations_input':len(events),
            'canonical_observations_by_family':dict(observed),
            'reference_line_graded_occurrences':graded,
            'system_market_partition_count':len(systems),
            'combination_market_partition_count':len(pairs),
            'excluded_opposing_signal_groups_from_combination_research':excluded_conflict_groups,
            'individual_systems_top':systems[:top_n],
            'family_market_partitions':[summarize(k,v) for k,v in sorted(families.items())],
            'same_side_family_pairs_top':pairs[:top_n],
            'reference_line_adverse_movement':[
                {'brain':k[0],'market':k[1],'points':k[2],'grade_transitions':dict(c)}
                for k,c in sorted(line_sensitivity.items())],
            'grading_holds':dict(invalid),
            'historical_book_odds_available_in_this_ledger':False,
            'original_pregame_source_capture_verified':False,
            'independent_out_of_sample':False,'certified_edges':0,'bet_authority':0}


def v55_historical_family_combinations(groups, team_map, *, max_families=7):
    """Grade every observed independent-family subset, 2013-25 only.

    One game/market/target counts once for a combination. Opposing family
    signals veto that specific market-side; no retrospective quote is called
    an executable bet, and unverified same-source families are not duplicated.
    Discovery and holdout grades are strictly separated and never promote a
    post-hoc combination to a pre-registered OOS ROI certificate.
    """
    counters=defaultdict(lambda:defaultdict(dict));opposed=Counter();invalid=Counter()
    for g in groups:
        try:
            y=int(g['season']);market=normal_market(g['market'])
            if not 2013<=y<=2025 or market!='spreads':continue
            fams=sorted(set(normal_family(f) for f in g.get('families',[])) & BRAINS)
            if not fams:continue
            if g.get('conflict') or g.get('opposing_families'):
                opposed[market]+=1;continue
            gid=str(g['cfbd_game_id']);target=str(g['target'])
            rec=team_map.get((y,gid),{}).get(target)
            if not rec:invalid['MISSING_SIDE']+=1;continue
            h,a,line=(num(rec.get(k)) for k in
                      ('team_score','opponent_score','retrospective_open_spread'))
            if None in (h,a,line):invalid['MISSING_REFERENCE_RESULT']+=1;continue
            result=grade('spreads','HOME',line,h,a)
            if result is None:invalid['UNGRADABLE']+=1;continue
            season_bin='DISCOVERY_2013_2023' if y<=2023 else 'RETROSPECTIVE_2024_2025'
            for size in range(1,min(max_families,len(fams))+1):
                for subset in itertools.combinations(fams,size):
                    counters[subset][season_bin][(y,gid,target)]=result
        except (KeyError,TypeError,ValueError):invalid['INVALID_GROUP']+=1
    summary=[]
    for subset,splits in sorted(counters.items()):
        bysplit={}
        for name,observations in sorted(splits.items()):
            values=list(observations.values());w=values.count('WIN');l=values.count('LOSS')
            bysplit[name]={'unique_game_sides':len(values),'wins':w,'losses':l,
                'pushes':values.count('PUSH'),
                'cover_rate_excluding_pushes':round(w/(w+l),6) if w+l else None}
        summary.append({'families':list(subset),'family_count':len(subset),
                        'partitions':bysplit,'bet_authority':0})
    return {'status':'ALL_1_TO_7_FAMILY_COMBINATIONS_REFERENCE_ATS_RESEARCH_ONLY',
        'independent_family_subsets_observed':len(summary),
        'by_combination':summary,'opposed_game_market_sides_vetoed':dict(opposed),
        'invalid_rows':dict(invalid),'uses_2026_outcomes':False,
        'independent_original_bet_price_certified':False,'bet_authority':0}

V55_QUALIFICATION_BLOB = 'research/ncaaf/v55/qualified_independent_brains_v55_current.json'
V55_QUALIFICATION_POLICY = 'V55-FULL-HISTORY-CHRONOLOGICAL-RESEARCH-R3'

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


def v55_full_history_statistical_screen(by_season):
    """Descriptive 2013–2025 screen; NOT an independently selected OOS test.

    Use every distinct game/side observation across seasons, not a universal
    two-season sample. Low season coverage reduces research eligibility;
    independence and multiplicity are addressed by a separate audited replay.
    """
    years={}
    for sy, rec in (by_season or {}).items():
        try:
            y=int(sy)
            if not 2013<=y<=2025:continue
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
    result={'policy':V55_HISTORY_SCREEN_POLICY,'decisive_n':n,'wins':wins,'losses':losses,
        'participating_seasons':len(observed),'observed_seasons':sorted(observed),
        'min_decisions':V55_HISTORY_MIN_DECISIONS,'min_seasons':V55_HISTORY_MIN_SEASONS,
        'posterior_threshold':0.80,'baseline_rate':0.50,
        'independent_out_of_sample':False,'retrospective_research_only':True}
    if n<V55_HISTORY_MIN_DECISIONS or len(observed)<V55_HISTORY_MIN_SEASONS:
        return dict(result,**{'pass':False,'posterior_prob':None,
            'reason':'INSUFFICIENT_FULL_HISTORY_COVERAGE'})
    # P(Beta(w+1,l+1)>0.5) = P(Binomial(n+1,0.5)<=w).
    probability=sum(math.comb(n+1,k) for k in range(wins+1))/(1 << (n+1))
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




def v55_assemble_existing_qualification_fragments(documents, history_keys, *, allow_direct_price=False, allow_singleton_dependency=False, allow_partial_model_validation=False):
    """Join reviewed proof fields already stored across pinned original research.

    The caller has checked source bytes against saved receipts. Each piece must
    carry explicit review approval, 2026 exclusion and exact sample/definition
    identity. Missing fields or conflicts cannot become PASS. The assembled
    record still goes through the normal backend proof/price/EV checks.
    No separate qualification_evidence/current.json is necessary.
    """
    fields=('historical_occurrences','historical_validation_audit','rolling_folds',
            'definition_frozen_at_utc','selection_end_season','independent_preholdout_freeze_ref','locked_holdout_ref',
            'pregame_feature_audit','multiple_testing_audit','source_independence_audit','live_recipe','reference_repricing_audit')
    groups={}; sources=defaultdict(set); conflicts=set()
    for name,doc in documents:
        if not isinstance(doc,dict):continue
        envelope_review=doc.get('operator_approved') is True and doc.get('uses_2026_outcomes') is False and (
            doc.get('schema')=='NCAAF_V55_REVIEWED_HISTORICAL_PROOF_RELEASE_R7' or doc.get('status')=='FROZEN_OOS_QUALIFIED')
        for field in ('records','systems','qualification_records','reviewed_systems'):
            data=doc.get(field)
            if isinstance(data,dict):pairs=data.items()
            elif isinstance(data,list):pairs=[('|'.join((normal_family(x.get('family')),str(x.get('system_id') or ''),normal_market(x.get('market','spreads')))),x) for x in data if isinstance(x,dict)]
            else:continue
            for key,row in pairs:
                if key not in history_keys or not isinstance(row,dict):continue
                if row.get('operator_approved',envelope_review) is not True or row.get('uses_2026_outcomes',False if envelope_review else None) is not False:continue
                fp=str(row.get('historical_occurrence_sha256') or ''); definition=str(row.get('live_definition_sha256') or row.get('frozen_definition_sha256') or '')
                base=str(row.get('pinned_source_name') or ''); pin=str(row.get('pinned_source_sha256') or ''); mode=row.get('validation_type')
                if not (len(fp)==len(definition)==len(pin)==64 and base and mode in ('HISTORICAL_FULL_RECORD','INDEPENDENT_ROLLING_FOLDS')):continue
                # Require identical exact full historical sample and known live
                # identity; a complete standalone reviewed proof may separately
                # use the existing exact-subset contract.
                expected_sample,expected_definition=history_keys[key]
                if fp!=expected_sample or not expected_definition or definition!=expected_definition:continue
                ident=(fp,definition,base,pin,mode)
                if key in groups and groups[key][0]!=ident:conflicts.add(key);continue
                rec=groups.setdefault(key,(ident,{'family':key.split('|')[0],'system_id':key.split('|')[1],
                    'market':key.split('|')[2],'historical_occurrence_sha256':fp,'live_definition_sha256':definition,
                    'frozen_definition_sha256':row.get('frozen_definition_sha256') or definition,
                    'pinned_source_name':base,'pinned_source_sha256':pin,'validation_type':mode,
                    'operator_approved':True,'uses_2026_outcomes':False}))[1]
                if row.get('frozen_definition_sha256') and rec['frozen_definition_sha256']!=row['frozen_definition_sha256']:conflicts.add(key);continue
                for f in fields:
                    if f not in row or row[f] is None:continue
                    if f in rec and rec[f]!=row[f]:conflicts.add(key)
                    else:rec[f]=row[f]
                sources[key].add(name)
    out={}
    for key,(_,rec) in groups.items():
        if key in conflicts:continue
        # This assembler is useful only when evidence is complete enough for
        # the existing proof validator; it does not manufacture any audit flag.
        common=('pregame_feature_audit','multiple_testing_audit','live_recipe')
        if not allow_singleton_dependency:common+=('source_independence_audit',)
        if not allow_direct_price:common+=('reference_repricing_audit',)
        if not all(isinstance(rec.get(f),dict) for f in common):continue
        if rec['validation_type']=='HISTORICAL_FULL_RECORD' and not isinstance(rec.get('historical_validation_audit'),dict):
            # R26L: preserve an explicitly reviewed, exact-identity CORE/STAT
            # fragment for the existing R25 matrix/OOF completion path. The
            # downstream proof validator still rejects any uncompleted record.
            if not (allow_partial_model_validation and rec['family'] in ('CORE','STAT') and rec['market'] in ('spreads','totals') and rec['system_id']==('OOF_TOTAL_DIRECTION_V1' if rec['market']=='totals' else 'OOF_MARGIN_DIRECTION_V1')):continue
        if rec['validation_type']=='INDEPENDENT_ROLLING_FOLDS' and not isinstance(rec.get('rolling_folds'),list):continue
        out[key]=rec
    return out,{'assembled_records':len(out),'source_documents_by_system':{k:sorted(sources[k]) for k in out},'conflicting_systems':sorted(conflicts)}

def v55_verify_existing_qualification_methodology(origin, history, proof, receipts):
    """R21: validate the existing full-history method against exact saved rows.

    This is a shared research/production contract, not a new discovery or test
    season. A passing Bayesian screen alone is not selection/vintage proof.
    The caller must have verified all receipt bytes, not merely their labels.
    """
    fam,sid,mkt=origin
    holds=set(); years=defaultdict(lambda: {'wins':0,'losses':0,'pushes':0})
    rows=[]
    for (year,gid),(side,line,result) in history.items():
        if (not 2013<=int(year)<=2025 or not str(gid).strip() or
                side not in (('OVER','UNDER') if mkt=='totals' else ('HOME','AWAY')) or
                result not in ('WIN','LOSS','PUSH') or
                (mkt!='h2h' and num(line) is None) or (mkt=='h2h' and line is not None)):
            holds.add('INVALID_EXISTING_HISTORICAL_OCCURRENCE');continue
        rows.append([int(year),str(gid),side,line,result])
        years[str(year)][{'WIN':'wins','LOSS':'losses','PUSH':'pushes'}[result]]+=1
    # Same approved 80% Beta(1,1) stability method, no extra holdout.
    screen=v55_full_history_statistical_screen(years)
    fingerprint=digest(sorted(rows))
    if mkt!='h2h' and not screen.get('pass'):holds.add(screen.get('reason','HISTORICAL_STATISTICAL_SCREEN_FAILED'))
    if not isinstance(proof,dict):
        holds.add('ORIGINAL_VALIDATION_METHODOLOGY_EVIDENCE_NOT_RECOVERED')
    else:
        if proof.get('historical_occurrence_sha256')!=fingerprint:holds.add('METHODOLOGY_SAMPLE_HASH_MISMATCH')
        if proof.get('uses_2026_outcomes') is not False:holds.add('UNVERIFIED_2026_OUTCOME_EXCLUSION')
        receipt=receipts.get(str(proof.get('pinned_source_name') or ''),{})
        if len(str(proof.get('pinned_source_sha256') or ''))!=64 or receipt.get('sha256')!=proof.get('pinned_source_sha256'):
            holds.add('METHODOLOGY_SOURCE_BYTES_NOT_VERIFIED')
        if proof.get('market','spreads')!=mkt:holds.add('METHODOLOGY_MARKET_MISMATCH')
        # Reuse the original research validation contracts. Full-history evidence
        # does not need a new freeze/holdout; a rolling proof is verified on its
        # original sample. The backend additionally checks live recipe and price.
        mode=proof.get('validation_type')
        h=proof.get('historical_validation_audit') or {}
        if mode=='HISTORICAL_FULL_RECORD' and not (h.get('status')=='PASS' and h.get('audit_ref') and h.get('discovery_controls_ref') and h.get('source_sha256')==proof.get('pinned_source_sha256') and h.get('selection_bias_reviewed') is True):
            holds.add('EXISTING_FULL_HISTORY_VALIDATION_EVIDENCE_NOT_LINKED')
        if mode=='INDEPENDENT_ROLLING_FOLDS':
            fold=v55_validate_rolling_folds(proof.get('rolling_folds'),years,proof.get('frozen_definition_sha256'))
            if not fold.get('pass'):holds.add('ORIGINAL_ROLLING_FOLD_EVIDENCE_INVALID')
        v=proof.get('pregame_feature_audit') or {}; mult=proof.get('multiple_testing_audit') or {}; dep=proof.get('source_independence_audit') or {}; price=proof.get('reference_repricing_audit') or {}
        if not (v.get('status')=='PASS' and v.get('source_ref') and v.get('leakage_audit_ref') and v.get('all_features_available_before_game') is True):holds.add('PREGAME_FEATURE_VINTAGE_NOT_VERIFIED')
        if not (mult.get('status')=='PASS' and mult.get('audit_ref') and (mult.get('historical_search_adjustment_ref') if mode=='HISTORICAL_FULL_RECORD' else mult.get('selection_without_holdout_outcomes') is True)):holds.add('ORIGINAL_SELECTION_BIAS_CONTROL_NOT_VERIFIED')
        # An individual system need not prove independence from a second system.
        # An explicit failed review is never overridden; combination checks remain mandatory.
        if proof.get('source_independence_audit') is not None and not (dep.get('status')=='PASS' and dep.get('audit_ref') and isinstance(dep.get('dependency_groups'),list) and any(str(x).strip() for x in dep['dependency_groups'])):holds.add('ORIGINAL_DEPENDENCY_GROUPS_NOT_VERIFIED')
        if not (price.get('status')=='PASS' and price.get('audit_ref')):holds.add('ORIGINAL_REFERENCE_PRICE_SCOPE_NOT_VERIFIED')
    return {'status':'PASS_EXISTING_METHODOLOGY' if not holds else 'HOLD_EXISTING_METHODOLOGY',
            'family':fam,'system_id':sid,'market':mkt,'sample_sha256':fingerprint,
            'sample_games':len(rows),'statistical_screen':screen,'holds':sorted(holds),
            'repeat_discovery_or_refit':False,'bet_authority':0}

def v55_r22_direct_history_checks(histories, verified, links):
    """Recompute historical sample and overlap checks, not approval attestations.

    Only exact verified samples are compared. Shared game overlap is measured
    regardless of direction; agreement is measured separately. Neither low
    overlap nor a passing grade proves feature vintage or selection control.
    """
    from itertools import combinations
    linked={(r['family'],r['system_id'],r['market']):r for r in links}
    selected={}; reports=[]
    for origin,h in sorted(histories.items()):
        if origin not in verified or h!=verified[origin] or origin[2]=='h2h':continue
        rec=v55_verify_existing_qualification_methodology(origin,h,None,{})
        if not rec['statistical_screen'].get('pass'):continue
        link=linked.get(origin,{})
        selected[origin]=h
        reports.append({'family':origin[0],'system_id':origin[1],'market':origin[2],
            'sample_sha256':rec['sample_sha256'],'sample_games':len(h),
            'statistical_screen':rec['statistical_screen'],
            'exact_definition_sha256':link.get('expected_live_definition_sha256'),
            'grade_sample_verified':True,'selection_bias_verified':False,
            'feature_vintage_verified':False,'price_scope_verified':False})
    pairs=[]
    for (a,h),(b,k) in combinations(selected.items(),2):
        if a[2]!=b[2]:continue
        shared=h.keys() & k.keys()
        same=sum(h[g][0]==k[g][0] for g in shared)
        pairs.append({'left':list(a),'right':list(b),'shared_games':len(shared),
            'overlap_smaller_sample':len(shared)/min(len(h),len(k)),
            'direction_agreement':same/len(shared) if shared else None,
            'identical_occurrences':sum(h[g]==k[g] for g in shared),
            'independence_certified':False})
    return {'status':'DIRECT_VERIFIED_SAMPLE_AND_DEPENDENCE_MEASUREMENT',
        'systems':reports,'pair_count':len(pairs),'pairs':pairs,
        'missing_source_requirements':['ORIGINAL_FEATURE_VINTAGE','ORIGINAL_DISCOVERY_UNIVERSE_AND_SELECTION_CONTROLS','REFERENCE_PRICE_SCOPE'],
        'production_approval_created':False,'bet_authority':0}


def _v55_qualification_evidence(family, system_id, source_receipts, attestations, by_season=None):
    """Attestations are independently captured proof, not retrospective labels.

    A receipt is verified only when the evidence names and hashes a pinned source
    and includes independently reviewable references. Absence is a HOLD.
    """
    key=family+'|'+system_id
    record=(attestations or {}).get(key) if isinstance(attestations,dict) else None
    if not isinstance(record,dict):return {}, {'MISSING_INDEPENDENT_SYSTEM_ATTESTATION'}
    holds=set(); receipts=source_receipts or {}
    source_name=str(record.get('pinned_source_name') or '')
    source=receipts.get(source_name)
    if not (isinstance(source,dict) and len(str(source.get('sha256') or ''))==64
            and source.get('sha256')==record.get('pinned_source_sha256')):
        holds.add('PINNED_SOURCE_HASH_NOT_VERIFIED')
    freeze=str(record.get('definition_frozen_at_utc') or '')
    frozen=clock(freeze)
    try: selection_end=int(record.get('selection_end_season') or 9999)
    except (TypeError,ValueError):selection_end=9999
    validation_type=record.get('validation_type')
    if validation_type=='INDEPENDENT_ROLLING_FOLDS':
        rolling=v55_validate_rolling_folds(record.get('rolling_folds'),by_season or {},
            record.get('frozen_definition_sha256'))
        if not rolling.get('pass'):
            holds.add('INDEPENDENT_CHRONOLOGICAL_FOLDS_NOT_ATTESTED')
    elif validation_type=='HISTORICAL_FULL_RECORD':
        # Full-history testing is the chosen stability evidence. Do not impose
        # an additional chronological holdout, but require an identifiable,
        # source-pinned existing discovery audit (not a self-declared flag).
        historical=record.get('historical_validation_audit') or {}
        if not (historical.get('status')=='PASS' and
                historical.get('audit_ref') and
                historical.get('discovery_controls_ref') and
                historical.get('source_sha256')==record.get('pinned_source_sha256') and
                historical.get('selection_bias_reviewed') is True):
            holds.add('EXISTING_FULL_HISTORY_VALIDATION_EVIDENCE_NOT_LINKED')
    elif (not frozen or frozen>=datetime(2024,1,1,tzinfo=timezone.utc)
          or selection_end>2023
          or not record.get('independent_preholdout_freeze_ref')):
        holds.add('INDEPENDENT_RULE_FREEZE_NOT_ATTESTED')
    fv=record.get('pregame_feature_audit') or {}
    if not (isinstance(fv,dict) and fv.get('status')=='PASS'
            and fv.get('source_ref') and fv.get('leakage_audit_ref')
            and fv.get('all_features_available_before_game') is True):
        holds.add('PREGAME_FEATURE_VINTAGE_NOT_ATTESTED')
    live=record.get('live_recipe') or {}
    if not (isinstance(live,dict) and live.get('role')=='directional'
            and live.get('direction') in ('PLAY_ON','FADE')
            and live.get('market')=='spreads'
            and live.get('feature_parity_ref')):
        holds.add('LIVE_RULE_FIELD_RECIPE_NOT_ATTESTED')
    else:
        if family=='SYSTEM_MINER':
            conditions=live.get('conditions')
            if not isinstance(conditions,list) or not conditions or any(
                not isinstance(c,dict) or c.get('op') not in ('==','!=','<=','<','>=','>','in')
                or not isinstance(c.get('field'),str)
                or not __import__('re').fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}',c['field'])
                or 'value' not in c for c in conditions):
                holds.add('NO_EXACT_EXECUTABLE_V5_MINER_CONDITIONS')
        else:
            f=live.get('signal_field')
            if (not isinstance(f,str) or not __import__('re').fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}',f)
                or live.get('signal_type') not in ('FLAG','SIDE')):
                holds.add('LIVE_RULE_FIELD_RECIPE_NOT_ATTESTED')
    multiple=record.get('multiple_testing_audit') or {}
    independence=record.get('source_independence_audit') or {}
    if not isinstance(multiple,dict):multiple={}
    if not isinstance(independence,dict):independence={}
    if not (multiple.get('status')=='PASS' and multiple.get('audit_ref')
            and (multiple.get('selection_without_holdout_outcomes') is True
                 if validation_type!='HISTORICAL_FULL_RECORD' else
                 bool(multiple.get('historical_search_adjustment_ref')))
            and independence.get('status')=='PASS' and independence.get('audit_ref')
            and (record.get('locked_holdout_ref') or validation_type in
                 ('INDEPENDENT_ROLLING_FOLDS','HISTORICAL_FULL_RECORD'))):
        holds.add('MULTIPLE_TESTING_AND_SOURCE_INDEPENDENCE_NOT_ATTESTED')
    if record.get('uses_2026_outcomes') is not False:
        holds.add('UNVERIFIED_2026_OUTCOME_EXCLUSION')
    return record,holds


def v55_frozen_qualification_report(events, team_map, source_receipts, *,
                                    generated_at=None, attestations=None):
    """Evidence-driven full-history rule qualification; no implicit approvals.

    Full history is used for a descriptive screen; rolling folds, when
    independently attested, establish out-of-sample validity separately. Missing attestations are held per system, not
    universally asserted without examining the actual source receipts.
    This is rule eligibility only, never a certificate of sportsbook ROI.
    """
    created=generated_at or datetime.now(timezone.utc).isoformat()
    observations=defaultdict(lambda:defaultdict(dict))
    seasons_seen=set();invalid=Counter()
    for e in events:
        try:
            y=int(e['season']);fam=normal_family(e['brain']);sid=str(e['system_id']).strip()
            m=normal_market(e['market']);gid=str(e['cfbd_game_id']);target=str(e['target'])
            if not 2013<=y<=2025:
                invalid['OUTSIDE_FROZEN_HISTORICAL_SEASONS']+=1;continue
            seasons_seen.add(y)
            if not sid or fam not in BRAINS or m!='spreads':
                invalid['NON_SPREAD_OR_INVALID_SYSTEM']+=1;continue
            rec=team_map.get((y,gid),{}).get(target)
            if not rec:
                invalid['NO_CANONICAL_GAME_SIDE']+=1;continue
            ts,op,ln=(num(rec.get(k)) for k in
                        ('team_score','opponent_score','retrospective_open_spread'))
            if None in (ts,op,ln):
                invalid['REFERENCE_RESULT_OR_LINE_MISSING']+=1;continue
            result=grade('spreads','HOME',ln,ts,op)
            if result not in ('WIN','LOSS','PUSH'):
                invalid['UNGRADEABLE_REFERENCE']+=1;continue
            observations[(fam,sid)][y][(gid,target)]=result
        except (ValueError,TypeError,KeyError):invalid['INVALID_FROZEN_EVENT']+=1
    diagnostics=[];qualified=[];rejections=Counter()
    for (fam,sid),by_season in sorted(observations.items()):
        byyear={}
        for year,games in sorted(by_season.items()):
            vals=list(games.values());w=vals.count('WIN');l=vals.count('LOSS')
            byyear[str(year)]={'n':len(vals),'wins':w,'losses':l,'pushes':vals.count('PUSH'),
                 'rate':round(w/(w+l),6) if w+l else None}
        # Full history qualifies a *research* hypothesis; there is no fixed
        # four-games-per-recent-season test. OOS validity is a separate proof.
        history_screen=v55_full_history_statistical_screen(byyear)
        test=[v for yy,rr in by_season.items() if yy in (2024,2025) for v in rr.values()]
        w=test.count('WIN');l=test.count('LOSS');n=len(test)
        holds=[]
        if fam not in ('STAT','PATHI','BIG_AL','PREDICTION_TRACKER','SYSTEM_MINER'):
            holds.append('NO_EXECUTABLE_DIRECTIONAL_RULE_CONTRACT')
        if not history_screen['pass']:
            holds.append('FULL_HISTORY_RESEARCH_SCREEN_'+history_screen['reason'])
        proof,proof_holds=_v55_qualification_evidence(fam,sid,source_receipts,attestations,byyear)
        # Report precise attestation gaps even when the proof registry is absent.
        if 'MISSING_INDEPENDENT_SYSTEM_ATTESTATION' in proof_holds:
            proof_holds.discard('MISSING_INDEPENDENT_SYSTEM_ATTESTATION')
            proof_holds.update(('EXISTING_FULL_HISTORY_VALIDATION_EVIDENCE_NOT_LINKED',
                 'PREGAME_FEATURE_VINTAGE_NOT_ATTESTED','LIVE_RULE_FIELD_RECIPE_NOT_ATTESTED',
                 'MULTIPLE_TESTING_AND_SOURCE_INDEPENDENCE_NOT_ATTESTED'))
        holds.extend(sorted(proof_holds))
        for h in holds:rejections[h]+=1
        item={'family':fam,'system_id':sid,'market':'spreads',
            'discovery_reference_games':sum(len(v) for y,v in by_season.items() if y<=2023),
            'confirmation_n':n,'confirmation_decisive_n':w+l,'confirmation_wins':w,'confirmation_losses':l,
            'confirmation_rate':round(w/(w+l),6) if w+l else None,
            'by_season':byyear,'oos_statistical_screen':history_screen,'full_history_statistical_screen':history_screen,'holds':holds,'descriptive_reference_only':True,
            'oos_pass':not bool(holds),'evidence_key':fam+'|'+sid}
        diagnostics.append(item)
        if not holds:
            live=proof['live_recipe']
            rule=dict(item,role='directional',direction=live['direction'],
                evidence_family_key=str(proof.get('evidence_family_key') or fam),
                definition_frozen_at_utc=proof.get('definition_frozen_at_utc'),
                independent_preholdout_freeze_ref=proof.get('independent_preholdout_freeze_ref'),
                validation_type=proof.get('validation_type','LEGACY_PRE2024_FREEZE'),
                historical_validation_audit=proof.get('historical_validation_audit'),
                rolling_folds=proof.get('rolling_folds',[]),
                frozen_definition_sha256=proof.get('frozen_definition_sha256'),
                source_pinned_sha256=proof['pinned_source_sha256'],
                pregame_feature_vintage_pass=True,split_disjoint=True,
                source_neutral=True,overlap_audit='PASS',multiple_testing_audit='PASS',
                uses_2026_outcomes=False,live_recipe=live,
                live_signal_field=live.get('signal_field'),
                live_signal_type=live.get('signal_type'),
                data_ready_field=live.get('ready_field'),
                historical_reference_not_executable_roi=True)
            qualified.append(rule)
    # Preserve validated historical research independently of live approval.
    # Unique (family, system_id) records prevent duplicated CORE/system entries.
    historical_inventory=[]
    for d in diagnostics:
        screen=d.get('full_history_statistical_screen') or {}
        if screen.get('pass') is not True:continue
        historical_inventory.append({
            'family':d['family'],'system_id':d['system_id'],'market':d['market'],
            'evidence_key':d['evidence_key'],'posterior_prob':screen.get('posterior_prob'),
            'decisive_n':screen.get('decisive_n'),
            'by_season':d['by_season'],'screen_policy':screen.get('policy'),
            'source_receipts':source_receipts or {},
            'passed_existing_historical_screen':True,
            'live_executable':not bool(d['holds']),
            'unresolved_live_evidence_holds':d['holds'],
            'independent_family_key':d['family'],
            'bet_authority':0})
    approved=bool((attestations or {}).get('_operator_approval',{}).get('approved') is True
        and (attestations or {}).get('_operator_approval',{}).get('audit_ref'))
    status=('FROZEN_OOS_QUALIFIED' if qualified and approved
        else 'HOLD_OPERATOR_APPROVAL' if qualified else 'HOLD_INDEPENDENT_FREEZE_AND_VINTAGE_ATTESTATION')
    return {'schema':'NCAAF_V55_FULL_HISTORY_QUALIFICATION_AUDIT_V3',
        'policy':V55_QUALIFICATION_POLICY,'created_utc':created,'status':status,
        'operator_approved':approved,'uses_2026_outcomes':False,
        'history_first_season':min(seasons_seen) if seasons_seen else None,
        'discovery_last_season':None,'confirmation_seasons':[],
        'full_history_seasons':list(range(2013,2026)),
        'validation_contract':'HISTORICAL_FULL_RECORD_OR_EXISTING_FROZEN_PROOF',
        'source_audit':{'observed_seasons':sorted(seasons_seen),
           'source_receipts':source_receipts or {},'oos_screen_policy':V55_HISTORY_SCREEN_POLICY,
           'invalid_firings':dict(invalid),
           'attestation_systems_supplied':len([k for k in (attestations or {}) if k!='_operator_approval'])},
        'systems':qualified,'historical_screen_pass_systems':historical_inventory,
        'historical_screen_pass_count':len(historical_inventory),
        'candidate_system_count':len(diagnostics),
        'candidate_diagnostics':diagnostics,'hold_counts':dict(rejections),
        'retrospective_reference_not_executable_roi':True,
        'independent_original_pregame_capture_certified':False,'bet_authority':0}

def v55_recover_qualification_evidence_inventory(report, source_receipts, *,
                                                   existing_attestations=None):
    """Expose recoverable proof and missing evidence for every full-history survivor.

    Historical records and current hashes are *not* independent pre-2024
    freeze attestations. Never invent dates, validated feature vintages or
    execute a speculative Miner rule. This report is a review queue, not
    an attestation or a qualifying registry.
    """
    source_map = {'SYSTEM_MINER': ('FROZEN_MINER', 'SYSTEM_MINER', 'STAGE2_FROZEN'),
                  'PATHI': ('PATHI_BIG_AL', 'STAGE2_FROZEN'),
                  'BIG_AL': ('PATHI_BIG_AL', 'STAGE2_FROZEN'),
                  'PREDICTION_TRACKER': ('PREDICTION_TRACKER',),
                  'STAT': ('STAT',), 'CORE': ('CORE',),
                  'MARKET_RICH': ()}
    items=[];by_family=Counter()
    for row in report.get('candidate_diagnostics') or []:
        screen=row.get('oos_statistical_screen') or {}
        if screen.get('pass') is not True:continue
        fam=row['family'];sid=row['system_id'];by_family[fam]+=1
        sources=[]
        for name in source_map.get(fam,()):
            receipt=(source_receipts or {}).get(name)
            if isinstance(receipt,dict) and receipt.get('uri') and len(str(receipt.get('sha256') or ''))==64:
                sources.append({'name':name,'uri':receipt['uri'],
                                'sha256':receipt['sha256'],
                                'verified_content_receipt_only':True})
        att=(existing_attestations or {}).get(fam+'|'+sid)
        items.append({'evidence_key':fam+'|'+sid, 'family':fam,'system_id':sid,
                      'confirmation_n':row.get('confirmation_n'),
                      'full_history_n':screen.get('decisive_n'),
                      'participating_seasons':screen.get('participating_seasons'),
                      'posterior_prob':screen.get('posterior_prob'),
                      'pinned_source_candidates':sources,
                      'existing_attestation_present':isinstance(att,dict),
                      'unresolved_evidence_holds':[h for h in row.get('holds',[])
                           if 'RETROSPECTIVE_CONFIRMATION_' not in h],
                      'needs_exact_rule_lookup':True,
                      'needs_independent_pre_2024_freeze_receipt':False,
                      'needs_independent_chronological_validation':False,
                      'needs_existing_full_history_or_legacy_validation_proof':True,
                      'needs_pregame_feature_leakage_audit':True,
                      'needs_live_rule_feature_parity_test':True,
                      'needs_multiplicity_and_dependency_audit':True,
                      'bet_authority':0})
    return {'schema':'NCAAF_V55_EVIDENCE_RECOVERY_QUEUE_V1',
            'status':'SOURCE_RECEIPTS_LOCATED__SYSTEM_ATTESTATIONS_PENDING',
            'statistical_policy':V55_HISTORY_SCREEN_POLICY,
            'system_count':len(items),'by_family':dict(by_family),
            'systems':items,'retrospective_artifact_is_not_freeze_proof':True,
            'bet_authority':0}


def publish_v55_recovery_queue(queue, *, storage_client, bucket='sharp-models'):
    key='research/ncaaf/v55/qualification_evidence/recovery_queue_latest.json'
    body=(json.dumps(queue,sort_keys=True,allow_nan=False)+'\n').encode()
    if os.getenv('NCAAF_V55_R11_ISOLATED_RECIPE_REFRESH','0')=='1':
        key='research/ncaaf/v55/qualification_evidence/isolated/'+hashlib.sha256(body).hexdigest()+'.json'
    storage_client.bucket(bucket).blob(key).upload_from_string(
        body, content_type='application/json')
    return {'status':queue['status'],'uri':'gs://'+bucket+'/'+key,
            'sha256':hashlib.sha256(body).hexdigest(),
            'system_count':queue['system_count'],'bet_authority':0}


def publish_v55_frozen_qualification(report, *, storage_client=None,
                                     bucket='sharp-models'):
    """Overwrite only the stable V5.5 qualification *audit*, not legacy V2.

    Stores hashed deterministic contents for reproducible source inspection.
    Does not publish a qualifying registry while freeze attestations are absent.
    """
    from google.cloud import storage
    client = storage_client or storage.Client()
    body = (json.dumps(report,sort_keys=True,default=str,allow_nan=False)+'\n').encode()
    key=V55_QUALIFICATION_BLOB
    if os.getenv('NCAAF_V55_R11_ISOLATED_RECIPE_REFRESH','0')=='1':
        key='research/ncaaf/v55/qualification_evidence/isolated/'+hashlib.sha256(body).hexdigest()+'.json'
    from ncaaf_v55_backend import _v55_r7_write_immutable, _v55_r12_historical_registry
    _v55_r12_historical_registry(client,bucket)
    immutable_key='research/ncaaf/v55/qualification_evidence/registry_archive/'+hashlib.sha256(body).hexdigest()+'.json'
    _v55_r7_write_immutable(client,bucket,immutable_key,body,'application/json')
    uri = 'gs://'+bucket+'/'+key
    if key==V55_QUALIFICATION_BLOB:
        client.bucket(bucket).blob(key).upload_from_string(body,content_type='application/json')
    else:
        _v55_r7_write_immutable(client,bucket,key,body,'application/json')
    canonical_write={'status':'DISABLED'}
    if key==V55_QUALIFICATION_BLOB and os.getenv('NCAAF_V55_R64_RESEARCH_WRITE')=='1':
        try:
            import ncaaf_v55_r64 as r64
            canonical_write=r64.update_current(client,bucket,lambda d:r64.attach_qualification(d,report,hashlib.sha256(body).hexdigest()))
        except Exception as exc:
            canonical_write={'status':'CANONICAL_WRITE_HOLD','error':type(exc).__name__+':'+str(exc)[:200]}
    return {'r64_canonical_write':canonical_write,'status':report['status'],'uri':uri,'sha256':hashlib.sha256(body).hexdigest(),
            'candidate_systems':report['candidate_system_count'],
            'qualified_systems':len(report['systems']),
            'historical_screen_pass_systems_count':len(report.get('historical_screen_pass_systems') or []),
            'bet_authority':0}


def source_capture_field_diagnostics(raw):
    """Show exactly why a frozen raw family feed failed to attach signals."""
    data={}
    for fam,rows in raw.items():
        if fam=='FROZEN_MINER':continue
        allkeys=set();fires=Counter();markets=Counter();directions=Counter();ids=Counter()
        for r in rows:
            allkeys.update(r)
            fires[str(r.get('evaluation_status') or '<MISSING>').strip().upper()]+=1
            markets[str(r.get('market') or '<MISSING>').strip().lower()]+=1
            directions[str(r.get('direction') or r.get('rule_decision_side') or r.get('pick_side') or '<MISSING>').strip().upper()]+=1
            if r.get('cfbd_game_id'):ids['cfbd_game_id']+=1
            if r.get('source_game_id'):ids['source_game_id']+=1
            if r.get('game_id'):ids['game_id']+=1
        data[fam]={'source_rows':len(rows),'fields':sorted(allkeys),
                   'evaluation_status_counts':dict(fires.most_common(12)),
                   'market_value_counts':dict(markets.most_common(12)),
                   'direction_value_counts':dict(directions.most_common(12)),
                   'identity_field_counts':dict(ids)}
    return data

def replay_prior_brain_sources(*, storage_client=None,bucket='sharp-models',canonical_prefix=None,
                               publish_events=True,archive_client=None,
                               archive_project='sharplogger',archive_dataset='sharp_data',
                               current_run_sources=None):
    """Use previously frozen artifact locations directly. Never request a NEW
    identity matcher or fabricated historical event manifest.

    Supports local Stage 1 files in Cloud Shell and GCS copies, pinned raw
    historical family feeds, and the original verified V143 expert cache.
    """
    manifest=_source_inventory(bucket,storage_client,canonical_prefix=canonical_prefix)
    receipts={};data={}
    for key,path in manifest.items():
        try:blob=_obj_bytes(path,storage_client)
        except Exception as exc:
            # Surface the missing canonical handoff, not a misleading all-brain zero.
            return {'status':'HOLD_PREVIOUS_V5_2_CANONICAL_LEDGER_NOT_ACCESSIBLE',
                    'missing_object':path,'error':type(exc).__name__+':'+str(exc),
                    'existing_source_data_reused':False,'bet_authority':0}
        data[key]=blob;receipts[key]={'uri':path,'sha256':hashlib.sha256(blob).hexdigest()}
    # Exact, independently published full-history runs from the prior audit.
    prefixes={
        'CORE':'research/ncaaf/v55/ats_primary/replay_runs/20261103T170209583052Z/retrospective_core_ats_game_edges.csv',
        'SYSTEM_MINER':'research/ncaaf/v2/miner_exact_path_shadow/runs/20261105T011910606679Z/retrospective_game_decision_ledger_v5.csv',
        'FROZEN_MINER':'research/ncaaf/v2/miner_exact_path_shadow/runs/20261105T011910606679Z/season_forward_frozen_rules_v5.csv',
        'STAT':'research/ncaaf/v55/combined_brains_shadow/runs/20261103T174003954208Z/retrospective_replay/rule_evaluations_retrospective.csv',
        'PREDICTION_TRACKER':'research/ncaaf/v55/combined_brains_shadow/runs/20261103T174003954208Z/retrospective_replay/pt_evidence_retrospective.csv'}
    # Heavy Research supplies the explicitly verified reused frozen Miner pair
    # and newly recalculated experts. Missing required sources are a HOLD.
    overrides=current_run_sources or {}
    if current_run_sources is not None:
        required={'SYSTEM_MINER','FROZEN_MINER','PATHI_BIG_AL'}
        if not required.issubset(overrides):
            raise RuntimeError('V55_CURRENT_RUN_REPLAY_MISSING_SOURCES:'+','.join(sorted(required-set(overrides))))
    raw={};holds={}
    for fam,key in prefixes.items():
        uri=overrides.get(fam) or ('gs://'+bucket+'/'+key)
        try:
            content=_obj_bytes(uri,storage_client);raw[fam]=_csv_bytes(content)
            receipts[fam]={'uri':uri,'sha256':hashlib.sha256(content).hexdigest(),'rows':len(raw[fam])}
        except Exception as exc:
            if current_run_sources is not None and fam in ('SYSTEM_MINER','FROZEN_MINER'):
                raise RuntimeError('V55_REQUIRED_FROZEN_MINER_EVIDENCE_UNAVAILABLE:'+fam) from exc
            holds[fam]=type(exc).__name__+':'+str(exc)
    expert_uri=overrides.get('PATHI_BIG_AL') or ('gs://'+bucket+'/research/ncaaf/v55/expert_occurrence_snapshots_v1/runs/20261105T012018833244Z_9c0eb9ea4c6d/v143_directional_cache.json')
    try:
        content=_obj_bytes(expert_uri,storage_client);expert=json.loads(content)
        receipts['PATHI_BIG_AL']={'uri':expert_uri,'sha256':hashlib.sha256(content).hexdigest()}
    except Exception as exc:
        if current_run_sources is not None:
            raise RuntimeError('V55_REQUIRED_EXPERT_REBUILD_UNAVAILABLE') from exc
        expert=None;holds['PATHI_BIG_AL']=type(exc).__name__+':'+str(exc)
    # Optional already attached Stage2 CSV can fill in family slots that raw
    # streams could not attach; no separate stage2 authority is executed.
    stage2_uri,stage2_discovery=_discover_verified_stage2_uri(bucket,storage_client)
    stage2=[]
    if not stage2_uri:holds['STAGE2_FROZEN']=stage2_discovery
    if stage2_uri:
        try:
            content=_obj_bytes(stage2_uri,storage_client);stage2=_csv_bytes(content)
            if current_run_sources is not None:
                # Old Stage2 specialist rows cannot reintroduce the very stale
                # expert/Miner events that this run just recalculated.
                stage2=[r for r in stage2 if normal_family(r.get('brain')) not in
                        ('SYSTEM_MINER','BIG_AL','PATHI')]
            receipts['STAGE2_FROZEN']={'uri':stage2_uri,'sha256':hashlib.sha256(content).hexdigest(),'rows':len(stage2)}
        except Exception as exc:holds['STAGE2_FROZEN']=type(exc).__name__+':'+str(exc)
    assumption=os.getenv('NCAAF_V55_COMBINED_MARKET_RESEARCH_ASSUMPTION','').strip().lower()
    if assumption and assumption not in MARKETS:
        raise ValueError('INVALID_RESEARCH_ONLY_COMBINED_MARKET_ASSUMPTION')
    summary,rows,groups=replay_existing_frozen_brains(
        data['historical_cfbd_game_manifest_v5.csv'],data['historical_cfbd_game_sides_v5.csv'],
        data['stage1_canonical_ledger_v5_audit.json'],stage2_events=stage2,
        raw_sources=raw,expert_cache=expert,source_receipts=receipts,
        combined_research_assumption=assumption)
    # Required integration: canonical firings MUST be evaluated as historical
    # research candidates, not simply printed and dropped after ROI() ran on an
    # empty original-capture table. ATS research is available even if original
    # executable quote ROI/certification is not.
    audit,bygame,_,team_map,_=_checked_canonical(
        data['historical_cfbd_game_manifest_v5.csv'],
        data['historical_cfbd_game_sides_v5.csv'],
        data['stage1_canonical_ledger_v5_audit.json'])
    summary['canonical_edge_research']=canonical_replay_edge_diagnostics(rows,bygame,team_map,groups)
    summary['raw_source_field_diagnostics']=source_capture_field_diagnostics(raw)
    summary['seven_brain_combination_research']=v55_historical_family_combinations(groups,team_map)
    # Reuse the SAME pinned canonical frozen fires for source-specific
    # qualification diagnostics. No parallel Miner discovery or legacy V2 JSON.
    # Only independently supplied system-by-system evidence can lift proof holds.
    # This is optional and read-only; the pinned canonical retrospective replay
    # is never allowed to self-attest an original rule freeze.
    qualification_evidence={}
    evidence_key=os.getenv('NCAAF_V55_QUALIFICATION_EVIDENCE_KEY',
        'research/ncaaf/v55/qualification_evidence/current.json')
    try:
        evidence_blob=storage_client.bucket(bucket).blob(evidence_key)
        qualification_evidence=json.loads(evidence_blob.download_as_text())
        if not isinstance(qualification_evidence,dict):
            raise ValueError('QUALIFICATION_EVIDENCE_NOT_OBJECT')
        summary['independent_evidence_source']={'uri':'gs://'+bucket+'/'+evidence_key,
            'status':'SOURCE_PRESENT_NOT_AUTOMATICALLY_CERTIFIED',
            'systems_supplied':len(qualification_evidence)}
    except Exception as exc:
        qualification_evidence={}
        summary['independent_evidence_source']={'status':'NOT_AVAILABLE_FAIL_CLOSED',
            'reason':type(exc).__name__,'uri':'gs://'+bucket+'/'+evidence_key}
    qualification=v55_frozen_qualification_report(rows,team_map,receipts,
        attestations=qualification_evidence)
    # Publish a precise evidence-recovery queue for the 80% statistical
    # survivors. Do not promote source receipt hashes to temporal attestations.
    recovery=v55_recover_qualification_evidence_inventory(
        qualification,receipts,existing_attestations=qualification_evidence)
    try:
        summary['qualification_evidence_recovery']=publish_v55_recovery_queue(
            recovery,storage_client=storage_client,bucket=bucket)
    except Exception as exc:
        summary['qualification_evidence_recovery']={
            'status':'HOLD_EVIDENCE_RECOVERY_PUBLICATION_FAILED',
            'error':type(exc).__name__+':'+str(exc)[:240],
            'system_count':recovery['system_count'],'bet_authority':0}
    try:
        summary['frozen_rule_qualification']=publish_v55_frozen_qualification(
            qualification,storage_client=storage_client,bucket=bucket)
    except Exception as exc:
        summary['frozen_rule_qualification']={'status':'HOLD_QUALIFICATION_PUBLICATION_FAILED',
            'error':type(exc).__name__+':'+str(exc)[:240], 'bet_authority':0}

    summary['stage2_v3_reuse']={'frozen_events_uri':stage2_uri or None,
        'discovery_status':stage2_discovery,
        'events_loaded':len(stage2),'research_only_combined_market_assumption':assumption or None,
        'original_market_verified_by_assumption':False,'bet_authority':0}
    if archive_client is not None:
        try:
            summary['canonical_provider_market_research']=canonical_provider_brain_research(
                rows,bygame, _checked_canonical(
                    data['historical_cfbd_game_manifest_v5.csv'],
                    data['historical_cfbd_game_sides_v5.csv'],
                    data['stage1_canonical_ledger_v5_audit.json'])[2],
                team_map,client=archive_client,project=archive_project,
                dataset=archive_dataset)
        except Exception as exc:
            summary['canonical_provider_market_research']={
                'status':'HOLD_ARCHIVED_PROVIDER_JOIN_EXCEPTION',
                'exception':type(exc).__name__+':'+str(exc),
                'bet_authority':0}
    summary['historical_price_to_roi_handoff']=v55_historical_roi_handoff_diagnostic(
        summary.get('canonical_provider_market_research'))
    # Persist one canonical historical occurrence ledger for repeatable ROI
    # research and clickable system-history lookup. Never pretend these events
    # have original pregame timing/price certification.
    if publish_events and rows:
        body=('\n'.join(json.dumps(x,sort_keys=True,allow_nan=False) for x in
                         sorted(rows,key=lambda r:(r['season'],r['cfbd_game_id'],r['market'],r['brain'],r['system_id'],r['target'])))+'\n').encode()
        key='research/ncaaf/v55/two_engine_roi/frozen_brain_canonical_events_latest.jsonl'
        from google.cloud import storage
        client=storage_client or storage.Client()
        try:
            client.bucket(bucket).blob(key).upload_from_string(body,content_type='application/x-ndjson')
        except Exception as exc:
            summary['canonical_event_publication']={'status':'HOLD_PUBLICATION_FAILED',
                 'error':type(exc).__name__+':'+str(exc),'bet_authority':0}
        else:
            summary['canonical_event_publication']={
                'status':'PUBLISHED_RESEARCH_ONLY','uri':'gs://'+bucket+'/'+key,
                'rows':len(rows),'sha256':hashlib.sha256(body).hexdigest(),
                'original_capture_certified':False,'bet_authority':0}
    summary['source_feed_holds']=holds
    summary['source_policy']='PREVIOUS_VERIFIED_CANONICAL_IDENTITIES_AND_FROZEN_FIRES_ONLY'
    summary['missing_original_vintage_not_promoted_to_bets']=True
    # Only compact diagnostic summaries are put in the published registry; per-
    # event replay stays in research memory unless explicitly saved as evidence.
    return summary

def publish_existing_canonical_ledger(local_dir, *, storage_client=None,
                                      target_prefix=None,bucket='sharp-models'):
    """One-time, idempotent transfer of the ALREADY verified Stage1 V5.2 CSVs.

    Never rerun game matching or overwrite a published identity manifest. GCS
    only receives exact bytes whose SHA and neutral audit already passed.
    """
    root=Path(local_dir).expanduser()
    destination=_source_inventory(bucket,storage_client,canonical_prefix=target_prefix)
    raw={name:(root/name).read_bytes() for name in destination}
    audit,games,native,sides,names=_checked_canonical(
        raw['historical_cfbd_game_manifest_v5.csv'],
        raw['historical_cfbd_game_sides_v5.csv'],
        raw['stage1_canonical_ledger_v5_audit.json'])
    if any(not p.startswith('gs://') for p in destination.values()):
        raise ValueError('CANONICAL_PUBLISH_DESTINATION_MUST_BE_GCS')
    from google.cloud import storage
    client=storage_client or storage.Client()
    # Preflight every existing destination before creating any missing object.
    for name,uri in destination.items():
        b,k=uri[5:].split('/',1);obj=client.bucket(b).blob(k)
        if obj.exists() and obj.download_as_bytes()!=raw[name]:
            raise ValueError('REFUSE_TO_OVERWRITE_DIFFERENT_CANONICAL_ARTIFACT:'+name)
    for name,uri in destination.items():
        b,k=uri[5:].split('/',1);obj=client.bucket(b).blob(k)
        if not obj.exists():
            obj.upload_from_string(raw[name],content_type='application/json' if name.endswith('.json') else 'text/csv',
                                   if_generation_match=0)
    return {'status':'PASS_REUSED_EXISTING_VERIFIED_STAGE1_V5_2',
            'canonical_games':len(games),'canonical_sides':sum(len(x) for x in sides.values()),
            'source_path':str(root),'destination':destination,
            'sha256':{k:hashlib.sha256(v).hexdigest() for k,v in raw.items()},
            'rematched_or_rediscovered_games':0,'bet_authority':0}



# -------------------- Canonical archive × frozen-brain integration --------------------
def canonical_provider_brain_research(events, games, native_ids, team_map, *, client,
                                      project='sharplogger', dataset='sharp_data',
                                      max_quote_rows=200000, top_n=200):
    """Join frozen historical firings to EXISTING archived bookmaker lines.

    This is a retrospective MARKET-RESEARCH lane. Archive records do not carry
    original quote timestamps or spread/totals vig. Consequently its ATS and
    ML quoted-return measurements are NOT original-capture bet certificates.

    Exact (season, CFBD-id or preverified source-id) is mandatory; unmatched
    neutral games cannot silently acquire bookmaker HOME/AWAY conventions.
    Any line or odds convention requiring unverified inference is labeled and
    excluded from live betting authority. No ML bet is inferred from a spread
    fire or vice versa.
    """
    import re
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*',project) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',dataset):
        raise ValueError('INVALID_WAREHOUSE_NAME')
    if not 0 < max_quote_rows <= 1000000:raise ValueError('INVALID_ARCHIVE_MAX_ROWS')
    if not 0 < top_n <= 10000:raise ValueError('INVALID_ARCHIVE_REPORT_LIMIT')
    fq=f'`{project}.{dataset}.ncaaf_archive_market_provider_quotes_v1`'
    sql=(f'SELECT season,game_id,provider,spread_quoted,total_quoted,home_ml_quoted,away_ml_quoted '
         f'FROM {fq} WHERE SAFE_CAST(season AS INT64) BETWEEN 2013 AND 2025 '
         f'ORDER BY season,game_id,provider LIMIT {max_quote_rows+1}')
    by_game=defaultdict(list)
    for e in events:
        by_game[(int(e['season']),str(e['cfbd_game_id']))].append(e)
    counters=Counter(); by_family=defaultdict(Counter); by_system=defaultdict(Counter)
    by_pair=defaultdict(Counter); cover_by_year=defaultdict(Counter); provider_counts=Counter()
    # A game contributes once per provider/market/system, regardless of how
    # many raw firings or repeat quotes exist in the feed.
    seen=set(); seen_family=set(); matched_games=set(); evaluated_sides=set()
    # Untimed quote rows sometimes contain several values for the SAME
    # provider/game. Without a quote timestamp there is no defensible way to
    # choose the winning one. Reject that market's conflicting offers rather
    # than treating whichever row appears first as an executable price.
    quote_rows=list(_source_research_rows(sql,client))
    disagreement=defaultdict(lambda:defaultdict(set))
    for q in quote_rows[:max_quote_rows]:
        grp=(str(q.get('season')),str(q.get('game_id')),str(q.get('provider') or '').lower())
        for field in ('spread_quoted','total_quoted','home_ml_quoted','away_ml_quoted'):
            val=num(q.get(field))
            if val is not None:disagreement[grp][field].add(val)
    conflicts={k:{name for name,values in group.items() if len(values)>1}
               for k,group in disagreement.items()}
    for _,badfields in conflicts.items():
        for field in badfields:counters['UNTIMED_CONFLICT_'+field.upper()]+=1
    rows_read=0
    for r in quote_rows:
        rows_read+=1
        if rows_read>max_quote_rows:break
        counters['archived_rows_read']+=1
        year=int(r['season']); ident=str(r.get('game_id') or '').strip()
        g1=ident if (year,ident) in games else ''
        g2=native_ids.get((year,ident),'')
        if g1 and g2 and g1!=g2:
            counters['IDENTITY_COLLISION']+=1;continue
        gid=g1 or g2
        if not gid:
            counters['NO_VERIFIED_CANONICAL_GAME_ID']+=1;continue
        key=(year,gid);game=games[key];members=team_map[key]
        if game.get('role_verification_status')!='HOME_AWAY_VERIFIED':
            counters['NO_VERIFIED_ARCHIVE_HOME_AWAY_CONVENTION']+=1;continue
        home=[(t,v) for t,v in members.items() if str(v.get('is_home_verified')).strip()=='1']
        away=[(t,v) for t,v in members.items() if str(v.get('is_home_verified')).strip()=='0']
        if len(home)!=1 or len(away)!=1 or home[0][0]==away[0][0]:
            counters['HOME_AWAY_SIDES_NOT_UNIQUE']+=1;continue
        ht,hrow=home[0];at,arow=away[0]
        hs,as_=num(hrow.get('team_score')),num(arow.get('team_score'))
        if hs is None or as_ is None or (num(hrow.get('opponent_score'))!=as_) or (num(arow.get('opponent_score'))!=hs):
            counters['MISSING_OR_CONFLICTING_FINAL']+=1;continue
        fam_events=by_game.get(key,[])
        if not fam_events:
            counters['CANONICAL_GAME_WITH_NO_BRAIN_FIRE']+=1;continue
        provider=str(r.get('provider') or '').strip().lower()
        if not provider:
            counters['MISSING_BOOK']+=1;continue
        provider_counts[provider]+=1
        counters['PROVIDER_IDENTITY_MATCHED_ROWS']+=1
        matched_games.add(key)
        # The raw archive spread convention was not established by the source
        # audit. Treat 'spread_quoted' as a home-oriented REFERENCE hypothesis,
        # never as a verified executable wager. All this lane's cover grades
        # remain explicitly provisional until convention is verified.
        badfields=conflicts[(str(r.get('season')),str(r.get('game_id')),provider)]
        spread=None if 'spread_quoted' in badfields else num(r.get('spread_quoted'))
        total=None if 'total_quoted' in badfields else num(r.get('total_quoted'))
        ml={'HOME':None if 'home_ml_quoted' in badfields else num(r.get('home_ml_quoted')),
            'AWAY':None if 'away_ml_quoted' in badfields else num(r.get('away_ml_quoted'))}
        if spread is None:counters['SPREAD_REFERENCE_NOT_NUMERIC']+=1
        if total is None:counters['TOTAL_REFERENCE_NOT_NUMERIC']+=1
        fs=defaultdict(set)
        for ev in fam_events:
            market=normal_market(ev.get('market'))
            target=str(ev.get('target') or '')
            if market=='spreads':
                if target not in (ht,at):
                    counters['SPREAD_FIRE_NOT_NAMED_ON_THIS_GAME']+=1;continue
                if spread is None:continue
                side='HOME' if target==ht else 'AWAY'
                # Game must be graded from the SELECTED TEAM perspective;
                # HOME quote sign reverses for the away-team bet.
                line=spread if side=='HOME' else -spread
                score_for=hs if side=='HOME' else as_
                score_against=as_ if side=='HOME' else hs
                outcome=grade('spreads','HOME',line,score_for,score_against)
                unit_profit=None   # archive contains no verified spread vig
            elif market=='h2h':
                if target not in (ht,at):
                    counters['H2H_FIRE_NOT_NAMED_ON_THIS_GAME']+=1;continue
                side='HOME' if target==ht else 'AWAY'
                quote=ml[side]
                if odds_profit(quote) is None:
                    counters['MISSING_OR_INVALID_ML_ODDS']+=1;continue
                outcome=grade('h2h',side,None,hs,as_)
                unit_profit=odds_profit(quote) if outcome=='WIN' else -1.0 if outcome=='LOSS' else 0.0
            elif market=='totals':
                if total is None or target not in ('OVER','UNDER'):continue
                outcome=grade('totals',target,total,hs,as_)
                side=target;unit_profit=None
            else:continue
            if outcome not in ('WIN','LOSS','PUSH'):continue
            sk=(year,gid,provider,market,side,str(ev.get('system_id') or ''))
            if sk in seen:
                counters['DUPLICATE_PROVIDER_SYSTEM_GRADE_SUPPRESSED']+=1;continue
            seen.add(sk)
            fam=str(ev['brain']);system=str(ev['system_id'])
            family_key=(year,gid,provider,market,side,fam)
            if family_key not in seen_family:
                seen_family.add(family_key)
                for ctr in (by_family[(fam,market)],cover_by_year[(year,fam,market)]):
                    ctr[outcome]+=1
                    if unit_profit is not None:
                        ctr['ML_RETURN_UNITS']+=unit_profit;ctr['ML_RETURN_N']+=1
            else:
                counters['DUPLICATE_SAME_BRAIN_FAMILY_SUPPORT_NOT_INDEPENDENT']+=1
            ctr=by_system[(fam,system,market)]
            ctr[outcome]+=1
            if unit_profit is not None:
                ctr['ML_RETURN_UNITS']+=unit_profit;ctr['ML_RETURN_N']+=1
            fs[(market,side)].add(fam)
            evaluated_sides.add((year,gid,market,side))
            counters['BRAIN_PROVIDER_MARKET_GRADES']+=1
        # A pair of independent brain families supporting the SAME market and
        # side, on the SAME provider quote, is one combined observation.
        for (market,side),families in fs.items():
            opposing=('AWAY' if side=='HOME' else 'HOME' if side=='AWAY'
                      else 'UNDER' if side=='OVER' else 'OVER')
            if fs.get((market,opposing)):
                counters['CONFLICTED_PROVIDER_SIDE_EXCLUDED']+=1;continue
            for a,b in itertools.combinations(sorted(families),2):
                if market=='h2h':
                    quote=ml[side];profit=(odds_profit(quote) if side=='HOME' and hs>as_ or side=='AWAY' and as_>hs
                          else -1.0 if hs!=as_ else 0.0)
                else:profit=None
                k=(a,b,market)
                grade_outcome=grade('h2h',side,None,hs,as_) if market=='h2h' else (
                    grade('totals',side,total,hs,as_) if market=='totals' else
                    grade('spreads','HOME',spread if side=='HOME' else -spread,
                          hs if side=='HOME' else as_,as_ if side=='HOME' else hs))
                by_pair[k][grade_outcome]+=1
                if profit is not None:
                    by_pair[k]['ML_RETURN_UNITS']+=profit;by_pair[k]['ML_RETURN_N']+=1
                counters['INDEPENDENT_FAMILY_PAIR_GRADES']+=1
    if rows_read>max_quote_rows:counters['ARCHIVE_TRUNCATED__NOT_COMPLETE_HISTORY']=1
    def record(label,k,v):
        n=v['WIN']+v['LOSS']+v['PUSH'];m=v['ML_RETURN_N']
        return {'key':list(k),'n':n,'wins':v['WIN'],'losses':v['LOSS'],'pushes':v['PUSH'],
                'ats_or_ml_win_rate':round(v['WIN']/(v['WIN']+v['LOSS']),6) if v['WIN']+v['LOSS'] else None,
                'retrospective_untimed_ml_quote_roi':round(v['ML_RETURN_UNITS']/m,6) if m else None,
                'ml_price_observations':m,'source':'UNTIMED_ARCHIVE__NOT_CERTIFIED',
                'price_executable_verified':False}
    def limited(table):
        arr=[record('x',key,value) for key,value in table.items()]
        return sorted(arr,key=lambda x:(-x['n'],x['key']))[:top_n],len(arr)
    families,n_families=limited(by_family)
    systems,n_systems=limited(by_system)
    pairs,n_pairs=limited(by_pair)
    status=('ARCHIVE_MARKET_AND_BRAINS_JOINED_RESEARCH_ONLY' if counters['BRAIN_PROVIDER_MARKET_GRADES']
            else 'HOLD_ARCHIVE_HAS_NO_VERIFIABLE_BRAIN_MARKET_JOIN')
    return {'status':status,'source_table':f'{project}.{dataset}.ncaaf_archive_market_provider_quotes_v1',
            'source_rows_inspected':min(rows_read,max_quote_rows),'archive_truncated':rows_read>max_quote_rows,
            'distinct_games_joined':len(matched_games),'distinct_market_sides_graded':len(evaluated_sides),
            'provider_counts':dict(provider_counts),'join_and_grading_counts':dict(counters),
            'brain_market_research':families,'individual_systems_top':systems,
            'individual_systems_total':n_systems,'independent_family_pairs_top':pairs,
            'independent_family_pairs_total':n_pairs,
            'by_season_brain_market':[record('year',k,v) for k,v in sorted(cover_by_year.items())],
            'spread_quote_sign_convention_verified':False,
            'spread_roi_calculated':False,'moneyline_quote_captured_at_pregame_verified':False,
            'totals_roi_calculated':False,'original_quote_timestamps_available':False,
            'original_brain_signal_vintage_verified':False,
            'conservative_roi_certificate_count':0,'bet_authority':0}


def v55_historical_roi_handoff_diagnostic(provider_report, *, priced_snapshot_wagers=None):
    """Separate historical quote research from executable priced ROI evidence.

    An archived spread/total *line* does not contain its vig; calculating
    wager ROI by assuming -110 would be fabricated. Moneyline returns can be
    descriptive if actual archived odds exist, but quote/vintage is not
    retrospectively certified. This assessment never produces a certificate.
    """
    report=provider_report or {}
    grades=(report.get('join_and_grading_counts') or {})
    prices=int(priced_snapshot_wagers or 0)
    ml_prices=sum(int(r.get('ml_price_observations') or 0)
                  for r in (report.get('brain_market_research') or []))
    return {'schema':'NCAAF_V55_HISTORICAL_PRICE_HANDOFF_DIAGNOSTIC_V1',
            'status':'RESEARCH_PRICES_AVAILABLE__EXECUTABLE_ROI_NOT_CERTIFIED'
                if grades.get('BRAIN_PROVIDER_MARKET_GRADES') or prices else
                'HOLD_NO_HISTORICAL_QUOTE_MATCHES',
            'archived_quotes_read':int(report.get('source_rows_inspected') or 0),
            'brain_provider_market_grades':int(grades.get('BRAIN_PROVIDER_MARKET_GRADES') or 0),
            'matched_snapshot_wagers':prices,
            'retrospective_moneyline_price_grades':ml_prices,
            'spread_and_total_roi_hold':'NO_VERIFIED_POINT_SPREAD_TOTAL_ODDS_IN_ARCHIVE',
            'moneyline_executable_roi_hold':'NO_VERIFIED_PREGAME_QUOTE_VINTAGE',
            'roi_certificate_ledger_rows':0,
            'require_original_capture_only_for_executable_price_claims':True,
            'retrospective_line_ats_research_allowed':True,
            'uses_inferred_default_vig':False,
            'bet_authority':0}


def market_rich_feature_coverage(*, client=None, project='sharplogger', dataset='sharp_data',
                                 publish_uri=None, storage_client=None):
    """Ingest ALL recorded pregame Market Rich rows, including sparse/zero features.

    Market Rich is an observational feature family, NOT a directional BET family.
    Store the full source rows as a GCS gzip JSONL feed; null score, zero moves,
    missing directional legacy flag, and repeated movements are NOT exclusions.
    Historical 2013-2025 absence is reported as coverage, never backfilled.
    """
    import re, gzip, tempfile
    if not (re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*',project) and
            re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',dataset)):
        raise ValueError('INVALID_MARKET_RICH_DATASET')
    if client is None:
        from google.cloud import bigquery
        client=bigquery.Client(project=project)
    table=f'{project}.{dataset}.moves_with_features_merged'
    base=(f"FROM `{table}` WHERE UPPER(Sport) IN "
          "('NCAAF','NCAA FOOTBALL','COLLEGE FOOTBALL') "
          'AND Game_Start IS NOT NULL AND Time IS NOT NULL AND Time < Game_Start')
    sql=f"""SELECT EXTRACT(YEAR FROM Game_Start) AS season,
      COUNT(*) AS pregame_rows,
      COUNT(DISTINCT Game_Key) AS pregame_games,
      COUNTIF(SharpBetScore IS NOT NULL) AS pregame_scored_rows,
      COUNTIF(Sharp_Move_Signal = 1) AS pregame_sharp_move_rows,
      COUNTIF(Delta_vs_Sharp IS NOT NULL OR Sharp_Limit_Jump IS NOT NULL OR
          Sharp_Time_Score IS NOT NULL) AS pregame_feature_rows
    {base} GROUP BY season ORDER BY season"""
    try:
        rows=[dict(row.items()) for row in client.query(sql).result()]
    except Exception as exc:
        return {'status':'HOLD_MARKET_RICH_SOURCE_QUERY_FAILED',
                'source':table,'exception':type(exc).__name__+':'+str(exc),
                'legacy_SHARP_SIDE_TO_BET_required':False,'bet_authority':0}
    totals={k:sum(int(r.get(k) or 0) for r in rows) for k in
            ('pregame_rows','pregame_games','pregame_scored_rows',
             'pregame_sharp_move_rows','pregame_feature_rows')}
    # Counts are descriptive; NO feature completeness requirement for an event.
    result={'source':table,'by_season':rows,'totals':totals,
            # This *separate* published feed is for forward production only.
            # It must never be represented as historical Market Rich training.
            'data_role':'FORWARD_LIVE_MARKET_RICH_FEED_NOT_HISTORICAL_RESEARCH',
            'historical_training_source':f'{project}.{dataset}.scores_with_features',
            'historical_training_seasons':'2013-2025_ONLY',
            'forward_feed_excluded_from_historical_fitting':True,
            'historical_2013_2025_rows':sum(int(r.get('pregame_rows') or 0)
                for r in rows if 2013<=int(r.get('season') or 0)<=2025),
            'legacy_SHARP_SIDE_TO_BET_required':False,
            'directional_signal_required':False,'original_signal_capture_certified':False,
            'ingestion_policy':'ALL_PREKICK_ROWS_NO_SCORE_OR_SIGNAL_FILTER',
            'bet_authority':0}
    if not totals['pregame_rows']:
        result['status']='HOLD_NO_MARKET_RICH_PREGAME_ROWS'
        return result
    if publish_uri is None:
        result['status']='MARKET_RICH_PREGAME_ROWS_AVAILABLE_NOT_PUBLISHED'
        return result
    if not (publish_uri.startswith('gs://') and publish_uri.endswith('.jsonl.gz')):
        raise ValueError('INVALID_MARKET_RICH_PUBLISH_URI')
    from urllib.parse import urlsplit
    location=urlsplit(publish_uri)
    from collections import Counter as _Counter
    observed=_Counter(); count=0; sha=hashlib.sha256()
    try:
        with tempfile.TemporaryDirectory(prefix='v55_market_rich_') as temp:
            path=Path(temp)/'market_rich_pregame.jsonl.gz'
            with gzip.open(path,'wt',encoding='utf8') as out:
                # No LIMIT, no SharpBetScore requirement, no Sharp_Move_Signal filter.
                for raw in client.query(f'SELECT * {base} ORDER BY Game_Start, Time, Game_Key, Bookmaker').result():
                    obj=dict(raw.items()); out.write(json.dumps(obj,sort_keys=True,default=str,allow_nan=False)+'\n')
                    count+=1
                    stamp=obj.get('Game_Start')
                    if stamp is not None:observed[int(str(stamp)[:4])]+=1
            expected={int(r['season']):int(r['pregame_rows']) for r in rows}
            # Count and export are separate BigQuery queries on a mutable forward
            # market table. Their snapshots can differ legitimately as new quotes
            # arrive. The exported JSONL is the authoritative population for
            # publication; report preflight/export differences rather than
            # rejecting an otherwise complete, successfully serialized export.
            # The per-season tally is accumulated from EACH exported record.
            source_count_drift = count != totals['pregame_rows'] or dict(observed) != expected
            result.update(
                preflight_rows=int(totals['pregame_rows']),
                preflight_by_season=expected,
                exported_rows=count,
                observed_by_season=dict(observed),
                source_count_drift_observed=bool(source_count_drift),
                source_count_drift_rows=count-int(totals['pregame_rows']),
                source_count_drift_by_season={
                    str(y):int(observed.get(y,0))-int(expected.get(y,0))
                    for y in sorted(set(observed)|set(expected))
                    if int(observed.get(y,0))!=int(expected.get(y,0))},
                reconciliation_policy='PUBLISH_COMPLETE_EXPORT__REPORT_SOURCE_SNAPSHOT_DRIFT')
            if count == 0 or sum(observed.values()) != count:
                result.update(status='HOLD_MARKET_RICH_EXPORT_SELF_RECONCILIATION_FAILED')
                return result
            if storage_client is None:
                from google.cloud import storage
                storage_client=storage.Client(project=project)
            bucket=storage_client.bucket(location.netloc)
            blob=bucket.blob(location.path.lstrip('/'))
            blob.upload_from_filename(str(path),content_type='application/gzip')
            with path.open('rb') as inp:
                for block in iter(lambda:inp.read(1024*1024),b''):sha.update(block)
        result.update(status='MARKET_RICH_PREGAME_FEATURE_FEED_AVAILABLE',
                      published_rows=count,publication_uri=publish_uri,
                      publication_sha256=sha.hexdigest(),by_season_published=dict(observed))
    except Exception as exc:
        result.update(status='HOLD_MARKET_RICH_PUBLISH_FAILED',exported_rows=count,
                      exception=type(exc).__name__+':'+str(exc))
    return result


# ---------------- V5.5 integrated ML research (not betting authority) ----------------
# This implementation deliberately shares the verified canonical Stage1/Stage2
# observation ledgers. No second candidate selector or independent job.
ML_CORE_FIELDS = ('Opening_Spread','Opening_Total','Away_Travel_Miles','Away_Time_Zones_Crossed',
                  'Neutral_Site','Venue_Elevation','Altitude_Gain',
                  'Team_Prior_ATS_Rate','Opponent_Prior_ATS_Rate',
                  'Team_Prior_Win_Rate','Opponent_Prior_Win_Rate',
                  'Team_Prior_Scoring_Avg','Opponent_Prior_Scoring_Avg')
ML_STAT_FIELDS = ('Opening_Spread','Opening_Total','Team_Prior_ATS_Rate','Opponent_Prior_ATS_Rate',
                  'Team_Prior_Win_Rate','Opponent_Prior_Win_Rate',
                  'Team_Prior_Scoring_Avg','Opponent_Prior_Scoring_Avg')
ML_MARKET_FIELDS = ('SharpBetScore','Sharp_Move_Signal','Delta_vs_Sharp',
                    'Sharp_Limit_Jump','Sharp_Time_Score','Limit_Jump',
                    'Market_Leader','Is_Pinnacle','Sharp_Limit_Total')
ML_SCHEMA = 'NCAAF_V55_ML_RESEARCH_V3_SPREAD_TOTAL_PREGAME_REFERENCES'
# These features are derived from historical scores_with_features snapshots.
# The current/live moves table is NEVER used for model fitting.
ML_HIST_MARKET_FIELDS = ('MARKET_SPREAD_OPEN','MARKET_SPREAD_LATEST',
                         'MARKET_SPREAD_MOVE','MARKET_TOTAL_OPEN','MARKET_TOTAL_LATEST',
                         'MARKET_TOTAL_MOVE','MARKET_H2H_HOME_PRICE',
                         'MARKET_SPREAD_BOOKS','MARKET_TOTAL_BOOKS',
                         'MARKET_SNAPSHOT_COUNT')

def ml_historical_market_rows(*,client,canonical_manifest,canonical_sides,
                              canonical_audit,project='sharplogger',dataset='sharp_data',
                              capture_reference_evidence=False):
    """Verified historical 2013-25 snapshots from scores_with_features ONLY.

    Match through the EXISTING V5.2 canonical crosswalk, accept only an
    observed pre-kick snapshot, and preserve bookmaker direction. No simulated
    historical sharp score or synthesized quote timestamp is permissible.
    """
    _, games, native, teams, _ = _checked_canonical(
        canonical_manifest,canonical_sides,canonical_audit)
    fq=f'{project}.{dataset}.scores_with_features'
    try:
        schema={f.name for f in client.get_table(fq).schema}
    except Exception as exc:
        return [],{'status':'HOLD_HISTORICAL_MARKET_TABLE_UNAVAILABLE',
                   'source':fq,'error':type(exc).__name__+':'+str(exc)}
    def column(*names):return next((n for n in names if n in schema),None)
    kickoff=column('feat_Game_Start','Game_Start','Commence_Hour')
    snapshot=column('Snapshot_Timestamp','Time','Observed_At','Captured_At','Quote_Timestamp')
    market=column('Market','market')
    outcome=column('Outcome','outcome')
    value=column('Value','Line_Value','Quoted_Value')
    key=column('Game_Key','game_key','source_game_id')
    home=column('Home_Team_Norm','Home_Team','home_team')
    away=column('Away_Team_Norm','Away_Team','away_team')
    opener=column('First_Line_Value','Open_Value','Opening_Line')
    book=column('Bookmaker','Book','bookmaker')
    missing=[name for name,v in [('kickoff',kickoff),('snapshot_timestamp',snapshot),
       ('market',market),('outcome',outcome),('value',value)] if v is None]
    if not key and (not home or not away):missing.append('game_identity')
    if missing:
        return [],{'status':'HOLD_HISTORICAL_MARKET_SOURCE_SCHEMA',
                   'source':fq,'missing':missing,'present_columns':sorted(schema)}
    selected=list(dict.fromkeys(x for x in (kickoff,snapshot,market,outcome,value,key,
                                            home,away,opener,book) if x))
    sql=('SELECT '+','.join('`'+c+'`' for c in selected)+f' FROM `{fq}` '
         f'WHERE EXTRACT(YEAR FROM SAFE_CAST(`{kickoff}` AS TIMESTAMP)) BETWEEN 2013 AND 2025 '
         f'AND SAFE_CAST(`{snapshot}` AS TIMESTAMP) < SAFE_CAST(`{kickoff}` AS TIMESTAMP) '
         f'AND `{value}` IS NOT NULL' +
         (" AND UPPER(TRIM(CAST(`Sport` AS STRING))) IN ('NCAAF','NCAA FOOTBALL','COLLEGE FOOTBALL')" if 'Sport' in schema else ''))
    try:
        rows=[dict(r.items()) for r in client.query(sql).result(page_size=10000)]
    except Exception as exc:
        return [],{'status':'HOLD_HISTORICAL_MARKET_SOURCE_QUERY',
                   'source':fq,'error':type(exc).__name__+':'+str(exc)}
    identity=_verified_snapshot_identity_index(canonical_manifest,canonical_sides,canonical_audit)
    holds=Counter(); grouped=defaultdict(list); strict_events=defaultdict(list)
    for r in rows:
        kt=clock(r.get(kickoff));st=clock(r.get(snapshot))
        if kt is None or st is None or st>=kt:
            holds['NOT_VERIFIED_PREKICK']+=1;continue
        season=kt.year;gid=None
        src=str(r.get(key) or '').strip() if key else ''
        if src:gid=native.get((season,src)) or (src if (season,src) in games else None)
        # Existing identity recovery: both named teams, exact date, unique game.
        if not gid and home and away:
            test={'Commence_Hour':r.get(kickoff),
                  'Home_Team_Norm':r.get(home),'Away_Team_Norm':r.get(away)}
            gid,_=_resolve_exact_snapshot_identity(test,identity)
        if not gid:
            holds['NO_VERIFIED_CANONICAL_IDENTITY']+=1;continue
        g=games.get((season,gid))
        if not g or g.get('role_verification_status')!='HOME_AWAY_VERIFIED':
            holds['NO_VERIFIED_CANONICAL_ROLES']+=1;continue
        sides=teams[(season,gid)]
        homekeys=[k for k,v in sides.items() if str(v.get('is_home_verified'))=='1']
        if len(homekeys)!=1:
            holds['NON_UNIQUE_HOME_SIDE']+=1;continue
        if home and away:
            hn=_canonical_name(r.get(home));an=_canonical_name(r.get(away))
            sh=sides[homekeys[0]]
            ah=next(v for k,v in sides.items() if k!=homekeys[0])
            if hn not in {_canonical_name(sh.get('cfbd_team_key')),_canonical_name(sh.get('source_team_label'))} or \
               an not in {_canonical_name(ah.get('cfbd_team_key')),_canonical_name(ah.get('source_team_label'))}:
                holds['NAMED_SIDES_DISAGREE']+=1;continue
        side=str(r.get(outcome) or '').strip().lower()
        mk=normal_market(r.get(market))
        if mk not in MARKETS:
            holds['UNKNOWN_MARKET']+=1;continue
        if mk=='totals':
            if side not in ('over','under'):
                holds['TOTAL_DIRECTION_UNKNOWN']+=1;continue
        else:
            sh=sides[homekeys[0]]
            ah=next(v for k,v in sides.items() if k!=homekeys[0])
            hs={_canonical_name(sh.get('cfbd_team_key')),_canonical_name(sh.get('source_team_label'))}
            aws={_canonical_name(ah.get('cfbd_team_key')),_canonical_name(ah.get('source_team_label'))}
            sn=_canonical_name(side)
            if sn in hs:side='home'
            elif sn in aws:side='away'
            else:
                holds['UNVERIFIED_OUTCOME_SIDE']+=1;continue
        v=_ml_number(r.get(value));o=_ml_number(r.get(opener)) if opener else float('nan')
        if not math.isfinite(v):holds['INVALID_PRICE_VALUE']+=1;continue
        grouped[(season,gid)].append((st,mk,side,v,o,str(r.get(book) or '') if book else ''))
        if capture_reference_evidence and mk in ('spreads','totals') and book and str(r.get(book) or '').strip() and home and away and kt.date().isoformat()==str(g.get('game_date') or '')[:10]:
            strict_events[(season,gid)].append((st,kt,mk,side,v,str(r[book]).strip()))
    result=[]
    for (season,gid),events in grouped.items():
        features={f:float('nan') for f in ML_HIST_MARKET_FIELDS}
        features['MARKET_SNAPSHOT_COUNT']=float(len(events))
        for mk,side,fopen,flast,fmove,fbooks in (
            ('spreads','home','MARKET_SPREAD_OPEN','MARKET_SPREAD_LATEST','MARKET_SPREAD_MOVE','MARKET_SPREAD_BOOKS'),
            ('totals','over','MARKET_TOTAL_OPEN','MARKET_TOTAL_LATEST','MARKET_TOTAL_MOVE','MARKET_TOTAL_BOOKS')):
            observed=sorted((e for e in events if e[1]==mk and e[2]==side),key=lambda e:(e[0],e[5]))
            if not observed:continue
            # Never manufacture movement by comparing DIFFERENT bookmakers.
            # Aggregate each book's own opening-to-latest change; do not
            # pick a bookmaker on the basis of the eventual result.
            per_book=defaultdict(list)
            for event in observed:per_book[event[5]].append(event)
            opens=[];lates=[];moves=[]
            for group in per_book.values():
                first,last=group[0],group[-1]
                opened=first[4] if math.isfinite(first[4]) else first[3]
                opens.append(opened);lates.append(last[3]);moves.append(last[3]-opened)
            features[fopen]=sum(opens)/len(opens)
            features[flast]=sum(lates)/len(lates)
            features[fmove]=sum(moves)/len(moves)
            features[fbooks]=float(len([b for b in per_book if b]))
        ml=sorted((e for e in events if e[1]=='h2h' and e[2]=='home'),key=lambda e:(e[0],e[5]))
        if ml:features['MARKET_H2H_HOME_PRICE']=ml[-1][3]
        if not any(math.isfinite(features[f]) for f in ML_HIST_MARKET_FIELDS if f!='MARKET_SNAPSHOT_COUNT'):
            holds['NO_DIRECTIONALLY_VERIFIED_MARKET_FEATURE']+=1;continue
        # The label reference is a verified prekick market quote, not a
        # retrospective closing number. Preserve direction (HOME/OVER).
        # No synthetic market lines are created from game scores.
        result.append({'season':season,'game_id':gid,'core_features':features,
                       'spread_home_line':features['MARKET_SPREAD_LATEST'],
                       'total_over_line':features['MARKET_TOTAL_LATEST'],
                       'spread_label_source':'SCORES_WITH_FEATURES_PREKICK_HOME',
                       'total_label_source':'SCORES_WITH_FEATURES_PREKICK_OVER',
                       'home_ml_quote':ml[-1][3] if ml else None,
                       'home_ml_quote_book':ml[-1][5] if ml else None,
                       'original_quote_capture_certified':False})
    if capture_reference_evidence:
        # Independent exact-line recovery, using the actual timestamped source
        # rows and paired same-book values. This is a reference, not a price.
        for row in result:
            k=(row['season'],row['game_id']); strict=strict_events.get(k,())
            evidence=v55_r23_paired_reference_evidence(strict,row)
            # All market rows used by the original reference must be present
            # in the strict timestamp/identity/book lane (not just equal means).
            row['r23_exact_reference_evidence']={m:v for m,v in evidence.items()
                if sum(e[2]==m for e in strict)==sum(e[1]==m for e in grouped[k])}
    return sorted(result,key=lambda x:(x['season'],x['game_id'])),{
        'status':'HISTORICAL_MARKET_SNAPSHOTS_JOINED' if result else 'HOLD_NO_HISTORICAL_MARKET_SNAPSHOTS_MATCHED',
        'source':fq,'snapshot_time_field':snapshot,'kickoff_field':kickoff,
        'scanned_prekick_rows':len(rows),'matched_games':len(result),'holds':dict(holds),
        'feature_vintage_certified':False,
        'source_policy':'PREKICK_TIMESTAMP_REQUIRED__STAGE1_V52_IDENTITIES__NO_FORWARD_MOVES'}



def v55_r23_paired_reference_evidence(events, reference):
    """All named books in the original consensus must have paired last lines.

    No odds, missing sides, conflicting same-time quotes or unmatched kickoff
    are synthesized. The existing reference value must reproduce exactly.
    """
    result={}
    for m,side,opp,field in (('spreads','home','away','spread_home_line'),('totals','over','under','total_over_line')):
        target=num(reference.get(field))
        if target is None:continue
        selected=[e for e in events if e[2]==m];books=sorted({e[5] for e in selected if e[3]==side})
        if not books:continue
        proof=[];valid=True
        for book in books:
            paired=[]
            for direction in (side,opp):
                candidates=[e for e in selected if e[3]==direction and e[5]==book]
                if not candidates:valid=False;break
                latest=max(e[0] for e in candidates);last={(e[1],e[4]) for e in candidates if e[0]==latest}
                if len(last)!=1:valid=False;break
                kickoff,line=next(iter(last))
                if not latest<kickoff:valid=False;break
                paired.append((latest,kickoff,line))
            if not valid:break
            a,b=paired
            if a[1]!=b[1] or (abs(a[2]+b[2])>1e-7 if m=='spreads' else abs(a[2]-b[2])>1e-7):valid=False;break
            if (m=='spreads' and abs(a[2])>100) or (m=='totals' and not 1<=a[2]<=150):valid=False;break
            proof.append([book,a[0].isoformat(),b[0].isoformat(),a[1].isoformat(),a[2],b[2]])
        if valid and proof and abs(sum(r[4] for r in proof)/len(proof)-target)<=1e-9:
            result[m]={'line':target,'paired_books':proof,'source':'scores_with_features','reference_not_executable_historical_price':True}
    return result


def _ml_number(value):
    if value in (None,'','NULL'):return float('nan')
    if isinstance(value,bool):return float(value)
    try:
        x=float(value)
        return x if math.isfinite(x) else float('nan')
    except (ValueError,TypeError):return float('nan')

def _ml_table_rows(client,table,required,optional,where):
    """Use ONLY explicit pregame allowlists; no outcomes can enter feature X."""
    if not all(x.replace('_','').isalnum() for x in required+optional):
        raise ValueError('INVALID_ML_FEATURE_IDENTIFIER')
    schema={f.name for f in client.get_table(table).schema}
    missing=sorted(set(required)-schema)
    if missing:return [],{'status':'HOLD_REQUIRED_SOURCE_COLUMNS_MISSING','missing':missing}
    included=[f for f in optional if f in schema]
    columns=list(required)+included
    sql='SELECT '+','.join('`'+c+'`' for c in columns)+' FROM `'+table+'` '+where
    rows=[dict(r.items()) for r in client.query(sql).result(page_size=10000)]
    return rows,{'status':'LOADED','source_rows':len(rows),'feature_columns':included,
                 'missing_optional':sorted(set(optional)-set(included))}

def ml_cfbd_prior_training_rows(*,client,canonical_manifest,canonical_sides,
                                canonical_audit,project='sharplogger',dataset='sharp_data'):
    """Build a game-level ML matrix from the existing CFBD pre-game *_Prior fields.

    CFBD Game_ID + Team_Key must match BOTH original V5.2 sides. Never use
    final score, contemporaneous game stats or retrospective system outcomes
    as input features. Historical spread and total labels are intentionally
    absent until the exact original line/total is independently established.
    """
    _,games,_,teams,_=_checked_canonical(canonical_manifest,canonical_sides,canonical_audit)
    table=f'{project}.{dataset}.ncaaf_cfbd_archive_research_v1'
    try:
        fields={f.name:getattr(getattr(f,'field_type',None),'upper',lambda: str(getattr(f,'field_type','')).upper())()
                for f in client.get_table(table).schema}
    except Exception as exc:
        return [],{'status':'HOLD_CFBD_SOURCE_UNAVAILABLE','source':table,
                   'error':type(exc).__name__+':'+str(exc)}
    required={'Game_ID','Game_Date','Team_Key'}
    if not required.issubset(fields):
        return [],{'status':'HOLD_CFBD_REQUIRED_FIELDS','source':table,
                   'missing':sorted(required-set(fields))}
    feature_cols=sorted(c for c,t in fields.items() if
        (c=='CFBD_Games_Prior' or (c.startswith('CFBD_') and c.endswith('_Prior')))
        and t in ('FLOAT','FLOAT64','INTEGER','INT64','NUMERIC','BIGNUMERIC'))
    if not feature_cols:
        return [],{'status':'HOLD_NO_CFBD_PREGAME_PRIORS','source':table}
    has_season='Season' in fields
    cols=['Game_ID','Game_Date','Team_Key']+(['Season'] if has_season else [])+feature_cols
    predicate=('SAFE_CAST(`Season` AS INT64) BETWEEN 2013 AND 2025' if has_season else
               'EXTRACT(YEAR FROM Game_Date) BETWEEN 2013 AND 2025')
    sql=('SELECT '+','.join('`'+c+'`' for c in cols)+f' FROM `{table}` WHERE '+predicate)
    try:
        source_rows=client.query(sql).result(page_size=10000)
    except Exception as exc:
        return [],{'status':'HOLD_CFBD_PRIOR_QUERY_FAILED','source':table,
                   'error':type(exc).__name__+':'+str(exc)}
    # Exactly two separately identified sides per canonical CFBD game.
    observed=defaultdict(dict);holds=Counter();raw_count=0
    # The immutable V5.2 two-sided ledger already supplies two independently
    # recorded names for each side. Only exact normalized, UNIQUE matches
    # against those ledger fields are admissible; never guess a team from a
    # score, opponent, fuzzy distance, or historical model prediction.
    side_aliases={}
    for game_key,side_map in teams.items():
        aliases=defaultdict(set)
        for side_key,side in side_map.items():
            for candidate in (side_key,side.get('cfbd_team_key'),side.get('source_team_label')):
                normalized=_canonical_name(candidate)
                if normalized:aliases[normalized].add(side_key)
        side_aliases[game_key]=aliases
    for rr in source_rows:
        raw_count+=1;r=dict(rr.items())
        gd=r.get('Game_Date')
        try:year=int(r['Season']) if has_season else int(str(gd)[:4]);gid=str(int(r['Game_ID']))
        except (ValueError,TypeError,OverflowError):
            holds['INVALID_GAME_ID_OR_DATE']+=1;continue
        if (year,gid) not in games:
            holds['NOT_IN_VERIFIED_STAGE1']+=1;continue
        if str(gd)[:10] != str(games[(year,gid)].get('game_date') or '')[:10]:
            holds['CFBD_GAME_DATE_DISAGREES_WITH_STAGE1']+=1;continue
        side_map=teams[(year,gid)]
        normalized_key=_canonical_name(r['Team_Key'])
        matches=side_aliases[(year,gid)].get(normalized_key,set())
        if len(matches)!=1:
            holds['CFBD_TEAM_KEY_NOT_EXACT_STAGE1_SIDE' if not matches else
                  'CFBD_TEAM_ALIAS_AMBIGUOUS_STAGE1_SIDES']+=1;continue
        k=next(iter(matches))
        if _canonical_name(k)!=normalized_key:
            holds['CFBD_VERIFIED_STAGE1_SOURCE_LABEL_ALIAS_RECOVERED']+=1
        current=observed[(year,gid)].get(k)
        if k in observed[(year,gid)]:
            # Exact repeat rows are a warehouse artifact, not two conflicting
            # observations. Compare all selected feature values and game keys;
            # a prior conflict (None) must NEVER be restored by later repeats.
            if current is not None and current==r:
                holds['IDENTICAL_CFBD_SIDE_REPEAT_DEDUPED']+=1
            else:
                observed[(year,gid)][k]=None
                holds['CONFLICTING_CFBD_SIDE_DUPLICATE']+=1
        else:observed[(year,gid)][k]=r
    matrix=[];matched_by_season=Counter();excluded_games_by_season=defaultdict(Counter)
    canonical_by_year=Counter(yr for yr,gid in games)
    observed_by_year=Counter(yr for yr,gid in observed)
    for year,gid in games:
        if (year,gid) not in observed:
            excluded_games_by_season[year]['NO_MATCHED_CFBD_SOURCE_SIDE_ROWS']+=1
    for (year,gid),side_rows in sorted(observed.items()):
        g=games[(year,gid)];side_map=teams[(year,gid)]
        if g.get('role_verification_status')!='HOME_AWAY_VERIFIED':
            holds['UNVERIFIED_GAME_ROLES']+=1
            excluded_games_by_season[year]['UNVERIFIED_GAME_ROLES']+=1
            continue
        home=[k for k,v in side_map.items() if str(v.get('is_home_verified')).lower() in ('1','true','yes')]
        if len(home)!=1 or len(side_rows)!=2 or set(side_rows)!=set(side_map) or any(v is None for v in side_rows.values()):
            holds['INCOMPLETE_OR_DUPLICATE_CFBD_TWO_SIDES']+=1
            excluded_games_by_season[year]['INCOMPLETE_OR_DUPLICATE_CFBD_TWO_SIDES']+=1
            continue
        hkey=home[0];akey=next(k for k in side_map if k!=hkey)
        hs=_ml_number(side_map[hkey].get('team_score'))
        av=_ml_number(side_map[akey].get('team_score'))
        h_opp=_ml_number(side_map[hkey].get('opponent_score'))
        a_opp=_ml_number(side_map[akey].get('opponent_score'))
        if not (all(math.isfinite(v) and v>=0 for v in (hs,av,h_opp,a_opp)) and hs==a_opp and av==h_opp):
            holds['UNVERIFIED_FINAL_SCORE_ORIENTATION']+=1;continue
        if hs==av:
            holds['TIED_FINAL_SCORE']+=1;continue
        hx=side_rows[hkey];ax=side_rows[akey]
        # Numeric prior-only feature differences preserve home/away orientation.
        features={}
        for c in feature_cols:
            hv=_ml_number(hx.get(c));vv=_ml_number(ax.get(c))
            features['CFBD_DIFF_'+c]=(hv-vv if math.isfinite(hv) and math.isfinite(vv) else float('nan'))
        if not any(math.isfinite(v) for v in features.values()):
            holds['ALL_PRIOR_FEATURES_NULL']+=1;continue
        matched_by_season[year]+=1
        matrix.append({'season':year,'game_id':gid,'date':g.get('game_date'),
                       'core_features':features,'home_score':hs,'away_score':av,
                       'label_h2h':int(hs>av),
                       'label_spread':None,'label_totals':None})
    audit={'status':'CFBD_PRIOR_MATRIX_BUILT' if matrix else 'HOLD_NO_MATCHED_CFBD_TRAINING_GAMES',
           'source':table,'source_rows':raw_count,'matched_games':len(matrix),
           'available_prior_columns':len(feature_cols),
           'canonical_games_by_season':dict(sorted(canonical_by_year.items())),
           'cfbd_games_with_at_least_one_matched_side_by_season':dict(sorted(observed_by_year.items())),
           'matched_games_by_season':dict(sorted(matched_by_season.items())),
           'excluded_canonical_games_by_season':{str(y):dict(c) for y,c in sorted(excluded_games_by_season.items())},
           'identity_recovery_policy':'ONLY_UNIQUE_VERIFIED_STAGE1_SIDE_LABEL_ALIASES; EXACT_REPEAT_DEDUP',
           'feature_policy':'ONLY_CFBD_PRIOR_FIELDS__HOME_MINUS_AWAY__CANONICAL_LABELS',
           'labels':{'h2h':len(matrix),'spreads':0,'totals':0},
           'holds':dict(holds),'feature_vintage_certified':False,
           'spread_total_policy':'TIMED_REFERENCES_FOR_PREGAME_LANE; UNTIMED_ARCHIVE_ONLY_FOR_SEPARATE_RETROSPECTIVE_LANE',
           'bet_authority':0}
    return matrix,audit


def ml_historical_training_rows(*,client=None,project='sharplogger',dataset='sharp_data',
                               canonical_manifest=None,canonical_sides=None,canonical_audit=None):
    """Canonical V5.2 + CFBD prior-feature dataset is the ML source of truth.

    Prior versions queried the legacy historical_core_training_vw first, then
    fell back to CFBD only when *zero* legacy games joined. This permitted a
    partially matching legacy view to silently substitute a small, differently
    populated sample for the 2013-2025 canonical CFBD population. Never do
    that. Reuse the already verified V5.2 ledger and historical CFBD prior
    features directly; Stage2/V6 frozen brains attach separately by that ID.

    Market snapshots and untimed reference quotes attach later, independently,
    preserving their separate executable/research-only evidence rules.
    """
    if canonical_manifest is None or canonical_sides is None or canonical_audit is None:
        return [],{'status':'HOLD_CANONICAL_V52_LEDGER_REQUIRED','bet_authority':0}
    if client is None:
        from google.cloud import bigquery
        client=bigquery.Client(project=project)
    rows,audit=ml_cfbd_prior_training_rows(client=client,
        canonical_manifest=canonical_manifest,canonical_sides=canonical_sides,
        canonical_audit=canonical_audit,project=project,dataset=dataset)
    audit['source_selection']='VERIFIED_V5_2_LEDGER_PLUS_CFBD_PRIORS_PRIMARY'
    audit['legacy_view_selection']='NEVER_USED_TO_REPLACE_VERIFIED_CFBD_POPULATION'
    audit['frozen_brain_inputs']='EXISTING_CANONICAL_V6_EVENTS_JOINED_BY_CFBD_GAME_ID'
    audit['historic_market_labels']='TIMED_SNAPSHOT_PRIMARY__UNTIMED_ARCHIVE_RETROSPECTIVE_ONLY'
    audit['bet_authority']=0
    return rows,audit

def _ml_model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=90,learning_rate=.05,max_leaf_nodes=9,
             min_samples_leaf=55,l2_regularization=8.0,random_state=20261109)

def _ml_fitting_series(data,features,label,min_train=240,min_validation=30,period_field="season"):
    """Expanding-season OOF: only earlier years train each season."""
    import numpy as np
    X=np.array([[_ml_number(r.get('core_features',{}).get(k)) for k in features] for r in data],dtype=float)
    yy=np.array([r.get(label) if r.get(label) in (0,1) else -1 for r in data],dtype=int)
    years=np.array([int(r[period_field]) for r in data],dtype=int)
    # fixed fills based on each training window only; hist HGB handles NaNs directly.
    valid=yy>=0;pred=np.full(len(data),np.nan);folds=[]
    for yr in sorted(set(years)):
        train=np.where(valid & (years<yr))[0]
        test=np.where(valid & (years==yr))[0]
        if len(train)<min_train or len(test)<min_validation or len(set(yy[train]))<2:continue
        m=_ml_model();m.fit(X[train],yy[train]);pred[test]=m.predict_proba(X[test])[:,1]
        folds.append({'season':int(yr),'train_games':len(train),'test_games':len(test)})
    oof=np.isfinite(pred)
    report={'folds':folds,'oof_games':int(oof.sum()),'training_games':int(valid.sum()),
            'features':list(features),'period_type':period_field,'status':'EXPANDING_SEASON_OOF' if folds else 'HOLD_INSUFFICIENT_CHRONOLOGICAL_FOLDS'}
    if oof.any():
        from sklearn.metrics import log_loss, brier_score_loss
        report.update(oof_logloss=round(float(log_loss(yy[oof],pred[oof],labels=[0,1])),6),
                      oof_brier=round(float(brier_score_loss(yy[oof],pred[oof])),6))
    fitted=None
    if oof.any() and len(set(yy[valid]))==2:
        fitted=_ml_model();fitted.fit(X[valid],yy[valid])
    return pred,report,fitted


def _ml_fitting_within_season(data, features, label, *, min_train=240, min_validation=10):
    """Research-only weekly walk-forward when historical line labels cover one season.

    Same-week games never enter the earlier-week training sample. The model
    remains uncertified until availability of all features is independently
    established, even though market snapshots were observed before kickoff.
    """
    import numpy as np
    from sklearn.metrics import log_loss,brier_score_loss
    X=np.array([[_ml_number(r.get('core_features',{}).get(k)) for k in features] for r in data],dtype=float)
    yy=np.array([r.get(label) if r.get(label) in (0,1) else -1 for r in data],dtype=int)
    datekeys=[]
    for r in data:
        try:
            dt=datetime.fromisoformat(str(r.get('date') or '')[:10])
            yw=dt.isocalendar()
            datekeys.append(yw.year*100+yw.week)
        except (ValueError,AttributeError):datekeys.append(-1)
    dates=np.array(datekeys,dtype=int)
    valid=(yy>=0)&(dates>=0)
    p=np.full(len(data),np.nan);folds=[]
    for week in sorted(set(dates[valid])):
        train=np.where(valid & (dates<week))[0]
        test=np.where(valid & (dates==week))[0]
        if len(train)<min_train or len(test)<min_validation or len(set(yy[train]))<2:continue
        m=_ml_model();m.fit(X[train],yy[train]);p[test]=m.predict_proba(X[test])[:,1]
        folds.append({'iso_week':int(week),'train_games':len(train),'test_games':len(test)})
    tested=np.isfinite(p)
    audit={'status':'EXPLORATORY_WITHIN_SEASON_WEEKLY_OOF' if tested.any() else 'HOLD_INSUFFICIENT_WEEKLY_FOLDS',
           'period_type':'iso_week','training_games':int(valid.sum()),'oof_games':int(tested.sum()),
           'folds':folds,'features':list(features),'pre_game_feature_vintage_certified':False}
    if tested.any():
        audit.update(oof_brier=round(float(brier_score_loss(yy[tested],p[tested])),6),
                     oof_logloss=round(float(log_loss(yy[tested],p[tested],labels=[0,1])),6))
    fitted=None
    if tested.any() and len(set(yy[valid]))==2:
        fitted=_ml_model();fitted.fit(X[valid],yy[valid])
    return p,audit,fitted


def _ml_train_with_chronological_fallback(data,features,label,*,min_train=240):
    # Prefer season-isolated validation. Weekly fallback is explicitly
    # exploratory, and is only attempted when labeled data spans one season.
    pred,audit,model=_ml_fitting_series(data,features,label,min_train=min_train)
    if model is not None:return pred,audit,model
    seasons={int(r['season']) for r in data if r.get(label) in (0,1)}
    if len(seasons)!=1:return pred,audit,model
    wp,wa,wm=_ml_fitting_within_season(data,features,label,min_train=min_train)
    if wm is not None:
        wa['original_season_hold']=audit['status']
        return wp,wa,wm
    audit['weekly_fallback_hold']=wa['status']
    return pred,audit,model


def _ml_chronological_calibration(rows, oof_pred, label, *, min_train=240, min_validation=30):
    """Fit sigmoid calibrators only on earlier-season OOF base predictions.

    No current-season labels are available to the calibrator until a later
    season. A shadow forward calibrator is fit only after the audit succeeds.
    """
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss,brier_score_loss
    p=np.asarray(oof_pred,dtype=float)
    y=np.asarray([r.get(label) if r.get(label) in (0,1) else -1 for r in rows],dtype=int)
    years=np.asarray([int(r['season']) for r in rows],dtype=int)
    valid=np.isfinite(p)&(p>0)&(p<1)&(y>=0)
    logit=np.log(np.clip(p,1e-5,1-1e-5)/(1-np.clip(p,1e-5,1-1e-5)))
    cal=np.full(len(rows),np.nan); folds=[]
    for yr in sorted(set(years)):
        tr=np.where(valid & (years<yr))[0]
        te=np.where(valid & (years==yr))[0]
        if len(tr)<min_train or len(te)<min_validation or len(set(y[tr]))!=2:continue
        model=LogisticRegression(C=0.5,max_iter=300)
        model.fit(logit[tr].reshape(-1,1),y[tr])
        cal[te]=model.predict_proba(logit[te].reshape(-1,1))[:,1]
        folds.append({'season':int(yr),'earlier_oof_games':len(tr),'test_games':len(te)})
    tested=np.isfinite(cal)
    report={'status':'CALIBRATION_CHRONOLOGICAL_OOF' if tested.any() else 'HOLD_CALIBRATION_NO_VALID_FOLDS',
            'oof_games':int(tested.sum()),'folds':folds,'source_capture_certified':False}
    fitted=None
    if tested.any():
        report['same_game_raw_brier']=round(float(brier_score_loss(y[tested],p[tested])),6)
        report['same_game_raw_logloss']=round(float(log_loss(y[tested],p[tested],labels=[0,1])),6)
        report['calibrated_brier']=round(float(brier_score_loss(y[tested],cal[tested])),6)
        report['calibrated_logloss']=round(float(log_loss(y[tested],cal[tested],labels=[0,1])),6)
        report['calibration_improves_brier']=report['calibrated_brier']<report['same_game_raw_brier']
        fitted=LogisticRegression(C=0.5,max_iter=300)
        fitted.fit(logit[valid].reshape(-1,1),y[valid])
    return report,cal,fitted

def _ml_brain_counts(events):
    """No outcome-derived priors and no retroactive performance encoding."""
    counts=defaultdict(Counter);seen=set()
    for e in events:
        if e.get('market') not in MARKETS:continue
        family=str(e.get('brain') or '').upper()
        if family not in ('SYSTEM_MINER','BIG_AL','PATHI','PREDICTION_TRACKER'):continue
        try:
            key=(int(e['season']),str(e['cfbd_game_id']),str(e['target']),str(e['market']))
        except (KeyError,ValueError,TypeError):continue
        # One system cannot become multiple independent votes because the
        # same source event was ingested more than once. Different systems
        # remain distinct but the existing per-family cap still applies.
        system=str(e.get('system_id') or '').strip()
        # A missing system_id is not proof that two separate source events
        # came from one system. Deduplicate only byte-equivalent event
        # content when no explicit system identifier was recorded.
        identity=('SYSTEM',system) if system else ('EVENT',digest(e))
        unique=(key,family,identity)
        if unique in seen:continue
        seen.add(unique)
        counts[key][family]+=1
    return counts

def _ml_family_coverage(meta_rows, families=('SYSTEM_MINER','BIG_AL','PATHI','PREDICTION_TRACKER')):
    """Research feature-presence audit, not historical capture certification."""
    from collections import Counter
    by_family={}
    for family in families:
        field=family+'_NET'
        vals=[_ml_number(r.get('core_features',{}).get(field)) for r in meta_rows]
        active=[r for r,v in zip(meta_rows,vals) if math.isfinite(v) and v!=0]
        by_year=Counter(str(r['season']) for r in active)
        by_family[family]={'nonzero_net_games':len(active),'nonzero_net_games_by_season':dict(sorted(by_year.items())),
                           'feature_present_games':sum(math.isfinite(v) for v in vals),
                           'absent_or_balanced_net_games':len(meta_rows)-len(active),
                           'definition':'CAPPED_HOME_MINUS_AWAY_EVENT_COUNT__RETROSPECTIVE_UNCERTIFIED'}
    return {'meta_candidate_games':len(meta_rows),'families':by_family,
            'warning':'NONZERO_NET_IS_NOT_PROOF_OF_ORIGINALLY_AVAILABLE_PREGAME_EVIDENCE'}


def _ml_market_coverage(mrows):
    """Assess Market Rich fold viability without altering train/validation policy."""
    from collections import Counter
    by_year=Counter(str(r['season']) for r in mrows)
    by_label={k:dict(sorted(Counter(str(r['season']) for r in mrows if r.get(k) in (0,1)).items()))
              for k in ('label_h2h','label_spread','label_totals')}
    fields={f:sum(math.isfinite(_ml_number(r.get('core_features',{}).get(f))) for r in mrows)
            for f in ML_HIST_MARKET_FIELDS}
    return {'labeled_joined_games':len(mrows),'games_by_season':dict(sorted(by_year.items())),
            'label_games_by_season':by_label,'non_null_features':fields,
            'note':'Season folds require 240 earlier-year labeled games and 30 same-year labeled games by default.'}


def _ml_matched_probability_metrics(rows, predictions, label, min_games=1):
    """Strict paired-game scoring on exactly the same games for all named models."""
    from sklearn.metrics import brier_score_loss,log_loss
    from collections import Counter
    import numpy as np
    models=tuple(predictions)
    common=sorted(set.intersection(*(set(m) for m in predictions.values()))) if models else []
    by_key={(int(r['season']),str(r['game_id'])):r for r in rows}
    common=[key for key in common if key in by_key and by_key[key].get(label) in (0,1)
            and all(math.isfinite(float(predictions[name][key])) for name in models)]
    result={'status':'MATCHED_GAME_COMPARISON' if len(common)>=min_games else 'HOLD_NO_COMMON_OOF_GAMES',
            'same_games':len(common),'models':{},'by_season':dict(sorted(Counter(str(k[0]) for k in common).items())),
            'interpretation':'Paired metrics only, not a confidence interval or evidence of betting ROI.'}
    if not common:return result
    y=np.array([int(by_key[k][label]) for k in common])
    for name in models:
        p=np.array([float(predictions[name][k]) for k in common])
        result['models'][name]={'brier':round(float(brier_score_loss(y,p)),6),
                                'logloss':round(float(log_loss(y,p,labels=[0,1])),6)}
    return result


def _ml_attach_verified_market_labels(historical_rows, market_rows):
    """Attach market-conditional ATS/total targets to canonical *score* rows.

    Requires a prekick HOME spread or OVER total observation on a verified
    canonical game. Opening/movement values alone are not sufficient if the
    reference line is missing. Scores are labels ONLY, never model features.
    """
    index={(int(r['season']),str(r['game_id'])):r for r in historical_rows}
    audit=Counter(); examples=Counter()
    for market_row in market_rows or []:
        key=(int(market_row['season']),str(market_row['game_id']))
        r=index.get(key)
        if r is None:
            audit['NO_CANONICAL_TRAINING_ROW']+=1;continue
        hs=_ml_number(r.get('home_score'));aw=_ml_number(r.get('away_score'))
        if not all(math.isfinite(x) and x>=0 for x in (hs,aw)):
            audit['NO_CANONICAL_VERIFIED_SCORES']+=1;continue
        for kind,field,feature in (
            ('spread','spread_home_line','MARKET_SPREAD_LINE'),
            ('totals','total_over_line','MARKET_TOTAL_LINE')):
            line=_ml_number(market_row.get(field))
            if not math.isfinite(line):
                audit[kind+'_NO_VERIFIED_PREKICK_LINE']+=1;continue
            # Sanity bounds flag potentially mislabeled odds instead of
            # silently interpreting prices as points.
            if (kind=='spread' and not -70<=line<=70) or (kind=='totals' and not 1<=line<=150):
                audit[kind+'_OUT_OF_RANGE_LINE']+=1;continue
            if kind=='spread':
                margin=hs+line-aw;label='label_spread'
            else:
                margin=hs+aw-line;label='label_totals'
            if abs(margin)<1e-8:
                audit[kind+'_PUSH_EXCLUDED']+=1;continue
            target=int(margin>0)
            old=r.get(label)
            if old in (0,1) and old!=target:
                audit[kind+'_CONFLICTING_REFERENCE']+=1;continue
            r[label]=target
            r['core_features'][feature]=line
            r[kind+'_source']='VERIFIED_PREKICK_SCORES_WITH_FEATURES'
            audit[kind+'_LABELED']+=1
            examples[str(r['season'])+'_'+kind]+=1
    return {'status':'VERIFIED_PREGAME_MARKET_REFERENCE_LABEL_AUDIT',
            'counts':dict(audit),'labeled_by_season':dict(sorted(examples.items())),
            'market_reference':'LAST_PREKICK_OBSERVED_PER_BOOK__MEAN_ACROSS_BOOKS',
            'no_untimed_archive_fallback':True,
            'limitations':'Snapshot capture is prekick; independent market feature vintage certification remains required.'}


def _ml_ablation_report(meta_rows,fields,label,baseline_pred,*,min_train=240):
    """Same-game chronological leave-one-family-out comparison, research-only."""
    import numpy as np
    from sklearn.metrics import brier_score_loss,log_loss
    families=('SYSTEM_MINER','BIG_AL','PATHI','PREDICTION_TRACKER','MARKET_RICH')
    base=np.asarray(baseline_pred,dtype=float)
    y=np.asarray([r.get(label) if r.get(label) in (0,1) else -1 for r in meta_rows],dtype=int)
    results={}
    for fam in families:
        excluded={'MARKET_RICH_OOF'} if fam=='MARKET_RICH' else {fam+'_NET',fam+'_ORIGIN_OOF'}
        if not excluded.intersection(fields):continue
        reduced=[f for f in fields if f not in excluded]
        candidate,diagnostics,_=_ml_fitting_series(meta_rows,reduced,label,min_train=min_train)
        m=np.isfinite(base)&np.isfinite(candidate)&(y>=0)
        n=int(m.sum())
        if not n:
            results[fam]={'status':'HOLD_NO_IDENTICAL_OOF_GAMES','oof_games':0};continue
        bf=float(brier_score_loss(y[m],base[m]));af=float(brier_score_loss(y[m],candidate[m]))
        bl=float(log_loss(y[m],base[m],labels=[0,1]));al=float(log_loss(y[m],candidate[m],labels=[0,1]))
        results[fam]={'status':'EXPLORATORY_PAIRED_ABLATION','same_games':n,
                      'full_brier':round(bf,6),'without_brier':round(af,6),
                      'full_logloss':round(bl,6),'without_logloss':round(al,6),
                      'brier_gain_from_family':round(af-bf,6),
                      'logloss_gain_from_family':round(al-bl,6),
                      'warning':'RETROSPECTIVE_SOURCE_VINTAGE_UNCERTIFIED_NOT_PROOF_OF_BETTING_EDGE'}
    return {'status':'EXPLORATORY_SAME_GAME_CHRONOLOGICAL_ABLATION',
            'families':results,'capture_certified':False}



def ml_independent_candidate_audit(events, historical_rows, canonical_team_map, *, min_prior=20):
    """Audit EVERY family as a potential originator, without a CORE dependency.

    Each candidate is keyed to its own market/side/system. Prior historical W/L
    estimates use strictly earlier seasons, never the season being evaluated.
    Retrospective events lack original publication time and cannot authorize a bet.
    """
    families=('CORE','STAT','MARKET_RICH','SYSTEM_MINER','BIG_AL','PATHI','PREDICTION_TRACKER')
    by_game={(int(r['season']),str(r['game_id'])):r for r in historical_rows}
    seen=set(); accepted=[];holds=Counter(); coverage=defaultdict(Counter)
    for e in events:
        fam=str(e.get('brain') or '').upper(); mk=str(e.get('market') or '').lower()
        if fam not in families or mk not in ('h2h','spreads','totals'):
            holds['UNSUPPORTED_FAMILY_OR_MARKET']+=1;continue
        try:key=(int(e['season']),str(e['cfbd_game_id']))
        except (KeyError,ValueError,TypeError):
            holds['INVALID_GAME_KEY']+=1;continue
        target=str(e.get('target') or '').strip()
        system=str(e.get('system_id') or fam)
        unique=(key,mk,target,fam,system)
        if unique in seen:
            holds['DUPLICATE_SAME_SYSTEM']+=1;continue
        seen.add(unique)
        game=by_game.get(key)
        sides=canonical_team_map.get(key,{})
        if mk=='totals':
            if target not in ('OVER','UNDER'):
                holds['TOTAL_TARGET_NOT_EXPLICIT']+=1;continue
        else:
            if target not in sides:
                holds['TARGET_NOT_EXACT_CANONICAL_SIDE']+=1;continue
        coverage[(fam,mk)]['originations']+=1
        label={'h2h':'label_h2h','spreads':'label_spread','totals':'label_totals'}[mk]
        if not game or game.get(label) not in (0,1):
            holds['NO_MARKET_SPECIFIC_VERIFIED_LABEL']+=1;continue
        if mk=='totals':result=int(game[label] == int(target=='OVER'))
        else:
            side=sides[target]
            is_home=str(side.get('is_home_verified')).lower() in ('1','true','yes')
            if str(side.get('is_home_verified')).lower() not in ('0','1','true','false','yes','no'):
                holds['UNVERIFIED_HOME_AWAY_ROLE']+=1;continue
            result=int(game[label]==int(is_home))
        coverage[(fam,mk)]['graded']+=1
        coverage[(fam,mk)]['wins']+=result
        accepted.append((key[0],key[1],mk,target,fam,system,result))
    # Historical grade aggregation is based on unique GAME+FAMILY+SYSTEM+MARKET
    # origins; distinct source/market opportunities are not treated as independent
    # family support just because many rule observations fire for one game.
    years=sorted({row[0] for row in accepted})
    out_by_family=defaultdict(Counter)
    for yr in years:
        prior=defaultdict(lambda:[0,0])
        for y,g,m,t,f,system,result in accepted:
            if y>=yr:continue
            prior[(f,m,system)][0]+=1
            prior[(f,m,system)][1]+=result
        for y,g,m,t,f,system,result in accepted:
            if y!=yr:continue
            n,w=prior[(f,m,system)]
            if n>=min_prior:
                out_by_family[(f,m)]['prior_qualified']+=1
                # Beta(1,1) historical-only shrinkage, not a bet threshold.
    return {
        'status':'RETROSPECTIVE_INDEPENDENT_ORIGINATION_AUDIT_UNCERTIFIED',
        'core_required':False,'bet_authority':0,'source_capture_certified':False,
        'families':{f:{m:dict(coverage.get((f,m),{}),
                prior_qualified=out_by_family[(f,m)]['prior_qualified'])
                for m in ('h2h','spreads','totals')} for f in families},
        'unique_originations':sum(c['originations'] for c in coverage.values()),
        'graded_system_occurrences':len(accepted),
        'season_prior_qualified_candidates':sum(c['prior_qualified'] for c in out_by_family.values()),
        'holds':dict(holds),
        'warning':'FROZEN_RETROSPECTIVE_EVIDENCE_CAN_HAVE_SELECTION_BIAS; NO_AUTO_BET_AUTHORITY',
    }


def ml_archived_quote_vintage_audit(*,client,project='sharplogger',dataset='sharp_data'):
    """Discover earlier historical line coverage WITHOUT declaring untimed bets pregame.

    This query intentionally does not return archived lines to training. The
    archive lacks a certified capture timestamp and original source vintage.
    """
    fq=f'{project}.{dataset}.ncaaf_archive_market_provider_quotes_v1'
    try:
        table=client.get_table(fq)
        cols={c.name for c in table.schema}
        required={'season','game_id','provider','spread_quoted','total_quoted'}
        if not required.issubset(cols):
            return {'status':'HOLD_ARCHIVED_QUOTE_SCHEMA','missing_columns':sorted(required-cols)}
        # Reconstructing capture time from a file date or kickoff is forbidden.
        capture=next((c for c in ('quote_captured_at','captured_at','snapshot_timestamp','observed_at') if c in cols),None)
        sql=f"""SELECT SAFE_CAST(season AS INT64) AS season,
          COUNT(*) AS quote_rows, COUNT(DISTINCT CAST(game_id AS STRING)) AS distinct_source_games,
          COUNTIF(SAFE_CAST(spread_quoted AS FLOAT64) IS NOT NULL) AS spread_rows,
          COUNTIF(SAFE_CAST(total_quoted AS FLOAT64) IS NOT NULL) AS totals_rows
          FROM `{fq}` WHERE SAFE_CAST(season AS INT64) BETWEEN 2013 AND 2025
          GROUP BY season ORDER BY season"""
        years=[dict(r.items()) for r in client.query(sql).result()]
        return {'status':'ARCHIVED_MULTISEASON_QUOTES_UNTIMED_RESEARCH_ONLY',
                'source':fq,'by_season':years,'capture_column_present':bool(capture),
                'eligible_for_certified_training':False,
                'eligible_for_retrospective_reference_research':True,
                'hold':'ORIGINAL_CAPTURE_TIME_AND_LINE_CONVENTIONS_NOT_CERTIFIED',
                'policy':'ALLOW_SEPARATE_UNTIMED_REFERENCE_RESEARCH_ONLY; NEVER_LIVE_AUTHORITY_OR_CERTIFIED_OOF'}
    except Exception as exc:
        return {'status':'HOLD_ARCHIVED_QUOTE_AUDIT_FAILED','source':fq,
                'error':type(exc).__name__+':'+str(exc)}



# ------------------ Context-dependent timestamp policy ------------------
# A timestamp is essential to establish original/executable quote availability,
# intra-book movement, or the existence of a historical PT publication.
# It is NOT needed to grade a game against an *explicitly retrospective*
# reference spread/total. Such grades remain a separate, non-authoritative lane.

def ml_archived_reference_line_rows(*, client, canonical_manifest,
                                    canonical_sides, canonical_audit,
                                    project='sharplogger', dataset='sharp_data',
                                    max_rows=200000):
    """Load untimed historical references for exploratory, NOT executable, ML.

    Exact Stage1 V5.2 game identity and verified home/away orientation are
    required. A provider/game with inconsistent untimed values is excluded
    per market; valid providers aggregate by deterministic median. The archive
    spread's sign convention is UNVERIFIED: HOME is an explicit hypothesis and
    reverse-sign sensitivity is audited. No time is forged or inferred.
    """
    import re, statistics
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*',project) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',dataset):
        raise ValueError('INVALID_WAREHOUSE_NAME')
    if not 0 < max_rows <= 1000000:raise ValueError('INVALID_ARCHIVE_MAX_ROWS')
    _, games, native, teams, _=_checked_canonical(canonical_manifest,canonical_sides,canonical_audit)
    fq=f'{project}.{dataset}.ncaaf_archive_market_provider_quotes_v1'
    try:
        fields={f.name for f in client.get_table(fq).schema}
        required={'season','game_id','provider','spread_quoted','total_quoted'}
        if not required.issubset(fields):
            return [],{'status':'HOLD_ARCHIVE_REFERENCE_SCHEMA','missing':sorted(required-fields),
                       'source':fq,'bet_authority':0}
        sql=(f'SELECT season,game_id,provider,spread_quoted,total_quoted '
             f'FROM `{fq}` WHERE SAFE_CAST(season AS INT64) BETWEEN 2013 AND 2025 '
             f'ORDER BY season,game_id,provider LIMIT {max_rows+1}')
        rows=client.query(sql).result(page_size=10000)
    except Exception as exc:
        return [],{'status':'HOLD_ARCHIVE_REFERENCE_QUERY','source':fq,
                   'error':type(exc).__name__+':'+str(exc),'bet_authority':0}
    holds=Counter();providers=defaultdict(lambda:defaultdict(set));scanned=0
    for rr in rows:
        scanned+=1
        if scanned>max_rows:
            holds['ROW_LIMIT_REACHED']+=1;break
        r=dict(rr.items())
        try:yr=int(r.get('season'))
        except (ValueError,TypeError):holds['INVALID_SEASON']+=1;continue
        original=str(r.get('game_id') or '').strip()
        direct=original if (yr,original) in games else None
        cross=native.get((yr,original))
        if direct and cross and direct!=cross:
            holds['CANONICAL_ID_COLLISION']+=1;continue
        gid=direct or cross
        if not gid:
            holds['NO_VERIFIED_CANONICAL_GAME_ID']+=1;continue
        key=(yr,gid)
        if games[key].get('role_verification_status')!='HOME_AWAY_VERIFIED':
            holds['NO_VERIFIED_HOME_AWAY_ROLE']+=1;continue
        sides=teams[key]
        home=[a for a,v in sides.items() if str(v.get('is_home_verified')).strip()=='1']
        away=[a for a,v in sides.items() if str(v.get('is_home_verified')).strip()=='0']
        if len(home)!=1 or len(away)!=1 or home[0]==away[0]:
            holds['HOME_AWAY_NOT_UNIQUE']+=1;continue
        ht,at=sides[home[0]],sides[away[0]]
        h, a=num(ht.get('team_score')),num(at.get('team_score'))
        if (h is None or a is None or h<0 or a<0 or
            num(ht.get('opponent_score'))!=a or num(at.get('opponent_score'))!=h):
            holds['CANONICAL_SCORE_ORIENTATION_UNVERIFIED']+=1;continue
        book=str(r.get('provider') or '').strip().lower()
        if not book:holds['MISSING_PROVIDER']+=1;continue
        for market,field,low,high in (('spreads','spread_quoted',-70,70),
                                      ('totals','total_quoted',1,150)):
            v=num(r.get(field))
            if v is None or not low<=v<=high:
                holds[market+'_MISSING_OR_OUT_OF_RANGE']+=1;continue
            providers[(yr,gid,market)][book].add(float(v))
    if scanned>max_rows:
        return [],{'status':'HOLD_ARCHIVE_TRUNCATED','source':fq,
                   'rows_scanned':scanned,'holds':dict(holds),'bet_authority':0}
    game_refs=defaultdict(dict);by_year=Counter()
    for (yr,gid,market),by_book in sorted(providers.items()):
        good=[]
        for book,values in by_book.items():
            if len(values)!=1:
                holds['CONFLICTING_UNTIMED_PROVIDER_'+market.upper()]+=1;continue
            good.append(next(iter(values)))
        if not good:
            holds['ALL_PROVIDER_QUOTES_CONFLICT_'+market.upper()]+=1;continue
        # A wide spread across untimed providers may represent different
        # measurement periods or a bad line mapping. Do not synthesize a
        # representative reference from irreconcilable quotes.
        if len(good)>1 and max(good)-min(good)>(7.0 if market=='spreads' else 10.0):
            holds['CROSS_PROVIDER_DISPERSION_HOLD_'+market.upper()]+=1;continue
        line=float(statistics.median_low(good))
        game_refs[(yr,gid)][market]=(line,len(good))
        by_year[(yr,market)]+=1
    references=[]
    for (yr,gid),pairs in sorted(game_refs.items()):
        references.append({'season':yr,'game_id':gid,
            'spread_home_line_research':pairs.get('spreads',(None,0))[0],
            'total_over_line_research':pairs.get('totals',(None,0))[0],
            'spread_reference_books':pairs.get('spreads',(None,0))[1],
            'total_reference_books':pairs.get('totals',(None,0))[1],
            'reference_type':'UNTIMED_HISTORICAL_PROVIDER_MEDIAN',
            'spread_orientation':'ASSUMED_HOME_QUOTE_UNVERIFIED',
            'pregame_capture_verified':False,
            'executable_price_verified':False})
    return references,{
        'status':'ARCHIVED_REFERENCE_LINES_READY_RESEARCH_ONLY' if references else 'HOLD_NO_ARCHIVED_REFERENCE_LINES',
        'source':fq,'scanned_rows':scanned,'distinct_canonical_games':len(references),
        'reference_games_by_season_market':{f'{yr}_{market}':n for (yr,market),n in sorted(by_year.items())},
        'holds':dict(holds),'requires_original_capture_time':False,
        'does_not_verify_original_pregame_availability':True,
        'spread_sign_assumption':'HOME_QUOTED_UNVERIFIED_BY_HISTORICAL_SOURCE',
        'aggregation':'ACTUAL_QUOTED_MEDIAN_LOW_NONCONFLICTING_PROVIDERS_NOT_EXECUTABLE',
        'source_scope':'HISTORICAL_RESEARCH_ONLY_NO_LINE_MOVEMENT_ORIGINAL_BET_ROI',
        'bet_authority':0}


def ml_attach_research_reference_labels(historical_rows, archive_rows):
    """Preserve timed labels; attach separate retrospective ML targets only.

    Timed labels remain `label_spread`/`label_totals`; untimed backfills use
    distinct `*_reference` labels and features. Never overwrite certified
    inputs or give archived prices a fabricated opening/current timestamp.
    """
    indexed={(int(r['season']),str(r['game_id'])):r for r in historical_rows}
    audit=Counter();by_season=Counter();source_summary=Counter()
    # A valid observed-pregame reference is also valid for the research lane.
    for r in historical_rows:
        for mk,old,ref,field,newfield in (
            ('spreads','label_spread','label_spread_reference','MARKET_SPREAD_LINE','MARKET_SPREAD_LINE_REFERENCE'),
            ('totals','label_totals','label_totals_reference','MARKET_TOTAL_LINE','MARKET_TOTAL_LINE_REFERENCE')):
            if r.get(old) in (0,1):
                feature_values=r.get('core_features',{})
                timestamp_verified=r.get(('spread_source' if mk=='spreads' else 'totals_source'))=='VERIFIED_PREKICK_SCORES_WITH_FEATURES'
                line=_ml_number(feature_values.get(field))
                if not timestamp_verified and not math.isfinite(line):
                    # The optional legacy training view names its columns
                    # Opening_Spread/Opening_Total, but cannot establish when
                    # they were observed. Preserve them only as hypotheses.
                    oldname='Opening_Spread' if mk=='spreads' else 'Opening_Total'
                    line=_ml_number(feature_values.get(oldname))
                if not math.isfinite(line):
                    audit[mk+'_EXISTING_LABEL_MISSING_REFERENCE_LINE']+=1
                    continue
                r[ref]=int(r[old]);r['core_features'][newfield]=line
                if timestamp_verified:
                    r[mk+'_reference_source']='VERIFIED_PREKICK_SNAPSHOT'
                    source_summary[mk+'_TIMED']+=1
                else:
                    r[mk+'_reference_source']='LEGACY_NAMED_REFERENCE_UNTIMED'
                    source_summary[mk+'_EXISTING_UNTIMED']+=1
    for entry in archive_rows:
        key=(int(entry['season']),str(entry['game_id']))
        r=indexed.get(key)
        if r is None:
            audit['NO_CANONICAL_TRAINING_ROW']+=1;continue
        hs=_ml_number(r.get('home_score'));away=_ml_number(r.get('away_score'))
        if not all(math.isfinite(v) and v>=0 for v in (hs,away)):
            audit['NO_CANONICAL_SCORES']+=1;continue
        for mk,linefield,label,feature in (
            ('spreads','spread_home_line_research','label_spread_reference','MARKET_SPREAD_LINE_REFERENCE'),
            ('totals','total_over_line_research','label_totals_reference','MARKET_TOTAL_LINE_REFERENCE')):
            line=_ml_number(entry.get(linefield))
            if not math.isfinite(line):continue
            if (mk=='spreads' and not -70<=line<=70) or (mk=='totals' and not 1<=line<=150):
                audit[mk+'_INVALID_REFERENCE_RANGE']+=1;continue
            margin=hs+line-away if mk=='spreads' else hs+away-line
            if abs(margin)<1e-8:
                audit[mk+'_PUSH_EXCLUDED']+=1;continue
            label_value=int(margin>0)
            old=r.get(label)
            if old in (0,1):
                audit[mk+'_EXISTING_REFERENCE_PRESERVED']+=1
                if old!=label_value:audit[mk+'_ARCHIVE_DIFFERS_FROM_EXISTING_LABEL']+=1
                # Compare sign hypotheses against a timed quote when one
                # exists, but never infer proof of original archive timing.
                if mk=='spreads' and r.get('spread_source')=='VERIFIED_PREKICK_SCORES_WITH_FEATURES':
                    observed=_ml_number(r.get('core_features',{}).get('MARKET_SPREAD_LINE'))
                    if math.isfinite(observed) and abs(line)>.01:
                        same=abs(observed-line);flip=abs(observed+line)
                        if abs(same-flip)<1e-9:
                            audit['SPREAD_SIGN_SNAPSHOT_COMPARISON_TIED']+=1
                        elif same<flip:
                            audit['SPREAD_SIGN_SNAPSHOT_FAVORS_HOME_CONVENTION']+=1
                        else:
                            audit['SPREAD_SIGN_SNAPSHOT_FAVORS_REVERSED_CONVENTION']+=1
                continue
            r[label]=label_value
            r['core_features'][feature]=line
            r[mk+'_reference_source']='UNTIMED_ARCHIVE_HYPOTHESIS'
            source_summary[mk+'_UNTIMED_ARCHIVE']+=1
            by_season[(int(r['season']),mk)]+=1
            if mk=='spreads':
                # We deliberately do NOT use this opposite assumption to pick
                # the better-looking model after seeing results.
                opposite=hs-line-away
                if opposite*margin<0:
                    audit['SPREAD_SIGN_REVERSAL_CHANGES_LABEL']+=1
    counts={key:sum(r.get(key) in (0,1) for r in historical_rows)
            for key in ('label_spread','label_totals','label_spread_reference','label_totals_reference')}
    return {'status':'DUAL_LANE_RETROSPECTIVE_LABELS_BUILT',
        'labels':counts,'backfilled_by_season_market':{f'{yr}_{mk}':n for (yr,mk),n in sorted(by_season.items())},
        'by_source':dict(source_summary),'holds':dict(audit),
        'timestamp_requirement':'ORIGINAL_TIME_REQUIRED_ONLY_FOR_TIME_DEPENDENT_CLAIMS',
        'spread_orientation':'HOME_QUOTE_HYPOTHESIS_UNVERIFIED; VERIFIED_SNAPSHOT_OVERLAP_AUDITED; NO_OUTCOME_SELECTED_SIGN',
        'timed_training_labels_preserved':True,'untimed_reference_is_not_executable':True,
        'bet_authority':0}


def ml_american_odds_to_decimal(price, *, verified_format=None):
    """Fail closed on ambiguous odds encoding. No guessing based on magnitude."""
    x=_ml_number(price)
    if not math.isfinite(x):return None
    if verified_format=='american':
        if x>=100:return 1+x/100
        if x<=-100:return 1+100/abs(x)
    if verified_format=='decimal' and 1.0<x<=100:return x
    return None


def ml_priced_ev_audit(predictions, market_rows, *, price_format=None):
    """Research-only EV audit at an originally timestamped bookmaker quote.

    Even a computed EV is not an actionable bet without verified quote/capture,
    bookmaker, canonical identity, side and market-time parity.
    """
    matched=0;verified=0;rows=[];holds=Counter()
    by_game={(int(r['season']),str(r['game_id'])):r for r in market_rows}
    for key,p in predictions.items():
        quote=by_game.get(key)
        if not quote:continue
        matched+=1
        if not quote.get('original_quote_capture_certified'):
            holds['ORIGINAL_QUOTE_CAPTURE_UNCERTIFIED']+=1;continue
        decimal=ml_american_odds_to_decimal(quote.get('home_ml_quote'),verified_format=price_format)
        if decimal is None:
            holds['MISSING_VERIFIED_ODDS_FORMAT_OR_PRICE']+=1;continue
        if not math.isfinite(float(p)) or not 0<=float(p)<=1:continue
        verified+=1
        rows.append({'season':key[0],'game_id':key[1],'prob_home':float(p),
                     'decimal_odds':decimal,'expected_value_per_unit':round(float(p)*decimal-1,6)})
    return {'status':'RESEARCH_PRICED_EV_VERIFIED' if verified else 'HOLD_NO_CERTIFIED_ORIGINALLY_CAPTURED_PRICE',
            'prediction_market_matches':matched,'certified_price_matches':verified,
            'positive_ev_quotes':sum(r['expected_value_per_unit']>0 for r in rows),
            'sample':rows[:20], 'holds':dict(holds),'bet_authority':0}


def fit_v55_independent_brain_models(events, historical_rows, canonical_team_map, *, min_train=240, return_predictions=False):
    """Separate per-family/market research learner; CORE never gates admission.

    Signal and system credibility are season-prior only. Historical grades are
    computed from original-candidate side and the verified market-specific label,
    never used as features for that same/earlier season. Frozen retrospective
    source vintage is NOT certified, so all resulting models are research-only.
    """
    families=('SYSTEM_MINER','BIG_AL','PATHI','PREDICTION_TRACKER')
    labels={'h2h':'label_h2h','spreads':'label_spread','totals':'label_totals'}
    history={(int(r['season']),str(r['game_id'])):r for r in historical_rows}
    grouped=defaultdict(list); seen=set();holds=Counter()
    for e in events:
        fam=str(e.get('brain') or '').upper()
        mk=str(e.get('market') or '').lower()
        if fam not in families or mk not in labels:continue
        try:key=(int(e['season']),str(e['cfbd_game_id']))
        except (TypeError,ValueError,KeyError):continue
        target=str(e.get('target') or '').strip()
        side_map=canonical_team_map.get(key,{})
        if mk=='totals':
            if target not in ('OVER','UNDER'):
                holds['TOTAL_TARGET_NOT_VERIFIED']+=1;continue
            sign=1 if target=='OVER' else -1
        elif target in side_map:
            v=str(side_map[target].get('is_home_verified')).lower()
            if v not in ('1','0','true','false','yes','no'):
                holds['SIDE_ROLE_UNVERIFIED']+=1;continue
            sign=1 if v in ('1','true','yes') else -1
        else:
            holds['CANONICAL_SIDE_NOT_MATCHED']+=1;continue
        system=str(e.get('system_id') or fam)
        uniq=(key,fam,mk,target,system)
        if uniq in seen:continue
        seen.add(uniq)
        grouped[(fam,mk,key)].append((sign,system))
    audits={};models={};origin_oof={}
    for fam in families:
      for mk,label in labels.items():
        candidates=sorted((key,signals) for (f,m,key),signals in grouped.items() if f==fam and m==mk)
        prior=defaultdict(lambda:[0,0]);training=[];prior_year=None
        graded=0;missing=0
        for (yr,gid),signals in candidates:
            r=history.get((yr,gid)); actual=None if r is None else r.get(label)
            if actual not in (0,1):
                missing+=1;continue
            # Build predictive features BEFORE any results from this season are
            # added. Year-wide pending results become priors only next season.
            if yr!=prior_year:
                if prior_year is not None:
                    for k,(n,w) in season_pending.items():
                        prior[k][0]+=n;prior[k][1]+=w
                season_pending=defaultdict(lambda:[0,0]);prior_year=yr
            signed=sum(sign for sign,system in signals)
            evidence=[]
            for sign,system in signals:
                n,w=prior[system]
                evidence.append(sign*((w+1)/(n+2)-.5))
                # The evaluation label is used only to update a *future* year.
                won=int(actual==(1 if sign==1 else 0))
                season_pending[system][0]+=1
                season_pending[system][1]+=won
            # Capped counts prevent multiple correlated rules from generating
            # arbitrarily large pseudo-confidence.
            features={'ORIGIN_NET':float(max(-5,min(5,signed))),
                      'ORIGIN_SYSTEM_COUNT':float(min(12,len({sys for _,sys in signals}))),
                      'ORIGIN_SEASON_PRIOR':sum(evidence)/len(evidence) if evidence else 0.,
                      'ORIGIN_FAMILY_PRESENT':1.}
            training.append({'season':yr,'game_id':gid,'core_features':features,label:int(actual)})
            graded+=1
        key=f'ORIGIN_{fam}_{mk}'
        cols=['ORIGIN_NET','ORIGIN_SYSTEM_COUNT','ORIGIN_SEASON_PRIOR','ORIGIN_FAMILY_PRESENT']
        if training:
            preds,audit,model=_ml_train_with_chronological_fallback(training,cols,label,min_train=min_train)
            audit={k:v for k,v in audit.items() if k!='features'}
            if model is not None:
                origin_oof[(fam,mk)]={(int(r['season']),str(r['game_id'])):float(preds[i])
                    for i,r in enumerate(training) if math.isfinite(float(preds[i]))}
            if model is not None:
                models[key]={'model':model,'features':cols,
                             'source':'RETROSPECTIVE_FROZEN_FAMILY_SEASON_PRIOR_RESEARCH_ONLY',
                             'prediction_target':{'h2h':'HOME_WIN','spreads':'HOME_COVER','totals':'OVER'}[mk]}
        else:
            audit={'status':'HOLD_NO_MARKET_SPECIFIC_VERIFIED_LABELS',
                   'training_games':0,'oof_games':0}
        audits[key]={**audit,'candidate_games':len(candidates),
                     'labeled_candidate_games':graded,'unlabeled_candidate_games':missing,
                     'core_required':False,'original_signal_capture_certified':False,
                     'bet_authority':0}
    result={'status':'INDEPENDENT_FAMILY_ML_EVALUATED_RESEARCH_ONLY',
            'models_trained':sorted(models),'families':audits,'holds':dict(holds),
            'bet_authority':0}
    return (result,models,origin_oof) if return_predictions else (result,models)


def fit_v55_retrospective_reference_lane(historical_rows, events, team_map, *, min_train=240):
    """Chronologically train multiseason spread/total models on untimed REFERENCES.

    A game outcome and untimed market reference can define an ATS/OVER label
    without original quote capture. The distinction from an originally
    available, executable betting opportunity is permanent and machine-readable.
    Models here are NEVER forward-authority models.
    """
    import numpy as np
    report={'status':'HOLD_NO_RETROSPECTIVE_REFERENCE_LABELS',
            'reference_timing_policy':'TIMESTAMPS_NOT_REQUIRED_FOR_RETROSPECTIVE_REFERENCE_GRADES',
            'requires_verified_capture_for_forward_price_ev':True,
            'home_spread_sign_certified':False,
            'model_scope':'EXPLORATORY_RECONSTRUCTED_OUTCOMES_NOT_ORIGINAL_BETS',
            'bet_authority':0,'trained_models':[],'model_audits':{},
            'combined_brain_input_coverage':{},'combined_brain_ablation':{},
            'matched_game_model_comparison':{}}
    models={};oo={};features={};metrics={}
    core_fields=sorted({k for r in historical_rows for k in r.get('core_features',{})
                        if k.startswith('CFBD_DIFF_CFBD_') and k.endswith('_Prior')})
    if not core_fields:
        # Compatible with the original prior-only legacy training view.
        core_fields=sorted({k for r in historical_rows for k in r.get('core_features',{})
                            if k in ML_CORE_FIELDS})
    stat_fields=[k for k in core_fields if ('_Season_' in k or '_Recent3_' in k or '_Recent5_' in k)
                 and ('_Off_' in k or '_Def_' in k)]
    if len(stat_fields)<2:stat_fields=[f for f in ML_STAT_FIELDS if any(f in r.get('core_features',{}) for r in historical_rows)]
    if not core_fields or len(stat_fields)<2:
        report['status']='HOLD_NO_INDEPENDENT_CORE_STAT_PRIOR_FEATURES'
        return report,models
    # Shallow row copies are sufficient: labels change only in this research
    # view; original (verified-pregame) labels are never altered.
    research_rows=[]
    for r in historical_rows:
        research_rows.append({**r,
            'label_spread':r.get('label_spread_reference'),
            'label_totals':r.get('label_totals_reference')})
    # Original capture vintage is intentionally NOT used to gate retrospective
    # system reconstructions. Their prior-season reliability remains leakage-safe
    # for inference *conditional on the frozen system selection*.
    report['independent_candidate_reference_audit']=ml_independent_candidate_audit(
        events,research_rows,team_map)
    family_report,family_models,family_oof=fit_v55_independent_brain_models(
        events,research_rows,team_map,min_train=min_train,return_predictions=True)
    report['independent_brain_reference_ml']=family_report
    for key,spec in family_models.items():
        new=key+'_reference'
        models[new]={**spec,'source':'RETROSPECTIVE_REFERENCE_ONLY',
                     'bet_authority':0,'forward_eligible':False}
        report['trained_models'].append(new)
    counts=_ml_brain_counts(events)
    for market,label,linefeature in (
        ('spreads','label_spread','MARKET_SPREAD_LINE_REFERENCE'),
        ('totals','label_totals','MARKET_TOTAL_LINE_REFERENCE')):
        ref_count=sum(r.get(label) in (0,1) for r in research_rows)
        report['model_audits'][market]={'labeled_games':ref_count,
            'line_source':'TIMED_SNAPSHOT_OR_UNTIMED_ARCHIVE_RESEARCH',
            'line_sign_certified':market!='spreads',
            'original_price_capture_certified':False}
        if ref_count<min_train:
            report['model_audits'][market]['status']='HOLD_INSUFFICIENT_REFERENCE_GAMES'
            continue
        for fam,base in (('CORE',core_fields),('STAT',stat_fields)):
            cols=list(base)+[linefeature]
            pred,audit,fit=_ml_train_with_chronological_fallback(research_rows,cols,label,min_train=min_train)
            name=f'{fam}_{market}_reference'
            report['model_audits'][name]={k:v for k,v in audit.items() if k!='features'}
            if fit is None:continue
            oo[name]=pred
            models[name]={'model':fit,'features':cols,
                'source':'UNTIMED_REFERENCE_OR_CAPTURED_REFERENCE_RESEARCH_ONLY',
                'prediction_target':'HOME_COVER' if market=='spreads' else 'OVER',
                'bet_authority':0,'forward_eligible':False,
                'spread_sign_assumed':market=='spreads'}
            report['trained_models'].append(name)
        ck=f'CORE_{market}_reference';sk=f'STAT_{market}_reference'
        if ck not in oo or sk not in oo:
            report['model_audits'][f'COMBINED_{market}_reference']={'status':'HOLD_BASE_OOF_MISSING'}
            continue
        meta=[]
        for i,r in enumerate(research_rows):
            if r.get(label) not in (0,1):continue
            a=oo[ck][i];b=oo[sk][i]
            if not math.isfinite(float(a)) or not math.isfinite(float(b)):continue
            y=int(r['season']);gid=str(r['game_id']);sides=team_map.get((y,gid),{})
            if market=='totals':
                hc=counts.get((y,gid,'OVER',market),Counter())
                ac=counts.get((y,gid,'UNDER',market),Counter())
            else:
                home=[t for t,v in sides.items() if str(v.get('is_home_verified'))=='1']
                away=[t for t,v in sides.items() if str(v.get('is_home_verified'))=='0']
                if len(home)!=1 or len(away)!=1:continue
                hc=counts.get((y,gid,home[0],market),Counter())
                ac=counts.get((y,gid,away[0],market),Counter())
            x={'CORE_OOF':float(a),'STAT_OOF':float(b),
               # A STATIC line is context, not a synthetic Market Rich OOF or
               # sharp movement signal. Preserve its provenance in the report.
               'MARKET_REFERENCE_LINE':_ml_number(r.get('core_features',{}).get(linefeature))}
            for family in ('SYSTEM_MINER','BIG_AL','PATHI','PREDICTION_TRACKER'):
                x[family+'_NET']=float(min(3,hc.get(family,0))-min(3,ac.get(family,0)))
                x[family+'_ORIGIN_OOF']=family_oof.get((family,market),{}).get((y,gid),float('nan'))
            meta.append({'season':y,'game_id':gid,'core_features':x,label:int(r[label])})
        if not meta:continue
        fields=tuple(meta[0]['core_features'])
        report['combined_brain_input_coverage'][market]=_ml_family_coverage(meta)
        pred,audit,fit=_ml_fitting_series(meta,fields,label,min_train=min_train)
        name=f'COMBINED_{market}_reference'
        report['model_audits'][name]={**{k:v for k,v in audit.items() if k!='features'},
            'status':'EXPLORATORY_RETROSPECTIVE_META_OOF' if fit is not None else audit['status'],
            'original_expert_capture_certified':False,
            'reference_line_original_capture_certified':False}
        if fit is not None:
            models[name]={'model':fit,'features':list(fields),
                'source':'RETROSPECTIVE_UNTIMED_OR_TIMED_REFERENCE_STACK',
                'prediction_target':'HOME_COVER' if market=='spreads' else 'OVER',
                'bet_authority':0,'forward_eligible':False}
            report['trained_models'].append(name)
            report['combined_brain_ablation'][market]=_ml_ablation_report(
                meta,fields,label,pred,min_train=min_train)
            # An archived reference line is not Market Rich ML. Test its
            # incremental context explicitly without relabeling as a full
            # price-movement brain. Same OOF game sample only.
            from sklearn.metrics import brier_score_loss, log_loss
            reduced=[f for f in fields if f!='MARKET_REFERENCE_LINE']
            without,_,_=_ml_fitting_series(meta,reduced,label,min_train=min_train)
            common=np.isfinite(pred)&np.isfinite(without)
            if common.any():
                yt=np.asarray([r[label] for r in meta],dtype=int)
                report['reference_line_context_ablation_'+market]={
                    'status':'EXPLORATORY_SAME_GAME_STATIC_LINE_CONTEXT',
                    'same_games':int(common.sum()),
                    'with_line_brier':round(float(brier_score_loss(yt[common],pred[common])),6),
                    'without_line_brier':round(float(brier_score_loss(yt[common],without[common])),6),
                    'with_line_logloss':round(float(log_loss(yt[common],pred[common],labels=[0,1])),6),
                    'without_line_logloss':round(float(log_loss(yt[common],without[common],labels=[0,1])),6),
                    'not_a_market_rich_ml_model':True,'bet_authority':0}
            mapped={(int(r['season']),str(r['game_id'])):i for i,r in enumerate(research_rows)}
            pred_map={name0:{k:float(p[mapped[k]]) for k in mapped if math.isfinite(float(p[mapped[k]]))}
                for name0,p in (('CORE',oo[ck]),('STAT',oo[sk]))}
            pred_map['COMBINED']={(int(r['season']),str(r['game_id'])):float(pred[i])
                for i,r in enumerate(meta) if math.isfinite(float(pred[i]))}
            report['matched_game_model_comparison'][market]=_ml_matched_probability_metrics(
                research_rows,pred_map,label)
    report['status']='EXPLORATORY_RETROSPECTIVE_MODELS_TRAINED' if report['trained_models'] else 'HOLD_REFERENCE_MODEL_FOLDS'
    return report,models


def fit_v55_ml_research(historical_rows,canonical_events,canonical_team_map,*,
                        market_rows=None,min_train=240):
    """Three separate research ML learners and one combined stack, when feasible.

    Never authorizes bets. Stage2 frozen observations are retrospective; combined
    model's OOF numbers are exploratory until per-event pregame capture is proved.
    """
    import numpy as np
    report={'schema':ML_SCHEMA,'status':'ML_RESEARCH_HOLD','bet_authority':0,
            'pre_game_evidence_certified':False,'trained_models':[],
            'coverage':{'historical_game_rows':len(historical_rows),'frozen_events':len(canonical_events),
                        'market_feature_rows':len(market_rows or [])},
            'warnings':['FROZEN_STAGE2_EVENTS_NOT_CERTIFIED_ORIGINAL_PREGAME_CAPTURE',
                        'FEATURE_VINTAGE_REQUIRES_SOURCE_VALIDATION',
                        'NO_AUTOMATIC_BET_AUTHORITY']}
    models={};oof={};valid_fields=set()
    report['label_coverage']={k:sum(r.get(k) in (0,1) for r in historical_rows)
        for k in ('label_spread','label_h2h','label_totals')}
    for r in historical_rows:
        valid_fields.update(k for k,v in r.get('core_features',{}).items() if math.isfinite(_ml_number(v)))
    # CORE and STAT are distinct views of historical pregame inputs. On
    # the verified CFBD fallback CORE uses every available prior difference;
    # STAT uses season-form and recent-form offensive/defensive statistical
    # subsets, never outcomes or the same game's measured performance.
    cfbd=sorted(f for f in valid_fields if f.startswith('CFBD_DIFF_CFBD_') and f.endswith('_Prior'))
    stat_cfbd=[f for f in cfbd if any(x in f for x in
        ('_Season_', '_Recent3_', '_Recent5_')) and any(x in f for x in
        ('_Off_', '_Def_'))]
    brain_fields=(('CORE',tuple(cfbd) if cfbd else ML_CORE_FIELDS),
                  ('STAT',tuple(stat_cfbd) if stat_cfbd else ML_STAT_FIELDS))
    for brain,fields in brain_fields:
        base_cols=[f for f in fields if f in valid_fields]
        if brain=='STAT' and len(base_cols)<2:
            report[brain]={'status':'HOLD_STAT_INDEPENDENT_FEATURES_UNAVAILABLE','features':base_cols};continue
        if not base_cols:
            report[brain]={'status':'HOLD_NO_PREGAME_TRAINING_FEATURES'};continue
        report[brain+'_feature_selection']={'features':base_cols,'feature_count':len(base_cols),
            'source':'CFBD_PRIOR_DIFFERENCES' if cfbd else 'LEGACY_CORE_VIEW'}
        for market,label in (('spreads','label_spread'),('h2h','label_h2h'),('totals','label_totals')):
            reference={'spreads':'MARKET_SPREAD_LINE','totals':'MARKET_TOTAL_LINE'}.get(market)
            cols=base_cols+([reference] if reference and reference in valid_fields else [])
            prediction,audit,fitted=_ml_train_with_chronological_fallback(historical_rows,cols,label,min_train=min_train)
            report[brain+'_'+market]=audit
            if fitted is not None:
                key=brain+'_'+market
                models[key]={'model':fitted,'features':cols,'source':'STAGE1_V5_2_HISTORICAL',
                             'prediction_target':{'spreads':'HOME_COVER','h2h':'HOME_WIN','totals':'OVER'}[market]}
                oof[key]=prediction
                report['trained_models'].append(key)
    report['chronological_probability_calibration']={}
    for name,pred in oof.items():
        market=name.split('_',1)[-1]
        label={'h2h':'label_h2h','spreads':'label_spread','totals':'label_totals'}.get(market)
        if not label:continue
        ca,cp,cm=_ml_chronological_calibration(historical_rows,pred,label)
        report['chronological_probability_calibration'][name]=ca
        if cm is not None:
            models['CAL_'+name]={'model':cm,'features':['UNCALIBRATED_MODEL_PROBABILITY'],
                'input_transform':'LOGIT_CLIPPED_1E-5','source':'SHADOW_EARLIER_SEASON_OOF_CALIBRATION',
                'prediction_target':models[name]['prediction_target'],
                'bet_authority':0}
    # Historical Market Rich fits on canonical, verified pre-kick warehouse
    # snapshots. Forward/live moves are not a research-training source.
    market_predictions={};market_source='scores_with_features'
    report['market_rich_chronology_audit']={'status':'HOLD_NO_HISTORICAL_MARKET_ROWS'}
    if market_rows:
        hist_index={(int(r['season']),str(r['game_id'])):r for r in historical_rows}
        mrows=[]
        for source in market_rows:
            base=hist_index.get((int(source['season']),str(source['game_id'])))
            if not base:continue
            mrows.append({**source,'date':base.get('date'),**{k:base.get(k) for k in ('label_spread','label_h2h','label_totals')}})
        # Preserve missingness when a canonical historical game had no market
        # record. Fold predictions are keyed to game, never row index.
        report['market_historical_labeled_games']=len(mrows)
        report['market_rich_chronology_audit']=_ml_market_coverage(mrows)
        cols=[f for f in ML_HIST_MARKET_FIELDS if any(math.isfinite(_ml_number(r.get('core_features',{}).get(f))) for r in mrows)]
        if cols and mrows:
            for market,label in (('spreads','label_spread'),('h2h','label_h2h'),('totals','label_totals')):
                pred,audit,fitted=_ml_train_with_chronological_fallback(mrows,cols,label,min_train=min_train)
                report['MARKET_RICH_'+market]=audit
                if fitted is not None:
                    tag='MARKET_RICH_'+market
                    models[tag]={'model':fitted,'features':cols,
                        'source':'HISTORICAL_SCORES_WITH_FEATURES_STAGE1_V52',
                        'prediction_target':{'spreads':'HOME_COVER','h2h':'HOME_WIN','totals':'OVER'}[market]}
                    report['trained_models'].append(tag)
                    market_predictions[market]={(int(r['season']),str(r['game_id'])):float(pred[i])
                         for i,r in enumerate(mrows) if math.isfinite(float(pred[i]))}
            report['MARKET_RICH']={'status':'HISTORICAL_MARKET_ML_EVALUATED',
                                   'labeled_games':len(mrows),'features':cols}
        else:
            report['MARKET_RICH']={'status':'HOLD_HISTORICAL_MARKET_FEATURES_OR_LABELS_MISSING',
                                   'matched_games':len(mrows)}
    else:
        report['MARKET_RICH']={'status':'HOLD_HISTORICAL_MARKET_SNAPSHOT_SOURCE_MISSING'}
    report['independent_brain_origination']=ml_independent_candidate_audit(
        canonical_events,historical_rows,canonical_team_map)
    origin_audit,origin_models,origin_predictions=fit_v55_independent_brain_models(
        canonical_events,historical_rows,canonical_team_map,min_train=min_train,
        return_predictions=True)
    report['independent_brain_ml']=origin_audit
    models.update(origin_models)
    report['trained_models'].extend(sorted(origin_models))
    # Meta learners: market-specific, using only same-year OOF base predictions.
    # Historical frozen signals are research-only until original prekick capture.
    counts=_ml_brain_counts(canonical_events)
    report['combined_brain_input_coverage']={}
    report['matched_game_model_comparison']={}
    report['combined_brain_ablation']={}
    for market,label in (('spreads','label_spread'),('h2h','label_h2h'),('totals','label_totals')):
        core_key='CORE_'+market;stat_key='STAT_'+market;outkey='COMBINED_'+market
        if core_key not in oof or stat_key not in oof:
            report[outkey]={'status':'HOLD_MISSING_CORE_OR_STAT_OOF'};continue
        meta_rows=[]
        for i,r in enumerate(historical_rows):
            if r.get(label) not in (0,1):continue
            cp=oof[core_key][i];sp=oof[stat_key][i]
            if not math.isfinite(cp) or not math.isfinite(sp):continue
            y=int(r['season']);gid=str(r['game_id'])
            sides=canonical_team_map.get((y,gid),{})
            if market=='totals':
                # Over and Under are not independent family votes. Count only
                # recorded OVER minus UNDER and retain zero when no signal.
                hc=counts.get((y,gid,'OVER',market),Counter())
                ac=counts.get((y,gid,'UNDER',market),Counter())
            else:
                home=[name for name,side in sides.items() if str(side.get('is_home_verified'))=='1']
                away=[name for name in sides if name not in home]
                if len(home)!=1 or len(away)!=1:continue
                hc=counts.get((y,gid,home[0],market),Counter())
                ac=counts.get((y,gid,away[0],market),Counter())
            extras={f'{fam}_NET':float(min(3,hc.get(fam,0))-min(3,ac.get(fam,0)))
                   for fam in ('SYSTEM_MINER','BIG_AL','PATHI','PREDICTION_TRACKER')}
            extras['CORE_OOF']=float(cp);extras['STAT_OOF']=float(sp)
            extras['MARKET_RICH_OOF']=market_predictions.get(market,{}).get((y,gid),float('nan'))
            for fam in ('SYSTEM_MINER','BIG_AL','PATHI','PREDICTION_TRACKER'):
                extras[fam+'_ORIGIN_OOF']=origin_predictions.get((fam,market),{}).get((y,gid),float('nan'))
            meta_rows.append({'season':y,'game_id':gid,'date':r.get('date'),
                              'core_features':extras,label:r[label]})
        fields=('CORE_OOF','STAT_OOF','MARKET_RICH_OOF',
                'SYSTEM_MINER_NET','BIG_AL_NET','PATHI_NET','PREDICTION_TRACKER_NET',
                'SYSTEM_MINER_ORIGIN_OOF','BIG_AL_ORIGIN_OOF','PATHI_ORIGIN_OOF',
                'PREDICTION_TRACKER_ORIGIN_OOF')
        report['combined_brain_input_coverage'][market]=_ml_family_coverage(meta_rows)
        meta_pred,meta_audit,model=_ml_fitting_series(meta_rows,fields,label,min_train=min_train)
        # A one-season primary quote panel must never be described as
        # season-out-of-sample. Produce a separate, earlier-week-only research
        # diagnostic with a smaller training minimum where the sample permits.
        # This is NOT permission to publish betting authority or to treat
        # retrospective expert fires as pregame observations.
        if model is None and len({int(r['season']) for r in meta_rows})==1:
            weekly_pred,weekly_audit,weekly_model=_ml_fitting_within_season(
                meta_rows,fields,label,min_train=max(40,min(min_train,len(meta_rows)//2)),
                min_validation=8)
            weekly_audit['source_event_capture_verified']=False
            weekly_audit['bet_authority']=0
            weekly_audit['chronology_type']='EARLIER_ISO_WEEK_ONLY'
            report[outkey+'_weekly_research']=weekly_audit
            # Keep the weekly learner as a separate shadow diagnostic only;
            # never substitute it for validated season holdout ML.
        meta_audit.update({'status':('EXPLORATORY_RETROSPECTIVE_META_OOF' if model is not None else
                                  'HOLD_META_INSUFFICIENT_CHRONOLOGY'),
                          'market_rich_historical_oof_games':len(market_predictions.get(market,{})),
                          'source_event_capture_verified':False})
        report[outkey]=meta_audit
        if model is not None:
            report['combined_brain_ablation'][market]=_ml_ablation_report(
                meta_rows,fields,label,meta_pred,min_train=min_train)
        else:
            report['combined_brain_ablation'][market]={'status':'HOLD_META_MODEL_UNAVAILABLE'}
        # Retain only the same out-of-fold game keys for a fair paired metric.
        base_rows={(int(r['season']),str(r['game_id'])):i for i,r in enumerate(historical_rows)}
        predictions={}
        for brain in ('CORE','STAT'):
            x=oof.get(brain+'_'+market)
            if x is not None:
                predictions[brain]={(y,g):float(x[i]) for (y,g),i in base_rows.items()
                                    if math.isfinite(float(x[i]))}
        predictions['COMBINED']={(int(r['season']),str(r['game_id'])):float(meta_pred[i])
                                 for i,r in enumerate(meta_rows) if math.isfinite(float(meta_pred[i]))}
        if market=='h2h':
            report['priced_ev_research_audit']=ml_priced_ev_audit(
                predictions.get('COMBINED',{}),market_rows or [])
        report['matched_game_model_comparison'][market]=_ml_matched_probability_metrics(
            historical_rows,predictions,label) if len(predictions)==3 else {'status':'HOLD_BASE_OOF_MISSING'}
        if model is not None:
            models[outkey]={'model':model,'features':list(fields),
                'source':'RETROSPECTIVE_STAGE2_RESEARCH_ONLY',
                'prediction_target':{'spreads':'HOME_COVER','h2h':'HOME_WIN','totals':'OVER'}[market]}
            report['trained_models'].append(outkey)
    report['status']='ML_RESEARCH_TRAINED_UNCERTIFIED' if models else 'HOLD_ML_TRAINING_DATA_OR_FEATURES'
    report['model_features']={k:v['features'] for k,v in models.items()}
    return report,models

def publish_v55_ml_artifacts(report,models,*,publish_uri,storage_client=None):
    """Version ML package atomically by hash; publish pointer last.

    This manifest is NOT compatible with old ROI-certificate authority.
    """
    import joblib,tempfile
    from urllib.parse import urlsplit
    if not publish_uri.startswith('gs://') or not publish_uri.endswith('.json'):
        raise ValueError('INVALID_ML_MANIFEST_URI')
    if storage_client is None:
        from google.cloud import storage
        storage_client=storage.Client()
    loc=urlsplit(publish_uri);bucket=storage_client.bucket(loc.netloc)
    root=loc.path.lstrip('/').rsplit('/',1)[0]
    names={}
    with tempfile.TemporaryDirectory(prefix='v55_ml_') as d:
        for name,model_spec in sorted(models.items()):
            path=Path(d)/(name+'.joblib')
            joblib.dump(model_spec,path)
            h=hashlib.sha256(path.read_bytes()).hexdigest()
            key=f'{root}/models/{name}-{h}.joblib'
            bucket.blob(key).upload_from_filename(str(path),content_type='application/octet-stream')
            names[name]={'uri':'gs://'+loc.netloc+'/'+key,'sha256':h,
                         'features':model_spec['features'],
                         'forward_eligible':bool(model_spec.get('forward_eligible',False)),
                         'research_reference_only':name.endswith('_reference')}
            if model_spec.get('recipe_sha256'):
                if _v55_r11_recipe_digest(model_spec['recipe'])!=model_spec['recipe_sha256']:raise ValueError('R11_RECIPE_DIGEST_MISMATCH')
                names[name]['recipe_sha256']=model_spec['recipe_sha256']
    manifest=dict(report,artifacts=names,
                  trained_utc=datetime.now(timezone.utc).isoformat(),
                  registry_policy='ML_SHADOW_ONLY_NO_BET_AUTHORITY')
    payload=json.dumps(manifest,sort_keys=True,default=str,allow_nan=False).encode()
    digest=hashlib.sha256(payload).hexdigest()
    immutable=bucket.blob(f'{root}/manifests/{digest}.json')
    from google.api_core.exceptions import NotFound, PreconditionFailed
    try:
        immutable.upload_from_string(payload,content_type='application/json',if_generation_match=0)
    except PreconditionFailed:
        if immutable.download_as_bytes()!=payload:raise ValueError('ML_IMMUTABLE_MANIFEST_COLLISION')
    # All artifacts are published before the pointer. Never regress the active
    # generation if two research jobs finish or publish concurrently.
    pointer=bucket.blob(loc.path.lstrip('/'))
    for attempt in range(5):
        try:
            pointer.reload();generation=int(pointer.generation)
            existing=json.loads(pointer.download_as_bytes(if_generation_match=generation))
        except NotFound:
            generation=0;existing=None
        except PreconditionFailed:
            continue
        if existing is not None:
            old=datetime.fromisoformat(existing['trained_utc'].replace('Z','+00:00'))
            new=datetime.fromisoformat(manifest['trained_utc'].replace('Z','+00:00'))
            if old>=new:
                return {'status':'ML_NEWER_OR_EQUAL_MANIFEST_ALREADY_ACTIVE','manifest_uri':publish_uri,'bet_authority':0}
        # A partial research run must not replace a complete active package.
        if loc.path.endswith('/current_manifest.json'):
            required={'FULL_CORE_margin','FULL_CORE_total','FULL_STAT_margin','FULL_STAT_total','FULL_COMBINED_margin','FULL_COMBINED_total','FULL_STACKED_margin'}
            if not required.issubset(names):raise ValueError('ML_ACTIVE_PACKAGE_INCOMPLETE')
            if existing is not None and not set(existing.get('artifacts',{})).issubset(names):raise ValueError('ML_ACTIVE_PACKAGE_ARTIFACT_COVERAGE_REGRESSION')
            prior=((existing or {}).get('full_history_score_research') or {}).get('seven_brain_game_audit') or {}
            export=(manifest.get('full_history_score_research') or {}).get('seven_brain_game_audit') or {}
            if prior.get('schema')=='V55_SEVEN_BRAIN_GAME_INPUT_AUDIT_R11' and export.get('schema')!='V55_SEVEN_BRAIN_GAME_INPUT_AUDIT_R11':raise ValueError('ML_ACTIVE_RECIPE_EXPORT_REGRESSION')
            if export.get('schema')=='V55_SEVEN_BRAIN_GAME_INPUT_AUDIT_R11':
                receipt=export.get('transport_verification') or {}
                if not receipt.get('verified') or len(str(receipt.get('sha256','')))!=64:raise ValueError('ML_ACTIVE_RECIPE_EXPORT_NOT_VERIFIED')
                if any(len(str(names[n].get('recipe_sha256','')))!=64 for n in required if n.startswith(('FULL_CORE_','FULL_STAT_'))):raise ValueError('ML_ACTIVE_RECIPE_IDENTITY_MISSING')
        try:
            pointer.upload_from_string(payload,content_type='application/json',if_generation_match=generation)
            break
        except PreconditionFailed:
            continue
    else:raise RuntimeError('ML_MANIFEST_CONCURRENT_PUBLICATION_RETRY_EXHAUSTED')
    return {'status':report['status'],'manifest_uri':publish_uri,'models':sorted(names),
            'bet_authority':0}

def _v55_verified_audit_upload(blob, payload, *, content_type, content_encoding=None):
    """Retry transient GCS upload errors and verify persisted bytes before publication.

    This is strictly a transport repair; it does not change model/evidence values.
    """
    import hashlib, time
    from google.api_core.exceptions import (TooManyRequests, ServiceUnavailable,
                                            InternalServerError, DeadlineExceeded)
    expected=hashlib.sha256(payload).hexdigest()
    last=None
    for attempt in range(4):
        try:
            blob.content_encoding=content_encoding
            blob.upload_from_string(payload,content_type=content_type,timeout=120)
            actual=blob.download_as_bytes(timeout=120)
            if hashlib.sha256(actual).hexdigest()!=expected:
                raise RuntimeError('V55_AUDIT_REMOTE_SHA256_MISMATCH')
            return {'sha256':expected,'bytes':len(payload),'verified':True,'attempts':attempt+1}
        except (ConnectionError, TimeoutError, ConnectionResetError,
                TooManyRequests, ServiceUnavailable, InternalServerError,
                DeadlineExceeded) as exc:
            last=exc
            if attempt==3:break
            time.sleep(min(2**attempt,8))
    raise RuntimeError('V55_AUDIT_GCS_UPLOAD_RETRIES_EXHAUSTED') from last


def run_v55_ml_training(*,client=None,storage_client=None,project='sharplogger',
                        dataset='sharp_data',bucket='sharp-models',
                        manifest_uri=None,canonical_uri=None,events_uri=None,market_feed_uri=None,
                        current_run_expert_uri=None):
    """Heavy Research entry point; reuse ONLY existing Stage1/Stage2 artifacts."""
    # A single initialized BigQuery client must be passed to BOTH historical
    # loaders. Previously the Market Rich loader received None on Cloud Run,
    # deterministically causing a HOLD regardless of warehouse contents.
    if client is None:
        from google.cloud import bigquery
        client=bigquery.Client(project=project)
    prefix=(canonical_uri or ('gs://'+bucket+'/research/ncaaf/v55/canonical_stage1/v5_2/')).rstrip('/')+'/'
    try:
        raw={name:_obj_bytes(prefix+name,storage_client) for name in
             ('historical_cfbd_game_manifest_v5.csv','historical_cfbd_game_sides_v5.csv',
              'stage1_canonical_ledger_v5_audit.json')}
        audit,games,native,team_map,names=_checked_canonical(
             raw['historical_cfbd_game_manifest_v5.csv'],
             raw['historical_cfbd_game_sides_v5.csv'],raw['stage1_canonical_ledger_v5_audit.json'])
    except Exception as exc:
        return {'status':'HOLD_ML_CANONICAL_SOURCE','error':type(exc).__name__+':'+str(exc),
                'bet_authority':0}
    rows,source=ml_historical_training_rows(client=client,project=project,dataset=dataset,
             canonical_manifest=raw['historical_cfbd_game_manifest_v5.csv'],
             canonical_sides=raw['historical_cfbd_game_sides_v5.csv'],
             canonical_audit=raw['stage1_canonical_ledger_v5_audit.json'])
    event_uri=events_uri or ('gs://'+bucket+'/research/ncaaf/v55/two_engine_roi/frozen_brain_canonical_events_latest.jsonl')
    try:
        event_bytes=_obj_bytes(event_uri,storage_client)
        events=[json.loads(line) for line in event_bytes.decode().splitlines() if line.strip()]
        # Strictly inspect membership; no new matching algorithm.
        if any((int(x['season']),str(x['cfbd_game_id'])) not in games for x in events):
            raise ValueError('FROZEN_EVENT_HAS_UNKNOWN_STAGE1_GAME')
        event_status={'status':'EVENTS_LOADED','rows':len(events),'uri':event_uri}
    except Exception as exc:
        events=[];event_status={'status':'HOLD_EVENTS_UNAVAILABLE',
                               'error':type(exc).__name__+':'+str(exc)}
    # Context from the very same fresh CFBD replay, not a 2022-heavy cache.
    # Strictly research-only: Pathi key/role context and Big Al enhancers do
    # not generate independently validated bets or family votes.
    context_by_game={};context_audit={'status':'NOT_REQUESTED'}
    if current_run_expert_uri is not None:
        try:
            context_cache=json.loads(_obj_bytes(current_run_expert_uri,storage_client))
            context_by_game,context_audit=v55_cfbd_expert_context_features(context_cache,team_map,games)
        except Exception as exc:
            raise RuntimeError('V55_CURRENT_RUN_CONTEXT_ATTACH_FAILED') from exc
    # Historical ML MUST read scores_with_features. The 2026 moves feed is
    # retained by Market Rich coverage for forward scoring, never ML fitting.
    market_data,market_audit=ml_historical_market_rows(client=client,
          canonical_manifest=raw['historical_cfbd_game_manifest_v5.csv'],
          canonical_sides=raw['historical_cfbd_game_sides_v5.csv'],
          canonical_audit=raw['stage1_canonical_ledger_v5_audit.json'],
          project=project,dataset=dataset)
    reference_audit=_ml_attach_verified_market_labels(rows,market_data)
    archived_references, archived_reference_source_audit=ml_archived_reference_line_rows(
        client=client,canonical_manifest=raw['historical_cfbd_game_manifest_v5.csv'],
        canonical_sides=raw['historical_cfbd_game_sides_v5.csv'],
        canonical_audit=raw['stage1_canonical_ledger_v5_audit.json'],
        project=project,dataset=dataset)
    reference_label_audit=ml_attach_research_reference_labels(rows,archived_references)
    report,models=fit_v55_ml_research(rows,events,team_map,market_rows=market_data)
    retrospective_report,retrospective_models=fit_v55_retrospective_reference_lane(
        rows,events,team_map)
    # Full CFBD 2013-2025 margin/total targets are score-derived, not
    # restricted to the 2025 market snapshot / historical odds population.
    # V5.2 game IDs and prior-feature construction are the sole training input.
    game_audit_rows=[];brain_audit_rows=[]
    full_report, full_models = fit_full_history(
        rows, events, team_map, market_rows=market_data,context_by_game=context_by_game,
        archived_reference_rows=archived_references, audit_rows=game_audit_rows,
        brain_audit_rows=brain_audit_rows)
    full_report['cfbd_expert_context_source_audit']=context_audit
    # Enrich the ledger with verified canonical home/away names and scores.
    for _row in game_audit_rows:
        _sides=team_map.get((_row['season'],_row['canonical_game_id']),{})
        if not isinstance(_sides,dict):continue
        for _name,_side in _sides.items():
            if not isinstance(_side,dict):continue
            _flag=str(_side.get('is_home_verified','')).strip().lower()
            if _flag in ('1','true','yes'):
                _row['home_team']=_name;_row['home_final_score']=_side.get('team_score')
            elif _flag in ('0','false','no'):
                _row['away_team']=_name;_row['away_final_score']=_side.get('team_score')
    # Publish a *game-level*, outcome-blind-selection audit before the manifest.
    # Untimed archive sensitivity scenarios are NOT bet certifications.
    game_audit_uri='gs://'+bucket+'/research/ncaaf/v55/ml/combined_edge_game_audit_latest.csv.gz'
    try:
        import csv,gzip,io
        from google.cloud import storage as _storage
        _client=storage_client or _storage.Client()
        _fields=['season','canonical_game_id','home_team','away_team',
          'home_final_score','away_final_score','final_home_margin',
          'predicted_home_margin_oof','market_source','orientation',
          'raw_source_spread','home_spread_as_interpreted','sigma_prior_seasons',
          'home_cover_probability','selected_side','selected_side_probability',
          'selected_side_ats_result','home_ats_result','research_bet_at_57_5pct',
          'reference_books','home_american_odds','away_american_odds',
          'spread_odds_format_verified','original_capture_verified',
          'retrospective_only','audit_hold']
        _buf=io.StringIO();_csv=csv.DictWriter(_buf,fieldnames=_fields,extrasaction='ignore');_csv.writeheader()
        for _row in game_audit_rows:_csv.writerow({k:('' if _row.get(k) is None else _row.get(k)) for k in _fields})
        _payload=gzip.compress(_buf.getvalue().encode('utf-8'),mtime=0)
        _blob_key='research/ncaaf/v55/ml/r11_evidence/'+hashlib.sha256(_payload).hexdigest()+'.csv.gz'
        game_audit_uri='gs://'+bucket+'/'+_blob_key
        _blob=_client.bucket(bucket).blob(_blob_key)
        _upload=_v55_verified_audit_upload(_blob,_payload,content_type='application/gzip')
        if os.getenv('NCAAF_V55_R11_ISOLATED_RECIPE_REFRESH','0')!='1':
            _v55_verified_audit_upload(_client.bucket(bucket).blob('research/ncaaf/v55/ml/combined_edge_game_audit_latest.csv.gz'),_payload,content_type='application/gzip')
        full_report['game_level_audit']={'status':'PUBLISHED','uri':game_audit_uri,
          'transport_verification':_upload,
          'rows':len(game_audit_rows),'schema':'V55_COMBINED_EDGE_GAME_AUDIT_V1',
          'contains_both_archive_orientation_hypotheses':True,
          'no_certified_bets_from_retrospective_archive':True}
    except Exception as _exc:
        full_report['game_level_audit']={'status':'EXPORT_FAILED',
          'error':type(_exc).__name__+':'+str(_exc),'uri':game_audit_uri}
        print('[NCAAF-V55-GAME-LEVEL-AUDIT-EXPORT-FAILED] '+
              json.dumps(full_report['game_level_audit'],sort_keys=True),flush=True)
        raise RuntimeError('NCAAF_V55_GAME_LEVEL_AUDIT_EXPORT_FAILED') from _exc
    # Export one row per game showing exactly which of the seven brains had
    # an observed input. Preserve missing source coverage instead of claiming
    # that no recorded fire is a verified no-fire. This is RESEARCH ONLY.
    brain_uri='gs://'+bucket+'/research/ncaaf/v55/ml/seven_brain_game_input_audit_latest.csv.gz'
    try:
        import csv,gzip,io
        from google.cloud import storage as _storage
        _client=storage_client or _storage.Client()
        _brain_fields=['season','canonical_game_id','home_team','away_team',
            'final_home_margin','core_margin_oof','stat_margin_oof','full_combined_margin_oof','stacked_margin_oof',
            'core_total_oof','stat_total_oof','full_combined_total_oof',
            'core_prior_numeric_fields','stat_prior_numeric_fields',
            'market_rich_historical_present','market_rich_numeric_fields',
            'retrospective_expert_capture_certified','market_rich_forward_feed_used_for_training',
            'expert_source_no_fire_certified',
            'PATHI_context_home_count','PATHI_context_away_count',
            'BIGAL_context_home_count','BIGAL_context_away_count']
        for _brain in ('CORE','STAT','COMBINED'):
            for _target in ('margin','total'):
                _brain_fields.extend([f'FULL_{_brain}_{_target}_recipe_sha256',f'FULL_{_brain}_{_target}_train_end_season'])
        for _family in _V55_FH_FAMILIES:
            _brain_fields.extend([f'{_family}_{_key}' for _key in (
                'home_fires','away_fires','net','log_fire_imbalance',
                'log_fire_volume','capped_net_hid_raw_imbalance','state')])
        _buf=io.StringIO();_writer=csv.DictWriter(_buf,fieldnames=_brain_fields,extrasaction='ignore')
        _writer.writeheader()
        for _row in brain_audit_rows:
            _ctx=context_by_game.get((_row['season'],_row['canonical_game_id']),{})
            for _family in ('PATHI','BIGAL'):
                for _side in ('HOME','AWAY'):
                    _row[f'{_family}_context_{_side.lower()}_count']=int(
                        _ctx.get(f'EVIDENCE_CONTEXT_{_family}_{_side}_COUNT',0))
            _sides=team_map.get((_row['season'],_row['canonical_game_id']),{})
            if isinstance(_sides,dict):
                for _name,_side in _sides.items():
                    if not isinstance(_side,dict):continue
                    _flag=str(_side.get('is_home_verified','')).lower()
                    if _flag in ('1','true','yes'):_row['home_team']=_name
                    elif _flag in ('0','false','no'):_row['away_team']=_name
            _writer.writerow({k:('' if _row.get(k) is None else _row.get(k)) for k in _brain_fields})
        _payload=gzip.compress(_buf.getvalue().encode('utf-8'),mtime=0)
        _key='research/ncaaf/v55/ml/r11_evidence/'+hashlib.sha256(_payload).hexdigest()+'.csv.gz'
        _blob=_client.bucket(bucket).blob(_key)
        _upload=_v55_verified_audit_upload(_blob,_payload,content_type='application/gzip')
        brain_uri='gs://'+bucket+'/'+_key
        if os.getenv('NCAAF_V55_R11_ISOLATED_RECIPE_REFRESH','0')!='1':
            _v55_verified_audit_upload(_client.bucket(bucket).blob('research/ncaaf/v55/ml/seven_brain_game_input_audit_latest.csv.gz'),_payload,content_type='application/gzip')
        full_report['seven_brain_game_audit']={'status':'PUBLISHED','uri':brain_uri,
          'transport_verification':_upload,
            'rows':len(brain_audit_rows),'schema':'V55_SEVEN_BRAIN_GAME_INPUT_AUDIT_R11',
            'core_stat_oof_stacked_into_full_stacked_margin':True,
            'legacy_full_combined_is_direct_overlapping_prior_features':True,
            'no_source_fire_certification':True,'bet_authority':0}
        print('[NCAAF-V55-SEVEN-BRAIN-GAME-AUDIT] '+
            json.dumps(full_report['seven_brain_game_audit'],sort_keys=True),flush=True)
    except Exception as _exc:
        full_report['seven_brain_game_audit']={'status':'EXPORT_FAILED','uri':brain_uri,
            'error':type(_exc).__name__+':'+str(_exc)}
        print('[NCAAF-V55-SEVEN-BRAIN-GAME-AUDIT-EXPORT-FAILED] '+
            json.dumps(full_report['seven_brain_game_audit'],sort_keys=True),flush=True)
        raise RuntimeError('NCAAF_V55_SEVEN_BRAIN_GAME_AUDIT_EXPORT_FAILED') from _exc
    models.update(full_models)
    report['full_history_score_research'] = full_report
    report['full_history_coverage_funnel'] = {
        'verified_v5_2_canonical_games':len(games),
        'cfbd_prior_training_games':len(rows),
        'score_target_eligible_games':full_report.get('coverage',{}).get('canonical_cfbd_training_games'),
        'primary_spread_label_games':sum(r.get('label_spread') in (0,1) for r in rows),
        'primary_totals_label_games':sum(r.get('label_totals') in (0,1) for r in rows),
        'historical_spread_reference_games':sum(r.get('label_spread_reference') in (0,1) for r in rows),
        'historical_totals_reference_games':sum(r.get('label_totals_reference') in (0,1) for r in rows),
        'market_snapshot_games':len(market_data),
        'frozen_evidence_rows':len(events),
        'cfbd_source_holds':source.get('holds',{}) if isinstance(source,dict) else {},
        'reference_only_is_not_bet_price_certification':True,
        'bet_authority':0}
    report['full_history_source_revision'] = {
        'research_py_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'inlined_full_history_engine':'ncaaf_v55_research.py',
        'source_module_count':2}

    report['full_history_live_handoff'] = {
        'status':'SHADOW_UNTIL_ORIGINAL_LIVE_FEATURE_PARITY',
        'feature_contract':'EXACT_CFBD_PRIOR_DIFFERENCE_COLUMNS_AND_CANONICAL_ID',
        'seven_brains':'CORE_STAT_SYSTEM_MINER_PATHI_BIG_AL_PT_PLUS_LIVE_MARKET_RICH',
        'independent_oof_stack':'FULL_STACKED_margin',
        'original_capture_needed_for_live_bet_not_untimed_archive_research':True,
        'historical_market_quote_required_for_score_training':False,
        'market_price_required_for_live_value':True,
        'authority':0}
    report['trained_models'].extend(sorted(full_models))
    report.setdefault('model_features',{}).update({name:spec['features'] for name,spec in full_models.items()})
    # Reference model artifacts have a distinct name and forward_eligible=False.
    # No older untimed quote can change the certified-input label columns.
    models.update(retrospective_models)
    report['reference_research_schema']='RETROSPECTIVE_REFERENCE_V1_CONTEXTUAL_TIME_POLICY'
    report['retrospective_reference_research']=retrospective_report
    report['trained_models'].extend(retrospective_report.get('trained_models',[]))
    report.setdefault('model_features',{}).update({name:spec['features']
        for name,spec in retrospective_models.items()})
    report['contextual_timestamp_policy']={
        'retrospective_scores_reference':'ORIGINAL_CAPTURE_TIME_NOT_REQUIRED',
        'observed_market_movement':'PREKICK_ORDERED_TIMESTAMPS_REQUIRED',
        'historical_executable_betting_roi':'ORIGINAL_PRICE_AND_SIGNAL_AVAILABILITY_REQUIRED',
        'current_forward_bets':'CURRENT_VERIFIED_PREKICK_PRICES_REQUIRED',
        'missing_historical_time':'NOT_A_GENERAL_RESEARCH_VETO',
        'untimed_reference_models_forward_eligible':False}
    if report['status']=='HOLD_ML_TRAINING_DATA_OR_FEATURES' and retrospective_models:
        report['status']='EXPLORATORY_REFERENCE_MODELS_TRAINED_UNCERTIFIED' 
    report['archived_reference_line_source_audit']=archived_reference_source_audit
    report['retrospective_reference_label_audit']=reference_label_audit
    report['market_line_label_audit']=reference_audit
    report['archived_multiseason_quote_audit']=ml_archived_quote_vintage_audit(
        client=client,project=project,dataset=dataset)
    report['market_rich_historical_source_audit']=market_audit
    report['market_rich_data_roles']={
        'historical_training':{'table':f'{project}.{dataset}.scores_with_features',
                               'season_max':2025,
                               'coverage_audit':market_audit,
                               'allows_2026':False},
        'forward_live':{'table':f'{project}.{dataset}.moves_with_features_merged',
                        'excluded_from_historical_training':True,
                        'feed_uri':market_feed_uri or ('gs://'+bucket+'/research/ncaaf/v55/market_rich/pregame_events_latest.jsonl.gz')}}
    report['historical_source_audit']=source
    # Separately explain CFBD matrix availability, verified pre-kick labels,
    # and untimed retrospective references. Reporting a small primary lane
    # as missing CFBD would obscure the actual line-source limitation.
    by_season=defaultdict(Counter)
    for r in rows:
        season=str(r['season'])
        by_season[season]['cfbd_prior_games']+=1
        for market in ('spread','totals'):
            if r.get('label_'+market) in (0,1):
                by_season[season][market+'_timed_label_games']+=1
            if r.get('label_'+market+'_reference') in (0,1):
                by_season[season][market+'_reference_label_games']+=1
    report['training_coverage_waterfall_v2']={
        'status':'AUDITED_SEPARATE_PRIMARY_AND_RETROSPECTIVE_LABEL_LANES',
        'by_season':{y:dict(c) for y,c in sorted(by_season.items())},
        'cfbd_prior_games':len(rows),
        'verified_prekick_spread_labels':sum(r.get('label_spread') in (0,1) for r in rows),
        'verified_prekick_totals_labels':sum(r.get('label_totals') in (0,1) for r in rows),
        'retrospective_spread_reference_labels':sum(r.get('label_spread_reference') in (0,1) for r in rows),
        'retrospective_totals_reference_labels':sum(r.get('label_totals_reference') in (0,1) for r in rows),
        'spread_reference_sign_verified':False,
        'retrospective_reference_forward_eligible':False,
        'unavailable_optional_brains_do_not_veto_canonical_games':True,
        'source_identity_recovery':source.get('identity_recovery_policy'),
        'research_models_available':sorted(retrospective_models),
        'bet_authority':0}
    report['canonical_stage1_games']=len(games)
    report['canonical_event_audit']=event_status
    report['market_rich_training_source']=f'{project}.{dataset}.scores_with_features'
    report['market_rich_forward_source']=f'{project}.{dataset}.moves_with_features_merged'
    report['forward_market_feed_uri']=market_feed_uri or ('gs://'+bucket+'/research/ncaaf/v55/market_rich/pregame_events_latest.jsonl.gz')
    report['market_rich_trained']=any(k.startswith('MARKET_RICH_') for k in models)
    try:
        _manifest_default='gs://'+bucket+'/research/ncaaf/v55/ml/'+('r11_recipe_manifest.json' if os.getenv('NCAAF_V55_R11_ISOLATED_RECIPE_REFRESH','0')=='1' else 'current_manifest.json')
        published=publish_v55_ml_artifacts(report,models,publish_uri=(manifest_uri or _manifest_default),
             storage_client=storage_client)
        return dict(report,publication=published)
    except Exception as exc:
        report['publication']={'status':'HOLD_ML_ARTIFACT_PUBLICATION_FAILED',
                               'error':type(exc).__name__+':'+str(exc)}
        return report


def integration_acceptance_report(canonical, warehouse, provider, market_rich=None, expert_refresh=None):
    """Validate directional brains and Market Rich feature coverage separately."""
    bybrain=canonical.get('by_brain') or {}
    directional=sorted(BRAINS-{'MARKET_RICH'})
    missing=[f for f in directional if not bybrain.get(f)]
    # A brain that was freshly evaluated across canonical games may legitimately
    # have zero directional fires; this is not the same as a missing source.
    # Context-only evidence is not retroactively counted as an independent vote.
    refresh_ready=set()
    for year,rules in ((expert_refresh or {}).get('rule_coverage_by_season') or {}).items():
        for name,stat in (rules or {}).items():
            if int((stat or {}).get('ready',0) or 0)<=0:continue
            if str(name).startswith('Pathi_'):refresh_ready.add('PATHI')
            if str(name).startswith('BigAl_'):refresh_ready.add('BIG_AL')
    unavailable=[f for f in missing if f not in refresh_ready]
    price_count=int((warehouse or {}).get('priced_game_wagers') or 0)
    joined=int((provider or {}).get('join_and_grading_counts',{}).get('BRAIN_PROVIDER_MARKET_GRADES') or 0)
    unresolved={}
    if not canonical.get('canonical_games'):unresolved['canonical']='NO_CANONICAL_GAME_LEDGER'
    if not canonical.get('canonical_edge_research',{}).get('reference_line_graded_occurrences'):
        unresolved['brain_grading']='CANONICAL_BRAINS_NOT_GRADED'
    if unavailable:unresolved['missing_brain_sources']=unavailable
    if joined==0:unresolved['archive_brain_join']='ZERO_BRAIN_PROVIDER_MARKET_GRADES'
    if price_count==0:unresolved['timestamped_price_join']='ZERO_MATCHED_ORIGINALLY_CAPTURED_SNAPSHOT_PRICES'
    if not canonical.get('source_receipts'):unresolved['lineage']='SOURCE_RECEIPTS_MISSING'
    market=market_rich or {}
    if market.get('status')!='MARKET_RICH_PREGAME_FEATURE_FEED_AVAILABLE':
        unresolved['market_rich_features']=market.get('status') or 'MARKET_RICH_FEATURE_AUDIT_NOT_RUN'
    return {'status':'PASS_DATA_INTEGRATION' if not unresolved else 'FAIL_DATA_INTEGRATION',
            'missing_brain_families':unavailable,
            'families_evaluated_but_no_directional_fire':sorted(set(missing)&refresh_ready),
            'canonical_games':canonical.get('canonical_games',0),
            'brain_occurrences':sum(int(bybrain.get(f) or 0) for f in directional),
            'archive_brain_market_grades':joined,'originally_priced_market_wagers':price_count,
            'market_rich_features':market,
            'blocking_reasons':unresolved,'does_not_grant_bet_authority':True}


def warehouse_historical_inputs(*,client=None,project='sharplogger',dataset='sharp_data',
                                table_override=None):
    """Discover a real original-pregame signal+quote ledger IN the existing BQ warehouse.

    This is a schema-inspected ingest path, NOT a synthetic construction of
    historical signal timestamps from modern feature tables. An eligible table
    must already contain all the original captured evidence fields. Report
    precise per-table gaps so research can expose what ingestion is still needed.
    Historical ROI is computed by research() after the source passes this audit.
    """
    import re
    from google.cloud import bigquery
    if not (re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*',project) and
            re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',dataset)):
        raise ValueError('INVALID_WAREHOUSE_PROJECT_OR_DATASET')
    bq=client or bigquery.Client(project=project)
    schema_sql='SELECT table_name,column_name FROM `'+project+'.'+dataset+'.INFORMATION_SCHEMA.COLUMNS` ORDER BY table_name,column_name'
    schema=defaultdict(set)
    for row in bq.query(schema_sql).result():
        fields=dict(row.items()) if hasattr(row,'items') else {'table_name':row.table_name,'column_name':row.column_name}
        schema[str(fields['table_name'])].add(str(fields['column_name']))
    essential=set(REQUIRED)|{'original_pregame_signal_verified','original_pregame_quote_verified','feature_vintage_verified'}
    # `line` is optional only for h2h rows, but spread/total events must carry it.
    expected=('ncaaf_v55_original_pregame_bet_events_v1',
              'ncaaf_v55_original_signal_quote_ledger_v1',
              'ncaaf_v55_bet_event_ledger_v1',
              'ncaaf_v55_canonical_bet_events_v1')
    candidates=sorted((t for t in schema if ('ncaaf' in t.lower() or t == 'moves_with_features_merged')),
                      key=lambda t:(0 if t in expected else 1,t))
    gaps={t:sorted(essential-schema[t]) for t in candidates}
    diagnostics={'status':'HOLD_WAREHOUSE_ORIGINAL_PREGAME_EVENT_LEDGER_NOT_FOUND',
                 'warehouse':project+'.'+dataset,
                 'sources_inspected':len(candidates),
                 'eligible_source_tables':[t for t in candidates if not gaps[t]],
                 'missing_columns_by_table':gaps,
                 'no_retroactive_signal_reconstruction':True,
                 'pricing_from_actual_historical_quotes_only':True}
    override=(table_override or '').strip()
    if override:
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*',override):
            raise ValueError('INVALID_ORIGINAL_EVENTS_TABLE_OVERRIDE')
        if override not in schema or essential-schema[override]:
            diagnostics['status']='HOLD_EXPLICIT_EVENT_SOURCE_COLUMNS_INCOMPLETE'
            diagnostics['explicit_source_table']=override
            return [],None,diagnostics
        chosen=override
    else:
        eligible=[t for t in candidates if not gaps[t]]
        if not eligible:return [],None,diagnostics
        if len(eligible)!=1:
            diagnostics['status']='HOLD_MULTIPLE_ORIGINAL_EVENT_SOURCE_TABLES__SELECT_EXPLICIT'
            return [],None,diagnostics
        chosen=eligible[0]
    sql=('SELECT * FROM `'+project+'.'+dataset+'.'+chosen+'` '
         'WHERE SAFE_CAST(season AS INT64) BETWEEN 2013 AND 2026 '
         'ORDER BY game_id,market,side,book,quote_observed_at_utc,source_family,system_id')
    rows=[dict(row.items()) for row in bq.query(sql).result(page_size=10000)]
    diagnostics.update({'status':'WAREHOUSE_ORIGINAL_SOURCE_SCHEMA_FOUND__ROW_VINTAGE_AUDIT_PENDING',
                        'selected_event_table':project+'.'+dataset+'.'+chosen,
                        'source_rows':len(rows)})
    return rows,digest(rows),diagnostics

def load_rows(path):
    if path.startswith('bq://'):
        # Read a canonical BigQuery observations table directly, if one exists.
        # Retrospectively joined feature tables without original signal/quote
        # clocks fail the same strict source-vintage gate as CSV inputs.
        import re
        table=path[5:]
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*\.[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*',table):
            raise ValueError('INVALID_BIGQUERY_TABLE_ID')
        from google.cloud import bigquery
        sql='SELECT * FROM `'+table+'` ORDER BY game_id,market,side,book,quote_observed_at_utc,source_family,system_id'
        rows=[dict(row.items()) for row in bigquery.Client().query(sql).result(page_size=10000)]
        return rows,digest(rows)
    if path.startswith('gs://'):
        from google.cloud import storage
        bucket,blob=path[5:].split('/',1)
        content=storage.Client().bucket(bucket).blob(blob).download_as_bytes()
    else:content=Path(path).read_bytes()
    h=hashlib.sha256(content).hexdigest()
    if path.lower().endswith('.csv'):
        rows=list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
    else:
        text=content.decode('utf-8-sig').strip()
        rows=json.loads(text) if text.startswith('[') else [json.loads(s) for s in text.splitlines() if s.strip()]
    if not isinstance(rows,list):raise ValueError('RECORD_INPUT_NOT_A_LIST')
    return rows,h

def read_json(path):
    if not path:return None
    if path.startswith('gs://'):
        from google.cloud import storage
        bucket,blob=path[5:].split('/',1)
        return json.loads(storage.Client().bucket(bucket).blob(blob).download_as_text())
    return json.loads(Path(path).read_text())

def put_json(path,doc):
    content=json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if path.startswith('gs://'):
        from google.cloud import storage
        bucket,blob=path[5:].split('/',1)
        storage.Client().bucket(bucket).blob(blob).upload_from_string(content,content_type='application/json')
    else:Path(path).write_text(content)

def main(argv=None):
    p=argparse.ArgumentParser(description='Single NCAAF 2013-2025 seven-brain ROI research engine')
    p.add_argument('--publish-existing-stage1',help='One-time upload of ALREADY verified V5.2 canonical files from Cloud Shell; do not rerun matching')
    p.add_argument('--observations',help='Original pregame captured historical betting events CSV or JSONL (local/gs://)')
    p.add_argument('--capture-audit',help='Independent original capture integrity attestation (local/gs://); missing audit yields HOLD')
    p.add_argument('--out',help='Local or gs:// research registry output')
    p.add_argument('--holdout-start',type=int,default=2024)
    args=p.parse_args(argv)
    try:
        if args.publish_existing_stage1:
            print(json.dumps(publish_existing_canonical_ledger(args.publish_existing_stage1),sort_keys=True))
            return 0
        if not args.observations or not args.out:
            p.error('--observations and --out are required unless --publish-existing-stage1 is specified')
        rows,sha=load_rows(args.observations)
        doc=research(rows,capture_audit=read_json(args.capture_audit),source_sha256=sha,holdout_start=args.holdout_start)
        put_json(args.out,doc)
        print(json.dumps({'status':doc['status'],'input_rows':doc['raw_rows'],'tested_hypotheses':doc.get('tested_hypotheses',0),
                          'certified_edges':len(doc['certificates']),'invalid_rows':doc.get('invalid_rows')},sort_keys=True))
        return 0 if doc['status']=='PASS_CERTIFIED_ROI_REGISTRY' else 2
    except Exception as exc:
        print('NCAAF_RESEARCH_ERROR:'+type(exc).__name__+':'+str(exc),file=sys.stderr)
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

def _v55_fh_evidence_features(events, team_map, *, return_trace=False):
    """Canonical unique family evidence and an explicit per-game trace.

    A zero NET does not prove a family was observed and fired no signals:
    it can also mean simultaneous opposing fires or absent source coverage.
    Frozen retrospective records are not original pregame capture certificates.
    """
    counts=defaultdict(Counter);seen=set()
    for e in events:
        try:
            fam=str(e['brain']);mkt=str(e['market'])
            yr=int(e['season']);gid=str(e['cfbd_game_id']);side=str(e['target'])
        except (ValueError,TypeError,KeyError):continue
        if fam not in _V55_FH_FAMILIES or mkt not in ('spreads','h2h','totals'):continue
        sysid=str(e.get('system_id') or e.get('mechanism_id') or '').strip()
        token=(yr,gid,mkt,side,fam,sysid if sysid else hashlib.sha256(json.dumps(e,sort_keys=True,default=str).encode()).hexdigest())
        if token in seen:continue
        seen.add(token);counts[(yr,gid,mkt,side)][fam]+=1
    out={};trace={}
    for key,sides in team_map.items():
        if not isinstance(key,tuple) or len(key)!=2:continue
        h=[name for name,side in sides.items() if str(side.get('is_home_verified')).lower() in ('1','true','yes')]
        a=[name for name,side in sides.items() if str(side.get('is_home_verified')).lower() in ('0','false','no')]
        if len(h)!=1 or len(a)!=1:continue
        yr,gid=key; features={};game_trace={}
        for mkt in ('spreads','h2h','totals'):
            hside,aside=('OVER','UNDER') if mkt=='totals' else (h[0],a[0])
            game_trace[mkt]={}
            for fam in _V55_FH_FAMILIES:
                hv=counts.get((yr,gid,mkt,hside),Counter()).get(fam,0)
                av=counts.get((yr,gid,mkt,aside),Counter()).get(fam,0)
                net=float(min(3,hv)-min(3,av))
                features[f'EVIDENCE_{mkt}_{fam}_NET']=net
                # Preserve asymmetry lost when both teams exceed the historical
                # cap of three firings. These are counts of deduplicated
                # retrospective mechanisms, NOT independent confirmations.
                # log1p compresses correlated / highly prolific rule families.
                raw_log_imbalance=float(math.log1p(hv)-math.log1p(av))
                raw_log_volume=float(math.log1p(hv+av))
                features[f'EVIDENCE_{mkt}_{fam}_LOG_FIRE_IMBALANCE']=raw_log_imbalance
                features[f'EVIDENCE_{mkt}_{fam}_LOG_FIRE_VOLUME']=raw_log_volume
                game_trace[mkt][fam]={'home_fires':hv,'away_fires':av,
                    'unique_fires':hv+av,'net':net,
                    'log_fire_imbalance':raw_log_imbalance,
                    'log_fire_volume':raw_log_volume,
                    'capped_net_hid_raw_imbalance':bool(hv!=av and net==0),
                    'state':('RECORDED_OPPOSING_CAPPED_NET_ZERO' if hv and av and not net else
                             'RECORDED_OPPOSING_UNBALANCED' if hv and av else
                             'RECORDED_DIRECTIONAL_FIRE' if hv or av else
                             'NO_RECORDED_FIRE_SOURCE_COVERAGE_UNKNOWN')}
        out[key]=features;trace[key]=game_trace
    return (out,trace) if return_trace else out


def _v55_frozen_event_ingest_diagnostics(events, team_map):
    """Account for event-level input BEFORE any family-level net aggregation.

    Retains raw-versus-unique counts and explicit invalid/unknown directions;
    never turns an unobserved brain into a zero-confidence vote.
    """
    from collections import Counter
    by_family=Counter(); by_market=Counter(); rejected=Counter(); seen=set()
    for e in events:
        try:
            family=str(e['brain']); market=str(e['market'])
            season=int(e['season']); game=str(e['cfbd_game_id'])
            side=str(e['target'])
        except (KeyError,ValueError,TypeError):
            rejected['MISSING_CANONICAL_EVENT_FIELDS']+=1;continue
        if family not in _V55_FH_FAMILIES:
            rejected['NOT_FOUR_FROZEN_EXPERT_FAMILIES']+=1;continue
        if market not in ('spreads','h2h','totals'):
            rejected['UNKNOWN_MARKET']+=1;continue
        if (season,game) not in team_map:
            rejected['UNKNOWN_CANONICAL_GAME']+=1;continue
        sides=team_map[(season,game)]
        home=[n for n,v in sides.items() if str(v.get('is_home_verified')).lower() in ('1','true','yes')]
        away=[n for n,v in sides.items() if str(v.get('is_home_verified')).lower() in ('0','false','no')]
        allowed={'OVER','UNDER'} if market=='totals' else set(home+away)
        if len(home)!=1 or len(away)!=1 or side not in allowed:
            rejected['UNVERIFIED_SIDE_OR_ROLE']+=1;continue
        system=str(e.get('system_id') or e.get('mechanism_id') or '').strip()
        if not system:
            rejected['MISSING_SYSTEM_ID']+=1;continue
        event_id=(season,game,market,side,family,system)
        if event_id in seen:
            rejected['DUPLICATE_FROZEN_SYSTEM_FIRING']+=1;continue
        seen.add(event_id);by_family[family]+=1;by_market[market+'|'+family]+=1
    return {'source_events':len(events),'accepted_unique_events':len(seen),
            'accepted_by_family':dict(sorted(by_family.items())),
            'accepted_by_market_family':dict(sorted(by_market.items())),
            'rejected':dict(sorted(rejected.items())),
            'count_reconciled':len(seen)+sum(rejected.values())==len(events),
            'source_capture_certified':False,
            'CORE_STAT_MARKET_RICH_checked_in_separate_model_lanes':True}


def _v55_fh_prepare_rows(historical_rows,events,team_map, *, market_rows=None, context_by_game=None):
    # Market Rich historical snapshots are sourced exclusively from verified
    # prekick scores_with_features records, never 2026 moves_with_features.
    historical_market={}
    market_invalid=Counter()
    for mr in market_rows or []:
        try:
            year=int(mr['season']);gid=str(mr['game_id'])
            if not 2013<=year<=2025:
                market_invalid['OUTSIDE_2013_2025']+=1;continue
            fields=mr.get('core_features') or {}
            if not isinstance(fields,dict) or not any(
                math.isfinite(_v55_fh_finite(v)) for k,v in fields.items()
                if k.startswith('MARKET_')):
                market_invalid['NO_VERIFIED_MARKET_FEATURE']+=1;continue
            key=(year,gid)
            if key in historical_market:
                market_invalid['DUPLICATE_GAME']+=1;continue
            historical_market[key]=dict(fields)
        except (ValueError,TypeError,KeyError):market_invalid['INVALID_ID']+=1
    ev,evidence_trace=_v55_fh_evidence_features(events,team_map,return_trace=True)
    rows=[];holds=Counter();years=Counter()
    for r in historical_rows:
        try:
            year=int(r['season']);key=(year,str(r['game_id']))
            hs=_v55_fh_finite(r['home_score']);aw=_v55_fh_finite(r['away_score'])
        except (ValueError,TypeError,KeyError):holds['INVALID_SCORE_OR_ID']+=1;continue
        if not (math.isfinite(hs) and math.isfinite(aw) and hs>=0 and aw>=0):
            holds['INVALID_SCORE_OR_ID']+=1;continue
        prior={k:v for k,v in (r.get('core_features') or {}).items()
               if k.startswith('CFBD_DIFF_') and k.endswith('_Prior')}
        if not prior or not any(math.isfinite(_v55_fh_finite(v)) for v in prior.values()):
            holds['NO_USABLE_PRIOR_FEATURES']+=1;continue
        market=historical_market.get(key)
        # Missing Market Rich history remains missing (NaN), not synthetic
        # zero movement or a zero-priced quote. Explicit availability is used.
        market_features={f:_v55_fh_finite((market or {}).get(f))
                         for f in ML_HIST_MARKET_FIELDS}
        market_features['MARKET_RICH_HIST_PRESENT']=float(bool(market))
        # Explicit source-fire presence and opposition flags are derived from
        # the very same uniquely deduplicated events as NET. This lets the
        # combined model distinguish a balanced pair of recorded fires from
        # an unobserved/no-recorded-fire game, without assuming missing feeds
        # mean a verified NO_FIRE. No results or outcome grades enter features.
        recorded_flags={}
        per_market_trace=evidence_trace.get(key,{})
        for mk in ('spreads','h2h','totals'):
            for family in _V55_FH_FAMILIES:
                occurrence=per_market_trace.get(mk,{}).get(family,{})
                home_count=int(occurrence.get('home_fires',0))
                away_count=int(occurrence.get('away_fires',0))
                recorded_flags[f'EVIDENCE_{mk}_{family}_RECORDED_FIRE']=float(bool(home_count+away_count))
                recorded_flags[f'EVIDENCE_{mk}_{family}_OPPOSING_FIRE']=float(bool(home_count and away_count))
        item={'season':year,'game_id':key[1], 'features':{**prior,**ev.get(key,{}),**recorded_flags,**market_features,**(context_by_game or {}).get(key,{})},
              'evidence_trace':evidence_trace.get(key,{}),
              'margin':hs-aw,'total':hs+aw, 'reference_spread':_v55_fh_finite((r.get('core_features') or {}).get('MARKET_SPREAD_LINE_REFERENCE')),
              'reference_total':_v55_fh_finite((r.get('core_features') or {}).get('MARKET_TOTAL_LINE_REFERENCE'))}
        rows.append(item);years[year]+=1
    rows.sort(key=lambda r:(r['season'],r['game_id']))
    audit={'canonical_cfbd_training_games':len(rows),'eligible_games_by_season':dict(sorted(years.items())),
           'holds':dict(holds),'historical_frozen_evidence_games':sum((int(r['season']),str(r['game_id'])) in ev for r in rows),
           'source':'V5_2_CANONICAL_CFBD_PRIORS_AND_FINAL_SCORES','brain_history_original_pregame_capture_certified':False,
           '2026_training_games':sum(r['season']>=2026 for r in rows),
           'historical_market_rich_matched_games':sum((int(r['season']),str(r['game_id'])) in historical_market for r in rows),
           'historical_market_rich_rejections':dict(market_invalid)}
    return rows,audit

def v55_seven_brain_representation_summary(rows, *, market='spreads'):
    """Exact input coverage: recorded fire != net fire != source verified.

    CORE/STAT independent OOF predictions are audited separately by the
    caller. Market Rich is missing on non-joined historical snapshot games.
    """
    families=('SYSTEM_MINER','PATHI','BIG_AL','PREDICTION_TRACKER')
    all_brains=('CORE','STAT')+families+('MARKET_RICH',)
    out={'schema':'V55_SEVEN_BRAIN_REPRESENTATION_V2',
         'status':'INPUTS_AUDITED__RAW_FIRE_IMBALANCE_PRESERVED__INCREMENTAL_VALUE_NOT_PROVEN',
         'game_count':len(rows),'market':market,'by_brain':{},
         'source_vintage_certified':False,'bet_authority':0,
         'core_stat_note':'FULL_STACKED_margin (if published) stacks earlier-season CORE and STAT OOF scores plus optional frozen experts and Market Rich; legacy FULL_COMBINED_margin still uses overlapping CFBD priors.',
         'no_fire_note':'Zero NET may mean unrecorded source, no fire, or opposing capped fires; raw log imbalance is also retained, but source observation remains uncertified.',
         'market_rich_note':'Only historical verified prekick snapshot features count as historical Market Rich. Forward 2026 moves are excluded.'}
    seasons=sorted(set(int(r['season']) for r in rows))
    for fam in all_brains:
        seasons_out={};total=Counter()
        for season in seasons:
            batch=[r for r in rows if int(r['season'])==season]
            cnt=Counter();cnt['games']=len(batch)
            for r in batch:
                feat=r.get('features',{})
                if fam in ('CORE','STAT'):
                    prior=[k for k in feat if k.startswith('CFBD_DIFF_') and k.endswith('_Prior')]
                    if fam=='STAT':
                        prior=[k for k in prior if ('_Season_' in k or '_Recent3_' in k or '_Recent5_' in k) and ('_Off_' in k or '_Def_' in k)]
                    n=sum(math.isfinite(_v55_fh_finite(feat.get(k))) for k in prior)
                    if n:cnt['games_with_prior_features']+=1
                elif fam=='MARKET_RICH':
                    if feat.get('MARKET_RICH_HIST_PRESENT')==1.:cnt['historical_snapshot_games']+=1
                    if sum(math.isfinite(_v55_fh_finite(feat.get(k))) for k in ML_HIST_MARKET_FIELDS):cnt['games_with_numeric_market_features']+=1
                else:
                    trace=r.get('evidence_trace',{}).get(market,{}).get(fam,{})
                    h=int(trace.get('home_fires',0));a=int(trace.get('away_fires',0))
                    if h+a:cnt['recorded_fire_games']+=1
                    if h and a:cnt['opposing_fire_games']+=1
                    if h and a and min(3,h)==min(3,a):cnt['capped_net_zero_games']+=1
                    if h!=a and min(3,h)==min(3,a):cnt['capped_net_hid_raw_imbalance_games']+=1
                    if h+a and min(3,h)!=min(3,a):cnt['nonzero_net_games']+=1
                    cnt['unique_recorded_fires']+=h+a
            seasons_out[str(season)]=dict(cnt)
            total.update(cnt)
        if fam in ('CORE','STAT'): kind='CFBD_PREGAME_PRIOR_FEATURES'
        elif fam=='MARKET_RICH': kind='HISTORICAL_VERIFIED_PREKICK_FEATURES_MISSING_IF_ABSENT'
        else: kind='RETROSPECTIVE_FROZEN_FIRES_NO_CAPTURE_CERTIFICATE'
        out['by_brain'][fam]={'representation':kind,'totals':dict(total),
                             'by_season':seasons_out}
    return out


def v55_build_seven_brain_game_audit(rows,allpred):
    """One row per canonical training game. Scores are not model inputs.

    A brain without a recorded historical fire is UNKNOWN, not a confirmed
    no-fire. Independent CORE/STAT OOF scores are included for diagnostics,
    not falsely labeled as features consumed by FULL_COMBINED_margin.
    """
    records=[]
    for idx,r in enumerate(rows):
        features=r.get('features',{});trace=r.get('evidence_trace',{}).get('spreads',{})
        rec={'season':r['season'],'canonical_game_id':r['game_id'],
             'final_home_margin':r.get('margin'),
             'full_combined_margin_oof':None,'stacked_margin_oof':None,
             'core_margin_oof':None,'stat_margin_oof':None,
             'market_rich_historical_present':features.get('MARKET_RICH_HIST_PRESENT')==1.,
             'market_rich_numeric_fields':sum(math.isfinite(_v55_fh_finite(features.get(k))) for k in ML_HIST_MARKET_FIELDS),
             'core_prior_numeric_fields':sum(k.startswith('CFBD_DIFF_') and k.endswith('_Prior') and math.isfinite(_v55_fh_finite(v)) for k,v in features.items()),
             'stat_prior_numeric_fields':sum(k.startswith('CFBD_DIFF_') and k.endswith('_Prior') and
                 ('_Season_' in k or '_Recent3_' in k or '_Recent5_' in k) and
                 ('_Off_' in k or '_Def_' in k) and math.isfinite(_v55_fh_finite(v)) for k,v in features.items()),
             'retrospective_expert_capture_certified':False,
             'market_rich_forward_feed_used_for_training':False,
             'expert_source_no_fire_certified':False}
        for model_name,field in (('FULL_COMBINED_margin','full_combined_margin_oof'),
                                 ('FULL_STACKED_margin','stacked_margin_oof'),
                                 ('FULL_CORE_margin','core_margin_oof'),
                                 ('FULL_STAT_margin','stat_margin_oof'),
                                 ('FULL_CORE_total','core_total_oof'),
                                 ('FULL_STAT_total','stat_total_oof'),
                                 ('FULL_COMBINED_total','full_combined_total_oof')):
            arr=allpred.get(model_name)
            if arr is not None and idx<len(arr) and math.isfinite(_v55_fh_finite(arr[idx])):
                rec[field]=float(arr[idx])
        for fam in _V55_FH_FAMILIES:
            data=trace.get(fam,{})
            rec[f'{fam}_home_fires']=data.get('home_fires',0)
            rec[f'{fam}_away_fires']=data.get('away_fires',0)
            rec[f'{fam}_net']=data.get('net',0)
            rec[f'{fam}_log_fire_imbalance']=data.get('log_fire_imbalance',0.)
            rec[f'{fam}_log_fire_volume']=data.get('log_fire_volume',0.)
            rec[f'{fam}_capped_net_hid_raw_imbalance']=data.get('capped_net_hid_raw_imbalance',False)
            rec[f'{fam}_state']=data.get('state','NO_RECORDED_FIRE_SOURCE_COVERAGE_UNKNOWN')
        records.append(rec)
    return records


def v55_ats_oof_validation(records, *, hypothesis, source):
    """Out-of-season spread probability diagnostics; never an ROI certificate.

    All observations must have an OOF probability, a FINAL home margin, and a
    canonical spread reference. Pushes are excluded from Bernoulli scoring but
    included in the audited game count. Predictions cannot be selected using
    realized ATS outcomes. This is a fixed HOME-side evaluation, not an
    ex-post selection of profitable sides or the best archive orientation.
    """
    from collections import defaultdict
    groups=defaultdict(list)
    for rec in records:
        if rec.get('hypothesis')!=hypothesis or rec.get('source')!=source:continue
        groups['all'].append(rec)
        groups['season:'+str(rec['season'])].append(rec)
        p=float(rec['p_home']);bucket=min(9,max(0,int(p*10)))
        groups['bucket:'+str(bucket)].append(rec)
    def metrics(items):
        settled=[r for r in items if r['result'] in (0,1)]
        if not settled:return {'games':len(items),'decisions':0,'pushes':len(items),
                               'brier':None,'logloss':None,'baseline_50pct_brier':None,
                               'baseline_50pct_logloss':None,'observed_home_cover_rate':None,
                               'mean_predicted_home_cover_probability':None,'correct_side_rate':None}
        n=len(settled)
        brier=sum((r['p_home']-r['result'])**2 for r in settled)/n
        logloss=-sum(r['result']*math.log(max(1e-12,min(1-1e-12,r['p_home'])))+
                     (1-r['result'])*math.log(max(1e-12,min(1-1e-12,1-r['p_home'])))
                     for r in settled)/n
        return {'games':len(items),'decisions':n,'pushes':len(items)-n,
            'brier':round(brier,6),'logloss':round(logloss,6),
            'baseline_50pct_brier':0.25,'baseline_50pct_logloss':round(math.log(2),6),
            'observed_home_cover_rate':round(sum(r['result'] for r in settled)/n,6),
            'mean_predicted_home_cover_probability':round(sum(r['p_home'] for r in settled)/n,6),
            'correct_side_rate':round(sum((r['p_home']>0.5)==bool(r['result']) for r in settled
                if r['p_home']!=0.5)/sum(r['p_home']!=0.5 for r in settled),6)
                if any(r['p_home']!=0.5 for r in settled) else None}
    return {'hypothesis':hypothesis,'source':source,
            'overall':metrics(groups['all']),
            'by_season':[{'season':int(k.split(':')[1]),**metrics(v)}
                         for k,v in sorted(groups.items()) if k.startswith('season:')],
            'by_probability_decile':[{'decile':int(k.split(':')[1]),**metrics(v)}
                         for k,v in sorted(groups.items()) if k.startswith('bucket:')],
            'baseline_note':'50pct uninformed HOME cover baseline, NOT sportsbook-price-adjusted benchmark',
            'model_selection_independence_attested':False,
            'original_quote_capture_verified':False,
            'certified_roi':False}


def v55_edge_first_ats_research(records, *, source, hypothesis, probability_floor=0.575):
    """Fixed-policy candidate-side audit; never certify untimed prices.

    A probability is a fair-pricing input, not itself a sportsbook edge.
    Select a side using only model probability, never its outcome. Evaluate
    ATS versus the exact reference line supplied for that hypothesis.
    Expected-value/ROI use only explicitly supplied American odds with a
    positively verified format, never the common but invented -110 price.
    """
    import statistics
    from collections import defaultdict
    eligible=[]; holds=Counter()
    for rec in records:
        if rec.get('source')!=source or rec.get('hypothesis')!=hypothesis:continue
        try:p=float(rec['p_home'])
        except (TypeError,ValueError,KeyError):holds['INVALID_PROBABILITY']+=1;continue
        if not math.isfinite(p) or not 0<p<1:
            holds['INVALID_PROBABILITY']+=1;continue
        side='HOME' if p>=0.5 else 'AWAY'
        win_p=p if side=='HOME' else 1-p
        if win_p<probability_floor:continue
        result=rec.get('result')
        win=None if result not in (0,1) else (int(result) if side=='HOME' else 1-int(result))
        # The minimum decimal payout for neutral (zero) EV is 1/p.
        # A live sportsbook quote must be better than this and pass uncertainty.
        fair_decimal=1.0/win_p
        item={'season':int(rec['season']),'side':side,'probability':win_p,
              'fair_decimal_odds':fair_decimal,'ats_win':win,'priced_ev':None,'realized_return':None}
        odds=rec.get('american_odds_'+side.lower())
        format_verified=rec.get('spread_odds_format_verified') is True
        if odds is not None and format_verified:
            odd=num(odds)
            profit=odds_profit(odd) if odd is not None else None
            if profit is not None:
                item['priced_ev']=win_p*profit-(1-win_p)
                item['realized_return']=(profit if win==1 else -1 if win==0 else 0) if win is not None else None
            else:holds['INVALID_VERIFIED_SPREAD_ODDS']+=1
        else:holds['NO_VERIFIED_SPREAD_ODDS']+=1
        eligible.append(item)
    def describe(items):
        decided=[x for x in items if x['ats_win'] is not None]
        priced=[x for x in decided if x['realized_return'] is not None]
        n=len(decided);wins=sum(x['ats_win'] for x in decided)
        # Wilson interval is descriptive only; non-independence makes it optimistic.
        if n:
            rate=wins/n;z=1.96;den=1+z*z/n
            center=(rate+z*z/(2*n))/den
            half=z*math.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/den
            lower=max(0,center-half);upper=min(1,center+half)
        else:rate=lower=upper=None
        return {'signals':len(items),'graded_decisions':n,
                'pushes':len(items)-n,'ats_wins':wins,
                'ats_win_rate':round(rate,6) if rate is not None else None,
                'descriptive_wilson_95pct_low':round(lower,6) if lower is not None else None,
                'descriptive_wilson_95pct_high':round(upper,6) if upper is not None else None,
                'mean_predicted_cover_probability':round(statistics.mean(x['probability'] for x in decided),6) if decided else None,
                'mean_fair_decimal_odds':round(statistics.mean(x['fair_decimal_odds'] for x in items),6) if items else None,
                'verified_spread_odds_grades':len(priced),
                'retrospective_unit_roi':round(statistics.mean(x['realized_return'] for x in priced),6) if priced else None,
                'mean_quoted_ev':round(statistics.mean(x['priced_ev'] for x in priced),6) if priced else None}
    by_year=defaultdict(list)
    for x in eligible:by_year[x['season']].append(x)
    return {'source':source,'orientation_hypothesis':hypothesis,
            'fixed_minimum_predicted_cover_probability':probability_floor,
            'overall':describe(eligible),
            'by_season':[{'season':year,**describe(vals)} for year,vals in sorted(by_year.items())],
            'missing_price_holds':dict(holds),
            'archived_orientation_not_resolved_by_performance':True,
            'price_break_even_formula':'decimal_odds_must_exceed_1_divided_by_calibrated_win_probability',
            'requires_validated_calibration_and_independent_model_selection':True,
            'certified_bets':0,'executable_roi_certified':False}


def v55_combined_oof_price_research(rows, predictions, *, market_rows=None,
                                     archived_reference_rows=None,
                                     verified_price_format=None, min_earlier_residuals=100, audit_rows=None):
    """Chronological out-of-season combined-model *research* at captured quotes.

    Consume only existing OOF predictions and earlier-year score residuals.
    Require exact canonical (season, game ID) identity. Timed snapshots take
    precedence; existing canonical archive references are an untimed fallback
    for spread probability *research only*, never executable EV or ROI. A
    single home ML price cannot imply an away price or synthetic vig.
    No retrospective result is an original signal-capture certificate.
    """
    by_game={(int(r['season']),str(r['game_id'])):r for r in rows}
    matched={};reject=Counter();by_year=defaultdict(list)
    for rec in market_rows or []:
        try:key=(int(rec['season']),str(rec['game_id']))
        except (KeyError,ValueError,TypeError):reject['INVALID_MARKET_ID']+=1;continue
        if key in matched:
            reject['DUPLICATE_SNAPSHOT_GAME_HELD']+=1
            matched[key]=None  # no arbitrary choice of retrospective price
        elif key not in matched:matched[key]=rec
    # Historical provider quotations have already been validated against the
    # existing Stage1/V5.2 home/away crosswalk by the archive reference loader.
    # They remain untimed and have UNVERIFIED spread orientation, so only a
    # separate sign-hypothesis research lane may use them. Do NOT merge them
    # into the pregame Market Rich feature table or executable ROI registry.
    archive={};archive_holds=Counter();archive_duplicated=set()
    for rec in archived_reference_rows or []:
        try:key=(int(rec['season']),str(rec['game_id']))
        except (KeyError,ValueError,TypeError):
            archive_holds['INVALID_ARCHIVE_ID']+=1;continue
        if key in archive or key in archive_duplicated:
            archive_holds['DUPLICATE_ARCHIVE_CANONICAL_GAME']+=1
            archive_duplicated.add(key)
            archive[key]=None
            continue
        if rec.get('reference_type')!='UNTIMED_HISTORICAL_PROVIDER_MEDIAN' or \
           rec.get('spread_orientation')!='ASSUMED_HOME_QUOTE_UNVERIFIED' or \
           rec.get('pregame_capture_verified') is not False or \
           rec.get('executable_price_verified') is not False:
            archive_holds['UNRECOGNIZED_ARCHIVE_REFERENCE_CONTRACT']+=1;continue
        line=_v55_fh_finite(rec.get('spread_home_line_research'))
        if not math.isfinite(line) or not -70<=line<=70:
            archive_holds['INVALID_ARCHIVE_SPREAD_LINE']+=1;continue
        archive[key]=rec
    source_counts=Counter()
    orientation_sensitivity=[]
    earlier=[(int(r['season']),float(r['margin'])-float(predictions[(int(r['season']),str(r['game_id']))]))
             for r in rows if (int(r['season']),str(r['game_id'])) in predictions and
             math.isfinite(_v55_fh_finite(predictions[(int(r['season']),str(r['game_id']))]))]
    from statistics import stdev
    sigma_by_season={}
    for yr in sorted({int(r['season']) for r in rows}):
        prior=[err for season,err in earlier if season<yr]
        sigma_by_season[yr]=(stdev(prior) if len(prior)>=min_earlier_residuals else float('nan'))
    lines=[];ats_records=[];predictions_count=0
    for item in sorted(rows,key=lambda r:(r['season'],r['game_id'])):
        year=int(item['season']);key=(year,str(item['game_id']))
        oof=predictions.get(key)
        audit_base={'season':year,'canonical_game_id':key[1],
          'final_home_margin':float(item['margin']),
          'predicted_home_margin_oof':float(oof) if oof is not None and math.isfinite(_v55_fh_finite(oof)) else None,
          'market_source':'','orientation':'','home_spread_as_interpreted':None,
          'raw_source_spread':None,'home_cover_probability':None,'selected_side':'',
          'selected_side_probability':None,'selected_side_ats_result':'',
          'home_ats_result':'','sigma_prior_seasons':None,'reference_books':None,
          'home_american_odds':None,'away_american_odds':None,
          'spread_odds_format_verified':False,'retrospective_only':True,
          'audit_hold':'','research_bet_at_57_5pct':False,
          'original_capture_verified':False}
        def audit_hold(reason, **fields):
            if audit_rows is not None:audit_rows.append(dict(audit_base,audit_hold=reason,**fields))
        if oof is None or not math.isfinite(_v55_fh_finite(oof)):
            reject['NO_COMBINED_CHRONOLOGICAL_OOF']+=1; audit_hold('NO_COMBINED_CHRONOLOGICAL_OOF');continue
        predictions_count+=1
        # Earlier OOF residuals only. Same-season games cannot calibrate one
        # another, regardless of their order in the source table.
        sigma=sigma_by_season[year]
        raw=matched.get(key)
        source='VERIFIED_PREKICK_SNAPSHOT' if raw is not None else None
        if raw is None:
            candidate=archive.get(key)
            if candidate is None:
                reject['NO_UNAMBIGUOUS_HISTORICAL_MARKET_RECORD']+=1; audit_hold('NO_UNAMBIGUOUS_HISTORICAL_MARKET_RECORD');continue
            raw=candidate
            source='UNTIMED_ARCHIVE_REFERENCE'
        source_counts[source]+=1
        line=_v55_fh_finite(raw.get('spread_home_line') if source=='VERIFIED_PREKICK_SNAPSHOT'
                            else raw.get('spread_home_line_research'))
        if math.isfinite(line) and math.isfinite(sigma) and sigma>0:
            p_home=1-NormalDist(mu=float(oof),sigma=sigma).cdf(-line)
            rec={'season':year,'game_id':key[1], 'market':'spreads',
                'home_cover_probability':round(p_home,6),
                'source':source,'historical_quote_line':line,'priced_roi':None,
                'hold':'SPREAD_ODDS_NOT_SUPPLIED__NO_SYNTHETIC_MINUS_110'}
            if source=='UNTIMED_ARCHIVE_REFERENCE':
                # Both sign conventions are displayed as hypotheses: we do not
                # know whether the archive was HOME-oriented. This is NOT a
                # pregame calibration or certificate.
                alt=1-NormalDist(mu=float(oof),sigma=sigma).cdf(line)
                orientation_sensitivity.append(abs(p_home-alt))
                rec['reverse_orientation_home_cover_probability']=round(alt,6)
                rec['hold']='UNTIMED_ARCHIVE_SPREAD_ORIENTATION_AND_VINTAGE_UNVERIFIED'
            lines.append(rec)
            # Actual ATS outcome against each *fixed* sign hypothesis. The
            # result is never used to choose the better archive orientation.
            # A home-side score does not require historical spread vig.
            margin=float(item['margin'])
            scenarios=[('AS_RECORDED_HOME_SPREAD',p_home,line)]
            if source=='UNTIMED_ARCHIVE_REFERENCE':
                scenarios.append(('REVERSED_HOME_SPREAD',alt,-line))
            for hypothesis,p,home_line in scenarios:
                cover=margin+home_line
                result=1 if cover>1e-8 else 0 if cover< -1e-8 else None
                side='HOME' if p>=0.5 else 'AWAY'
                selected_result=('PUSH' if result is None else
                                 'WIN' if ((result==1)==(side=='HOME')) else 'LOSS')
                if audit_rows is not None:
                    audit_rows.append(dict(audit_base,market_source=source,orientation=hypothesis,
                       home_spread_as_interpreted=home_line,raw_source_spread=line,
                       sigma_prior_seasons=sigma,home_cover_probability=p,
                       selected_side=side,selected_side_probability=(p if side=='HOME' else 1-p),
                       selected_side_ats_result=selected_result,
                       home_ats_result=('PUSH' if result is None else 'WIN' if result==1 else 'LOSS'),
                       reference_books=raw.get('spread_reference_books'),
                       home_american_odds=raw.get('spread_home_odds_american'),
                       away_american_odds=raw.get('spread_away_odds_american'),
                       spread_odds_format_verified=(raw.get('spread_odds_format_verified') is True),
                       original_capture_verified=(raw.get('original_quote_capture_certified') is True),
                       audit_hold=('UNTIMED_SPREAD_ORIENTATION_UNVERIFIED' if source=='UNTIMED_ARCHIVE_REFERENCE' else
                                   'NO_VERIFIED_SPREAD_ODDS' if raw.get('spread_odds_format_verified') is not True else ''),
                       research_bet_at_57_5pct=(max(p,1-p)>=0.575)))
                ats_records.append({'season':year,'game_id':key[1],
                     'source':source,'hypothesis':hypothesis,
                     'p_home':float(p),'result':result,
                     'american_odds_home':raw.get('spread_home_odds_american') if source=='VERIFIED_PREKICK_SNAPSHOT' else None,
                     'american_odds_away':raw.get('spread_away_odds_american') if source=='VERIFIED_PREKICK_SNAPSHOT' else None,
                     'spread_odds_format_verified':raw.get('spread_odds_format_verified') is True if source=='VERIFIED_PREKICK_SNAPSHOT' else False})
            source_counts[source+'_SPREAD_PROBABILITY']+=1
        else:
            reject['NO_EARLIER_FOLD_SIGMA_OR_SPREAD_LINE']+=1
            audit_hold('NO_EARLIER_FOLD_SIGMA_OR_SPREAD_LINE',market_source=source,raw_source_spread=line,sigma_prior_seasons=sigma)
        # Archived reference fields are NOT odds: skip the moneyline path.
        if source!='VERIFIED_PREKICK_SNAPSHOT':continue
        # Historical ML price needs explicit format to avoid confusing decimal
        # and American representations. Home price alone cannot price away.
        quote=raw.get('home_ml_quote')
        if quote is not None:
            if verified_price_format not in ('AMERICAN',):
                reject['MONEYLINE_ODDS_FORMAT_NOT_ATTESTED']+=1
            elif not math.isfinite(sigma) or sigma<=0:
                reject['NO_EARLIER_FOLD_SIGMA_FOR_MONEYLINE']+=1
            else:
                odds=num(quote)
                net=odds_profit(odds) if odds is not None else None
                if net is None:reject['INVALID_OR_MISSING_MONEYLINE_ODDS']+=1
                else:
                    p_home=1-NormalDist(mu=float(oof),sigma=sigma).cdf(0)
                    roi_ev=p_home*net-(1-p_home)
                    realized=net if float(item['margin'])>0 else -1.0 if float(item['margin'])<0 else 0.0
                    record={'season':year,'game_id':key[1],'book':raw.get('home_ml_quote_book'),
                        'market':'h2h','side':'HOME','quote':float(odds),
                        'predicted_win_probability':round(p_home,6),
                        'shadow_ev_per_unit':round(roi_ev,6),
                        'historical_return_per_unit':round(realized,6),
                        'model_selection_is_independent_of_this_game':True,
                        'original_brain_capture_verified':False,
                        'original_quote_capture_certified':bool(raw.get('original_quote_capture_certified') is True)}
                    if roi_ev>0:by_year[year].append(record)
        # Do not add current-season errors into past calibration.
    returns=[r['historical_return_per_unit'] for v in by_year.values() for r in v]
    ats_validation=[v55_ats_oof_validation(ats_records,hypothesis=orientation,source=source)
        for source,orientations in (
            ('VERIFIED_PREKICK_SNAPSHOT',('AS_RECORDED_HOME_SPREAD',)),
            ('UNTIMED_ARCHIVE_REFERENCE',('AS_RECORDED_HOME_SPREAD','REVERSED_HOME_SPREAD')))
        for orientation in orientations]
    edge_research=[v55_edge_first_ats_research(ats_records,source=source,hypothesis=orientation)
        for source,orientations in (
            ('VERIFIED_PREKICK_SNAPSHOT',('AS_RECORDED_HOME_SPREAD',)),
            ('UNTIMED_ARCHIVE_REFERENCE',('AS_RECORDED_HOME_SPREAD','REVERSED_HOME_SPREAD')))
        for orientation in orientations]
    readiness={'status':'NOT_CERTIFIED_PENDING_INDEPENDENT_EVIDENCE',
        'out_of_season_score_predictions_available':predictions_count,
        'historical_spread_probability_outcomes_evaluated':len(lines),
        'hypotheses_reported_separately':len(ats_validation),
        'archive_spread_orientation_unverified':True,
        'independent_original_pregame_model_predictions_attested':False,
        'independent_original_quote_at_prediction_attested':False,
        'historical_quote_spread_odds_verified':False,
        'model_feature_vintage_attested':False,
        'independently_adjusted_positive_roi_lower_bound_attested':False,
        'original_live_capture_and_model_sha_required':True,
        'eligible_for_automatic_hmac_certificate_generation':False,
        'next_action':'Verify original prospective 2026 prediction+quote ledger, feature vintage and independent adjusted ROI; do not sign a certificate from retrospective references'}
    return {'status':'RETROSPECTIVE_OOF_PRICE_RESEARCH_ONLY',
            'ats_oof_validation':ats_validation,
            'edge_first_ats_research':edge_research,
            'edge_first_status':'CONDITIONAL_ATS_SIGNALS__NO_VERIFIED_SPREAD_ODDS_FOR_UNTIMED_ARCHIVE',
            'combined_certification_readiness':readiness,
            'independent_tested_hypotheses':0,'certified_edges':0,'bet_authority':0,
            'chronological_oof_predictions':predictions_count,
            'spread_line_reference_probabilities':len(lines),
            'historical_price_format':verified_price_format or 'UNVERIFIED',
            'market_record_source_counts':dict(source_counts),
            'archive_reference_rejections':dict(archive_holds),
            'archive_orientation_sensitivity_games':len(orientation_sensitivity),
            'archive_orientation_mean_absolute_probability_difference':(
                round(sum(orientation_sensitivity)/len(orientation_sensitivity),6)
                if orientation_sensitivity else None),
            'untimed_archive_not_original_quote_or_training_feature':True,
            'hypothetical_ml_positive_ev_wagers':len(returns),
            'hypothetical_ml_realized_roi':round(sum(returns)/len(returns),6) if returns else None,
            'by_season':[{ 'season':year,'n':len(v),
                'unit_stake_roi':round(sum(x['historical_return_per_unit'] for x in v)/len(v),6)}
                for year,v in sorted(by_year.items())],
            'holds':dict(reject),'no_synthetic_odds':True,
            'cannot_issue_executable_roi_certificate':True}


def v55_archived_spread_orientation_overlap_audit(market_rows, archived_reference_rows):
    """Quote-to-quote sign corroboration, never outcome-optimized selection.

    An untimed median from multiple books may differ from a verified prekick
    quote, even when the sign convention is correct. Therefore this is a
    provenance audit, NOT certification of the source's quote convention.
    """
    timed={};duplicates=set()
    for r in market_rows or []:
        try:key=(int(r['season']),str(r['game_id']))
        except (KeyError,ValueError,TypeError):continue
        val=_v55_fh_finite(r.get('spread_home_line'))
        if not math.isfinite(val):continue
        if key in timed:duplicates.add(key)
        timed[key]=val
    archive={};adup=set()
    for r in archived_reference_rows or []:
        try:key=(int(r['season']),str(r['game_id']))
        except (KeyError,ValueError,TypeError):continue
        line=_v55_fh_finite(r.get('spread_home_line_research'))
        if not math.isfinite(line):continue
        if key in archive:adup.add(key)
        archive[key]=line
    counts=Counter();samples=[]
    for key in sorted(set(timed)&set(archive)-duplicates-adup):
        a=archive[key];t=timed[key]
        if abs(a)<1e-7 or abs(t)<1e-7:
            counts['ZERO_LINE_NONDIAGNOSTIC']+=1;continue
        d_same=abs(a-t);d_reverse=abs(a+t)
        if abs(d_same-d_reverse)<1e-7:
            counts['EQUAL_SIGN_DISTANCE']+=1
        elif d_same<d_reverse:
            counts['HOME_SIGN_CLOSER']+=1
        else:
            counts['REVERSED_SIGN_CLOSER']+=1
        if min(d_same,d_reverse)<=1.0:
            counts['CLOSE_QUOTE_MATCH_WITHIN_ONE_POINT']+=1
        if len(samples)<12:
            samples.append({'season':key[0],'game_id':key[1],
                'historical_untimed_raw':a,'verified_prekick_home_line':t,
                'home_distance':round(d_same,4),'reversed_distance':round(d_reverse,4)})
    return {'status':'SIGN_CORROBORATION_ONLY_UNTIMED_ARCHIVE_NOT_CERTIFIED',
        'overlapping_unambiguous_games':sum(v for k,v in counts.items() if k in
            ('HOME_SIGN_CLOSER','REVERSED_SIGN_CLOSER','EQUAL_SIGN_DISTANCE','ZERO_LINE_NONDIAGNOSTIC')),
        'counts':dict(counts),'samples':samples,
        'source_convention_documentation_verified':False,
        'archive_home_sign_certified':False,
        'orientation_chosen_from_outcomes':False,
        'note':'Use original provider schema/documentation to certify the sign. Quote overlap cannot prove original vintage or execution.'}



# V55 MARKET-RESIDUAL / CONDITIONAL-EXPERT RESEARCH — SHADOW ONLY
# Frozen original capture and independently priced ROI remain separate.
def v55_research_spread_references(market_rows, archived_reference_rows):
    """Exact canonical quotes, held on duplicate identity. No sign guessing."""
    by={};ambiguous=set()
    for source,collection in (('VERIFIED_PREKICK_SNAPSHOT',market_rows or []),
                              ('UNTIMED_ARCHIVE_REFERENCE',archived_reference_rows or [])):
        local={};dup=set()
        for rec in collection:
            try:key=(int(rec['season']),str(rec['game_id']))
            except (KeyError,ValueError,TypeError):continue
            if key in local:dup.add(key)
            local[key]=rec
        for key,rec in local.items():
            if key in dup:
                ambiguous.add((source,key))
                continue
            col='spread_home_line' if source=='VERIFIED_PREKICK_SNAPSHOT' else 'spread_home_line_research'
            if source=='UNTIMED_ARCHIVE_REFERENCE' and not (
                rec.get('reference_type')=='UNTIMED_HISTORICAL_PROVIDER_MEDIAN' and
                rec.get('spread_orientation')=='ASSUMED_HOME_QUOTE_UNVERIFIED' and
                rec.get('pregame_capture_verified') is False and
                rec.get('executable_price_verified') is False):continue
            line=_v55_fh_finite(rec.get(col))
            if not math.isfinite(line) or abs(line)>70:continue
            if source=='VERIFIED_PREKICK_SNAPSHOT' or key not in by:
                by[key]={'line':line,'source':source,'is_executable':False}
    return by,{'ambiguous_source_game_keys':len(ambiguous),
                'verified_prekick_reference_games':sum(v['source']=='VERIFIED_PREKICK_SNAPSHOT' for v in by.values()),
                'untimed_archive_reference_games':sum(v['source']=='UNTIMED_ARCHIVE_REFERENCE' for v in by.values()),
                'archive_orientation_certified':False,'bet_authority':0}


def v55_residual_cdf_calibration_payload(rows, predictions):
    """Distribution of ONLY previous out-of-fold score errors for future SHADOW."""
    import numpy as np
    xs=[_v55_fh_finite(r['margin'])-float(predictions[i])
        for i,r in enumerate(rows) if i<len(predictions) and int(r.get('season') or 0)<=2025 and
        math.isfinite(_v55_fh_finite(r.get('margin'))) and
        math.isfinite(_v55_fh_finite(predictions[i]))]
    if len(xs)<240:return None
    knots=np.quantile(np.asarray(xs,dtype=float),np.linspace(0.,1.,101))
    return {'method':'OOF_RESIDUAL_EMPIRICAL_QUANTILES_101_SHADOW',
            'quantiles':[round(float(x),6) for x in knots],
            'oof_residual_games':len(xs),'gaussian_shrink_weight':0.25,
            'original_quote_capture_certified':False,'bet_authority':0}


def v55_prior_year_residual_probability_research(rows, predictions, market_rows,
                                                   archived_reference_rows, *, min_prior=240):
    """Same-game score-vs-line Brier, with residual CDF trained on EARLIER seasons.

    Does not fit to same-year ATS labels, select orientation from outcomes, or
    claim archive as-of capture. Compared with Gaussian on identical games.
    """
    import bisect
    from statistics import pstdev
    refs,coverage=v55_research_spread_references(market_rows,archived_reference_rows)
    byseason=defaultdict(list)
    for i,r in enumerate(rows):
        if i>=len(predictions) or int(r.get('season') or 0)>2025:continue
        x=_v55_fh_finite(predictions[i]);y=_v55_fh_finite(r.get('margin'))
        if math.isfinite(x) and math.isfinite(y):
            byseason[int(r['season'])].append((str(r['game_id']),x,y,r))
    groups=defaultdict(list);prior=[];folds=[]
    for yr in sorted(byseason):
        current=byseason[yr]
        if len(prior)>=min_prior:
            residuals=sorted(prior)
            mu=sum(residuals)/len(residuals)
            sigma=pstdev(residuals)
            if sigma>0:
                n=len(residuals)
                graded=0
                for gid,pred,actual,_ in current:
                    ref=refs.get((yr,gid))
                    if ref is None:continue
                    line=float(ref['line']);t=-line-pred
                    norm=1-NormalDist(mu=mu,sigma=sigma).cdf(t)
                    # Laplace smoothing, then shrink to prior Gaussian forecast.
                    ecdf=(n-bisect.bisect_right(residuals,t)+0.5)/(n+1)
                    hybrid=0.75*ecdf+0.25*norm
                    grade=actual+line
                    if abs(grade)<1e-9:continue  # push is neither loss nor win
                    truth=1. if grade>0 else 0.
                    groups[ref['source']].append((yr,truth,norm,hybrid))
                    graded+=1
                folds.append({'season':yr,'earlier_oof_residual_games':n,'graded_spread_games':graded})
        # Only after evaluating the entire season can its residuals enter fit.
        prior.extend((actual-pred for _,pred,actual,_ in current))
    result={'status':'EXPLORATORY_CHRONOLOGICAL_RESIDUAL_CDF_PROBABILITY',
            'policy':'CALIBRATE_FROM_PRIOR_SEASONS_OOF_MARGIN_RESIDUALS_ONLY',
            'residual_calibration_folds':folds,'reference_coverage':coverage,
            'original_asof_feature_and_quote_vintage_certified':False,
            'uses_2026_results':False,'bet_authority':0}
    for src,recs in groups.items():
        n=len(recs)
        gauss=sum((a-p)**2 for _,a,p,_ in recs)/n
        emp=sum((a-p)**2 for _,a,_,p in recs)/n
        result[src]={'graded_games':n,'brier_gaussian':round(gauss,6),
            'brier_empirical_shrink':round(emp,6),
            'brier_improvement_gaussian_minus_empirical':round(gauss-emp,6),
            'by_season':[{'season':year,'games':sum(v[0]==year for v in recs)}
                         for year in sorted({v[0] for v in recs})],
            'pricing_certified':False,'source_orientation_certified':False}
    if not groups:result['hold']='NO_CROSS_SEASON_GRADED_SPREAD_REFERENCES'
    return result


def v55_expert_first_spread_research(rows, core_oof, combined_oof,
                                     market_rows, archived_reference_rows):
    """Independently originate on recorded directional firings, not CORE gates.

    Each unique canonical game counts once PER expert family; correlated
    families are not independent trials. A reconstructed signal is not a
    frozen/original bet observation. The archived spread sign is uncertified.
    """
    refs,coverage=v55_research_spread_references(market_rows,archived_reference_rows)
    results=defaultdict(list);pairs=defaultdict(list)
    for i,r in enumerate(rows):
        key=(int(r['season']),str(r['game_id']))
        if key[0]>2025:continue  # no 2026 settled results in retrospective research
        ref=refs.get(key)
        if ref is None:continue
        line=ref['line'];actual=float(r['margin'])+line
        if abs(actual)<1e-9:continue
        features=r.get('features') or {}
        cp=_v55_fh_finite(core_oof[i]) if i<len(core_oof) else float('nan')
        mp=_v55_fh_finite(combined_oof[i]) if i<len(combined_oof) else float('nan')
        directional_for_game=[]
        for fam in _V55_FH_FAMILIES:
            prefix='EVIDENCE_spreads_'+fam
            if _v55_fh_finite(features.get(prefix+'_RECORDED_FIRE'))!=1.:continue
            net=_v55_fh_finite(features.get(prefix+'_NET'))
            if not math.isfinite(net) or net==0:continue
            side='HOME' if net>0 else 'AWAY'
            directional_for_game.append((fam,side))
            expert_win=(actual>0) if side=='HOME' else (actual<0)
            core_side=('HOME' if cp+line>0 else 'AWAY') if math.isfinite(cp) else None
            combined_side=('HOME' if mp+line>0 else 'AWAY') if math.isfinite(mp) else None
            results[(ref['source'],fam)].append({'season':key[0],
                'expert_win':int(expert_win),'core_side':core_side,'combined_side':combined_side,
                'core_win':int((actual>0) if core_side=='HOME' else (actual<0)) if core_side else None,
                'expert_conflicts_core':core_side is not None and side!=core_side,
                'expert_conflicts_combined':combined_side is not None and side!=combined_side})
        # Fixed pairwise same-direction hypotheses; opposing directions veto.
        # Both families must have a recorded nonzero directional net.
        from itertools import combinations
        for (f1,s1),(f2,s2) in combinations(sorted(directional_for_game),2):
            tag=ref['source']+'__'+f1+'__'+f2
            pairs[tag].append({'season':key[0], 'agree':s1==s2,
                'win':int((actual>0) if s1=='HOME' else (actual<0)) if s1==s2 else None,
                'against_core':bool(core_side is not None and s1!=core_side) if s1==s2 else None})
    out={'status':'EXPLORATORY_EXPERT_FIRST_DIRECTIONAL_PAIRED_ABLATION',
         'reference_coverage':coverage,'family_observations_are_not_independent':True,
         'original_brain_firings_and_quote_vintage_certified':False,
         'uses_2026_results':False,'bet_authority':0,'families':{}}
    for (src,fam),sample in sorted(results.items()):
        n=len(sample);wins=sum(r['expert_win'] for r in sample)
        core=[r for r in sample if r['core_win'] is not None]
        disagreements=[r for r in sample if r['expert_conflicts_core']]
        out['families'][src+'__'+fam]={
            'graded_unique_game_family_pairs':n,'wins':wins,
            'directional_ats_win_rate':round(wins/n,6),
            'matched_core_games':len(core),
            'core_ats_rate_on_identical_games':round(sum(r['core_win'] for r in core)/len(core),6) if core else None,
            'core_disagreement_games':len(disagreements),
            'expert_win_rate_when_disagree_with_core':round(sum(r['expert_win'] for r in disagreements)/len(disagreements),6) if disagreements else None,
            'seasons':sorted({r['season'] for r in sample}),
            'research_sufficiency':'DESCRIPTIVE_ONLY_SMALL_SAMPLE' if n<100 else 'DESCRIPTIVE_ONLY_UNATTESTED_VINTAGE',
            'no_independent_bet_certification':True}
    out['same_side_pairwise_confluence']={}
    for name,items in sorted(pairs.items()):
        agree=[r for r in items if r['agree']]
        oppose=sum(not r['agree'] for r in items)
        n=len(agree);w=sum(r['win'] for r in agree)
        out['same_side_pairwise_confluence'][name]={
            'same_direction_games':n,'conflicting_direction_games':oppose,
            'recorded_wins':w,'recorded_losses':n-w,
            'ats_win_rate':round(w/n,6) if n else None,
            'core_disagreement_games':sum(bool(r['against_core']) for r in agree),
            'unverified_family_independence':True,
            'no_executable_roi_or_authority':True}
    return out


def v55_market_anchored_core_research(rows, core_oof, market_rows,
                                      archived_reference_rows, *, min_prior_games=240):
    """Prior-season-only market-vs-CORE weighting study. Never selects live weight.

    Archive is untimed; weights and findings are exploratory, not available
    for retrospective execution claims or live authority selection.
    """
    refs,cov=v55_research_spread_references(market_rows,archived_reference_rows)
    by_source=defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(rows):
        if i>=len(core_oof) or int(r.get('season') or 0)>2025:continue
        pred=_v55_fh_finite(core_oof[i]);ref=refs.get((int(r['season']),str(r['game_id'])))
        if ref is None or not math.isfinite(pred):continue
        by_source[ref['source']][int(r['season'])].append((pred,-ref['line'],float(r['margin'])))
    weights=(0.,0.25,0.5,0.75,1.)
    result={'status':'EXPLORATORY_MARKET_ANCHORED_CORE_NOT_DEPLOYED',
            'reference_coverage':cov,'weights_market_share':[float(v) for v in weights],
            'weight_selection':'EARLIER_SEASONS_ONLY_MINIMUM_240_GAMES',
            'fixed_original_quote_vintage_certified':False,'bet_authority':0,'by_source':{}}
    for src,seasons in sorted(by_source.items()):
        history=[];observed=[];folds=[]
        for yr in sorted(seasons):
            test=seasons[yr]
            if len(history)>=min_prior_games:
                errors={w:sum(abs((1-w)*c+w*m-y) for c,m,y in history)/len(history) for w in weights}
                # Fixed deterministic tie-break to favor the independent model.
                chosen=min(weights,key=lambda w:(errors[w],w))
                for c,m,y in test:observed.append((yr,abs(c-y),abs((1-chosen)*c+chosen*m-y),abs(m-y)))
                folds.append({'season':yr,'prior_quote_games':len(history),'test_games':len(test),
                    'selected_market_weight_from_prior_seasons':chosen})
            history.extend(test)
        if observed:
            n=len(observed)
            result['by_source'][src]={'tested_games':n,'season_forward_folds':folds,
                'core_oof_mae':round(sum(r[1] for r in observed)/n,6),
                'market_anchored_oof_mae':round(sum(r[2] for r in observed)/n,6),
                'market_reference_mae':round(sum(r[3] for r in observed)/n,6),
                'not_usable_to_certify_executable_betting_edges':True}
        else:result['by_source'][src]={'status':'HOLD_NO_PRIOR_SEASON_REFERENCE_FOLD',
                                        'reference_game_seasons':sorted(seasons)}
    return result


def v55_fit_independent_score_stack(rows, base_core, base_stat, *, min_train=240, min_test=30):
    """Season-forward CORE/STAT margin OOF stack with OPTIONAL expert evidence.

    OOF CORE/STAT values are produced by earlier-season base models. For each
    test season the stack sees only earlier years of those base OOF rows.
    Retrospectively reconstructed expert occurrences are not pregame capture
    certificates. Market Rich missingness does not veto a canonical game.
    """
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error,mean_squared_error
    core=np.asarray(base_core,dtype=float);stat=np.asarray(base_stat,dtype=float)
    if len(core)!=len(rows) or len(stat)!=len(rows):
        raise ValueError('V55_STACK_INPUT_LENGTH_MISMATCH')
    # Use SPREAD expert evidence only for the spread/margin stack, never totals
    # or H2H evidence as a disguised independent ATS validation vote.
    family_fields=[]
    for fam in _V55_FH_FAMILIES:
        family_fields += ['EVIDENCE_spreads_'+fam+suffix for suffix in (
            '_NET','_LOG_FIRE_IMBALANCE','_LOG_FIRE_VOLUME','_RECORDED_FIRE','_OPPOSING_FIRE')]
    fields=['STACK_CORE_MARGIN_OOF','STACK_STAT_MARGIN_OOF','STACK_CORE_STAT_DIFFERENCE',
            'MARKET_RICH_HIST_PRESENT']+family_fields+list(ML_HIST_MARKET_FIELDS)
    X=np.full((len(rows),len(fields)),np.nan,dtype=float)
    years=np.asarray([int(r['season']) for r in rows],dtype=int)
    y=np.asarray([_v55_fh_finite(r.get('margin')) for r in rows],dtype=float)
    by_source=Counter();valid=np.isfinite(core)&np.isfinite(stat)&np.isfinite(y)
    for i,r in enumerate(rows):
        if not valid[i]:continue
        feat=r.get('features',{})
        payload={'STACK_CORE_MARGIN_OOF':float(core[i]),
                 'STACK_STAT_MARGIN_OOF':float(stat[i]),
                 'STACK_CORE_STAT_DIFFERENCE':float(core[i]-stat[i]),
                 'MARKET_RICH_HIST_PRESENT':float(feat.get('MARKET_RICH_HIST_PRESENT')==1.)}
        for fam in _V55_FH_FAMILIES:
            prefix='EVIDENCE_spreads_'+fam
            present=_v55_fh_finite(feat.get(prefix+'_RECORDED_FIRE'))==1.
            payload[prefix+'_RECORDED_FIRE']=float(present)
            payload[prefix+'_OPPOSING_FIRE']=_v55_fh_finite(feat.get(prefix+'_OPPOSING_FIRE')) if present else float('nan')
            for suffix in ('_NET','_LOG_FIRE_IMBALANCE','_LOG_FIRE_VOLUME'):
                payload[prefix+suffix]=_v55_fh_finite(feat.get(prefix+suffix)) if present else float('nan')
            if present:by_source[fam+'_RECORDED_FIRING_GAMES']+=1
        for f in ML_HIST_MARKET_FIELDS:
            payload[f]=_v55_fh_finite(feat.get(f)) if payload['MARKET_RICH_HIST_PRESENT']==1. else float('nan')
        by_source['MARKET_RICH_SNAPSHOT_GAMES']+=int(payload['MARKET_RICH_HIST_PRESENT'])
        X[i]=[_v55_fh_finite(payload.get(f)) for f in fields]
    preds=np.full(len(rows),np.nan);folds=[];earlier_residuals=[];cal=[]
    for yr in sorted(set(years)):
        train=np.where(valid & (years<yr))[0]
        test=np.where(valid & (years==yr))[0]
        if len(train)<min_train or len(test)<min_test:continue
        # Never use this or later seasons' base OOF scores for training.
        m=HistGradientBoostingRegressor(max_iter=90,learning_rate=.05,max_leaf_nodes=9,
            min_samples_leaf=55,l2_regularization=8.,random_state=20261109)
        m.fit(X[train],y[train]);preds[test]=m.predict(X[test])
        if len(earlier_residuals)>=min_train:
            sigma=float(np.std(earlier_residuals,ddof=1))
            if sigma>0:cal.append({'season':int(yr),'prior_oof_games':len(earlier_residuals),
                                   'sigma_from_earlier_seasons':round(sigma,6),
                                   'empirical_68pct_interval_coverage':round(float(np.mean(abs(y[test]-preds[test])<=sigma)),6)})
        folds.append({'season':int(yr),'train_prior_oof_games':len(train),'test_games':len(test)})
        earlier_residuals.extend((y[test]-preds[test]).tolist())
    tested=np.isfinite(preds)
    report={'status':'EXPANDING_SEASON_INDEPENDENT_CORE_STAT_STACK_SHADOW' if tested.any() else 'HOLD_STACK_NO_CHRONOLOGICAL_OOF',
        'training_games':int(valid.sum()),'oof_games':int(tested.sum()),'folds':folds,
        'calibration_folds':cal,'feature_fields':fields,'optional_family_coverage':dict(by_source),
        'source_missing_policy':'NO_RECOVERY_PRETENDS_ABSENT_EXPERT_FEED_IS_A_VERIFIED_NO_FIRE',
        'core_stat_prediction_policy':'EXACT_PRIOR_YEAR_OOF_PREDICTIONS_FOR_META_FIT',
        'current_price_training_required':False,'market_rich_required':False,
        'original_expert_capture_certified':False,'source_vintage_certified':False,
        'forward_eligible':False,'bet_authority':0}
    fitted=None
    if tested.any():
        report['oof_mae']=round(float(mean_absolute_error(y[tested],preds[tested])),6)
        report['oof_rmse']=round(float(mean_squared_error(y[tested],preds[tested])**.5),6)
        if len(earlier_residuals)>1:
            sigma=float(np.std(earlier_residuals,ddof=1))
            m=HistGradientBoostingRegressor(max_iter=90,learning_rate=.05,max_leaf_nodes=9,
                min_samples_leaf=55,l2_regularization=8.,random_state=20261109)
            m.fit(X[valid],y[valid])
            fitted={'model':m,'features':fields,'source':'INDEPENDENT_OOF_STACK_OPTIONAL_BRAINS_V1',
                'prediction_target':'HOME_SCORE_MINUS_AWAY_SCORE',
                'residual_sigma':round(sigma,6),
                'forward_eligible':False,'feature_vintage_certified':False,
                'family_evidence_capture_certified':False,'bet_authority':0}
    return preds,report,fitted


def _v55_r11_recipe_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False,default=str).encode()).hexdigest()



def v55_r23_verify_core_stat_fold_matrices(historical_rows, manifest):
    """Read-only exact reconstruction of R11's CORE/STAT training matrices.

    Compares the original train ID and matrix hashes and test membership. It
    cannot certify vintage merely because a current archive matches a hash.
    No estimator is constructed or fitted; no new test folds are selected.
    """
    import numpy as np
    if any(not 2013<=int(r['season'])<=2025 for r in historical_rows):raise ValueError('R23_NONHISTORICAL_MATRIX')
    rows,coverage=_v55_fh_prepare_rows(historical_rows,[],{})
    years=np.asarray([r['season'] for r in rows],int)
    if any(y<2013 or y>2025 for y in years):raise ValueError('R23_NONHISTORICAL_MATRIX')
    if len({(r['season'],r['game_id']) for r in rows})!=len(rows):raise ValueError('R23_DUPLICATE_MATRIX_GAME')
    results={}; models=(manifest.get('full_history_score_research') or {}).get('models') or {}
    for fam in ('CORE','STAT'):
        for target in ('margin','total'):
            name=f'FULL_{fam}_{target}'; meta=models.get(name) or {}; recipe=meta.get('recipe') or {};cols=recipe.get('features') or []
            if not cols or any(not c.startswith('CFBD_DIFF_') or not c.endswith('_Prior') for c in cols) or _v55_r11_recipe_digest(recipe)!=meta.get('recipe_sha256'):
                results[name]={'status':'HOLD_ORIGINAL_RECIPE_NOT_VERIFIED'};continue
            X=np.asarray([[_v55_fh_finite(r['features'].get(c)) for c in cols] for r in rows],float)
            y=np.asarray([r[target] for r in rows],float);folds=[]
            for f in meta.get('folds') or []:
                sy=int(f['season']);tr=np.where(years<sy)[0];te=np.where(years==sy)[0]
                ids=_v55_r11_recipe_digest([[int(years[i]),str(rows[i]['game_id'])] for i in tr]);tids=_v55_r11_recipe_digest([[int(years[i]),str(rows[i]['game_id'])] for i in te]);mh=hashlib.sha256(X[tr].astype('<f8').tobytes()+y[tr].astype('<f8').tobytes()).hexdigest()
                checks={'train_ids':ids==f.get('train_ids_sha256'),'train_matrix':mh==f.get('train_matrix_sha256'),'test_ids':tids==f.get('test_ids_sha256'),'train_count':len(tr)==f.get('train_games'),'test_count':len(te)==f.get('test_games'),'earlier_train_seasons':bool(len(tr) and int(max(years[tr]))==f.get('train_end_season') and int(max(years[tr]))<sy)}
                folds.append({'season':sy,'checks':checks,'pass':all(checks.values()),'train_matrix_sha256':mh})
            results[name]={'status':'PASS_EXACT_ORIGINAL_FOLD_MATRICES' if folds and all(f['pass'] for f in folds) else 'HOLD_ORIGINAL_FOLD_MATRIX_DRIFT','folds':folds,'folds_matching':sum(f['pass'] for f in folds),'fold_count':len(folds)}
    return {'status':'R23_EXACT_FOLD_MATRIX_READBACK','models':results,'canonical_games':len(rows),'feature_vintage_inferred':False,'training_or_refit_performed':False,'bet_authority':0}


def v55_r25_reconstruct_cfbd_prior_cells(rows, requested):
    """Reconstruct raw per-game rolling averages with strict earlier calendar dates.

    Only unambiguous CFBD raw columns and paired game identities are eligible.
    No outcomes, model fitting or retrospective selection enter the calculation.
    This verifies arithmetic/chronology, not original publication timestamps or
    completeness of an independently unverified warehouse source.
    """
    import re
    from collections import defaultdict
    requested=sorted(set(requested)); grouped=defaultdict(list); pairs=defaultdict(dict); bad=set(); counts=Counter()
    fields=set().union(*(set(r) for r in rows)) if rows else set()
    recipes={}
    for f in requested:
        c=f.removeprefix('CFBD_DIFF_'); opp=c.startswith('CFBD_Opp_')
        base='CFBD_'+c[len('CFBD_Opp_'):] if opp else c
        m=re.fullmatch(r'CFBD_(Season|Recent3|Recent5)_(.+)_Prior',base)
        if not m:continue
        raw=m[2] if m[2].startswith('CFBD_') else 'CFBD_'+m[2]
        if raw not in fields:continue
        recipes[f]=(base,opp,raw,{'Season':None,'Recent3':3,'Recent5':5}[m[1]])
    for r in rows:
        try:
            y=int(r['Season']);g=str(int(r['Game_ID']));team=_canonical_name(r['Team_Key']);day=datetime.fromisoformat(str(r['Game_Date'])[:10]).date()
            if not 2013<=y<=2025 or not team:raise ValueError('bad identity')
        except (KeyError,TypeError,ValueError,OverflowError):counts['invalid_identity']+=1;continue
        k=(y,g); existing=pairs[k].get(team)
        if existing is not None:
            if digest(existing)!=digest(r):bad.add(k)
            continue
        pairs[k][team]=r;grouped[y,team].append((day,g,r))
    reconstructed={}; unavailable=set()
    specs=sorted({(base,raw,w) for base,_,raw,w in recipes.values()},key=lambda t:t[0])
    for (y,team),games in grouped.items():
        games.sort(key=lambda v:(v[0],v[1])); prior=[]
        for day,g,r in games:
            # Strictly earlier days; no same-day or future statistics.
            before=[v for d,v in prior if d<day]
            if (y,g) in bad or any(d==day for d,_ in prior):unavailable.add((y,g))
            for base,raw,w in specs:
                vals=[num(v.get(raw)) for v in (before if w is None else before[-w:])];vals=[v for v in vals if v is not None]
                reconstructed[y,g,team,base]=sum(vals)/len(vals) if vals else None
            prior.append((day,r))
    result={f:Counter() for f in requested}
    for (y,g),sides in pairs.items():
        if (y,g) in bad or (y,g) in unavailable or len(sides)!=2:counts['ambiguous_game']+=1;continue
        a,b=sorted(sides)
        for f,(base,opp,raw,w) in recipes.items():
            col=f.removeprefix('CFBD_DIFF_')
            for team,other in ((a,b),(b,a)):
                observed=num(sides[team].get(col)); expected=reconstructed.get((y,g,other if opp else team,base))
                if observed is None and expected is None:result[f]['both_missing']+=1
                elif observed is None or expected is None:result[f]['missing_mismatch']+=1
                elif math.isclose(observed,expected,rel_tol=1e-8,abs_tol=1e-9):result[f]['matched_finite']+=1
                else:result[f]['value_mismatch']+=1
    report={}
    for f in requested:
        c=result[f];status=('NO_RAW_RECIPE_COLUMN' if f not in recipes else 'MATCHED_STRICT_PRIOR_ARITHMETIC' if c['matched_finite'] and not c['missing_mismatch'] and not c['value_mismatch'] else 'HOLD_PRIOR_ARITHMETIC_MISMATCH_OR_EMPTY')
        report[f]={'status':status,'counts':dict(c),'raw_column':recipes[f][2] if f in recipes else None}
    return {'status':'R25_STRICT_PRIOR_ARITHMETIC_CHECK','fields':report,'source_rows':len(rows),'identity_holds':dict(counts),
            'matched_fields':sum(v['status']=='MATCHED_STRICT_PRIOR_ARITHMETIC' for v in report.values()),
            'historical_feature_vintage_certified':False,'original_loader_recipe_verified':False,'bet_authority':0}


def v55_r25_cfbd_prior_chronology_read(client, manifest):
    """Read existing CFBD warehouse only; compare against raw columns when present."""
    table='sharplogger.sharp_data.ncaaf_cfbd_archive_research_v1'
    cols=set(f.name for f in client.get_table(table).schema)
    requested=sorted({c for n,m in (manifest.get('full_history_score_research') or {}).get('models',{}).items()
                      if n in ('FULL_CORE_margin','FULL_CORE_total','FULL_STAT_margin','FULL_STAT_total') for c in (m.get('recipe') or {}).get('features',[])})
    import re
    select={'Season','Game_ID','Game_Date','Team_Key'}
    if not select<=cols:return {'status':'HOLD_R25_CHRONOLOGY_SOURCE_IDENTITY_COLUMNS_MISSING','source':table,'missing':sorted(select-cols),'bet_authority':0}
    for f in requested:
        c=f.removeprefix('CFBD_DIFF_');base='CFBD_'+c[len('CFBD_Opp_'):] if c.startswith('CFBD_Opp_') else c
        m=re.fullmatch(r'CFBD_(Season|Recent3|Recent5)_(.+)_Prior',base)
        if m:
            raw=m[2] if m[2].startswith('CFBD_') else 'CFBD_'+m[2]
            if raw in cols and c in cols:select.update((raw,c))
    if len(select)==4:return {'status':'HOLD_R25_RAW_GAME_STAT_COLUMNS_NOT_IN_ARCHIVE','source':table,'requested_features':len(requested),'bet_authority':0}
    sql='SELECT '+','.join('`'+c+'`' for c in sorted(select))+' FROM `'+table+'` WHERE SAFE_CAST(Season AS INT64) BETWEEN 2013 AND 2025'
    rows=[dict(r.items()) for r in client.query(sql).result(page_size=10000)]
    # Normalize dates and numeric values before duplicate comparison; no future data.
    rows=[{k:(str(v) if k=='Game_Date' else v if isinstance(v,(str,int,float,bool)) or v is None else str(v)) for k,v in r.items()} for r in rows]
    return dict(v55_r25_reconstruct_cfbd_prior_cells(rows,requested),source=table,raw_columns=sorted(select),
                qualification_limitation='WAREHOUSE_ARITHMETIC_ONLY__ORIGINAL_RAW_SOURCE_AND_LOADER_RECIPE_NOT_INDEPENDENTLY_ATTESTED')


_V55_R26_ADVANCED={'Off_PPA': ('offense.ppa', 'off_ppa'), 'Off_Success': ('offense.successRate', 'off_success_rate'), 'Off_Explosiveness': ('offense.explosiveness', 'off_explosiveness'), 'Off_LineYards': ('offense.lineYards', 'off_line_yds'), 'Off_StuffRate': ('offense.stuffRate', 'off_stuff_rate'), 'Off_PowerSuccess': ('offense.powerSuccess', 'off_power_success'), 'Off_Pass_PPA': ('offense.passingPlays.ppa', 'off_pass_ppa'), 'Off_Pass_Success': ('offense.passingPlays.successRate', 'off_pass_success_rate'), 'Off_Pass_Explosiveness': ('offense.passingPlays.explosiveness', 'off_pass_explosiveness'), 'Off_Rush_PPA': ('offense.rushingPlays.ppa', 'off_rush_ppa'), 'Off_Rush_Success': ('offense.rushingPlays.successRate', 'off_rush_success_rate'), 'Off_Rush_Explosiveness': ('offense.rushingPlays.explosiveness', 'off_rush_explosiveness'), 'Off_PassingDown_PPA': ('offense.passingDowns.ppa',), 'Off_PassingDown_Success': ('offense.passingDowns.successRate',), 'Off_PassingDown_Explosiveness': ('offense.passingDowns.explosiveness',), 'Off_StandardDown_PPA': ('offense.standardDowns.ppa',), 'Off_StandardDown_Success': ('offense.standardDowns.successRate',), 'Off_StandardDown_Explosiveness': ('offense.standardDowns.explosiveness',), 'Off_OpenFieldYards': ('offense.openFieldYards',), 'Off_SecondLevelYards': ('offense.secondLevelYards',), 'Off_TotalPPA': ('offense.totalPPA',), 'Off_Drives': ('offense.drives',), 'Off_Plays': ('offense.plays',), 'Def_PPA': ('defense.ppa', 'def_ppa'), 'Def_Success': ('defense.successRate', 'def_success_rate'), 'Def_Explosiveness': ('defense.explosiveness', 'def_explosiveness'), 'Def_LineYards': ('defense.lineYards', 'def_line_yds'), 'Def_StuffRate': ('defense.stuffRate', 'def_stuff_rate'), 'Def_PowerSuccess': ('defense.powerSuccess', 'def_power_success'), 'Def_Pass_PPA': ('defense.passingPlays.ppa', 'def_pass_ppa'), 'Def_Pass_Success': ('defense.passingPlays.successRate', 'def_pass_success_rate'), 'Def_Pass_Explosiveness': ('defense.passingPlays.explosiveness', 'def_pass_explosiveness'), 'Def_Rush_PPA': ('defense.rushingPlays.ppa', 'def_rush_ppa'), 'Def_Rush_Success': ('defense.rushingPlays.successRate', 'def_rush_success_rate'), 'Def_Rush_Explosiveness': ('defense.rushingPlays.explosiveness', 'def_rush_explosiveness'), 'Def_PassingDown_PPA': ('defense.passingDowns.ppa',), 'Def_PassingDown_Success': ('defense.passingDowns.successRate',), 'Def_PassingDown_Explosiveness': ('defense.passingDowns.explosiveness',), 'Def_StandardDown_PPA': ('defense.standardDowns.ppa',), 'Def_StandardDown_Success': ('defense.standardDowns.successRate',), 'Def_StandardDown_Explosiveness': ('defense.standardDowns.explosiveness',), 'Def_OpenFieldYards': ('defense.openFieldYards',), 'Def_SecondLevelYards': ('defense.secondLevelYards',), 'Def_TotalPPA': ('defense.totalPPA',), 'Def_Drives': ('defense.drives',), 'Def_Plays': ('defense.plays',)}

# R26: recovered historical CFBD source lane.  The R11 model recipes and the
# frozen atom evaluator below are intentionally unchanged.
_V55_R26_DATASET='sharplogger.sharp_data.'
_V55_R26_ARCHIVE=_V55_R26_DATASET+'ncaaf_cfbd_api_archive'
_V55_R26_BUILD=_V55_R26_DATASET+'ncaaf_cfbd_archive_research_build_20261019_232359'
_V55_R26_TARGET=_V55_R26_DATASET+'ncaaf_cfbd_archive_research_v1'
_V55_R26_QUOTES=_V55_R26_DATASET+'ncaaf_archive_market_provider_quotes_v1'
_V55_R26_NET={
    'CFBD_Season_Net_PPA_Prior':('CFBD_Season_Off_PPA_Prior','CFBD_Season_Def_PPA_Prior'),
    'CFBD_Recent3_Net_PPA_Prior':('CFBD_Recent3_Off_PPA_Prior','CFBD_Recent3_Def_PPA_Prior'),
    'CFBD_Season_Net_Success_Prior':('CFBD_Season_Off_Success_Prior','CFBD_Season_Def_Success_Prior'),
    'CFBD_Season_Net_Explosiveness_Prior':('CFBD_Season_Off_Explosiveness_Prior','CFBD_Season_Def_Explosiveness_Prior'),
}


def _v55_r26_game_key(y,g):
    if isinstance(y,bool) or isinstance(g,bool):raise ValueError('boolean identity')
    y=int(y);g=str(g).strip()
    if not 2013<=y<=2025 or not g.isdigit() or int(g)<=0:raise ValueError('historical identity')
    return y,str(int(g))


def _v55_r26_timestamp(v):
    try:
        t=datetime.fromisoformat(str(v).replace('Z','+00:00'))
        # BigQuery Game_Date is the UTC time standardized by the original
        # CFBD loader. Raw API kickoff strings must carry an actual offset.
        return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)
    except (TypeError,ValueError,OverflowError):return None


def _v55_r26_unique(index, key, value):
    # A later identical row must not resurrect an earlier conflict.
    if key not in index:index[key]=value
    elif index[key]!=value:index[key]=None


def _v55_r26_api_game_records(payload_rows):
    games={}; lines=defaultdict(list); advanced={}; holds=Counter(); coverage=Counter(); schedule_teams=defaultdict(set)
    for row in payload_rows:
        endpoint=row.get('Endpoint')
        if endpoint not in ('/games','/lines','/stats/game/advanced'):continue
        try:
            p=json.loads(row['Payload_JSON']) if isinstance(row['Payload_JSON'],str) else row['Payload_JSON']
            if not isinstance(p,dict):raise ValueError('not object')
            key=_v55_r26_game_key(p.get('season'),p.get('id') if endpoint in ('/games','/lines') else p.get('gameId'))
            if int(row['Season'])!=key[0]:raise ValueError('season mismatch')
        except (TypeError,ValueError,KeyError,OverflowError):holds['INVALID_API_PAYLOAD']+=1;continue
        coverage[f'{key[0]}|{endpoint}']+=1
        if endpoint=='/games':
            h=_canonical_name(p.get('homeTeam'));a=_canonical_name(p.get('awayTeam'));kick=clock(p.get('startDate'))
            hp,ap=num(p.get('homePoints')),num(p.get('awayPoints'))
            # Explicit completion plus integer final scores. Do not use
            # the existence of game metrics as a completion substitute.
            complete=p.get('completed') is True and all(v is not None and v>=0 and v==int(v) for v in (hp,ap))
            if not h or not a or h==a or not kick:holds['BAD_GAME_IDENTITY']+=1;continue
            v={'home':h,'away':a,'kick':kick.isoformat(),'completed':complete,'home_score':hp if complete else None,'away_score':ap if complete else None,
               'week':num(p.get('week')),'home_conf':p.get('homeConference') or '', 'away_conf':p.get('awayConference') or '',
               'home_class':p.get('homeClassification') or '', 'away_class':p.get('awayClassification') or '',
               'home_elo':num(p.get('homePregameElo')),'away_elo':num(p.get('awayPregameElo')),
               'neutral':p.get('neutralSite') if isinstance(p.get('neutralSite'),bool) else None,
               'conference_game':p.get('conferenceGame') if isinstance(p.get('conferenceGame'),bool) else None,
               'season_type':p.get('seasonType') if p.get('seasonType') in ('regular','postseason') else None}
            schedule_teams[key].update((h,a))
            if key not in games:games[key]=v
            elif games[key] is not None:
                old=games[key]
                essential=('home','away','kick','completed','home_score','away_score')
                if any(old[f]!=v[f] for f in essential):games[key]=None
                else:
                    # Static metadata revisions do not invalidate a verified
                    # final and kickoff. Conflicting optional inputs are held.
                    for f in v:
                        if f not in essential and old[f]!=v[f]:old[f]=None
        elif endpoint=='/lines':
            if not isinstance(p.get('lines'),list):holds['INVALID_LINES_LIST']+=1;continue
            lines[key].append(p)
        elif endpoint=='/stats/game/advanced':
            team=_canonical_name(p.get('team'));opp=_canonical_name(p.get('opponent'))
            if not team or not opp or team==opp:holds['BAD_ADVANCED_IDENTITY']+=1;continue
            def val(path):
                cur=p
                for part in path.split('.'):
                    if not isinstance(cur,dict):return None
                    cur=cur.get(part)
                return num(cur)
            # The mapping below is copied from standardize_advanced in the
            # recovered warehouse loader, not inferred from column prefixes.
            vals={dest:next((x for src in paths if (x:=val(src)) is not None),None) for dest,paths in _V55_R26_ADVANCED.items()}
            _v55_r26_unique(advanced,(*key,team),(opp,vals))
    holds['CONFLICTING_GAME_KEYS']=sum(v is None for v in games.values())
    holds['CONFLICTING_ADVANCED_KEYS']=sum(v is None for v in advanced.values())
    # Preserve affected teams, rather than withholding an entire season for
    # one conflict. Raw games with unknown identities are still reported.
    conflict_teams=sorted({(k[0],t) for k,v in games.items() if v is None for t in schedule_teams[k]})
    return games,lines,advanced,{'api_rows_by_season_endpoint':dict(coverage),'holds':dict(holds),'conflicting_schedule_team_keys':conflict_teams}


def _v55_r26_stage1_matches(games, canonical):
    if canonical is None:return set()
    _, cg,_, teams,_=_checked_canonical(*canonical)
    matches=set()
    for k,g in games.items():
        if not g or not g['completed'] or k not in cg or cg[k].get('role_verification_status')!='HOME_AWAY_VERIFIED':continue
        ss=teams[k]
        if len(ss)!=2:continue
        sides={}
        for name,r in ss.items():
            role=str(r.get('is_home_verified')).strip()
            if role not in ('0','1') or role in sides:break
            sides[role]=(name,r)
        if set(sides)!= {'0','1'}:continue
        h,hr=sides['1'];a,ar=sides['0']
        aliases=lambda n,r:{_canonical_name(v) for v in (n,r.get('source_team_label'),r.get('cfbd_team_key')) if v}
        if (g['home'] not in aliases(h,hr) or g['away'] not in aliases(a,ar) or
            g['home'] in aliases(a,ar) or g['away'] in aliases(h,hr) or
            g['kick'][:10]!=str(cg[k].get('game_date') or '')[:10] or
            num(hr.get('team_score'))!=g['home_score'] or num(ar.get('team_score'))!=g['away_score'] or
            num(hr.get('opponent_score'))!=g['away_score'] or num(ar.get('opponent_score'))!=g['home_score']):continue
        matches.add(k)
    return matches


def _v55_r26_formatted_spread_matches(line,formatted,home,away):
    import re
    x=num(line)
    if x is None or not -100<=x<=100:return False
    f=str(formatted or '').strip()
    if x==0:
        if f.lower() in ('pk','pick','pickem',"pick'em",'pick em','0','0.0'):return True
        z=re.fullmatch(r'(.+?)\s+[-+]?0(?:\.0+)?',f)
        return bool(z and _canonical_name(z[1]) in (home,away))
    m=re.fullmatch(r'(.+?)\s+([+-]?\d+(?:\.\d+)?)',f)
    if not m:return False
    return _canonical_name(m[1])==(home if x<0 else away) and num(m[2])==-abs(x)


def _v55_r26_market_reference_rows(provider_rows, games, api_lines, stage1_matches):
    """Exact archived provider contents + raw /lines and /games reconciliation.

    Output is a retrospective reference ledger, NOT a prekick observation or
    historical executable price. No timestamp is synthesized. A provider's
    conflict is excluded; deterministic median-low uses an actual observed line.
    """
    import statistics
    raw=defaultdict(set); checked=defaultdict(set); holds=Counter(); counts=Counter(); metadata={}
    fields=(('spread_quoted','spread'),('total_quoted','overUnder'),('spread_open','spreadOpen'),('total_open','overUnderOpen'))
    for k,records in api_lines.items():
        g=games.get(k)
        if not g or not g['completed']:continue
        for p in records:
            if (_canonical_name(p.get('homeTeam'))!=g['home'] or _canonical_name(p.get('awayTeam'))!=g['away'] or
                clock(p.get('startDate'))!=clock(g['kick']) or num(p.get('homeScore'))!=g['home_score'] or num(p.get('awayScore'))!=g['away_score']):
                holds['API_LINES_GAME_IDENTITY_OR_SCORE_MISMATCH']+=1;continue
            for item in p['lines']:
                if not isinstance(item,dict):continue
                book=str(item.get('provider') or '').strip().lower()
                if not book:continue
                oriented=_v55_r26_formatted_spread_matches(item.get('spread'),item.get('formattedSpread'),g['home'],g['away'])
                for field,src in fields:
                    value=num(item.get(src));bounds=(-100,100) if field.startswith('spread') else (1,150)
                    if value is None or not bounds[0]<=value<=bounds[1]:continue
                    # A spread opener uses the same provider's documented home
                    # convention, verified on its associated formatted spread.
                    if field.startswith('spread') and not oriented:holds['FORMATTED_SPREAD_ORIENTATION_UNVERIFIED']+=1;continue
                    raw[(*k,book,field)].add(value)
    provider_values=defaultdict(set)
    for r in provider_rows:
        try:k=_v55_r26_game_key(r['season'],r['game_id'])
        except (ValueError,TypeError,KeyError):holds['BAD_PROVIDER_IDENTITY']+=1;continue
        counts[f'{k[0]}|provider_rows']+=1
        g=games.get(k);book=str(r.get('provider') or '').strip().lower()
        if not g or not g['completed'] or not book or r.get('source_endpoint')!='/lines' or _canonical_name(r.get('home_team'))!=g['home'] or _canonical_name(r.get('away_team'))!=g['away']:
            holds['PROVIDER_GAME_IDENTITY_OR_SOURCE_MISMATCH']+=1;continue
        for field,_ in fields:
            v=num(r.get(field))
            if v is not None:provider_values[(*k,book,field)].add(v)
    for key,values in provider_values.items():
        api=raw.get(key,set())
        if len(values)!=1 or len(api)!=1 or values!=api:
            holds['PROVIDER_REFERENCE_CONFLICT_OR_NO_EXACT_RAW_MATCH']+=1;continue
        k=key[:2];field=key[3];book=key[2]
        checked[(*k,field)].add((book,next(iter(values))))
    refs=defaultdict(dict); provider_ledger=[]
    for key,values in sorted(checked.items()):
        k=key[:2];field=key[2]; ordered=sorted(values); numeric=sorted(v for _,v in ordered)
        limit=7 if field.startswith('spread') else 10
        if numeric[-1]-numeric[0]>limit:holds['CROSS_PROVIDER_DISPERSION']+=1;continue
        representative=float(statistics.median_low(numeric))
        refs[k][field]=representative
        counts[f'{k[0]}|{field}']+=1
        if k in stage1_matches:counts[f'{k[0]}|stage1_{field}']+=1
        provider_ledger.append({'season':k[0],'game_id':k[1],'field':field,'line':representative,'provider_values':ordered,
                                'stage1_identity_and_final_match':k in stage1_matches,'pregame_timestamp_verified':False,'executable_price_verified':False})
    return dict(refs),provider_ledger,{'status':'R26_CONTENT_MATCHED_ARCHIVED_REFERENCE_RESEARCH' if provider_ledger else 'HOLD_R26_NO_CONTENT_MATCHED_REFERENCES',
       'by_season_field':dict(counts),'holds':dict(holds),'reference_policy':'RAW_CFBD_LINES_AND_PROVIDER_TABLE_EXACT_MATCH__ACTUAL_MEDIAN_LOW__NO_TIME_INFERENCE',
       'historical_roi_certified':False,'bet_authority':0}


def _v55_r26_side_rows(rows,games,metrics):
    result={};holds=Counter()
    for r in rows:
        try:k=_v55_r26_game_key(r['Season'],r['Game_ID'])
        except (ValueError,TypeError,KeyError):holds['BAD_SIDE_IDENTITY']+=1;continue
        g=games.get(k);team=_canonical_name(r.get('Team_Key'));opp=_canonical_name(r.get('Opponent_Key'));role=num(r.get('Is_Home'))
        if (not g or role not in (0,1) or team!=g['home' if role==1 else 'away'] or opp!=g['away' if role==1 else 'home'] or
            _v55_r26_timestamp(r.get('Game_Date'))!=clock(g['kick'])):
            holds['SIDE_GAME_ROLE_OR_KICKOFF_MISMATCH']+=1;continue
        vals={c:num(r.get(c)) for c in metrics}
        _v55_r26_unique(result,(*k,team),vals)
    holds['CONFLICTING_SIDE_KEYS']=sum(v is None for v in result.values())
    return result,dict(holds)


def _v55_r26_reconstruct_prior_state(games, raw, advanced, raw_metrics, *, conflict_teams=()):
    """Original finite-observation rolling semantics, strict prior completed games.

    Raw derived PBP game metrics from the historical build are separate from
    advanced endpoint payload metrics. Missing source rows hold that metric
    history rather than pretending that absent records are true nulls.
    """
    teams=defaultdict(list);invalid_teams={tuple(x) for x in conflict_teams}
    for (y,gid),g in games.items():
        if not g:continue
        for role in ('home','away'):teams[y,g[role]].append((clock(g['kick']),gid,g,role))
    states={};counts=Counter()
    for (y,team),fixtures in teams.items():
        fixtures.sort(key=lambda v:(v[0],v[1])); obs=defaultdict(list); sums=defaultdict(float); completed=[];bad=set();ambiguous=False;conf_count=0;conf_streak=0;conf_known=True
        if (y,team) in invalid_teams:counts['TEAM_SEASON_WITH_CONFLICTING_SCHEDULE_KEY']+=1
        for i,(kick,gid,g,role) in enumerate(fixtures):
            key=(y,gid,team);opp=g['away' if role=='home' else 'home'];current={}
            same_day=(i>0 and fixtures[i-1][0].date()==kick.date()) or (i+1<len(fixtures) and fixtures[i+1][0].date()==kick.date())
            if same_day:ambiguous=True
            # Unknown final / missing kickoff record is never treated as a
            # completed prior. Same-day games leave an explicit hold.
            if not ambiguous and (y,team) not in invalid_teams:
                current['CFBD_Games_Prior']=float(len(completed))
                if conf_known:
                    current['CFBD_Conference_Games_Prior']=float(conf_count)
                    current['CFBD_Conference_Game_Streak_Prior']=float(conf_streak)
                for metric in raw_metrics:
                    if metric in bad:continue
                    vals=obs[metric]
                    # Match the original loader: last N finite observations,
                    # NOT last N game rows followed by null removal.
                    for label,n in (('Season',None),('Recent3',3),('Recent5',5)):
                        q=vals if n is None else vals[-n:]
                        current[f'CFBD_{label}_{metric}_Prior']=(sums[metric]/len(q) if n is None else sum(q)/len(q)) if q else None
                for dest,(a,b) in _V55_R26_NET.items():
                    if a in current and b in current:current[dest]=current[a]-current[b] if current[a] is not None and current[b] is not None else None
                current['Team_Game_Number_Prior']=len(completed)
                if completed:
                    p=completed[-1];current.update(Prev_Points_For=p[1],Prev_Points_Against=p[2],Pregame_Prev_SU_Margin=p[1]-p[2],
                           Team_WinPct_Prior=sum(1 if q[1]>q[2] else .5 if q[1]==q[2] else 0 for q in completed)/len(completed),
                           Days_Since_Last_Game_System=(kick-p[0]).total_seconds()/86400.0)
            else:counts['AMBIGUOUS_CHRONOLOGY_SIDE']+=1
            states[key]=current
            if not g['completed']:
                # All rows are historical. A preceding unconfirmed final may
                # be a cancellation or an incomplete archive: fail closed.
                ambiguous=True;counts['UNCONFIRMED_PRIOR_GAME']+=1;continue
            rr=raw.get(key);aa=advanced.get(key)
            for metric in raw_metrics:
                if metric in _V55_R26_ADVANCED:
                    source=aa[1] if aa is not None and aa[0]==opp else None
                else:source=rr
                if source is None or metric not in source:bad.add(metric);continue
                value=source[metric]
                if value is not None:obs[metric].append(value);sums[metric]+=value
            pf=g['home_score' if role=='home' else 'away_score'];pa=g['away_score' if role=='home' else 'home_score']
            completed.append((kick,pf,pa))
            # Original loader uses same conference membership, not conferenceGame.
            hc,ac=g.get('home_conf'),g.get('away_conf')
            if hc is None or ac is None:conf_known=False
            elif hc and hc==ac:conf_count+=1;conf_streak+=1
            else:conf_streak=0
    return states,dict(counts)


def _v55_r26_compare_priors(target,states,games,requested,stage1_matches):
    results={f:Counter() for f in requested};matched_cells=defaultdict(dict);holds=Counter();by_year=defaultdict(Counter)
    for (y,gid,team),row in target.items():
        if row is None or (y,gid) not in stage1_matches:holds['TARGET_NOT_UNIQUE_STAGE1_MATCH']+=1;continue
        g=games[y,gid];opp=g['away'] if team==g['home'] else g['home'];own=states.get((y,gid,team),{});other=states.get((y,gid,opp),{})
        if own.get('CFBD_Games_Prior') is None or own.get('CFBD_Games_Prior')!=row.get('CFBD_Games_Prior'):
            holds['TEAM_COMPLETED_GAME_COUNT_PARITY_FAILED']+=1;continue
        for f in requested:
            c=f.removeprefix('CFBD_DIFF_');isopp=c.startswith('CFBD_Opp_');base='CFBD_'+c[len('CFBD_Opp_'):] if isopp else c
            src=other if isopp else own
            if c not in row or base not in src:results[f]['unavailable_source_or_recipe']+=1;continue
            # Opponent prior scope also has to reconcile its completed count.
            if isopp:
                opprow=target.get((y,gid,opp))
                if not opprow or src.get('CFBD_Games_Prior') is None or src['CFBD_Games_Prior']!=opprow.get('CFBD_Games_Prior'):
                    results[f]['opponent_count_mismatch']+=1;continue
            actual=row[c];expected=src[base]
            if actual is None and expected is None:results[f]['both_missing']+=1
            elif actual is None or expected is None:results[f]['missing_mismatch']+=1
            elif math.isclose(actual,expected,rel_tol=1e-8,abs_tol=1e-9):
                results[f]['matched_finite']+=1;matched_cells[y,gid,team][c]=actual;by_year[str(y)]['matched_finite']+=1
            else:results[f]['value_mismatch']+=1;by_year[str(y)]['value_mismatch']+=1
    report={}
    for f,c in results.items():
        report[f]={'counts':dict(c),'status':'MATCHED_AVAILABLE_ARITHMETIC' if c['matched_finite'] and not c['value_mismatch'] and not c['missing_mismatch'] else 'HOLD_MISMATCH_OR_NO_FINITE_COMPARISON'}
    return matched_cells,{'status':'R26_CONTENT_RECONSTRUCTED_PRIOR_ARITHMETIC','fields':report,'matched_fields_on_available_cells':sum(v['status']=='MATCHED_AVAILABLE_ARITHMETIC' for v in report.values()),
         'requested_features':len(requested),'target_side_count':len(target),'compared_finite_cells_by_season':{y:dict(c) for y,c in by_year.items()},'holds':dict(holds),
         'original_loader_source_sha256':'faf318285aed54065102f7da3973a68f9809f737b4e50eeb78931787f5752703',
         'all_model_inputs_reconstructed':False,'historical_feature_vintage_certified':False,'original_loader_recipe_verified':False,'bet_authority':0}



def v55_r26b_parse_recovered_lines(raw,entry):
    """Decode the original pinned recovery, never fabricate archive observations."""
    if hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError('R26B_RECOVERY_HASH_MISMATCH')
    payload=json.loads(raw)
    # Accept direct API list or a recognized single list wrapper. Unknown or
    # ambiguous envelopes hold rather than guess at the correct nested data.
    if isinstance(payload,dict):
        arrays=[payload[k] for k in ('data','games','payload','response','rows','lines','records') if isinstance(payload.get(k),list)]
        if len(arrays)!=1:raise ValueError('R26B_UNKNOWN_OR_AMBIGUOUS_RECOVERY_ENVELOPE')
        payload=arrays[0]
    if not isinstance(payload,list) or len(payload)!=entry['expected_games']:raise ValueError('R26B_UNEXPECTED_API_GAME_COUNT')
    keys=set();quoted=0;provider_rows=0;out=[]
    for p in payload:
        if not isinstance(p,dict) or not isinstance(p.get('lines'),list):raise ValueError('R26B_INVALID_GAME_PAYLOAD')
        key=_v55_r26_game_key(p.get('season'),p.get('id'))
        if key[0]!=entry['season'] or key in keys:raise ValueError('R26B_WRONG_SEASON_OR_DUPLICATE_GAME')
        keys.add(key)
        if any(not isinstance(x,dict) or not str(x.get('provider') or '').strip() for x in p['lines']):raise ValueError('R26B_INVALID_PROVIDER_PAYLOAD')
        quoted+=bool(p['lines']);provider_rows+=len(p['lines'])
        out.append({'Season':key[0],'Endpoint':'/lines','Payload_JSON':p,'Source_Tag':'CFBD_PINNED_2022_API_RECOVERY',
                    'Params_JSON':None,'Retrieved_At':None})
    if quoted!=entry['expected_quoted_games'] or provider_rows!=entry['expected_provider_rows']:raise ValueError('R26B_RECOVERY_PROVIDER_COUNT_MISMATCH')
    return out


def _v55_r26d_advanced_request(row):
    """Normalize only the explicit original full-season request contract."""
    try:
        params=row.get('Params_JSON')
        params=json.loads(params) if isinstance(params,str) else params
        if not isinstance(params,dict) or int(params.get('year'))!=int(row['Season']):return None
        # Other query parameters can change the population. Do not silently merge.
        if set(params)!={'year','seasonType','excludeGarbageTime'}:return None
        if str(params['seasonType']).lower()!='both':return None
        v=str(params['excludeGarbageTime']).lower()
        return v if v in ('true','false') else None
    except (TypeError,ValueError,KeyError):return None


def _v55_r26c_advanced_source_versions(api):
    groups=defaultdict(list)
    for row in api:
        if row.get('Endpoint')=='/stats/game/advanced':
            tag=str(row.get('Source_Tag') or 'UNRECORDED')
            req=_v55_r26d_advanced_request(row)
            groups[(tag,req or 'UNVERIFIED_REQUEST')].append(row)
    return groups


def _v55_r26c_compare_advanced_versions(groups,games,raw,raw_metrics,target,requested,stage1_matches,conflict_teams):
    reports={}; contract_rows=defaultdict(list)
    advanced_features=[f for f in requested if any(f.endswith('_'+m+'_Prior') for m in _V55_R26_ADVANCED) or f.endswith(('_Net_PPA_Prior','_Net_Success_Prior','_Net_Explosiveness_Prior'))]
    def compare(rows):
        _,_,advanced,audit=_v55_r26_api_game_records(rows)
        years={int(row['Season']) for row in rows}
        subset={k:v for k,v in games.items() if k[0] in years}
        states,_=_v55_r26_reconstruct_prior_state(subset,raw,advanced,set(_V55_R26_ADVANCED),conflict_teams=conflict_teams)
        _,comparison=_v55_r26_compare_priors({k:v for k,v in target.items() if k[0] in years},states,subset,advanced_features,stage1_matches)
        return {'seasons':sorted(years),'payload_rows':len(rows),'unique_advanced_keys':len(advanced),'conflicting_keys':audit['holds']['CONFLICTING_ADVANCED_KEYS'],'payload_sha256':digest(sorted(digest({'season':r['Season'],'payload':r['Payload_JSON'],'params':r.get('Params_JSON'),'retrieved':str(r.get('Retrieved_At'))}) for r in rows)), 'comparison':comparison}
    for (tag,req),rows in sorted(groups.items()):
        reports[tag+'|excludeGarbageTime='+req]={**compare(rows),'request_contract':req}
        if req in ('true','false'):contract_rows[req].extend(rows)
    contracts={req:compare(rows) for req,rows in sorted(contract_rows.items())}
    expected=contracts.get('true',{})
    return {'status':'R26D_ADVANCED_REQUEST_CONTRACT_RECONCILED','versions':reports,'request_contracts':contracts,
        'documented_original_loader_excludeGarbageTime':True,'documented_loader_available_seasons':expected.get('seasons',[]),
        'documented_loader_missing_seasons':sorted(set(range(2013,2026))-set(expected.get('seasons',[]))),
        'source_selected_from_target_agreement':False,'incompatible_request_populations_kept_separate':True,
        'production_inputs_changed':False,'original_recipe_certified':False}


def _v55_r26e_streak_defect(target,states,stage1_matches):
    """Original archived loader assigns final scalar st rather than streak array.
    Correct state is already calculated by R26D. Do not certify or replace frozen inputs.
    """
    count=Counter(); by_year=defaultdict(Counter)
    for k,row in target.items():
        if not row or k[:2] not in stage1_matches:continue
        a=row.get('CFBD_Conference_Games_Prior'); b=row.get('CFBD_Conference_Game_Streak_Prior')
        if a is None or b is None:continue
        count['observed']+=1;by_year[str(k[0])]['observed']+=1
        if b<0 or b>a or b!=int(b):count['impossible_stored_streak']+=1;by_year[str(k[0])]['impossible_stored_streak']+=1
        state=states.get(k,{})
        correct=state.get('CFBD_Conference_Game_Streak_Prior')
        if state.get('CFBD_Games_Prior')!=row.get('CFBD_Games_Prior') or correct is None:continue
        count['correct_formula_comparable']+=1
        count['correct_formula_matches' if correct==b else 'legacy_scalar_mismatch']+=1
    return {'status':'HOLD_LEGACY_CONFERENCE_STREAK_SCALAR_ASSIGNMENT','original_assignment':'x[CFBD_Conference_Game_Streak_Prior]=st (scalar), not streak (array)','observed_archived_loader_sha256':'dc6bc85e6b58d370df26fd31eb72ca6d36a9452e9a3df8b9181048b8bf3688b2',
            'counts':dict(count),'by_season':{k:dict(v) for k,v in by_year.items()},'correct_formula':'consecutive completed same-conference games prior to kickoff; reset after nonconference game',
            'frozen_training_values_preserved':True,'production_feature_parity_certified':False,'bet_authority':0}


def _v55_r26e_cell_fingerprints(matched):
    # Streaming digest by field/season, deterministic game/team traversal.
    # Avoid duplicating millions of matched cells in another in-memory list.
    groups={};counts=Counter()
    for (y,g,t),row in sorted(matched.items()):
        for field,value in sorted(row.items()):
            key=str(y)+'|'+field
            if key not in groups:groups[key]=hashlib.sha256()
            groups[key].update(json.dumps([str(g),t,value],separators=(',',':'),allow_nan=False).encode()+b'\n');counts[key]+=1
    return {k:{'count':counts[k],'sha256':h.hexdigest()} for k,h in sorted(groups.items())}


def _v55_r26e_corrected_priors(games,raw,advanced_groups,states,target,stage1_matches,conflict_teams):
    """Separate corrected research data; preserve pinned training values.
    No outcome-based choice between garbage-time populations. Only exact true contract.
    """
    exact=[r for (_,contract),rows in advanced_groups.items() if contract=='true' for r in rows]
    _,_,advanced,check=_v55_r26_api_game_records(exact)
    years={int(r['Season']) for r in exact}
    subset={k:v for k,v in games.items() if k[0] in years}
    corrected,_=_v55_r26_reconstruct_prior_state(subset,raw,advanced,set(_V55_R26_ADVANCED),conflict_teams=conflict_teams)
    streak='CFBD_Conference_Game_Streak_Prior';fields=sorted({f for row in corrected.values() for f in row if f.startswith(('CFBD_Season_','CFBD_Recent3_','CFBD_Recent5_'))})
    columns=[streak,*fields];out=[];counts=Counter()
    for k,row in sorted(target.items()):
        if not row or k[:2] not in stage1_matches:continue
        base=states.get(k,{});fixed=corrected.get(k,{})
        if base.get('CFBD_Games_Prior') is None or base['CFBD_Games_Prior']!=row.get('CFBD_Games_Prior'):continue
        values=[base.get(streak)]
        values.extend(fixed.get(f) if fixed.get('CFBD_Games_Prior')==row['CFBD_Games_Prior'] else None for f in fields)
        if all(v is None for v in values):continue
        out.append([k[0],k[1],k[2],*values]);counts[str(k[0])]+=1
    return {'schema':'R26E_CORRECTED_CFBD_PRIOR_RESEARCH_V1','identity_columns':['season','cfbd_game_id','team_key'],'feature_columns':columns,'rows':out,
            'rows_by_season':dict(counts),'advanced_request_contract':{'seasonType':'both','excludeGarbageTime':'true'},'advanced_seasons':sorted(years),
            'advanced_conflicting_keys':check['holds']['CONFLICTING_ADVANCED_KEYS'],'research_only':True,'original_vintage_certified':False,'production_inputs_modified':False,'uses_2026_outcomes':False,'bet_authority':0}


def v55_r26_read_historical_sources(client, manifest, canonical, *, recovered_api_rows=(), recovered_advanced_rows=()):
    requested=sorted({c for n,m in (manifest.get('full_history_score_research') or {}).get('models',{}).items()
                      if n in ('FULL_CORE_margin','FULL_CORE_total','FULL_STAT_margin','FULL_STAT_total') for c in (m.get('recipe') or {}).get('features',[])})
    if not requested:raise ValueError('R26_NO_ORIGINAL_MODEL_RECIPE_FEATURES')
    def read(table,fields,year='Season',extra=''):
        available={f.name for f in client.get_table(table).schema}
        if not set(fields)<=available:raise ValueError('R26_MISSING_SOURCE_COLUMNS:'+table+':'+','.join(sorted(set(fields)-available)))
        sql='SELECT '+','.join('`'+c+'`' for c in sorted(fields))+' FROM `'+table+'` WHERE SAFE_CAST(`'+year+'` AS INT64) BETWEEN 2013 AND 2025'+extra
        return [dict(r.items()) for r in client.query(sql).result(page_size=10000)]
    api=read(_V55_R26_ARCHIVE,{'Season','Endpoint','Payload_JSON','Source_Tag','Params_JSON','Retrieved_At'},extra=" AND Endpoint IN ('/games','/lines','/stats/game/advanced')")
    api.extend(recovered_api_rows)
    games,api_lines,advanced,api_audit=_v55_r26_api_game_records(api)
    api_audit['actual_source_tags']=dict(Counter(str(x.get('Source_Tag') or 'MISSING') for x in api))
    api_audit['retrieval_timestamp_is_not_original_market_observation']=True
    advanced_versions=_v55_r26c_advanced_source_versions(api)
    # New retrievals are a separate evidence population; never contaminate baseline.
    for row in recovered_advanced_rows:
        if _v55_r26d_advanced_request(row)!='true':raise ValueError('R26E_WRONG_ADVANCED_REQUEST')
    for key,rows in _v55_r26c_advanced_source_versions(recovered_advanced_rows).items():
        advanced_versions[key].extend(rows)
    del api
    stage1_matches=_v55_r26_stage1_matches(games,canonical)
    raw_cols={f.name for f in client.get_table(_V55_R26_BUILD).schema}
    target_cols={f.name for f in client.get_table(_V55_R26_TARGET).schema}
    idcols={'Season','Game_ID','Game_Date','Team_Key','Opponent_Key','Is_Home'}
    # Only raw game metric names explicitly used in the original loader's
    # rolling function, not any feature containing a suggestive substring.
    raw_metrics=set(['CFBD_Game_Def_Drives_Derived', 'CFBD_Game_Def_EarlyDown_PPA', 'CFBD_Game_Def_EarlyDown_Success', 'CFBD_Game_Def_Explosive20_Rate', 'CFBD_Game_Def_Field_Position', 'CFBD_Game_Def_PPA_Per_Drive', 'CFBD_Game_Def_PassingDown_PPA_Derived', 'CFBD_Game_Def_PassingDown_Success_Derived', 'CFBD_Game_Def_Plays_Per_Drive', 'CFBD_Game_Def_Sack_Rate', 'CFBD_Game_Def_Scoring_Opportunity_Rate', 'CFBD_Game_Def_StandardDown_PPA_Derived', 'CFBD_Game_Def_StandardDown_Success_Derived', 'CFBD_Game_Def_Yards_Per_Drive', 'CFBD_Game_Off_Drives_Derived', 'CFBD_Game_Off_EarlyDown_PPA', 'CFBD_Game_Off_EarlyDown_Success', 'CFBD_Game_Off_Explosive20_Rate', 'CFBD_Game_Off_Field_Position', 'CFBD_Game_Off_PPA_Per_Drive', 'CFBD_Game_Off_PassingDown_PPA_Derived', 'CFBD_Game_Off_PassingDown_Success_Derived', 'CFBD_Game_Off_Plays_Per_Drive', 'CFBD_Game_Off_Sack_Rate', 'CFBD_Game_Off_Scoring_Opportunity_Rate', 'CFBD_Game_Off_StandardDown_PPA_Derived', 'CFBD_Game_Off_StandardDown_Success_Derived', 'CFBD_Game_Off_Yards_Per_Drive']) & raw_cols
    if not raw_metrics:raise ValueError('R26_NO_ACTUAL_RAW_GAME_METRIC_COLUMNS')
    targets=({f.removeprefix('CFBD_DIFF_') for f in requested}|{'CFBD_Games_Prior'}) & target_cols
    raw_source_rows=read(_V55_R26_BUILD,idcols|raw_metrics|({'CFBD_Source_Tag','CFBD_Leakage_Contract'} & raw_cols))
    raw_population={m:dict(Counter(str(x['Season']) for x in raw_source_rows if num(x.get(m)) is not None)) for m in sorted(raw_metrics)}
    raw_source_tags=dict(Counter(str(x.get('CFBD_Source_Tag') or 'MISSING') for x in raw_source_rows))
    raw,raw_audit=_v55_r26_side_rows(raw_source_rows,games,raw_metrics);del raw_source_rows
    target,target_audit=_v55_r26_side_rows(read(_V55_R26_TARGET,idcols|targets),games,targets)
    states,state_audit=_v55_r26_reconstruct_prior_state(games,raw,advanced,raw_metrics|set(_V55_R26_ADVANCED),conflict_teams=api_audit['conflicting_schedule_team_keys'])
    matched,chronology=_v55_r26_compare_priors(target,states,games,requested,stage1_matches)
    chronology['r26c_advanced_source_versions']=_v55_r26c_compare_advanced_versions(advanced_versions,games,raw,raw_metrics,target,requested,stage1_matches,api_audit['conflicting_schedule_team_keys'])
    chronology['r26e_conference_streak_defect']=_v55_r26e_streak_defect(target,states,stage1_matches)
    # Immutable per-cell content fingerprints for future exact regression checks.
    chronology['r26e_matched_cell_fingerprints']=_v55_r26e_cell_fingerprints(matched)
    corrected_priors=_v55_r26e_corrected_priors(games,raw,advanced_versions,states,target,stage1_matches,api_audit['conflicting_schedule_team_keys'])
    chronology.update(source=_V55_R26_TARGET,raw_game_metric_source=_V55_R26_BUILD,advanced_payload_source=_V55_R26_ARCHIVE,
                      raw_game_metric_columns=sorted(raw_metrics),raw_game_metric_finite_population_by_season=raw_population,raw_build_source_tags=raw_source_tags,raw_side_identity_holds=raw_audit,target_side_identity_holds=target_audit,state_holds=state_audit,
                      exact_stage1_games=len(stage1_matches),raw_side_rows=len(raw),advanced_side_rows=len(advanced))
    quotes=read(_V55_R26_QUOTES,{'season','game_id','home_team','away_team','provider','source_endpoint','spread_quoted','total_quoted','spread_open','total_open'},year='season')
    refs,ledger,market_audit=_v55_r26_market_reference_rows(quotes,games,api_lines,stage1_matches)
    return {'games':games,'states':states,'matched_cells':matched,'stage1_matches':stage1_matches,'references':refs,'provider_ledger':ledger,'r26e_corrected_priors':corrected_priors,
            'audit':{'api':api_audit,'chronology':chronology,'market':market_audit}}

# Explicitly reviewed atom input contracts from the frozen evaluator. Unknown
# atoms are held, never interpreted as false or substituted with similar names.
_V55_R26_ATOM_FIELDS={
 'HOME':('Is_Home',), 'ROAD':('Is_Home',),
 'EARLY_SEASON_WK1_4':('Week',),'MID_SEASON_WK5_9':('Week',),'LATE_SEASON_WK10_PLUS':('Week',),
 'FIRST_THREE_TEAM_GAMES':('Team_Game_Number_Prior',),'GAME_7_PLUS':('Team_Game_Number_Prior',),
 'SHORT_REST_6_OR_LESS':('Days_Since_Last_Game_System','Opp_Days_Since_Last_Game_System'),
 'REST_8_PLUS':('Days_Since_Last_Game_System','Opp_Days_Since_Last_Game_System'),
 'REST_ADV_2_PLUS':('Days_Since_Last_Game_System','Opp_Days_Since_Last_Game_System'),
 'REST_DISADV_2_PLUS':('Days_Since_Last_Game_System','Opp_Days_Since_Last_Game_System'),
 'OFF_SU_WIN':('Pregame_Prev_SU_Margin',),'OFF_SU_LOSS':('Pregame_Prev_SU_Margin',),
 'OFF_SHUTOUT_LOSS':('Prev_Points_For','Prev_Points_Against'),
 'OFF_SCORED_7_OR_LESS':('Prev_Points_For',),'OFF_SCORED_35_PLUS':('Prev_Points_For',),
 'OFF_ALLOWED_35_PLUS':('Prev_Points_Against',),'OFF_ALLOWED_42_PLUS':('Prev_Points_Against',),
 'VS_FCS':('Opponent_Subdivision',),
 'CFBD_ELO_ADV_75':('CFBD_Matchup_Elo_Adv',),'CFBD_ELO_ADV_125':('CFBD_Matchup_Elo_Adv',),'CFBD_ELO_DISADV_75':('CFBD_Matchup_Elo_Adv',),
 'CURRENT_DOG':('Opening_Spread',),'CURRENT_FAVORITE':('Opening_Spread',),
 'TOTAL_55_PLUS':('Opening_Total',),'TOTAL_58_PLUS':('Opening_Total',),
 'CFBD_POWER_SUCCESS_EDGE_10':('CFBD_Games_Prior','CFBD_Season_Off_PowerSuccess_Prior','CFBD_Opp_Season_Def_PowerSuccess_Prior'),
 'CFBD_STANDARD_DOWN_SUCCESS_EDGE_05':('CFBD_Games_Prior','CFBD_Season_Off_StandardDown_Success_Prior','CFBD_Opp_Season_Def_StandardDown_Success_Prior'),
 'CFBD_PASSING_DOWN_SUCCESS_EDGE_05':('CFBD_Games_Prior','CFBD_Season_Off_PassingDown_Success_Prior','CFBD_Opp_Season_Def_PassingDown_Success_Prior'),
 'CFBD_PASS_PPA_MATCHUP_EDGE_010':('CFBD_Games_Prior','CFBD_Season_Off_Pass_PPA_Prior','CFBD_Opp_Season_Def_Pass_PPA_Prior'),
 'CFBD_RUSH_PPA_MATCHUP_EDGE_010':('CFBD_Games_Prior','CFBD_Season_Off_Rush_PPA_Prior','CFBD_Opp_Season_Def_Rush_PPA_Prior'),
 'CFBD_FIELD_POSITION_ADV_5YDS':('CFBD_Games_Prior','CFBD_Season_CFBD_Game_Off_Field_Position_Prior','CFBD_Opp_Season_CFBD_Game_Off_Field_Position_Prior'),
 'CFBD_SACK_RATE_LOW_04':('CFBD_Games_Prior','CFBD_Season_CFBD_Game_Off_Sack_Rate_Prior'),
 'CFBD_SACK_RATE_ADV_03':('CFBD_Games_Prior','CFBD_Season_CFBD_Game_Off_Sack_Rate_Prior','CFBD_Opp_Season_CFBD_Game_Off_Sack_Rate_Prior'),
 'CFBD_EXPLOSIVE20_ADV_04':('CFBD_Games_Prior','CFBD_Season_CFBD_Game_Off_Explosive20_Rate_Prior','CFBD_Opp_Season_CFBD_Game_Off_Explosive20_Rate_Prior'),
 'CFBD_RECENT3_EARLY_DOWN_UP_08':('CFBD_Games_Prior','CFBD_Recent3_CFBD_Game_Off_EarlyDown_PPA_Prior','CFBD_Season_CFBD_Game_Off_EarlyDown_PPA_Prior'),
 'CFBD_RECENT3_EARLY_DOWN_DOWN_08':('CFBD_Games_Prior','CFBD_Recent3_CFBD_Game_Off_EarlyDown_PPA_Prior','CFBD_Season_CFBD_Game_Off_EarlyDown_PPA_Prior'),
 'CFBD_TEAM_PACE_70PLUS':('CFBD_Games_Prior','CFBD_Season_Off_Plays_Prior'),
 'CFBD_BOTH_PACE_65PLUS':('CFBD_Games_Prior','CFBD_Season_Off_Plays_Prior','CFBD_Opp_Season_Off_Plays_Prior'),
 'CFBD_BOTH_PACE_70PLUS':('CFBD_Games_Prior','CFBD_Season_Off_Plays_Prior','CFBD_Opp_Season_Off_Plays_Prior'),
}
for _n in (7,14,21,28):
    for _role in ('WIN','LOSS'):_V55_R26_ATOM_FIELDS[f'OFF_SU_{_role}_{_n}_PLUS']=('Pregame_Prev_SU_Margin',)
for _n in (3,4,5,6):_V55_R26_ATOM_FIELDS[f'TEAM_GAME_{_n}']=('Team_Game_Number_Prior',)
for _role in ('TEAM','OPP'):
    for _suffix in ('LE_400','LE_500','GE_600')+(('GE_500',) if _role=='OPP' else ()):
        _V55_R26_ATOM_FIELDS[f'{_role}_WINPCT_{_suffix}']=('Team_WinPct_Prior' if _role=='TEAM' else 'Opp_WinPct_Prior',)
for _a,_b in ((0,3),(3,7),(7,10),(10,14),(14,99)):
    for _role in ('DOG','FAV'):_V55_R26_ATOM_FIELDS[f'{_role}_{_a}_{_b}']=('Opening_Spread',)
for _label in ('6P5','7','8','9','10'):_V55_R26_ATOM_FIELDS[f'DOG_{_label}_PLUS']=('Opening_Spread',)
for _a,_b in ((0,45),(45,52),(52,60),(60,99)):_V55_R26_ATOM_FIELDS[f'TOTAL_{_a}_{_b}']=('Opening_Total',)
for _a in ('IMPLIED_TEAM_SCORE_LE_7','IMPLIED_TEAM_SCORE_LE_10','IMPLIED_TEAM_SCORE_LE_14','IMPLIED_OPP_SCORE_LE_7','IMPLIED_OPP_SCORE_LE_10','IMPLIED_OPP_SCORE_LE_14','SPREAD_TOTAL_RATIO_25P_PLUS','SPREAD_TOTAL_RATIO_35P_PLUS','BIG_FAVORITE_LOW_TOTAL','BIG_DOG_LOW_IMPLIED_SCORE','BIG_FAVORITE_LOW_IMPLIED_OPP'):
    _V55_R26_ATOM_FIELDS[_a]=('Opening_Spread','Opening_Total')
_V55_R26_MATCHUP={
 'CFBD_Matchup_Net_PPA_Adv':'CFBD_Season_Net_PPA_Prior','CFBD_Matchup_Net_Success_Adv':'CFBD_Season_Net_Success_Prior','CFBD_Matchup_Net_Explosiveness_Adv':'CFBD_Season_Net_Explosiveness_Prior',
 'CFBD_Matchup_EarlyDown_PPA_Adv':'CFBD_Season_CFBD_Game_Off_EarlyDown_PPA_Prior','CFBD_Matchup_PPA_Per_Drive_Adv':'CFBD_Season_CFBD_Game_Off_PPA_Per_Drive_Prior','CFBD_Matchup_Scoring_Opp_Rate_Adv':'CFBD_Season_CFBD_Game_Off_Scoring_Opportunity_Rate_Prior'}
for _a,_c in {'CFBD_NET_PPA_ADV_010':'CFBD_Matchup_Net_PPA_Adv','CFBD_NET_PPA_DISADV_010':'CFBD_Matchup_Net_PPA_Adv','CFBD_NET_SUCCESS_ADV_05':'CFBD_Matchup_Net_Success_Adv','CFBD_NET_SUCCESS_DISADV_05':'CFBD_Matchup_Net_Success_Adv','CFBD_NET_EXPLOSIVENESS_ADV_010':'CFBD_Matchup_Net_Explosiveness_Adv','CFBD_EARLY_DOWN_PPA_ADV_08':'CFBD_Matchup_EarlyDown_PPA_Adv','CFBD_EARLY_DOWN_PPA_DISADV_08':'CFBD_Matchup_EarlyDown_PPA_Adv','CFBD_PPA_PER_DRIVE_ADV_025':'CFBD_Matchup_PPA_Per_Drive_Adv','CFBD_SCORING_OPP_RATE_ADV_08':'CFBD_Matchup_Scoring_Opp_Rate_Adv'}.items():_V55_R26_ATOM_FIELDS[_a]=('CFBD_Games_Prior',_c)
for _a in ('CFBD_NET_PPA_POS_010','CFBD_NET_PPA_NEG_010'):_V55_R26_ATOM_FIELDS[_a]=('CFBD_Games_Prior','CFBD_Season_Net_PPA_Prior')
for _a in ('CFBD_RECENT3_NET_PPA_UP_08','CFBD_RECENT3_NET_PPA_DOWN_08'):_V55_R26_ATOM_FIELDS[_a]=('CFBD_Games_Prior','CFBD_Recent3_Net_PPA_Prior','CFBD_Season_Net_PPA_Prior')


def v55_r26_replay_frozen_rules(source,rules,evaluate_atoms):
    """Re-evaluate the existing frozen predicates, not discover new rules.

    Distinct research lane. Market-dependent predicates require the appropriate
    recorded opener; a later quote is never placed in Opening_* fields. All
    other rules may be graded at a content-matched quoted reference, without
    requiring an opener. No target outcomes enter the predicate frame.
    """
    import pandas as pd
    import numpy as np
    games=source['games'];states=source['states'];cells=source['matched_cells'];refs=source['references']
    keys=[];rows=[]
    for k in sorted(source['stage1_matches']):
        g=games[k];ref=refs.get(k,{})
        if not ref:continue
        hkey=(*k,g['home']);akey=(*k,g['away']);h=cells.get(hkey,{});a=cells.get(akey,{})
        row={**h,'Week':g['week'],'Is_Home':1. if g['neutral'] is False else None,
             'Opponent_Subdivision':str(g.get('away_class') or '').upper() if str(g.get('away_class') or '').upper() in ('FBS','FCS','II','III','II/III') else None,
             'Opening_Spread':ref.get('spread_open'),'Opening_Total':ref.get('total_open')}
        if g['home_elo'] is not None and g['away_elo'] is not None:row['CFBD_Matchup_Elo_Adv']=g['home_elo']-g['away_elo']
        for col in ('Team_Game_Number_Prior','Prev_Points_For','Prev_Points_Against','Pregame_Prev_SU_Margin','Team_WinPct_Prior','Days_Since_Last_Game_System'):
            if h.get('CFBD_Games_Prior') is not None:
                v=states.get(hkey,{}).get(col)
                # Live score producer does not emit the prior game-count field
                # for first games; preserve that missingness.
                if v is not None and h['CFBD_Games_Prior']>0:row[col]=v
        if a.get('CFBD_Games_Prior') is not None and a['CFBD_Games_Prior']>0:
            row['Opp_WinPct_Prior']=states.get(akey,{}).get('Team_WinPct_Prior')
            row['Opp_Days_Since_Last_Game_System']=states.get(akey,{}).get('Days_Since_Last_Game_System')
        for dest,base in _V55_R26_MATCHUP.items():
            opp='CFBD_Opp_'+base[len('CFBD_'):]
            if h.get(base) is not None and h.get(opp) is not None and a.get(base) is not None and math.isclose(h[opp],a[base],rel_tol=1e-8,abs_tol=1e-9):row[dest]=h[base]-a[base]
        keys.append(k);rows.append(row)
    histories={}; reports=[]
    if not rows:return histories,{'status':'HOLD_R26_NO_STAGE1_MATCHED_REFERENCE_GAMES','rules':[],'bet_authority':0}
    frame=pd.DataFrame(rows)
    for market in ('spreads','totals','h2h'):
        masks={x['name']:np.asarray(x['mask'],dtype=bool) for x in evaluate_atoms(frame,for_live=True,market=market,enforce_support_floor=False)}
        for rule in sorted((r for r in rules if r['market']==market),key=lambda r:r['rule_id']):
            origin=('SYSTEM_MINER',rule['rule_id'],market);atoms=rule['atoms'];history={};stat=defaultdict(Counter)
            unsupported=sorted(set(atoms)-_V55_R26_ATOM_FIELDS.keys())
            unavailable=sorted(set(atoms)-masks.keys())
            fields=sorted({f for atom in atoms for f in _V55_R26_ATOM_FIELDS.get(atom,())})
            if not unsupported and not unavailable and set(fields)<=set(frame.columns):
                ready=frame[fields].notna().all(axis=1).to_numpy();mask=np.logical_and.reduce([masks[a] for a in atoms]);
                for i,k in enumerate(keys):
                    stat[str(k[0])]['considered']+=1
                    if not ready[i]:stat[str(k[0])]['missing_input']+=1;continue
                    stat[str(k[0])]['evaluated']+=1
                    if not mask[i]:continue
                    stat[str(k[0])]['fired']+=1
                    on=rule['direction']=='PLAY_ON';g=games[k];ref=refs[k]
                    if market=='h2h':side='HOME' if on else 'AWAY';line=None
                    elif market=='spreads':
                        side='HOME' if on else 'AWAY';line=ref.get('spread_open' if 'Opening_Spread' in fields else 'spread_quoted')
                        if line is not None and not on:line=-line
                    else:side='OVER' if on else 'UNDER';line=ref.get('total_open' if 'Opening_Total' in fields else 'total_quoted')
                    result=grade(market,side,line,g['home_score'],g['away_score'])
                    if result is None:stat[str(k[0])]['missing_grade_line']+=1;continue
                    history[k]=(side,line,result);stat[str(k[0])][result]+=1
            histories[origin]=history
            reports.append({'family':origin[0],'system_id':origin[1],'market':market,'atoms':atoms,'required_fields':fields,
                'unsupported_atoms':unsupported,'unavailable_atoms':unavailable,'missing_fields':sorted(set(fields)-set(frame.columns)),
                'by_season':{y:dict(c) for y,c in stat.items()},'graded_games':len(history),
                'pre2022_graded_games':sum(y<2022 for y,_ in history),'opening_input_required':any(f.startswith('Opening_') for f in fields),
                'historical_selection_bias_certified':False,'bet_authority':0})
    return histories,{'status':'R26_FIXED_RULE_RETROSPECTIVE_REPLAY','rules':reports,'source_games':len(rows),
        'rules_with_graded_history':sum(bool(h) for h in histories.values()),'pre2022_spread_occurrences':sum(sum(y<2022 for y,_ in h) for o,h in histories.items() if o[2]=='spreads'),
        'new_discovery_or_refit':False,'uses_2026_outcomes':False,'research_only':True,'bet_authority':0}


def v55_r26_original_selection_records(files,rules):
    """Verify recorded counts and exact saved rule identities, not the missing
    rejected-hypothesis universe or independent freeze attestation."""
    windows=_csv_bytes(files['season_forward_windows_v5.csv']);frozen=_csv_bytes(files['season_forward_frozen_rules_v5.csv']);paths=_csv_bytes(files['new_full_history_paths_v5.csv'])
    # R26C: compare identities individually; one mismatched rule cannot erase
    # the original selection-window records for every other rule.
    saved={(r['market'],r['rule_id']):(r['direction'],tuple(sorted(r['condition_atoms'].split(' AND ')))) for r in paths}
    expected={(r['market'],r['rule_id']):(r['direction'],tuple(sorted(r['atoms']))) for r in rules}
    if len(paths)!=len(saved) or len(rules)!=len(expected):raise ValueError('R26C_DUPLICATE_RULE_IDENTITY')
    exact=sorted(k for k in expected if saved.get(k)==expected[k])
    mismatch=[{'market':k[0],'rule_id':k[1],'original':saved.get(k),'current':expected[k]} for k in sorted(expected) if k in saved and saved[k]!=expected[k]]
    current_only=sorted(set(expected)-set(saved)); original_only=sorted(set(saved)-set(expected))
    # An equivalent predicate under a different ID is an investigation lead,
    # not an automatic migration of historical evidence.
    by_predicate=defaultdict(list)
    for k,v in saved.items():by_predicate[(k[0],v)].append(k[1])
    aliases=[{'market':k[0],'current_id':k[1],'original_ids':by_predicate[(k[0],expected[k])]} for k in current_only if (k[0],expected[k]) in by_predicate]
    identity_report={'exact_rule_keys':[list(k) for k in exact],'definition_mismatches':mismatch,'current_only':[list(k) for k in current_only],'original_only':[list(k) for k in original_only],'predicate_alias_candidates':aliases,'automatic_alias_migration':False}
    selected=Counter((r['market'],int(r['test_season'])) for r in frozen)
    seen=set();records=[];counts=Counter()
    for w in windows:
        m=w['market'];y=int(w['test_season']);start=int(w['train_start_season']);end=int(w['train_end_season']);n=int(w['evaluated_candidate_conditions']);sel=int(w['selected_frozen_rules'])
        if (m,y) in seen or m not in MARKETS or not 2013<=start<=end<y<=2025 or not 0<=sel<=n or selected[m,y]!=sel or w['selection_uses_test_season_outcomes'].lower()!='false':raise ValueError('R26_ORIGINAL_WINDOW_RECORD_INCONSISTENT')
        seen.add((m,y));counts[m]+=n
        records.append({'market':m,'test_season':y,'train_start':start,'train_end':end,'evaluated':n,'selected':sel,'independently_certified':w['independently_certified'].lower()=='true'})
    if any(k not in seen for k in selected):raise ValueError('R26_FROZEN_WINDOW_NOT_RECORDED')
    decision_summary={}
    if 'retrospective_game_decision_ledger_v5.csv' in files:
        fkeys={(x['market'],int(x['test_season']),x['rule_id']):x for x in frozen}
        if len(fkeys)!=len(frozen):raise ValueError('R26_DUPLICATE_FROZEN_RULE_SEASON')
        observed=defaultdict(Counter);duplicates=set();seen_decisions=set();bad=Counter()
        for x in _csv_bytes(files['retrospective_game_decision_ledger_v5.csv']):
            key=(x['market'],int(x['test_season']),x['rule_id']);rule=fkeys.get(key)
            outcome=x['retrospective_rule_result'];side=x['rule_decision_side']
            ident=(*key,x['source_game_id'],side)
            if ident in seen_decisions:duplicates.add(ident)
            seen_decisions.add(ident)
            if (not rule or not 2013<=key[1]<=2025 or outcome not in ('WIN','LOSS','PUSH','UNKNOWN') or
                x['rule_selected_before_test_year'].lower()!='true' or x['direction']!=rule['direction']):bad['DECISION_NOT_LINKED_TO_FROZEN_WINDOW']+=1;continue
            expected_side=('OVER' if rule['direction']=='PLAY_ON' else 'UNDER') if key[0]=='totals' else ('HOME' if rule['direction']=='PLAY_ON' else 'AWAY')
            if side!=expected_side:bad['SAVED_DIRECTION_DIFFERS']+=1
            observed[key][outcome]+=1
        matched=0;mismatches=[]
        for key,x in fkeys.items():
            c=observed[key]
            if c['WIN']==int(x['test_wins']) and c['LOSS']==int(x['test_losses']) and c['PUSH']+c['UNKNOWN']==int(x['test_pushes_or_ungraded']):matched+=1
            else:mismatches.append(list(key))
        decision_summary={'frozen_window_grade_count_matches':matched,'frozen_window_count_mismatches':mismatches,'duplicate_game_rule_side_records':len(duplicates),'decision_link_holds':dict(bad),'game_rule_decisions':len(seen_decisions),'source_record_counts_only_not_canonical_regrading':True,'direction_comparison_policy':'SAVED_SELECTED_SIDE_VERSUS_CURRENT_HOME_PERSPECTIVE__REQUIRES_RECIPE_RECONCILIATION'}
    return {'status':('R26_RECORDED_SELECTION_SCOPE_AND_RULE_IDENTITIES_MATCHED' if saved==expected else 'R26C_SELECTION_SCOPE_RECOVERED_PARTIAL_RULE_LINKAGE'),'rule_identity_reconciliation':identity_report,'recorded_windows':records,'recorded_evaluations_by_market':dict(counts),'decision_ledger_reconciliation':decision_summary,
      'frozen_rule_season_records':len(frozen),'current_rules_exact_match':len(exact),'complete_original_discovery_universe_certified':False,
      'independent_selection_certified':False,'bet_authority':0}


def v55_r26e_away_anchor_replay(source,rules,evaluate_atoms):
    """Separate away-team perspective; never rewrite the current HOME contract."""
    import pandas as pd
    import numpy as np
    games=source['games'];states=source['states'];cells=source['matched_cells'];refs=source['references']
    keys=[];rows=[]
    for k in sorted(source['stage1_matches']):
        g=games[k];ref=refs.get(k,{})
        if not ref:continue
        ownkey=(*k,g['away']);oppkey=(*k,g['home']);own=cells.get(ownkey,{});opp=cells.get(oppkey,{})
        line=ref.get('spread_open')
        row={**own,'Week':g['week'],'Is_Home':0. if g['neutral'] is False else None,
             'Opponent_Subdivision':str(g.get('home_class') or '').upper() if str(g.get('home_class') or '').upper() in ('FBS','FCS','II','III','II/III') else None,
             'Opening_Spread':-line if line is not None else None,'Opening_Total':ref.get('total_open')}
        if g['away_elo'] is not None and g['home_elo'] is not None:row['CFBD_Matchup_Elo_Adv']=g['away_elo']-g['home_elo']
        if own.get('CFBD_Games_Prior',0)>0:
            for col in ('Team_Game_Number_Prior','Prev_Points_For','Prev_Points_Against','Pregame_Prev_SU_Margin','Team_WinPct_Prior','Days_Since_Last_Game_System'):
                v=states.get(ownkey,{}).get(col)
                if v is not None:row[col]=v
        if opp.get('CFBD_Games_Prior',0)>0:
            row['Opp_WinPct_Prior']=states.get(oppkey,{}).get('Team_WinPct_Prior')
            row['Opp_Days_Since_Last_Game_System']=states.get(oppkey,{}).get('Days_Since_Last_Game_System')
        for dest,base in _V55_R26_MATCHUP.items():
            mirror='CFBD_Opp_'+base[len('CFBD_'):]
            if own.get(base) is not None and own.get(mirror) is not None and opp.get(base) is not None and math.isclose(own[mirror],opp[base],rel_tol=1e-8,abs_tol=1e-9):row[dest]=own[base]-opp[base]
        keys.append(k);rows.append(row)
    if not rows:return {},{'status':'HOLD_NO_AWAY_ANCHOR_ROWS','evaluated_rules':0,'bet_authority':0}
    frame=pd.DataFrame(rows);fires={};ready_counts={}
    for market in ('spreads','h2h'):
        masks={x['name']:np.asarray(x['mask'],dtype=bool) for x in evaluate_atoms(frame,for_live=True,market=market,enforce_support_floor=False)}
        for r in rules:
            if r['market']!=market:continue
            atoms=r['atoms'];o=('SYSTEM_MINER',r['rule_id'],market)
            if not atoms or set(atoms)-_V55_R26_ATOM_FIELDS.keys() or set(atoms)-masks.keys():continue
            fields=sorted({f for atom in atoms for f in _V55_R26_ATOM_FIELDS[atom]})
            if not set(fields)<=set(frame.columns):continue
            ready=frame[fields].notna().all(axis=1).to_numpy();mask=np.logical_and.reduce([masks[a] for a in atoms])
            fires[o]={k for i,k in enumerate(keys) if ready[i] and mask[i]};ready_counts['|'.join(o)]=int(ready.sum())
    return fires,{'status':'R26E_AWAY_ANCHOR_FIXED_PREDICATES_EVALUATED','evaluated_rules':len(fires),'candidate_games':len(keys),'ready_counts':ready_counts,'away_anchor_firings':sum(map(len,fires.values())),
                  'historical_generator_attested':False,'current_home_contract_changed':False,'research_only':True,'bet_authority':0}


def v55_r26d_reconcile_original_decisions(files,rules,selection,source,canonical,replay,*,away_fires=None):
    """Exact native-id / canonical score / archived reference reconciliation.
    Original ledger side is preserved. A historical team-perspective selection
    differing from the current HOME recipe cannot become a current-rule result.
    """
    _,_,native,_,_=_checked_canonical(*canonical)
    exact={tuple(k) for k in selection.get('rule_identity_reconciliation',{}).get('exact_rule_keys',[])}
    byrule={(r['market'],r['rule_id']):r for r in rules}
    frozen={}
    for x in _csv_bytes(files['season_forward_frozen_rules_v5.csv']):
        k=(x['market'],x['rule_id'],int(x['test_season']))
        if k in frozen:raise ValueError('R26D_DUPLICATE_FROZEN_WINDOW')
        frozen[k]=x
    ref=defaultdict(set)
    for x in source['provider_ledger']:
        if x.get('stage1_identity_and_final_match') and x['field'] in ('spread_open','total_open'):
            ref[x['season'],x['game_id'],x['field']].update(v for _,v in x['provider_values'])
    reports=defaultdict(Counter); verified=defaultdict(dict); conflicted=defaultdict(set);away_verified=defaultdict(dict);away_conflicted=defaultdict(set)
    for x in _csv_bytes(files['retrospective_game_decision_ledger_v5.csv']):
        m,sid=x['market'],x['rule_id']; y=int(x['test_season']); o=('SYSTEM_MINER',sid,m); c=reports[o];c['original_rows']+=1
        archive_expected=('OVER' if x['direction']=='PLAY_ON' else 'UNDER') if m=='totals' else ('HOME' if x['direction']=='PLAY_ON' else 'AWAY')
        c['archive_perspective_aligned' if x['rule_decision_side']==archive_expected else 'archive_perspective_differs']+=1
        if (m,sid) not in exact:c['NO_EXACT_CURRENT_RULE_DEFINITION']+=1;continue
        r=byrule[m,sid]; f=frozen.get((m,sid,y)); side=x['rule_decision_side']; outcome=x['retrospective_rule_result']
        if not f or tuple(sorted(f['condition_atoms'].split(' AND ')))!=tuple(sorted(r['atoms'])) or f['direction']!=r['direction'] or x['direction']!=r['direction'] or not yes(x['rule_selected_before_test_year']):
            c['WINDOW_PREDICATE_OR_SELECTION_NOT_MATCHED']+=1;continue
        c['exact_window_definition']+=1
        expected=('OVER' if r['direction']=='PLAY_ON' else 'UNDER') if m=='totals' else ('HOME' if r['direction']=='PLAY_ON' else 'AWAY')
        same=side==expected
        c['current_home_perspective' if same else 'OPPOSITE_OR_DIFFERENT_PERSPECTIVE']+=1
        gid=native.get((y,x['source_game_id']));k=(y,gid);g=source['games'].get(k)
        if not gid or k not in source['stage1_matches'] or not g or str(x['kickoff_date_unverified'])[:10]!=g['kick'][:10]:c['CANONICAL_IDENTITY_OR_DATE_UNMATCHED']+=1;continue
        c['canonical_identity_matched']+=1
        line=num(x['archived_market_open_price_unverified'])
        if m=='h2h':line=None
        elif m=='totals':
            if line is None or line not in ref.get((*k,'total_open'),set()):c['ORIGINAL_TOTAL_OPEN_REFERENCE_UNMATCHED']+=1;continue
        elif m=='spreads':
            # Only use an independently corroborated original opening line.
            # The archived numeric value may be home- or selection-oriented.
            # Resolve using the actual provider line, never using the winner.
            if line is None or side not in ('HOME','AWAY'):c['ORIGINAL_SPREAD_REFERENCE_MISSING']+=1;continue
            options={line if side=='HOME' else -line,line}
            home={v for v in options if v in ref.get((*k,'spread_open'),set())}
            if len(home)!=1:c['ORIGINAL_SPREAD_ORIENTATION_AMBIGUOUS_OR_UNMATCHED']+=1;continue
            home_line=next(iter(home));line=home_line if side=='HOME' else -home_line
        if grade(m,side,line,g['home_score'],g['away_score'])!=outcome or outcome not in ('WIN','LOSS','PUSH'):
            c['ORIGINAL_GRADE_UNVERIFIED']+=1;continue
        c['original_grade_reconciled']+=1
        if not same:
            c['RECONCILED_DIFFERENT_PERSPECTIVE_NOT_TRANSFERRED']+=1
            if k in (away_fires or {}).get(o,set()) and m in ('spreads','h2h'):
                v=(side,line,outcome)
                if k in away_verified[o] or k in away_conflicted[o]:
                    away_verified[o].pop(k,None);away_conflicted[o].add(k);c['AWAY_ANCHOR_DUPLICATE_OCCURRENCE']+=1
                else:away_verified[o][k]=v;c['R26E_AWAY_ANCHOR_PREDICATE_AND_GRADE_MATCH']+=1
            continue
        v=(side,line,outcome)
        if replay.get(o,{}).get(k)!=v:c['CURRENT_PREDICATE_OR_LINE_NOT_EXACT_REPLAY_MATCH']+=1;continue
        c['current_replay_exact_match']+=1
        if k in verified[o] or k in conflicted[o]:
            verified[o].pop(k,None);conflicted[o].add(k);c['DUPLICATE_CANONICAL_OCCURRENCE']+=1;continue
        verified[o][k]=v
    summary=[{'family':o[0],'system_id':o[1],'market':o[2],'counts':dict(c),'reconciled_current_rule_games':len(verified.get(o,{}))} for o,c in sorted(reports.items())]
    total=Counter()
    for c in reports.values():total.update(c)
    return dict(verified),{'status':'R26D_ORIGINAL_DIRECTION_AND_REFERENCE_RECONCILED','totals':dict(total),'systems':summary,
        'historical_side_rewritten':False,'original_generator_recipe_verified':False,'selection_bias_certified':False,'r26e_away_anchor_verified_occurrences':{'|'.join(o):sorted([[y,g,*v] for (y,g),v in h.items()]) for o,h in away_verified.items() if h},'bet_authority':0}


def _v55_r11_score_recipe(name, cols, target, estimator, min_train, min_test):
    import ast, inspect, sklearn
    sources={fn.__name__:_v55_r11_recipe_digest(ast.dump(ast.parse(inspect.getsource(fn)),include_attributes=False))
             for fn in (_v55_fh_prepare_rows,_v55_fh_finite,fit_full_history,ml_cfbd_prior_training_rows)}
    return {'schema':'V55_SCORE_RECIPE_R11','model_name':name,'target':target,
            'features':list(cols),'estimator':type(estimator).__name__,
            'estimator_params':estimator.get_params(deep=False),'sklearn_version':sklearn.__version__,
            'implementation_sha256':sources,'fold_policy':'TRAIN_STRICTLY_EARLIER_SEASONS',
            'min_train':int(min_train),'min_test':int(min_test),'season_min':2013,'season_max':2025,
            'input_source':'CFBD_CANONICAL_PREGAME_PRIORS','missing_value_policy':'HGB_NATIVE_NAN',
            'direction_policy':'POINT_DIRECTION_AT_MARKET_REFERENCE'}


def fit_full_history(historical_rows,events,team_map,*,market_rows=None,context_by_game=None,
                     archived_reference_rows=None,min_train=240,min_test=30,
                     audit_rows=None,brain_audit_rows=None):
    """Expanding-season score regression plus earlier-OOF residual calibration.

    OOF residuals for season Y never use outcomes from season Y or later.
    The published forward residual scale is learned only from historical OOF.
    """
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error,mean_squared_error
    rows,coverage=_v55_fh_prepare_rows(historical_rows,events,team_map,market_rows=market_rows,context_by_game=context_by_game)
    from collections import Counter
    coverage['expert_nonzero_net_by_market_family']={}
    for mkt in ('spreads','h2h','totals'):
        for fam in _V55_FH_FAMILIES:
            col='EVIDENCE_'+mkt+'_'+fam+'_NET'
            coverage['expert_nonzero_net_by_market_family'][mkt+'_'+fam]=sum(
                _v55_fh_finite(r['features'].get(col))!=0 for r in rows if col in r['features'])
    coverage['seven_brain_spread_representation']=v55_seven_brain_representation_summary(rows)
    coverage['frozen_event_ingest_reconciliation']=_v55_frozen_event_ingest_diagnostics(events,team_map)
    report={'schema':_V55_FH_VERSION,'status':'HOLD_FULL_HISTORY_INSUFFICIENT','coverage':coverage,
            'models':{},'same_game_comparison':{},'seven_brain_policy':'CORE_STAT_MINER_BIG_AL_PATHI_PT_MARKET_RICH_FUSED_IN_COMBINED_ML',
            'historical_brain_capture_certified':False,'historical_feature_vintage_certified':False,
            'bet_authority':0,'live_scoring_authority':0}
    fitted={}
    if any(not 2013<=int(r['season'])<=2025 for r in rows):raise ValueError('R11_SCORE_TRAINING_NONHISTORICAL_SEASON')
    if len(rows)<min_train+min_test:return report,fitted
    prior=sorted({k for r in rows for k in r['features'] if k.startswith('CFBD_DIFF_')})
    stat=[k for k in prior if ('_Season_' in k or '_Recent3_' in k or '_Recent5_' in k) and ('_Off_' in k or '_Def_' in k)]
    if len(stat)<2:stat=prior[:]
    expert=sorted({k for r in rows for k in r['features'] if k.startswith('EVIDENCE_')})
    # Explicit per-family confluence and opposition features for the learned
    # combined model. The learner is free to assign zero value to any brain.
    # CORE/STAT are standalone independently trained views of prior CFBD data;
    # four other families are represented by unique frozen directional firings;
    # MARKET_RICH enters only through verified prekick historical snapshots.
    for item in rows:
        f=item['features']
        for mk in ('spreads','h2h','totals'):
            nets=[_v55_fh_finite(f.get('EVIDENCE_'+mk+'_'+fam+'_NET'))
                  for fam in _V55_FH_FAMILIES]
            f['CONFLUENCE_'+mk+'_SUPPORT_HOME']=float(sum(v>0 for v in nets))
            f['CONFLUENCE_'+mk+'_SUPPORT_AWAY']=float(sum(v<0 for v in nets))
            f['CONFLUENCE_'+mk+'_CONFLICT']=float(any(v>0 for v in nets) and any(v<0 for v in nets))
            f['CONFLUENCE_'+mk+'_INDEPENDENT_FAMILIES']=float(sum(v!=0 for v in nets))
    confluence=sorted({k for item in rows for k in item['features'] if k.startswith('CONFLUENCE_')})
    market_cols=list(ML_HIST_MARKET_FIELDS)+['MARKET_RICH_HIST_PRESENT']
    definitions={'CORE':prior,'STAT':stat,'COMBINED':prior+expert+confluence+market_cols}
    years=np.asarray([r['season'] for r in rows],int);allpred={}
    for target in _V55_FH_TARGETS:
        y=np.asarray([r[target] for r in rows],float)
        for brain,cols in definitions.items():
            if not cols:continue
            X=np.asarray([[_v55_fh_finite(r['features'].get(k)) for k in cols] for r in rows],float)
            pred=np.full(len(rows),np.nan);cal=[];folds=[];earlier_errors=[]
            name=f'FULL_{brain}_{target}'
            recipe_model=HistGradientBoostingRegressor(max_iter=90,learning_rate=.05,max_leaf_nodes=9,
                     min_samples_leaf=55,l2_regularization=8.0,random_state=20261109)
            recipe=_v55_r11_score_recipe(name,cols,_V55_FH_TARGETS[target],recipe_model,min_train,min_test)
            recipe_sha=_v55_r11_recipe_digest(recipe)
            for season in sorted(set(years)):
                train=np.where(years<season)[0];test=np.where(years==season)[0]
                if len(train)<min_train or len(test)<min_test:continue
                model=HistGradientBoostingRegressor(max_iter=90,learning_rate=.05,max_leaf_nodes=9,
                     min_samples_leaf=55,l2_regularization=8.0,random_state=20261109)
                model.fit(X[train],y[train]);p=model.predict(X[test]);pred[test]=p
                sigma=float(np.std(earlier_errors,ddof=1)) if len(earlier_errors)>=min_train else None
                # A calibration fold exists only once prior OOF residuals exist.
                if sigma is not None and sigma>0:
                    z=(y[test]-p)/sigma
                    cal.append({'season':int(season),'test_games':len(test),'earlier_oof_residuals':len(earlier_errors),
                                'sigma_before_season':round(sigma,6),'empirical_68pct_interval_coverage':round(float(np.mean(abs(z)<=1)),5)})
                folds.append({'season':int(season),'train_games':len(train),'test_games':len(test),
                    'train_end_season':int(max(years[train])),
                    'train_ids_sha256':_v55_r11_recipe_digest([[int(years[i]),str(rows[i]['game_id'])] for i in train]),
                    'test_ids_sha256':_v55_r11_recipe_digest([[int(years[i]),str(rows[i]['game_id'])] for i in test]),
                    'test_forecasts_sha256':_v55_r11_recipe_digest([[int(years[i]),str(rows[i]['game_id']),float(pred[i])] for i in test]),
                    'train_matrix_sha256':hashlib.sha256(X[train].astype('<f8').tobytes()+y[train].astype('<f8').tobytes()).hexdigest()})
                earlier_errors.extend((y[test]-p).tolist())
            valid=np.isfinite(pred);name=f'FULL_{brain}_{target}'
            info={'target':_V55_FH_TARGETS[target],'feature_count':len(cols),'training_games':len(rows),
                  'oof_games':int(valid.sum()),'folds':folds,'chronological_calibration_folds':cal,
                  'status':'EXPANDING_SEASON_SCORE_OOF' if valid.any() else 'HOLD_NO_OOF',
                  'oof_mae':round(float(mean_absolute_error(y[valid],pred[valid])),6) if valid.any() else None,
                  'oof_rmse':round(float(mean_squared_error(y[valid],pred[valid])**.5),6) if valid.any() else None,
                  'forward_residual_sigma':round(float(np.std(earlier_errors,ddof=1)),6) if len(earlier_errors)>1 else None,
                  'calibration_method':'EARLIER_SEASON_OOF_RESIDUAL_SIGMA_NORMAL_APPROX_SHADOW',
                  'original_feature_vintage_certified':False,'bet_authority':0}
            info['recipe']=recipe;info['recipe_sha256']=recipe_sha
            report['models'][name]=info;allpred[name]=pred
            if valid.any() and len(earlier_errors)>1:
                final=HistGradientBoostingRegressor(max_iter=90,learning_rate=.05,max_leaf_nodes=9,
                     min_samples_leaf=55,l2_regularization=8.0,random_state=20261109)
                final.fit(X,y)
                fitted[name]={'model':final,'features':cols,'source':_V55_FH_VERSION,
                    'prediction_target':_V55_FH_TARGETS[target], 'residual_sigma':info['forward_residual_sigma'],
                    'forward_eligible':False,'bet_authority':0,'feature_vintage_certified':False,
                    'family_evidence_capture_certified':False,
                    'seven_brain_combined_features':brain=='COMBINED','recipe':recipe,'recipe_sha256':recipe_sha}
        names=[f'FULL_{b}_{target}' for b in definitions]
        if all(n in allpred for n in names):
            mask=np.logical_and.reduce([np.isfinite(allpred[n]) for n in names]);paired=int(mask.sum())
            if paired:
                report['same_game_comparison'][target]={'games':paired,**{b+'_mae':round(float(mean_absolute_error(y[mask],allpred[f'FULL_{b}_{target}'][mask])),6) for b in definitions},
                    'fully_paired_out_of_season':True}
    # Independently stacked score research: train meta only on earlier-year
    # CORE and STAT OOF scores (not their overlapping raw CFBD feature matrix).
    # Retrospective reconstructed family events and optional historical Market
    # Rich stay explicit research-only features with unknown/absent coverage.
    core_margin=allpred.get('FULL_CORE_margin')
    stat_margin=allpred.get('FULL_STAT_margin')
    if core_margin is not None and stat_margin is not None:
        stack_pred,stack_report,stack_fitted=v55_fit_independent_score_stack(
            rows,core_margin,stat_margin,min_train=min_train,min_test=min_test)
        report['independent_core_stat_score_stack']=stack_report
        allpred['FULL_STACKED_margin']=stack_pred
        report['models']['FULL_STACKED_margin']={
            'target':'HOME_SCORE_MINUS_AWAY_SCORE','feature_count':len(stack_report['feature_fields']),
            'training_games':stack_report['training_games'],'oof_games':stack_report['oof_games'],
            'folds':stack_report['folds'],'oof_mae':stack_report.get('oof_mae'),
            'oof_rmse':stack_report.get('oof_rmse'),'forward_residual_sigma':
                stack_fitted.get('residual_sigma') if stack_fitted else None,
            'status':stack_report['status'],'original_feature_vintage_certified':False,
            'bet_authority':0}
        if stack_fitted:fitted['FULL_STACKED_margin']=stack_fitted
        paired_mask=np.isfinite(stack_pred)&np.isfinite(allpred['FULL_COMBINED_margin'])
        if paired_mask.any():
            ymargin=np.asarray([r['margin'] for r in rows],dtype=float)
            report['same_game_comparison']['stacked_margin']={
                'games':int(paired_mask.sum()),'fully_paired_out_of_season':True,
                'stacked_margin_mae':round(float(mean_absolute_error(ymargin[paired_mask],stack_pred[paired_mask])),6),
                'legacy_combined_margin_mae':round(float(mean_absolute_error(ymargin[paired_mask],allpred['FULL_COMBINED_margin'][paired_mask])),6),
                'core_margin_mae':round(float(mean_absolute_error(ymargin[paired_mask],core_margin[paired_mask])),6),
                'stat_margin_mae':round(float(mean_absolute_error(ymargin[paired_mask],stat_margin[paired_mask])),6)}
    else:
        report['independent_core_stat_score_stack']={'status':'HOLD_BASE_CORE_STAT_MARGIN_OOF_UNAVAILABLE',
                                                      'bet_authority':0}
    # Publish an exact per-game trace of every brain and four OOF scores.
    # This does not modify the learner's feature matrix or historical decisions.
    if brain_audit_rows is not None:
        trace_rows=v55_build_seven_brain_game_audit(rows,allpred)
        for rec in trace_rows:
            for brain in ('CORE','STAT','COMBINED'):
                for target in ('margin','total'):
                    name=f'FULL_{brain}_{target}';meta=report['models'].get(name,{})
                    fold=next((f for f in meta.get('folds',[]) if f['season']==rec['season']),None)
                    if rec.get(f'{brain.lower() if brain!="COMBINED" else "full_combined"}_{target}_oof') is not None and fold:
                        rec[name+'_recipe_sha256']=meta['recipe_sha256']
                        rec[name+'_train_end_season']=fold['train_end_season']
        brain_audit_rows.extend(trace_rows)
    coverage['seven_brain_oof_margin_coverage']={name:int(np.isfinite(allpred.get(name,np.array([]))).sum())
        for name in ('FULL_CORE_margin','FULL_STAT_margin','FULL_COMBINED_margin','FULL_STACKED_margin')}
    # Keep objective score forecasting and ATS-specific research separate.
    # These are nested chronological, price-source-specific SHADOW studies;
    # they cannot select archive orientation or issue live betting certificates.
    if core_margin is not None:
        report['expert_first_spread_research']=v55_expert_first_spread_research(
            rows,core_margin,allpred.get('FULL_COMBINED_margin',[]),
            market_rows,archived_reference_rows)
        report['market_anchored_core_research']=v55_market_anchored_core_research(
            rows,core_margin,market_rows,archived_reference_rows)
    report['residual_probability_calibration_research']={}
    for score_name in ('FULL_CORE_margin','FULL_STAT_margin','FULL_COMBINED_margin','FULL_STACKED_margin'):
        preds=allpred.get(score_name)
        if preds is None:continue
        report['residual_probability_calibration_research'][score_name]=(
            v55_prior_year_residual_probability_research(
                rows,preds,market_rows,archived_reference_rows))
        # Serializing calibrated residual quantiles does not alter the already
        # certified Gaussian probability or the existing authority contract.
        if score_name in fitted:
            q=v55_residual_cdf_calibration_payload(rows,preds)
            if q is not None:fitted[score_name]['residual_cdf_shadow']=q
    report['model_selection_policy']='NO_AUTOMATIC_MARKET_BLEND_OR_EXPERT_PROMOTION__REQUIRES_EXACT_VINTAGE_AND_PRICE_OOS'
    # The full-history combined score learner, rather than the small 2025
    # spread classifier, is the eligible source for multiseason price research.
    # Preserve uncertainty, book-side and price-format holds explicitly.
    combined_margin=allpred.get('FULL_COMBINED_margin')
    report['combined_chronological_price_research']=(
        v55_combined_oof_price_research(rows,
            {(int(r['season']),str(r['game_id'])):float(combined_margin[i])
             for i,r in enumerate(rows) if math.isfinite(float(combined_margin[i]))},
            market_rows=market_rows,archived_reference_rows=archived_reference_rows,
            audit_rows=audit_rows)
        if combined_margin is not None else {'status':'HOLD_NO_COMBINED_OOF','bet_authority':0})
    # Separate stacking test at genuine pre-kick reference lines and untimed
    # archived sign hypotheses. This never treats an assumed price as a bet.
    if 'FULL_STACKED_margin' in allpred:
        stacked=allpred['FULL_STACKED_margin']
        report['stacked_chronological_price_research']=v55_combined_oof_price_research(
            rows,{(int(r['season']),str(r['game_id'])):float(stacked[i])
                  for i,r in enumerate(rows) if math.isfinite(float(stacked[i]))},
            market_rows=market_rows,archived_reference_rows=archived_reference_rows)
    report['archived_spread_orientation_overlap_audit']=v55_archived_spread_orientation_overlap_audit(
        market_rows,archived_reference_rows)
    report['combined_model_authority_handoff']={
        'status':'SHADOW_PENDING_INDEPENDENT_LIVE_PRICE_VALIDATION_AND_ORIGINAL_FEATURE_PARITY',
        'model':'FULL_STACKED_margin' if 'FULL_STACKED_margin' in fitted else 'FULL_COMBINED_margin',
        'oof_games':report['models'].get('FULL_STACKED_margin' if 'FULL_STACKED_margin' in fitted else 'FULL_COMBINED_margin',{}).get('oof_games',0),
        'individual_rule_certificates_required':False,
        'no_original_capture_inference':True,'bet_authority':0}
    report['status']='FULL_HISTORY_SCORE_MODELS_TRAINED_SHADOW' if fitted else 'HOLD_FULL_HISTORY_NO_FITTED_MODELS'
    return report,fitted

# END INLINED FULL-HISTORY TRAINING


# NCAAF-V55-UNIFIED-REFRESH-20261112
# The active V5.5 Heavy Research job calls this BEFORE replaying frozen events
# and BEFORE fitting the full-history model. No standalone job is used.
def v55_rebuild_cfbd_expert_cache(*, bq_client, storage_client, bucket,
                                  project='sharplogger',dataset='sharp_data',
                                  utils_module=None, log_func=print):
    """Recompute historical Pathi/Big Al rules from CFBD canonical games.

    Source quotes here are untimed retrospective *reference* spreads. They do not
    establish opening/closing movement, original Big Al picks, or live authority.
    Enhancers and nested tighteners are retained as CONTEXT, not votes.
    """
    import pandas as pd
    from collections import defaultdict, Counter
    # The former utils_module parameter is retained for caller compatibility;
    # do not execute a caller-supplied legacy rule engine.
    if utils_module is not None:
        log_func('[NCAAF-V55-EXPERT-REBUILD] legacy_utils_parameter_ignored=TRUE')
    prefix='gs://'+bucket+'/research/ncaaf/v55/canonical_stage1/v5_2/'
    names=('historical_cfbd_game_manifest_v5.csv',
           'historical_cfbd_game_sides_v5.csv','stage1_canonical_ledger_v5_audit.json')
    raw={k:_obj_bytes(prefix+k,storage_client) for k in names}
    _,games,_,side_map,_=_checked_canonical(raw[names[0]],raw[names[1]],raw[names[2]])
    table=f'{project}.{dataset}.ncaaf_cfbd_archive_research_v1'
    available={f.name for f in bq_client.get_table(table).schema}
    need={'Game_ID','Game_Date','Team_Key'}
    if not need.issubset(available):
        raise RuntimeError('V55_CFBD_EXPERT_REQUIRED_FIELDS_MISSING:'+','.join(sorted(need-available)))
    optional={'Season','Is_Conference_Game','Is_Regular_Season','Season_Type',
              'Is_Postseason','Is_Bowl','Revenge_Flag_Current','Revenge_Flag_CurrentOrPriorSeason',
              'Home_Conference','Away_Conference','Conference','Team_Conference',
              'Game_Type','Season_Stage'}
    # Preserve available aliased CFBD metadata rather than assuming the archive
    # uses only the mixed-case legacy column spellings. Use SQL aliases to
    # keep downstream names stable and fail closed on absent source fields.
    alias_specs={
      'Is_Conference_Game':('Conference_Game','IsConferenceGame'),
      'Is_Regular_Season':('Regular_Season','IsRegularSeason'),
      'Is_Postseason':('Postseason','IsPostseason'),
      'Is_Bowl':('Bowl_Game','IsBowl'),
      'Season_Type':('SeasonType','Season_Phase'),
      'Home_Conference':('HomeConference',),
      'Away_Conference':('AwayConference',),
      'Team_Conference':('TeamConference',),
      'Revenge_Flag_Current':('RevengeFlagCurrent',),
    }
    archive_lookup={x.lower().replace('_',''):x for x in available}
    archive_aliased={}
    for canonical,alternatives in alias_specs.items():
        if canonical in available:continue
        for alias in alternatives:
            actual=archive_lookup.get(alias.lower().replace('_',''))
            if actual and actual not in need:
                archive_aliased[canonical]=actual;break
    cols=sorted(need|(optional&available))
    where=('SAFE_CAST(Season AS INT64) BETWEEN 2013 AND 2025' if 'Season' in available else
           'EXTRACT(YEAR FROM Game_Date) BETWEEN 2013 AND 2025')
    select=['`'+x+'`' for x in cols]+['`'+source+'` AS `'+canonical+'`'
        for canonical,source in archive_aliased.items()]
    records=[dict(x.items()) for x in bq_client.query(
        'SELECT '+','.join(select)+' FROM `'+table+'` WHERE '+where
    ).result(page_size=10000)]
    # NCAAF-V55-BIGAL-GAME-METADATA-20261112: enrich historical game-vintage
    # facts using only observed CFBD fields. The archive feature table often
    # contains game/side history without conference or season-type fields.
    # Different source tables have different naming conventions; normalize
    # schema names rather than assuming one fixed column capitalization.
    def _meta_col(schema, *aliases):
        lookup={str(x).lower().replace('_',''):x for x in schema}
        for alias in aliases:
            found=lookup.get(alias.lower().replace('_',''))
            if found:return found
        return None
    def _meta_bool(x):
        if x is None:return None
        if isinstance(x,bool):return int(x)
        v=str(x).strip().lower()
        if v in ('1','true','yes','y','t'):return 1
        if v in ('0','false','no','n','f'):return 0
        return None
    # Field names are selected at runtime from the actual warehouse schema.
    # No schedule/score/modern-conference inference is substituted for an
    # original conference membership or regular/postseason classification.
    meta_fields={
        'Is_Conference_Game':('Is_Conference_Game','Conference_Game','IsConferenceGame'),
        'Is_Regular_Season':('Is_Regular_Season','Regular_Season','IsRegularSeason'),
        'Is_Postseason':('Is_Postseason','Postseason','IsPostseason'),
        'Is_Bowl':('Is_Bowl','Bowl_Game','IsBowl'),
        'Season_Type':('Season_Type','SeasonType','Season_Phase'),
        'Game_Type':('Game_Type','GameType'),
        'Season_Stage':('Season_Stage','SeasonStage'),
        'Home_Conference':('Home_Conference','HomeConference'),
        'Away_Conference':('Away_Conference','AwayConference'),
        'Team_Conference':('Team_Conference','TeamConference','Conference'),
        'Revenge_Flag_Current':('Revenge_Flag_Current','RevengeFlagCurrent'),
        'Revenge_Flag_CurrentOrPriorSeason':('Revenge_Flag_CurrentOrPriorSeason','RevengeFlagCurrentOrPriorSeason'),
    }
    metadata_source_counts=Counter()
    metadata_by_game=defaultdict(list)
    # Both optional tables are already part of this project. Other optional
    # CFBD game metadata tables are examined only if they really exist.
    for extra_table in (
        f'{project}.{dataset}.ncaaf_cfbd_miner_features_postgame_v1',
        f'{project}.{dataset}.ncaaf_cfbd_miner_features_v1',
        f'{project}.{dataset}.ncaaf_cfbd_games',
    ):
        try:
            schema={f.name for f in bq_client.get_table(extra_table).schema}
        except Exception:
            metadata_source_counts['table_not_available_'+extra_table.rsplit('.',1)[-1]]+=1
            continue
        gid_col=_meta_col(schema,'Game_ID','GameId','CFBD_Game_ID')
        if not gid_col:
            metadata_source_counts['table_without_game_id_'+extra_table.rsplit('.',1)[-1]]+=1
            continue
        date_col=_meta_col(schema,'Game_Date','GameDate','Start_Date','StartDate')
        season_col=_meta_col(schema,'Season','Year')
        team_col=_meta_col(schema,'Team_Key','Team','Team_Name','TeamName')
        resolved={k:_meta_col(schema,*aliases) for k,aliases in meta_fields.items()}
        resolved={k:v for k,v in resolved.items() if v}
        if not resolved:
            metadata_source_counts['table_without_metadata_'+extra_table.rsplit('.',1)[-1]]+=1
            continue
        selection={gid_col,*resolved.values()}
        if date_col:selection.add(date_col)
        if season_col:selection.add(season_col)
        if team_col:selection.add(team_col)
        # Missing season/date cannot be safely joined when Game_ID might be
        # reused by non-NCAAF sources. These are NCAAF-specific CFBD tables;
        # still require season or game date on every joined record.
        if not (season_col or date_col):
            metadata_source_counts['table_without_vintage_'+extra_table.rsplit('.',1)[-1]]+=1
            continue
        flt=(f'SAFE_CAST(`{season_col}` AS INT64) BETWEEN 2013 AND 2025' if season_col else
             f'EXTRACT(YEAR FROM SAFE_CAST(`{date_col}` AS DATE)) BETWEEN 2013 AND 2025')
        try:
            srcrows=bq_client.query('SELECT '+','.join('`'+c+'`' for c in sorted(selection))+
                ' FROM `'+extra_table+'` WHERE '+flt).result(page_size=10000)
            matched=0
            for obj in srcrows:
                r=dict(obj.items())
                try:
                    y=int(r[season_col]) if season_col and r.get(season_col) is not None else int(str(r[date_col])[:4])
                    gid=str(int(r[gid_col]))
                    if (y,gid) not in games:continue
                    if date_col and r.get(date_col) is not None and str(r[date_col])[:10]!=str(games[(y,gid)].get('game_date',''))[:10]:continue
                    data={k:r.get(c) for k,c in resolved.items() if r.get(c) is not None}
                    if data:
                        metadata_by_game[(y,gid)].append((
                            _canonical_name(r.get(team_col)) if team_col and r.get(team_col) else None,
                            data,extra_table))
                        matched+=1
                except (TypeError,ValueError,KeyError):continue
            metadata_source_counts['matched_rows_'+extra_table.rsplit('.',1)[-1]]=matched
        except Exception as exc:
            metadata_source_counts['table_query_failed_'+extra_table.rsplit('.',1)[-1]]+=1
            log_func('[NCAAF-V55-BIGAL-META] optional_source_query_failed table='+extra_table+
                     ' error='+type(exc).__name__)
    byside=defaultdict(list)
    for r in records:
        try:
            y=int(r.get('Season') or str(r['Game_Date'])[:4])
            gid=str(int(r['Game_ID']))
            k=(y,gid)
            if k not in games or str(r.get('Game_Date',''))[:10]!=str(games[k].get('game_date',''))[:10]:
                continue
            key=_canonical_name(r['Team_Key'])
            matches=[nm for nm,sd in side_map[k].items() if key and key in {
                _canonical_name(nm),_canonical_name(sd.get('cfbd_team_key')),
                _canonical_name(sd.get('source_team_label'))}]
            if len(matches)==1:byside[(y,gid,matches[0])].append(r)
        except (ValueError,TypeError,KeyError):continue
    references,refdiag=ml_archived_reference_line_rows(
        client=bq_client,canonical_manifest=raw[names[0]],canonical_sides=raw[names[1]],
        canonical_audit=raw[names[2]],project=project,dataset=dataset)
    refmap={(int(r['season']),str(r['game_id'])):r for r in references}
    # Where a single real bookmaker has verified prekick snapshots, preserve
    # its opening-to-latest path for the Pathi key-movement rules. Never infer
    # line movement from an untimed archival reference or mixed bookmakers.
    timed_rows,timed_audit=ml_historical_market_rows(
        client=bq_client,canonical_manifest=raw[names[0]],canonical_sides=raw[names[1]],
        canonical_audit=raw[names[2]],project=project,dataset=dataset)
    timedmap={(int(r['season']),str(r['game_id'])):r for r in timed_rows}
    source_counts=Counter();frames=[];index={};original_ready={};side_count=0
    for (y,gid),game in sorted(games.items()):
        if not 2013<=y<=2025:continue
        sm=side_map[(y,gid)]
        if game.get('role_verification_status')!='HOME_AWAY_VERIFIED':
            source_counts['UNVERIFIED_HOME_AWAY']+=1;continue
        home=[nm for nm,sd in sm.items() if str(sd.get('is_home_verified','')).lower() in ('1','true','yes')]
        away=[nm for nm,sd in sm.items() if str(sd.get('is_home_verified','')).lower() in ('0','false','no')]
        if len(home)!=1 or len(away)!=1:source_counts['MISSING_UNIQUE_ROLES']+=1;continue
        h,a=home[0],away[0]
        hs=num(sm[h].get('team_score'));aa=num(sm[a].get('team_score'))
        if hs is None or aa is None or num(sm[h].get('opponent_score'))!=aa or num(sm[a].get('opponent_score'))!=hs:
            source_counts['SCORE_PAIR_HOLD']+=1;continue
        game_date=str(game.get('game_date') or '')[:10]
        if len(game_date)!=10:source_counts['DATE_HOLD']+=1;continue
        ref=refmap.get((y,gid),{})
        spread=num(ref.get('spread_home_line_research'))
        timed=timedmap.get((y,gid),{})
        timed_f=(timed.get('core_features') or {})
        timed_books=num(timed_f.get('MARKET_SPREAD_BOOKS'))
        timed_open=num(timed_f.get('MARKET_SPREAD_OPEN'))
        timed_latest=num(timed_f.get('MARKET_SPREAD_LATEST'))
        movement_ready=(timed_books==1 and timed_open is not None and timed_latest is not None)
        if movement_ready:
            spread=timed_latest
            source_counts['VERIFIED_PREKICK_SINGLE_BOOK_MOVEMENT_GAMES']+=1
        elif timed and timed_books and timed_books>1:
            source_counts['MULTIBOOK_MOVEMENT_NOT_RECONSTRUCTED']+=1
        if spread is None:source_counts['MISSING_HISTORICAL_SPREAD_REFERENCE']+=1
        # Enrich each matching original CFBD side with observed metadata from
        # the same historical game (never substitute modern team memberships).
        # Conflicting non-null field values across sources are withheld.
        effective_sides={}
        for nm in (h,a):
            candidates=byside.get((y,gid,nm),[])
            current=dict(candidates[0]) if len(candidates)==1 else {}
            identity={_canonical_name(nm),_canonical_name(sm[nm].get('cfbd_team_key')),
                      _canonical_name(sm[nm].get('source_team_label'))}
            values=defaultdict(set)
            for side,data,src in metadata_by_game.get((y,gid),[]):
                if side and side not in identity:continue
                for key,value in data.items():
                    val=_meta_bool(value) if key.startswith('Is_') else str(value).strip().lower()
                    if val is not None and val!='':values[key].add(val)
            for field,choices in values.items():
                current_val=current.get(field)
                valid=(_meta_bool(current_val) if field.startswith('Is_') else
                       str(current_val).strip().lower() if current_val is not None else None)
                if valid is not None and valid!='':choices.add(valid)
                if len(choices)==1:
                    current[field]=next(iter(choices))
                    metadata_source_counts['enriched_'+field]+=1
                elif len(choices)>1:
                    current[field]=None
                    metadata_source_counts['conflict_'+field]+=1
            effective_sides[nm]=current
        # Conference status may come from verified same-game CFBD side metadata.
        # Never infer it from contemporary conference affiliations.
        conference_by_side={}
        for nm in (h,a):
            cf0=effective_sides[nm]
            conf=str(cf0.get('Team_Conference') or cf0.get('Conference') or '').strip().lower()
            if conf and conf not in ('nan','none','null','<na>'):
                conference_by_side[nm]=conf
        same_conference=(int(conference_by_side[h]==conference_by_side[a])
            if len(conference_by_side)==2 else None)
        if same_conference is None:
            # These are actual game-vintage CFBD labels, not modern leagues.
            for nm in (h,a):
                cf0=effective_sides[nm]
                hc=str(cf0.get('Home_Conference') or '').strip().lower()
                ac=str(cf0.get('Away_Conference') or '').strip().lower()
                if hc and ac and hc not in ('none','nan','null','<na>') and ac not in ('none','nan','null','<na>'):
                    same_conference=int(hc==ac)
                    break
        side_records=[]
        for nm,other,ishome in ((h,a,True),(a,h,False)):
            possible=byside.get((y,gid,nm),[])
            if len(possible)>1:source_counts['DUPLICATE_CFBD_SIDE_HOLD']+=1
            cf=effective_sides[nm]
            if not cf:source_counts['CFBD_SIDE_FEATURES_MISSING']+=1
            team=_canonical_name(sm[nm].get('cfbd_team_key') or nm)
            opp=_canonical_name(sm[other].get('cfbd_team_key') or other)
            if not team or not opp or team==opp:source_counts['TEAM_IDENTITY_HOLD']+=1;break
            regular=cf.get('Is_Regular_Season')
            stage=str(cf.get('Season_Type') or cf.get('Game_Type') or cf.get('Season_Stage') or '').strip().lower()
            stage_verified=stage in ('regular','regular season','postseason',
                'post season','bowl','bowls','playoff','playoffs')
            explicit_post=cf.get('Is_Postseason')
            explicit_bowl=cf.get('Is_Bowl')
            regular_inferred=(int(stage in ('regular','regular season')) if stage_verified
                 else (int(not bool(explicit_post or explicit_bowl))
                       if explicit_post is not None or explicit_bowl is not None else None))
            verified_regular=(regular is not None or stage_verified or regular_inferred is not None)
            conference=cf.get('Is_Conference_Game')
            if conference is None:conference=same_conference
            original_ready[(y,gid,team)]={'regular':verified_regular,
                'conference':conference is not None}
            side_records.append((nm,{
                'Sport':'NCAAF','Season':y,'Game_Key':f'{y}|{gid}',
                'Game_Start':game_date+'T12:00:00Z',
                'Home_Team_Norm':_canonical_name(sm[h].get('cfbd_team_key') or h),
                'Away_Team_Norm':_canonical_name(sm[a].get('cfbd_team_key') or a),
                'Market':'spreads','Outcome':team,
                'Bookmaker':('verified_prekick_single_book' if movement_ready else 'untimed_archive_research_only'),
                'Score_Home_Score':hs,'Score_Away_Score':aa,
                'Value':(spread if ishome else -spread) if spread is not None else None,
                # A true prekick single-book open exists only on the strictly
                # matched snapshot subset. Untimed archive has no opening.
                'First_Line_Value':((timed_open if ishome else -timed_open)
                    if movement_ready else None),
                'Is_Conference_Game':conference,
                'Is_Regular_Season':regular if regular is not None else regular_inferred,
                'Is_Postseason':cf.get('Is_Postseason'),
                'Is_Bowl':cf.get('Is_Bowl'),
                'Season_Type':stage if stage else None,
                # Explicit team-grain revenge inputs take precedence when
                # observed; absent values are inferred chronologically by utils.
                'Revenge_Flag':cf.get('Revenge_Flag_Current'),
            }))
        if len(side_records)!=2:continue
        for nm,fr in side_records:
            frames.append(fr);index[(y,gid,_canonical_name(nm))]=fr
            side_count+=1
        # Preserve the real archived total only for static, retrospective
        # Pathi total/spread-gap context. This is not an opening total.
        ref_total=num(ref.get('total_over_line_research'))
        if ref_total is not None:
            # Duplicate the GAME-level metadata from a real team-side record.
            # The shared builder selects one row as its game scaffold; a bare
            # totals row could otherwise overwrite conference/stage metadata.
            total_frame=dict(side_records[0][1])
            total_frame.update({'Market':'totals','Outcome':'over',
                'Bookmaker':'untimed_archive_research_only',
                'Value':ref_total,'First_Line_Value':None,
                'Revenge_Flag':None})
            frames.append(total_frame)
    if side_count<1000:raise RuntimeError('V55_CFBD_EXPERT_REPLAY_INSUFFICIENT_GAMES')
    df=pd.DataFrame(frames)
    team_state=build_pathi_bigal_team_game_state(df)
    if team_state is None or team_state.empty:
        raise RuntimeError('V55_CFBD_EXPERT_STATE_EMPTY')
    # The team-state return is game/team grain and no longer has the market
    # or raw quote Value fields. Reconstitute those aliases BEFORE generating
    # the Pathi football key/movement flags. Never synthesize an opening line.
    pathi_generator=add_pathi_football_key_features
    if not callable(pathi_generator):
        raise RuntimeError('V55_EXPERT_REFRESH_REQUIRES_PATHI_FOOTBALL_FEATURES')
    team_state=team_state.copy()
    team_state['Market']='spreads'
    team_state['Value']=pd.to_numeric(team_state.get('Spread_Value'),errors='coerce')
    team_state['First_Line_Value']=pd.to_numeric(team_state.get('Opening_Spread'),errors='coerce')
    team_state=pathi_generator(team_state)
    if team_state is None or team_state.empty:
        raise RuntimeError('V55_PATHI_FOOTBALL_FEATURES_EMPTY')
    # CFL names begin BigAl_CF too, but are a DIFFERENT SPORT.
    # Only NCAAF CF1/CF2/CF3 and NCAAF CF_ enhancers qualify here.
    exact=[x for x in BIGAL_EXACT_SIGNAL_COLS
           if x.startswith(('BigAl_CF1_','BigAl_CF2_','BigAl_CF3_'))]
    tight={x:y for x,y in BIGAL_TIGHTENER_PARENT.items()
           if x.startswith(('BigAl_CF1_','BigAl_CF2_','BigAl_CF3_'))}
    enh=[x for x in BIGAL_ENHANCER_COLS
         if x.startswith('BigAl_CF_')]
    pathi_exact=list(PATHI_KEY_EVENT_COLS)
    pathi_context=list(PATHI_ROLE_CONTEXT_COLS)
    rule_catalog=( [(x,'BigAl','directional') for x in exact]
        +[(x,'BigAl','context') for x in tight]
        +[(x,'BigAl','context') for x in enh]
        +[(x,'Pathi','directional') for x in pathi_exact]
        +[(x,'Pathi','context') for x in pathi_context] )
    cache={x:{'family':fam,'role':role,'fired':0,'graded':0,'occurrences':[]}
           for x,fam,role in rule_catalog}
    coverage=defaultdict(lambda:defaultdict(Counter))
    seen=set();missing_flags=Counter()
    if any(name not in team_state.columns for name,_,_ in rule_catalog):
        absent=[name for name,_,_ in rule_catalog if name not in team_state.columns]
        raise RuntimeError('V55_EXPERT_RULE_COLUMNS_MISSING:'+','.join(absent))
    for _,row in team_state.iterrows():
        try:
            season=int(row['Season']);game_key=str(row['Game_Key']);
            gid=game_key.split('|',1)[1]
            team=_canonical_name(row['Team']);opp=_canonical_name(row['Opponent'])
        except (KeyError,ValueError,TypeError):continue
        if season<2013 or season>2025:continue
        for name,fam,role in rule_catalog:
            if name not in team_state.columns:
                missing_flags[name]+=1;continue
            # The shared expert kernel uses SHARED readiness indicators for Pathi rule families,
            # not a separate <rule>_DataReady column. Treating missing per-rule
            # columns as zero silently discarded every legitimate Pathi firing.
            ready=name+'_DataReady'
            if fam=='Pathi' and name in pathi_exact:
                ready_value=num(row.get('Pathi_FB_Key_DataReady'))
            elif name=='Pathi_FB_Dog_TotalSpread_Gap_LE10':
                ready_value=num(row.get('Pathi_FB_Dog_TotalSpread_Gap_LE10_DataReady'))
            elif fam=='Pathi' and name in (
                'Pathi_FB_Usually_Dog_Now_Favorite',
                'Pathi_FB_Usually_Favorite_Now_Dog'):
                ready_value=num(row.get('Pathi_FB_RoleTrend_DataReady'))
            elif fam=='Pathi':
                # Static key position, dog bands and hooks require a known
                # current spread, but NOT a timestamped opening spread.
                ready_value=1 if num(row.get('Spread_Value')) is not None else 0
            else:
                ready_value=num(row.get(ready))
            flag=num(row.get(name))
            # The shared utility may infer REGULAR_SEASON from unknown stage
            # text; that is not evidence. Keep these rules unevaluable unless
            # an original CFBD stage field was actually present.
            source_ready=original_ready.get((season,gid,team),{})
            if name in ('BigAl_CF2_LateSeasonRevengeDog',
                        'BigAl_CF3_Fade19PlusFavoriteUpsetLoss',
                        'BigAl_CF_Enhancer_RevengeDog') and not source_ready.get('regular'):
                ready_value=0
            if name=='BigAl_CF1_Week2Home42Win' and not source_ready.get('conference'):
                ready_value=0
            stats=coverage[str(season)][name]
            stats['evaluated']+=1
            if ready_value!=1:
                stats['missing_inputs']+=1;continue
            stats['ready']+=1
            if flag!=1:continue
            unique=(season,gid,team,name)
            if unique in seen:continue
            seen.add(unique)
            stats['fired']+=1
            record={'season':season,'date':str(row['Game_Start'])[:10],
                    'team':team,'opponent':opp,
                    'source':'CFBD_CANONICAL_RETROSPECTIVE_RECALC',
                    'historical_replay_only':True,'original_expert_pick_verified':False}
            cache[name]['occurrences'].append(record)
            cache[name]['fired']+=1
            # Graded outcomes are NOT used as model features or to certify
            # retrospective expert selection. Treat fire and grade separately.
    summary={'status':'CFBD_EXPERT_RULES_REBUILT_RESEARCH_ONLY',
      'source_table':table,'cfbd_rows':len(records),
      'games_with_two_sided_state':side_count//2,'historical_game_sides':len(team_state),
      'extra_total_market_rows':len(frames)-side_count,
      'historical_spread_direction_status':'RESEARCH_ONLY_UNVERIFIED_ARCHIVE_HOME_SIGN',
      'missing_rule_columns':dict(missing_flags),
      'source_holds':dict(source_counts),'metadata_source_coverage':dict(metadata_source_counts),
      'historical_reference_audit':refdiag,
      'verified_prekick_market_audit':timed_audit,
      'rule_coverage_by_season':{yr:{nm:dict(ct) for nm,ct in rr.items()}
                                   for yr,rr in sorted(coverage.items())},
      'big_al_exact_systems':[x for x in exact],
      'big_al_enhancers_are_not_independent_votes':True,
      'pathi_key_movement_requires_actual_opening_line':True,
      'historical_capture_verified':False,'bet_authority':0}
    body=json.dumps(cache,sort_keys=True,default=str).encode()
    report=json.dumps(summary,sort_keys=True,default=str).encode()
    prefix='research/ncaaf/v55/brain_refresh/'
    target_cache=prefix+'cfbd_expert_directional_cache_latest.json'
    target_report=prefix+'cfbd_expert_coverage_latest.json'
    storage_client.bucket(bucket).blob(target_cache).upload_from_string(body,content_type='application/json')
    storage_client.bucket(bucket).blob(target_report).upload_from_string(report,content_type='application/json')
    summary['cache_uri']='gs://'+bucket+'/'+target_cache
    summary['report_uri']='gs://'+bucket+'/'+target_report
    summary['content_sha256']=hashlib.sha256(body).hexdigest()
    log_func('[NCAAF-V55-CFBD-EXPERT-REBUILD] '+json.dumps({
        'status':summary['status'],'sides':summary['historical_game_sides'],
        'rules':len(cache),'by_family':{fam:sum(v['fired'] for v in cache.values() if v['family']==fam and v['role']=='directional') for fam in ('Pathi','BigAl')},
        'context_only':sum(v['fired'] for v in cache.values() if v['role']=='context'),
        'uri':summary['cache_uri'],'bet_authority':0},sort_keys=True))
    return summary


def v55_read_frozen_miner_evidence(*, storage_client, bucket):
    """Read the already selected full-history rule/event pair, not a new Miner run.

    A previous qualification registry's content receipts, if available, bind
    the exact artifact bytes. Otherwise use the existing V55 pinned November 5
    run, explicitly labelled as an un-attested content read. Both files must
    belong to the same immutable run, and observations must match frozen keys.
    No new rule selection, independent freeze claim, or original-capture claim.
    """
    root='gs://'+bucket+'/research/ncaaf/v2/miner_exact_path_shadow/runs/'
    names={'SYSTEM_MINER':'retrospective_game_decision_ledger_v5.csv',
           'FROZEN_MINER':'season_forward_frozen_rules_v5.csv'}
    default=root+'20261105T011910606679Z/'
    try:
        from ncaaf_v55_backend import _v55_r12_historical_registry
        registry_raw,registry_receipt=_v55_r12_historical_registry(storage_client,bucket)
        registry=json.loads(registry_raw)
    except Exception as exc:
        registry=None
        registry_read='UNAVAILABLE:'+type(exc).__name__
    else:
        registry_read='AVAILABLE'
    receipts=((registry or {}).get('source_audit') or {}).get('source_receipts') or {}
    prior={key:receipts.get(key) for key in names}
    if any(prior.values()):
        if not all(isinstance(prior[k],dict) and prior[k].get('uri') and
                   re.fullmatch(r'[0-9a-f]{64}',str(prior[k].get('sha256') or '')) for k in names):
            raise RuntimeError('V55_FROZEN_MINER_PAIRED_SOURCE_RECEIPTS_INCOMPLETE')
        sources={k:prior[k]['uri'] for k in names}
        mode='REUSE_PREVIOUS_REGISTRY_CONTENT_RECEIPTS'
    else:
        sources={k:default+name for k,name in names.items()}
        mode='REUSE_EXISTING_PINNED_FULL_HISTORY_RUN'
    folders=set()
    for k,uri in sources.items():
        if not isinstance(uri,str) or not uri.startswith(root) or not uri.endswith('/'+names[k]):
            raise RuntimeError('V55_INVALID_FROZEN_MINER_SOURCE_URI:'+k)
        folder=uri.rsplit('/',1)[0]
        if not re.fullmatch(r'\d{8}T\d{12}Z(?:_[a-zA-Z0-9]+)?',folder[len(root):]):
            raise RuntimeError('V55_FROZEN_MINER_SOURCE_NOT_IMMUTABLE_RUN:'+k)
        folders.add(folder)
    if len(folders)!=1:
        raise RuntimeError('V55_FROZEN_MINER_SOURCE_PAIR_RUN_MISMATCH')
    content={};data={};observed_receipts={}
    for key,uri in sources.items():
        content[key]=_obj_bytes(uri,storage_client)
        actual=hashlib.sha256(content[key]).hexdigest()
        if mode=='REUSE_PREVIOUS_REGISTRY_CONTENT_RECEIPTS' and actual!=prior[key]['sha256']:
            raise RuntimeError('V55_FROZEN_MINER_SOURCE_SHA256_MISMATCH:'+key)
        data[key]=_csv_bytes(content[key])
        if not data[key]:raise RuntimeError('V55_FROZEN_MINER_SOURCE_EMPTY:'+key)
        observed_receipts[key]={'uri':uri,'sha256':actual,'rows':len(data[key])}
    def key(row):
        year=num(row.get('test_season'))
        m=normal_market(row.get('market')); rid=str(row.get('rule_id') or '').strip()
        return (int(year),m,rid) if year is not None and year==int(year) and 2013<=year<=2025 and m in MARKETS and rid else None
    definitions={key(row) for row in data['FROZEN_MINER']}
    if None in definitions or not definitions:
        raise RuntimeError('V55_FROZEN_MINER_DEFINITION_IDENTITY_INVALID')
    matched=0;holds=Counter();seasons=set()
    for row in data['SYSTEM_MINER']:
        ident=key(row)
        if ident is None:holds['INVALID_EVENT_KEY']+=1;continue
        if ident not in definitions or not yes(row.get('rule_selected_before_test_year')):
            holds['NOT_MATCHED_TO_PRE_TEST_FROZEN_DEFINITION']+=1;continue
        matched+=1;seasons.add(ident[0])
    if not matched or max(seasons)!=2025:
        raise RuntimeError('V55_FROZEN_MINER_HISTORICAL_EVENT_COVERAGE_INCOMPLETE')
    return sources,{'status':'VERIFIED_REUSED_FROZEN_MINER_EVIDENCE','source_mode':mode,
        'previous_registry_read':registry_read,'source_receipts':observed_receipts,
        'matched_frozen_event_rows':matched,'frozen_rule_year_market_keys':len(definitions),
        'observed_test_seasons':sorted(seasons),'holds':dict(holds),
        'new_discovery_performed':False,'original_capture_certified':False,'bet_authority':0}


def v55_refresh_all_historical_brains(*, storage_client, bucket='sharp-models',
                                      bq_client=None, project='sharplogger',
                                      dataset='sharp_data', log_func=print):
    """V55 Heavy Research: reuse frozen Miner evidence; rebuild expert state.

    The existing V55 ML training entry point fits CORE/STAT/COMBINED afterwards.
    No retired dashboard fitting or V2 Miner discovery is called here.
    """
    if bq_client is None:
        from google.cloud import bigquery
        bq_client=bigquery.Client(project=project)
    miner_sources,miner_audit=v55_read_frozen_miner_evidence(storage_client=storage_client,bucket=bucket)
    log_func('[NCAAF-V55-BRAIN-REFRESH] '+json.dumps(miner_audit,sort_keys=True))
    experts=v55_rebuild_cfbd_expert_cache(
        bq_client=bq_client,storage_client=storage_client,bucket=bucket,
        project=project,dataset=dataset,log_func=log_func)
    sources=dict(miner_sources,PATHI_BIG_AL=experts['cache_uri'])
    summary={'status':'FROZEN_MINER_EVIDENCE_REUSED__EXPERTS_RECALCULATED',
             'miner_seasons':miner_audit['observed_test_seasons'],
             'miner_report_status':miner_audit['status'],
             'miner_exact_path_status':'EXISTING_FROZEN_EVIDENCE_REUSED_NO_DISCOVERY',
             'miner_source_audit':miner_audit,
             'bigal_pathi_reconstruction':experts,'current_run_sources':sources,
             'certified_original_capture':False,'bet_authority':0}
    log_func('[NCAAF-V55-BRAIN-REFRESH] '+json.dumps({
        'status':summary['status'],'miner_seasons':summary['miner_seasons'],
        'sources':sources,'bet_authority':0},sort_keys=True))
    return summary


def v55_cfbd_expert_context_features(expert_cache, team_map, games=None):
    """Construct research-only features from recalculated context flags.

    Enhancers/tighteners/Pathi role descriptions are never converted to
    independent votes or expert selections. Strict stage1 identity mapping.
    """
    from collections import defaultdict,Counter
    import re
    index=defaultdict(set)
    for (yr,gid),sides in team_map.items():
        for name,side in sides.items():
            ishome=str(side.get('is_home_verified','')).lower()
            if ishome not in ('1','true','yes','0','false','no'):continue
            direction='HOME' if ishome in ('1','true','yes') else 'AWAY'
            date=str(side.get('game_date') or (games or {}).get((yr,gid),{}).get('game_date') or '')[:10]
            for a in (name,side.get('cfbd_team_key'),side.get('source_team_label')):
                for b in (side.get('cfbd_opponent_key'),side.get('source_opponent_label')):
                    if a and b and date:
                        index[(int(yr),date,_canonical_name(a),_canonical_name(b))].add((str(gid),direction))
    ctx=defaultdict(dict);holds=Counter();seen=set()
    for name,item in (expert_cache or {}).items():
        if not isinstance(item,dict) or str(item.get('role','')).lower()!='context':continue
        fam=str(item.get('family') or '').upper()
        if fam not in ('PATHI','BIGAL'):continue
        compact=re.sub('[^A-Z0-9_]+','_',str(name).upper())[:95]
        for e in item.get('occurrences') or []:
            try:
                yr=int(e['season']);key=(yr,str(e['date'])[:10],_canonical_name(e['team']),_canonical_name(e['opponent']))
            except (ValueError,TypeError,KeyError):holds['INVALID_CONTEXT_RECORD']+=1;continue
            matched=index.get(key,set())
            if len(matched)!=1:
                holds['CONTEXT_CANONICAL_MISSING' if not matched else 'CONTEXT_CANONICAL_AMBIGUOUS']+=1
                continue
            gid,side=next(iter(matched));distinct=(yr,gid,fam,compact,side)
            if distinct in seen:continue
            seen.add(distinct)
            # A pair of correlated enhancements stays features, not multiple
            # family votes. The learner can learn zero usefulness.
            f=ctx[(yr,gid)]
            col=f'EVIDENCE_CONTEXT_{fam}_{compact}_{side}'
            f[col]=1.0
            count=f'EVIDENCE_CONTEXT_{fam}_{side}_COUNT'
            f[count]=float(f.get(count,0.0)+1.0)
    return dict(ctx),{'status':'CONTEXT_FEATURES_JOINED_RESEARCH_ONLY',
                       'context_features_games':len(ctx),
                       'holds':dict(holds),'original_capture_certified':False,
                       'independent_families_awarded':0,'bet_authority':0}


# V55 shared frozen evaluator migrated verbatim; library hash remains unchanged.
import numpy as np
import pandas as pd
import re
from typing import Any

PT_PUBLISHED_WEIGHTS = {
    "DOKTER": 0.242406,
    "PI_RATE_BIAS": 0.281205,
    "KEEPER": 0.135398,
    "ESPN_FPI": 0.163639,
    "PIGSKIN_INDEX": 0.114519,
}

def _extended_atoms(g: pd.DataFrame, dashboard_module=None, *, for_live: bool=False, market: str | None=None,
                    enforce_support_floor: bool=True) -> list[dict[str,Any]]:
    """Leak-safe NCAAF System Miner atom catalog.

    Historical mode applies support floors so sparse identities cannot flood the
    search. Live mode materializes the same named atoms without sample-size
    filtering so a frozen/confirmed rule can be evaluated on one current game.
    Unknown/unavailable inputs fail closed (the atom exists only when its source
    field is actually present).
    """
    # Materialize deterministic Pathi/Big Al flags directly on the Miner frame.
    # The dashboard's historical W/L engine uses a richer state frame, while the
    # Miner cache is intentionally lean.  Without this bridge the systems can be
    # graded correctly yet appear as zero Miner atoms.
    _mkt0=str(market or "").lower().strip()
    if _mkt0 in {"", "spreads"} and dashboard_module is not None:
        try:
            _need=not any(str(c).startswith(("Pathi_FB_","BigAl_CF")) for c in g.columns)
            if _need:
                _eg=g.copy()
                if "Sport" not in _eg.columns: _eg["Sport"]="NCAAF"
                if "Market" not in _eg.columns: _eg["Market"]="spreads"
                if "Value" not in _eg.columns:
                    for _c in ("Spread_Value","Current_Spread","Consensus_Open_Spread","Opening_Spread"):
                        if _c in _eg.columns: _eg["Value"]=pd.to_numeric(_eg[_c],errors="coerce"); break
                if "Spread_Value" not in _eg.columns and "Value" in _eg.columns: _eg["Spread_Value"]=pd.to_numeric(_eg["Value"],errors="coerce")
                if "Opening_Spread" not in _eg.columns and "Consensus_Open_Spread" in _eg.columns: _eg["Opening_Spread"]=pd.to_numeric(_eg["Consensus_Open_Spread"],errors="coerce")
                if "Current_Total" not in _eg.columns:
                    for _c in ("Total_Value","Consensus_Open_Total","Opening_Total"):
                        if _c in _eg.columns: _eg["Current_Total"]=pd.to_numeric(_eg[_c],errors="coerce"); break
                if "Is_Regular_Season" not in _eg.columns: _eg["Is_Regular_Season"]=1
                if "Team_Game_Number" not in _eg.columns:
                    for _c in ("Team_Game_Number_Prior","Context_Team_Games_Prior","Game_Number_Prior"):
                        if _c in _eg.columns:
                            _eg["Team_Game_Number"]=pd.to_numeric(_eg[_c],errors="coerce")+1; break
                if "Revenge_Flag_Current" not in _eg.columns:
                    for _c in ("Revenge_Flag","Revenge_Flag_CurrentOrPriorSeason"):
                        if _c in _eg.columns: _eg["Revenge_Flag_Current"]=pd.to_numeric(_eg[_c],errors="coerce"); break
                if hasattr(dashboard_module,"add_pathi_football_key_features"):
                    try:
                        _eg=dashboard_module.add_pathi_football_key_features(_eg)
                    except Exception:
                        pass
                # Preserve successful Pathi materialization even if the broader
                # multi-sport Big Al rule builder cannot run on the lean frame.
                g=_eg
                if hasattr(dashboard_module,"add_pathi_bigal_rule_flags"):
                    try:
                        g=dashboard_module.add_pathi_bigal_rule_flags(g)
                    except Exception:
                        pass
        except Exception:
            # Fail closed: exact side-bridge / legacy Miner atoms remain available.
            pass

    atoms=[]; names=set()

    # Keep the legacy dashboard atom catalog when available for exact continuity.
    # Live evaluation cannot rely on it because the legacy helper intentionally
    # suppresses atoms with fewer than 20 historical matches, so every important
    # atom is also reproduced below in this module.
    if (not for_live) and dashboard_module is not None and hasattr(dashboard_module,"_v1355_system_atoms"):
        try:
            for a in dashboard_module._v1355_system_atoms(g):
                nm=str(a["name"])
                if nm in names: continue
                atoms.append({"name":nm,"family":str(a["family"]),"mask":np.asarray(a["mask"],dtype=bool),"description":str(a.get("description") or nm)})
                names.add(nm)
        except Exception:
            pass

    def has(*cols): return any(c in g.columns for c in cols)
    def nfirst(*cols):
        out=pd.Series(np.nan,index=g.index,dtype=float)
        for c in cols:
            if c not in g.columns: continue
            v=pd.to_numeric(g[c],errors="coerce")
            out=out.where(out.notna(),v)
        return out
    def tfirst(*cols):
        out=pd.Series("",index=g.index,dtype=str)
        for c in cols:
            if c not in g.columns: continue
            v=g[c].astype(str).str.upper().str.strip().replace({"NAN":"","NONE":"","<NA>":""})
            out=out.where(out.ne(""),v)
        return out
    def add(name,family,mask,desc=None,min_n=30,source_ok=True):
        if name in names or not source_ok: return
        mm=pd.Series(mask,index=g.index).fillna(False).astype(bool).to_numpy()
        if for_live or (not enforce_support_floor) or (min_n<=int(mm.sum())<len(g)):
            atoms.append({"name":name,"family":family,"mask":mm,"description":desc or name}); names.add(name)

    sp=nfirst("Consensus_Open_Spread","Opening_Spread")
    tot=nfirst("Consensus_Open_Total","Opening_Total")
    week=nfirst("Context_Week","Week")
    game_no=nfirst("Team_Game_Number_Prior","Game_Number_Prior","Context_Team_Games_Prior")
    is_home=nfirst("Is_Home")

    # V2.26 expert-observation context bridge. These are generic pregame states,
    # not Big Al-specific rules. Historical close/current prices are pre-kickoff
    # market observations; live uses the current Move Master quote when present.
    current_sp=nfirst("Spread_Value","Current_Spread")
    current_tot=nfirst("Current_Total","Total_Value")
    # Never use closing lines to explain a bet graded at an earlier/opening line.
    # Prefer explicit leakage-safe as-of movement fields; otherwise derive from
    # a current snapshot only. If neither exists historically, movement atoms are
    # unavailable and the Miner correctly cannot qualify them yet.
    spread_move=nfirst("Line_Move_From_Open","Spread_Move_From_Open")
    if not spread_move.notna().any() and current_sp.notna().any() and sp.notna().any(): spread_move=current_sp-sp
    total_move=nfirst("Total_Move_From_Open")
    if not total_move.notna().any() and current_tot.notna().any() and tot.notna().any(): total_move=current_tot-tot

    prev_pf=nfirst("Prev_Team_Score","Pregame_Prev_Team_Score","Context_Prev_Team_Score","Prev_Points_For")
    prev_pa=nfirst("Prev_Opponent_Score","Pregame_Prev_Opponent_Score","Context_Prev_Opponent_Score","Prev_Points_Against")
    opp_prev_pf=nfirst("Opp_Prev_Team_Score","Opp_Pregame_Prev_Team_Score","Context_Opp_Prev_Team_Score","Opp_Prev_Points_For")
    opp_prev_pa=nfirst("Opp_Prev_Opponent_Score","Opp_Pregame_Prev_Opponent_Score","Context_Opp_Prev_Opponent_Score","Opp_Prev_Points_Against")
    team_ats_pct_prior=nfirst("ATS_WinPct_Prior","Team_ATS_WinPct_Prior","ATS_CoverPct_Prior")
    opp_ats_pct_prior=nfirst("Opp_ATS_WinPct_Prior","Opponent_ATS_WinPct_Prior","Opp_ATS_CoverPct_Prior")
    derived_prev_dog=pd.Series(np.nan,index=g.index,dtype=float)
    derived_opp_prev_dog=pd.Series(np.nan,index=g.index,dtype=float)

    # If the cache does not already expose prior score/ATS-record fields, derive
    # them by shifting completed game rows inside team-season chronology. Only
    # prior games are used; current outcomes never enter the current row's state.
    if (not for_live) and any(c in g.columns for c in ("Team_Norm","Team")) and "Season" in g.columns:
        _need_prior=not (prev_pf.notna().any() and prev_pa.notna().any() and team_ats_pct_prior.notna().any())
        if _need_prior:
            try:
                _team=tfirst("Team_Norm","Team")
                _opp=tfirst("Opponent_Norm","Opponent")
                _season=nfirst("Season")
                _date=pd.to_datetime(g.get("Game_Date",g.get("Game_Start",pd.Series(pd.NaT,index=g.index))),errors="coerce",utc=True)
                _pf=nfirst("Team_Score","Points_For")
                _pa=nfirst("Opponent_Score","Points_Against")
                _am=nfirst("Actual_Margin")
                if not _am.notna().any(): _am=_pf-_pa
                _ats_margin=_am+sp
                _tmp=pd.DataFrame({"idx":np.arange(len(g)),"team":_team,"opp":_opp,"season":_season,"date":_date,"pf":_pf,"pa":_pa,"dog":sp.gt(0).astype(float),"ats_margin":_ats_margin})
                _tmp=_tmp.sort_values(["team","season","date","idx"],kind="stable")
                _tmp["prev_pf"]=_tmp.groupby(["team","season"],sort=False,dropna=False)["pf"].shift(1)
                _tmp["prev_pa"]=_tmp.groupby(["team","season"],sort=False,dropna=False)["pa"].shift(1)
                _tmp["prev_dog"]=_tmp.groupby(["team","season"],sort=False,dropna=False)["dog"].shift(1)
                _tmp["ats_pct_prior"]=np.nan
                for (_t,_sy),_gg in _tmp.groupby(["team","season"],sort=False,dropna=False):
                    wins=0; graded=0
                    for _ix in _gg.index:
                        _tmp.at[_ix,"ats_pct_prior"]=(wins/graded) if graded else np.nan
                        _m=_tmp.at[_ix,"ats_margin"]
                        if pd.notna(_m) and not np.isclose(float(_m),0.0,atol=1e-9):
                            graded+=1; wins+=int(float(_m)>0)
                _byidx=_tmp.set_index("idx")
                def _restore(col):
                    return pd.Series([_byidx.at[i,col] if i in _byidx.index else np.nan for i in range(len(g))],index=g.index,dtype=float)
                if not prev_pf.notna().any(): prev_pf=_restore("prev_pf")
                if not prev_pa.notna().any(): prev_pa=_restore("prev_pa")
                if not team_ats_pct_prior.notna().any(): team_ats_pct_prior=_restore("ats_pct_prior")
                derived_prev_dog=_restore("prev_dog")
                # Mirror the opponent's prior state from its row in the same physical game.
                _lookup={}
                for _i in range(len(g)):
                    _k=(str(_season.iloc[_i]),str(_date.iloc[_i]),str(_team.iloc[_i]))
                    _lookup[_k]={"pf":prev_pf.iloc[_i],"pa":prev_pa.iloc[_i],"ats":team_ats_pct_prior.iloc[_i],"dog":derived_prev_dog.iloc[_i]}
                _opf=[]; _opa=[]; _oats=[]; _odog=[]
                for _i in range(len(g)):
                    _v=_lookup.get((str(_season.iloc[_i]),str(_date.iloc[_i]),str(_opp.iloc[_i])),{})
                    _opf.append(_v.get("pf",np.nan)); _opa.append(_v.get("pa",np.nan)); _oats.append(_v.get("ats",np.nan)); _odog.append(_v.get("dog",np.nan))
                if not opp_prev_pf.notna().any(): opp_prev_pf=pd.Series(_opf,index=g.index,dtype=float)
                if not opp_prev_pa.notna().any(): opp_prev_pa=pd.Series(_opa,index=g.index,dtype=float)
                if not opp_ats_pct_prior.notna().any(): opp_ats_pct_prior=pd.Series(_oats,index=g.index,dtype=float)
                derived_opp_prev_dog=pd.Series(_odog,index=g.index,dtype=float)
            except Exception:
                pass

    # Core market role / price regimes.
    add("HOME","VENUE",is_home.eq(1),source_ok=has("Is_Home"))
    add("ROAD","VENUE",is_home.eq(0),source_ok=has("Is_Home"))
    add("CURRENT_DOG","MARKET_ROLE",sp.gt(0),source_ok=has("Consensus_Open_Spread","Opening_Spread"))
    add("CURRENT_FAVORITE","MARKET_ROLE",sp.lt(0),source_ok=has("Consensus_Open_Spread","Opening_Spread"))
    for lo,hi in ((0,3),(3,7),(7,10),(10,14),(14,99)):
        add(f"DOG_{lo}_{hi}","MARKET_PRICE",sp.gt(lo)&sp.le(hi),source_ok=has("Consensus_Open_Spread","Opening_Spread"))
        add(f"FAV_{lo}_{hi}","MARKET_PRICE",(-sp).gt(lo)&(-sp).le(hi),source_ok=has("Consensus_Open_Spread","Opening_Spread"))
    # V2.23 season-record/desperation pricing vocabulary. Spread only.
    # All thresholds share MARKET_PRICE so correlated cut points cannot stack
    # inside a single mined rule.
    if market=="spreads":
        for cut,label in ((6.5,"6P5"),(7.0,"7"),(8.0,"8"),(9.0,"9"),(10.0,"10")):
            add(f"DOG_{label}_PLUS","MARKET_PRICE",sp.ge(cut),source_ok=has("Consensus_Open_Spread","Opening_Spread"),min_n=20)
        _spread_move_src=bool(spread_move.notna().any())
        add("SPREAD_MOVED_TOWARD_TEAM_1_PLUS","OBS_SPREAD_MARKET_DIRECTION",spread_move.le(-1.0),desc="current/close spread moved >=1 point toward team from opener",source_ok=_spread_move_src,min_n=20)
        add("SPREAD_MOVED_TOWARD_TEAM_2_PLUS","OBS_SPREAD_MARKET_DIRECTION",spread_move.le(-2.0),desc="current/close spread moved >=2 points toward team from opener",source_ok=_spread_move_src,min_n=20)
        add("SPREAD_MOVED_AWAY_FROM_TEAM_1_PLUS","OBS_SPREAD_MARKET_DIRECTION",spread_move.ge(1.0),desc="current/close spread moved >=1 point away from team from opener",source_ok=_spread_move_src,min_n=20)
        add("SPREAD_MOVED_AWAY_FROM_TEAM_2_PLUS","OBS_SPREAD_MARKET_DIRECTION",spread_move.ge(2.0),desc="current/close spread moved >=2 points away from team from opener",source_ok=_spread_move_src,min_n=20)
        _flip_src=bool(sp.notna().any() and current_sp.notna().any())
        add("OPENED_DOG_NOW_FAVORITE","OBS_SPREAD_MARKET_DIRECTION",sp.gt(0)&current_sp.lt(0),desc="home-oriented team opened underdog and is now favorite across zero",source_ok=_flip_src,min_n=20)
        add("OPENED_FAVORITE_NOW_DOG","OBS_SPREAD_MARKET_DIRECTION",sp.lt(0)&current_sp.gt(0),desc="home-oriented team opened favorite and is now underdog across zero",source_ok=_flip_src,min_n=20)
        add("SPREAD_CROSSED_ZERO","OBS_SPREAD_MARKET_DIRECTION",((sp.gt(0)&current_sp.lt(0))|(sp.lt(0)&current_sp.gt(0))),desc="market crossed pick'em from opener to current quote",source_ok=_flip_src,min_n=20)
    for lo,hi in ((0,45),(45,52),(52,60),(60,99)):
        add(f"TOTAL_{lo}_{hi}","TOTAL_REGIME",tot.ge(lo)&tot.lt(hi),source_ok=has("Consensus_Open_Total","Opening_Total"))
    if market=="totals":
        add("TOTAL_55_PLUS","TOTAL_REGIME",tot.ge(55),source_ok=has("Consensus_Open_Total","Opening_Total"),min_n=20)
        add("TOTAL_58_PLUS","TOTAL_REGIME",tot.ge(58),source_ok=has("Consensus_Open_Total","Opening_Total"),min_n=20)
        _total_move_src=bool(total_move.notna().any())
        for _cut,_lbl in ((1.0,"1"),(2.0,"2"),(3.0,"3")):
            add(f"TOTAL_MOVED_DOWN_{_lbl}_PLUS","OBS_TOTAL_MARKET_DIRECTION",total_move.le(-_cut),desc=f"current/close total moved down >= {_cut:g} from opener",source_ok=_total_move_src,min_n=20)
            add(f"TOTAL_MOVED_UP_{_lbl}_PLUS","OBS_TOTAL_MARKET_DIRECTION",total_move.ge(_cut),desc=f"current/close total moved up >= {_cut:g} from opener",source_ok=_total_move_src,min_n=20)

    # V2.32 cross-market structure. The spread uses the standard team-side
    # convention (negative=favorite), so implied team points=(total-spread)/2.
    # This directly tests spread/total consistency and the published low-implied-
    # score/censoring hypothesis without forcing a direction in advance.
    if market in {"spreads","totals"}:
        _xm_ok=sp.notna()&tot.notna()&tot.gt(0)
        _imp_team=(tot-sp)/2.0; _imp_opp=(tot+sp)/2.0; _ratio=sp.abs()/tot.replace(0,np.nan)
        for _cut in (7,10,14):
            add(f"IMPLIED_TEAM_SCORE_LE_{_cut}","CROSS_MARKET_STRUCTURE",_xm_ok&_imp_team.le(_cut),source_ok=bool(_xm_ok.any()),min_n=20)
            add(f"IMPLIED_OPP_SCORE_LE_{_cut}","CROSS_MARKET_STRUCTURE",_xm_ok&_imp_opp.le(_cut),source_ok=bool(_xm_ok.any()),min_n=20)
        add("SPREAD_TOTAL_RATIO_25P_PLUS","CROSS_MARKET_STRUCTURE",_xm_ok&_ratio.ge(.25),source_ok=bool(_xm_ok.any()),min_n=20)
        add("SPREAD_TOTAL_RATIO_35P_PLUS","CROSS_MARKET_STRUCTURE",_xm_ok&_ratio.ge(.35),source_ok=bool(_xm_ok.any()),min_n=20)
        add("BIG_FAVORITE_LOW_TOTAL","CROSS_MARKET_STRUCTURE",_xm_ok&sp.le(-14)&tot.le(48),source_ok=bool(_xm_ok.any()),min_n=20)
        add("BIG_DOG_LOW_IMPLIED_SCORE","CROSS_MARKET_STRUCTURE",_xm_ok&sp.ge(14)&_imp_team.le(14),source_ok=bool(_xm_ok.any()),min_n=20)
        add("BIG_FAVORITE_LOW_IMPLIED_OPP","CROSS_MARKET_STRUCTURE",_xm_ok&sp.le(-14)&_imp_opp.le(14),source_ok=bool(_xm_ok.any()),min_n=20)

    # Timing / schedule / rest.
    add("EARLY_SEASON_WK1_4","SEASON_TIMING",week.between(1,4),source_ok=has("Context_Week","Week"))
    add("MID_SEASON_WK5_9","SEASON_TIMING",week.between(5,9),source_ok=has("Context_Week","Week"))
    add("LATE_SEASON_WK10_PLUS","SEASON_TIMING",week.ge(10),source_ok=has("Context_Week","Week"))
    add("FIRST_THREE_TEAM_GAMES","SEASON_TIMING",game_no.le(3)&game_no.notna(),source_ok=has("Team_Game_Number_Prior","Game_Number_Prior","Context_Team_Games_Prior"))
    add("GAME_7_PLUS","SEASON_TIMING",game_no.ge(7),source_ok=has("Team_Game_Number_Prior","Game_Number_Prior","Context_Team_Games_Prior"))
    # Team_Game_Number_Prior is completed games entering this row; +1 is
    # the current game number. Exact slots share SEASON_TIMING to avoid duplicate
    # timing votes (for example TEAM_GAME_5 plus MID_SEASON).
    if market=="spreads":
        _current_game_no=game_no+1
        for _n in (3,4,5,6):
            add(f"TEAM_GAME_{_n}","SEASON_TIMING",_current_game_no.eq(_n),source_ok=has("Team_Game_Number_Prior","Game_Number_Prior","Context_Team_Games_Prior"),min_n=20)
    rest=nfirst("Days_Since_Last_Game_System","Days_Since_Last_Game")
    opprest=nfirst("Opp_Days_Since_Last_Game_System","Opp_Days_Since_Last_Game")
    rest_pair=rest.notna()&opprest.notna()
    if for_live or (int(rest_pair.sum())>=100 and (rest[rest_pair]-opprest[rest_pair]).abs().gt(0).any()):
        add("SHORT_REST_6_OR_LESS","REST",rest_pair&rest.le(6),source_ok=has("Days_Since_Last_Game_System","Days_Since_Last_Game"))
        add("REST_8_PLUS","REST",rest_pair&rest.ge(8),source_ok=has("Days_Since_Last_Game_System","Days_Since_Last_Game"))
        add("REST_ADV_2_PLUS","REST",rest_pair&(rest-opprest).ge(2),source_ok=has("Days_Since_Last_Game_System","Days_Since_Last_Game") and has("Opp_Days_Since_Last_Game_System","Opp_Days_Since_Last_Game"))
        add("REST_DISADV_2_PLUS","REST",rest_pair&(rest-opprest).le(-2),source_ok=has("Days_Since_Last_Game_System","Days_Since_Last_Game") and has("Opp_Days_Since_Last_Game_System","Opp_Days_Since_Last_Game"))

    # V2.30 deterministic travel / road-sequence context. Travel comes from the
    # season/game reference table; sequence is reconstructed from known schedule
    # chronology. Missing reference rows simply make these atoms unavailable.
    tmiles=nfirst("Team_Travel_Miles","Travel_Miles")
    omiles=nfirst("Opp_Travel_Miles","Opponent_Travel_Miles")
    _travel_src=bool(tmiles.notna().any() or omiles.notna().any())
    for _cut in (500,1000,1500):
        add(f"TEAM_TRAVEL_{_cut}_PLUS","TRAVEL_CONTEXT",tmiles.ge(_cut),source_ok=tmiles.notna().any(),min_n=20)
        add(f"OPP_TRAVEL_{_cut}_PLUS","TRAVEL_CONTEXT",omiles.ge(_cut),source_ok=omiles.notna().any(),min_n=20)
    _tdiff=tmiles-omiles
    add("TEAM_TRAVEL_DISADV_500_PLUS","TRAVEL_CONTEXT",_tdiff.ge(500),source_ok=_travel_src,min_n=20)
    add("TEAM_TRAVEL_ADV_500_PLUS","TRAVEL_CONTEXT",_tdiff.le(-500),source_ok=_travel_src,min_n=20)
    ttz=nfirst("Team_Time_Zones_Crossed"); otz=nfirst("Opp_Time_Zones_Crossed")
    add("TEAM_CROSSES_2_TZ_PLUS","TRAVEL_CONTEXT",ttz.ge(2),source_ok=ttz.notna().any(),min_n=20)
    add("OPP_CROSSES_2_TZ_PLUS","TRAVEL_CONTEXT",otz.ge(2),source_ok=otz.notna().any(),min_n=20)
    add("TEAM_TRAVEL_EASTWARD","TRAVEL_CONTEXT",nfirst("Team_Travel_Eastward").eq(1),source_ok=has("Team_Travel_Eastward"),min_n=20)
    add("TEAM_TRAVEL_WESTWARD","TRAVEL_CONTEXT",nfirst("Team_Travel_Westward").eq(1),source_ok=has("Team_Travel_Westward"),min_n=20)
    add("OPP_TRAVEL_EASTWARD","TRAVEL_CONTEXT",nfirst("Opp_Travel_Eastward").eq(1),source_ok=has("Opp_Travel_Eastward"),min_n=20)
    add("OPP_TRAVEL_WESTWARD","TRAVEL_CONTEXT",nfirst("Opp_Travel_Westward").eq(1),source_ok=has("Opp_Travel_Westward"),min_n=20)
    add("TEAM_BACK_TO_BACK_ROAD","ROAD_SEQUENCE",nfirst("Team_Back_To_Back_Road").eq(1),source_ok=has("Team_Back_To_Back_Road"),min_n=20)
    add("OPP_BACK_TO_BACK_ROAD","ROAD_SEQUENCE",nfirst("Opp_Back_To_Back_Road").eq(1),source_ok=has("Opp_Back_To_Back_Road"),min_n=20)
    add("TEAM_2PLUS_ROAD_LAST3","ROAD_SEQUENCE",nfirst("Team_Road_Games_Last3").ge(2),source_ok=has("Team_Road_Games_Last3"),min_n=20)
    add("OPP_2PLUS_ROAD_LAST3","ROAD_SEQUENCE",nfirst("Opp_Road_Games_Last3").ge(2),source_ok=has("Opp_Road_Games_Last3"),min_n=20)
    add("TEAM_THIRD_ROAD_IN4","ROAD_SEQUENCE",nfirst("Team_Third_Road_In4").eq(1),source_ok=has("Team_Third_Road_In4"),min_n=20)
    add("OPP_THIRD_ROAD_IN4","ROAD_SEQUENCE",nfirst("Opp_Third_Road_In4").eq(1),source_ok=has("Opp_Third_Road_In4"),min_n=20)

    # V2.32 CFBD personnel, advanced-efficiency, altitude and weather context.
    # All game-derived CFBD fields are shift(1) priors created by the standalone
    # loader. Personnel/talent are preseason team-season values. Unknown fields
    # simply do not generate atoms (fail closed).
    _cf_games=nfirst("CFBD_Games_Prior")
    _ret=nfirst("CFBD_Returning_Pct_PPA"); _rost=nfirst("CFBD_Roster_ALL_Retention")
    add("CFBD_RETURNING_PPA_HIGH_70","CFBD_ROSTER_CONTINUITY",_ret.ge(.70),source_ok=_ret.notna().any(),min_n=20)
    add("CFBD_RETURNING_PPA_LOW_45","CFBD_ROSTER_CONTINUITY",_ret.le(.45)&_ret.notna(),source_ok=_ret.notna().any(),min_n=20)
    add("CFBD_ROSTER_RETENTION_HIGH_70","CFBD_ROSTER_CONTINUITY",_rost.ge(.70),source_ok=_rost.notna().any(),min_n=20)
    add("CFBD_ROSTER_RETENTION_LOW_50","CFBD_ROSTER_CONTINUITY",_rost.le(.50)&_rost.notna(),source_ok=_rost.notna().any(),min_n=20)
    for _unit,_hi,_lo in (("OL",.70,.50),("SKILL",.70,.50),("FRONT7",.70,.50),("SECONDARY",.70,.50)):
        _rv=nfirst(f"CFBD_Roster_{_unit}_Retention")
        add(f"CFBD_{_unit}_CONTINUITY_HIGH","CFBD_ROSTER_CONTINUITY",_rv.ge(_hi),source_ok=_rv.notna().any(),min_n=20)
        add(f"CFBD_{_unit}_CONTINUITY_LOW","CFBD_ROSTER_CONTINUITY",_rv.le(_lo)&_rv.notna(),source_ok=_rv.notna().any(),min_n=20)

    _qbr=nfirst("CFBD_QB_Returning_Flag"); _qbp=nfirst("CFBD_QB_Game_PPA_SeasonPrior"); _oqbp=nfirst("CFBD_Opp_QB_Game_PPA_SeasonPrior")
    add("CFBD_QB_RETURNING","CFBD_QB_CONTEXT",_qbr.eq(1),source_ok=_qbr.notna().any(),min_n=20)
    add("CFBD_QB_NOT_RETURNING","CFBD_QB_CONTEXT",_qbr.eq(0)&_qbr.notna(),source_ok=_qbr.notna().any(),min_n=20)
    add("CFBD_QB_PPA_STRONG_015","CFBD_QB_CONTEXT",_cf_games.ge(2)&_qbp.ge(.15),source_ok=_qbp.notna().any(),min_n=20)
    add("CFBD_QB_PPA_NONPOSITIVE","CFBD_QB_CONTEXT",_cf_games.ge(2)&_qbp.le(0)&_qbp.notna(),source_ok=_qbp.notna().any(),min_n=20)
    add("CFBD_QB_PPA_ADV_010","CFBD_QB_CONTEXT",_cf_games.ge(2)&(_qbp-_oqbp).ge(.10),source_ok=_qbp.notna().any() and _oqbp.notna().any(),min_n=20)
    add("CFBD_PORTAL_IN_QB","CFBD_QB_CONTEXT",nfirst("CFBD_Portal_In_QB_Count").ge(1),source_ok=has("CFBD_Portal_In_QB_Count"),min_n=20)
    add("CFBD_PORTAL_OUT_QB","CFBD_QB_CONTEXT",nfirst("CFBD_Portal_Out_QB_Count").ge(1),source_ok=has("CFBD_Portal_Out_QB_Count"),min_n=20)

    _pin=nfirst("CFBD_Portal_In_Count"); _pout=nfirst("CFBD_Portal_Out_Count"); _pnet=nfirst("CFBD_Portal_Net_Count")
    add("CFBD_PORTAL_IN_8PLUS","CFBD_PORTAL_CONTEXT",_pin.ge(8),source_ok=_pin.notna().any(),min_n=20)
    add("CFBD_PORTAL_OUT_8PLUS","CFBD_PORTAL_CONTEXT",_pout.ge(8),source_ok=_pout.notna().any(),min_n=20)
    add("CFBD_PORTAL_NET_IN_3PLUS","CFBD_PORTAL_CONTEXT",_pnet.ge(3),source_ok=_pnet.notna().any(),min_n=20)
    add("CFBD_PORTAL_NET_OUT_3PLUS","CFBD_PORTAL_CONTEXT",_pnet.le(-3),source_ok=_pnet.notna().any(),min_n=20)
    _p4=nfirst("CFBD_Portal_In_4StarPlus")-nfirst("CFBD_Portal_Out_4StarPlus")
    add("CFBD_PORTAL_BLUECHIP_NET_POS","CFBD_PORTAL_CONTEXT",_p4.ge(1),source_ok=has("CFBD_Portal_In_4StarPlus") and has("CFBD_Portal_Out_4StarPlus"),min_n=20)
    add("CFBD_PORTAL_BLUECHIP_NET_NEG","CFBD_PORTAL_CONTEXT",_p4.le(-1),source_ok=has("CFBD_Portal_In_4StarPlus") and has("CFBD_Portal_Out_4StarPlus"),min_n=20)
    # Portal quantity is different from portal quality.  Prior-season player PPA
    # and usage are matched to the player's origin team, then ranked within the
    # transfer season to avoid brittle raw-scale thresholds.
    _pppct=nfirst("CFBD_Portal_Net_PriorPPA_Pct"); _pupct=nfirst("CFBD_Portal_Net_PriorUsage_Pct")
    add("CFBD_PORTAL_PRIOR_PPA_TOP25","CFBD_PORTAL_CONTEXT",_pppct.ge(.75),source_ok=_pppct.notna().any(),min_n=20)
    add("CFBD_PORTAL_PRIOR_PPA_BOTTOM25","CFBD_PORTAL_CONTEXT",_pppct.le(.25)&_pppct.notna(),source_ok=_pppct.notna().any(),min_n=20)
    add("CFBD_PORTAL_PRIOR_USAGE_TOP25","CFBD_PORTAL_CONTEXT",_pupct.ge(.75),source_ok=_pupct.notna().any(),min_n=20)
    add("CFBD_PORTAL_PRIOR_USAGE_BOTTOM25","CFBD_PORTAL_CONTEXT",_pupct.le(.25)&_pupct.notna(),source_ok=_pupct.notna().any(),min_n=20)
    _qinppa=nfirst("CFBD_Portal_In_QB_Prior_TotalPPA")
    add("CFBD_PORTAL_IN_QB_PRIOR_PPA_POS","CFBD_QB_CONTEXT",_qinppa.gt(0),source_ok=_qinppa.notna().any(),min_n=20)

    _trank=nfirst("CFBD_Talent_Rank"); _tadv=nfirst("CFBD_Matchup_Talent_Rank_Adv"); _radv=nfirst("CFBD_Matchup_Recruit_Rank_Adv")
    add("CFBD_TALENT_TOP25","CFBD_TALENT_RECRUITING",_trank.le(25)&_trank.notna(),source_ok=_trank.notna().any(),min_n=20)
    add("CFBD_TALENT_RANK_ADV_20PLUS","CFBD_TALENT_RECRUITING",_tadv.ge(20),source_ok=_tadv.notna().any(),min_n=20)
    add("CFBD_TALENT_RANK_DISADV_20PLUS","CFBD_TALENT_RECRUITING",_tadv.le(-20),source_ok=_tadv.notna().any(),min_n=20)
    add("CFBD_RECRUIT_RANK_ADV_20PLUS","CFBD_TALENT_RECRUITING",_radv.ge(20),source_ok=_radv.notna().any(),min_n=20)
    add("CFBD_RECRUIT_RANK_DISADV_20PLUS","CFBD_TALENT_RECRUITING",_radv.le(-20),source_ok=_radv.notna().any(),min_n=20)

    # V2.34 broader CFBD-only personnel/talent context. These are season-static
    # or prior-season fields from CollegeFootballData and therefore remain
    # available before the target season/game.
    _rpass=nfirst("CFBD_Returning_Pct_Pass_PPA"); _rrush=nfirst("CFBD_Returning_Pct_Rush_PPA"); _rrecv=nfirst("CFBD_Returning_Pct_Receive_PPA")
    add("CFBD_RETURNING_PASS_PPA_HIGH_70","CFBD_ROSTER_CONTINUITY",_rpass.ge(.70),source_ok=_rpass.notna().any(),min_n=20)
    add("CFBD_RETURNING_PASS_PPA_LOW_45","CFBD_ROSTER_CONTINUITY",_rpass.le(.45)&_rpass.notna(),source_ok=_rpass.notna().any(),min_n=20)
    add("CFBD_RETURNING_RUSH_PPA_HIGH_70","CFBD_ROSTER_CONTINUITY",_rrush.ge(.70),source_ok=_rrush.notna().any(),min_n=20)
    add("CFBD_RETURNING_RECEIVE_PPA_HIGH_70","CFBD_ROSTER_CONTINUITY",_rrecv.ge(.70),source_ok=_rrecv.notna().any(),min_n=20)
    _retppa=nfirst("CFBD_Prior_PPA_Return_Pct"); _retuse=nfirst("CFBD_Prior_Usage_Return_Pct")
    add("CFBD_PRIOR_PPA_RETURN_70PLUS","CFBD_PLAYER_CONTINUITY",_retppa.ge(.70),source_ok=_retppa.notna().any(),min_n=20)
    add("CFBD_PRIOR_PPA_RETURN_45MINUS","CFBD_PLAYER_CONTINUITY",_retppa.le(.45)&_retppa.notna(),source_ok=_retppa.notna().any(),min_n=20)
    add("CFBD_PRIOR_USAGE_RETURN_70PLUS","CFBD_PLAYER_CONTINUITY",_retuse.ge(.70),source_ok=_retuse.notna().any(),min_n=20)
    add("CFBD_PRIOR_USAGE_RETURN_45MINUS","CFBD_PLAYER_CONTINUITY",_retuse.le(.45)&_retuse.notna(),source_ok=_retuse.notna().any(),min_n=20)
    _topppa=nfirst("CFBD_Prior_TopPPA_Returned"); _topuse=nfirst("CFBD_Prior_TopUsage_Returned"); _hilost=nfirst("CFBD_Prior_HighUsage_Lost_Count")
    add("CFBD_TOP_PPA_PLAYER_RETURNED","CFBD_PLAYER_CONTINUITY",_topppa.eq(1),source_ok=_topppa.notna().any(),min_n=20)
    add("CFBD_TOP_PPA_PLAYER_LOST","CFBD_PLAYER_CONTINUITY",_topppa.eq(0)&_topppa.notna(),source_ok=_topppa.notna().any(),min_n=20)
    add("CFBD_TOP_USAGE_PLAYER_LOST","CFBD_PLAYER_CONTINUITY",_topuse.eq(0)&_topuse.notna(),source_ok=_topuse.notna().any(),min_n=20)
    add("CFBD_HIGH_USAGE_LOSSES_2PLUS","CFBD_PLAYER_CONTINUITY",_hilost.ge(2),source_ok=_hilost.notna().any(),min_n=20)
    _conc=nfirst("CFBD_Prior_Top3_Usage_Share")
    add("CFBD_PRIOR_USAGE_CONCENTRATED_TOP3_60PLUS","CFBD_PLAYER_CONTINUITY",_conc.ge(.60),source_ok=_conc.notna().any(),min_n=20)

    _prating=nfirst("CFBD_Portal_Net_Rating"); _pnetppa=nfirst("CFBD_Portal_Net_Prior_TotalPPA"); _pnetuse=nfirst("CFBD_Portal_Net_Prior_Usage")
    add("CFBD_PORTAL_NET_RATING_POS","CFBD_PORTAL_CONTEXT",_prating.gt(0),source_ok=_prating.notna().any(),min_n=20)
    add("CFBD_PORTAL_NET_RATING_NEG","CFBD_PORTAL_CONTEXT",_prating.lt(0),source_ok=_prating.notna().any(),min_n=20)
    add("CFBD_PORTAL_NET_PRIOR_PPA_POS","CFBD_PORTAL_CONTEXT",_pnetppa.gt(0),source_ok=_pnetppa.notna().any(),min_n=20)
    add("CFBD_PORTAL_NET_PRIOR_PPA_NEG","CFBD_PORTAL_CONTEXT",_pnetppa.lt(0),source_ok=_pnetppa.notna().any(),min_n=20)
    add("CFBD_PORTAL_NET_PRIOR_USAGE_POS","CFBD_PORTAL_CONTEXT",_pnetuse.gt(0),source_ok=_pnetuse.notna().any(),min_n=20)

    _taladv=nfirst("CFBD_Matchup_Talent_Adv"); _recadv=nfirst("CFBD_Matchup_Recruit_Adv")
    add("CFBD_TALENT_POINTS_ADV_100PLUS","CFBD_TALENT_RECRUITING",_taladv.ge(100),source_ok=_taladv.notna().any(),min_n=20)
    add("CFBD_TALENT_POINTS_DISADV_100PLUS","CFBD_TALENT_RECRUITING",_taladv.le(-100),source_ok=_taladv.notna().any(),min_n=20)
    add("CFBD_RECRUIT_POINTS_ADV_40PLUS","CFBD_TALENT_RECRUITING",_recadv.ge(40),source_ok=_recadv.notna().any(),min_n=20)

    # Prior-season public rating context only. Same-season retrospective SP/FPI/
    # SRS/CORE values are never exposed by the loader for historical selection.
    for _nm,_col,_cut in (("SP","CFBD_Matchup_PriorYear_SP_Adv",5.0),("SRS","CFBD_Matchup_PriorYear_SRS_Adv",5.0),("FPI","CFBD_Matchup_PriorYear_FPI_Adv",5.0),("CORE","CFBD_Matchup_PriorYear_CORE_Adv",5.0)):
        _rv=nfirst(_col)
        add(f"CFBD_PRIORYEAR_{_nm}_ADV_5PLUS","CFBD_RATINGS_CONTEXT",_rv.ge(_cut),source_ok=_rv.notna().any(),min_n=20)
        add(f"CFBD_PRIORYEAR_{_nm}_DISADV_5PLUS","CFBD_RATINGS_CONTEXT",_rv.le(-_cut),source_ok=_rv.notna().any(),min_n=20)

    _nppa=nfirst("CFBD_Season_Net_PPA_Prior"); _nppad=nfirst("CFBD_Matchup_Net_PPA_Adv")
    _nsucc=nfirst("CFBD_Matchup_Net_Success_Adv"); _nexpl=nfirst("CFBD_Matchup_Net_Explosiveness_Adv")
    add("CFBD_NET_PPA_POS_010","CFBD_ADVANCED_EFFICIENCY",_cf_games.ge(3)&_nppa.ge(.10),source_ok=_nppa.notna().any(),min_n=20)
    add("CFBD_NET_PPA_NEG_010","CFBD_ADVANCED_EFFICIENCY",_cf_games.ge(3)&_nppa.le(-.10),source_ok=_nppa.notna().any(),min_n=20)
    add("CFBD_NET_PPA_ADV_010","CFBD_ADVANCED_EFFICIENCY",_cf_games.ge(3)&_nppad.ge(.10),source_ok=_nppad.notna().any(),min_n=20)
    add("CFBD_NET_PPA_DISADV_010","CFBD_ADVANCED_EFFICIENCY",_cf_games.ge(3)&_nppad.le(-.10),source_ok=_nppad.notna().any(),min_n=20)
    add("CFBD_NET_SUCCESS_ADV_05","CFBD_ADVANCED_EFFICIENCY",_cf_games.ge(3)&_nsucc.ge(.05),source_ok=_nsucc.notna().any(),min_n=20)
    add("CFBD_NET_SUCCESS_DISADV_05","CFBD_ADVANCED_EFFICIENCY",_cf_games.ge(3)&_nsucc.le(-.05),source_ok=_nsucc.notna().any(),min_n=20)
    add("CFBD_NET_EXPLOSIVENESS_ADV_010","CFBD_ADVANCED_EFFICIENCY",_cf_games.ge(3)&_nexpl.ge(.10),source_ok=_nexpl.notna().any(),min_n=20)

    _r3=nfirst("CFBD_Recent3_Net_PPA_Prior")
    add("CFBD_RECENT3_NET_PPA_UP_08","CFBD_ADVANCED_TREND",_cf_games.ge(3)&(_r3-_nppa).ge(.08),source_ok=_r3.notna().any() and _nppa.notna().any(),min_n=20)
    add("CFBD_RECENT3_NET_PPA_DOWN_08","CFBD_ADVANCED_TREND",_cf_games.ge(3)&(_r3-_nppa).le(-.08),source_ok=_r3.notna().any() and _nppa.notna().any(),min_n=20)

    _opass=nfirst("CFBD_Season_Off_Pass_PPA_Prior"); _odpass=nfirst("CFBD_Opp_Season_Def_Pass_PPA_Prior")
    _orush=nfirst("CFBD_Season_Off_Rush_PPA_Prior"); _odrush=nfirst("CFBD_Opp_Season_Def_Rush_PPA_Prior")
    add("CFBD_PASS_PPA_MATCHUP_EDGE_010","CFBD_ADVANCED_MATCHUP",_cf_games.ge(3)&(_opass-_odpass).ge(.10),source_ok=_opass.notna().any() and _odpass.notna().any(),min_n=20)
    add("CFBD_RUSH_PPA_MATCHUP_EDGE_010","CFBD_ADVANCED_MATCHUP",_cf_games.ge(3)&(_orush-_odrush).ge(.10),source_ok=_orush.notna().any() and _odrush.notna().any(),min_n=20)
    _dh=nfirst("CFBD_Season_CFBD_Game_Def_Havoc_Prior"); _ohoa=nfirst("CFBD_Opp_Season_CFBD_Game_Off_Havoc_Allowed_Prior")
    add("CFBD_HAVOC_MATCHUP_STRESS","CFBD_ADVANCED_MATCHUP",_cf_games.ge(3)&_dh.ge(.15)&_ohoa.ge(.15),source_ok=_dh.notna().any() and _ohoa.notna().any(),min_n=20)

    # Deeper CFBD situational efficiency.  These remain curated football states,
    # not a dump of every raw metric into the combinatorial search.
    _qbs=nfirst("CFBD_QB_Game_Pass_Success_SeasonPrior"); _oqbs=nfirst("CFBD_Opp_QB_Game_Pass_Success_SeasonPrior")
    add("CFBD_QB_PASS_SUCCESS_50PLUS","CFBD_QB_CONTEXT",_cf_games.ge(2)&_qbs.ge(.50),source_ok=_qbs.notna().any(),min_n=20)
    add("CFBD_QB_PASS_SUCCESS_ADV_05","CFBD_QB_CONTEXT",_cf_games.ge(2)&(_qbs-_oqbs).ge(.05),source_ok=_qbs.notna().any() and _oqbs.notna().any(),min_n=20)

    _osd=nfirst("CFBD_Season_Off_StandardDown_Success_Prior"); _odsd=nfirst("CFBD_Opp_Season_Def_StandardDown_Success_Prior")
    _opd=nfirst("CFBD_Season_Off_PassingDown_Success_Prior"); _odpd=nfirst("CFBD_Opp_Season_Def_PassingDown_Success_Prior")
    _opow=nfirst("CFBD_Season_Off_PowerSuccess_Prior"); _odpow=nfirst("CFBD_Opp_Season_Def_PowerSuccess_Prior")
    add("CFBD_STANDARD_DOWN_SUCCESS_EDGE_05","CFBD_ADVANCED_MATCHUP",_cf_games.ge(3)&(_osd-_odsd).ge(.05),source_ok=_osd.notna().any() and _odsd.notna().any(),min_n=20)
    add("CFBD_PASSING_DOWN_SUCCESS_EDGE_05","CFBD_ADVANCED_MATCHUP",_cf_games.ge(3)&(_opd-_odpd).ge(.05),source_ok=_opd.notna().any() and _odpd.notna().any(),min_n=20)
    add("CFBD_POWER_SUCCESS_EDGE_10","CFBD_ADVANCED_MATCHUP",_cf_games.ge(3)&(_opow-_odpow).ge(.10),source_ok=_opow.notna().any() and _odpow.notna().any(),min_n=20)

    # PBP-derived, shifted pregame context: field position, drive efficiency,
    # early/passing downs, sacks/dropbacks, explosive plays and scoring chances.
    _ed=nfirst("CFBD_Matchup_EarlyDown_PPA_Adv"); _drv=nfirst("CFBD_Matchup_PPA_Per_Drive_Adv"); _sco=nfirst("CFBD_Matchup_Scoring_Opp_Rate_Adv")
    add("CFBD_EARLY_DOWN_PPA_ADV_08","CFBD_ADVANCED_MATCHUP",_cf_games.ge(3)&_ed.ge(.08),source_ok=_ed.notna().any(),min_n=20)
    add("CFBD_EARLY_DOWN_PPA_DISADV_08","CFBD_ADVANCED_MATCHUP",_cf_games.ge(3)&_ed.le(-.08),source_ok=_ed.notna().any(),min_n=20)
    add("CFBD_PPA_PER_DRIVE_ADV_025","CFBD_ADVANCED_MATCHUP",_cf_games.ge(3)&_drv.ge(.25),source_ok=_drv.notna().any(),min_n=20)
    add("CFBD_SCORING_OPP_RATE_ADV_08","CFBD_ADVANCED_MATCHUP",_cf_games.ge(3)&_sco.ge(.08),source_ok=_sco.notna().any(),min_n=20)
    _fp=nfirst("CFBD_Season_CFBD_Game_Off_Field_Position_Prior"); _ofp=nfirst("CFBD_Opp_Season_CFBD_Game_Off_Field_Position_Prior")
    add("CFBD_FIELD_POSITION_ADV_5YDS","CFBD_ADVANCED_EFFICIENCY",_cf_games.ge(3)&(_fp-_ofp).ge(5),source_ok=_fp.notna().any() and _ofp.notna().any(),min_n=20)
    _sr=nfirst("CFBD_Season_CFBD_Game_Off_Sack_Rate_Prior"); _osr=nfirst("CFBD_Opp_Season_CFBD_Game_Off_Sack_Rate_Prior")
    add("CFBD_SACK_RATE_LOW_04","CFBD_ADVANCED_EFFICIENCY",_cf_games.ge(3)&_sr.le(.04)&_sr.notna(),source_ok=_sr.notna().any(),min_n=20)
    add("CFBD_SACK_RATE_ADV_03","CFBD_ADVANCED_MATCHUP",_cf_games.ge(3)&(_osr-_sr).ge(.03),source_ok=_sr.notna().any() and _osr.notna().any(),min_n=20)
    _x20=nfirst("CFBD_Season_CFBD_Game_Off_Explosive20_Rate_Prior"); _ox20=nfirst("CFBD_Opp_Season_CFBD_Game_Off_Explosive20_Rate_Prior")
    add("CFBD_EXPLOSIVE20_ADV_04","CFBD_ADVANCED_MATCHUP",_cf_games.ge(3)&(_x20-_ox20).ge(.04),source_ok=_x20.notna().any() and _ox20.notna().any(),min_n=20)
    _edr3=nfirst("CFBD_Recent3_CFBD_Game_Off_EarlyDown_PPA_Prior"); _edsea=nfirst("CFBD_Season_CFBD_Game_Off_EarlyDown_PPA_Prior")
    add("CFBD_RECENT3_EARLY_DOWN_UP_08","CFBD_ADVANCED_TREND",_cf_games.ge(3)&(_edr3-_edsea).ge(.08),source_ok=_edr3.notna().any() and _edsea.notna().any(),min_n=20)
    add("CFBD_RECENT3_EARLY_DOWN_DOWN_08","CFBD_ADVANCED_TREND",_cf_games.ge(3)&(_edr3-_edsea).le(-.08),source_ok=_edr3.notna().any() and _edsea.notna().any(),min_n=20)

    _tplays=nfirst("CFBD_Season_Off_Plays_Prior"); _oplays=nfirst("CFBD_Opp_Season_Off_Plays_Prior")
    add("CFBD_TEAM_PACE_70PLUS","CFBD_PACE_CONTEXT",_cf_games.ge(3)&_tplays.ge(70),source_ok=_tplays.notna().any(),min_n=20)
    add("CFBD_BOTH_PACE_65PLUS","CFBD_PACE_CONTEXT",_cf_games.ge(3)&_tplays.ge(65)&_oplays.ge(65),source_ok=_tplays.notna().any() and _oplays.notna().any(),min_n=20)
    add("CFBD_BOTH_PACE_70PLUS","CFBD_PACE_CONTEXT",_cf_games.ge(3)&_tplays.ge(70)&_oplays.ge(70),source_ok=_tplays.notna().any() and _oplays.notna().any(),min_n=20)

    _elo=nfirst("CFBD_Matchup_Elo_Adv")
    add("CFBD_ELO_ADV_75","EXTERNAL_RATINGS_FAMILY",_elo.ge(75),source_ok=_elo.notna().any(),min_n=30)
    add("CFBD_ELO_ADV_125","EXTERNAL_RATINGS_FAMILY",_elo.ge(125),source_ok=_elo.notna().any(),min_n=30)
    add("CFBD_ELO_DISADV_75","EXTERNAL_RATINGS_FAMILY",_elo.le(-75),source_ok=_elo.notna().any(),min_n=30)

    _alt=nfirst("CFBD_Altitude_Gain"); _ve=nfirst("CFBD_Venue_Elevation")
    add("CFBD_ALTITUDE_GAIN_1500_PLUS","CFBD_ALTITUDE_CONTEXT",_alt.ge(1500),source_ok=_alt.notna().any(),min_n=20)
    add("CFBD_ALTITUDE_GAIN_3000_PLUS","CFBD_ALTITUDE_CONTEXT",_alt.ge(3000),source_ok=_alt.notna().any(),min_n=20)
    add("CFBD_HIGH_ALTITUDE_VENUE_4000_PLUS","CFBD_ALTITUDE_CONTEXT",_ve.ge(4000),source_ok=_ve.notna().any(),min_n=20)

    # Historical CFBD weather is observed weather, not an immutable archived
    # pregame forecast. These atoms may be researched/shadowed but are explicitly
    # blocked from live authority below until prospective forecast validation exists.
    _wind=nfirst("CFBD_WindSpeed"); _temp=nfirst("CFBD_Temperature"); _prec=nfirst("CFBD_Precipitation"); _snow=nfirst("CFBD_Snowfall"); _indoors=nfirst("CFBD_Game_Indoors","CFBD_Venue_Dome")
    add("CFBD_WEATHER_WIND_15PLUS","CFBD_WEATHER_OBSERVED",_wind.ge(15),source_ok=_wind.notna().any(),min_n=20)
    add("CFBD_WEATHER_WIND_20PLUS","CFBD_WEATHER_OBSERVED",_wind.ge(20),source_ok=_wind.notna().any(),min_n=20)
    add("CFBD_WEATHER_COLD_35MINUS","CFBD_WEATHER_OBSERVED",_temp.le(35)&_temp.notna(),source_ok=_temp.notna().any(),min_n=20)
    add("CFBD_WEATHER_HOT_90PLUS","CFBD_WEATHER_OBSERVED",_temp.ge(90),source_ok=_temp.notna().any(),min_n=20)
    add("CFBD_WEATHER_PRECIP","CFBD_WEATHER_OBSERVED",_prec.gt(0),source_ok=_prec.notna().any(),min_n=20)
    add("CFBD_WEATHER_SNOW","CFBD_WEATHER_OBSERVED",_snow.gt(0),source_ok=_snow.notna().any(),min_n=10)
    add("CFBD_WEATHER_OUTDOOR_WIND_15PLUS","CFBD_WEATHER_OBSERVED",_wind.ge(15)&~_indoors.eq(1),source_ok=_wind.notna().any(),min_n=20)

    # CFBD schedule/conference structure. This is distinct from the generic
    # SAME_CONFERENCE atom so the focused CFBD lane can test familiarity/streak.
    _cf_same=nfirst("CFBD_Same_Conference")
    _cf_prior=nfirst("CFBD_Conference_Games_Prior"); _cf_streak=nfirst("CFBD_Conference_Game_Streak_Prior")
    add("CFBD_SAME_CONFERENCE","CFBD_CONFERENCE_CONTEXT",_cf_same.eq(1),source_ok=_cf_same.notna().any(),min_n=20)
    add("CFBD_FIRST_CONFERENCE_GAME","CFBD_CONFERENCE_CONTEXT",_cf_same.eq(1)&_cf_prior.eq(0),source_ok=_cf_prior.notna().any(),min_n=20)
    add("CFBD_CONFERENCE_GAME_4PLUS","CFBD_CONFERENCE_CONTEXT",_cf_same.eq(1)&_cf_prior.ge(3),source_ok=_cf_prior.notna().any(),min_n=20)
    add("CFBD_CONFERENCE_STREAK_2PLUS","CFBD_CONFERENCE_CONTEXT",_cf_same.eq(1)&_cf_streak.ge(2),source_ok=_cf_streak.notna().any(),min_n=20)

    # CFBD-only rivalry proxy: repeated recent H2H plus conference familiarity.
    # This supplements (never replaces) any explicit Rivalry_Flag source.
    _h2hn=nfirst("H2H2_Prior_Meetings","H2H_Prior_Meetings_Research","H2H_Meetings_Prior","H2H_Meetings_Prior_Research")
    _h2hd=nfirst("Days_Since_Last_Matchup","Days_Since_Last_Matchup_System","H2H2_Days_Since","Days_Since_Last_H2H","H2H_Days_Since_Last")
    _cf_rival_proxy=_h2hn.ge(3)&_h2hd.le(450)&_h2hd.notna()
    add("CFBD_RIVALRY_PROXY_RECURRING","RIVALRY",_cf_rival_proxy,source_ok=_h2hn.notna().any() and _h2hd.notna().any(),min_n=20)
    add("CFBD_RIVALRY_PROXY_SAME_CONF","RIVALRY",_cf_rival_proxy&_cf_same.eq(1),source_ok=_h2hn.notna().any() and _h2hd.notna().any() and _cf_same.notna().any(),min_n=20)

    # Rivalry / matchup history / revenge.
    riv=tfirst("Rivalry_Flag","Is_Rivalry","Context_Rivalry_Flag")
    if has("Rivalry_Flag","Is_Rivalry","Context_Rivalry_Flag"):
        rv=nfirst("Rivalry_Flag","Is_Rivalry","Context_Rivalry_Flag")
        add("RIVALRY","RIVALRY",rv.eq(1),source_ok=True,min_n=20)
        add("RIVALRY_FAVORITE","RIVALRY",rv.eq(1)&sp.lt(0),source_ok=True,min_n=20)
        add("RIVALRY_DOG","RIVALRY",rv.eq(1)&sp.gt(0),source_ok=True,min_n=20)
        add("RIVALRY_HOME_FAVORITE","RIVALRY",rv.eq(1)&is_home.eq(1)&sp.lt(0),source_ok=True,min_n=20)
        _h2hw=nfirst("H2H_Consecutive_Wins_Prior","H2H_Consecutive_Wins_Prior_Research")
        add("RIVALRY_H2H_WIN_STREAK_3PLUS","RIVALRY",rv.eq(1)&_h2hw.ge(3),source_ok=_h2hw.notna().any(),min_n=20)
    rev=nfirst("Revenge_Flag","Opp_Revenge_Flag_CurrentOrPriorSeason")
    add("REVENGE","MATCHUP_HISTORY",rev.eq(1),source_ok=has("Revenge_Flag","Opp_Revenge_Flag_CurrentOrPriorSeason"),min_n=20)
    h2hd=nfirst("Days_Since_Last_Matchup","Days_Since_Last_Matchup_System","H2H2_Days_Since")
    add("RECENT_H2H_730D","MATCHUP_HISTORY",h2hd.le(730)&h2hd.notna(),source_ok=has("Days_Since_Last_Matchup","Days_Since_Last_Matchup_System","H2H2_Days_Since"),min_n=20)
    h2hm=nfirst("Last_Matchup_Margin","Last_Matchup_SU_Margin_System","H2H2_Prior_Margin_Current_Orientation")
    add("PRIOR_H2H_LOSS","MATCHUP_HISTORY",h2hm.lt(0),source_ok=has("Last_Matchup_Margin","Last_Matchup_SU_Margin_System","H2H2_Prior_Margin_Current_Orientation"),min_n=20)
    add("PRIOR_H2H_WIN","MATCHUP_HISTORY",h2hm.gt(0),source_ok=has("Last_Matchup_Margin","Last_Matchup_SU_Margin_System","H2H2_Prior_Margin_Current_Orientation"),min_n=20)
    meetings=nfirst("H2H2_Prior_Meetings","H2H_Prior_Meetings_Research")
    add("H2H_2_PLUS_MEETINGS","MATCHUP_HISTORY",meetings.ge(2),source_ok=has("H2H2_Prior_Meetings","H2H_Prior_Meetings_Research"),min_n=20)
    depth=nfirst("Revenge_Depth","H2H_Meetings_Since_Last_Win")
    add("REVENGE_DEPTH_2_PLUS","MATCHUP_HISTORY",depth.ge(2),source_ok=has("Revenge_Depth"),min_n=20)
    add("H2H_3_PLUS_SINCE_WIN","MATCHUP_HISTORY",nfirst("H2H_Meetings_Since_Last_Win").ge(3),source_ok=has("H2H_Meetings_Since_Last_Win"),min_n=20)
    last_loss=nfirst("H2H_Last_Loss_Margin")
    add("H2H_LAST_LOSS_14_PLUS","MATCHUP_HISTORY",last_loss.le(-14),source_ok=has("H2H_Last_Loss_Margin"),min_n=20)
    add("H2H_LAST_LOSS_7_PLUS","MATCHUP_HISTORY",last_loss.le(-7),source_ok=has("H2H_Last_Loss_Margin"),min_n=20)
    # Road-side mirror. Same MATCHUP_HISTORY family, therefore correlated variants
    # cannot become multiple independent votes.
    ore=nfirst("Opp_Revenge_Flag")
    add("OPP_REVENGE","MATCHUP_HISTORY",ore.eq(1),source_ok=has("Opp_Revenge_Flag"),min_n=20)
    oh2hm=nfirst("Opp_Last_Matchup_Margin")
    add("OPP_PRIOR_H2H_LOSS","MATCHUP_HISTORY",oh2hm.lt(0),source_ok=has("Opp_Last_Matchup_Margin"),min_n=20)
    add("OPP_PRIOR_H2H_WIN","MATCHUP_HISTORY",oh2hm.gt(0),source_ok=has("Opp_Last_Matchup_Margin"),min_n=20)
    add("OPP_H2H_LAST_LOSS_7_PLUS","MATCHUP_HISTORY",nfirst("Opp_H2H_Last_Loss_Margin").le(-7),source_ok=has("Opp_H2H_Last_Loss_Margin"),min_n=20)
    add("OPP_REVENGE_DEPTH_2_PLUS","MATCHUP_HISTORY",nfirst("Opp_Revenge_Depth").ge(2),source_ok=has("Opp_Revenge_Depth"),min_n=20)
    add("SAME_SEASON_REMATCH","MATCHUP_HISTORY",nfirst("Same_Season_Rematch").eq(1),source_ok=has("Same_Season_Rematch"),min_n=20)
    add("TEAM_H2H_ROLE_FLIP","MATCHUP_HISTORY",nfirst("Prior_H2H_Home_Road_Flip").eq(1),source_ok=has("Prior_H2H_Home_Road_Flip"),min_n=20)
    add("OPP_H2H_ROLE_FLIP","MATCHUP_HISTORY",nfirst("Opp_Prior_H2H_Home_Road_Flip").eq(1),source_ok=has("Opp_Prior_H2H_Home_Road_Flip"),min_n=20)

    # Model-state / market-relative disagreement regimes. Historical values are OOF.
    stat_edge=nfirst("_V1355_STAT_EDGE_POINTS")
    add("STAT_EDGE_2_PLUS","MODEL_STATE",stat_edge.ge(2),source_ok=has("_V1355_STAT_EDGE_POINTS"))
    add("STAT_EDGE_2_MINUS","MODEL_STATE",stat_edge.le(-2),source_ok=has("_V1355_STAT_EDGE_POINTS"))
    add("STAT_EDGE_ABS_4_PLUS","MODEL_STATE",stat_edge.abs().ge(4),source_ok=has("_V1355_STAT_EDGE_POINTS"))
    h2h_gap=nfirst("_V1355_H2H_STAT_MINUS_MARKET")
    add("H2H_STAT_OVER_MARKET_5P","MODEL_STATE",h2h_gap.ge(.05),source_ok=has("_V1355_H2H_STAT_MINUS_MARKET"))
    add("H2H_STAT_UNDER_MARKET_5P","MODEL_STATE",h2h_gap.le(-.05),source_ok=has("_V1355_H2H_STAT_MINUS_MARKET"))
    total_gap=nfirst("_V1355_TOTAL_EDGE_POINTS")
    add("TOTAL_MODEL_OVER_4","MODEL_STATE",total_gap.ge(4),source_ok=has("_V1355_TOTAL_EDGE_POINTS"))
    add("TOTAL_MODEL_UNDER_4","MODEL_STATE",total_gap.le(-4),source_ok=has("_V1355_TOTAL_EDGE_POINTS"))

    # One-game prior state and magnitude.
    psu=nfirst("Pregame_Prev_SU_Margin","Prev_SU_Margin","Context_Prev_SU_Margin")
    if not psu.notna().any() and prev_pf.notna().any() and prev_pa.notna().any(): psu=prev_pf-prev_pa
    pats=nfirst("Pregame_Prev_ATS_Margin","Prev_ATS_Margin","Prev_ATS_Cover_Margin","Context_Prev_ATS_Margin")
    add("OFF_SU_WIN","PRIOR_RESULT",psu.gt(0),source_ok=has("Pregame_Prev_SU_Margin","Prev_SU_Margin","Context_Prev_SU_Margin"))
    add("OFF_SU_LOSS","PRIOR_RESULT",psu.lt(0),source_ok=has("Pregame_Prev_SU_Margin","Prev_SU_Margin","Context_Prev_SU_Margin"))
    for t in (7,14,21,28):
        add(f"OFF_SU_WIN_{t}_PLUS","PRIOR_MARGIN_MAGNITUDE",psu.ge(t),source_ok=has("Pregame_Prev_SU_Margin","Prev_SU_Margin","Context_Prev_SU_Margin"))
        add(f"OFF_SU_LOSS_{t}_PLUS","PRIOR_MARGIN_MAGNITUDE",psu.le(-t),source_ok=has("Pregame_Prev_SU_Margin","Prev_SU_Margin","Context_Prev_SU_Margin"))
    for t in (7,14):
        add(f"OFF_ATS_COVER_{t}_PLUS","PRIOR_ATS_MAGNITUDE",pats.ge(t),source_ok=has("Pregame_Prev_ATS_Margin","Prev_ATS_Margin","Prev_ATS_Cover_Margin","Context_Prev_ATS_Margin"))
        add(f"OFF_ATS_MISS_{t}_PLUS","PRIOR_ATS_MAGNITUDE",pats.le(-t),source_ok=has("Pregame_Prev_ATS_Margin","Prev_ATS_Margin","Prev_ATS_Cover_Margin","Context_Prev_ATS_Margin"))
    add("ATS_LOSS_STREAK_2","ATS_FORM",nfirst("ATS_Loss_Streak_Prior").ge(2),source_ok=has("ATS_Loss_Streak_Prior"))
    add("ATS_WIN_STREAK_2","ATS_FORM",nfirst("ATS_Win_Streak_Prior").ge(2),source_ok=has("ATS_Win_Streak_Prior"))
    add("SU_WIN_STREAK_2","SU_FORM",nfirst("Current_Win_Streak_Prior","Core_Win_Streak_Prior").ge(2),source_ok=has("Current_Win_Streak_Prior","Core_Win_Streak_Prior"))
    add("SU_LOSS_STREAK_2","SU_FORM",nfirst("Current_Loss_Streak_Prior","Core_Loss_Streak_Prior").ge(2),source_ok=has("Current_Loss_Streak_Prior","Core_Loss_Streak_Prior"))

    # V2.31 objective deep-context completion. Every field below is reconstructed
    # chronologically from completed team-side games and therefore represents
    # pregame information only. These are source-neutral Miner concepts; the
    # observed expert selections only motivated which vocabulary to expose.
    _tprev_yard=nfirst("Team_RQ_Prev_Yardage_Margin"); _oprev_yard=nfirst("Opp_RQ_Prev_Yardage_Margin")
    _tprev_ypp=nfirst("Team_RQ_Prev_YPP_Margin"); _oprev_ypp=nfirst("Opp_RQ_Prev_YPP_Margin")
    _tprev_fd=nfirst("Team_RQ_Prev_First_Down_Margin"); _oprev_fd=nfirst("Opp_RQ_Prev_First_Down_Margin")
    _tprev_to=nfirst("Team_RQ_Prev_Turnover_Margin"); _oprev_to=nfirst("Opp_RQ_Prev_Turnover_Margin")
    _tprev_nonoff=nfirst("Team_RQ_Prev_NonOffensive_TD_Margin"); _oprev_nonoff=nfirst("Opp_RQ_Prev_NonOffensive_TD_Margin")
    _tdw=nfirst("Team_RQ_Prev_Deceptive_Win_Score"); _odw=nfirst("Opp_RQ_Prev_Deceptive_Win_Score")
    _tdl=nfirst("Team_RQ_Prev_Deceptive_Loss_Score"); _odl=nfirst("Opp_RQ_Prev_Deceptive_Loss_Score")
    _twa=nfirst("Team_RQ_Prev_Win_Assistance_Score"); _owa=nfirst("Opp_RQ_Prev_Win_Assistance_Score")
    _tla=nfirst("Team_RQ_Prev_Loss_Adversity_Score"); _ola=nfirst("Opp_RQ_Prev_Loss_Adversity_Score")
    _opsu=nfirst("Opp_Prev_SU_Margin","Opp_Pregame_Prev_SU_Margin","Context_Opp_Prev_SU_Margin")
    _rq_src=_tprev_ypp.notna().any(); _orq_src=_oprev_ypp.notna().any()
    add("TEAM_OFF_WIN_NEG_YARDS","RESULT_QUALITY_REGRESSION",psu.gt(0)&_tprev_yard.lt(0),source_ok=_tprev_yard.notna().any(),min_n=20)
    add("TEAM_OFF_WIN_NEG_YPP","RESULT_QUALITY_REGRESSION",psu.gt(0)&_tprev_ypp.lt(0),source_ok=_rq_src,min_n=20)
    add("TEAM_OFF_WIN_NEG_FIRST_DOWNS","RESULT_QUALITY_REGRESSION",psu.gt(0)&_tprev_fd.lt(0),source_ok=_tprev_fd.notna().any(),min_n=20)
    add("TEAM_OFF_WIN_TURNOVER_EDGE_2PLUS","RESULT_QUALITY_REGRESSION",psu.gt(0)&_tprev_to.ge(2),source_ok=_tprev_to.notna().any(),min_n=20)
    add("TEAM_OFF_WIN_NONOFF_TD_EDGE","RESULT_QUALITY_REGRESSION",psu.gt(0)&_tprev_nonoff.ge(1),source_ok=_tprev_nonoff.notna().any(),min_n=20)
    add("TEAM_OFF_DECEPTIVE_WIN_2PLUS","RESULT_QUALITY_REGRESSION",psu.gt(0)&_tdw.ge(2),source_ok=_tdw.notna().any(),min_n=20)
    add("TEAM_OFF_RESULT_OVERPERFORMANCE","RESULT_QUALITY_REGRESSION",psu.gt(0)&(_tdw.ge(2)|_twa.ge(1)),source_ok=_tdw.notna().any() or _twa.notna().any(),min_n=20)
    add("TEAM_OFF_LOSS_POS_YARDS","RESULT_QUALITY_REGRESSION",psu.lt(0)&_tprev_yard.gt(0),source_ok=_tprev_yard.notna().any(),min_n=20)
    add("TEAM_OFF_LOSS_POS_YPP","RESULT_QUALITY_REGRESSION",psu.lt(0)&_tprev_ypp.gt(0),source_ok=_rq_src,min_n=20)
    add("TEAM_OFF_DECEPTIVE_LOSS_2PLUS","RESULT_QUALITY_REGRESSION",psu.lt(0)&_tdl.ge(2),source_ok=_tdl.notna().any(),min_n=20)
    add("TEAM_OFF_RESULT_UNDERPERFORMANCE","RESULT_QUALITY_REGRESSION",psu.lt(0)&(_tdl.ge(2)|_tla.ge(1)),source_ok=_tdl.notna().any() or _tla.notna().any(),min_n=20)
    add("OPP_OFF_WIN_NEG_YARDS","RESULT_QUALITY_REGRESSION",_opsu.gt(0)&_oprev_yard.lt(0),source_ok=_oprev_yard.notna().any(),min_n=20)
    add("OPP_OFF_WIN_NEG_YPP","RESULT_QUALITY_REGRESSION",_opsu.gt(0)&_oprev_ypp.lt(0),source_ok=_orq_src,min_n=20)
    add("OPP_OFF_WIN_TURNOVER_EDGE_2PLUS","RESULT_QUALITY_REGRESSION",_opsu.gt(0)&_oprev_to.ge(2),source_ok=_oprev_to.notna().any(),min_n=20)
    add("OPP_OFF_DECEPTIVE_WIN_2PLUS","RESULT_QUALITY_REGRESSION",_opsu.gt(0)&_odw.ge(2),source_ok=_odw.notna().any(),min_n=20)
    add("OPP_OFF_RESULT_OVERPERFORMANCE","RESULT_QUALITY_REGRESSION",_opsu.gt(0)&(_odw.ge(2)|_owa.ge(1)),source_ok=_odw.notna().any() or _owa.notna().any(),min_n=20)
    add("OPP_OFF_LOSS_POS_YPP","RESULT_QUALITY_REGRESSION",_opsu.lt(0)&_oprev_ypp.gt(0),source_ok=_orq_src,min_n=20)
    add("OPP_OFF_DECEPTIVE_LOSS_2PLUS","RESULT_QUALITY_REGRESSION",_opsu.lt(0)&_odl.ge(2),source_ok=_odl.notna().any(),min_n=20)
    add("OPP_OFF_RESULT_UNDERPERFORMANCE","RESULT_QUALITY_REGRESSION",_opsu.lt(0)&(_odl.ge(2)|_ola.ge(1)),source_ok=_odl.notna().any() or _ola.notna().any(),min_n=20)

    # Schedule/resume quality. SOS uses only the quality known about each prior
    # opponent at the time that prior game was played. Opp-adjusted Net YPP adds
    # that opponent's pregame Net YPP to the team's game Net YPP, then rolls it.
    _tgames=nfirst("Team_Deep_Game_Count_Prior","Team_Game_Number_Prior"); _ogames=nfirst("Opp_Deep_Game_Count_Prior","Opp_Game_Number_Prior")
    _twp=nfirst("Team_WinPct_Prior","Team_Deep_WinPct_Prior"); _owp=nfirst("Opp_WinPct_Prior","Opp_Deep_WinPct_Prior")
    _tsos=nfirst("Team_CTX_SOS_WinPct"); _osos=nfirst("Opp_CTX_SOS_WinPct")
    _tsos_ypp=nfirst("Team_CTX_SOS_NetYPP"); _osos_ypp=nfirst("Opp_CTX_SOS_NetYPP")
    _tadj=nfirst("Team_CTX_OppAdj_NetYPP"); _oadj=nfirst("Opp_CTX_OppAdj_NetYPP")
    _sos_src=_tsos.notna().any() and _osos.notna().any(); _adj_src=_tadj.notna().any() and _oadj.notna().any()
    add("TEAM_SOS_STRONG_550_PLUS","SCHEDULE_RESUME_QUALITY",_tgames.ge(3)&_tsos.ge(.55),source_ok=_tsos.notna().any(),min_n=20)
    add("TEAM_SOS_WEAK_450_MINUS","SCHEDULE_RESUME_QUALITY",_tgames.ge(3)&_tsos.le(.45),source_ok=_tsos.notna().any(),min_n=20)
    add("OPP_SOS_STRONG_550_PLUS","SCHEDULE_RESUME_QUALITY",_ogames.ge(3)&_osos.ge(.55),source_ok=_osos.notna().any(),min_n=20)
    add("OPP_SOS_WEAK_450_MINUS","SCHEDULE_RESUME_QUALITY",_ogames.ge(3)&_osos.le(.45),source_ok=_osos.notna().any(),min_n=20)
    add("TEAM_SOS_ADV_10P","SCHEDULE_RESUME_QUALITY",_tgames.ge(3)&_ogames.ge(3)&(_tsos-_osos).ge(.10),source_ok=_sos_src,min_n=20)
    add("OPP_SOS_ADV_10P","SCHEDULE_RESUME_QUALITY",_tgames.ge(3)&_ogames.ge(3)&(_osos-_tsos).ge(.10),source_ok=_sos_src,min_n=20)
    add("TEAM_OPPADJ_NETYPP_POS_050","SCHEDULE_RESUME_QUALITY",_tgames.ge(3)&_tadj.ge(.50),source_ok=_tadj.notna().any(),min_n=20)
    add("TEAM_OPPADJ_NETYPP_NEG_050","SCHEDULE_RESUME_QUALITY",_tgames.ge(3)&_tadj.le(-.50),source_ok=_tadj.notna().any(),min_n=20)
    add("OPP_OPPADJ_NETYPP_POS_050","SCHEDULE_RESUME_QUALITY",_ogames.ge(3)&_oadj.ge(.50),source_ok=_oadj.notna().any(),min_n=20)
    add("OPP_OPPADJ_NETYPP_NEG_050","SCHEDULE_RESUME_QUALITY",_ogames.ge(3)&_oadj.le(-.50),source_ok=_oadj.notna().any(),min_n=20)
    add("TEAM_OPPADJ_NETYPP_ADV_075","SCHEDULE_RESUME_QUALITY",_tgames.ge(3)&_ogames.ge(3)&(_tadj-_oadj).ge(.75),source_ok=_adj_src,min_n=20)
    add("OPP_OPPADJ_NETYPP_ADV_075","SCHEDULE_RESUME_QUALITY",_tgames.ge(3)&_ogames.ge(3)&(_oadj-_tadj).ge(.75),source_ok=_adj_src,min_n=20)
    add("TEAM_STRONG_RECORD_WEAK_SOS","SCHEDULE_RESUME_QUALITY",_tgames.ge(4)&_twp.ge(.75)&_tsos.le(.45),source_ok=_twp.notna().any() and _tsos.notna().any(),min_n=20)
    add("OPP_STRONG_RECORD_WEAK_SOS","SCHEDULE_RESUME_QUALITY",_ogames.ge(4)&_owp.ge(.75)&_osos.le(.45),source_ok=_owp.notna().any() and _osos.notna().any(),min_n=20)
    add("TEAM_STRONG_RECORD_WEAK_UNDERLYING","SCHEDULE_RESUME_QUALITY",_tgames.ge(4)&_twp.ge(.75)&_tadj.le(0),source_ok=_twp.notna().any() and _tadj.notna().any(),min_n=20)
    add("OPP_STRONG_RECORD_WEAK_UNDERLYING","SCHEDULE_RESUME_QUALITY",_ogames.ge(4)&_owp.ge(.75)&_oadj.le(0),source_ok=_owp.notna().any() and _oadj.notna().any(),min_n=20)

    # Recent form versus the team's own season-to-date baseline. This is not a
    # generic trend duplicate: it asks whether the last 3/5 materially diverge
    # from the prior season baseline entering the current game.
    def _recent_atoms(prefix,label,games_prior):
        sypp=nfirst(f"{prefix}_CTX_Season_Off_YPP"); rypp=nfirst(f"{prefix}_CTX_Recent3_Off_YPP")
        sdypp=nfirst(f"{prefix}_CTX_Season_Def_YPP_Allowed"); rdypp=nfirst(f"{prefix}_CTX_Recent3_Def_YPP_Allowed")
        snet=nfirst(f"{prefix}_CTX_Season_Net_YPP"); rnet=nfirst(f"{prefix}_CTX_Recent3_Net_YPP"); r5net=nfirst(f"{prefix}_CTX_Recent5_Net_YPP")
        srush=nfirst(f"{prefix}_CTX_Season_Rush_YPA"); rrush=nfirst(f"{prefix}_CTX_Recent3_Rush_YPA")
        spass=nfirst(f"{prefix}_CTX_Season_Pass_YPA"); rpass=nfirst(f"{prefix}_CTX_Recent3_Pass_YPA")
        sppg=nfirst(f"{prefix}_CTX_Season_Off_PPG"); rppg=nfirst(f"{prefix}_CTX_Recent3_Off_PPG")
        ok=games_prior.ge(3)
        add(f"{label}_RECENT3_OFF_YPP_UP_050","RECENT_VS_SEASON",ok&(rypp-sypp).ge(.50),source_ok=rypp.notna().any() and sypp.notna().any(),min_n=20)
        add(f"{label}_RECENT3_OFF_YPP_DOWN_050","RECENT_VS_SEASON",ok&(rypp-sypp).le(-.50),source_ok=rypp.notna().any() and sypp.notna().any(),min_n=20)
        add(f"{label}_RECENT3_NET_YPP_UP_075","RECENT_VS_SEASON",ok&(rnet-snet).ge(.75),source_ok=rnet.notna().any() and snet.notna().any(),min_n=20)
        add(f"{label}_RECENT3_NET_YPP_DOWN_075","RECENT_VS_SEASON",ok&(rnet-snet).le(-.75),source_ok=rnet.notna().any() and snet.notna().any(),min_n=20)
        add(f"{label}_RECENT3_DEF_YPP_IMPROVED_050","RECENT_VS_SEASON",ok&(rdypp-sdypp).le(-.50),source_ok=rdypp.notna().any() and sdypp.notna().any(),min_n=20)
        add(f"{label}_RECENT3_DEF_YPP_WORSE_050","RECENT_VS_SEASON",ok&(rdypp-sdypp).ge(.50),source_ok=rdypp.notna().any() and sdypp.notna().any(),min_n=20)
        add(f"{label}_RECENT3_RUSH_YPA_UP_075","RECENT_VS_SEASON",ok&(rrush-srush).ge(.75),source_ok=rrush.notna().any() and srush.notna().any(),min_n=20)
        add(f"{label}_RECENT3_PASS_YPA_UP_100","RECENT_VS_SEASON",ok&(rpass-spass).ge(1.0),source_ok=rpass.notna().any() and spass.notna().any(),min_n=20)
        add(f"{label}_RECENT3_PPG_UP_7","RECENT_VS_SEASON",ok&(rppg-sppg).ge(7.0),source_ok=rppg.notna().any() and sppg.notna().any(),min_n=20)
        add(f"{label}_RECENT3_AND5_NET_YPP_UP","RECENT_VS_SEASON",games_prior.ge(5)&(rnet-snet).ge(.50)&(r5net-snet).ge(.50),source_ok=r5net.notna().any() and rnet.notna().any() and snet.notna().any(),min_n=20)
        add(f"{label}_RECENT3_AND5_NET_YPP_DOWN","RECENT_VS_SEASON",games_prior.ge(5)&(rnet-snet).le(-.50)&(r5net-snet).le(-.50),source_ok=r5net.notna().any() and rnet.notna().any() and snet.notna().any(),min_n=20)
    _recent_atoms("Team","TEAM",_tgames); _recent_atoms("Opp","OPP",_ogames)

    # Offense-vs-defense matchup differentials. The values are season-to-date
    # priors, so no current-game box-score information can enter the condition.
    _trush=nfirst("Team_CTX_Season_Rush_YPA"); _orush=nfirst("Opp_CTX_Season_Rush_YPA")
    _tdefrush=nfirst("Team_CTX_Season_Def_Rush_YPA_Allowed"); _odefrush=nfirst("Opp_CTX_Season_Def_Rush_YPA_Allowed")
    _tpass=nfirst("Team_CTX_Season_Pass_YPA"); _opass=nfirst("Opp_CTX_Season_Pass_YPA")
    _tdefpass=nfirst("Team_CTX_Season_Def_Pass_YPA_Allowed"); _odefpass=nfirst("Opp_CTX_Season_Def_Pass_YPA_Allowed")
    _typp=nfirst("Team_CTX_Season_Off_YPP"); _oypp=nfirst("Opp_CTX_Season_Off_YPP")
    _tdefypp=nfirst("Team_CTX_Season_Def_YPP_Allowed"); _odefypp=nfirst("Opp_CTX_Season_Def_YPP_Allowed")
    _tppg=nfirst("Team_CTX_Season_Off_PPG"); _oppg=nfirst("Opp_CTX_Season_Off_PPG")
    _tdefppg=nfirst("Team_CTX_Season_Def_PPG"); _odefppg=nfirst("Opp_CTX_Season_Def_PPG")
    _trush_edge=_trush-_odefrush; _orush_edge=_orush-_tdefrush
    _tpass_edge=_tpass-_odefpass; _opass_edge=_opass-_tdefpass
    _typp_edge=_typp-_odefypp; _oypp_edge=_oypp-_tdefypp
    _tscore_edge=_tppg-_odefppg; _oscore_edge=_oppg-_tdefppg
    _tcomp=pd.concat([_trush_edge.ge(.75),_tpass_edge.ge(1.0),_typp_edge.ge(.50),_tscore_edge.ge(5.0)],axis=1).sum(axis=1)
    _ocomp=pd.concat([_orush_edge.ge(.75),_opass_edge.ge(1.0),_oypp_edge.ge(.50),_oscore_edge.ge(5.0)],axis=1).sum(axis=1)
    _match_src=_typp.notna().any() and _odefypp.notna().any(); _omatch_src=_oypp.notna().any() and _tdefypp.notna().any()
    add("TEAM_RUSH_MATCHUP_EDGE_075PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_trush_edge.ge(.75),source_ok=_trush.notna().any() and _odefrush.notna().any(),min_n=20)
    add("TEAM_PASS_MATCHUP_EDGE_100PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_tpass_edge.ge(1.0),source_ok=_tpass.notna().any() and _odefpass.notna().any(),min_n=20)
    add("TEAM_YPP_MATCHUP_EDGE_050PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_typp_edge.ge(.50),source_ok=_match_src,min_n=20)
    add("TEAM_SCORING_MATCHUP_EDGE_5PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_tscore_edge.ge(5.0),source_ok=_tppg.notna().any() and _odefppg.notna().any(),min_n=20)
    add("TEAM_MULTI_MATCHUP_EDGE_2PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_tcomp.ge(2),source_ok=_match_src,min_n=20)
    add("TEAM_MULTI_MATCHUP_EDGE_3PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_tcomp.ge(3),source_ok=_match_src,min_n=20)
    add("OPP_RUSH_MATCHUP_EDGE_075PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_orush_edge.ge(.75),source_ok=_orush.notna().any() and _tdefrush.notna().any(),min_n=20)
    add("OPP_PASS_MATCHUP_EDGE_100PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_opass_edge.ge(1.0),source_ok=_opass.notna().any() and _tdefpass.notna().any(),min_n=20)
    add("OPP_YPP_MATCHUP_EDGE_050PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_oypp_edge.ge(.50),source_ok=_omatch_src,min_n=20)
    add("OPP_SCORING_MATCHUP_EDGE_5PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_oscore_edge.ge(5.0),source_ok=_oppg.notna().any() and _tdefppg.notna().any(),min_n=20)
    add("OPP_MULTI_MATCHUP_EDGE_2PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_ocomp.ge(2),source_ok=_omatch_src,min_n=20)
    add("OPP_MULTI_MATCHUP_EDGE_3PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_ocomp.ge(3),source_ok=_omatch_src,min_n=20)
    add("TEAM_MATCHUP_EDGE_OVER_OPP_2PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&(_tcomp-_ocomp).ge(2),source_ok=_match_src and _omatch_src,min_n=20)
    add("OPP_MATCHUP_EDGE_OVER_TEAM_2PLUS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&(_ocomp-_tcomp).ge(2),source_ok=_match_src and _omatch_src,min_n=20)
    _tsack_allow=nfirst("Team_CTX_Season_Sack_Allowed_Rate"); _osack_allow=nfirst("Opp_CTX_Season_Sack_Allowed_Rate")
    _tdef_sack=nfirst("Team_CTX_Season_Def_Sack_Rate"); _odef_sack=nfirst("Opp_CTX_Season_Def_Sack_Rate")
    add("TEAM_PASS_PROTECTION_STRESS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_tsack_allow.ge(.07)&_odef_sack.ge(.07),source_ok=_tsack_allow.notna().any() and _odef_sack.notna().any(),min_n=20)
    add("OPP_PASS_PROTECTION_STRESS","MATCHUP_DIFFERENTIAL",_tgames.ge(3)&_ogames.ge(3)&_osack_allow.ge(.07)&_tdef_sack.ge(.07),source_ok=_osack_allow.notna().any() and _tdef_sack.notna().any(),min_n=20)

    # V2.26 generic expert-observation vocabulary. These features were added
    # because observed expert cards exposed missing concepts, but the rules are
    # completely source-neutral and must independently validate historically.
    _prev_score_src=bool(prev_pf.notna().any() and prev_pa.notna().any())
    add("OFF_SHUTOUT_LOSS","OBS_PRIOR_SCORING_EXTREME",prev_pf.eq(0)&prev_pa.gt(0),desc="off a straight-up loss while scoring zero",source_ok=_prev_score_src,min_n=15)
    add("OFF_SCORED_7_OR_LESS","OBS_PRIOR_POINTS_FOR",prev_pf.le(7)&prev_pf.notna(),desc="scored <=7 in previous game",source_ok=prev_pf.notna().any(),min_n=20)
    add("OFF_SCORED_35_PLUS","OBS_PRIOR_POINTS_FOR",prev_pf.ge(35),desc="scored >=35 in previous game",source_ok=prev_pf.notna().any(),min_n=20)
    add("OFF_ALLOWED_35_PLUS","OBS_PRIOR_POINTS_ALLOWED",prev_pa.ge(35),desc="allowed >=35 in previous game",source_ok=prev_pa.notna().any(),min_n=20)
    add("OFF_ALLOWED_42_PLUS","OBS_PRIOR_POINTS_ALLOWED",prev_pa.ge(42),desc="allowed >=42 in previous game",source_ok=prev_pa.notna().any(),min_n=20)
    if market=="spreads":
        add("TEAM_ATS_WINPCT_LE_250","OBS_ATS_SEASON_STATE",team_ats_pct_prior.le(.25)&team_ats_pct_prior.notna(),desc="prior-season-to-date ATS cover rate <=25%",source_ok=team_ats_pct_prior.notna().any(),min_n=20)
        add("TEAM_ATS_WINPCT_LE_400","OBS_ATS_SEASON_STATE",team_ats_pct_prior.le(.40)&team_ats_pct_prior.notna(),desc="prior-season-to-date ATS cover rate <=40%",source_ok=team_ats_pct_prior.notna().any(),min_n=20)

    # Horizon-symmetric SU / ATS sequences (oldest -> newest in the atom name).
    def sign_series(kind,lag):
        if kind=="SU":
            if lag==1: return nfirst("Prev_SU_Margin","Pregame_Prev_SU_Margin","Context_Prev_SU_Margin")
            return nfirst(f"Prev{lag}_SU_Margin")
        if lag==1: return nfirst("Prev_ATS_Margin","Prev_ATS_Cover_Margin","Pregame_Prev_ATS_Margin","Context_Prev_ATS_Margin")
        return nfirst(f"Prev{lag}_ATS_Margin",f"Prev{lag}_ATS_Cover_Margin")
    for kind,fam in (("SU","SU_SEQUENCE"),("ATS","ATS_SEQUENCE")):
        v1=sign_series(kind,1); ok1=v1.notna()
        add(f"{kind}_SEQ1_W",fam,ok1&v1.gt(0),source_ok=bool(ok1.any()) or (for_live and any(c in g.columns for c in (["Prev_SU_Margin","Pregame_Prev_SU_Margin"] if kind=="SU" else ["Prev_ATS_Margin","Prev_ATS_Cover_Margin","Pregame_Prev_ATS_Margin"]))))
        add(f"{kind}_SEQ1_L",fam,ok1&v1.lt(0),source_ok=bool(ok1.any()) or (for_live and any(c in g.columns for c in (["Prev_SU_Margin","Pregame_Prev_SU_Margin"] if kind=="SU" else ["Prev_ATS_Margin","Prev_ATS_Cover_Margin","Pregame_Prev_ATS_Margin"]))))
        v2=sign_series(kind,2); ok2=ok1&v2.notna()
        for a in "WL":
            for b in "WL":
                m=ok2 & (v2.gt(0) if a=="W" else v2.lt(0)) & (v1.gt(0) if b=="W" else v1.lt(0))
                add(f"{kind}_SEQ2_{a}{b}",fam,m,source_ok=bool(v2.notna().any()))
        v3=sign_series(kind,3); ok3=ok2&v3.notna()
        for a in "WL":
            for b in "WL":
                for c in "WL":
                    m=ok3 & (v3.gt(0) if a=="W" else v3.lt(0)) & (v2.gt(0) if b=="W" else v2.lt(0)) & (v1.gt(0) if c=="W" else v1.lt(0))
                    add(f"{kind}_SEQ3_{a}{b}{c}",fam,m,source_ok=bool(v3.notna().any()))

    # Trend direction from the same exact 1/2/3-game margins.
    p1=nfirst("Prev_ATS_Margin","Prev_ATS_Cover_Margin","Pregame_Prev_ATS_Margin"); p2=nfirst("Prev2_ATS_Margin","Prev2_ATS_Cover_Margin"); p3=nfirst("Prev3_ATS_Margin","Prev3_ATS_Cover_Margin")
    add("ATS_MARGIN_IMPROVING_2","ATS_TREND",p1.gt(p2)&p1.notna()&p2.notna(),source_ok=has("Prev2_ATS_Margin","Prev2_ATS_Cover_Margin"))
    add("ATS_MARGIN_WORSENING_2","ATS_TREND",p1.lt(p2)&p1.notna()&p2.notna(),source_ok=has("Prev2_ATS_Margin","Prev2_ATS_Cover_Margin"))
    add("ATS_MARGIN_IMPROVING_3","ATS_TREND",p1.gt(p2)&p2.gt(p3)&p3.notna(),source_ok=has("Prev3_ATS_Margin","Prev3_ATS_Cover_Margin"))
    add("ATS_MARGIN_WORSENING_3","ATS_TREND",p1.lt(p2)&p2.lt(p3)&p3.notna(),source_ok=has("Prev3_ATS_Margin","Prev3_ATS_Cover_Margin"))

    # Opponent prior state and quality.
    opsu=nfirst("Context_Opp_Prev_SU_Margin","Opp_Pregame_Prev_SU_Margin","Opp_Prev_SU_Margin")
    if not opsu.notna().any() and opp_prev_pf.notna().any() and opp_prev_pa.notna().any(): opsu=opp_prev_pf-opp_prev_pa
    opats=nfirst("Context_Opp_Prev_ATS_Margin","Opp_Pregame_Prev_ATS_Margin")
    add("OPP_OFF_SU_WIN","OPP_PRIOR_SU1",opsu.gt(0),source_ok=has("Context_Opp_Prev_SU_Margin","Opp_Pregame_Prev_SU_Margin","Opp_Prev_SU_Margin"))
    add("OPP_OFF_SU_LOSS","OPP_PRIOR_SU1",opsu.lt(0),source_ok=has("Context_Opp_Prev_SU_Margin","Opp_Pregame_Prev_SU_Margin","Opp_Prev_SU_Margin"))
    add("OPP_OFF_ATS_WIN","OPP_PRIOR_ATS1",opats.gt(0),source_ok=has("Context_Opp_Prev_ATS_Margin","Opp_Pregame_Prev_ATS_Margin"))
    add("OPP_OFF_ATS_LOSS","OPP_PRIOR_ATS1",opats.lt(0),source_ok=has("Context_Opp_Prev_ATS_Margin","Opp_Pregame_Prev_ATS_Margin"))
    _opp_prev_dog=nfirst("Opp_Prev_Is_ML_Dog")
    _opp_prev_fav=nfirst("Opp_Prev_Is_ML_Favorite")
    if not _opp_prev_dog.notna().any() and _opp_prev_fav.notna().any(): _opp_prev_dog=1-_opp_prev_fav
    if not _opp_prev_dog.notna().any() and derived_opp_prev_dog.notna().any(): _opp_prev_dog=derived_opp_prev_dog
    add("OPP_OFF_UPSET_WIN","OBS_PRIOR_UPSET_STATE",opsu.gt(0)&_opp_prev_dog.eq(1),desc="opponent won previous game straight up as an underdog",source_ok=bool(opsu.notna().any() and _opp_prev_dog.notna().any()),min_n=20)
    if market=="totals":
        add("BOTH_OFF_SU_LOSS","OBS_DUAL_PRIOR_RESULT",psu.lt(0)&opsu.lt(0),desc="both teams enter off straight-up losses",source_ok=bool(psu.notna().any() and opsu.notna().any()),min_n=20)
        add("EITHER_OFF_SCORED_35_PLUS","OBS_PRIOR_POINTS_FOR",prev_pf.ge(35)|opp_prev_pf.ge(35),desc="either team scored >=35 in its prior game",source_ok=bool(prev_pf.notna().any() or opp_prev_pf.notna().any()),min_n=20)
        add("EITHER_OFF_ALLOWED_35_PLUS","OBS_PRIOR_POINTS_ALLOWED",prev_pa.ge(35)|opp_prev_pa.ge(35),desc="either team allowed >=35 in its prior game",source_ok=bool(prev_pa.notna().any() or opp_prev_pa.notna().any()),min_n=20)
        add("BOTH_OFF_ALLOWED_28_PLUS","OBS_PRIOR_POINTS_ALLOWED",prev_pa.ge(28)&opp_prev_pa.ge(28),desc="both teams allowed >=28 in prior game",source_ok=bool(prev_pa.notna().any() and opp_prev_pa.notna().any()),min_n=20)
    twp=nfirst("Team_WinPct_Prior","Core_Team_WinPct_Prior","WinPct_Prior_System","HC_WinPct_Prior")
    owp=nfirst("Opp_WinPct_Prior","Core_Opp_WinPct_Prior","Opp_WinPct_Prior_System","HC_Opp_WinPct_Prior")
    for nm,ser,fam,ok in (("TEAM",twp,"TEAM_STATE",has("Team_WinPct_Prior","Core_Team_WinPct_Prior","WinPct_Prior_System","HC_WinPct_Prior")),("OPP",owp,"OPP_STATE",has("Opp_WinPct_Prior","Core_Opp_WinPct_Prior","Opp_WinPct_Prior_System","HC_Opp_WinPct_Prior"))):
        add(f"{nm}_WINPCT_LE_400",fam,ser.le(.400),source_ok=ok)
        add(f"{nm}_WINPCT_LE_500",fam,ser.le(.500),source_ok=ok)
        if nm=="OPP": add("OPP_WINPCT_GE_500",fam,ser.ge(.500),source_ok=ok,min_n=20)
        add(f"{nm}_WINPCT_GE_600",fam,ser.ge(.600),source_ok=ok)

    # V2.23 SEASON_RECORD_STATE. Every condition is pregame. `game_no` is
    # completed games prior, `twp` is prior win percentage, and ATS loss streak
    # is explicitly prior. ATS_COVERLESS means every prior graded ATS result was
    # a loss; a prior push intentionally fails this exact 0-X ATS definition.
    if market=="spreads":
        _prior_games=game_no
        _record_src=has("Team_Game_Number_Prior","Game_Number_Prior","Context_Team_Games_Prior")
        _su_src=_record_src and has("Team_WinPct_Prior","Core_Team_WinPct_Prior","WinPct_Prior_System","HC_WinPct_Prior")
        _ats_loss=nfirst("ATS_Loss_Streak_Prior")
        _ats_src=_record_src and has("ATS_Loss_Streak_Prior")
        _su_winless=_prior_games.ge(1)&twp.eq(0)
        _ats_coverless=_prior_games.ge(1)&_ats_loss.ge(_prior_games)
        add("SU_WINLESS_PRIOR","SEASON_RECORD_STATE",_su_winless,desc="home-oriented team has zero SU wins entering game",source_ok=_su_src,min_n=20)
        add("ATS_COVERLESS_PRIOR","SEASON_RECORD_STATE",_ats_coverless,desc="home-oriented team has zero ATS covers; every prior graded ATS game was a loss",source_ok=_ats_src,min_n=20)
        add("SU_AND_ATS_WINLESS_PRIOR","SEASON_RECORD_STATE",_su_winless&_ats_coverless,desc="home-oriented team has zero SU wins and zero ATS covers entering game",source_ok=_su_src and _ats_src,min_n=20)
        for _n in (2,3,4):
            add(f"SU_WINLESS_AFTER_{_n}_PLUS","SEASON_RECORD_STATE",_su_winless&_prior_games.ge(_n),desc=f"home-oriented team SU winless after {_n}+ completed games",source_ok=_su_src,min_n=20)
            add(f"ATS_COVERLESS_AFTER_{_n}_PLUS","SEASON_RECORD_STATE",_ats_coverless&_prior_games.ge(_n),desc=f"home-oriented team ATS coverless after {_n}+ completed games",source_ok=_ats_src,min_n=20)
            add(f"SU_AND_ATS_WINLESS_AFTER_{_n}_PLUS","SEASON_RECORD_STATE",_su_winless&_ats_coverless&_prior_games.ge(_n),desc=f"home-oriented team SU and ATS winless after {_n}+ completed games",source_ok=_su_src and _ats_src,min_n=20)

        # The Miner frame is HOME-oriented, so every state concept also needs an
        # opponent mirror to represent a ROAD-side team (for example a winless
        # road underdog). These are the same SEASON_RECORD_STATE family and can
        # never stack as independent votes.
        _opp_prior_games=nfirst("Opp_Game_Number_Prior","Context_Opp_Games_Prior")
        _opp_record_src=has("Opp_Game_Number_Prior","Context_Opp_Games_Prior")
        _opp_su_src=_opp_record_src and has("Opp_WinPct_Prior","Core_Opp_WinPct_Prior","Opp_WinPct_Prior_System","HC_Opp_WinPct_Prior")
        _opp_ats_loss=nfirst("Opp_ATS_Loss_Streak_Prior")
        _opp_ats_src=_opp_record_src and has("Opp_ATS_Loss_Streak_Prior")
        _opp_su_winless=_opp_prior_games.ge(1)&owp.eq(0)
        _opp_ats_coverless=_opp_prior_games.ge(1)&_opp_ats_loss.ge(_opp_prior_games)
        add("OPP_SU_WINLESS_PRIOR","SEASON_RECORD_STATE",_opp_su_winless,desc="road-side opponent has zero SU wins entering game",source_ok=_opp_su_src,min_n=20)
        add("OPP_ATS_COVERLESS_PRIOR","SEASON_RECORD_STATE",_opp_ats_coverless,desc="road-side opponent has zero ATS covers entering game",source_ok=_opp_ats_src,min_n=20)
        add("OPP_SU_AND_ATS_WINLESS_PRIOR","SEASON_RECORD_STATE",_opp_su_winless&_opp_ats_coverless,desc="road-side opponent has zero SU wins and zero ATS covers entering game",source_ok=_opp_su_src and _opp_ats_src,min_n=20)
        for _n in (2,3,4):
            add(f"OPP_SU_WINLESS_AFTER_{_n}_PLUS","SEASON_RECORD_STATE",_opp_su_winless&_opp_prior_games.ge(_n),desc=f"road-side opponent SU winless after {_n}+ completed games",source_ok=_opp_su_src,min_n=20)
            add(f"OPP_ATS_COVERLESS_AFTER_{_n}_PLUS","SEASON_RECORD_STATE",_opp_ats_coverless&_opp_prior_games.ge(_n),desc=f"road-side opponent ATS coverless after {_n}+ completed games",source_ok=_opp_ats_src,min_n=20)
            add(f"OPP_SU_AND_ATS_WINLESS_AFTER_{_n}_PLUS","SEASON_RECORD_STATE",_opp_su_winless&_opp_ats_coverless&_opp_prior_games.ge(_n),desc=f"road-side opponent SU and ATS winless after {_n}+ completed games",source_ok=_opp_su_src and _opp_ats_src,min_n=20)
        add("OPP_HAS_SU_WIN","OPP_STATE",owp.gt(0),desc="opponent has at least one prior SU win",source_ok=has("Opp_WinPct_Prior","Core_Opp_WinPct_Prior","Opp_WinPct_Prior_System","HC_Opp_WinPct_Prior"),min_n=20)

    # Role-change / team-price memory.
    prev_dog=nfirst("Prev_Is_ML_Dog")
    prev_fav=nfirst("Prev_Is_ML_Favorite")
    if not prev_fav.notna().any() and prev_dog.notna().any(): prev_fav=1-prev_dog
    add("PRIOR_DOG","ROLE_CHANGE",prev_dog.eq(1),source_ok=has("Prev_Is_ML_Dog"))
    add("PRIOR_FAVORITE","ROLE_CHANGE",prev_fav.eq(1),source_ok=has("Prev_Is_ML_Favorite","Prev_Is_ML_Dog"))
    add("ROLE_FLIP_FAVORITE_TO_DOG","ROLE_CHANGE",prev_fav.eq(1)&sp.gt(0),source_ok=has("Prev_Is_ML_Favorite","Prev_Is_ML_Dog") and has("Consensus_Open_Spread","Opening_Spread"))
    add("ROLE_FLIP_DOG_TO_FAVORITE","ROLE_CHANGE",prev_dog.eq(1)&sp.lt(0),source_ok=has("Prev_Is_ML_Dog") and has("Consensus_Open_Spread","Opening_Spread"))


    # V2.24 ROLE_TRANSITION_BOUNCEBACK. This is the generic pregame state prompted
    # by the observed high-rated bounceback dog example, not a hard-coded team/pick.
    # Core idea: a team that was HOME FAVORITE, LOST SU, and is now a ROAD DOG.
    # Winning-team / both-winning / +5..+7.5 variants are alternatives inside the
    # SAME family so they can never stack as independent votes.
    _prev_home=nfirst("Prev_Is_Home","Pregame_Prev_Is_Home","Context_Prev_Is_Home")
    if (not _prev_home.notna().any()) and (not for_live) and has("Is_Home") and any(c in g.columns for c in ("Team_Norm","Team")):
        try:
            _team=tfirst("Team_Norm","Team")
            _season=nfirst("Season")
            _date=pd.to_datetime(g.get("Game_Date",g.get("Game_Start",pd.Series(pd.NaT,index=g.index))),errors="coerce",utc=True)
            _tmp=pd.DataFrame({"idx":np.arange(len(g)),"team":_team,"season":_season,"date":_date,"home":pd.to_numeric(g.get("Is_Home"),errors="coerce")})
            _tmp=_tmp.sort_values(["team","season","date","idx"],kind="stable")
            _tmp["prev_home"]=_tmp.groupby(["team","season"],sort=False,dropna=False)["home"].shift(1)
            _ph=np.full(len(g),np.nan,float); _ph[_tmp["idx"].to_numpy(int)]=pd.to_numeric(_tmp["prev_home"],errors="coerce").to_numpy(float)
            _prev_home=pd.Series(_ph,index=g.index,dtype=float)
        except Exception:
            pass
    _opp_prev_home=nfirst("Opp_Prev_Is_Home","Opp_Pregame_Prev_Is_Home","Context_Opp_Prev_Is_Home")
    if (not _opp_prev_home.notna().any()) and (not for_live) and _prev_home.notna().any() and any(c in g.columns for c in ("Opponent_Norm","Opponent")):
        try:
            _team=tfirst("Team_Norm","Team"); _opp=tfirst("Opponent_Norm","Opponent"); _season=nfirst("Season")
            _date=pd.to_datetime(g.get("Game_Date",g.get("Game_Start",pd.Series(pd.NaT,index=g.index))),errors="coerce",utc=True)
            _lookup={}
            for _i in range(len(g)):
                _k=(str(_season.iloc[_i]),str(_date.iloc[_i]),str(_team.iloc[_i]))
                _v=_prev_home.iloc[_i]
                if pd.notna(_v): _lookup[_k]=float(_v)
            _ov=[]
            for _i in range(len(g)):
                _ov.append(_lookup.get((str(_season.iloc[_i]),str(_date.iloc[_i]),str(_opp.iloc[_i])),np.nan))
            _opp_prev_home=pd.Series(_ov,index=g.index,dtype=float)
        except Exception:
            pass
    _opp_prev_fav=nfirst("Opp_Prev_Is_ML_Favorite")
    _opp_prev_dog=nfirst("Opp_Prev_Is_ML_Dog")
    if not _opp_prev_fav.notna().any() and _opp_prev_dog.notna().any(): _opp_prev_fav=1-_opp_prev_dog
    _team_bounce=(is_home.eq(0)&sp.gt(0)&_prev_home.eq(1)&prev_fav.eq(1)&psu.lt(0))
    # On a home-oriented row, the opponent is the road dog iff the home spread is negative.
    _opp_bounce=(is_home.eq(1)&sp.lt(0)&_opp_prev_home.eq(1)&_opp_prev_fav.eq(1)&opsu.lt(0))
    _bh_src=bool((_prev_home.notna().any() or for_live) and has("Prev_Is_ML_Favorite","Prev_Is_ML_Dog") and has("Pregame_Prev_SU_Margin","Prev_SU_Margin","Context_Prev_SU_Margin"))
    _obh_src=bool((_opp_prev_home.notna().any() or for_live) and has("Opp_Prev_Is_ML_Favorite","Opp_Prev_Is_ML_Dog") and has("Context_Opp_Prev_SU_Margin","Opp_Pregame_Prev_SU_Margin","Opp_Prev_SU_Margin"))
    add("BOUNCEBACK_HOME_FAV_UPSET_TO_ROAD_DOG","ROLE_TRANSITION_BOUNCEBACK",_team_bounce,desc="road dog after SU upset loss as home favorite",source_ok=_bh_src,min_n=20)
    add("BOUNCEBACK_WINNING_TEAM","ROLE_TRANSITION_BOUNCEBACK",_team_bounce&twp.ge(.500),desc="winning team road dog after SU upset loss as home favorite",source_ok=_bh_src,min_n=20)
    add("BOUNCEBACK_BOTH_WINNING_TEAMS","ROLE_TRANSITION_BOUNCEBACK",_team_bounce&twp.ge(.500)&owp.ge(.500),desc="winning road dog vs winning opponent after home-favorite upset loss",source_ok=_bh_src,min_n=20)
    add("BOUNCEBACK_WINNING_TEAM_DOG_5_TO_7P5","ROLE_TRANSITION_BOUNCEBACK",_team_bounce&twp.ge(.500)&sp.between(5.0,7.5),desc="winning bounceback road dog from +5 through +7.5",source_ok=_bh_src,min_n=15)
    add("OPP_BOUNCEBACK_HOME_FAV_UPSET_TO_ROAD_DOG","ROLE_TRANSITION_BOUNCEBACK",_opp_bounce,desc="opponent is road dog after SU upset loss as home favorite",source_ok=_obh_src,min_n=20)
    add("OPP_BOUNCEBACK_WINNING_TEAM","ROLE_TRANSITION_BOUNCEBACK",_opp_bounce&owp.ge(.500),desc="opponent is winning road dog after home-favorite upset loss",source_ok=_obh_src,min_n=20)
    add("OPP_BOUNCEBACK_BOTH_WINNING_TEAMS","ROLE_TRANSITION_BOUNCEBACK",_opp_bounce&owp.ge(.500)&twp.ge(.500),desc="opponent winning road dog vs winning team after home-favorite upset loss",source_ok=_obh_src,min_n=20)
    add("OPP_BOUNCEBACK_WINNING_TEAM_DOG_5_TO_7P5","ROLE_TRANSITION_BOUNCEBACK",_opp_bounce&owp.ge(.500)&(-sp).between(5.0,7.5),desc="opponent winning bounceback road dog from +5 through +7.5",source_ok=_obh_src,min_n=15)
    for c,name in (("Pathi_FB_Usually_Dog_Now_Favorite","ROLE_FLIP_DOG_TO_FAV_HISTORY"),("Pathi_FB_Usually_Favorite_Now_Dog","ROLE_FLIP_FAV_TO_DOG_HISTORY")):
        add(name,"ROLE_HISTORY",nfirst(c).eq(1),source_ok=has(c))
    role_shift=nfirst("Role_Price_Shift")
    add("ROLE_PRICE_SHIFT_POS","ROLE_HISTORY",role_shift.ge(2),source_ok=has("Role_Price_Shift"))
    add("ROLE_PRICE_SHIFT_NEG","ROLE_HISTORY",role_shift.le(-2),source_ok=has("Role_Price_Shift"))
    price_z=nfirst("ML_Price_ZScore_vs_TeamHistory")
    add("ML_PRICE_Z_1P5_HIGH","ROLE_HISTORY",price_z.ge(1.5),source_ok=has("ML_Price_ZScore_vs_TeamHistory"))
    add("ML_PRICE_Z_1P5_LOW","ROLE_HISTORY",price_z.le(-1.5),source_ok=has("ML_Price_ZScore_vs_TeamHistory"))

    # Market path / sharp-soft / key crossing.
    for mins in (30,60,120):
        c=f"Line_Move_{mins}m"; mv=nfirst(c)
        add(f"LINE_MOVE_{mins}M_POS","MARKET_PATH",mv.ge(.5),source_ok=has(c))
        add(f"LINE_MOVE_{mins}M_NEG","MARKET_PATH",mv.le(-.5),source_ok=has(c))
    mfo=nfirst("Line_Move_From_Open")
    add("LINE_FROM_OPEN_2_PLUS","MARKET_PATH",mfo.ge(2),source_ok=has("Line_Move_From_Open"))
    add("LINE_FROM_OPEN_2_MINUS","MARKET_PATH",mfo.le(-2),source_ok=has("Line_Move_From_Open"))
    revs=nfirst("Direction_Changes_Count")
    add("MARKET_REVERSAL_2_PLUS","MARKET_PATH",revs.ge(2),source_ok=has("Direction_Changes_Count"))
    sm=nfirst("Sharp_Book_Move_60m")
    add("SHARP_MOVE_60_POS","SHARP_SOFT",sm.ge(.5),source_ok=has("Sharp_Book_Move_60m"))
    add("SHARP_MOVE_60_NEG","SHARP_SOFT",sm.le(-.5),source_ok=has("Sharp_Book_Move_60m"))
    div=nfirst("Sharp_Soft_Divergence")
    add("SHARP_SOFT_DIV_POS","SHARP_SOFT",div.ge(.5),source_ok=has("Sharp_Soft_Divergence"))
    add("SHARP_SOFT_DIV_NEG","SHARP_SOFT",div.le(-.5),source_ok=has("Sharp_Soft_Divergence"))
    cons=nfirst("Sharp_Consensus_Direction")
    add("SHARP_CONSENSUS_POS","SHARP_SOFT",cons.ge(.5),source_ok=has("Sharp_Consensus_Direction"))
    add("SHARP_CONSENSUS_NEG","SHARP_SOFT",cons.le(-.5),source_ok=has("Sharp_Consensus_Direction"))
    for key in (3,7,10,14):
        c=f"Crossed_Key_{key}_Last60m"; add(f"KEY_{key}_CROSSED_60M","KEY_NUMBER",nfirst(c).eq(1),source_ok=has(c),min_n=20)
    for c,name in (("Key_Cross_Confirmed_By_Sharp_Books","KEY_CROSS_SHARP_CONFIRMED"),("Key_Cross_Reversed","KEY_CROSS_REVERSED"),("Key_Cross_Persistence","KEY_CROSS_PERSISTENT")):
        add(name,"KEY_NUMBER",nfirst(c).ge(1),source_ok=has(c),min_n=20)

    # V2.5 Expert/Model Atom Bridge. These are hypotheses for the existing Miner,
    # not a new model. Pathi/Big Al flags are deterministic pregame rules. CORE
    # and specialist states are season-forward OOF fields published by the protected
    # CORE challenger and are research-only until a like-for-like live bridge exists.
    _mkt=str(market or "").lower().strip()
    if _mkt in {"", "spreads"}:
        pathi_cols=[
            "Pathi_FB_Dog_Hook_Above_3","Pathi_FB_Dog_Hook_Above_7","Pathi_FB_Dog_Hook_Above_10",
            "Pathi_FB_Dog_10_Plus","Pathi_FB_Dog_0_to_3","Pathi_FB_Dog_3_to_3_5","Pathi_FB_Dog_3_5_to_6_5",
            "Pathi_FB_Dog_On_7","Pathi_FB_Dog_Above_7","Pathi_FB_Dog_Below_Key_3","Pathi_FB_Dog_Below_Key_7",
            "Pathi_FB_Favorite_Below_Key_3","Pathi_FB_Favorite_Below_Key_7","Pathi_FB_Favorite_Below_Key_10",
            "Pathi_FB_Favorite_Laying_Hook_3","Pathi_FB_Favorite_Laying_Hook_7",
            "Pathi_FB_Dog_TotalSpread_Gap_LE10","Pathi_FB_Dog_Moved_Below_Key_3","Pathi_FB_Dog_Moved_Above_Key_3",
            "Pathi_FB_Dog_Moved_Below_Key_7","Pathi_FB_Dog_Moved_Above_Key_7","Pathi_FB_Dog_Moved_Below_Key_10",
            "Pathi_FB_Dog_Moved_Above_Key_10","Pathi_FB_Crossed_Key_Toward_Team","Pathi_FB_Crossed_Key_Away_From_Team",
            "Pathi_FB_Usually_Dog_Now_Favorite","Pathi_FB_Usually_Favorite_Now_Dog",
        ]
        # Feed base Big Al hypotheses, not hand-tightened children. The Miner can
        # add ROAD/conference/spread/timing atoms itself and lineage can then judge
        # whether the child genuinely improves the published parent.
        bigal_cols=[
            "BigAl_CF1_Week2Home42Win","BigAl_CF2_LateSeasonRevengeDog",
            "BigAl_CF3_Fade19PlusFavoriteUpsetLoss",
        ]
        p_masks=[]; b_masks=[]
        _pathi_candidates=list(pathi_cols)+[c+"__ROAD_SIDE" for c in pathi_cols if has(c+"__ROAD_SIDE")]
        _bigal_candidates=list(bigal_cols)+[c+"__ROAD_SIDE" for c in bigal_cols if has(c+"__ROAD_SIDE")]
        for c in _pathi_candidates:
            if has(c):
                mm=pd.to_numeric(nfirst(c),errors="coerce").fillna(0).eq(1).astype(bool); p_masks.append(mm)
                add("EXPERT_"+re.sub(r"[^A-Z0-9]+","_",c.upper())[:58],"EXPERT_PATHI",mm,desc=f"Pathi atom: {c}",min_n=20,source_ok=True)
        for c in _bigal_candidates:
            if has(c):
                mm=pd.to_numeric(nfirst(c),errors="coerce").fillna(0).eq(1).astype(bool); b_masks.append(mm)
                add("EXPERT_"+re.sub(r"[^A-Z0-9]+","_",c.upper())[:58],"EXPERT_BIGAL",mm,desc=f"Big Al atom: {c}",min_n=10,source_ok=True)
        if p_masks:
            psum=sum(x.fillna(False).astype(bool).astype("int8") for x in p_masks)
            add("EXPERT_PATHI_ANY","EXPERT_PATHI",psum.ge(1),desc="Any directional Pathi atom",min_n=20,source_ok=True)
            add("EXPERT_PATHI_MULTI_2PLUS","EXPERT_PATHI",psum.ge(2),desc="Two or more directional Pathi atoms",min_n=20,source_ok=True)
        if b_masks:
            bsum=sum(x.fillna(False).astype(bool).astype("int8") for x in b_masks)
            add("EXPERT_BIGAL_ANY","EXPERT_BIGAL",bsum.ge(1),desc="Any Big Al NCAAF atom",min_n=10,source_ok=True)

        # Market-journey context is distinct from a directional Pathi recommendation.
        for c,nm in (("Pathi_FB_Moved_Through_Key","KEY_JOURNEY_THROUGH"),("Pathi_FB_Moved_Onto_Key","KEY_JOURNEY_ONTO"),("Pathi_FB_Moved_Off_Key","KEY_JOURNEY_OFF")):
            add(nm,"MARKET_KEY_JOURNEY",nfirst(c).eq(1),source_ok=has(c),min_n=20)
        kval=nfirst("Pathi_FB_Key_Value_Change")
        add("KEY_VALUE_IMPROVED","MARKET_KEY_VALUE",kval.gt(0),source_ok=has("Pathi_FB_Key_Value_Change"),min_n=20)
        add("KEY_VALUE_WORSENED","MARKET_KEY_VALUE",kval.lt(0),source_ok=has("Pathi_FB_Key_Value_Change"),min_n=20)

        core=nfirst("_V29_CORE_INCUMBENT_EDGE_POINTS")
        if has("_V29_CORE_INCUMBENT_EDGE_POINTS"):
            add("CORE_OOF_EDGE_TEAM_2PLUS","RESEARCH_CORE_STATE",core.ge(2),desc="Incumbent CORE OOF edge >= +2",min_n=30)
            add("CORE_OOF_EDGE_TEAM_4PLUS","RESEARCH_CORE_STATE",core.ge(4),desc="Incumbent CORE OOF edge >= +4",min_n=30)
            add("CORE_OOF_EDGE_OPP_2PLUS","RESEARCH_CORE_STATE",core.le(-2),desc="Incumbent CORE OOF edge <= -2",min_n=30)
            add("CORE_OOF_EDGE_ABS_4PLUS","RESEARCH_CORE_STATE",core.abs().ge(4),desc="Incumbent CORE OOF absolute edge >= 4",min_n=30)

        # External fixed-weight Prediction Tracker metamodel. These states are
        # independent external intelligence. A derived Miner mechanism remains
        # zero-authority until it independently clears the same frozen system gate
        # as every other mechanism; source identity alone neither grants nor blocks it.
        meta_edge=nfirst("_V210_PT_META_EDGE_POINTS")
        if has("_V210_PT_META_EDGE_POINTS"):
            add("META_PT_EDGE_TEAM_2PLUS","EXTERNAL_RATINGS_FAMILY",meta_edge.ge(2),desc="Prediction Tracker five-system metamodel edge >= +2",min_n=30)
            add("META_PT_EDGE_TEAM_3PLUS","EXTERNAL_RATINGS_FAMILY",meta_edge.ge(3),desc="Prediction Tracker five-system metamodel edge >= +3",min_n=30)
            add("META_PT_EDGE_OPP_2PLUS","EXTERNAL_RATINGS_FAMILY",meta_edge.le(-2),desc="Prediction Tracker five-system metamodel edge <= -2",min_n=30)
            add("META_PT_EDGE_OPP_3PLUS","EXTERNAL_RATINGS_FAMILY",meta_edge.le(-3),desc="Prediction Tracker five-system metamodel edge <= -3",min_n=30)
            add("META_PT_EDGE_ABS_4PLUS","EXTERNAL_RATINGS_FAMILY",meta_edge.abs().ge(4),desc="Prediction Tracker metamodel absolute edge >= 4",min_n=30)
            if has("_V29_CORE_INCUMBENT_EDGE_POINTS"):
                good=meta_edge.notna()&core.notna()
                add("META_PT_CORE_STRONG_AGREE","EXTERNAL_RATINGS_FAMILY",good&(meta_edge.abs().ge(2))&(core.abs().ge(2))&(np.sign(meta_edge)==np.sign(core)),desc="External metamodel and CORE both >=2 points same direction",min_n=30)
                add("META_PT_CORE_STRONG_CONFLICT","EXTERNAL_RATINGS_FAMILY",good&(meta_edge.abs().ge(2))&(core.abs().ge(2))&(np.sign(meta_edge)!=np.sign(core)),desc="External metamodel and CORE both >=2 points opposite direction",min_n=30)
                add("META_PT_CORE_GAP_4PLUS","EXTERNAL_RATINGS_FAMILY",good&(meta_edge-core).abs().ge(4),desc="External metamodel differs from CORE edge by >=4 points",min_n=30)

        # Preserve the five component ratings as diagnostics/research atoms instead
        # of reducing the external family to one weighted average.  They remain one
        # correlated EXTERNAL family for authority purposes; five agreements are not
        # five independent Bet Authority votes.
        for _k in PT_PUBLISHED_WEIGHTS:
            _ec=f"_V212_PT_{_k}_EDGE_POINTS"
            if has(_ec):
                _ee=nfirst(_ec); _slug=re.sub(r"[^A-Z0-9]+","_",_k.upper())
                add(f"META_PT_{_slug}_TEAM_2PLUS","EXTERNAL_RATINGS_FAMILY",_ee.ge(2),desc=f"{_k} external edge >= +2",min_n=30)
                add(f"META_PT_{_slug}_OPP_2PLUS","EXTERNAL_RATINGS_FAMILY",_ee.le(-2),desc=f"{_k} external edge <= -2",min_n=30)
                if has("_V29_CORE_INCUMBENT_EDGE_POINTS"):
                    _good=_ee.notna()&core.notna()&(_ee.abs().ge(2))&(core.abs().ge(2))
                    add(f"META_PT_{_slug}_CORE_AGREE", "EXTERNAL_RATINGS_FAMILY", _good&(np.sign(_ee)==np.sign(core)), desc=f"{_k} and CORE strong agreement", min_n=30)
                    add(f"META_PT_{_slug}_CORE_CONFLICT", "EXTERNAL_RATINGS_FAMILY", _good&(np.sign(_ee)!=np.sign(core)), desc=f"{_k} and CORE strong conflict", min_n=30)
        _ta=nfirst("_V212_PT_COMPONENT_TEAM_AGREE_COUNT"); _oa=nfirst("_V212_PT_COMPONENT_OPP_AGREE_COUNT"); _ds=nfirst("_V212_PT_COMPONENT_STD")
        _avail=nfirst("_V217_PT_COMPONENT_AVAILABLE_COUNT") if has("_V217_PT_COMPONENT_AVAILABLE_COUNT") else nfirst("_V210_PT_META_SYSTEM_COUNT")
        _all5=_avail.eq(5)
        if has("_V212_PT_COMPONENT_TEAM_AGREE_COUNT"):
            add("META_PT_COMPONENTS_5_OF_5_TEAM","EXTERNAL_RATINGS_FAMILY",_all5&_ta.ge(5),desc="All five available external systems favor team vs market",min_n=30)
            add("META_PT_COMPONENTS_4PLUS_TEAM","EXTERNAL_RATINGS_FAMILY",_all5&_ta.ge(4),desc="At least four of five external systems favor team vs market; full five-system coverage required",min_n=30)
        if has("_V212_PT_COMPONENT_OPP_AGREE_COUNT"):
            add("META_PT_COMPONENTS_5_OF_5_OPP","EXTERNAL_RATINGS_FAMILY",_all5&_oa.ge(5),desc="All five available external systems favor opponent vs market",min_n=30)
            add("META_PT_COMPONENTS_4PLUS_OPP","EXTERNAL_RATINGS_FAMILY",_all5&_oa.ge(4),desc="At least four of five external systems favor opponent vs market; full five-system coverage required",min_n=30)
        if has("_V212_PT_COMPONENT_STD"):
            add("META_PT_LOW_DISPERSION_LE3","EXTERNAL_RATINGS_FAMILY",_all5&_ds.le(3)&_ds.notna(),desc="Five-system margin dispersion <=3 points; full five-system coverage required",min_n=30)
            add("META_PT_HIGH_DISPERSION_GE6","EXTERNAL_RATINGS_FAMILY",_all5&_ds.ge(6),desc="Five-system margin dispersion >=6 points; full five-system coverage required",min_n=30)

        # V2.18: full Prediction Tracker index universe. Every exact source-native
        # predictor gets a directional edge atom, while all indices remain ONE
        # correlated external family. The Miner can therefore combine one external
        # signal with Pathi/Big Al/CORE/specialists, but cannot stack many correlated
        # rating systems as if they were independent authority votes.
        _ptidx_cols=sorted([
            c for c in g.columns
            if str(c).startswith("_V218_PTIDX_") and str(c).endswith("_EDGE_POINTS")
            and str(c) not in {
                "_V218_PTIDX_MEAN_EDGE_POINTS",
                "_V218_PTIDX_MEDIAN_EDGE_POINTS",
                "_V218_PTIDX_CLUSTER_MEDIAN_EDGE_POINTS",
            }
        ])
        for _c in _ptidx_cols:
            _ee=nfirst(_c)
            _slug=str(_c)[len("_V218_PTIDX_"):-len("_EDGE_POINTS")]
            add(f"PTIDX_{_slug}_TEAM_2PLUS","EXTERNAL_RATINGS_FAMILY",_ee.ge(2),
                desc=f"Prediction Tracker {_slug} edge >= +2",min_n=30)
            add(f"PTIDX_{_slug}_OPP_2PLUS","EXTERNAL_RATINGS_FAMILY",_ee.le(-2),
                desc=f"Prediction Tracker {_slug} edge <= -2",min_n=30)

        _idx_n=nfirst("_V218_PTIDX_AVAILABLE_COUNT")
        _idx_med=nfirst("_V218_PTIDX_MEDIAN_EDGE_POINTS")
        _idx_mean=nfirst("_V218_PTIDX_MEAN_EDGE_POINTS")
        _idx_tf=nfirst("_V218_PTIDX_TEAM_AGREE_FRAC")
        _idx_of=nfirst("_V218_PTIDX_OPP_AGREE_FRAC")
        _idx_stf=nfirst("_V218_PTIDX_STRONG_TEAM_FRAC")
        _idx_sof=nfirst("_V218_PTIDX_STRONG_OPP_FRAC")
        _idx_std=nfirst("_V218_PTIDX_STD")
        _idx_iqr=nfirst("_V218_PTIDX_IQR")
        _cl_n=nfirst("_V218_PTIDX_CLUSTER_COUNT")
        _cl_med=nfirst("_V218_PTIDX_CLUSTER_MEDIAN_EDGE_POINTS")
        _cl_tf=nfirst("_V218_PTIDX_CLUSTER_TEAM_AGREE_FRAC")
        _cl_of=nfirst("_V218_PTIDX_CLUSTER_OPP_AGREE_FRAC")
        _enough=_idx_n.ge(8)
        _cl_enough=_cl_n.ge(8)

        if has("_V218_PTIDX_MEDIAN_EDGE_POINTS"):
            add("PT_ALL_MEDIAN_EDGE_TEAM_2PLUS","EXTERNAL_RATINGS_FAMILY",_enough&_idx_med.ge(2),desc="All-index median edge >= +2 with >=8 available systems",min_n=30)
            add("PT_ALL_MEDIAN_EDGE_TEAM_3PLUS","EXTERNAL_RATINGS_FAMILY",_enough&_idx_med.ge(3),desc="All-index median edge >= +3 with >=8 available systems",min_n=30)
            add("PT_ALL_MEDIAN_EDGE_OPP_2PLUS","EXTERNAL_RATINGS_FAMILY",_enough&_idx_med.le(-2),desc="All-index median edge <= -2 with >=8 available systems",min_n=30)
            add("PT_ALL_MEDIAN_EDGE_OPP_3PLUS","EXTERNAL_RATINGS_FAMILY",_enough&_idx_med.le(-3),desc="All-index median edge <= -3 with >=8 available systems",min_n=30)
        if has("_V218_PTIDX_MEAN_EDGE_POINTS"):
            add("PT_ALL_MEAN_EDGE_TEAM_2PLUS","EXTERNAL_RATINGS_FAMILY",_enough&_idx_mean.ge(2),desc="All-index mean edge >= +2 with >=8 available systems",min_n=30)
            add("PT_ALL_MEAN_EDGE_OPP_2PLUS","EXTERNAL_RATINGS_FAMILY",_enough&_idx_mean.le(-2),desc="All-index mean edge <= -2 with >=8 available systems",min_n=30)
        if has("_V218_PTIDX_TEAM_AGREE_FRAC"):
            for _pct,_cut in ((65,.65),(75,.75),(85,.85)):
                add(f"PT_ALL_CONSENSUS_TEAM_{_pct}","EXTERNAL_RATINGS_FAMILY",_enough&_idx_tf.ge(_cut),desc=f">={_pct}% of available external indices favor team vs market",min_n=30)
        if has("_V218_PTIDX_OPP_AGREE_FRAC"):
            for _pct,_cut in ((65,.65),(75,.75),(85,.85)):
                add(f"PT_ALL_CONSENSUS_OPP_{_pct}","EXTERNAL_RATINGS_FAMILY",_enough&_idx_of.ge(_cut),desc=f">={_pct}% of available external indices favor opponent vs market",min_n=30)
        if has("_V218_PTIDX_STRONG_TEAM_FRAC"):
            add("PT_ALL_STRONG_EDGE_TEAM_65","EXTERNAL_RATINGS_FAMILY",_enough&_idx_stf.ge(.65),desc=">=65% of available external indices have team edge >=2",min_n=30)
        if has("_V218_PTIDX_STRONG_OPP_FRAC"):
            add("PT_ALL_STRONG_EDGE_OPP_65","EXTERNAL_RATINGS_FAMILY",_enough&_idx_sof.ge(.65),desc=">=65% of available external indices have opponent edge >=2",min_n=30)
        if has("_V218_PTIDX_STD"):
            add("PT_ALL_LOW_DISPERSION_LE3","EXTERNAL_RATINGS_FAMILY",_enough&_idx_std.le(3)&_idx_std.notna(),desc="All-index prediction dispersion <=3 points",min_n=30)
            add("PT_ALL_HIGH_DISPERSION_GE6","EXTERNAL_RATINGS_FAMILY",_enough&_idx_std.ge(6),desc="All-index prediction dispersion >=6 points",min_n=30)
        if has("_V218_PTIDX_IQR"):
            add("PT_ALL_IQR_LE4","EXTERNAL_RATINGS_FAMILY",_enough&_idx_iqr.le(4)&_idx_iqr.notna(),desc="All-index interquartile range <=4 points",min_n=30)
            add("PT_ALL_IQR_GE8","EXTERNAL_RATINGS_FAMILY",_enough&_idx_iqr.ge(8),desc="All-index interquartile range >=8 points",min_n=30)

        # Source-cluster balanced consensus: Sagarin/Pi/regression/Payne variants
        # receive one cluster vote each, avoiding accidental over-weighting.
        if has("_V218_PTIDX_CLUSTER_MEDIAN_EDGE_POINTS"):
            add("PT_CLUSTER_MEDIAN_TEAM_2PLUS","EXTERNAL_RATINGS_FAMILY",_cl_enough&_cl_med.ge(2),desc="Source-cluster balanced median edge >= +2",min_n=30)
            add("PT_CLUSTER_MEDIAN_OPP_2PLUS","EXTERNAL_RATINGS_FAMILY",_cl_enough&_cl_med.le(-2),desc="Source-cluster balanced median edge <= -2",min_n=30)
        if has("_V218_PTIDX_CLUSTER_TEAM_AGREE_FRAC"):
            add("PT_CLUSTER_CONSENSUS_TEAM_70","EXTERNAL_RATINGS_FAMILY",_cl_enough&_cl_tf.ge(.70),desc=">=70% of external source clusters favor team",min_n=30)
        if has("_V218_PTIDX_CLUSTER_OPP_AGREE_FRAC"):
            add("PT_CLUSTER_CONSENSUS_OPP_70","EXTERNAL_RATINGS_FAMILY",_cl_enough&_cl_of.ge(.70),desc=">=70% of external source clusters favor opponent",min_n=30)

        # V2.18.2: broad consensus with every frozen META constituent source
        # removed. Prefer these when asking whether "the rest of Prediction
        # Tracker" independently agrees with the fixed five-system META.
        _exn=nfirst("_V2182_PT_EXMETA_AVAILABLE_COUNT")
        _exmed=nfirst("_V2182_PT_EXMETA_MEDIAN_EDGE_POINTS")
        _exmean=nfirst("_V2182_PT_EXMETA_MEAN_EDGE_POINTS")
        _extf=nfirst("_V2182_PT_EXMETA_TEAM_AGREE_FRAC")
        _exof=nfirst("_V2182_PT_EXMETA_OPP_AGREE_FRAC")
        _exstf=nfirst("_V2182_PT_EXMETA_STRONG_TEAM_FRAC")
        _exsof=nfirst("_V2182_PT_EXMETA_STRONG_OPP_FRAC")
        _exstd=nfirst("_V2182_PT_EXMETA_STD")
        _exiqr=nfirst("_V2182_PT_EXMETA_IQR")
        _excln=nfirst("_V2182_PT_EXMETA_CLUSTER_COUNT")
        _exclmed=nfirst("_V2182_PT_EXMETA_CLUSTER_MEDIAN_EDGE_POINTS")
        _excltf=nfirst("_V2182_PT_EXMETA_CLUSTER_TEAM_AGREE_FRAC")
        _exclof=nfirst("_V2182_PT_EXMETA_CLUSTER_OPP_AGREE_FRAC")
        _ex_enough=_exn.ge(8)
        _excl_enough=_excln.ge(8)

        if has("_V2182_PT_EXMETA_MEDIAN_EDGE_POINTS"):
            add("PT_EXMETA_MEDIAN_EDGE_TEAM_2PLUS","EXTERNAL_RATINGS_FAMILY",_ex_enough&_exmed.ge(2),desc="META-source-out median external edge >= +2",min_n=30)
            add("PT_EXMETA_MEDIAN_EDGE_OPP_2PLUS","EXTERNAL_RATINGS_FAMILY",_ex_enough&_exmed.le(-2),desc="META-source-out median external edge <= -2",min_n=30)
        if has("_V2182_PT_EXMETA_MEAN_EDGE_POINTS"):
            add("PT_EXMETA_MEAN_EDGE_TEAM_2PLUS","EXTERNAL_RATINGS_FAMILY",_ex_enough&_exmean.ge(2),desc="META-source-out mean external edge >= +2",min_n=30)
            add("PT_EXMETA_MEAN_EDGE_OPP_2PLUS","EXTERNAL_RATINGS_FAMILY",_ex_enough&_exmean.le(-2),desc="META-source-out mean external edge <= -2",min_n=30)
        if has("_V2182_PT_EXMETA_TEAM_AGREE_FRAC"):
            for _pct,_cut in ((65,.65),(75,.75),(85,.85)):
                add(f"PT_EXMETA_CONSENSUS_TEAM_{_pct}","EXTERNAL_RATINGS_FAMILY",_ex_enough&_extf.ge(_cut),desc=f">={_pct}% of META-source-out indices favor team",min_n=30)
        if has("_V2182_PT_EXMETA_OPP_AGREE_FRAC"):
            for _pct,_cut in ((65,.65),(75,.75),(85,.85)):
                add(f"PT_EXMETA_CONSENSUS_OPP_{_pct}","EXTERNAL_RATINGS_FAMILY",_ex_enough&_exof.ge(_cut),desc=f">={_pct}% of META-source-out indices favor opponent",min_n=30)
        if has("_V2182_PT_EXMETA_STRONG_TEAM_FRAC"):
            add("PT_EXMETA_STRONG_EDGE_TEAM_65","EXTERNAL_RATINGS_FAMILY",_ex_enough&_exstf.ge(.65),desc=">=65% of META-source-out indices have team edge >=2",min_n=30)
        if has("_V2182_PT_EXMETA_STRONG_OPP_FRAC"):
            add("PT_EXMETA_STRONG_EDGE_OPP_65","EXTERNAL_RATINGS_FAMILY",_ex_enough&_exsof.ge(.65),desc=">=65% of META-source-out indices have opponent edge >=2",min_n=30)
        if has("_V2182_PT_EXMETA_STD"):
            add("PT_EXMETA_LOW_DISPERSION_LE3","EXTERNAL_RATINGS_FAMILY",_ex_enough&_exstd.le(3)&_exstd.notna(),desc="META-source-out prediction dispersion <=3",min_n=30)
            add("PT_EXMETA_HIGH_DISPERSION_GE6","EXTERNAL_RATINGS_FAMILY",_ex_enough&_exstd.ge(6),desc="META-source-out prediction dispersion >=6",min_n=30)
        if has("_V2182_PT_EXMETA_IQR"):
            add("PT_EXMETA_IQR_LE4","EXTERNAL_RATINGS_FAMILY",_ex_enough&_exiqr.le(4)&_exiqr.notna(),desc="META-source-out prediction IQR <=4",min_n=30)
        if has("_V2182_PT_EXMETA_CLUSTER_MEDIAN_EDGE_POINTS"):
            add("PT_EXMETA_CLUSTER_MEDIAN_TEAM_2PLUS","EXTERNAL_RATINGS_FAMILY",_excl_enough&_exclmed.ge(2),desc="META-source-out cluster-balanced median edge >= +2",min_n=30)
            add("PT_EXMETA_CLUSTER_MEDIAN_OPP_2PLUS","EXTERNAL_RATINGS_FAMILY",_excl_enough&_exclmed.le(-2),desc="META-source-out cluster-balanced median edge <= -2",min_n=30)
        if has("_V2182_PT_EXMETA_CLUSTER_TEAM_AGREE_FRAC"):
            add("PT_EXMETA_CLUSTER_CONSENSUS_TEAM_70","EXTERNAL_RATINGS_FAMILY",_excl_enough&_excltf.ge(.70),desc=">=70% of META-source-out external clusters favor team",min_n=30)
        if has("_V2182_PT_EXMETA_CLUSTER_OPP_AGREE_FRAC"):
            add("PT_EXMETA_CLUSTER_CONSENSUS_OPP_70","EXTERNAL_RATINGS_FAMILY",_excl_enough&_exclof.ge(.70),desc=">=70% of META-source-out external clusters favor opponent",min_n=30)

        # Prediction Tracker's own aggregate lineavg/linemedian are retained as
        # separate diagnostics but still part of the same correlated family.
        _ptavg=nfirst("_V218_PT_TRACKER_AVG_EDGE_POINTS")
        _ptmed=nfirst("_V218_PT_TRACKER_MEDIAN_EDGE_POINTS")
        if has("_V218_PT_TRACKER_AVG_EDGE_POINTS"):
            add("PT_TRACKER_AVG_TEAM_2PLUS","EXTERNAL_RATINGS_FAMILY",_ptavg.ge(2),desc="Prediction Tracker published average edge >= +2",min_n=30)
            add("PT_TRACKER_AVG_OPP_2PLUS","EXTERNAL_RATINGS_FAMILY",_ptavg.le(-2),desc="Prediction Tracker published average edge <= -2",min_n=30)
        if has("_V218_PT_TRACKER_MEDIAN_EDGE_POINTS"):
            add("PT_TRACKER_MEDIAN_TEAM_2PLUS","EXTERNAL_RATINGS_FAMILY",_ptmed.ge(2),desc="Prediction Tracker published median edge >= +2",min_n=30)
            add("PT_TRACKER_MEDIAN_OPP_2PLUS","EXTERNAL_RATINGS_FAMILY",_ptmed.le(-2),desc="Prediction Tracker published median edge <= -2",min_n=30)

        spec_edge_cols=[c for c in g.columns if str(c).startswith("_V29_SPEC_") and str(c).endswith("_EDGE_POINTS")]
        for c in sorted(spec_edge_cols):
            slug=str(c)[len("_V29_SPEC_"):-len("_EDGE_POINTS")]
            se=nfirst(c); divc=f"_V29_SPEC_{slug}_DIVERGENCE_FROM_CORE"; cutc=f"_V29_SPEC_{slug}_DIVERGENCE_CUT"
            fam="RESEARCH_SPECIALIST_"+slug[:28]
            add(f"SPEC_{slug}_EDGE_TEAM_2PLUS",fam,se.ge(2),desc=f"{slug} specialist OOF edge >= +2",min_n=30)
            add(f"SPEC_{slug}_EDGE_OPP_2PLUS",fam,se.le(-2),desc=f"{slug} specialist OOF edge <= -2",min_n=30)
            if has("_V29_CORE_INCUMBENT_EDGE_POINTS"):
                good=core.notna()&se.notna()
                add(f"SPEC_{slug}_CORE_STRONG_AGREE",fam,good&(core.abs().ge(2))&(se.abs().ge(2))&(np.sign(core)==np.sign(se)),desc=f"{slug} and CORE strong agreement",min_n=30)
                add(f"SPEC_{slug}_CORE_STRONG_CONFLICT",fam,good&(core.abs().ge(2))&(se.abs().ge(2))&(np.sign(core)!=np.sign(se)),desc=f"{slug} and CORE strong conflict",min_n=30)
            if has(divc,cutc):
                dv=nfirst(divc); dc=nfirst(cutc)
                add(f"SPEC_{slug}_CORE_DIVERGENCE",fam,dv.ge(dc)&dc.notna(),desc=f"{slug} discovery-frozen divergence from CORE",min_n=30)

    # Conference identity / pairs, rivalry and team-specific memory.
    conf=tfirst("Conference","Team_Conference","Conference_Norm","Context_Conference")
    oppconf=tfirst("Opponent_Conference","Opp_Conference","Opponent_Conference_Norm","Context_Opp_Conference")
    if conf.ne("").any():
        vc=conf.value_counts()
        for v,cnt in vc.items():
            if v and v not in {"UNKNOWN"} and (for_live or cnt>=80):
                add("CONF_"+re.sub(r"[^A-Z0-9]+","_",v)[:28],"CONFERENCE",conf.eq(v),f"Conference={v}",source_ok=True)
    if conf.ne("").any() and oppconf.ne("").any():
        add("SAME_CONFERENCE","CONFERENCE_PAIR",conf.eq(oppconf)&conf.ne(""),source_ok=True)
        pairs=conf+"__VS__"+oppconf; vc=pairs.value_counts()
        for v,cnt in vc.items():
            if "__VS__" in v and "UNKNOWN" not in v and (for_live or cnt>=60):
                add("CONFPAIR_"+re.sub(r"[^A-Z0-9]+","_",v)[:36],"CONFERENCE_PAIR",pairs.eq(v),v.replace("__VS__"," vs "),source_ok=True)
    coach=tfirst("Head_Coach","Coach","Team_Head_Coach")
    if coach.ne("").any():
        for v,cnt in coach.value_counts().items():
            if v and (for_live or cnt>=40): add("COACH_"+re.sub(r"[^A-Z0-9]+","_",v)[:32],"COACH_ERA",coach.eq(v),f"Coach={v}",source_ok=True)
    team=tfirst("Team_Norm","Team","Home_Team_Norm","Home_Team")
    if team.ne("").any():
        for v,cnt in team.value_counts().items():
            if v and (for_live or cnt>=35): add("TEAM_"+re.sub(r"[^A-Z0-9]+","_",v)[:32],"TEAM_SPECIFIC",team.eq(v),f"Team={v}",source_ok=True)

    subdiv=tfirst("Opponent_Subdivision","Opp_Subdivision","Context_Opp_Subdivision")
    add("VS_FCS","OPPONENT_CLASS",subdiv.str.contains("FCS",na=False),source_ok=has("Opponent_Subdivision","Opp_Subdivision","Context_Opp_Subdivision"),min_n=20)
    return atoms

def _sys_norm_market(v):
    s = str(v or "").lower().strip()
    if s in {"spread", "spreads", "ats"}:
        return "spreads"
    if s in {"total", "totals", "ou", "o/u", "overunder"}:
        return "totals"
    if s in {"h2h", "ml", "moneyline", "money_line", "headtohead"}:
        return "h2h"
    return s

def add_pathi_football_key_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Eric Pathi-style NFL/NCAAF football market-structure features.

    These are deterministic engineering features based on Pathi's public emphasis
    on line making, key numbers, price/value and football underdog roles. They do
    not claim that Pathi published these exact formulas/weights.

    Existing Crossed_Key_3/7 and Dist_to_3/7 names are intentionally overridden
    for NFL/NCAAF spreads with sign-aware logic so favorite moves through -3/-7
    are treated the same way as dog moves through +3/+7.
    """
    if df is None or df.empty:
        return df.copy() if df is not None else df

    out = df.copy()
    idx = out.index

    def _num_candidates(*names):
        s = pd.Series(np.nan, index=idx, dtype="float64")
        for name in names:
            if name in out.columns:
                _cand = pd.to_numeric(out[name], errors="coerce")
                s = s.where(s.notna(), _cand)
        return s

    sport = out.get("Sport", out.get("Sport_Norm", pd.Series("", index=idx))).astype(str).str.upper().str.strip()
    market_raw = out.get("Market", out.get("Market_Norm", pd.Series("", index=idx))).astype(str).str.lower().str.strip()
    market = market_raw.map(lambda x: _sys_norm_market(x) if '_sys_norm_market' in globals() else ({'spread':'spreads','total':'totals','ml':'h2h','moneyline':'h2h'}.get(x,x)))
    cur = _num_candidates("Value", "Spread_Value")
    opn = _num_candidates("Opening_Spread", "First_Line_Value", "Open_Value", "Opening_Line")

    fb_spread = sport.isin(["NFL", "NCAAF"]) & market.eq("spreads") & cur.notna()
    has_open = fb_spread & opn.notna()
    abs_cur = cur.abs()
    abs_opn = opn.abs()
    is_dog = fb_spread & cur.gt(0)
    is_fav = fb_spread & cur.lt(0)

    # Exact half-point spread position for NFL/NCAAF.  This mirrors the
    # BigQuery feature view but is generated here too so training/serving do
    # not depend on the view being the only source.  Examples:
    # -3.5 -> -7, -3 -> -6, -2.5 -> -5, +2.5 -> 5, +3 -> 6, +3.5 -> 7.
    _fb_key_pos = np.full(len(out), -999, dtype=np.int16)
    _fb_mask_arr = fb_spread.to_numpy(dtype=bool, copy=False) & np.isfinite(cur.to_numpy(dtype=float, copy=False))
    if _fb_mask_arr.any():
        _fb_key_pos[_fb_mask_arr] = np.rint(
            cur.to_numpy(dtype=float, copy=False)[_fb_mask_arr] * 2.0
        ).astype(np.int16)
    out["Football_Key_Position_Bucket"] = pd.Series(_fb_key_pos, index=idx, dtype="int16")

    # Existing + extended generic key columns.
    for key in (3, 7, 10, 14):
        cross_col = f"Crossed_Key_{key}"
        dist_col = f"Dist_to_{key}"
        if cross_col not in out.columns:
            out[cross_col] = np.int8(0)
        if dist_col not in out.columns:
            out[dist_col] = np.nan

        strict_cross = has_open & ((abs_opn - float(key)) * (abs_cur - float(key)) < 0)
        touch_cross = has_open & (
            (np.isclose(abs_opn, float(key), atol=1e-9) & ~np.isclose(abs_cur, float(key), atol=1e-9)) |
            (np.isclose(abs_cur, float(key), atol=1e-9) & ~np.isclose(abs_opn, float(key), atol=1e-9))
        )
        out.loc[fb_spread, cross_col] = (strict_cross | touch_cross).loc[fb_spread].astype("int8")
        out.loc[fb_spread, dist_col] = (abs_cur.loc[fb_spread] - float(key)).abs().astype("float32")

        out[f"Pathi_FB_On_Key_{key}"] = (fb_spread & np.isclose(abs_cur, float(key), atol=1e-9)).astype("int8")

    crossed_any = pd.Series(False, index=idx)
    strict_any = pd.Series(False, index=idx)
    onto_any = pd.Series(False, index=idx)
    off_any = pd.Series(False, index=idx)
    for key in (3.0, 7.0, 10.0, 14.0):
        crossed_any |= has_open & (
            ((abs_opn-key)*(abs_cur-key) < 0) |
            (np.isclose(abs_opn,key,atol=1e-9) & ~np.isclose(abs_cur,key,atol=1e-9)) |
            (np.isclose(abs_cur,key,atol=1e-9) & ~np.isclose(abs_opn,key,atol=1e-9))
        )
        strict_any |= has_open & ((abs_opn-key)*(abs_cur-key) < 0)
        onto_any |= has_open & np.isclose(abs_cur,key,atol=1e-9) & ~np.isclose(abs_opn,key,atol=1e-9)
        off_any |= has_open & np.isclose(abs_opn,key,atol=1e-9) & ~np.isclose(abs_cur,key,atol=1e-9)

    # With the selected team's spread, lower number = market movement toward that team:
    # favorite -3 -> -4 and dog +4 -> +3.
    toward = has_open & cur.lt(opn)
    away = has_open & cur.gt(opn)
    out["Pathi_FB_Crossed_Key_Toward_Team"] = (crossed_any & toward).astype("int8")
    out["Pathi_FB_Crossed_Key_Away_From_Team"] = (crossed_any & away).astype("int8")
    out["Pathi_FB_Moved_Onto_Key"] = onto_any.astype("int8")
    out["Pathi_FB_Moved_Off_Key"] = off_any.astype("int8")
    out["Pathi_FB_Moved_Through_Key"] = strict_any.astype("int8")

    # Hook / protected-number flags. Ranges intentionally allow quarter-point feeds.
    for key in (3.0, 7.0, 10.0):
        k = str(int(key))
        out[f"Pathi_FB_Dog_Hook_Above_{k}"] = (is_dog & cur.gt(key) & cur.lt(key + 1.0)).astype("int8")
        out[f"Pathi_FB_Favorite_Below_Key_{k}"] = (is_fav & abs_cur.lt(key) & abs_cur.gt(key - 1.0)).astype("int8")
    for key in (3.0, 7.0):
        k = str(int(key))
        out[f"Pathi_FB_Dog_Below_Key_{k}"] = (is_dog & cur.lt(key) & cur.gt(key - 1.0)).astype("int8")
        out[f"Pathi_FB_Favorite_Laying_Hook_{k}"] = (is_fav & abs_cur.gt(key) & abs_cur.lt(key + 1.0)).astype("int8")

    # Dog bands: explicit rather than assuming one unpublished Pathi cutoff.
    out["Pathi_FB_Dog_0_to_3"] = (is_dog & cur.gt(0) & cur.lt(3.0)).astype("int8")
    out["Pathi_FB_Dog_3_to_3_5"] = (is_dog & cur.ge(3.0) & cur.le(3.5)).astype("int8")
    out["Pathi_FB_Dog_3_5_to_6_5"] = (is_dog & cur.gt(3.5) & cur.le(6.5)).astype("int8")
    out["Pathi_FB_Dog_On_7"] = (is_dog & np.isclose(cur, 7.0, atol=1e-9)).astype("int8")
    out["Pathi_FB_Dog_Above_7"] = (is_dog & cur.gt(7.0) & cur.lt(10.0)).astype("int8")
    out["Pathi_FB_Dog_10_Plus"] = (is_dog & cur.ge(10.0)).astype("int8")

    # User-provided Pathi football system (2026-09-11): if the underdog spread
    # is within 10 points of the game total, play the dog. Prefer current/current
    # lines; when only opening total exists, pair it with opening spread.
    _cur_total = _num_candidates("Current_Total", "Total_Value", "Total_Game")
    _open_total = _num_candidates("Opening_Total", "TOT_Open", "Open_Total")
    _system_total = _cur_total.combine_first(_open_total)
    _system_spread = cur.where(_cur_total.notna(), opn.where(_open_total.notna(), cur))
    _total_spread_gap = _system_total - _system_spread.abs()
    _gap_ready = fb_spread & _system_total.notna() & _system_spread.notna() & _total_spread_gap.ge(0)
    out["Pathi_FB_TotalSpread_Gap"] = _total_spread_gap.where(_gap_ready).astype("float32")
    out["Pathi_FB_Dog_Implied_Team_Total"] = (_total_spread_gap / 2.0).where(_gap_ready & is_dog).astype("float32")
    out["Pathi_FB_Dog_TotalSpread_Gap_LE10_DataReady"] = _gap_ready.astype("int8")
    out["Pathi_FB_Dog_TotalSpread_Gap_LE10"] = (_gap_ready & is_dog & _total_spread_gap.le(10.0)).astype("int8")

    # Engineering score for the value of the CURRENT number around 3/7/10/14.
    # Positive = favorable side of nearest key; negative = unfavorable side.
    # 3 and 7 receive larger weights because they are materially more important in NFL pricing.
    key_weights = np.asarray([4.0, 3.0, 1.5, 1.0], dtype=np.float32)
    key_nums = np.asarray([3.0, 7.0, 10.0, 14.0], dtype=np.float32)
    def _key_value(series):
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float32, copy=False)
        ans = np.full(vals.shape, np.nan, dtype=np.float32)
        finite = np.isfinite(vals)
        if not finite.any():
            return pd.Series(ans, index=idx, dtype="float32")
        ax = np.abs(vals[finite])
        dist = np.abs(ax[:, None] - key_nums[None, :])
        nearest_i = np.argmin(dist, axis=1)
        nearest = key_nums[nearest_i]
        delta = ax - nearest
        w = key_weights[nearest_i]
        xv = vals[finite]
        res = np.zeros_like(xv, dtype=np.float32)
        near = np.abs(delta) <= 1.0
        on = near & (np.abs(delta) < 1e-6)
        dog = near & ~on & (xv > 0)
        fav = near & ~on & (xv < 0)
        res[on] = 0.25 * w[on]
        res[dog] = np.where(delta[dog] > 0, w[dog], -w[dog])
        res[fav] = np.where(delta[fav] < 0, w[fav], -w[fav])
        ans[finite] = res
        return pd.Series(ans, index=idx, dtype="float32")

    cur_val = _key_value(cur).where(fb_spread)
    open_val = _key_value(opn).where(has_open)
    out["Pathi_FB_Current_Key_Value"] = cur_val.astype("float32")
    out["Pathi_FB_Opening_Key_Value"] = open_val.astype("float32")
    out["Pathi_FB_Key_Value_Score"] = out["Pathi_FB_Current_Key_Value"]
    out["Pathi_FB_Key_Value_Change"] = (cur_val - open_val).astype("float32")
    out["Pathi_FB_Key_Value_Lost_From_Open"] = (open_val - cur_val).clip(lower=0).astype("float32")
    out["Pathi_FB_Key_DataReady"] = has_open.astype("int8")

    # Regime interactions become available after team/game state is attached.
    post = _num_candidates("Pathi_FB_Is_Postseason", "Is_Postseason", "Is_Playoffs").fillna(0).gt(0.5)
    reg = _num_candidates("Pathi_FB_Is_Regular_Season", "Is_Regular_Season").fillna(0).gt(0.5)
    out["Pathi_FB_Is_Postseason"] = (fb_spread & post).astype("int8")
    out["Pathi_FB_Is_Regular_Season"] = (fb_spread & reg).astype("int8")
    out["Pathi_FB_Key3_x_Postseason"] = (out["Pathi_FB_On_Key_3"].eq(1) & post & fb_spread).astype("int8")
    out["Pathi_FB_Key7_x_Postseason"] = (out["Pathi_FB_On_Key_7"].eq(1) & post & fb_spread).astype("int8")
    out["Pathi_FB_Dog_x_Postseason"] = (is_dog & post).astype("int8")
    out["Pathi_FB_Favorite_x_Postseason"] = (is_fav & post).astype("int8")
    out["Pathi_FB_LineMoveToward_x_Postseason"] = (toward & post).astype("int8")

    # For non-football / non-spread rows these are structural non-signals, not missing calculations.
    return out


# V55_CONSOLIDATED_FROZEN_ATOM_DEPENDENCIES_20261130
from typing import Iterable
PT_STABLE_FIVE_SHADOW_SOURCES = {
    "PI_RATE_BIAS": "PI_RATE_BIAS",
    "KEEPER": "KEEPER",
    "ESPN_FPI": "ESPN_FPI",
    "MASSEY": "ptidx__linemassey",
    "SAGARIN_PREDICTOR": "ptidx__linesagpred",
}

PT_STABLE_FIVE_MIN_AVAILABLE = 3

PT_STABLE_FIVE_SHADOW_CONTRACT = "FIVE_SOURCE_EQUAL_WEIGHT_SHADOW_MIN3_SOURCE_20261013"

PT_SYSTEM_HEADER_ALIASES = {
    "DOKTER": ("Dokter", "Dokter Entropy", "linedokter"),
    "PI_RATE_BIAS": ("Pi-Ratings Bias", "Pi Ratings Bias", "Pi-Rating Bias", "Pi Rate Bias", "linepibias"),
    "KEEPER": ("Keeper", "Keeper Ratings", "linekeep"),
    "ESPN_FPI": ("ESPN FPI", "FPI", "lineespn", "linefpi"),
    "PIGSKIN_INDEX": ("Pigskin Index", "Pigskin", "linepig"),
}

PT_INDEX_RESERVED_HEADERS = {"line", "lineopen", "lineavg", "linemedian", "linestd"}

PT_INDEX_CANONICAL_HEADER_ALIASES = {
    # Same provider, renamed by Prediction Tracker across seasons.
    "lineespn": "linefpi",
    "linemass": "linemassey",
    "linebill": "linebillings",
}

PT_INDEX_DISPLAY_NAMES = {
    "linehow": "Howell",
    "linedokter": "Dokter",
    "linebihl": "Bihl System",
    "linemidweek": "Midweek",
    "linekeep": "Keeper",
    "linecong": "Congrove Computer Rankings",
    "linebillings": "Billingsley",
    "lineharville": "David Harville",
    "linebig200": "Big 200",
    "linepve": "PvE Sports Ratings",
    "linepiratings": "Pi-Ratings",
    "linepimean": "Pi-Ratings Mean",
    "linepibias": "Pi-Ratings Bias",
    "linefei": "FEI Projections",
    "linerwp": "Laffaye RWP",
    "linemassey": "Massey Ratings",
    "lineclean": "Cleanup Hitter",
    "linecraig": "Craig",
    "linedonchess": "Donchess",
    "linesag": "Sagarin",
    "linesagpred": "Sagarin Predictor",
    "linesaggm": "Sagarin GM",
    "linesagr": "Sagarin Recent",
    "linenewbury": "Max Newbury",
    "lineversus": "Versus Sports Simulator",
    "linedwig": "Dwiggins",
    "linefpi": "ESPN FPI",
    "linetalis": "Talisman Red",
    "linecfp": "CFP",
    "linepig": "Pigskin Index",
    "linefidler": "Fidler Book",
    "linedial": "Odds Dial",
    "linel2": "Least Squares",
    "linepfz": "PerformanZ Ratings",
    "linemoore": "Sonny Moore",
    "lineelo": "Beck Elo",
    "linelaz": "Laz Index",
    "linekam": "Edward Kambour",
    "linel2hf": "Least Squares w/HFA",
    "linekerns": "Stephen Kerns",
    "lineteamrank": "TeamRankings",
    "linefluker": "Slate Fluker",
    "linelog": "Logistic Regression",
    "linecons": "Massey Consensus",
    "lineloud": "Loudsound",
    "linecurry": "Daniel Curry Index",
    "linedunk": "Dunkel Index",
    "linewayward": "Waywardtrends",
    "linedoi": "Director of Information",
    "lineborn": "Born",
    "lineca": "Computer Adjusted Line",
    # Historical/source-retired IDs preserved by exact source header.
    "linepayne": "Payne Power Ratings",
    "linepaynep": "Payne Power Ratings P",
    "linepaynewl": "Payne Power Ratings W/L",
    "linefox": "Fox",
    "linepugh": "Pugh",
    "linecather": "Cather",
    "lineargh": "ARGH",
}

PT_INDEX_SOURCE_CLUSTERS = {
    "SAGARIN": {"linesag", "linesagpred", "linesaggm", "linesagr"},
    "PI_RATINGS": {"linepiratings", "linepimean", "linepibias"},
    "REGRESSION": {"linel2", "linel2hf", "linelog"},
    "PAYNE": {"linepayne", "linepaynep", "linepaynewl"},
}

PT_META_CONSTITUENT_INDEX_IDS = frozenset({
    "linedokter",
    "linepibias",
    "linekeep",
    "linefpi",   # lineespn canonicalizes to linefpi
    "linepig",
})

def _pt_index_canonical_header(x: Any) -> str:
    k=str(x).strip().lower()
    return PT_INDEX_CANONICAL_HEADER_ALIASES.get(k,k)

def _pt_index_display_name(canon: str) -> str:
    return PT_INDEX_DISPLAY_NAMES.get(str(canon), str(canon))

def _pt_index_source_cluster(canon: str) -> str:
    c=str(canon)
    for cluster,members in PT_INDEX_SOURCE_CLUSTERS.items():
        if c in members:
            return cluster
    # Every other provider is its own source cluster. This prevents Sagarin/Pi
    # variants from receiving multiple consensus votes while retaining all systems.
    return c.upper()

PT_EXTERNAL_CONSENSUS_MIN_CLUSTERS = 8

PT_EXTERNAL_CONSENSUS_CONTRACT = "META_SOURCE_CLUSTER_OUT_CLUSTER_BALANCED_MEDIAN_MIN8"

def _pt_attach_current_external_consensus_fields(out: pd.DataFrame) -> pd.DataFrame:
    """Attach a current-board consensus independent of the frozen five-system META."""
    x=out.copy()
    idx_cols=[str(c) for c in x.columns if str(c).startswith("ptidx__")]
    meta_clusters={_pt_index_source_cluster(k) for k in PT_META_CONSTITUENT_INDEX_IDS}
    eligible=[]
    cluster_to_cols={}
    for c in idx_cols:
        canon=str(c)[len("ptidx__"):]
        cluster=_pt_index_source_cluster(canon)
        if cluster in meta_clusters:
            continue
        eligible.append(c)
        cluster_to_cols.setdefault(cluster,[]).append(c)

    n=len(x)
    raw_index_count=np.zeros(n,dtype=float)
    if eligible:
        _raw=np.column_stack([pd.to_numeric(x[c],errors="coerce").to_numpy(float) for c in eligible])
        raw_index_count=np.isfinite(_raw).sum(axis=1).astype(float)

    cluster_names=sorted(cluster_to_cols)
    cluster_mat=np.full((n,len(cluster_names)),np.nan,dtype=float)
    for j,cluster in enumerate(cluster_names):
        cols=cluster_to_cols[cluster]
        vals=np.column_stack([pd.to_numeric(x[c],errors="coerce").to_numpy(float) for c in cols])
        for i in range(n):
            v=vals[i,np.isfinite(vals[i])]
            if v.size:
                cluster_mat[i,j]=float(np.median(v))

    cluster_count=np.isfinite(cluster_mat).sum(axis=1).astype(float) if cluster_mat.size else np.zeros(n,dtype=float)
    consensus=np.full(n,np.nan,dtype=float)
    dispersion=np.full(n,np.nan,dtype=float)
    iqr=np.full(n,np.nan,dtype=float)
    for i in range(n):
        v=cluster_mat[i,np.isfinite(cluster_mat[i])] if cluster_mat.size else np.asarray([],dtype=float)
        if v.size>=PT_EXTERNAL_CONSENSUS_MIN_CLUSTERS:
            consensus[i]=float(np.median(v))
            if v.size>=2:
                dispersion[i]=float(np.std(v))
                iqr[i]=float(np.percentile(v,75)-np.percentile(v,25))

    x["external_consensus_home_margin"]=consensus
    x["external_consensus_index_count"]=raw_index_count
    x["external_consensus_cluster_count"]=cluster_count
    x["external_consensus_cluster_std"]=dispersion
    x["external_consensus_cluster_iqr"]=iqr
    x["external_consensus_status"]=np.where(np.isfinite(consensus),"READY","INSUFFICIENT_CLUSTERS")
    x["external_consensus_contract"]=PT_EXTERNAL_CONSENSUS_CONTRACT
    return x

PT_IDENTITY_HEADER_ALIASES = {
    "HOME": ("Home", "Home Team", "HomeTeam"),
    "AWAY": ("Road", "Away", "Visitor", "Visiting Team", "Visitor Team", "Away Team"),
}

PT_CURRENT_SEASON = 2026

def _pt_col_key(x: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(x).lower()).strip()

def _pt_team_key(x: Any) -> str:
    s=_pt_col_key(x)
    # Conservative school-name normalization. Mascots are intentionally not
    # stripped; fuzzy matching below maps short external school names to the
    # longer canonical team names used by the historical frame.
    repl={
        "st":"state","mich":"michigan","fla":"florida","car":"carolina",
        "ill":"illinois","ind":"indiana","mass":"massachusetts","miss":"mississippi",
        "mo":"missouri","tenn":"tennessee","tex":"texas","va":"virginia",
        "wash":"washington","wis":"wisconsin","conn":"connecticut","colo":"colorado",
        "ark":"arkansas","cal":"california","la":"louisiana","neb":"nebraska",
    }
    toks=[]
    for t in s.split(): toks.append(repl.get(t,t))
    s=" ".join(toks)
    # Common tracker spellings. Replace WHOLE tokens/phrases only.
    # Plain str.replace("n illinois", ...) corrupts "northern illinois" into
    # "northernorthern illinois"; similarly "southern miss" corrupts
    # "southern mississippi". Replays must preserve real school identity.
    substitutions=(
        (r"n c state", "north carolina state"),
        (r"nc state", "north carolina state"),
        (r"s c state", "south carolina state"),
        (r"sc state", "south carolina state"),
        (r"e michigan", "eastern michigan"),
        (r"w michigan", "western michigan"),
        (r"c michigan", "central michigan"),
        (r"n illinois", "northern illinois"),
        (r"s mississippi", "southern mississippi"),
        (r"southern miss", "southern mississippi"),
    )
    for source, dest in substitutions:
        s=re.sub(r"(?<![a-z0-9])"+source+r"(?![a-z0-9])",dest,s)
    return re.sub(r"\s+"," ",s).strip()

def _pt_find_col(cols: Iterable[str], aliases: Iterable[str]) -> str | None:
    """Legacy/general resolver for non-system convenience fields only.

    System identity must use _pt_resolve_strict_col; this helper may use a
    contained match for generic fields such as opening line/date.
    """
    keyed={str(c):_pt_col_key(c) for c in cols}
    aa=[_pt_col_key(x) for x in aliases]
    for c,k in keyed.items():
        if k in aa: return c
    for a in aa:
        if len(a)<3: continue
        hits=[c for c,k in keyed.items() if a in k]
        if len(hits)==1: return hits[0]
    return None

def _pt_resolve_strict_col(cols: Iterable[str], aliases: Iterable[str]) -> tuple[str | None,list[str]]:
    """Resolve a column only by an exact normalized header identity.

    Returns (unique_match, all_matches).  More than one match is ambiguous and
    therefore fails closed.  No position, substring, or fuzzy fallback exists.
    """
    alias_keys={_pt_col_key(x) for x in aliases}
    hits=[str(c) for c in cols if _pt_col_key(c) in alias_keys]
    uniq=[]
    for c in hits:
        if c not in uniq: uniq.append(c)
    return (uniq[0] if len(uniq)==1 else None),uniq

def _pt_read_csv_frame(raw: bytes) -> tuple[pd.DataFrame | None,list[str]]:
    errs=[]
    for kwargs in (
        {"engine":"python","on_bad_lines":"skip"},
        {"engine":"python","on_bad_lines":"skip","encoding":"latin1"},
    ):
        try:
            df=pd.read_csv(io.BytesIO(raw),**kwargs)
            if not df.empty: return df.dropna(axis=1,how="all").copy(),errs
        except Exception as e:
            errs.append(f"{type(e).__name__}:{e}")
    return None,errs

def _pt_numeric(s: pd.Series) -> pd.Series:
    if s is None: return pd.Series(dtype=float)
    return pd.to_numeric(s.astype(str).str.replace(r"[^0-9+\-.]","",regex=True).replace({"":"nan",".":"nan","-":"nan","+":"nan"}),errors="coerce")

def _pt_parse_csv(raw: bytes, season: int, *, verified_header_map: dict[str,str] | None=None, source_context: str="CSV", log_func=print) -> tuple[pd.DataFrame, dict[str,Any]]:
    """Parse Prediction Tracker without positional system assumptions.

    Home/Road and all five benchmark systems are resolved by exact header name.
    Prediction Tracker source-native CSV IDs are accepted only through the
    explicit exact-header whitelist above. No positional/fuzzy inference is used.
    """
    df,errs=_pt_read_csv_frame(raw)
    if df is None or df.empty:
        return pd.DataFrame(),{"status":"PARSE_FAIL","season":int(season),"errors":errs}
    cols=list(map(str,df.columns))
    log_func(f"[NCAAF-PT-HEADER] season={int(season)} source={source_context} columns={json.dumps(cols,separators=(',',':'))}")

    home,home_hits=_pt_resolve_strict_col(cols,PT_IDENTITY_HEADER_ALIASES["HOME"])
    away,away_hits=_pt_resolve_strict_col(cols,PT_IDENTITY_HEADER_ALIASES["AWAY"])
    if home is None or away is None:
        diag={"status":"IDENTITY_COLUMNS_MISSING","season":int(season),"columns":cols,"home_hits":home_hits,"away_hits":away_hits}
        log_func(f"[NCAAF-PT-COLUMN-MAP] season={int(season)} source={source_context} status=FAIL identity=HOME:{home_hits},AWAY:{away_hits} authority=0")
        return pd.DataFrame(),diag

    verified_header_map=verified_header_map or {}
    syscols={}; ambiguity={}; resolution={}
    for canon,aliases in PT_SYSTEM_HEADER_ALIASES.items():
        exact,exact_hits=_pt_resolve_strict_col(cols,aliases)
        manifest_col=str(verified_header_map.get(canon,"") or "")
        manifest_match=manifest_col if manifest_col in cols else None
        candidates=[]
        if exact: candidates.append((exact,"EXACT_HEADER"))
        if manifest_match and manifest_match not in [x[0] for x in candidates]: candidates.append((manifest_match,"VERIFIED_MANIFEST"))
        if len(candidates)==1:
            syscols[canon]=candidates[0][0]; resolution[canon]=candidates[0][1]
        elif len(candidates)>1 and len({x[0] for x in candidates})==1:
            syscols[canon]=candidates[0][0]; resolution[canon]="EXACT_AND_MANIFEST"
        elif len(candidates)>1:
            syscols[canon]=None; ambiguity[canon]=[x[0] for x in candidates]; resolution[canon]="AMBIGUOUS"
        else:
            syscols[canon]=None; resolution[canon]="MISSING"
    reverse={}
    for canon,col in syscols.items():
        if col: reverse.setdefault(col,[]).append(canon)
    duplicate_assign={c:v for c,v in reverse.items() if len(v)>1}
    if duplicate_assign:
        for c,canons in duplicate_assign.items():
            for canon in canons:
                syscols[canon]=None; resolution[canon]="DUPLICATE_SOURCE_COLUMN"; ambiguity[canon]=[c]

    missing=[k for k,v in syscols.items() if v is None]
    legacy_map_status="FULL_FIVE_VERIFIED" if not missing and not ambiguity else "INCOMPLETE_LEGACY_BENCHMARK"
    map_status=legacy_map_status if int(season)<int(PT_CURRENT_SEASON) else "CURRENT_FIVE_PENDING_INDEX"
    log_func(
        f"[NCAAF-PT-COLUMN-MAP] season={int(season)} source={source_context} status={map_status} "
        f"DOKTER={syscols.get('DOKTER')} PI_RATE_BIAS={syscols.get('PI_RATE_BIAS')} KEEPER={syscols.get('KEEPER')} "
        f"ESPN_FPI={syscols.get('ESPN_FPI')} PIGSKIN_INDEX={syscols.get('PIGSKIN_INDEX')} "
        f"legacy_optional_missing={missing if int(season)>=int(PT_CURRENT_SEASON) else []} "
        f"legacy_missing={missing if int(season)<int(PT_CURRENT_SEASON) else []} "
        f"ambiguous={ambiguity} resolution={resolution} authority=0"
    )

    line_col=_pt_find_col(cols,["line","updated line","current line","spread"])
    open_col=_pt_find_col(cols,["lineopen","line open","opening line","open line","opening"])
    avg_col=_pt_find_col(cols,["lineavg","prediction avg","prediction average","system average","average prediction"])
    med_col=_pt_find_col(cols,["linemedian","prediction median","median prediction"])
    std_col=_pt_find_col(cols,["linestd","prediction std","prediction standard deviation","system std"])
    date_col=_pt_find_col(cols,["date","game date","gamedate"])
    out=pd.DataFrame(index=df.index)
    out["season"]=int(season)
    out["home_raw"]=df[home].astype(str).str.strip()
    out["away_raw"]=df[away].astype(str).str.strip()
    out["home_key"]=out["home_raw"].map(_pt_team_key)
    out["away_key"]=out["away_raw"].map(_pt_team_key)
    out["game_date"]=pd.to_datetime(df[date_col],errors="coerce").dt.strftime("%Y-%m-%d") if date_col else ""
    out["tracker_line_home"]=_pt_numeric(df[line_col]) if line_col else np.nan
    out["tracker_open_home"]=_pt_numeric(df[open_col]) if open_col else np.nan
    out["prediction_avg_home"]=_pt_numeric(df[avg_col]) if avg_col else np.nan
    out["prediction_median_home"]=_pt_numeric(df[med_col]) if med_col else np.nan
    out["prediction_std_home"]=_pt_numeric(df[std_col]) if std_col else np.nan
    for k,c in syscols.items(): out[k]=_pt_numeric(df[c]) if c else np.nan

    # Preserve the full source-native Prediction Tracker predictor universe.
    # Only exact `line*` fields are eligible, with market/aggregate line fields
    # explicitly excluded. No positional or fuzzy system identity is introduced.
    _idx_sources={}; _idx_alias_conflicts={}
    for _raw in cols:
        _rk=str(_raw).strip().lower()
        if not _rk.startswith("line") or _rk in PT_INDEX_RESERVED_HEADERS:
            continue
        _canon=_pt_index_canonical_header(_rk)
        _oc=f"ptidx__{_canon}"
        _vv=_pt_numeric(df[_raw])
        _idx_sources.setdefault(_canon,[]).append(str(_raw))
        if _oc not in out.columns:
            out[_oc]=_vv
        else:
            _prev=pd.to_numeric(out[_oc],errors="coerce")
            _new=pd.to_numeric(_vv,errors="coerce")
            _ov=_prev.notna()&_new.notna()
            if _ov.any():
                _bad=(_prev[_ov]-_new[_ov]).abs().gt(.011)
                if bool(_bad.any()):
                    _idx_alias_conflicts[_canon]=int(_bad.sum())
            out[_oc]=_prev.where(_prev.notna(),_new)

    out=_pt_attach_current_external_consensus_fields(out)
    _ext_ready=int(pd.to_numeric(out["external_consensus_home_margin"] if "external_consensus_home_margin" in out.columns else pd.Series(np.nan,index=out.index,dtype=float),errors="coerce").notna().sum())
    _ext_clusters=pd.to_numeric(out.get("external_consensus_cluster_count"),errors="coerce")
    log_func(
        f"[NCAAF-PT-EXTERNAL-CONSENSUS] season={int(season)} source={source_context} "
        f"ready_rows={_ext_ready}/{len(out)} min_clusters={PT_EXTERNAL_CONSENSUS_MIN_CLUSTERS} "
        f"median_cluster_count={float(_ext_clusters.median()) if len(_ext_clusters) else 0.0:.1f} "
        f"contract={PT_EXTERNAL_CONSENSUS_CONTRACT} production_authority=0"
    )

    # Research-only prospective five-source challenger. Historical five-source
    # META and its fixed weights remain unchanged, with full-five fail closed.
    # Identity is source-native; old "linemass" and "lineespn" renames have
    # already been canonically merged into ptidx__linemassey / ESPN_FPI.
    shadow_values=np.column_stack([
        pd.to_numeric(out[src_col],errors="coerce").to_numpy(float)
        if src_col in out.columns else np.full(len(out),np.nan,dtype=float)
        for src_col in PT_STABLE_FIVE_SHADOW_SOURCES.values()
    ])
    shadow_available=np.isfinite(shadow_values)
    shadow_count=shadow_available.sum(axis=1)
    shadow_margin=np.full(len(out),np.nan,dtype=float)
    shadow_ok=shadow_count>=PT_STABLE_FIVE_MIN_AVAILABLE
    if shadow_ok.any():
        shadow_margin[shadow_ok]=np.nanmean(shadow_values[shadow_ok],axis=1)
    out["pt_stable5_shadow_margin_home"]=shadow_margin
    out["pt_stable5_shadow_source_count"]=shadow_count.astype(int)
    out["pt_stable5_shadow_full_five"]=(shadow_count==5).astype(int)
    out["pt_stable5_shadow_min3"]=(shadow_count>=3).astype(int)
    out["pt_stable5_shadow_status"]=np.where(shadow_count==5,"FULL_FIVE",
        np.where(shadow_ok,"PARTIAL_3_OR_4","INSUFFICIENT_LT3"))
    shadow_source_coverage={
        k:int(shadow_available[:,i].sum()) for i,k in enumerate(PT_STABLE_FIVE_SHADOW_SOURCES)
    }
    log_func("[NCAAF-PT-STABLE5-SHADOW] "+json.dumps({
        "season":int(season),"source":source_context,"contract":PT_STABLE_FIVE_SHADOW_CONTRACT,
        "source_rows":int(len(out)),"source_coverage":shadow_source_coverage,
        "full_five_rows":int((shadow_count==5).sum()),
        "partial_3_or_4_rows":int(((shadow_count>=3)&(shadow_count<5)).sum()),
        "insufficient_rows":int((shadow_count<3).sum()),
        "production_authority":0,"automatic_promotion":False,
    },sort_keys=True))

    vals=np.column_stack([pd.to_numeric(out[k],errors="coerce").to_numpy(float) for k in PT_PUBLISHED_WEIGHTS])
    w=np.asarray([PT_PUBLISHED_WEIGHTS[k] for k in PT_PUBLISHED_WEIGHTS],dtype=float)
    legacy_full=np.isfinite(vals).all(axis=1) if legacy_map_status=="FULL_FIVE_VERIFIED" else np.zeros(len(out),dtype=bool)
    legacy_meta=np.full(len(out),np.nan,dtype=float)
    if legacy_full.any(): legacy_meta[legacy_full]=vals[legacy_full]@w

    current_cols=dict(PT_STABLE_FIVE_SHADOW_SOURCES)
    current_missing_headers=[k for k,c in current_cols.items() if c not in out.columns]
    current_contract="CURRENT_FIVE_VERIFIED" if not current_missing_headers else "CURRENT_FIVE_INCOMPLETE"
    current_full=(shadow_count==5) if current_contract=="CURRENT_FIVE_VERIFIED" else np.zeros(len(out),dtype=bool)
    current_meta=np.full(len(out),np.nan,dtype=float)
    if np.any(current_full): current_meta[current_full]=shadow_margin[current_full]

    if int(season)>=int(PT_CURRENT_SEASON):
        meta=current_meta
        component_count=shadow_count.astype(int)
        map_status=current_contract
        active_weights={k:0.2 for k in current_cols}
        active_sources=current_cols
        log_func("[NCAAF-PT-CURRENT-CONTRACT] "+json.dumps({
            "season":int(season),"source":source_context,"status":current_contract,
            "sources":list(current_cols),"source_columns":current_cols,
            "missing_headers":current_missing_headers,
            "full_five_rows":int(np.sum(current_full)),
            "partial_3_or_4_rows":int(np.sum((shadow_count>=3)&(shadow_count<5))),
            "pigskin_required":False,
            "legacy_pigskin_available":bool(syscols.get("PIGSKIN_INDEX")),
            "production_authority":0,"automatic_promotion":False,
        },sort_keys=True))
    else:
        meta=legacy_meta
        component_count=np.isfinite(vals).sum(axis=1).astype(int)
        map_status=legacy_map_status
        active_weights=dict(PT_PUBLISHED_WEIGHTS)
        active_sources={k:syscols.get(k) for k in PT_PUBLISHED_WEIGHTS}

    out["meta_margin_home"]=meta
    out["meta_system_count"]=component_count
    out["pt_header_contract"]=map_status
    bad=out["home_key"].isin({"","home","home team"})|out["away_key"].isin({"","road","away","visitor","visitor team"})
    out=out.loc[~bad].reset_index(drop=True)
    out["source_row"]=np.arange(len(out),dtype=int)
    _component_counts=pd.to_numeric(out["meta_system_count"],errors="coerce").fillna(0).astype(int)
    _idx_cols=[c for c in out.columns if str(c).startswith("ptidx__")]
    _idx_populated=[c for c in _idx_cols if pd.to_numeric(out[c],errors="coerce").notna().any()]
    _idx_any=(out[_idx_cols].apply(pd.to_numeric,errors="coerce").notna().any(axis=1) if _idx_cols else pd.Series(False,index=out.index))
    log_func(
        f"[NCAAF-PT-INDEX-UNIVERSE] season={int(season)} source={source_context} "
        f"canonical_indices={len(_idx_cols)} populated_indices={len(_idx_populated)} "
        f"rows_with_any_index={int(_idx_any.sum())}/{len(out)} alias_conflicts={_idx_alias_conflicts} authority=0"
    )
    return out,{
        "status":"PASS","season":int(season),"rows":int(len(out)),
        "any_component_rows":int((_component_counts>0).sum()),
        "partial_component_rows":int(((_component_counts>0)&(_component_counts<5)).sum()),
        "full_five_rows":int(np.isfinite(out["meta_margin_home"]).sum()),
        "metamodel_status":map_status,"system_columns":syscols,"system_column_resolution":resolution,
        "missing_systems":current_missing_headers if int(season)>=int(PT_CURRENT_SEASON) else missing,
        "ambiguous_systems":ambiguity,"legacy_metamodel_status":legacy_map_status,"legacy_missing_systems":missing,
        "current_system_columns":current_cols,"current_missing_systems":current_missing_headers,"pigskin_required_current":False,
        "home_column":home,"away_column":away,"date_column":date_col,"line_column":line_col,"open_line_column":open_col,
        "prediction_avg_column":avg_col,"prediction_median_column":med_col,"prediction_std_column":std_col,
        "weights":active_weights,"weight_sum":float(sum(active_weights.values())),"active_sources":active_sources,
        "stable5_challenger":{"contract":PT_STABLE_FIVE_SHADOW_CONTRACT,
            "sources":list(PT_STABLE_FIVE_SHADOW_SOURCES),
            "source_coverage":shadow_source_coverage,
            "min_sources":PT_STABLE_FIVE_MIN_AVAILABLE,
            "full_five_rows":int((shadow_count==5).sum()),
            "partial_rows":int(((shadow_count>=3)&(shadow_count<5)).sum()),
            "source_weighting":"EQUAL_AVAILABLE_SOURCES",
            "production_authority":0,"automatic_promotion":False},
        "index_columns":{k:v for k,v in sorted(_idx_sources.items())},
        "index_display_names":{k:_pt_index_display_name(k) for k in sorted(_idx_sources)},
        "index_alias_conflicts":_idx_alias_conflicts,
        "external_consensus_contract":PT_EXTERNAL_CONSENSUS_CONTRACT,
        "external_consensus_ready_rows":int(pd.to_numeric(out["external_consensus_home_margin"] if "external_consensus_home_margin" in out.columns else pd.Series(np.nan,index=out.index,dtype=float),errors="coerce").notna().sum()),
        "external_consensus_min_clusters":PT_EXTERNAL_CONSENSUS_MIN_CLUSTERS,
        "raw_headers":cols,"source_context":source_context,
    }

_V230_RIVALRY_PAIRS = {
    tuple(sorted(x)) for x in [
        ("alabama","auburn"),("alabama","tennessee"),("army","navy"),("air force","army"),("air force","navy"),
        ("ohio state","michigan"),("michigan","michigan state"),("minnesota","wisconsin"),("iowa","iowa state"),("iowa","minnesota"),("iowa","wisconsin"),("iowa","nebraska"),
        ("oklahoma","texas"),("oklahoma","oklahoma state"),("texas","texas a&m"),("baylor","tcu"),("tcu","smu"),("kansas","kansas state"),("kansas","missouri"),
        ("georgia","florida"),("georgia","auburn"),("georgia","georgia tech"),("ole miss","mississippi state"),("tennessee","vanderbilt"),("kentucky","louisville"),
        ("clemson","south carolina"),("florida","florida state"),("florida state","miami fl"),("duke","north carolina"),("north carolina","north carolina state"),("virginia","virginia tech"),("pittsburgh","west virginia"),
        ("usc","ucla"),("usc","notre dame"),("california","stanford"),("oregon","oregon state"),("washington","washington state"),("arizona","arizona state"),("colorado","colorado state"),("utah","byu"),
        ("boise state","fresno state"),("colorado state","wyoming"),("cincinnati","miami oh"),("memphis","uab"),("appalachian state","georgia southern"),("louisiana","louisiana monroe"),
        ("houston","rice"),("utep","new mexico state"),("utsa","texas state"),("fresno state","san jose state"),("nevada","unlv"),("hawaii","fresno state"),
        ("notre dame","navy"),("notre dame","purdue"),("purdue","indiana"),("illinois","northwestern"),("maryland","west virginia"),("syracuse","pittsburgh"),
    ]
}

_V230_TEAM_ENDPOINT_ALIASES = {
    "usc":("usc","southern california"),"ucla":("ucla",),"byu":("byu","brigham young"),"tcu":("tcu","texas christian"),
    "smu":("smu","southern methodist"),"uab":("uab","alabama birmingham"),"utep":("utep","texas el paso"),"utsa":("utsa","texas san antonio"),
    "miami fl":("miami hurricanes","miami fl","miami florida"),"miami oh":("miami redhawks","miami ohio","miami oh"),
    "north carolina state":("north carolina state","nc state"),"louisiana monroe":("louisiana monroe","ul monroe","ulm"),
    "appalachian state":("appalachian state","app state"),"texas a&m":("texas a m","texas am"),
}

def _v230_name(v: Any) -> str:
    return re.sub(r"[^a-z0-9]+"," ",str(v or "").lower()).strip()

def _v230_school_match(team_name: Any, endpoint: str) -> bool:
    t=_v230_name(team_name); ep=_v230_name(endpoint)
    if not t or not ep: return False
    opts=_V230_TEAM_ENDPOINT_ALIASES.get(endpoint,(endpoint,))
    for o in opts:
        q=_v230_name(o)
        if t==q or t.startswith(q+" "): return True
    return False

def _v230_is_rivalry(team: Any, opp: Any) -> bool:
    for a,b in _V230_RIVALRY_PAIRS:
        if (_v230_school_match(team,a) and _v230_school_match(opp,b)) or (_v230_school_match(team,b) and _v230_school_match(opp,a)):
            return True
    return False


# V55_CONSOLIDATED_EXPERT_RULE_KERNEL_20261130 (verbatim shared calculations)
SHARP_BOOKS_FOR_LIMITS = ['pinnacle']

SHARP_BOOKS = SHARP_BOOKS_FOR_LIMITS + ['betus','mybookieag','smarkets','betfair_ex_eu','betfair_ex_uk','betfair_ex_au','lowvig','betonlineag','matchbook','sport888' ]

PATHI_BIGAL_ADDITIONAL_MODEL_FEATURES = ['Role_Price_Shift', 'Current_ImpliedProb_vs_Last10_Avg', 'Current_ImpliedProb_vs_Last10_Median', 'ML_Price_ZScore_vs_TeamHistory', 'Team_ML_ROI_Season', 'Team_Fav_ROI_Season', 'Team_Dog_ROI_Season', 'Team_Fav_ROI_Last10', 'Team_Dog_ROI_Last10', 'H2H_Consecutive_Losses_Prior', 'H2H_Consecutive_Wins_Prior', 'Revenge_Depth', 'H2H_Last_Loss_Margin', 'H2H_Meetings_Since_Last_Win', 'Prev_ATS_Margin', 'Prev2_ATS_Margin', 'Prev3_ATS_Margin', 'ATS_Margin_Max_Last3', 'ATS_Margin_Min_Last3', 'ATS_Margin_Mean_Last3', 'System_Side_Consensus_Count', 'System_Side_Conflict_Count', 'System_Net_Signal', 'System_Consensus_Ratio', 'Line_Move_30m', 'Line_Move_60m', 'Line_Move_120m', 'Line_Move_Last30m', 'Line_Move_Last60m', 'Line_Move_From_Open', 'Line_Move_Velocity_60m', 'Line_Move_Velocity_120m', 'Direction_Changes_Count', 'Max_Line_Seen', 'Min_Line_Seen', 'Current_vs_Best_Line', 'Current_vs_Worst_Line', 'Sharp_Book_Move_30m', 'Sharp_Book_Move_60m', 'Sharp_Move_Before_Market', 'Sharp_Lead_Time_Minutes', 'Sharp_Soft_Divergence', 'Sharp_Consensus_Direction', 'Crossed_Key_3_Last60m', 'Crossed_Key_7_Last60m', 'Crossed_Key_10_Last60m', 'Crossed_Key_14_Last60m', 'Minutes_Since_Key_Cross', 'Key_Cross_Confirmed_By_Sharp_Books', 'Key_Cross_Reversed', 'Key_Cross_Persistence']

BIGAL_RETIRED_FEATURE_TOKENS = (
    "postseason", "playoff", "finals", "champ", "elimination",
    "eliminated", "series", "finalhome", "final_home",
)

BIGAL_RETIRED_FEATURE_EXACT = {
    "bigal_nfl1_hometightener",
    "bigal_nba3_winpct572_tightener",
    "bigal_nba4_notoffsuatsloss_tightener",
}

def _is_retired_bigal_feature_name(name: str) -> bool:
    c = str(name or "").lower().replace("-", "_")
    return c in BIGAL_RETIRED_FEATURE_EXACT or any(tok in c for tok in BIGAL_RETIRED_FEATURE_TOKENS)

PATHI_WEAK_TEAM_MAX_WIN_PCT = 0.55

PATHI_PRIOR_DOG_RATE_MIN = 0.60

def _sys_float64_series(values, index) -> pd.Series:
    """Normalize nullable pandas numerics/booleans to plain float64 + np.nan.

    BigQuery DataFrames frequently use pandas nullable Int64/Float64/boolean
    extension dtypes. Comparisons on those dtypes can produce pd.NA, and a later
    .astype("int8") then raises "cannot convert NA to integer". System rules are
    deterministic 0/1 flags, so missing inputs must remain np.nan until the
    DataReady/rule expression explicitly resolves them.
    """
    if isinstance(values, pd.Series):
        numeric = pd.to_numeric(values, errors="coerce")
        try:
            arr = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
        except TypeError:
            arr = np.asarray(numeric.astype("float64"), dtype=np.float64)
        return pd.Series(arr, index=index, dtype="float64")

    numeric = pd.to_numeric(pd.Series(values, index=index), errors="coerce")
    try:
        arr = numeric.to_numpy(dtype=np.float64, na_value=np.nan)
    except TypeError:
        arr = np.asarray(numeric.astype("float64"), dtype=np.float64)
    return pd.Series(arr, index=index, dtype="float64")

def _sys_normalize_nullable_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with nullable numeric/boolean extension dtypes flattened.

    BigQuery commonly yields pandas Int64/Float64/boolean extension columns.
    Those columns propagate pd.NA through comparisons, which can later make a
    deterministic ``.astype("int8")`` fail.  The Pathi/Big Al state builder
    is numeric/boolean by contract, so extension numerics are normalized to
    plain float64 + np.nan before any rule expressions are evaluated.
    Text/datetime/category columns are left untouched.
    """
    if df is None or df.empty:
        return df.copy() if isinstance(df, pd.DataFrame) else df
    out = df.copy()
    for c in out.columns:
        s = out[c]
        try:
            is_ext = pd.api.types.is_extension_array_dtype(s.dtype)
            is_num = pd.api.types.is_numeric_dtype(s.dtype) or pd.api.types.is_bool_dtype(s.dtype)
        except Exception:
            is_ext = False
            is_num = False
        if is_ext and is_num:
            out[c] = _sys_float64_series(s, out.index)
    return out

def _sys_int_flag(values, index, dtype="int8") -> pd.Series:
    """NA/inf-safe deterministic integer flag/count conversion."""
    x = _sys_float64_series(values, index).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    arr = np.rint(x.to_numpy(dtype=np.float64, na_value=np.nan))
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return pd.Series(arr, index=index).astype(dtype)

def _sys_num_series(df: pd.DataFrame, *names, default=np.nan) -> pd.Series:
    for name in names:
        if name in df.columns:
            return _sys_float64_series(df[name], df.index)
    return pd.Series(default, index=df.index, dtype="float64")

def _sys_bool_series(df: pd.DataFrame, *names, default=np.nan) -> pd.Series:
    for name in names:
        if name in df.columns:
            s = df[name]
            if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
                return _sys_float64_series(s, df.index)
            t = s.astype("string").str.lower().str.strip()
            out = pd.Series(np.nan, index=df.index, dtype="float64")
            out[t.isin(["1", "true", "yes", "y", "t"])] = 1.0
            out[t.isin(["0", "false", "no", "n", "f"])] = 0.0
            return out
    return pd.Series(default, index=df.index, dtype="float64")

def _sys_amer_prob(s):
    """Convert American odds to implied probability for Series or scalar input.

    Several live paths use ``DataFrame.get`` for optional opening-odds columns.
    When neither opening column exists, pandas returns a scalar/None rather than
    a Series.  Preserve Series indexes when present, but safely return a scalar
    float/NaN for scalar inputs so callers can broadcast it to their row index.
    """
    if isinstance(s, pd.Series):
        x = pd.to_numeric(s, errors="coerce")
        xv = x.to_numpy(dtype="float64", na_value=np.nan)
        p = np.full(len(xv), np.nan, dtype="float64")
        pos = xv > 0
        neg = xv < 0
        p[pos] = 100.0 / (xv[pos] + 100.0)
        p[neg] = (-xv[neg]) / ((-xv[neg]) + 100.0)
        return pd.Series(p, index=s.index, dtype="float64")

    # Optional columns can be absent entirely, producing None / np.nan scalars.
    try:
        x = pd.to_numeric(s, errors="coerce")
    except Exception:
        return np.nan
    try:
        if pd.isna(x):
            return np.nan
    except (TypeError, ValueError):
        # Array-like non-Series input: normalize through a temporary Series.
        tmp = pd.Series(s)
        return _sys_amer_prob(tmp)

    x = float(x)
    if x > 0:
        return float(100.0 / (x + 100.0))
    if x < 0:
        return float((-x) / ((-x) + 100.0))
    return np.nan

def _sys_consecutive_prior(g: pd.DataFrame, col: str, grp_cols: list[str]) -> pd.Series:
    """Count consecutive TRUE results immediately before each row, leakage-safe.

    pandas ``GroupBy.indices`` returns *positional* row locations, not index
    labels.  Training slices can retain a sparse/non-RangeIndex, so using
    ``.loc`` with those positions can raise KeyError.  Work positionally in
    NumPy and restore the original index only on the returned Series.
    """
    if g is None or g.empty:
        return pd.Series(index=getattr(g, "index", None), dtype="int16")

    prev = g.groupby(grp_cols, sort=False, dropna=False)[col].shift(1)
    prev_vals = prev.fillna(False).astype(bool).to_numpy(copy=False)
    out_vals = np.zeros(len(g), dtype=np.int16)

    for positions in g.groupby(grp_cols, sort=False, dropna=False).indices.values():
        pos = np.asarray(positions, dtype=np.intp)
        vals = prev_vals[pos]
        run = 0
        for j, v in enumerate(vals):
            run = (run + 1) if bool(v) else 0
            out_vals[pos[j]] = run

    return pd.Series(out_vals, index=g.index, dtype="int16")

def _sys_pick_market_rows(df: pd.DataFrame, market: str) -> pd.DataFrame:
    """One representative row per game/outcome, sharp-book-first and latest."""
    if df is None or df.empty:
        return pd.DataFrame()
    d = df[df["Market"].eq(market)].copy()
    if d.empty:
        return d
    d["__sharp"] = d.get("Bookmaker", "").astype(str).str.lower().isin(set(SHARP_BOOKS)).astype(int)
    if "Snapshot_Timestamp" in d.columns:
        d["Snapshot_Timestamp"] = pd.to_datetime(d["Snapshot_Timestamp"], errors="coerce", utc=True)
        d = d.sort_values(["__sharp", "Snapshot_Timestamp"], ascending=[False, False])
    else:
        d = d.sort_values(["__sharp"], ascending=[False])
    d = d.drop_duplicates(["Game_Key", "Outcome_Norm"], keep="first")
    return d.drop(columns=["__sharp"], errors="ignore")

def build_pathi_bigal_team_game_state(df_in: pd.DataFrame) -> pd.DataFrame:
    """
    Build leakage-safe team/game state from historical or historical+upcoming rows.

    The output is one row per (Sport, Game_Key, Team) and contains:
      * exact consecutive SU/ATS streaks BEFORE the game
      * previous 1/2/3 game results, scores, ATS margins, roles and prices
      * current ML/spread/total roles and opening/current prices
      * opponent mirrors of the prior-state fields
      * H2H meeting state and schedule-density fields
      * deterministic Pathi and Big Al rule flags

    Rows without a completed score can be appended for upcoming games. Their prior
    state remains leakage-safe because all historical calculations use shift(1).
    """
    if df_in is None or df_in.empty:
        return pd.DataFrame(columns=["Sport", "Game_Key", "Team"])

    d = df_in.copy()
    d.columns = [str(c).strip() for c in d.columns]
    # V12.0.2: flatten nullable BigQuery numerics before any rule/state math.
    d = _sys_normalize_nullable_numeric_frame(d)

    required = ["Game_Key", "Market", "Outcome"]
    if any(c not in d.columns for c in required):
        return pd.DataFrame(columns=["Sport", "Game_Key", "Team"])

    d["Sport"] = d.get("Sport", "").astype(str).str.upper().str.strip()
    d["Game_Key"] = d["Game_Key"].astype(str).str.lower().str.strip()
    d["Market"] = d["Market"].astype(str).map(_sys_norm_market)
    d["Outcome_Norm"] = d["Outcome"].astype(str).str.lower().str.strip()
    d["Home_Team_Norm"] = d.get("Home_Team_Norm", d.get("Home_Team", "")).astype(str).str.lower().str.strip()
    d["Away_Team_Norm"] = d.get("Away_Team_Norm", d.get("Away_Team", "")).astype(str).str.lower().str.strip()
    d["Game_Start"] = pd.to_datetime(d.get("Game_Start"), errors="coerce", utc=True)
    if "Snapshot_Timestamp" in d.columns:
        d["Snapshot_Timestamp"] = pd.to_datetime(d["Snapshot_Timestamp"], errors="coerce", utc=True)

    # Normalize outcome aliases to actual team names when the source uses home/away.
    d["Outcome_Team"] = np.where(
        d["Outcome_Norm"].eq("home"), d["Home_Team_Norm"],
        np.where(d["Outcome_Norm"].eq("away"), d["Away_Team_Norm"], d["Outcome_Norm"])
    )

    # ------------------------------------------------------------------
    # Game-level scaffold + optional metadata.
    # ------------------------------------------------------------------
    score_home = _sys_num_series(d, "Score_Home_Score", "Home_Score", "Score_Home")
    score_away = _sys_num_series(d, "Score_Away_Score", "Away_Score", "Score_Away")
    d["__Score_Home"] = score_home
    d["__Score_Away"] = score_away

    meta_candidates = [
        "Week", "Week_Number", "Game_Week", "Season", "Season_Type", "Game_Type",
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
        "Series_Game_Number", "Home_Series_Wins", "Away_Series_Wins",
        "Revenge_Flag",
    ]
    game_cols = ["Sport", "Game_Key", "Game_Start", "Home_Team_Norm", "Away_Team_Norm", "__Score_Home", "__Score_Away"]
    game_cols += [c for c in meta_candidates if c in d.columns and c not in game_cols]
    games = (
        d[game_cols]
        .sort_values("Game_Start")
        .drop_duplicates("Game_Key", keep="last")
        .copy()
    )
    games["Season"] = _sys_num_series(games, "Season", default=np.nan).replace([np.inf, -np.inf], np.nan)
    # Sport-aware season fallback. Calendar-year grouping breaks NBA/NCAAB and
    # January NFL/NCAAF games when an explicit Season field is unavailable.
    _yr = games["Game_Start"].dt.year.astype("float64")
    _mo = games["Game_Start"].dt.month.astype("float64")
    _sp = games["Sport"].astype(str).str.upper()
    _season_fallback = _yr.copy()
    _season_fallback = np.where(_sp.isin(["NBA", "NCAAB", "NHL"]) & _mo.le(6), _yr - 1, _season_fallback)
    _season_fallback = np.where(_sp.isin(["NFL", "NCAAF"]) & _mo.le(3), _yr - 1, _season_fallback)
    _season_safe = games["Season"].fillna(pd.Series(_season_fallback, index=games.index)).replace([np.inf, -np.inf], np.nan)
    games["Season"] = _sys_float64_series(_season_safe.round(), games.index)
    games["Week_Number"] = _sys_num_series(games, "Week_Number", "Week", "Game_Week")

    # Combine all stage descriptors.  Explicit Boolean fields always win; text is
    # only a fallback.  The BigQuery season calendar should populate the exact
    # flags because boundary months (NBA/NCAAB April, WNBA September, etc.) overlap.
    _stage_parts = []
    for _c in ("Season_Type", "Game_Type", "Season_Stage", "Tournament_Type", "Round_Name"):
        if _c in games.columns:
            _stage_parts.append(games[_c].astype("string").fillna(""))
    if _stage_parts:
        stage_text = pd.concat(_stage_parts, axis=1).agg(" ".join, axis=1).str.lower()
    else:
        stage_text = pd.Series("", index=games.index, dtype="string")

    games["Is_Preseason"] = _sys_bool_series(games, "Is_Preseason")
    games["Is_Postseason"] = _sys_bool_series(games, "Is_Postseason", "Is_Playoffs")
    games["Is_Regular_Season"] = _sys_bool_series(games, "Is_Regular_Season")
    games["Is_Finals"] = _sys_bool_series(games, "Is_Finals")
    games["Is_Cup"] = _sys_bool_series(games, "Is_Cup")
    games["Is_PlayIn"] = _sys_bool_series(games, "Is_PlayIn")
    games["Is_Bowl"] = _sys_bool_series(games, "Is_Bowl")
    games["Is_Conference_Tournament"] = _sys_bool_series(games, "Is_Conference_Tournament")
    games["Is_Neutral_Site"] = _sys_bool_series(games, "Is_Neutral_Site")

    games.loc[games["Is_Preseason"].isna(), "Is_Preseason"] = stage_text.str.contains("preseason|exhibition", regex=True, na=False).astype(float)
    games.loc[games["Is_Cup"].isna(), "Is_Cup"] = stage_text.str.contains(r"\bcup\b", regex=True, na=False).astype(float)
    games.loc[games["Is_PlayIn"].isna(), "Is_PlayIn"] = stage_text.str.contains("play[- ]?in", regex=True, na=False).astype(float)
    games.loc[games["Is_Bowl"].isna(), "Is_Bowl"] = stage_text.str.contains(r"\bbowl\b|\bcfp\b", regex=True, na=False).astype(float)
    games.loc[games["Is_Conference_Tournament"].isna(), "Is_Conference_Tournament"] = stage_text.str.contains("conference tournament", regex=False, na=False).astype(float)
    games.loc[games["Is_Finals"].isna(), "Is_Finals"] = stage_text.str.contains(r"\bfinals\b|championship series", regex=True, na=False).astype(float)

    _post_from_text = (
        stage_text.str.contains("playoff|postseason|play[- ]?in|conference tournament", regex=True, na=False)
        | games["Is_Bowl"].fillna(0).eq(1)
    )
    games.loc[games["Is_Postseason"].isna(), "Is_Postseason"] = _post_from_text.astype(float)
    games.loc[games["Is_Regular_Season"].isna(), "Is_Regular_Season"] = (
        (games["Is_Preseason"].fillna(0) == 0) &
        (games["Is_Postseason"].fillna(0) == 0)
    ).astype(float)

    # Conference/division/subdivision can be supplied explicitly or inferred from
    # the team-season reference table exposed through the Big Al context view.
    games["Is_Conference_Game"] = _sys_bool_series(games, "Is_Conference_Game")
    if "Home_Conference" in games.columns and "Away_Conference" in games.columns:
        hc = games["Home_Conference"].astype("string").fillna("").str.lower().str.strip()
        ac = games["Away_Conference"].astype("string").fillna("").str.lower().str.strip()
        inf = hc.ne("") & ac.ne("") & hc.ne("nan") & ac.ne("nan")
        games.loc[games["Is_Conference_Game"].isna() & inf, "Is_Conference_Game"] = hc.eq(ac).astype(float)

    games["Is_Division_Game"] = _sys_bool_series(games, "Is_Division_Game")
    if "Home_Division" in games.columns and "Away_Division" in games.columns:
        hd = games["Home_Division"].astype("string").fillna("").str.lower().str.strip()
        ad = games["Away_Division"].astype("string").fillna("").str.lower().str.strip()
        infd = hd.ne("") & ad.ne("") & hd.ne("nan") & ad.ne("nan")
        games.loc[games["Is_Division_Game"].isna() & infd, "Is_Division_Game"] = hd.eq(ad).astype(float)

    if "Home_Subdivision" in games.columns and "Away_Subdivision" in games.columns:
        hs = games["Home_Subdivision"].astype("string").fillna("").str.lower().str.strip()
        ass = games["Away_Subdivision"].astype("string").fillna("").str.lower().str.strip()
        _sub_known = hs.ne("") & ass.ne("") & hs.ne("nan") & ass.ne("nan") & hs.ne("<na>") & ass.ne("<na>")
        games["Same_Subdivision"] = np.where(
            _sub_known,
            hs.eq(ass).astype(float),
            np.nan,
        )
    else:
        games["Same_Subdivision"] = np.nan
        _sub_known = pd.Series(False, index=games.index)

    if "Home_League_Group" in games.columns and "Away_League_Group" in games.columns:
        hlg = games["Home_League_Group"].astype("string").fillna("").str.lower().str.strip()
        alg = games["Away_League_Group"].astype("string").fillna("").str.lower().str.strip()
        _lg_known = hlg.ne("") & alg.ne("") & hlg.ne("nan") & alg.ne("nan") & hlg.ne("<na>") & alg.ne("<na>")
        games["Same_League_Group"] = np.where(
            _lg_known,
            hlg.eq(alg).astype(float),
            np.nan,
        )
    else:
        games["Same_League_Group"] = np.nan
        _lg_known = pd.Series(False, index=games.index)

    # Explicit readiness lets the learned model distinguish "different" from
    # "alignment unavailable" without treating missing metadata as a negative.
    games["Conference_Context_Known"] = pd.to_numeric(
        games.get("Is_Conference_Game"), errors="coerce"
    ).notna().astype("int8")
    games["Division_Context_Known"] = pd.to_numeric(
        games.get("Is_Division_Game"), errors="coerce"
    ).notna().astype("int8")
    games["Subdivision_Context_Known"] = pd.Series(_sub_known, index=games.index).astype("int8")
    games["League_Group_Context_Known"] = pd.Series(_lg_known, index=games.index).astype("int8")

    games["Actual_Game_Total"] = games["__Score_Home"] + games["__Score_Away"]
    games["Pair_Key"] = games.apply(
        lambda r: "|".join(sorted([str(r.get("Home_Team_Norm", "")), str(r.get("Away_Team_Norm", ""))])), axis=1
    )
    games = games.sort_values(["Sport", "Season", "Pair_Key", "Game_Start", "Game_Key"])
    # V12.0.4: pandas GroupBy drops NA keys by default.  Rows whose Season
    # cannot be inferred (for example a malformed/upcoming row with no usable
    # Game_Start) therefore receive NaN from cumcount(), and a direct int16
    # cast raises IntCastingNaNError.  Keep the unknown-season group in the
    # operation and still pass the count through the shared NA/inf-safe caster.
    games["Season_H2H_Meeting_Number"] = _sys_int_flag(
        games.groupby(["Sport", "Season", "Pair_Key"], sort=False, dropna=False).cumcount() + 1,
        games.index,
        "int16",
    )
    first_total = games.groupby(
        ["Sport", "Season", "Pair_Key"], sort=False, dropna=False
    )["Actual_Game_Total"].transform("first")
    games["First_Meeting_Actual_Total_Prior"] = np.where(
        games["Season_H2H_Meeting_Number"] >= 2, first_total, np.nan
    )

    # ------------------------------------------------------------------
    # Long team/game scaffold.
    # ------------------------------------------------------------------
    common_cols = [c for c in games.columns if c not in ["Home_Team_Norm", "Away_Team_Norm"]]
    home = games[common_cols + ["Home_Team_Norm", "Away_Team_Norm"]].copy()
    home["Team"] = home["Home_Team_Norm"]
    home["Opponent"] = home["Away_Team_Norm"]
    home["Is_Home"] = 1
    home["Points_For"] = home["__Score_Home"]
    home["Points_Against"] = home["__Score_Away"]

    away = games[common_cols + ["Home_Team_Norm", "Away_Team_Norm"]].copy()
    away["Team"] = away["Away_Team_Norm"]
    away["Opponent"] = away["Home_Team_Norm"]
    away["Is_Home"] = 0
    away["Points_For"] = away["__Score_Away"]
    away["Points_Against"] = away["__Score_Home"]

    tg = pd.concat([home, away], ignore_index=True)
    tg = _sys_normalize_nullable_numeric_frame(tg)
    tg["SU_Margin"] = tg["Points_For"] - tg["Points_Against"]
    tg["SU_Win"] = np.where(tg["SU_Margin"].notna(), (tg["SU_Margin"] > 0).astype(float), np.nan)
    tg["SU_Loss"] = np.where(tg["SU_Margin"].notna(), (tg["SU_Margin"] < 0).astype(float), np.nan)

    # Team-specific optional metadata from home/away fields.
    tg["Team_Is_Defending_Champion"] = np.where(
        tg["Is_Home"].eq(1),
        _sys_bool_series(tg, "Home_Is_Defending_Champion"),
        _sys_bool_series(tg, "Away_Is_Defending_Champion"),
    )
    tg["Opponent_Is_Defending_Champion"] = np.where(
        tg["Is_Home"].eq(1),
        _sys_bool_series(tg, "Away_Is_Defending_Champion"),
        _sys_bool_series(tg, "Home_Is_Defending_Champion"),
    )
    tg["Team_Prior_Season_Playoff"] = np.where(
        tg["Is_Home"].eq(1),
        _sys_bool_series(tg, "Home_Prior_Season_Playoff"),
        _sys_bool_series(tg, "Away_Prior_Season_Playoff"),
    )
    tg["Opponent_Prior_Season_Playoff"] = np.where(
        tg["Is_Home"].eq(1),
        _sys_bool_series(tg, "Away_Prior_Season_Playoff"),
        _sys_bool_series(tg, "Home_Prior_Season_Playoff"),
    )
    tg["Is_Final_Home_Game"] = _sys_bool_series(tg, "Is_Final_Home_Game")
    if "Home_Is_Final_Home_Game" in tg.columns:
        tg.loc[tg["Is_Home"].eq(1), "Is_Final_Home_Game"] = _sys_bool_series(tg, "Home_Is_Final_Home_Game")
    tg["Team_Eliminated_With_Loss"] = np.where(
        tg["Is_Home"].eq(1),
        _sys_bool_series(tg, "Home_Eliminated_With_Loss", "Home_Would_Be_Eliminated_With_Loss"),
        _sys_bool_series(tg, "Away_Eliminated_With_Loss", "Away_Would_Be_Eliminated_With_Loss"),
    )
    tg["Opponent_Eliminated_With_Loss"] = np.where(
        tg["Is_Home"].eq(1),
        _sys_bool_series(tg, "Away_Eliminated_With_Loss", "Away_Would_Be_Eliminated_With_Loss"),
        _sys_bool_series(tg, "Home_Eliminated_With_Loss", "Home_Would_Be_Eliminated_With_Loss"),
    )
    tg["Team_Series_Wins"] = np.where(
        tg["Is_Home"].eq(1), _sys_num_series(tg, "Home_Series_Wins"), _sys_num_series(tg, "Away_Series_Wins")
    )
    tg["Opp_Series_Wins"] = np.where(
        tg["Is_Home"].eq(1), _sys_num_series(tg, "Away_Series_Wins"), _sys_num_series(tg, "Home_Series_Wins")
    )

    # ------------------------------------------------------------------
    # Big Al conference/week context.
    #
    # Public Big Al material repeatedly treats week/game number, home/road,
    # conference/non-conference and division relationships as meaningful
    # situational dimensions.  These are generic, leakage-safe model features;
    # they do NOT claim to reproduce proprietary Big Al formulas.
    # ------------------------------------------------------------------
    _wk = pd.to_numeric(tg.get("Week_Number"), errors="coerce")
    _conf = pd.to_numeric(tg.get("Is_Conference_Game"), errors="coerce")
    _div = pd.to_numeric(tg.get("Is_Division_Game"), errors="coerce")
    _same_sub = pd.to_numeric(tg.get("Same_Subdivision"), errors="coerce")
    _same_lg = pd.to_numeric(tg.get("Same_League_Group"), errors="coerce")
    _home_ctx = pd.to_numeric(tg.get("Is_Home"), errors="coerce")
    _neutral_ctx = pd.to_numeric(tg.get("Is_Neutral_Site"), errors="coerce")

    _week_known = _wk.notna()
    _conf_known = _conf.notna()
    _div_known = _div.notna()
    _sub_known_tg = _same_sub.notna()
    _lg_known_tg = _same_lg.notna()

    tg["BigAl_Context_Week_Number"] = _wk.astype("float32")
    tg["BigAl_Context_Week_Known"] = _week_known.astype("int8")
    tg["BigAl_Context_Week_1"] = (_week_known & _wk.eq(1)).astype("int8")
    tg["BigAl_Context_Week_2"] = (_week_known & _wk.eq(2)).astype("int8")
    tg["BigAl_Context_Week_3_4"] = (_week_known & _wk.between(3, 4)).astype("int8")
    tg["BigAl_Context_Week_5_8"] = (_week_known & _wk.between(5, 8)).astype("int8")
    tg["BigAl_Context_Week_9_Plus"] = (_week_known & _wk.ge(9)).astype("int8")

    tg["BigAl_Context_Conference_Known"] = _conf_known.astype("int8")
    tg["BigAl_Context_Is_Conference_Game"] = (_conf_known & _conf.eq(1)).astype("int8")
    tg["BigAl_Context_Is_NonConference_Game"] = (_conf_known & _conf.eq(0)).astype("int8")
    tg["BigAl_Context_Division_Known"] = _div_known.astype("int8")
    tg["BigAl_Context_Is_Division_Game"] = (_div_known & _div.eq(1)).astype("int8")
    tg["BigAl_Context_Same_Conference_Different_Division"] = (
        _conf_known & _conf.eq(1) & _div_known & _div.eq(0)
    ).astype("int8")

    tg["BigAl_Context_Subdivision_Known"] = _sub_known_tg.astype("int8")
    tg["BigAl_Context_Same_Subdivision"] = (_sub_known_tg & _same_sub.eq(1)).astype("int8")
    tg["BigAl_Context_Cross_Subdivision"] = (_sub_known_tg & _same_sub.eq(0)).astype("int8")

    tg["BigAl_Context_League_Group_Known"] = _lg_known_tg.astype("int8")
    tg["BigAl_Context_Same_League_Group"] = (_lg_known_tg & _same_lg.eq(1)).astype("int8")
    tg["BigAl_Context_Cross_League_Group"] = (_lg_known_tg & _same_lg.eq(0)).astype("int8")

    tg["BigAl_Context_Is_Neutral_Site"] = (
        _neutral_ctx.notna() & _neutral_ctx.eq(1)
    ).astype("int8")
    tg["BigAl_Context_Is_Home"] = (_home_ctx.eq(1)).astype("int8")
    tg["BigAl_Context_Is_Away"] = (_home_ctx.eq(0)).astype("int8")

    # Relationship x location interactions.
    tg["BigAl_Context_Conference_Home"] = (
        _conf_known & _conf.eq(1) & _home_ctx.eq(1)
    ).astype("int8")
    tg["BigAl_Context_Conference_Away"] = (
        _conf_known & _conf.eq(1) & _home_ctx.eq(0)
    ).astype("int8")
    tg["BigAl_Context_NonConference_Home"] = (
        _conf_known & _conf.eq(0) & _home_ctx.eq(1)
    ).astype("int8")
    tg["BigAl_Context_NonConference_Away"] = (
        _conf_known & _conf.eq(0) & _home_ctx.eq(0)
    ).astype("int8")
    tg["BigAl_Context_Division_Home"] = (
        _div_known & _div.eq(1) & _home_ctx.eq(1)
    ).astype("int8")
    tg["BigAl_Context_Division_Away"] = (
        _div_known & _div.eq(1) & _home_ctx.eq(0)
    ).astype("int8")

    # Week x relationship/location interactions.  Week 1/2 are explicit because
    # Big Al's public football systems frequently isolate those schedule spots.
    _w1 = _week_known & _wk.eq(1)
    _w2 = _week_known & _wk.eq(2)
    _early = _week_known & _wk.between(1, 4)

    tg["BigAl_Context_Week1_Home"] = (_w1 & _home_ctx.eq(1)).astype("int8")
    tg["BigAl_Context_Week2_Home"] = (_w2 & _home_ctx.eq(1)).astype("int8")
    tg["BigAl_Context_Week1_Conference"] = (_w1 & _conf_known & _conf.eq(1)).astype("int8")
    tg["BigAl_Context_Week2_Conference"] = (_w2 & _conf_known & _conf.eq(1)).astype("int8")
    tg["BigAl_Context_Week1_NonConference"] = (_w1 & _conf_known & _conf.eq(0)).astype("int8")
    tg["BigAl_Context_Week2_NonConference"] = (_w2 & _conf_known & _conf.eq(0)).astype("int8")
    tg["BigAl_Context_Week2_NonConference_Home"] = (
        _w2 & _conf_known & _conf.eq(0) & _home_ctx.eq(1)
    ).astype("int8")
    tg["BigAl_Context_Early_Conference"] = (_early & _conf_known & _conf.eq(1)).astype("int8")
    tg["BigAl_Context_Early_NonConference"] = (_early & _conf_known & _conf.eq(0)).astype("int8")

    # ------------------------------------------------------------------
    # Attach current/opening market roles.
    # ------------------------------------------------------------------
    h2h = _sys_pick_market_rows(d, "h2h")
    if not h2h.empty:
        h2h["Team"] = h2h["Outcome_Team"]
        h2h["ML_Odds"] = _sys_num_series(h2h, "Odds_Price")
        h2h["Opening_ML_Odds"] = _sys_num_series(h2h, "First_Odds", "First_Odds_Price", "Open_Odds", "Old_Odds")
        h2h["ML_Imp_Prob"] = _sys_amer_prob(h2h["ML_Odds"])
        h2h["Opening_ML_Imp_Prob"] = _sys_amer_prob(h2h["Opening_ML_Odds"])
        denom = h2h.groupby("Game_Key")["ML_Imp_Prob"].transform("sum")
        denom0 = h2h.groupby("Game_Key")["Opening_ML_Imp_Prob"].transform("sum")
        h2h["ML_Fair_Prob"] = h2h["ML_Imp_Prob"] / denom.replace(0, np.nan)
        h2h["Opening_ML_Fair_Prob"] = h2h["Opening_ML_Imp_Prob"] / denom0.replace(0, np.nan)
        h2h["Is_ML_Dog"] = np.where(
            h2h["ML_Fair_Prob"].notna(),
            (h2h["ML_Fair_Prob"] < 0.5).astype(float),
            np.where(h2h["ML_Odds"].notna(), (h2h["ML_Odds"] > 0).astype(float), np.nan),
        )
        h2h["Is_ML_Favorite"] = np.where(
            h2h["ML_Fair_Prob"].notna(),
            (h2h["ML_Fair_Prob"] > 0.5).astype(float),
            np.where(h2h["ML_Odds"].notna(), (h2h["ML_Odds"] < 0).astype(float), np.nan),
        )
        h2h["Opening_Is_ML_Dog"] = np.where(
            h2h["Opening_ML_Fair_Prob"].notna(),
            (h2h["Opening_ML_Fair_Prob"] < 0.5).astype(float),
            np.where(h2h["Opening_ML_Odds"].notna(), (h2h["Opening_ML_Odds"] > 0).astype(float), np.nan),
        )
        h2h_cols = [
            "Game_Key", "Team", "ML_Odds", "Opening_ML_Odds", "ML_Fair_Prob",
            "Opening_ML_Fair_Prob", "Is_ML_Dog", "Is_ML_Favorite", "Opening_Is_ML_Dog"
        ]
        tg = tg.merge(h2h[h2h_cols], on=["Game_Key", "Team"], how="left", validate="1:1")
    else:
        for c in ["ML_Odds", "Opening_ML_Odds", "ML_Fair_Prob", "Opening_ML_Fair_Prob", "Is_ML_Dog", "Is_ML_Favorite", "Opening_Is_ML_Dog"]:
            tg[c] = np.nan

    spr = _sys_pick_market_rows(d, "spreads")
    if not spr.empty:
        spr["Team"] = spr["Outcome_Team"]
        spr["Spread_Value"] = _sys_num_series(spr, "Value")
        spr["Opening_Spread"] = _sys_num_series(spr, "First_Line_Value", "Opening_Line", "Open_Value")
        spr["Spread_Odds"] = _sys_num_series(spr, "Odds_Price")
        spr["ATS_Hit_Raw"] = _sys_num_series(spr, "SHARP_HIT_BOOL")
        spr["ATS_Cover_Margin"] = _sys_num_series(spr, "ATS_Cover_Margin")
        spr_cols = ["Game_Key", "Team", "Spread_Value", "Opening_Spread", "Spread_Odds", "ATS_Hit_Raw", "ATS_Cover_Margin"]
        tg = tg.merge(spr[spr_cols], on=["Game_Key", "Team"], how="left", validate="1:1")
    else:
        for c in ["Spread_Value", "Opening_Spread", "Spread_Odds", "ATS_Hit_Raw", "ATS_Cover_Margin"]:
            tg[c] = np.nan


    # Big Al relationship x current spread role.  PickDawgz/BigAl public titles
    # repeatedly segment plays by conference/division and favorite/underdog role.
    # Keep the ingredients explicit and let the model learn weights.
    _ctx_spread = pd.to_numeric(tg.get("Spread_Value"), errors="coerce")
    _ctx_dog = _ctx_spread.gt(0)
    _ctx_fav = _ctx_spread.lt(0)
    _ctx_pick = _ctx_spread.eq(0)
    _ctx_conf = pd.to_numeric(tg.get("Is_Conference_Game"), errors="coerce")
    _ctx_div = pd.to_numeric(tg.get("Is_Division_Game"), errors="coerce")
    _ctx_home = pd.to_numeric(tg.get("Is_Home"), errors="coerce")

    tg["BigAl_Context_Conference_Dog"] = (
        _ctx_conf.eq(1) & _ctx_dog
    ).astype("int8")
    tg["BigAl_Context_Conference_Favorite"] = (
        _ctx_conf.eq(1) & _ctx_fav
    ).astype("int8")
    tg["BigAl_Context_Conference_Pickem"] = (
        _ctx_conf.eq(1) & _ctx_pick
    ).astype("int8")
    tg["BigAl_Context_Conference_Home_Dog"] = (
        _ctx_conf.eq(1) & _ctx_home.eq(1) & _ctx_dog
    ).astype("int8")
    tg["BigAl_Context_Conference_Home_Favorite"] = (
        _ctx_conf.eq(1) & _ctx_home.eq(1) & _ctx_fav
    ).astype("int8")

    tg["BigAl_Context_Division_Dog"] = (
        _ctx_div.eq(1) & _ctx_dog
    ).astype("int8")
    tg["BigAl_Context_Division_Favorite"] = (
        _ctx_div.eq(1) & _ctx_fav
    ).astype("int8")
    tg["BigAl_Context_Division_Home_Dog"] = (
        _ctx_div.eq(1) & _ctx_home.eq(1) & _ctx_dog
    ).astype("int8")
    tg["BigAl_Context_Division_Home_Favorite"] = (
        _ctx_div.eq(1) & _ctx_home.eq(1) & _ctx_fav
    ).astype("int8")

    tg["BigAl_Context_NonConference_Dog"] = (
        _ctx_conf.eq(0) & _ctx_dog
    ).astype("int8")
    tg["BigAl_Context_NonConference_Favorite"] = (
        _ctx_conf.eq(0) & _ctx_fav
    ).astype("int8")

    # If ATS cover margin was not stored, calculate team score margin + spread.
    calc_ats_margin = tg["SU_Margin"] + tg["Spread_Value"]
    tg["ATS_Cover_Margin"] = pd.to_numeric(tg["ATS_Cover_Margin"], errors="coerce").where(lambda s: s.notna(), calc_ats_margin)
    tg["ATS_Win"] = np.where(
        tg["ATS_Hit_Raw"].notna(),
        (tg["ATS_Hit_Raw"] > 0.5).astype(float),
        np.where(tg["ATS_Cover_Margin"].notna(), (tg["ATS_Cover_Margin"] > 0).astype(float), np.nan),
    )
    tg["ATS_Loss"] = np.where(
        tg["ATS_Cover_Margin"].notna(), (tg["ATS_Cover_Margin"] < 0).astype(float),
        np.where(tg["ATS_Win"].notna(), (tg["ATS_Win"] < 0.5).astype(float), np.nan),
    )

    tot = _sys_pick_market_rows(d, "totals")
    if not tot.empty:
        over = tot[tot["Outcome_Norm"].eq("over")].copy()
        if over.empty:
            over = tot.sort_values("Game_Key").drop_duplicates("Game_Key", keep="first")
        over["Current_Total"] = _sys_num_series(over, "Value")
        over["Opening_Total"] = _sys_num_series(over, "First_Line_Value", "Opening_Line", "Open_Value")
        tot_map = over[["Game_Key", "Current_Total", "Opening_Total"]].drop_duplicates("Game_Key")
        tg = tg.merge(tot_map, on="Game_Key", how="left", validate="many_to_one")
    else:
        tg["Current_Total"] = np.nan
        tg["Opening_Total"] = np.nan

    # Carry current revenge flag if it exists at team/outcome grain.
    if "Revenge_Flag" in d.columns:
        side = d[d["Market"].isin(["h2h", "spreads"])].copy()
        side["Team"] = side["Outcome_Team"]
        side["Revenge_Flag_Current"] = _sys_num_series(side, "Revenge_Flag")
        side = side.sort_values("Snapshot_Timestamp" if "Snapshot_Timestamp" in side.columns else "Game_Start").drop_duplicates(["Game_Key", "Team"], keep="last")
        tg = tg.merge(side[["Game_Key", "Team", "Revenge_Flag_Current"]], on=["Game_Key", "Team"], how="left", validate="1:1")
    else:
        tg["Revenge_Flag_Current"] = np.nan

    # ------------------------------------------------------------------
    # Prior-only chronological state.
    # ------------------------------------------------------------------
    tg = tg.sort_values(["Sport", "Season", "Team", "Game_Start", "Game_Key"]).reset_index(drop=True)
    grp = ["Sport", "Season", "Team"]
    tg["Team_Game_Number"] = _sys_int_flag(
        tg.groupby(grp, sort=False, dropna=False).cumcount() + 1, tg.index, "int16"
    )

    # Team game number is more robust than calendar week when byes exist.  The
    # public Big Al NCAA Week-2 example is explicitly a team's second game.
    _tgn = pd.to_numeric(tg.get("Team_Game_Number"), errors="coerce")
    _wk_ctx = pd.to_numeric(tg.get("Week_Number"), errors="coerce")
    _conf_ctx = pd.to_numeric(tg.get("Is_Conference_Game"), errors="coerce")
    _home_ctx2 = pd.to_numeric(tg.get("Is_Home"), errors="coerce")

    tg["BigAl_Context_Team_Game_Number"] = _tgn.astype("float32")
    tg["BigAl_Context_Team_Game_1"] = _tgn.eq(1).astype("int8")
    tg["BigAl_Context_Team_Game_2"] = _tgn.eq(2).astype("int8")
    tg["BigAl_Context_Team_Game_3_4"] = _tgn.between(3, 4).astype("int8")
    tg["BigAl_Context_Team_Game_5_Plus"] = _tgn.ge(5).astype("int8")

    _week_game_gap = _wk_ctx - _tgn
    tg["BigAl_Context_Week_Game_Gap"] = _week_game_gap.astype("float32")
    tg["BigAl_Context_Had_Bye_Proxy"] = (
        _week_game_gap.notna() & _week_game_gap.ge(1)
    ).astype("int8")

    tg["BigAl_Context_Game2_NonConference_Home"] = (
        _tgn.eq(2) & _conf_ctx.eq(0) & _home_ctx2.eq(1)
    ).astype("int8")
    tg["BigAl_Context_Game2_Conference_Home"] = (
        _tgn.eq(2) & _conf_ctx.eq(1) & _home_ctx2.eq(1)
    ).astype("int8")

    prior_n = tg.groupby(grp, sort=False, dropna=False).cumcount().astype(float)
    prior_wins = tg["SU_Win"].fillna(0).groupby([tg[c] for c in grp], sort=False, dropna=False).cumsum() - tg["SU_Win"].fillna(0)
    tg["WinPct_Prior_System"] = prior_wins / prior_n.replace(0, np.nan)

    # Big Al ALL Access research (DB-only proxy):
    # In the 6/23/25 Arizona/Chicago ALL Access discussion, Big Al emphasized
    # recent form improving materially versus full-season form.  The public
    # discussion used pitcher metrics that are not in this database, so we do
    # NOT recreate those metrics.  Instead, expose the same *concept* at the
    # team level using strictly prior SU results already stored in our scores.
    # This is an ENHANCER/proxy, never labeled as an exact Big Al system.
    _su_numeric = pd.to_numeric(tg["SU_Win"], errors="coerce")
    _recent5_su = (
        _su_numeric.groupby([tg[c] for c in grp], sort=False, dropna=False)
        .transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())
    )
    _is_mlb_state = tg["Sport"].astype(str).str.upper().eq("MLB")
    _season_prior = pd.to_numeric(tg["WinPct_Prior_System"], errors="coerce")
    _recent_delta = _recent5_su - _season_prior

    tg["BigAl_MLB_Recent5_SU_WinPct_Prior"] = _recent5_su.where(_is_mlb_state).astype("float32")
    tg["BigAl_MLB_Recent_vs_Season_WinPct_Delta"] = _recent_delta.where(_is_mlb_state).astype("float32")

    tg["Days_Since_Last_Game_System"] = (
        tg.groupby(grp, sort=False, dropna=False)["Game_Start"].diff().dt.total_seconds().div(86400.0)
    )

    # Canonical leakage-safe schedule-density state at physical team-game grain.
    # This belongs here (rather than market/book grain) so every team row has a
    # true opponent-comparable schedule state. Counts include PRIOR games only.
    for _sched_days in (2, 4, 7):
        _sched_col = f"Games_Last_{_sched_days}_Days_System"
        _sched_counts = np.zeros(len(tg), dtype=np.int16)
        for _, _idx_arr in tg.groupby(grp, sort=False, dropna=False).indices.items():
            _idx_arr = np.asarray(_idx_arr, dtype=np.int64)
            _times = pd.to_datetime(tg.loc[_idx_arr, "Game_Start"], errors="coerce", utc=True)
            _t_ns = _times.astype("int64").to_numpy()
            _valid = _times.notna().to_numpy()
            if not _valid.any():
                continue
            # Group is already chronological. Invalid timestamps remain zero.
            _cut = _t_ns - np.int64(_sched_days) * np.int64(86400 * 1_000_000_000)
            _left = np.searchsorted(_t_ns, _cut, side="left")
            _pos = np.arange(len(_idx_arr), dtype=np.int64)
            _cnt = (_pos - _left).astype(np.int16)
            _cnt[~_valid] = 0
            _sched_counts[_idx_arr] = _cnt
        tg[_sched_col] = _sched_counts.astype("int16")

    tg["Is_B2B_System"] = (
        pd.to_numeric(tg["Days_Since_Last_Game_System"], errors="coerce").le(1.0)
        & pd.to_numeric(tg["Days_Since_Last_Game_System"], errors="coerce").notna()
    ).astype("int8")
    tg["Is_3in4_System"] = (
        pd.to_numeric(tg["Games_Last_4_Days_System"], errors="coerce").ge(2)
    ).astype("int8")

    # Canonical RECENT bye/extra-rest state.  The older BigAl_Context_Had_Bye_Proxy
    # is cumulative after a missed scheduled week (Week_Number - Team_Game_Number)
    # and therefore is useful as broad historical context but is not a valid
    # "coming off a bye" vote.  This field is one-game-local and prior-only.
    _week_gap_now = (
        pd.to_numeric(tg.get("Week_Number"), errors="coerce")
        - pd.to_numeric(tg.get("Team_Game_Number"), errors="coerce")
    )
    _week_gap_prev = _week_gap_now.groupby([tg[c] for c in grp], sort=False, dropna=False).shift(1)
    _days_rest_sched = pd.to_numeric(tg["Days_Since_Last_Game_System"], errors="coerce")
    _football_sched = tg["Sport"].astype(str).str.upper().isin(["NFL", "NCAAF", "CFL"])
    tg["Had_Bye_Last_Game_System"] = (
        _football_sched
        & (
            (_week_gap_now.notna() & _week_gap_prev.notna() & _week_gap_now.gt(_week_gap_prev))
            | _days_rest_sched.ge(10.0)
        )
    ).astype("int8")

    # Exact consecutive streaks, not rolling counts.
    tg["SU_Win_Streak_Prior"] = _sys_consecutive_prior(tg, "SU_Win", grp)
    tg["SU_Loss_Streak_Prior"] = _sys_consecutive_prior(tg, "SU_Loss", grp)
    tg["ATS_Win_Streak_Prior"] = _sys_consecutive_prior(tg, "ATS_Win", grp)
    tg["ATS_Loss_Streak_Prior"] = _sys_consecutive_prior(tg, "ATS_Loss", grp)

    # Big Al CBB streak-fade needs the winning streak that existed ENTERING
    # the team's previous game.  This remains strictly prior-only.
    tg["SU_Win_Streak_Entering_Previous_Game"] = (
        tg.groupby(grp, sort=False, dropna=False)["SU_Win_Streak_Prior"].shift(1)
    )

    # Pathi football role/trend state. These are prior-only and leakage-safe.
    _sv = pd.to_numeric(tg.get("Spread_Value"), errors="coerce")
    tg["__fb_spread_dog"] = np.where(_sv.notna(), (_sv > 0).astype(float), np.nan)
    tg["__fb_spread_fav"] = np.where(_sv.notna(), (_sv < 0).astype(float), np.nan)

    def _prior_cond_rate(mask: pd.Series, window: int | None = None) -> pd.Series:
        tmp = pd.to_numeric(tg["ATS_Win"], errors="coerce").where(mask)
        if window is None:
            return tmp.groupby([tg[c] for c in grp], sort=False, dropna=False).transform(
                lambda s: s.shift(1).expanding(min_periods=1).mean()
            )
        return tmp.groupby([tg[c] for c in grp], sort=False, dropna=False).transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        )

    _dog = pd.Series(tg["__fb_spread_dog"], index=tg.index).eq(1)
    _fav = pd.Series(tg["__fb_spread_fav"], index=tg.index).eq(1)
    _home = pd.to_numeric(tg["Is_Home"], errors="coerce").eq(1)
    _road = pd.to_numeric(tg["Is_Home"], errors="coerce").eq(0)

    tg["Pathi_FB_Team_ATS_As_Dog"] = _prior_cond_rate(_dog)
    tg["Pathi_FB_Team_ATS_As_Favorite"] = _prior_cond_rate(_fav)
    tg["Pathi_FB_Team_ATS_Home_Dog"] = _prior_cond_rate(_dog & _home)
    tg["Pathi_FB_Team_ATS_Road_Dog"] = _prior_cond_rate(_dog & _road)
    tg["Pathi_FB_Team_ATS_Home_Favorite"] = _prior_cond_rate(_fav & _home)
    tg["Pathi_FB_Team_ATS_Road_Favorite"] = _prior_cond_rate(_fav & _road)

    _dog5, _fav5 = _prior_cond_rate(_dog, 5), _prior_cond_rate(_fav, 5)
    _dog10, _fav10 = _prior_cond_rate(_dog, 10), _prior_cond_rate(_fav, 10)
    tg["Pathi_FB_Team_Role_ATS_Last5"] = np.where(_dog, _dog5, np.where(_fav, _fav5, np.nan))
    tg["Pathi_FB_Team_Role_ATS_Last10"] = np.where(_dog, _dog10, np.where(_fav, _fav10, np.nan))
    tg["Pathi_FB_Team_Role_ATS_Season"] = np.where(
        _dog, tg["Pathi_FB_Team_ATS_As_Dog"],
        np.where(_fav, tg["Pathi_FB_Team_ATS_As_Favorite"], np.nan)
    )
    tg["Pathi_FB_RoleTrend_DataReady"] = (
        tg["Sport"].astype(str).str.upper().isin(["NFL", "NCAAF"]) &
        _sv.notna() & pd.to_numeric(tg["Pathi_FB_Team_Role_ATS_Season"], errors="coerce").notna()
    ).astype("int8")

    # Previous-game fields.
    prev_base = [
        "Opponent", "SU_Win", "SU_Loss", "SU_Margin", "Points_For", "Points_Against",
        "ATS_Win", "ATS_Loss", "ATS_Cover_Margin", "ML_Odds", "Is_ML_Dog", "Is_ML_Favorite",
        "Spread_Value", "Is_Home", "Opponent_Is_Defending_Champion",
    ]
    for lag in (1, 2, 3):
        for col in prev_base:
            if col in tg.columns:
                name = f"Prev{'' if lag == 1 else lag}_{col}"
                tg[name] = tg.groupby(grp, sort=False, dropna=False)[col].shift(lag)

    tg["Prev_Is_Road_Favorite"] = (
        (pd.to_numeric(tg.get("Prev_Is_Home"), errors="coerce") == 0) &
        (pd.to_numeric(tg.get("Prev_Is_ML_Favorite"), errors="coerce") == 1)
    ).astype("int8")
    tg["Prev_Is_Road_Dog_9Plus"] = (
        (pd.to_numeric(tg.get("Prev_Is_Home"), errors="coerce") == 0) &
        (pd.to_numeric(tg.get("Prev_Spread_Value"), errors="coerce") >= 9.0)
    ).astype("int8")

    # Rolling / expanding profile statistics prior to current game.
    def _prior_roll_mean(col, window):
        return tg.groupby(grp, sort=False, dropna=False)[col].transform(
            lambda s: pd.to_numeric(s, errors="coerce").shift(1).rolling(window, min_periods=1).mean()
        )

    tg["Dog_Rate_Last10_Prior"] = _prior_roll_mean("Is_ML_Dog", 10)
    _dog_rate = pd.to_numeric(tg["Dog_Rate_Last10_Prior"], errors="coerce")
    _cur_spread = pd.to_numeric(tg.get("Spread_Value"), errors="coerce")
    # "Usually" threshold is our engineering definition (70% of last 10 roles), not a Pathi quote.
    tg["Pathi_FB_Usually_Dog_Now_Favorite"] = ((_dog_rate >= 0.70) & (_cur_spread < 0)).astype("int8")
    tg["Pathi_FB_Usually_Favorite_Now_Dog"] = ((_dog_rate <= 0.30) & (_cur_spread > 0)).astype("int8")
    tg["Pathi_FB_Dog_Rate_Last10_Prior"] = _dog_rate.astype("float32")
    tg["Avg_Points_For_Prior"] = tg.groupby(grp, sort=False, dropna=False)["Points_For"].transform(
        lambda s: pd.to_numeric(s, errors="coerce").shift(1).expanding(min_periods=1).mean()
    )

    # Road-favorite unit ROI prior (one unit risked per qualifying game).
    odds = pd.to_numeric(tg["ML_Odds"], errors="coerce")
    payout = np.where(odds > 0, odds / 100.0, np.where(odds < 0, 100.0 / np.abs(odds), np.nan))
    rf = (tg["Is_Home"].eq(0) & pd.to_numeric(tg["Is_ML_Favorite"], errors="coerce").eq(1))
    unit_profit = np.where(tg["SU_Win"].eq(1), payout, np.where(tg["SU_Loss"].eq(1), -1.0, np.nan))
    tg["__rf_game"] = rf.astype(float)
    tg["__rf_profit"] = np.where(rf, unit_profit, 0.0)
    rf_games_cum = tg["__rf_game"].groupby([tg[c] for c in grp], sort=False, dropna=False).cumsum() - tg["__rf_game"]
    rf_profit_cum = tg["__rf_profit"].groupby([tg[c] for c in grp], sort=False, dropna=False).cumsum() - tg["__rf_profit"]
    tg["Road_Favorite_ROI_Prior"] = rf_profit_cum / rf_games_cum.replace(0, np.nan)
    tg.drop(columns=["__rf_game", "__rf_profit"], inplace=True, errors="ignore")


    # Additional Pathi/Big Al model state: price normalization, role ROI, revenge depth, ATS extremes.
    mlp = _sys_amer_prob(pd.to_numeric(tg.get("ML_Odds"), errors="coerce"))
    tg["__ml_imp_prob_hist"] = mlp
    def _prior_roll(col, window, stat="mean"):
        def fn(s):
            x=pd.to_numeric(s, errors="coerce").shift(1).rolling(window, min_periods=1)
            return getattr(x, stat)()
        return tg.groupby(grp, sort=False, dropna=False)[col].transform(fn)
    tg["Current_ImpliedProb_vs_Last10_Avg"] = mlp - _prior_roll("__ml_imp_prob_hist",10,"mean")
    tg["Current_ImpliedProb_vs_Last10_Median"] = mlp - _prior_roll("__ml_imp_prob_hist",10,"median")
    tg["Role_Price_Shift"] = tg["Current_ImpliedProb_vs_Last10_Avg"]
    _mu = _prior_roll("__ml_imp_prob_hist",10,"mean"); _sd = _prior_roll("__ml_imp_prob_hist",10,"std")
    tg["ML_Price_ZScore_vs_TeamHistory"] = (mlp-_mu)/_sd.replace(0,np.nan)

    # One-unit moneyline ROI, always prior-only.
    _od = pd.to_numeric(tg.get("ML_Odds"), errors="coerce")
    _pay = np.where(_od>0,_od/100.0,np.where(_od<0,100.0/np.abs(_od),np.nan))
    _profit = pd.Series(np.where(tg["SU_Win"].eq(1),_pay,np.where(tg["SU_Loss"].eq(1),-1.0,np.nan)), index=tg.index)
    tg["__ml_profit"]=_profit
    def _prior_roi(mask, window=None):
        p=tg["__ml_profit"].where(mask); played=p.notna().astype(float)
        if window is None:
            ps=p.fillna(0).groupby([tg[c] for c in grp],sort=False,dropna=False).cumsum()-p.fillna(0)
            ns=played.groupby([tg[c] for c in grp],sort=False,dropna=False).cumsum()-played
        else:
            ps=p.fillna(0).groupby([tg[c] for c in grp],sort=False,dropna=False).transform(lambda s:s.shift(1).rolling(window,min_periods=1).sum())
            ns=played.groupby([tg[c] for c in grp],sort=False,dropna=False).transform(lambda s:s.shift(1).rolling(window,min_periods=1).sum())
        return ps/ns.replace(0,np.nan)
    _all=pd.Series(True,index=tg.index); _favml=pd.to_numeric(tg.get("Is_ML_Favorite"),errors="coerce").eq(1); _dogml=pd.to_numeric(tg.get("Is_ML_Dog"),errors="coerce").eq(1)
    tg["Team_ML_ROI_Season"]=_prior_roi(_all)
    tg["Team_Fav_ROI_Season"]=_prior_roi(_favml)
    tg["Team_Dog_ROI_Season"]=_prior_roi(_dogml)
    tg["Team_Fav_ROI_Last10"]=_prior_roi(_favml,10)
    tg["Team_Dog_ROI_Last10"]=_prior_roi(_dogml,10)
    tg.drop(columns=["__ml_profit","__ml_imp_prob_hist"],inplace=True,errors="ignore")

    # H2H streak/depth state before current meeting.
    pair_grp=["Sport","Team","Opponent"]
    tg["H2H_Consecutive_Wins_Prior"]=_sys_consecutive_prior(tg,"SU_Win",pair_grp)
    tg["H2H_Consecutive_Losses_Prior"]=_sys_consecutive_prior(tg,"SU_Loss",pair_grp)
    tg["Revenge_Depth"]=tg["H2H_Consecutive_Losses_Prior"]

    # Same-season H2H state for published Big Al rematch/revenge systems.
    # Every field is shifted/prior-only, so no current-game result can leak.
    season_pair_grp=["Sport","Season","Team","Opponent"]
    tg["Season_H2H_Consecutive_Losses_Prior"]=_sys_consecutive_prior(tg,"SU_Loss",season_pair_grp)
    tg["Season_H2H_Last_SU_Win_Prior"] = tg.groupby(season_pair_grp, sort=False, dropna=False)["SU_Win"].shift(1)
    tg["Season_H2H_Last_SU_Margin_Prior"] = tg.groupby(season_pair_grp, sort=False, dropna=False)["SU_Margin"].shift(1)
    tg["Season_H2H_Last_Points_Against_Prior"] = tg.groupby(season_pair_grp, sort=False, dropna=False)["Points_Against"].shift(1)
    tg["Season_H2H_Last_Spread_Prior"] = tg.groupby(season_pair_grp, sort=False, dropna=False)["Spread_Value"].shift(1)
    tg["Season_H2H_Last_Is_Home_Prior"] = tg.groupby(season_pair_grp, sort=False, dropna=False)["Is_Home"].shift(1)
    tg["Season_H2H_Days_Since_Last_Matchup_Prior"] = (
        tg.groupby(season_pair_grp, sort=False, dropna=False)["Game_Start"].diff().dt.total_seconds().div(86400.0)
    )
    def _prior_last_loss_margin(s):
        vals=[]; last=np.nan
        for x in pd.to_numeric(s,errors="coerce"):
            vals.append(last)
            if pd.notna(x) and x<0: last=float(x)
        return pd.Series(vals,index=s.index)
    tg["H2H_Last_Loss_Margin"] = tg.groupby(pair_grp,sort=False,group_keys=False)["SU_Margin"].apply(_prior_last_loss_margin).reindex(tg.index)
    def _meetings_since_win(s):
        out=[]; n=np.nan
        for x in pd.to_numeric(s,errors="coerce"):
            out.append(n)
            if pd.isna(x): continue
            if x>=0.5: n=0.0
            elif pd.notna(n): n+=1.0
        return pd.Series(out,index=s.index)
    tg["H2H_Meetings_Since_Last_Win"] = tg.groupby(pair_grp,sort=False,group_keys=False)["SU_Win"].apply(_meetings_since_win).reindex(tg.index)

    # Explicit ATS aliases + compact last-three summary.
    tg["Prev_ATS_Margin"] = pd.to_numeric(tg.get("Prev_ATS_Cover_Margin"),errors="coerce")
    tg["Prev2_ATS_Margin"] = pd.to_numeric(tg.get("Prev2_ATS_Cover_Margin"),errors="coerce")
    tg["Prev3_ATS_Margin"] = pd.to_numeric(tg.get("Prev3_ATS_Cover_Margin"),errors="coerce")
    _ats3=pd.concat([tg["Prev_ATS_Margin"],tg["Prev2_ATS_Margin"],tg["Prev3_ATS_Margin"]],axis=1)
    tg["ATS_Margin_Max_Last3"]=_ats3.max(axis=1,skipna=True)
    tg["ATS_Margin_Min_Last3"]=_ats3.min(axis=1,skipna=True)
    tg["ATS_Margin_Mean_Last3"]=_ats3.mean(axis=1,skipna=True)

    # Immediate rematch and pair-level prior state.
    tg["Immediate_Rematch_Flag"] = (tg["Prev_Opponent"].astype(str) == tg["Opponent"].astype(str)).astype("int8")
    pair_grp = ["Sport", "Team", "Opponent"]
    tg["Days_Since_Last_Matchup_System"] = (
        tg.groupby(pair_grp, sort=False)["Game_Start"].diff().dt.total_seconds().div(86400.0)
    )
    tg["Last_Matchup_SU_Win_System"] = tg.groupby(pair_grp, sort=False)["SU_Win"].shift(1)
    tg["Last_Matchup_SU_Margin_System"] = tg.groupby(pair_grp, sort=False)["SU_Margin"].shift(1)
    tg["Last_Matchup_Season_System"] = tg.groupby(pair_grp, sort=False)["Season"].shift(1)

    # If the source does not explicitly provide a revenge flag, infer the common
    # historical meaning: the team lost its previous meeting with this opponent.
    _last_h2h_win = pd.to_numeric(tg.get("Last_Matchup_SU_Win_System"), errors="coerce")
    _rev = pd.to_numeric(tg.get("Revenge_Flag_Current"), errors="coerce")
    _rev_infer = np.where(
        _last_h2h_win.notna(),
        (_last_h2h_win < 0.5).astype(float),
        np.nan,
    )
    tg["Revenge_Flag_Current"] = _rev.combine_first(pd.Series(_rev_infer, index=tg.index, dtype="float64"))

    # CF1-specific revenge horizon.  Big Al's published 2025 CF1 card includes
    # Louisville/JMU, Florida/USF and BYU/Stanford even though those opponents had
    # lost the prior H2H in 2022.  Therefore an arbitrary all-history H2H loss is
    # too broad for this rule.  Treat only current-season or immediately-prior-
    # season H2H losses as revenge; an older/no prior meeting is no revenge.
    _cur_season = pd.to_numeric(tg.get("Season"), errors="coerce")
    _last_h2h_season = pd.to_numeric(tg.get("Last_Matchup_Season_System"), errors="coerce")
    _season_gap = _cur_season - _last_h2h_season
    _recent_h2h = _last_h2h_season.notna() & _season_gap.ge(0) & _season_gap.le(1)
    _rev_recent = pd.Series(np.nan, index=tg.index, dtype="float64")
    _season_known = _cur_season.notna()
    _rev_recent.loc[_season_known & ~_recent_h2h] = 0.0
    _recent_known = _season_known & _recent_h2h & _last_h2h_win.notna()
    _rev_recent.loc[_recent_known] = (_last_h2h_win.loc[_recent_known] < 0.5).astype(float)
    _existing_recent = (
        pd.to_numeric(tg.get("Revenge_Flag_CurrentOrPriorSeason"), errors="coerce")
        if "Revenge_Flag_CurrentOrPriorSeason" in tg.columns
        else pd.Series(np.nan, index=tg.index, dtype="float64")
    )
    tg["Revenge_Flag_CurrentOrPriorSeason"] = _existing_recent.combine_first(_rev_recent)

    # Final-two regular-season window. Exact Week data wins; team-game proxy is explicit.
    tg["Final_Two_Regular_Season_Proxy"] = (
        tg["Sport"].eq("NFL") & tg["Is_Regular_Season"].fillna(1).eq(1) & (tg["Team_Game_Number"] >= 16)
    ).astype("int8")
    _final_week = (
        pd.to_numeric(tg["Regular_Season_Final_Week"], errors="coerce")
        if "Regular_Season_Final_Week" in tg.columns
        else pd.Series(np.nan, index=tg.index, dtype="float64")
    )
    _exact_final_two = (
        tg["Week_Number"].notna() & _final_week.notna() &
        (tg["Week_Number"] >= (_final_week - 1))
    )
    _legacy_week_final_two = tg["Week_Number"].notna() & _final_week.isna() & (tg["Week_Number"] >= 17)
    tg["Final_Two_Regular_Season"] = np.where(
        _exact_final_two | _legacy_week_final_two,
        1,
        np.where(tg["Week_Number"].notna() & _final_week.notna(), 0, tg["Final_Two_Regular_Season_Proxy"]),
    ).astype("int8")

    # Opponent mirrors of current roles + prior state.
    mirror_cols = [
        "Is_Home", "ML_Odds", "Is_ML_Dog", "Is_ML_Favorite", "Spread_Value", "Opening_Spread",
        "WinPct_Prior_System", "SU_Win_Streak_Prior", "SU_Loss_Streak_Prior",
        "SU_Win_Streak_Entering_Previous_Game",
        "ATS_Win_Streak_Prior", "ATS_Loss_Streak_Prior", "Days_Since_Last_Game_System",
        "Games_Last_2_Days_System", "Games_Last_4_Days_System", "Games_Last_7_Days_System",
        "Is_B2B_System", "Is_3in4_System", "Had_Bye_Last_Game_System", "BigAl_Context_Had_Bye_Proxy",
        "Prev_SU_Win", "Prev_SU_Loss", "Prev_SU_Margin", "Prev_Points_For", "Prev_Points_Against", "Prev_Spread_Value",
        "Prev_ATS_Win", "Prev_ATS_Loss", "Prev_ATS_Cover_Margin", "Prev2_SU_Win", "Prev2_SU_Loss",
        "Prev2_ATS_Win", "Prev2_ATS_Loss", "Prev2_ATS_Cover_Margin",
        "Prev3_SU_Win", "Prev3_SU_Loss", "Prev3_ATS_Win", "Prev3_ATS_Loss", "Prev3_ATS_Cover_Margin",
        "Prev_Is_ML_Dog", "Prev_Is_ML_Favorite", "Prev_Is_Road_Favorite", "Prev_Is_Road_Dog_9Plus",
        "Prev_Opponent_Is_Defending_Champion", "Dog_Rate_Last10_Prior", "Avg_Points_For_Prior",
        "Road_Favorite_ROI_Prior", "Team_Game_Number", "Revenge_Flag_Current", "Revenge_Flag_CurrentOrPriorSeason",
        "Pathi_FB_Team_Role_ATS_Last5", "Pathi_FB_Team_Role_ATS_Last10", "Pathi_FB_Team_Role_ATS_Season",
        "Team_Is_Defending_Champion", "Team_Prior_Season_Playoff", "Is_Final_Home_Game",
        "Team_Eliminated_With_Loss", "Team_Series_Wins", "Opp_Series_Wins",
    ]
    mirror_cols = [c for c in mirror_cols if c in tg.columns]
    opp = tg[["Sport", "Game_Key", "Team"] + mirror_cols].copy()
    opp = opp.rename(columns={"Team": "Opponent", **{c: f"Opp_{c}" for c in mirror_cols}})
    tg = tg.merge(opp, on=["Sport", "Game_Key", "Opponent"], how="left", validate="1:1")

    # Big Al hoops revenge-context family (DB-only, regular-season, prior-only).
    # Big Al's public revenge methodology evaluates more than a one-bit revenge
    # flag: prior site, spread, team-strength differential, loss magnitude and
    # points allowed.  These are raw context features, not named systems and do
    # not increment BigAl_System_Count or BigAl_Enhancer_Count.
    _hoops_revenge_sport = tg["Sport"].astype(str).str.upper().isin(["NBA", "NCAAB"])
    _hoops_regular = pd.to_numeric(tg.get("Is_Regular_Season"), errors="coerce").fillna(1).eq(1)
    _season_last_win = pd.to_numeric(tg.get("Season_H2H_Last_SU_Win_Prior"), errors="coerce")
    _hoops_revenge_active = _hoops_revenge_sport & _hoops_regular & _season_last_win.eq(0)
    tg["BigAl_Hoops_Revenge_Context_Active"] = _hoops_revenge_active.astype("int8")

    _season_last_margin = pd.to_numeric(tg.get("Season_H2H_Last_SU_Margin_Prior"), errors="coerce")
    _season_last_spread = pd.to_numeric(tg.get("Season_H2H_Last_Spread_Prior"), errors="coerce")
    _season_last_pa = pd.to_numeric(tg.get("Season_H2H_Last_Points_Against_Prior"), errors="coerce")
    _season_last_home = pd.to_numeric(tg.get("Season_H2H_Last_Is_Home_Prior"), errors="coerce")
    _season_days = pd.to_numeric(tg.get("Season_H2H_Days_Since_Last_Matchup_Prior"), errors="coerce")
    _cur_home = pd.to_numeric(tg.get("Is_Home"), errors="coerce")
    _team_wp = pd.to_numeric(tg.get("WinPct_Prior_System"), errors="coerce")
    _opp_wp = pd.to_numeric(tg.get("Opp_WinPct_Prior_System"), errors="coerce")

    tg["BigAl_Hoops_Revenge_LastMeeting_LossMargin"] = (-_season_last_margin).where(_hoops_revenge_active).astype("float32")
    tg["BigAl_Hoops_Revenge_LastMeeting_Spread"] = _season_last_spread.where(_hoops_revenge_active).astype("float32")
    tg["BigAl_Hoops_Revenge_LastMeeting_PointsAllowed"] = _season_last_pa.where(_hoops_revenge_active).astype("float32")
    tg["BigAl_Hoops_Revenge_DaysSinceLastMeeting"] = _season_days.where(_hoops_revenge_active).astype("float32")
    tg["BigAl_Hoops_Revenge_WinPctGap_Prior"] = (_team_wp - _opp_wp).where(_hoops_revenge_active).astype("float32")
    tg["BigAl_Hoops_Revenge_LastMeeting_SiteFlip"] = (
        _hoops_revenge_active & _season_last_home.notna() & _cur_home.notna() & _season_last_home.ne(_cur_home)
    ).astype("int8")
    tg["BigAl_Hoops_Revenge_Context_DataReady"] = (
        _hoops_revenge_sport & _hoops_regular & _season_last_win.notna() &
        _season_last_margin.notna() & _season_last_spread.notna() & _season_last_pa.notna()
    ).astype("int8")

    # Pathi football opponent role trends + regime aliases.
    for _n in ("Last5", "Last10", "Season"):
        _src = f"Opp_Pathi_FB_Team_Role_ATS_{_n}"
        tg[f"Pathi_FB_Opp_Role_ATS_{_n}"] = pd.to_numeric(tg.get(_src), errors="coerce")
    tg["Pathi_FB_Is_Postseason"] = pd.to_numeric(tg.get("Is_Postseason"), errors="coerce").fillna(0).astype("int8")
    tg["Pathi_FB_Is_Regular_Season"] = pd.to_numeric(tg.get("Is_Regular_Season"), errors="coerce").fillna(0).astype("int8")

    # Standard current aliases used by the rule engine.
    tg["Is_Road"] = (tg["Is_Home"] == 0).astype("int8")
    tg["Is_Plus_Money"] = (
        _sys_float64_series(tg["ML_Odds"], tg.index).gt(0)
    ).fillna(False).astype("int8")
    tg["Role_Flip_Dog_To_Favorite"] = (
        _sys_float64_series(tg["Opening_Is_ML_Dog"], tg.index).eq(1) &
        _sys_float64_series(tg["Is_ML_Favorite"], tg.index).eq(1)
    ).fillna(False).astype("int8")

    tg.drop(columns=["__fb_spread_dog", "__fb_spread_fav"], inplace=True, errors="ignore")
    tg = _sys_normalize_nullable_numeric_frame(tg)
    tg = add_pathi_bigal_rule_flags(tg)
    return tg

def add_pathi_bigal_rule_flags(state: pd.DataFrame) -> pd.DataFrame:
    """Apply named Pathi / Big Al systems to one-row-per-team-game state."""
    if state is None or state.empty:
        return state.copy()
    s = _sys_normalize_nullable_numeric_frame(state)
    sport = s["Sport"].astype(str).str.upper()

    def n(name, default=np.nan):
        # Always return plain float64. This prevents nullable BooleanArray values
        # from carrying pd.NA into deterministic .astype("int8") rule flags.
        if name in s.columns:
            return _sys_float64_series(s[name], s.index)
        return pd.Series(default, index=s.index, dtype="float64")

    def ready(*names):
        if not names:
            return pd.Series(True, index=s.index)
        out = pd.Series(True, index=s.index)
        for name in names:
            out &= n(name).notna()
        return out

    def flag_sum(cols, dtype="int16"):
        """NA/inf-safe sum of deterministic 0/1 system flags."""
        cols = [c for c in cols if c in s.columns]
        if not cols:
            return pd.Series(0, index=s.index, dtype=dtype)
        arrays = [
            _sys_float64_series(s[c], s.index).to_numpy(dtype=np.float64, na_value=np.nan)
            for c in cols
        ]
        a = np.column_stack(arrays)
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        vals = np.rint(a.sum(axis=1))
        return _sys_int_flag(pd.Series(vals, index=s.index), s.index, dtype=dtype)

    is_mlb = sport.eq("MLB")
    is_nfl = sport.eq("NFL")
    is_ncaaf = sport.eq("NCAAF")
    is_nba = sport.eq("NBA")
    is_wnba = sport.eq("WNBA")
    is_ncaab = sport.isin(["NCAAB", "NCAAM"])
    is_cfl = sport.eq("CFL")

    # Regular-season-only guard for all new ALL Access / ingredient enhancers.
    # Missing explicit regular-season flags are allowed only when neither
    # preseason nor postseason is identified by the state builder.
    _regular_only = (
        n("Is_Preseason").fillna(0).ne(1)
        & n("Is_Postseason").fillna(0).ne(1)
        & n("Is_Playoffs").fillna(0).ne(1)
        & n("Is_Regular_Season").fillna(1).eq(1)
    )

    # ------------------------------------------------------------------
    # Eric Pathi - MLB mechanical systems / screens.
    # ------------------------------------------------------------------
    s["Pathi_M1_DogThatWon_DataReady"] = ready("Is_ML_Dog", "Prev_Is_ML_Dog", "Prev_SU_Win").astype("int8")
    s["Pathi_M1_DogThatWon"] = (
        is_mlb & n("Is_ML_Dog").eq(1) & n("Prev_Is_ML_Dog").eq(1) & n("Prev_SU_Win").eq(1)
    ).astype("int8")

    s["Pathi_M8_DogWon_BetterPrice_DataReady"] = ready("ML_Odds", "Prev_ML_Odds").astype("int8")
    s["Pathi_M8_DogWon_BetterPrice"] = (
        s["Pathi_M1_DogThatWon"].eq(1) & n("ML_Odds").gt(n("Prev_ML_Odds")) & n("ML_Odds").gt(0)
    ).astype("int8")

    s["Pathi_M2_HomeDog_DataReady"] = ready("ML_Odds", "Is_Home").astype("int8")
    s["Pathi_M2_HomeDog"] = (
        is_mlb & n("Is_Home").eq(1) & n("ML_Odds").gt(0)
    ).astype("int8")

    s["Pathi_M3_Rule10_LosingStreak_DataReady"] = ready("SU_Loss_Streak_Prior").astype("int8")
    s["Pathi_M3_Rule10_LosingStreak"] = (
        is_mlb & n("SU_Loss_Streak_Prior").between(7, 10, inclusive="both")
    ).astype("int8")
    s["Pathi_M3_Rule10_PlusMoney"] = (
        s["Pathi_M3_Rule10_LosingStreak"].eq(1) & n("ML_Odds").gt(0)
    ).astype("int8")

    # Flag is on the recommended opponent side, not on the hot favorite being faded.
    s["Pathi_M4_ExtendedWinStreakFade_DataReady"] = ready("Opp_SU_Win_Streak_Prior", "Opp_Is_ML_Favorite", "Is_ML_Dog").astype("int8")
    s["Pathi_M4_ExtendedWinStreakFade"] = (
        is_mlb & n("Opp_SU_Win_Streak_Prior").ge(6) & n("Opp_Is_ML_Favorite").eq(1) & n("Is_ML_Dog").eq(1)
    ).astype("int8")

    s["Pathi_M5_TravelOffDayFreeze_DataReady"] = ready("Opp_SU_Win_Streak_Prior", "Opp_Days_Since_Last_Game_System", "Opp_Is_ML_Favorite").astype("int8")
    s["Pathi_M5_TravelOffDayFreeze"] = (
        is_mlb & n("Opp_SU_Win_Streak_Prior").ge(5) & n("Opp_Days_Since_Last_Game_System").ge(2.0) &
        n("Opp_Is_ML_Favorite").eq(1) & n("Is_ML_Dog").eq(1)
    ).astype("int8")

    # M6 wording is qualitative, so this is deliberately labeled a Screen.
    s["Pathi_M6_WeakTeamNewChalk_Screen_DataReady"] = ready("Opp_Is_ML_Favorite", "Opp_Prev_Is_ML_Dog", "Opp_Dog_Rate_Last10_Prior", "Opp_WinPct_Prior_System").astype("int8")
    s["Pathi_M6_WeakTeamNewChalk_Screen"] = (
        is_mlb & n("Opp_Is_ML_Favorite").eq(1) & n("Opp_Prev_Is_ML_Dog").eq(1) &
        n("Opp_Dog_Rate_Last10_Prior").ge(PATHI_PRIOR_DOG_RATE_MIN) &
        n("Opp_WinPct_Prior_System").le(PATHI_WEAK_TEAM_MAX_WIN_PCT) & n("Is_ML_Dog").eq(1)
    ).astype("int8")

    s["Pathi_M7_BadRoadFavoriteProfile_DataReady"] = ready("Opp_Is_Home", "Opp_Is_ML_Favorite", "Opp_Road_Favorite_ROI_Prior").astype("int8")
    s["Pathi_M7_BadRoadFavoriteProfile"] = (
        is_mlb & n("Opp_Is_Home").eq(0) & n("Opp_Is_ML_Favorite").eq(1) &
        n("Opp_Road_Favorite_ROI_Prior").lt(0) & n("Is_ML_Dog").eq(1)
    ).astype("int8")

    s["Pathi_M9_Plus15_PlusMoney_DataReady"] = ready("Spread_Value", "Spread_Odds").astype("int8")
    s["Pathi_M9_Plus15_PlusMoney"] = (
        is_mlb & np.isclose(n("Spread_Value"), 1.5, atol=0.01) & n("Spread_Odds").gt(0)
    ).astype("int8")

    s["Pathi_RoleFlip_DogToFavorite_Cancel_DataReady"] = ready("Opening_Is_ML_Dog", "Is_ML_Favorite").astype("int8")
    s["Pathi_RoleFlip_DogToFavorite_Cancel"] = (
        is_mlb & n("Opening_Is_ML_Dog").eq(1) & n("Is_ML_Favorite").eq(1)
    ).astype("int8")

    # Additional diagnostic requested in the review: prior road favorite lost and is chalk again.
    # This is a screen, not a sourced Pathi mechanical threshold.
    s["Pathi_RoadFavLost_StillFavorite_Screen"] = (
        is_mlb & n("Opp_Prev_Is_Road_Favorite").eq(1) & n("Opp_Prev_SU_Loss").eq(1) &
        n("Opp_Is_ML_Favorite").eq(1) & n("Is_ML_Dog").eq(1)
    ).astype("int8")

    # ------------------------------------------------------------------
    # Big Al - exact systems where inputs exist; metadata-heavy systems
    # expose DataReady flags instead of manufacturing missing context.
    # ------------------------------------------------------------------
    # NFL 1 - Week 1: fade prior-year playoff team; flag play-on side.
    _nfl_week1 = n("Week_Number").eq(1) | (n("Week_Number").isna() & n("Team_Game_Number").eq(1))
    s["BigAl_NFL1_Week1FadePlayoffTeam_DataReady"] = (
        ready("Team_Prior_Season_Playoff", "Opponent_Prior_Season_Playoff") &
        (n("Week_Number").notna() | n("Team_Game_Number").notna())
    ).astype("int8")
    s["BigAl_NFL1_Week1FadePlayoffTeam"] = (
        is_nfl & n("Is_Regular_Season").eq(1) & _nfl_week1 & n("Team_Prior_Season_Playoff").eq(0) & n("Opponent_Prior_Season_Playoff").eq(1)
    ).astype("int8")
    s["BigAl_NFL1_HomeTightener"] = (s["BigAl_NFL1_Week1FadePlayoffTeam"].eq(1) & n("Is_Home").eq(1)).astype("int8")

    # NFL 2 - final two regular-season weeks home dog off two losses vs <=.500 opponent.
    s["BigAl_NFL2_LateSeasonHomeDog_DataReady"] = ready("Final_Two_Regular_Season", "SU_Loss_Streak_Prior", "Opp_WinPct_Prior_System", "Spread_Value").astype("int8")
    s["BigAl_NFL2_LateSeasonHomeDog"] = (
        is_nfl & n("Final_Two_Regular_Season").eq(1) & n("Is_Home").eq(1) & n("Spread_Value").gt(0) &
        n("SU_Loss_Streak_Prior").ge(2) & n("Opp_WinPct_Prior_System").le(0.500)
    ).astype("int8")
    s["BigAl_NFL2_OppOffATSLoss_Tightener"] = (
        s["BigAl_NFL2_LateSeasonHomeDog"].eq(1) & n("Opp_Prev_ATS_Loss").eq(1)
    ).astype("int8")

    # NFL 3 - flag is on opponent of high-scoring prior winner.
    s["BigAl_NFL3_PlayoffHighScoreFade_DataReady"] = ready("Is_Postseason", "Opp_Is_Home", "Opp_Prev_SU_Win", "Opp_Prev_Points_For", "Prev_Points_For").astype("int8")
    s["BigAl_NFL3_PlayoffHighScoreFade"] = (
        is_nfl & n("Is_Postseason").eq(1) & n("Opp_Is_Home").eq(0) & n("Opp_Prev_SU_Win").eq(1) &
        n("Opp_Prev_Points_For").ge(35) & n("Prev_Points_For").lt(35)
    ).astype("int8")

    # NFL 4 - preseason play-on team getting >=1.5 more spread points at close than at open.
    # Example: -2.5 -> +1.5 qualifies because current - opening = +4.0.
    s["BigAl_NFL4_PreseasonContrarianMove_DataReady"] = ready("Is_Preseason", "Spread_Value", "Opening_Spread").astype("int8")
    s["BigAl_NFL4_PreseasonContrarianMove"] = (
        is_nfl & n("Is_Preseason").eq(1) & ((n("Spread_Value") - n("Opening_Spread")) >= 1.5)
    ).astype("int8")

    # NFL 5 - game-level OVER condition; same flag on both team-state rows.
    s["BigAl_NFL5_PreseasonLowOffenseOver_DataReady"] = ready("Is_Preseason", "Avg_Points_For_Prior", "Opp_Avg_Points_For_Prior").astype("int8")
    low_pair = (
        (n("Avg_Points_For_Prior").lt(10) & n("Opp_Avg_Points_For_Prior").lt(19)) |
        (n("Opp_Avg_Points_For_Prior").lt(10) & n("Avg_Points_For_Prior").lt(19))
    )
    s["BigAl_NFL5_PreseasonLowOffenseOver"] = (is_nfl & n("Is_Preseason").eq(1) & low_pair).astype("int8")
    s["BigAl_NFL5_TotalUnder40_Tightener"] = (
        s["BigAl_NFL5_PreseasonLowOffenseOver"].eq(1) & n("Current_Total").lt(40)
    ).astype("int8")

    # College football 1 - Week 2 home off 42+ win, nonconference, opponent no revenge.
    # Published condition is the team's second game; use Team_Game_Number rather than
    # calendar Week_Number so a bye does not misclassify the system.
    # V13.2.3 uses current/prior-season revenge when that state exists because Big
    # Al's published 2025 examples show that a 2022 H2H loss does not disqualify a
    # 2025 opponent.  Older artifacts can still fall back to the legacy field.
    _cf1_opp_revenge_field = (
        "Opp_Revenge_Flag_CurrentOrPriorSeason"
        if (
            "Opp_Revenge_Flag_CurrentOrPriorSeason" in s.columns
            and pd.to_numeric(s["Opp_Revenge_Flag_CurrentOrPriorSeason"],errors="coerce").notna().any()
        )
        else "Opp_Revenge_Flag_Current"
    )
    s["BigAl_CF1_Week2Home42Win_DataReady"] = ready("Team_Game_Number", "Prev_SU_Win", "Prev_Points_For", "Is_Conference_Game", _cf1_opp_revenge_field).astype("int8")
    s["BigAl_CF1_Week2Home42Win"] = (
        is_ncaaf & n("Team_Game_Number").eq(2) & n("Is_Home").eq(1) & n("Prev_SU_Win").eq(1) &
        n("Prev_Points_For").gt(42) & n("Is_Conference_Game").eq(0) & n(_cf1_opp_revenge_field).eq(0)
    ).astype("int8")

    # College football 2 - regular season game 9+, revenge dog, prior 50+ points.
    s["BigAl_CF2_LateSeasonRevengeDog_DataReady"] = ready("Team_Game_Number", "Revenge_Flag_Current", "Prev_Points_For", "Spread_Value").astype("int8")
    s["BigAl_CF2_LateSeasonRevengeDog"] = (
        is_ncaaf & n("Is_Regular_Season").fillna(1).eq(1) & n("Team_Game_Number").ge(9) &
        n("Revenge_Flag_Current").eq(1) & n("Spread_Value").gt(0) & n("Prev_Points_For").gt(50)
    ).astype("int8")
    s["BigAl_CF2_Away_Tightener"] = (s["BigAl_CF2_LateSeasonRevengeDog"].eq(1) & n("Is_Home").eq(0)).astype("int8")

    # User-provided Big Al NCAAF system (2026-09-11): fade a team in its next game
    # after it was favored by 19+ and lost outright. The flag is on the play-on side.
    s["BigAl_CF3_Fade19PlusFavoriteUpsetLoss_DataReady"] = (
        is_ncaaf & ready("Opp_Prev_Spread_Value", "Opp_Prev_SU_Loss")
    ).astype("int8")
    s["BigAl_CF3_Fade19PlusFavoriteUpsetLoss"] = (
        is_ncaaf & n("Is_Regular_Season").fillna(1).eq(1) &
        n("Opp_Prev_Spread_Value").le(-19.0) & n("Opp_Prev_SU_Loss").eq(1)
    ).astype("int8")

    # NBA 1 - consecutive-game rematch, double-digit road dog lost SU and ATS prior meeting.
    s["BigAl_NBA1_B2BRematchRoadDog_DataReady"] = ready("Immediate_Rematch_Flag", "Spread_Value", "Prev_SU_Loss", "Prev_ATS_Loss").astype("int8")
    s["BigAl_NBA1_B2BRematchRoadDog"] = (
        is_nba & n("Is_Regular_Season").fillna(1).eq(1) & n("Immediate_Rematch_Flag").eq(1) &
        n("Is_Home").eq(0) & n("Spread_Value").ge(10) & n("Prev_SU_Loss").eq(1) & n("Prev_ATS_Loss").eq(1)
    ).astype("int8")
    s["BigAl_NBA1_PriorLoss25_Tightener"] = (
        s["BigAl_NBA1_B2BRematchRoadDog"].eq(1) & n("Prev_SU_Margin").le(-25)
    ).astype("int8")

    # NBA 2 - previous three covers by >=16 points each; current not road.
    s["BigAl_NBA2_ThreeMassiveCovers_DataReady"] = ready("Prev_ATS_Cover_Margin", "Prev2_ATS_Cover_Margin", "Prev3_ATS_Cover_Margin").astype("int8")
    s["BigAl_NBA2_ThreeMassiveCovers"] = (
        is_nba & n("Is_Home").eq(1) & n("Prev_ATS_Cover_Margin").ge(16) &
        n("Prev2_ATS_Cover_Margin").ge(16) & n("Prev3_ATS_Cover_Margin").ge(16)
    ).astype("int8")

    # NBA 3 - flag play-on opponent of home team returning from 9+ road-dog upset over defending champ.
    s["BigAl_NBA3_FadeHomeAfterChampUpset_DataReady"] = ready("Opp_Is_Home", "Opp_Prev_SU_Win", "Opp_Prev_Is_Road_Dog_9Plus", "Opp_Prev_Opponent_Is_Defending_Champion").astype("int8")
    s["BigAl_NBA3_FadeHomeAfterChampUpset"] = (
        is_nba & n("Opp_Is_Home").eq(1) & n("Opp_Prev_SU_Win").eq(1) &
        n("Opp_Prev_Is_Road_Dog_9Plus").eq(1) & n("Opp_Prev_Opponent_Is_Defending_Champion").eq(1)
    ).astype("int8")
    s["BigAl_NBA3_WinPct572_Tightener"] = (
        s["BigAl_NBA3_FadeHomeAfterChampUpset"].eq(1) & n("Opp_WinPct_Prior_System").gt(0.572)
    ).astype("int8")

    # NBA 4 - final home game, favorite >5, revenge.
    s["BigAl_NBA4_FinalHomeFavRevenge_DataReady"] = ready("Is_Final_Home_Game", "Spread_Value", "Revenge_Flag_Current").astype("int8")
    s["BigAl_NBA4_FinalHomeFavRevenge"] = (
        is_nba & n("Is_Regular_Season").eq(1) & n("Is_Final_Home_Game").eq(1) & n("Is_Home").eq(1) & n("Spread_Value").lt(-5) & n("Revenge_Flag_Current").eq(1)
    ).astype("int8")
    s["BigAl_NBA4_NotOffSUATSLoss_Tightener"] = (
        s["BigAl_NBA4_FinalHomeFavRevenge"].eq(1) & ~(n("Prev_SU_Loss").eq(1) & n("Prev_ATS_Loss").eq(1))
    ).astype("int8")

    # NBA 5 - winning road team +10 vs defending champion in playoffs.
    s["BigAl_NBA5_PlayoffBigDogVsChamp_DataReady"] = ready("Is_Postseason", "WinPct_Prior_System", "Spread_Value", "Opponent_Is_Defending_Champion").astype("int8")
    s["BigAl_NBA5_PlayoffBigDogVsChamp"] = (
        is_nba & n("Is_Postseason").eq(1) & n("WinPct_Prior_System").gt(0.5) & n("Is_Home").eq(0) &
        n("Spread_Value").gt(10) & n("Opponent_Is_Defending_Champion").eq(1)
    ).astype("int8")
    s["BigAl_NBA5_ChampOffSUWin_Tightener"] = (
        s["BigAl_NBA5_PlayoffBigDogVsChamp"].eq(1) & n("Opp_Prev_SU_Win").eq(1)
    ).astype("int8")

    # NBA 6 - Finals Game 4 road team down 2-1, off road win, .625+, <=4-point favorite.
    s["BigAl_NBA6_FinalsGame4_DataReady"] = ready("Is_Finals", "Series_Game_Number", "Team_Series_Wins", "Opp_Series_Wins", "Prev_SU_Win", "Prev_Is_Home", "WinPct_Prior_System", "Spread_Value").astype("int8")
    s["BigAl_NBA6_FinalsGame4"] = (
        is_nba & n("Is_Finals").eq(1) & n("Series_Game_Number").eq(4) & n("Is_Home").eq(0) &
        n("Team_Series_Wins").eq(1) & n("Opp_Series_Wins").eq(2) & n("Prev_SU_Win").eq(1) &
        n("Prev_Is_Home").eq(0) & n("WinPct_Prior_System").ge(0.625) & n("Spread_Value").ge(-4)
    ).astype("int8")

    # NBA 7 - both teams would be eliminated with a loss => UNDER.
    s["BigAl_NBA7_TwoTeamEliminationUnder_DataReady"] = ready("Team_Eliminated_With_Loss", "Opponent_Eliminated_With_Loss").astype("int8")
    s["BigAl_NBA7_TwoTeamEliminationUnder"] = (
        is_nba & n("Team_Eliminated_With_Loss").eq(1) & n("Opponent_Eliminated_With_Loss").eq(1)
    ).astype("int8")

    # NBA 8 - published 3/17/24 regular-season revenge system.  Go against
    # the current favorite/PK that scored 145+ in winning the season's prior
    # meeting; this row is the revenge/play-on side.  Winning record is the
    # explicitly published tightener.
    s["BigAl_NBA8_Revenge145FadeFavorite_DataReady"] = ready(
        "Spread_Value", "Season_H2H_Last_SU_Win_Prior", "Season_H2H_Last_Points_Against_Prior"
    ).astype("int8")
    s["BigAl_NBA8_Revenge145FadeFavorite"] = (
        is_nba & _regular_only & n("Spread_Value").ge(0) &
        n("Season_H2H_Last_SU_Win_Prior").lt(0.5) &
        n("Season_H2H_Last_Points_Against_Prior").ge(145)
    ).astype("int8")
    s["BigAl_NBA8_WinningRecord_Tightener"] = (
        s["BigAl_NBA8_Revenge145FadeFavorite"].eq(1) & n("WinPct_Prior_System").gt(0.500)
    ).astype("int8")

    # NCAAB - dog/PK off two SU+ATS losses by >20; opponent not off two losses.
    s["BigAl_CBB1_UglyDog20Losses_DataReady"] = ready(
        "Spread_Value", "Prev_SU_Margin", "Prev_ATS_Cover_Margin", "Prev2_SU_Margin", "Prev2_ATS_Cover_Margin",
        "Opp_Prev_SU_Loss", "Opp_Prev2_SU_Loss"
    ).astype("int8")
    s["BigAl_CBB1_UglyDog20Losses"] = (
        is_ncaab & n("Spread_Value").ge(0) &
        n("Prev_SU_Margin").lt(-20) & n("Prev_ATS_Cover_Margin").lt(-20) &
        n("Prev2_SU_Margin").lt(-20) & n("Prev2_ATS_Cover_Margin").lt(-20) &
        ~(n("Opp_Prev_SU_Loss").eq(1) & n("Opp_Prev2_SU_Loss").eq(1))
    ).astype("int8")
    s["BigAl_CBB1_ThreeLoss_Tightener"] = (
        s["BigAl_CBB1_UglyDog20Losses"].eq(1) & n("Prev3_SU_Margin").lt(-20) & n("Prev3_ATS_Cover_Margin").lt(-20)
    ).astype("int8")

    # NCAAB 2 - fade a favorite laying 6+ immediately after a SU loss when it
    # entered that loss on a 10+ game winning streak; play-on opponent must NOT
    # be off a combined SU + ATS win.  Public Big Al system, regular season only.
    s["BigAl_CBB2_Fade10WinStreakFavorite_DataReady"] = ready(
        "Is_Regular_Season", "Spread_Value", "Opp_Prev_SU_Loss",
        "Opp_SU_Win_Streak_Entering_Previous_Game", "Prev_SU_Win", "Prev_ATS_Win"
    ).astype("int8")
    s["BigAl_CBB2_Fade10WinStreakFavorite"] = (
        is_ncaab & n("Is_Regular_Season").eq(1) & n("Spread_Value").ge(6) &
        n("Opp_Prev_SU_Loss").eq(1) & n("Opp_SU_Win_Streak_Entering_Previous_Game").ge(10) &
        ~(n("Prev_SU_Win").eq(1) & n("Prev_ATS_Win").eq(1))
    ).astype("int8")

    # NCAAB 3 - winning home team in regular season seeking revenge for a 27+
    # point loss in an earlier meeting. Tightener: dog >2 and off a SU loss.
    s["BigAl_CBB3_HomeRevenge27_DataReady"] = ready(
        "Is_Regular_Season", "Is_Home", "WinPct_Prior_System", "H2H_Last_Loss_Margin"
    ).astype("int8")
    s["BigAl_CBB3_HomeRevenge27"] = (
        is_ncaab & n("Is_Regular_Season").eq(1) & n("Is_Home").eq(1) &
        n("WinPct_Prior_System").gt(0.500) & n("H2H_Last_Loss_Margin").le(-27)
    ).astype("int8")
    s["BigAl_CBB3_DogOffLoss_Tightener"] = (
        s["BigAl_CBB3_HomeRevenge27"].eq(1) & n("Spread_Value").gt(2) & n("Prev_SU_Loss").eq(1)
    ).astype("int8")

    # CFL 1 - second meeting after 63+ first meeting => UNDER; total >51 tightener.
    s["BigAl_CFL1_SecondMeetingUnder_DataReady"] = ready("Season_H2H_Meeting_Number", "First_Meeting_Actual_Total_Prior").astype("int8")
    s["BigAl_CFL1_SecondMeetingUnder"] = (
        is_cfl & n("Season_H2H_Meeting_Number").eq(2) & n("First_Meeting_Actual_Total_Prior").ge(63)
    ).astype("int8")
    s["BigAl_CFL1_TotalAbove51_Tightener"] = (
        s["BigAl_CFL1_SecondMeetingUnder"].eq(1) & n("Current_Total").gt(51)
    ).astype("int8")

    # CFL 2 - fade elite dog >3 after Game 7; flag play-on opponent.
    s["BigAl_CFL2_EliteDogFade_DataReady"] = ready("Opp_Team_Game_Number", "Opp_WinPct_Prior_System", "Opp_Spread_Value").astype("int8")
    s["BigAl_CFL2_EliteDogFade"] = (
        is_cfl & n("Opp_Team_Game_Number").ge(7) & n("Opp_WinPct_Prior_System").ge(0.820) & n("Opp_Spread_Value").gt(3)
    ).astype("int8")

    # CFL 3 - disclosed 8/20/26 situational system: in the season's third
    # meeting, play the away underdog after it lost the first two meetings.
    s["BigAl_CFL3_ThirdMeetingAwayDogLostFirstTwo_DataReady"] = ready(
        "Season_H2H_Meeting_Number", "Is_Home", "Spread_Value", "Season_H2H_Consecutive_Losses_Prior"
    ).astype("int8")
    s["BigAl_CFL3_ThirdMeetingAwayDogLostFirstTwo"] = (
        is_cfl & _regular_only & n("Season_H2H_Meeting_Number").eq(3) &
        n("Is_Home").eq(0) & n("Spread_Value").gt(0) &
        n("Season_H2H_Consecutive_Losses_Prior").ge(2)
    ).astype("int8")

    # ------------------------------------------------------------------
    # Big Al readiness + partial-match layer.
    # DataReady is explicitly sport-gated and requires every input used by the
    # exact rule. Match_Ratio is leakage-safe: it measures how much of the
    # published setup is present BEFORE the game, without using the result.
    # ------------------------------------------------------------------
    _bigal_specs = {
        "BigAl_NFL1_Week1FadePlayoffTeam": (is_nfl, ["Is_Regular_Season", "Team_Prior_Season_Playoff", "Opponent_Prior_Season_Playoff"]),
        "BigAl_NFL2_LateSeasonHomeDog": (is_nfl, ["Final_Two_Regular_Season", "Is_Home", "Spread_Value", "SU_Loss_Streak_Prior", "Opp_WinPct_Prior_System"]),
        "BigAl_NFL3_PlayoffHighScoreFade": (is_nfl, ["Is_Postseason", "Opp_Is_Home", "Opp_Prev_SU_Win", "Opp_Prev_Points_For", "Prev_Points_For"]),
        "BigAl_NFL4_PreseasonContrarianMove": (is_nfl, ["Is_Preseason", "Spread_Value", "Opening_Spread"]),
        "BigAl_NFL5_PreseasonLowOffenseOver": (is_nfl, ["Is_Preseason", "Avg_Points_For_Prior", "Opp_Avg_Points_For_Prior"]),
        "BigAl_CF1_Week2Home42Win": (is_ncaaf, ["Team_Game_Number", "Is_Home", "Prev_SU_Win", "Prev_Points_For", "Is_Conference_Game", _cf1_opp_revenge_field]),
        "BigAl_CF2_LateSeasonRevengeDog": (is_ncaaf, ["Is_Regular_Season", "Team_Game_Number", "Revenge_Flag_Current", "Spread_Value", "Prev_Points_For"]),
        "BigAl_CF3_Fade19PlusFavoriteUpsetLoss": (is_ncaaf, ["Is_Regular_Season", "Opp_Prev_Spread_Value", "Opp_Prev_SU_Loss"]),
        "BigAl_NBA1_B2BRematchRoadDog": (is_nba, ["Is_Regular_Season", "Immediate_Rematch_Flag", "Is_Home", "Spread_Value", "Prev_SU_Loss", "Prev_ATS_Loss"]),
        "BigAl_NBA2_ThreeMassiveCovers": (is_nba, ["Is_Home", "Prev_ATS_Cover_Margin", "Prev2_ATS_Cover_Margin", "Prev3_ATS_Cover_Margin"]),
        "BigAl_NBA3_FadeHomeAfterChampUpset": (is_nba, ["Opp_Is_Home", "Opp_Prev_SU_Win", "Opp_Prev_Is_Road_Dog_9Plus", "Opp_Prev_Opponent_Is_Defending_Champion"]),
        "BigAl_NBA4_FinalHomeFavRevenge": (is_nba, ["Is_Regular_Season", "Is_Final_Home_Game", "Is_Home", "Spread_Value", "Revenge_Flag_Current"]),
        "BigAl_NBA5_PlayoffBigDogVsChamp": (is_nba, ["Is_Postseason", "WinPct_Prior_System", "Is_Home", "Spread_Value", "Opponent_Is_Defending_Champion"]),
        "BigAl_NBA6_FinalsGame4": (is_nba, ["Is_Finals", "Series_Game_Number", "Team_Series_Wins", "Opp_Series_Wins", "Is_Home", "Prev_SU_Win", "Prev_Is_Home", "WinPct_Prior_System", "Spread_Value"]),
        "BigAl_NBA7_TwoTeamEliminationUnder": (is_nba, ["Team_Eliminated_With_Loss", "Opponent_Eliminated_With_Loss"]),
        "BigAl_NBA8_Revenge145FadeFavorite": (is_nba, ["Spread_Value", "Season_H2H_Last_SU_Win_Prior", "Season_H2H_Last_Points_Against_Prior"]),
        "BigAl_CBB1_UglyDog20Losses": (is_ncaab, ["Spread_Value", "Prev_SU_Margin", "Prev_ATS_Cover_Margin", "Prev2_SU_Margin", "Prev2_ATS_Cover_Margin", "Opp_Prev_SU_Loss", "Opp_Prev2_SU_Loss"]),
        "BigAl_CBB2_Fade10WinStreakFavorite": (is_ncaab, ["Is_Regular_Season", "Spread_Value", "Opp_Prev_SU_Loss", "Opp_SU_Win_Streak_Entering_Previous_Game", "Prev_SU_Win", "Prev_ATS_Win"]),
        "BigAl_CBB3_HomeRevenge27": (is_ncaab, ["Is_Regular_Season", "Is_Home", "WinPct_Prior_System", "H2H_Last_Loss_Margin"]),
        "BigAl_CFL1_SecondMeetingUnder": (is_cfl, ["Season_H2H_Meeting_Number", "First_Meeting_Actual_Total_Prior"]),
        "BigAl_CFL2_EliteDogFade": (is_cfl, ["Opp_Team_Game_Number", "Opp_WinPct_Prior_System", "Opp_Spread_Value"]),
        "BigAl_CFL3_ThirdMeetingAwayDogLostFirstTwo": (is_cfl, ["Season_H2H_Meeting_Number", "Is_Home", "Spread_Value", "Season_H2H_Consecutive_Losses_Prior"]),
    }
    for _name, (_sport_mask, _reqs) in _bigal_specs.items():
        s[_name + "_DataReady"] = (_sport_mask & ready(*_reqs)).astype("int8")
    s["BigAl_NFL1_Week1FadePlayoffTeam_DataReady"] = (
        is_nfl & ready("Is_Regular_Season", "Team_Prior_Season_Playoff", "Opponent_Prior_Season_Playoff") &
        (n("Week_Number").notna() | n("Team_Game_Number").notna())
    ).astype("int8")

    def _set_bigal_match(name, sport_mask, conditions):
        dr = pd.to_numeric(s.get(name + "_DataReady"), errors="coerce").fillna(0).eq(1)
        vals = []
        for cond in conditions:
            vals.append(pd.Series(cond, index=s.index).astype(float))
        ratio = pd.concat(vals, axis=1).mean(axis=1) if vals else pd.Series(np.nan, index=s.index)
        s[name + "_Match_Ratio"] = ratio.where(sport_mask & dr, np.nan).astype("float32")

    _set_bigal_match("BigAl_NFL1_Week1FadePlayoffTeam", is_nfl, [
        n("Is_Regular_Season").eq(1), _nfl_week1,
        n("Team_Prior_Season_Playoff").eq(0), n("Opponent_Prior_Season_Playoff").eq(1),
    ])
    _set_bigal_match("BigAl_NFL2_LateSeasonHomeDog", is_nfl, [
        n("Final_Two_Regular_Season").eq(1), n("Is_Home").eq(1), n("Spread_Value").gt(0),
        n("SU_Loss_Streak_Prior").ge(2), n("Opp_WinPct_Prior_System").le(0.500),
    ])
    _set_bigal_match("BigAl_NFL3_PlayoffHighScoreFade", is_nfl, [
        n("Is_Postseason").eq(1), n("Opp_Is_Home").eq(0), n("Opp_Prev_SU_Win").eq(1),
        n("Opp_Prev_Points_For").ge(35), n("Prev_Points_For").lt(35),
    ])
    _set_bigal_match("BigAl_NFL4_PreseasonContrarianMove", is_nfl, [
        n("Is_Preseason").eq(1), (n("Spread_Value") - n("Opening_Spread")).ge(1.5),
    ])
    _set_bigal_match("BigAl_NFL5_PreseasonLowOffenseOver", is_nfl, [
        n("Is_Preseason").eq(1), low_pair,
    ])
    _set_bigal_match("BigAl_CF1_Week2Home42Win", is_ncaaf, [
        n("Team_Game_Number").eq(2), n("Is_Home").eq(1), n("Prev_SU_Win").eq(1),
        n("Prev_Points_For").gt(42), n("Is_Conference_Game").eq(0), n(_cf1_opp_revenge_field).eq(0),
    ])
    _set_bigal_match("BigAl_CF2_LateSeasonRevengeDog", is_ncaaf, [
        n("Is_Regular_Season").eq(1), n("Team_Game_Number").ge(9), n("Revenge_Flag_Current").eq(1),
        n("Spread_Value").gt(0), n("Prev_Points_For").gt(50),
    ])
    _set_bigal_match("BigAl_CF3_Fade19PlusFavoriteUpsetLoss", is_ncaaf, [
        n("Is_Regular_Season").eq(1), n("Opp_Prev_Spread_Value").le(-19.0), n("Opp_Prev_SU_Loss").eq(1),
    ])
    _set_bigal_match("BigAl_NBA1_B2BRematchRoadDog", is_nba, [
        n("Is_Regular_Season").eq(1), n("Immediate_Rematch_Flag").eq(1), n("Is_Home").eq(0),
        n("Spread_Value").ge(10), n("Prev_SU_Loss").eq(1), n("Prev_ATS_Loss").eq(1),
    ])
    _set_bigal_match("BigAl_NBA2_ThreeMassiveCovers", is_nba, [
        n("Is_Home").eq(1), n("Prev_ATS_Cover_Margin").ge(16),
        n("Prev2_ATS_Cover_Margin").ge(16), n("Prev3_ATS_Cover_Margin").ge(16),
    ])
    _set_bigal_match("BigAl_NBA3_FadeHomeAfterChampUpset", is_nba, [
        n("Opp_Is_Home").eq(1), n("Opp_Prev_SU_Win").eq(1),
        n("Opp_Prev_Is_Road_Dog_9Plus").eq(1), n("Opp_Prev_Opponent_Is_Defending_Champion").eq(1),
    ])
    _set_bigal_match("BigAl_NBA4_FinalHomeFavRevenge", is_nba, [
        n("Is_Regular_Season").eq(1), n("Is_Final_Home_Game").eq(1), n("Is_Home").eq(1),
        n("Spread_Value").lt(-5), n("Revenge_Flag_Current").eq(1),
    ])
    _set_bigal_match("BigAl_NBA5_PlayoffBigDogVsChamp", is_nba, [
        n("Is_Postseason").eq(1), n("WinPct_Prior_System").gt(0.5), n("Is_Home").eq(0),
        n("Spread_Value").gt(10), n("Opponent_Is_Defending_Champion").eq(1),
    ])
    _set_bigal_match("BigAl_NBA6_FinalsGame4", is_nba, [
        n("Is_Finals").eq(1), n("Series_Game_Number").eq(4), n("Is_Home").eq(0),
        n("Team_Series_Wins").eq(1), n("Opp_Series_Wins").eq(2), n("Prev_SU_Win").eq(1),
        n("Prev_Is_Home").eq(0), n("WinPct_Prior_System").ge(0.625), n("Spread_Value").ge(-4),
    ])
    _set_bigal_match("BigAl_NBA7_TwoTeamEliminationUnder", is_nba, [
        n("Team_Eliminated_With_Loss").eq(1), n("Opponent_Eliminated_With_Loss").eq(1),
    ])
    _set_bigal_match("BigAl_NBA8_Revenge145FadeFavorite", is_nba, [
        _regular_only, n("Spread_Value").ge(0),
        n("Season_H2H_Last_SU_Win_Prior").lt(0.5),
        n("Season_H2H_Last_Points_Against_Prior").ge(145),
    ])
    _set_bigal_match("BigAl_CBB1_UglyDog20Losses", is_ncaab, [
        n("Spread_Value").ge(0), n("Prev_SU_Margin").lt(-20), n("Prev_ATS_Cover_Margin").lt(-20),
        n("Prev2_SU_Margin").lt(-20), n("Prev2_ATS_Cover_Margin").lt(-20),
        ~(n("Opp_Prev_SU_Loss").eq(1) & n("Opp_Prev2_SU_Loss").eq(1)),
    ])
    _set_bigal_match("BigAl_CBB2_Fade10WinStreakFavorite", is_ncaab, [
        n("Is_Regular_Season").eq(1), n("Spread_Value").ge(6), n("Opp_Prev_SU_Loss").eq(1),
        n("Opp_SU_Win_Streak_Entering_Previous_Game").ge(10),
        ~(n("Prev_SU_Win").eq(1) & n("Prev_ATS_Win").eq(1)),
    ])
    _set_bigal_match("BigAl_CBB3_HomeRevenge27", is_ncaab, [
        n("Is_Regular_Season").eq(1), n("Is_Home").eq(1), n("WinPct_Prior_System").gt(0.500),
        n("H2H_Last_Loss_Margin").le(-27),
    ])
    _set_bigal_match("BigAl_CFL1_SecondMeetingUnder", is_cfl, [
        n("Season_H2H_Meeting_Number").eq(2), n("First_Meeting_Actual_Total_Prior").ge(63),
    ])
    _set_bigal_match("BigAl_CFL2_EliteDogFade", is_cfl, [
        n("Opp_Team_Game_Number").ge(7), n("Opp_WinPct_Prior_System").ge(0.820), n("Opp_Spread_Value").gt(3),
    ])
    _set_bigal_match("BigAl_CFL3_ThirdMeetingAwayDogLostFirstTwo", is_cfl, [
        _regular_only, n("Season_H2H_Meeting_Number").eq(3), n("Is_Home").eq(0),
        n("Spread_Value").gt(0), n("Season_H2H_Consecutive_Losses_Prior").ge(2),
    ])

    # Signed total-system direction for the canonical Over training row:
    # +1 = Big Al says OVER; -1 = Big Al says UNDER.
    # Regular-season-only total direction. Preseason/postseason systems are
    # deliberately excluded so retired context cannot leak into new artifacts.
    s["BigAl_Total_System_Signed"] = (
        -s["BigAl_CFL1_SecondMeetingUnder"].astype(float)
    ).astype("float32")

    # ------------------------------------------------------------------
    # Big Al DB-supported ENHANCERS.
    #
    # SYSTEM     = exact published/recoverable mechanical formula.
    # TIGHTENER  = explicit published additional condition.
    # ENHANCER   = a broader, DB-computable ingredient/proxy supported by
    #              Big Al's disclosed handicapping logic.  Enhancers NEVER
    #              increment BigAl_System_Count/System_Signal_Count.
    #
    # No preseason/postseason enhancer is permitted here.
    # ------------------------------------------------------------------

    # MLB ALL Access proxy: recent team form materially better than season form.
    # The source discussion used pitcher ERA/venue history, which we do not have.
    # This therefore captures only the database-supported recent-vs-season idea.
    _mlb_recent_delta = n("BigAl_MLB_Recent_vs_Season_WinPct_Delta")
    s["BigAl_MLB_Enhancer_RecentFormAboveSeason"] = (
        is_mlb & _regular_only
        & _mlb_recent_delta.notna()
        & _mlb_recent_delta.gt(0)
    ).astype("int8")
    s["BigAl_MLB_Enhancer_RecentFormFavorite"] = (
        s["BigAl_MLB_Enhancer_RecentFormAboveSeason"].eq(1)
        & n("Is_ML_Favorite").eq(1)
    ).astype("int8")

    # Ingredient-level enhancers behind existing exact Big Al systems.
    # They let AutoFS learn whether the broader situation has value even when
    # every exact system condition is not present.
    s["BigAl_NFL_Enhancer_LateHomeDog"] = (
        is_nfl & _regular_only
        & n("Final_Two_Regular_Season").eq(1)
        & n("Is_Home").eq(1)
        & n("Spread_Value").gt(0)
    ).astype("int8")

    # Published 12/26/2022 database ingredient: next-to-last regular-season week,
    # very poor team (<= .250 prior SU win pct) off a SU win.  Exact week metadata
    # is required; do not approximate this with team-game number.
    _nfl_penultimate_exact = (
        n("Week_Number").notna()
        & n("Regular_Season_Final_Week").notna()
        & n("Week_Number").eq(n("Regular_Season_Final_Week") - 1)
    )
    s["BigAl_NFL_Enhancer_PenultimateBadTeamOffWin"] = (
        is_nfl & _regular_only & _nfl_penultimate_exact
        & n("WinPct_Prior_System").le(0.250)
        & n("Prev_SU_Win").eq(1)
    ).astype("int8")

    s["BigAl_CF_Enhancer_RevengeDog"] = (
        is_ncaaf & _regular_only
        & n("Revenge_Flag_Current").eq(1)
        & n("Spread_Value").gt(0)
    ).astype("int8")

    s["BigAl_NBA_Enhancer_ImmediateRematchDog"] = (
        is_nba & _regular_only
        & n("Immediate_Rematch_Flag").eq(1)
        & n("Spread_Value").gt(0)
    ).astype("int8")

    s["BigAl_CBB_Enhancer_HomeRevengeWinning"] = (
        is_ncaab & _regular_only
        & n("Is_Home").eq(1)
        & n("Revenge_Flag_Current").eq(1)
        & n("WinPct_Prior_System").gt(0.500)
    ).astype("int8")

    # WNBA public-selection disclosure (8/19/26): winning home teams in
    # double-revenge; the home-underdog form was the stronger subset.
    s["BigAl_WNBA_Enhancer_WinningHomeDoubleRevenge"] = (
        is_wnba & _regular_only & n("Is_Home").eq(1) &
        n("WinPct_Prior_System").gt(0.500) &
        n("Season_H2H_Consecutive_Losses_Prior").ge(2)
    ).astype("int8")
    s["BigAl_WNBA_Enhancer_WinningHomeDoubleRevengeDog"] = (
        s["BigAl_WNBA_Enhancer_WinningHomeDoubleRevenge"].eq(1) & n("Spread_Value").gt(0)
    ).astype("int8")

    # CFL public-selection disclosure (8/20/26): winless revenge-minded
    # teams were strongest as underdogs of +9 or more.
    s["BigAl_CFL_Enhancer_WinlessRevengeBigDog"] = (
        is_cfl & _regular_only & n("WinPct_Prior_System").eq(0) &
        n("Revenge_Flag_Current").eq(1) & n("Spread_Value").ge(9)
    ).astype("int8")

    _bigal_enhancer_flags = [c for c in BIGAL_ENHANCER_COLS if c in s.columns]
    s["BigAl_Enhancer_Count"] = flag_sum(_bigal_enhancer_flags, "int16")
    s["BigAl_Enhancer_Active"] = (pd.to_numeric(s["BigAl_Enhancer_Count"], errors="coerce").fillna(0) > 0).astype("int8")

    # ------------------------------------------------------------------
    # Aggregate counts + human-readable audit string.
    # ------------------------------------------------------------------
    pathi_signal_cols = [c for c in PATHI_EXACT_SIGNAL_COLS if c in s.columns]
    bigal_base_cols = [
        "BigAl_NFL1_Week1FadePlayoffTeam", "BigAl_NFL2_LateSeasonHomeDog", "BigAl_NFL3_PlayoffHighScoreFade",
        "BigAl_NFL4_PreseasonContrarianMove", "BigAl_NFL5_PreseasonLowOffenseOver",
        "BigAl_CF1_Week2Home42Win", "BigAl_CF2_LateSeasonRevengeDog", "BigAl_CF3_Fade19PlusFavoriteUpsetLoss",
        "BigAl_NBA1_B2BRematchRoadDog", "BigAl_NBA2_ThreeMassiveCovers", "BigAl_NBA3_FadeHomeAfterChampUpset",
        "BigAl_NBA4_FinalHomeFavRevenge", "BigAl_NBA5_PlayoffBigDogVsChamp", "BigAl_NBA6_FinalsGame4",
        "BigAl_NBA7_TwoTeamEliminationUnder", "BigAl_NBA8_Revenge145FadeFavorite", "BigAl_CBB1_UglyDog20Losses",
        "BigAl_CBB2_Fade10WinStreakFavorite", "BigAl_CBB3_HomeRevenge27",
        "BigAl_CFL1_SecondMeetingUnder", "BigAl_CFL2_EliteDogFade",
        "BigAl_CFL3_ThirdMeetingAwayDogLostFirstTwo",
    ]
    bigal_base_cols = [c for c in bigal_base_cols if not _is_retired_bigal_feature_name(c)]
    tight_cols = [
        c for c in s.columns
        if c.startswith("BigAl_")
        and c.endswith("_Tightener")
        and not _is_retired_bigal_feature_name(c)
    ]
    s["Pathi_System_Count"] = flag_sum(pathi_signal_cols, "int16")
    s["BigAl_System_Count"] = flag_sum(bigal_base_cols, "int16")
    s["BigAl_Tightener_Count"] = flag_sum(tight_cols, "int16")
    s["System_Signal_Count"] = flag_sum(
        ["Pathi_System_Count", "BigAl_System_Count", "BigAl_Tightener_Count"], "int16"
    )
    # BigAl_Enhancer_Count is intentionally excluded: enhancer != exact system signal.

    # Regular-season Big Al market family indicators.  Aggregate features are
    # intentionally not duplicates of the component systems; they identify the
    # active recommendation family for the learned/meta layers.
    _ba_total_base_names = [c for c in ["BigAl_CFL1_SecondMeetingUnder"] if c in s.columns]
    _ba_spread_base_names = [c for c in bigal_base_cols if c not in _ba_total_base_names and c in s.columns]
    _ba_total_tight_names = [c for c in tight_cols if c.startswith("BigAl_CFL1_")]
    _ba_spread_tight_names = [c for c in tight_cols if c not in _ba_total_tight_names]
    s["BigAl_Spread_System_Count"] = flag_sum(_ba_spread_base_names, "int16")
    s["BigAl_Total_System_Count"] = flag_sum(_ba_total_base_names, "int16")
    s["BigAl_Spread_Tightener_Count"] = flag_sum(_ba_spread_tight_names, "int16")
    s["BigAl_Total_Tightener_Count"] = flag_sum(_ba_total_tight_names, "int16")
    s["BigAl_Spread_Active"] = (s["BigAl_Spread_System_Count"] > 0).astype("int8")
    s["BigAl_Total_Active"] = (s["BigAl_Total_System_Count"] > 0).astype("int8")
    _ba_signed_state = pd.to_numeric(s.get("BigAl_Total_System_Signed"), errors="coerce").fillna(0)
    s["BigAl_Total_Over_Active"] = (_ba_signed_state > 0).astype("int8")
    s["BigAl_Total_Under_Active"] = (_ba_signed_state < 0).astype("int8")

    label_map = {
        "Pathi_M1_DogThatWon": "PATHI M1 Dog That Won",
        "Pathi_M8_DogWon_BetterPrice": "PATHI M8 Better Price",
        "Pathi_M2_HomeDog": "PATHI M2 Home Dog",
        "Pathi_M3_Rule10_LosingStreak": "PATHI M3 Rule of 10",
        "Pathi_M3_Rule10_PlusMoney": "PATHI M3 +Money",
        "Pathi_M4_ExtendedWinStreakFade": "PATHI M4 Fade Hot Favorite",
        "Pathi_M5_TravelOffDayFreeze": "PATHI M5 Off-Day Freeze",
        "Pathi_M6_WeakTeamNewChalk_Screen": "PATHI M6 New Chalk Screen",
        "Pathi_M7_BadRoadFavoriteProfile": "PATHI M7 Bad Road Favorite",
        "Pathi_M9_Plus15_PlusMoney": "PATHI M9 +1.5 Plus Money",
        "Pathi_RoleFlip_DogToFavorite_Cancel": "PATHI CANCEL: Dog->Favorite",
        "BigAl_NFL1_Week1FadePlayoffTeam": "BIG AL NFL1 Week 1 Fade",
        "BigAl_NFL1_HomeTightener": "BIG AL NFL1 Home Tightener",
        "BigAl_NFL2_LateSeasonHomeDog": "BIG AL NFL2 Late Home Dog",
        "BigAl_NFL2_OppOffATSLoss_Tightener": "BIG AL NFL2 Tightener",
        "BigAl_NFL3_PlayoffHighScoreFade": "BIG AL NFL3 Playoff Fade",
        "BigAl_NFL4_PreseasonContrarianMove": "BIG AL NFL4 Preseason RLM",
        "BigAl_NFL5_PreseasonLowOffenseOver": "BIG AL NFL5 OVER",
        "BigAl_CF1_Week2Home42Win": "BIG AL CF1 Week 2",
        "BigAl_CF2_LateSeasonRevengeDog": "BIG AL CF2 Revenge Dog",
    "BigAl_CF3_Fade19PlusFavoriteUpsetLoss": "BIG AL CF3 Fade 19+ Fav Upset Loss",
        "BigAl_NBA1_B2BRematchRoadDog": "BIG AL NBA1 Rematch Dog",
        "BigAl_NBA1_PriorLoss25_Tightener": "BIG AL NBA1 25+ Tightener",
        "BigAl_NBA2_ThreeMassiveCovers": "BIG AL NBA2 3 Massive Covers",
        "BigAl_NBA3_FadeHomeAfterChampUpset": "BIG AL NBA3 Champ-Upset Fade",
        "BigAl_NBA4_FinalHomeFavRevenge": "BIG AL NBA4 Final Home Revenge",
        "BigAl_NBA5_PlayoffBigDogVsChamp": "BIG AL NBA5 Playoff Big Dog",
        "BigAl_NBA6_FinalsGame4": "BIG AL NBA6 Finals G4",
        "BigAl_NBA7_TwoTeamEliminationUnder": "BIG AL NBA7 UNDER",
        "BigAl_NBA8_Revenge145FadeFavorite": "BIG AL NBA8 Revenge 145+ Fade",
        "BigAl_NBA8_WinningRecord_Tightener": "BIG AL NBA8 Winning Record Tightener",
        "BigAl_CBB1_UglyDog20Losses": "BIG AL CBB1 Ugly Dog",
        "BigAl_CBB1_ThreeLoss_Tightener": "BIG AL CBB1 3-Loss Tightener",
        "BigAl_CBB2_Fade10WinStreakFavorite": "BIG AL CBB2 Fade 10-Win-Streak Favorite",
        "BigAl_CBB3_HomeRevenge27": "BIG AL CBB3 Home Revenge 27+",
        "BigAl_CBB3_DogOffLoss_Tightener": "BIG AL CBB3 Dog + Off Loss Tightener",
        "BigAl_CFL1_SecondMeetingUnder": "BIG AL CFL1 UNDER",
        "BigAl_CFL1_TotalAbove51_Tightener": "BIG AL CFL1 >51 Tightener",
        "BigAl_CFL2_EliteDogFade": "BIG AL CFL2 Fade Elite Dog",
        "BigAl_CFL3_ThirdMeetingAwayDogLostFirstTwo": "BIG AL CFL3 3rd Meeting Road Dog",
    }

    label_map = {k: v for k, v in label_map.items() if not _is_retired_bigal_feature_name(k)}

    def _labels(row):
        parts = [label for col, label in label_map.items() if col in row.index and pd.to_numeric(row[col], errors="coerce") == 1]
        return " | ".join(parts) if parts else "—"

    s["System_Signals_Text"] = s.apply(_labels, axis=1)
    # Per-game side-system convergence. A flag on this team is support; a flag on
    # the opponent is conflict. Tighteners/DataReady/total-only rules are excluded.
    side_flags = [c for c in (
        [x for x in pathi_signal_cols if x != "Pathi_RoadFavLost_StillFavorite_Screen"] +
        [x for x in bigal_base_cols if x not in {"BigAl_NFL5_PreseasonLowOffenseOver", "BigAl_NBA7_TwoTeamEliminationUnder", "BigAl_CFL1_SecondMeetingUnder"}]
    ) if c in s.columns]
    if side_flags:
        own=(s[side_flags].fillna(0)>0).sum(axis=1).astype(float)
        s["System_Side_Consensus_Count"]=own
        oppmap=s[["Sport","Game_Key","Team"]].copy(); oppmap["__opp_support"]=own.to_numpy()
        oppmap=oppmap.rename(columns={"Team":"Opponent"})
        tmp=s[["Sport","Game_Key","Opponent"]].merge(oppmap,on=["Sport","Game_Key","Opponent"],how="left")
        conflict=pd.to_numeric(tmp["__opp_support"],errors="coerce").fillna(0).to_numpy()
        s["System_Side_Conflict_Count"]=conflict
        s["System_Net_Signal"]=own.to_numpy()-conflict
        denom=own.to_numpy()+conflict
        _ratio=np.full(len(denom),np.nan,dtype=float)
        np.divide(own.to_numpy(dtype=float),denom,out=_ratio,where=np.asarray(denom)>0)
        s["System_Consensus_Ratio"]=_ratio
    else:
        for c in ("System_Side_Consensus_Count","System_Side_Conflict_Count","System_Net_Signal","System_Consensus_Ratio"):
            s[c]=0.0

    # Big-Al-only convergence, kept separate from Pathi so the meta/situation head
    # can learn whether Big Al is agreeing with or opposing the selected side.
    _bigal_side_bases = [
        c for c in bigal_base_cols
        if c not in {"BigAl_NFL5_PreseasonLowOffenseOver", "BigAl_NBA7_TwoTeamEliminationUnder", "BigAl_CFL1_SecondMeetingUnder"}
        and c in s.columns
    ]
    if _bigal_side_bases:
        _ba_own = (s[_bigal_side_bases].fillna(0) > 0).sum(axis=1).astype(float)
        _ba_map = s[["Sport", "Game_Key", "Team"]].copy()
        _ba_map["__bigal_opp_support"] = _ba_own.to_numpy()
        _ba_map = _ba_map.rename(columns={"Team": "Opponent"})
        _ba_tmp = s[["Sport", "Game_Key", "Opponent"]].merge(
            _ba_map, on=["Sport", "Game_Key", "Opponent"], how="left"
        )
        _ba_conflict = pd.to_numeric(_ba_tmp["__bigal_opp_support"], errors="coerce").fillna(0).to_numpy()
        s["BigAl_Side_Support_Count"] = _ba_own
        s["BigAl_Side_Conflict_Count"] = _ba_conflict
        s["BigAl_Side_Net_Signal"] = _ba_own.to_numpy() - _ba_conflict
        _ba_den = _ba_own.to_numpy() + _ba_conflict
        s["BigAl_Side_Consensus_Ratio"] = np.where(_ba_den > 0, _ba_own.to_numpy() / _ba_den, np.nan)
    else:
        for _c in ("BigAl_Side_Support_Count", "BigAl_Side_Conflict_Count", "BigAl_Side_Net_Signal", "BigAl_Side_Consensus_Ratio"):
            s[_c] = 0.0


    # ------------------------------------------------------------------
    # Living system reliability / decay (prior-only).
    # This evaluates the historical performance of rows where at least one
    # named Pathi/Big Al SIDE system supported the selected team.  H2H uses
    # SU outcome; spreads use ATS outcome.  Current/upcoming rows have no
    # result, so they inherit the state accumulated strictly before them.
    # ------------------------------------------------------------------
    _rel_cols = [
        "System_Reliability_Sample_Prior",
        "System_Reliability_LongTerm_HitRate_Prior",
        "System_Reliability_Recent50_HitRate_Prior",
        "System_Reliability_RecentVsLongTerm_Delta",
        "System_Reliability_Shrunk_HitRate_Prior",
        "System_Reliability_Stability_Score",
        "System_Reliability_GE25",
        "System_Reliability_GE50",
        "System_Reliability_GE100",
    ]
    for _c in _rel_cols:
        s[_c] = np.nan
    try:
        _mrel = s.get("Market", pd.Series("", index=s.index)).astype(str).map(_sys_norm_market)
        _su = pd.to_numeric(s.get("SU_Win", np.nan), errors="coerce")
        _ats = pd.to_numeric(s.get("ATS_Win", np.nan), errors="coerce")
        _target = pd.Series(np.nan, index=s.index, dtype="float64")
        _target.loc[_mrel.eq("h2h")] = _su.loc[_mrel.eq("h2h")]
        _target.loc[_mrel.eq("spreads")] = _ats.loc[_mrel.eq("spreads")]
        _active = pd.to_numeric(s.get("System_Side_Consensus_Count", 0), errors="coerce").fillna(0).gt(0)
        _tsrel = pd.to_datetime(s.get("Game_Start"), errors="coerce", utc=True)
        _rel = pd.DataFrame({
            "__idx": np.arange(len(s), dtype=np.int64),
            "Sport": s.get("Sport", "").astype(str).str.upper().str.strip(),
            "Market": _mrel,
            "Game_Start": _tsrel,
            "Target": _target,
            "Active": _active,
        }).sort_values(["Sport", "Market", "Game_Start", "__idx"], kind="mergesort")
        _out = {c: np.full(len(s), np.nan, dtype=np.float64) for c in _rel_cols}
        for (_sp, _mk), _g in _rel.groupby(["Sport", "Market"], sort=False, observed=True):
            _hist = []
            for _i, _tgt, _act in _g[["__idx", "Target", "Active"]].itertuples(index=False, name=None):
                _i = int(_i)
                _n = len(_hist)
                _long = float(np.mean(_hist)) if _n else np.nan
                _recent = float(np.mean(_hist[-50:])) if _n else np.nan
                # Beta(25,25) shrinkage toward 50%; small samples cannot look extreme.
                _wins = float(np.sum(_hist)) if _n else 0.0
                _shr = (_wins + 25.0) / (_n + 50.0)
                _stab = (1.0 - min(1.0, abs(_recent - _long) / 0.20)) if (_n and np.isfinite(_recent) and np.isfinite(_long)) else np.nan
                _out["System_Reliability_Sample_Prior"][_i] = float(_n)
                _out["System_Reliability_LongTerm_HitRate_Prior"][_i] = _long
                _out["System_Reliability_Recent50_HitRate_Prior"][_i] = _recent
                _out["System_Reliability_RecentVsLongTerm_Delta"][_i] = (_recent - _long) if (_n and np.isfinite(_recent) and np.isfinite(_long)) else np.nan
                _out["System_Reliability_Shrunk_HitRate_Prior"][_i] = _shr
                _out["System_Reliability_Stability_Score"][_i] = _stab
                _out["System_Reliability_GE25"][_i] = float(_n >= 25)
                _out["System_Reliability_GE50"][_i] = float(_n >= 50)
                _out["System_Reliability_GE100"][_i] = float(_n >= 100)
                if bool(_act) and np.isfinite(_tgt):
                    _hist.append(float(_tgt))
        for _c, _arr in _out.items():
            s[_c] = pd.Series(_arr, index=s.index, dtype="float32")
        for _c in ("System_Reliability_GE25", "System_Reliability_GE50", "System_Reliability_GE100"):
            s[_c] = pd.to_numeric(s[_c], errors="coerce").fillna(0).astype("int8")
    except Exception:
        # Feature engineering is fail-open; legacy system features remain usable.
        for _c in _rel_cols:
            if _c not in s.columns:
                s[_c] = np.nan

    return s

def attach_pathi_bigal_features_to_market_rows(df_rows: pd.DataFrame, state: pd.DataFrame) -> pd.DataFrame:
    """Broadcast team/game Pathi-BigAl state to book/outcome rows without row growth."""
    if df_rows is None or df_rows.empty:
        return df_rows.copy()
    if state is None or state.empty:
        return add_pathi_football_key_features(df_rows.copy())
    out = df_rows.copy()
    out["Sport"] = out.get("Sport", "").astype(str).str.upper().str.strip()
    out["Game_Key"] = out["Game_Key"].astype(str).str.lower().str.strip()
    out["Market"] = out["Market"].astype(str).map(_sys_norm_market)
    out["Outcome_Norm"] = out.get("Outcome", "").astype(str).str.lower().str.strip()
    out["Home_Team_Norm"] = out.get("Home_Team_Norm", out.get("Home_Team", "")).astype(str).str.lower().str.strip()
    out["Away_Team_Norm"] = out.get("Away_Team_Norm", out.get("Away_Team", "")).astype(str).str.lower().str.strip()
    is_tot = out["Market"].eq("totals")
    out["Team"] = np.where(
        is_tot,
        out["Home_Team_Norm"],
        np.where(out["Outcome_Norm"].eq("home"), out["Home_Team_Norm"],
                 np.where(out["Outcome_Norm"].eq("away"), out["Away_Team_Norm"], out["Outcome_Norm"]))
    )
    out["Team"] = pd.Series(out["Team"], index=out.index).astype(str).str.lower().str.strip()

    keep = ["Sport", "Game_Key", "Team"] + [
        c for c in state.columns
        if c not in {"Sport", "Game_Key", "Team", "Opponent", "Game_Start", "Home_Team_Norm", "Away_Team_Norm"}
        and (c.startswith("Pathi_") or c.startswith("BigAl_") or c.startswith("System_") or c in {
            "ML_Odds", "Opening_ML_Odds", "ML_Fair_Prob", "Opening_ML_Fair_Prob",
            "Is_ML_Dog", "Is_ML_Favorite", "Opening_Is_ML_Dog",
            "Spread_Value", "Opening_Spread", "Spread_Odds", "Current_Total", "Opening_Total",
            "SU_Win_Streak_Prior", "SU_Loss_Streak_Prior", "ATS_Win_Streak_Prior", "ATS_Loss_Streak_Prior",
            "WinPct_Prior_System", "Team_Game_Number", "Immediate_Rematch_Flag", "Season_H2H_Meeting_Number",
            "First_Meeting_Actual_Total_Prior", "Dog_Rate_Last10_Prior", "Road_Favorite_ROI_Prior",
            "Revenge_Flag_Current",
            "Days_Since_Last_Game_System", "Opp_Days_Since_Last_Game_System",
            "Games_Last_2_Days_System", "Opp_Games_Last_2_Days_System",
            "Games_Last_4_Days_System", "Opp_Games_Last_4_Days_System",
            "Games_Last_7_Days_System", "Opp_Games_Last_7_Days_System",
            "Is_B2B_System", "Opp_Is_B2B_System",
            "Is_3in4_System", "Opp_Is_3in4_System",
            "Had_Bye_Last_Game_System", "Opp_Had_Bye_Last_Game_System",
            "Opp_BigAl_Context_Had_Bye_Proxy",
            *PATHI_BIGAL_ADDITIONAL_MODEL_FEATURES,
        })
    ]
    stmap = state[keep].drop_duplicates(["Sport", "Game_Key", "Team"], keep="last")

    # The scoring/live view can already contain older Pathi/BigAl/System/Brain-adjacent
    # state columns. Never create stale *_x/*_y copies; the freshly rebuilt team-game
    # state is canonical and leakage-safe.
    _join_keys = {"Sport", "Game_Key", "Team"}
    _state_payload = [c for c in stmap.columns if c not in _join_keys]
    _overlap_payload = [c for c in _state_payload if c in out.columns]
    if _overlap_payload:
        out.drop(columns=_overlap_payload, inplace=True, errors="ignore")

    before = len(out)
    out = out.merge(stmap, on=["Sport", "Game_Key", "Team"], how="left", validate="many_to_one")
    if len(out) != before:
        raise RuntimeError(f"Pathi/BigAl merge changed row count {before} -> {len(out)}")

    # V11.5.4 schedule robustness: remap the opponent's canonical physical
    # team-game schedule state directly from STATE rather than relying only on
    # pre-mirrored Opp_* payloads.  This survives one-sided market slices and
    # prevents missing opponent state from being silently interpreted as zero.
    _sched_src_cols = [
        "Days_Since_Last_Game_System",
        "Games_Last_2_Days_System", "Games_Last_4_Days_System", "Games_Last_7_Days_System",
        "Is_B2B_System", "Is_3in4_System", "Had_Bye_Last_Game_System",
    ]
    _sched_src_cols = [c for c in _sched_src_cols if c in state.columns]
    if _sched_src_cols:
        _opp_sched = (
            state[["Sport", "Game_Key", "Team"] + _sched_src_cols]
            .drop_duplicates(["Sport", "Game_Key", "Team"], keep="last")
            .rename(columns={
                "Team": "__Schedule_Opponent",
                **{c: f"__opp_sched__{c}" for c in _sched_src_cols},
            })
        )
        _team_now = out["Team"].astype(str).str.lower().str.strip()
        _home_now = out["Home_Team_Norm"].astype(str).str.lower().str.strip()
        _away_now = out["Away_Team_Norm"].astype(str).str.lower().str.strip()
        out["__Schedule_Opponent"] = np.where(_team_now.eq(_home_now), _away_now, _home_now)
        _before_sched = len(out)
        out = out.merge(
            _opp_sched,
            on=["Sport", "Game_Key", "__Schedule_Opponent"],
            how="left",
            validate="many_to_one",
        )
        if len(out) != _before_sched:
            raise RuntimeError(
                f"Opponent schedule merge changed row count {_before_sched} -> {len(out)}"
            )
        for _c in _sched_src_cols:
            _dst = f"Opp_{_c}"
            _tmp = f"__opp_sched__{_c}"
            _newv = pd.to_numeric(out.get(_tmp), errors="coerce")
            if _dst in out.columns:
                _oldv = pd.to_numeric(out[_dst], errors="coerce")
                out[_dst] = _oldv.combine_first(_newv)
            else:
                out[_dst] = _newv
        out.drop(
            columns=["__Schedule_Opponent"] + [f"__opp_sched__{c}" for c in _sched_src_cols],
            inplace=True,
            errors="ignore",
        )

    # Keep each named system on the market it actually recommends. This avoids,
    # for example, feeding an MLB moneyline system into the run-line model or
    # displaying an UNDER system on a side row.
    _m = out["Market"].astype(str).map(_sys_norm_market)

    # Spread-role context is meaningful only for spread rows.  Generic
    # conference/division/week fields remain available to every market.
    _bigal_spread_context = [
        "BigAl_Context_Conference_Dog",
        "BigAl_Context_Conference_Favorite",
        "BigAl_Context_Conference_Pickem",
        "BigAl_Context_Conference_Home_Dog",
        "BigAl_Context_Conference_Home_Favorite",
        "BigAl_Context_Division_Dog",
        "BigAl_Context_Division_Favorite",
        "BigAl_Context_Division_Home_Dog",
        "BigAl_Context_Division_Home_Favorite",
        "BigAl_Context_NonConference_Dog",
        "BigAl_Context_NonConference_Favorite",
        "BigAl_Hoops_Revenge_Context_Active",
        "BigAl_Hoops_Revenge_LastMeeting_LossMargin",
        "BigAl_Hoops_Revenge_LastMeeting_Spread",
        "BigAl_Hoops_Revenge_LastMeeting_PointsAllowed",
        "BigAl_Hoops_Revenge_DaysSinceLastMeeting",
        "BigAl_Hoops_Revenge_WinPctGap_Prior",
        "BigAl_Hoops_Revenge_LastMeeting_SiteFlip",
        "BigAl_Hoops_Revenge_Context_DataReady",
    ]
    for _c in _bigal_spread_context:
        if _c in out.columns:
            out.loc[~_m.eq("spreads"), _c] = 0

    # DB-only Big Al enhancers are market-specific just like exact systems.
    _bigal_spread_enhancers = [
        "BigAl_NFL_Enhancer_LateHomeDog",
        "BigAl_NFL_Enhancer_PenultimateBadTeamOffWin",
        "BigAl_CF_Enhancer_RevengeDog",
        "BigAl_NBA_Enhancer_ImmediateRematchDog",
        "BigAl_CBB_Enhancer_HomeRevengeWinning",
        "BigAl_WNBA_Enhancer_WinningHomeDoubleRevenge",
        "BigAl_WNBA_Enhancer_WinningHomeDoubleRevengeDog",
        "BigAl_CFL_Enhancer_WinlessRevengeBigDog",
    ]
    _bigal_h2h_enhancers = [
        "BigAl_MLB_Recent5_SU_WinPct_Prior",
        "BigAl_MLB_Recent_vs_Season_WinPct_Delta",
        "BigAl_MLB_Enhancer_RecentFormAboveSeason",
        "BigAl_MLB_Enhancer_RecentFormFavorite",
    ]
    for _c in _bigal_spread_enhancers:
        if _c in out.columns:
            out.loc[~_m.eq("spreads"), _c] = 0
    for _c in _bigal_h2h_enhancers:
        if _c in out.columns:
            out.loc[~_m.eq("h2h"), _c] = 0

    _pathi_ml = [
        "Pathi_M1_DogThatWon", "Pathi_M8_DogWon_BetterPrice", "Pathi_M2_HomeDog",
        "Pathi_M3_Rule10_LosingStreak", "Pathi_M3_Rule10_PlusMoney",
        "Pathi_M4_ExtendedWinStreakFade", "Pathi_M5_TravelOffDayFreeze",
        "Pathi_M6_WeakTeamNewChalk_Screen", "Pathi_M7_BadRoadFavoriteProfile",
        "Pathi_RoadFavLost_StillFavorite_Screen", "Pathi_RoleFlip_DogToFavorite_Cancel",
    ]
    _pathi_spread = ["Pathi_M9_Plus15_PlusMoney", "Pathi_FB_Dog_TotalSpread_Gap_LE10"]
    _bigal_side = [
        "BigAl_NFL1_Week1FadePlayoffTeam", "BigAl_NFL1_HomeTightener",
        "BigAl_NFL2_LateSeasonHomeDog", "BigAl_NFL2_OppOffATSLoss_Tightener",
        "BigAl_NFL3_PlayoffHighScoreFade", "BigAl_NFL4_PreseasonContrarianMove",
        "BigAl_CF1_Week2Home42Win", "BigAl_CF2_LateSeasonRevengeDog", "BigAl_CF2_Away_Tightener", "BigAl_CF3_Fade19PlusFavoriteUpsetLoss",
        "BigAl_NBA1_B2BRematchRoadDog", "BigAl_NBA1_PriorLoss25_Tightener",
        "BigAl_NBA2_ThreeMassiveCovers", "BigAl_NBA3_FadeHomeAfterChampUpset",
        "BigAl_NBA3_WinPct572_Tightener", "BigAl_NBA4_FinalHomeFavRevenge",
        "BigAl_NBA4_NotOffSUATSLoss_Tightener", "BigAl_NBA5_PlayoffBigDogVsChamp",
        "BigAl_NBA5_ChampOffSUWin_Tightener", "BigAl_NBA6_FinalsGame4",
        "BigAl_NBA8_Revenge145FadeFavorite", "BigAl_NBA8_WinningRecord_Tightener",
        "BigAl_CBB1_UglyDog20Losses", "BigAl_CBB1_ThreeLoss_Tightener",
        "BigAl_CBB2_Fade10WinStreakFavorite",
        "BigAl_CBB3_HomeRevenge27", "BigAl_CBB3_DogOffLoss_Tightener",
        "BigAl_CFL2_EliteDogFade", "BigAl_CFL3_ThirdMeetingAwayDogLostFirstTwo",
    ]
    _bigal_total = [
        "BigAl_NFL5_PreseasonLowOffenseOver", "BigAl_NFL5_TotalUnder40_Tightener",
        "BigAl_NBA7_TwoTeamEliminationUnder",
        "BigAl_CFL1_SecondMeetingUnder", "BigAl_CFL1_TotalAbove51_Tightener",
        "BigAl_Total_System_Signed",
    ]

    for _c in _pathi_ml:
        if _c in out.columns:
            out.loc[~_m.eq("h2h"), _c] = 0
    for _c in _pathi_spread + _bigal_side:
        if _c in out.columns:
            out.loc[~_m.eq("spreads"), _c] = 0
    for _c in _bigal_total:
        if _c in out.columns:
            out.loc[~_m.eq("totals"), _c] = 0

    # Market-mask the ENTIRE named Big Al family, including DataReady and
    # Match_Ratio fields.  Previously those suffix features could cross from a
    # totals system into a spreads model (or vice versa).
    _bigal_side_prefixes = (
        "BigAl_NFL1_", "BigAl_NFL2_", "BigAl_NFL3_", "BigAl_NFL4_",
        "BigAl_CF1_", "BigAl_CF2_",
        "BigAl_NBA1_", "BigAl_NBA2_", "BigAl_NBA3_", "BigAl_NBA4_", "BigAl_NBA5_", "BigAl_NBA6_", "BigAl_NBA8_",
        "BigAl_CBB1_", "BigAl_CBB2_", "BigAl_CBB3_", "BigAl_CFL2_", "BigAl_CFL3_",
    )
    _bigal_total_prefixes = ("BigAl_NFL5_", "BigAl_NBA7_", "BigAl_CFL1_")
    for _c in [c for c in out.columns if str(c).startswith(_bigal_side_prefixes)]:
        out.loc[~_m.eq("spreads"), _c] = 0
    for _c in [c for c in out.columns if str(c).startswith(_bigal_total_prefixes)]:
        out.loc[~_m.eq("totals"), _c] = 0
    if "BigAl_Total_System_Signed" in out.columns:
        out.loc[~_m.eq("totals"), "BigAl_Total_System_Signed"] = 0

    _pathi_count = [c for c in (_pathi_ml + _pathi_spread) if c in out.columns and not c.endswith("Cancel")]
    _bigal_bases = [
        c for c in (_bigal_side + _bigal_total)
        if c in out.columns and not c.endswith("_Tightener") and c != "BigAl_Total_System_Signed"
        and not _is_retired_bigal_feature_name(c)
    ]
    _tight = [
        c for c in out.columns
        if c.startswith("BigAl_") and c.endswith("_Tightener")
        and not _is_retired_bigal_feature_name(c)
    ]
    out["Pathi_System_Count"] = out[_pathi_count].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).astype("int16") if _pathi_count else 0
    out["BigAl_System_Count"] = out[_bigal_bases].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).astype("int16") if _bigal_bases else 0
    out["BigAl_Tightener_Count"] = out[_tight].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).astype("int16") if _tight else 0
    out["System_Signal_Count"] = (out["Pathi_System_Count"] + out["BigAl_System_Count"] + out["BigAl_Tightener_Count"]).astype("int16")

    # Enhancers are intentionally tracked separately and never promoted to an
    # exact System_Signal_Count.
    _ba_enhancer_flags = [c for c in BIGAL_ENHANCER_COLS if c in out.columns]
    out["BigAl_Enhancer_Count"] = (
        out[_ba_enhancer_flags].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).astype("int16")
        if _ba_enhancer_flags else 0
    )
    out["BigAl_Enhancer_Active"] = (out["BigAl_Enhancer_Count"] > 0).astype("int8")

    # Explicit Big Al market-family indicators for model/UI auditability.
    _ba_spread_bases = [c for c in _bigal_side if c in out.columns and not c.endswith("_Tightener") and not _is_retired_bigal_feature_name(c)]
    _ba_total_bases = [c for c in _bigal_total if c in out.columns and not c.endswith("_Tightener") and c != "BigAl_Total_System_Signed" and not _is_retired_bigal_feature_name(c)]
    _ba_spread_tight = [c for c in _bigal_side if c in out.columns and c.endswith("_Tightener") and not _is_retired_bigal_feature_name(c)]
    _ba_total_tight = [c for c in _bigal_total if c in out.columns and c.endswith("_Tightener") and not _is_retired_bigal_feature_name(c)]
    out["BigAl_Spread_System_Count"] = out[_ba_spread_bases].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).astype("int16") if _ba_spread_bases else 0
    out["BigAl_Total_System_Count"] = out[_ba_total_bases].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).astype("int16") if _ba_total_bases else 0
    out["BigAl_Spread_Tightener_Count"] = out[_ba_spread_tight].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).astype("int16") if _ba_spread_tight else 0
    out["BigAl_Total_Tightener_Count"] = out[_ba_total_tight].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).astype("int16") if _ba_total_tight else 0
    out["BigAl_Spread_Active"] = (out["BigAl_Spread_System_Count"] > 0).astype("int8")
    out["BigAl_Total_Active"] = (out["BigAl_Total_System_Count"] > 0).astype("int8")
    _ba_signed = pd.to_numeric(out.get("BigAl_Total_System_Signed"), errors="coerce").fillna(0)
    out["BigAl_Total_Over_Active"] = (_ba_signed > 0).astype("int8")
    out["BigAl_Total_Under_Active"] = (_ba_signed < 0).astype("int8")

    _ba_ready_cols = [
        c for c in out.columns if c.startswith("BigAl_") and c.endswith("_DataReady")
        and not _is_retired_bigal_feature_name(c)
    ]
    _ba_ratio_cols = [
        c for c in out.columns if c.startswith("BigAl_") and c.endswith("_Match_Ratio")
        and not _is_retired_bigal_feature_name(c)
    ]
    out["BigAl_DataReady_Count"] = (
        out[_ba_ready_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).astype("int16")
        if _ba_ready_cols else 0
    )
    if _ba_ratio_cols:
        _ba_rat = out[_ba_ratio_cols].apply(pd.to_numeric, errors="coerce").replace(0.0, np.nan)
        out["BigAl_Max_Match_Ratio"] = _ba_rat.max(axis=1, skipna=True).astype("float32")
        out["BigAl_Mean_Match_Ratio"] = _ba_rat.mean(axis=1, skipna=True).astype("float32")
    else:
        out["BigAl_Max_Match_Ratio"] = np.nan
        out["BigAl_Mean_Match_Ratio"] = np.nan
    out["BigAl_Active_System_Count"] = out["BigAl_System_Count"].astype("int16")
    out["BigAl_Active_Tightener_Count"] = out["BigAl_Tightener_Count"].astype("int16")

    _labels = {
        "Pathi_M1_DogThatWon": "PATHI M1 Dog That Won",
        "Pathi_M8_DogWon_BetterPrice": "PATHI M8 Better Price",
        "Pathi_M2_HomeDog": "PATHI M2 Home Dog",
        "Pathi_M3_Rule10_LosingStreak": "PATHI M3 Rule of 10",
        "Pathi_M3_Rule10_PlusMoney": "PATHI M3 +Money",
        "Pathi_M4_ExtendedWinStreakFade": "PATHI M4 Fade Hot Favorite",
        "Pathi_M5_TravelOffDayFreeze": "PATHI M5 Off-Day Freeze",
        "Pathi_M6_WeakTeamNewChalk_Screen": "PATHI M6 New Chalk Screen",
        "Pathi_M7_BadRoadFavoriteProfile": "PATHI M7 Bad Road Favorite",
        "Pathi_M9_Plus15_PlusMoney": "PATHI M9 +1.5 Plus Money",
        "Pathi_RoleFlip_DogToFavorite_Cancel": "PATHI CANCEL Dog->Favorite",
        "BigAl_NFL1_Week1FadePlayoffTeam": "BIG AL NFL1 Week 1 Fade",
        "BigAl_NFL2_LateSeasonHomeDog": "BIG AL NFL2 Late Home Dog",
        "BigAl_NFL3_PlayoffHighScoreFade": "BIG AL NFL3 Playoff Fade",
        "BigAl_NFL4_PreseasonContrarianMove": "BIG AL NFL4 Preseason RLM",
        "BigAl_NFL5_PreseasonLowOffenseOver": "BIG AL NFL5 OVER",
        "BigAl_CF1_Week2Home42Win": "BIG AL CF1 Week 2",
        "BigAl_CF2_LateSeasonRevengeDog": "BIG AL CF2 Revenge Dog",
    "BigAl_CF3_Fade19PlusFavoriteUpsetLoss": "BIG AL CF3 Fade 19+ Fav Upset Loss",
        "BigAl_NBA1_B2BRematchRoadDog": "BIG AL NBA1 Rematch Dog",
        "BigAl_NBA2_ThreeMassiveCovers": "BIG AL NBA2 3 Massive Covers",
        "BigAl_NBA3_FadeHomeAfterChampUpset": "BIG AL NBA3 Champ-Upset Fade",
        "BigAl_NBA4_FinalHomeFavRevenge": "BIG AL NBA4 Final Home Revenge",
        "BigAl_NBA5_PlayoffBigDogVsChamp": "BIG AL NBA5 Playoff Big Dog",
        "BigAl_NBA6_FinalsGame4": "BIG AL NBA6 Finals G4",
        "BigAl_NBA7_TwoTeamEliminationUnder": "BIG AL NBA7 UNDER",
        "BigAl_NBA8_Revenge145FadeFavorite": "BIG AL NBA8 Revenge 145+ Fade",
        "BigAl_CBB1_UglyDog20Losses": "BIG AL CBB1 Ugly Dog",
        "BigAl_CBB2_Fade10WinStreakFavorite": "BIG AL CBB2 Fade 10-Win-Streak Favorite",
        "BigAl_CBB3_HomeRevenge27": "BIG AL CBB3 Home Revenge 27+",
        "BigAl_CFL1_SecondMeetingUnder": "BIG AL CFL1 UNDER",
        "BigAl_CFL2_EliteDogFade": "BIG AL CFL2 Fade Elite Dog",
        "BigAl_CFL3_ThirdMeetingAwayDogLostFirstTwo": "BIG AL CFL3 3rd Meeting Road Dog",
    }
    _tight_labels = {c: c.replace("BigAl_", "BIG AL ").replace("_", " ") for c in _tight}
    _labels.update(_tight_labels)
    def _row_labels(r):
        vals=[]
        for c,label in _labels.items():
            if c in r.index and pd.to_numeric(r[c], errors="coerce") == 1:
                vals.append(label)
        return " | ".join(vals) if vals else "—"
    out["System_Signals_Text"] = out.apply(_row_labels, axis=1)

    # Separate UI audit strings: Pathi and Big Al are never merged/double-counted.
    _pathi_ui_labels = {c: label.replace("PATHI ", "") for c, label in _labels.items() if c.startswith("Pathi_")}
    _bigal_ui_labels = {c: label.replace("BIG AL ", "") for c, label in _labels.items() if c.startswith("BigAl_") and not _is_retired_bigal_feature_name(c)}

    def _ui_active_text(r, family):
        if family == "pathi":
            vals = [lab for c, lab in _pathi_ui_labels.items() if c in r.index and pd.to_numeric(r[c], errors="coerce") == 1]
            return " | ".join(vals) if vals else "—"

        vals = [lab for c, lab in _bigal_ui_labels.items() if c in r.index and pd.to_numeric(r[c], errors="coerce") == 1]
        mk = _sys_norm_market(r.get("Market", ""))
        if vals:
            if mk == "totals":
                signed = pd.to_numeric(pd.Series([r.get("BigAl_Total_System_Signed", 0)]), errors="coerce").fillna(0).iloc[0]
                direction = "OVER" if signed > 0 else ("UNDER" if signed < 0 else "TOTAL")
                return f"TOTAL · {direction} · " + " | ".join(vals)
            if mk == "spreads":
                return "SPREAD SIGNAL · " + " | ".join(vals)
            return "BIG AL SIGNAL · " + " | ".join(vals)

        # No exact system/tightener: show DB-supported enhancer(s) next.
        # Enhancers are deliberately suppressed when an exact system fires so
        # a parent system and its broader ingredient are not visually doubled.
        _enhancer_ui_labels = {
            "BigAl_MLB_Enhancer_RecentFormFavorite": "Improving Form Favorite",
            "BigAl_MLB_Enhancer_RecentFormAboveSeason": "Recent Form > Season",
            "BigAl_NFL_Enhancer_LateHomeDog": "Late-Season Home Dog",
            "BigAl_NFL_Enhancer_PenultimateBadTeamOffWin": "Penultimate Bad Team off Win",
            "BigAl_CF_Enhancer_RevengeDog": "NCAAF Revenge Dog",
            "BigAl_NBA_Enhancer_ImmediateRematchDog": "Immediate-Rematch Dog",
            "BigAl_CBB_Enhancer_HomeRevengeWinning": "Winning Home Revenge",
            "BigAl_WNBA_Enhancer_WinningHomeDoubleRevengeDog": "WNBA Winning Home Double-Revenge Dog",
            "BigAl_WNBA_Enhancer_WinningHomeDoubleRevenge": "WNBA Winning Home Double-Revenge",
            "BigAl_CFL_Enhancer_WinlessRevengeBigDog": "CFL Winless Revenge +9 Dog",
        }
        enh = []
        for c, lab in _enhancer_ui_labels.items():
            if c in r.index and pd.to_numeric(r[c], errors="coerce") == 1 and lab not in enh:
                enh.append(lab)
            if len(enh) >= 2:
                break
        if enh:
            if mk == "h2h":
                return "ML ENHANCER · " + " | ".join(enh)
            if mk == "spreads":
                return "SPREAD ENHANCER · " + " | ".join(enh)
            if mk == "totals":
                return "TOTAL ENHANCER · " + " | ".join(enh)
            return "BIG AL ENHANCER · " + " | ".join(enh)

        # No exact system or enhancer: show a concise, non-duplicative context summary.
        context_priority = [
            ("BigAl_Hoops_Revenge_Context_Active", "Same-Season Revenge"),
            ("BigAl_Hoops_Revenge_LastMeeting_SiteFlip", "Revenge Site Flip"),
            ("BigAl_Context_Game2_NonConference_Home", "Game 2 Non-Conf Home"),
            ("BigAl_Context_Conference_Home_Dog", "Conference Home Dog"),
            ("BigAl_Context_Division_Home_Dog", "Division Home Dog"),
            ("BigAl_Context_Conference_Home_Favorite", "Conference Home Favorite"),
            ("BigAl_Context_Division_Home_Favorite", "Division Home Favorite"),
            ("BigAl_Context_Is_Division_Game", "Division Game"),
            ("BigAl_Context_Is_Conference_Game", "Conference Game"),
            ("BigAl_Context_Is_NonConference_Game", "Non-Conference"),
            ("BigAl_Context_Week_1", "Week 1"),
            ("BigAl_Context_Week_2", "Week 2"),
            ("BigAl_Context_Week_9_Plus", "Week 9+"),
            ("BigAl_Context_Had_Bye_Proxy", "Post-Bye"),
        ]
        ctx=[]
        for c, lab in context_priority:
            if c in r.index and pd.to_numeric(r[c], errors="coerce") == 1 and lab not in ctx:
                ctx.append(lab)
            if len(ctx) >= 3:
                break
        if not ctx:
            return "—"
        prefix = "TOTAL CONTEXT" if mk == "totals" else ("SPREAD CONTEXT" if mk == "spreads" else "CONTEXT")
        return prefix + " · " + " | ".join(ctx)

    out["Pathi_Active_Text"] = out.apply(lambda r: _ui_active_text(r, "pathi"), axis=1)
    out["BigAl_Active_Text"] = out.apply(lambda r: _ui_active_text(r, "bigal"), axis=1)
    out = add_pathi_football_key_features(out)
    return out

PATHI_EXACT_SIGNAL_COLS = (
    "Pathi_M1_DogThatWon", "Pathi_M8_DogWon_BetterPrice", "Pathi_M2_HomeDog",
    "Pathi_M3_Rule10_LosingStreak", "Pathi_M3_Rule10_PlusMoney",
    "Pathi_M4_ExtendedWinStreakFade", "Pathi_M5_TravelOffDayFreeze",
    "Pathi_M6_WeakTeamNewChalk_Screen", "Pathi_M7_BadRoadFavoriteProfile",
    "Pathi_M9_Plus15_PlusMoney", "Pathi_RoadFavLost_StillFavorite_Screen",
)

BIGAL_EXACT_SIGNAL_COLS = (
    "BigAl_NFL2_LateSeasonHomeDog",
    "BigAl_NFL4_PreseasonContrarianMove",
    "BigAl_NFL5_PreseasonLowOffenseOver",
    "BigAl_CF1_Week2Home42Win",
    "BigAl_CF2_LateSeasonRevengeDog",
    "BigAl_CF3_Fade19PlusFavoriteUpsetLoss",
    "BigAl_NBA1_B2BRematchRoadDog",
    "BigAl_NBA2_ThreeMassiveCovers",
    "BigAl_NBA8_Revenge145FadeFavorite",
    "BigAl_CBB1_UglyDog20Losses",
    "BigAl_CBB2_Fade10WinStreakFavorite",
    "BigAl_CBB3_HomeRevenge27",
    "BigAl_CFL1_SecondMeetingUnder",
    "BigAl_CFL2_EliteDogFade",
    "BigAl_CFL3_ThirdMeetingAwayDogLostFirstTwo",
)

BIGAL_ENHANCER_COLS = (
    "BigAl_MLB_Enhancer_RecentFormAboveSeason",
    "BigAl_MLB_Enhancer_RecentFormFavorite",
    "BigAl_NFL_Enhancer_LateHomeDog",
    "BigAl_NFL_Enhancer_PenultimateBadTeamOffWin",
    "BigAl_CF_Enhancer_RevengeDog",
    "BigAl_NBA_Enhancer_ImmediateRematchDog",
    "BigAl_CBB_Enhancer_HomeRevengeWinning",
    "BigAl_WNBA_Enhancer_WinningHomeDoubleRevenge",
    "BigAl_WNBA_Enhancer_WinningHomeDoubleRevengeDog",
    "BigAl_CFL_Enhancer_WinlessRevengeBigDog",
)

BIGAL_TIGHTENER_PARENT = {
    "BigAl_NFL2_OppOffATSLoss_Tightener": "BigAl_NFL2_LateSeasonHomeDog",
    "BigAl_NFL5_TotalUnder40_Tightener": "BigAl_NFL5_PreseasonLowOffenseOver",
    "BigAl_CF2_Away_Tightener": "BigAl_CF2_LateSeasonRevengeDog",
    "BigAl_NBA1_PriorLoss25_Tightener": "BigAl_NBA1_B2BRematchRoadDog",
    "BigAl_NBA3_WinPct572_Tightener": "BigAl_NBA3_FadeHomeAfterChampUpset",
    "BigAl_NBA4_NotOffSUATSLoss_Tightener": "BigAl_NBA4_FinalHomeFavRevenge",
    "BigAl_NBA5_ChampOffSUWin_Tightener": "BigAl_NBA5_PlayoffBigDogVsChamp",
    "BigAl_NBA8_WinningRecord_Tightener": "BigAl_NBA8_Revenge145FadeFavorite",
    "BigAl_CBB1_ThreeLoss_Tightener": "BigAl_CBB1_UglyDog20Losses",
    "BigAl_CBB3_DogOffLoss_Tightener": "BigAl_CBB3_HomeRevenge27",
    "BigAl_CFL1_TotalAbove51_Tightener": "BigAl_CFL1_SecondMeetingUnder",
}

PATHI_KEY_EVENT_COLS = (
    "Pathi_FB_Moved_Through_Key", "Pathi_FB_Crossed_Key_Toward_Team",
    "Pathi_FB_Crossed_Key_Away_From_Team", "Pathi_FB_Moved_Onto_Key",
    "Pathi_FB_Moved_Off_Key",
)

PATHI_ROLE_CONTEXT_COLS = (
    "Pathi_FB_On_Key_3", "Pathi_FB_On_Key_7", "Pathi_FB_On_Key_10", "Pathi_FB_On_Key_14",
    "Pathi_FB_Dog_Hook_Above_3", "Pathi_FB_Dog_Hook_Above_7", "Pathi_FB_Dog_Hook_Above_10",
    "Pathi_FB_Favorite_Below_Key_3", "Pathi_FB_Favorite_Below_Key_7", "Pathi_FB_Favorite_Below_Key_10",
    "Pathi_FB_Dog_Below_Key_3", "Pathi_FB_Dog_Below_Key_7",
    "Pathi_FB_Favorite_Laying_Hook_3", "Pathi_FB_Favorite_Laying_Hook_7",
    "Pathi_FB_Usually_Dog_Now_Favorite", "Pathi_FB_Usually_Favorite_Now_Dog",
    "Pathi_FB_Dog_TotalSpread_Gap_LE10",
)


# V55 fixed-recipe Power/SOS recovery. The frozen atom evaluator is untouched.
# Original CORE Challenger V2 numeric recipe, not a new discovery run.
V55_POWER_POWER_K=0.16
V55_POWER_POWER_MARGIN_CAP=35.0
V55_POWER_OFFSEASON_SHRINK=0.68
V55_POWER_CONF_K=0.08
V55_POWER_CONF_OFFSEASON_SHRINK=0.60
V55_POWER_RECIPE={'type': 'NUMERIC', 'name': 'POWER_SOS_CONTEXT', 'features': ['Context_Intercept', 'Expert_TeamPower', 'Expert_OppPower', 'Expert_PowerDiff', 'Expert_TeamSOS', 'Expert_OppSOS', 'Expert_SOSDiff', 'Expert_ConferenceMemberPowerDiff', 'Expert_CrossConferenceRatingDiff', 'Expert_TeamVsConference', 'Expert_OppVsConference', 'Expert_HomeRole', 'Expert_RestDiffDays', 'Expert_SameConference', 'Expert_TeamGamesPrior', 'Expert_OppGamesPrior', 'Expert_MinGamesPrior', 'Expert_EarlyGame', 'Expert_AbsOpenMargin', 'Expert_PowerVsMarket', 'Expert_ConferenceVsMarket', 'Expert_PowerUncertainty'], 'alpha': 96.0, 'blend': 0.75}
V55_POWER_KEY='research/ncaaf/v55/power_sos_fixed_recipe/v1/specialist.pkl'
V55_POWER_SCHEMA='V55_POWER_SOS_CFBD_REFIT_2022_2025_V1'

def _v55_power_num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")

def _v55_power_safe(v, default=float("nan")):
    try:
        z = float(v)
        return z if np.isfinite(z) else default
    except Exception:
        return default

def _v55_power_norm_text(v) -> str:
    s=str(v or "").strip().lower()
    return "" if s in {"nan","none","<na>"} else s

def _v55_power_role_home(row: pd.Series) -> float:
    h=_v55_power_safe(row.get("Is_Home"),0.0); a=_v55_power_safe(row.get("Is_Away"),0.0); n=_v55_power_safe(row.get("Is_Neutral"),0.0)
    if n >= 0.5: return 0.0
    if h >= 0.5: return 1.0
    if a >= 0.5: return -1.0
    return 0.0

def _v55_power_conference_member_mean(team_rating: dict[str,float], team_conf: dict[str,str], conf: str) -> float:
    if not conf: return float("nan")
    vals=[float(team_rating.get(t,0.0)) for t,c in team_conf.items() if c==conf and np.isfinite(team_rating.get(t,0.0))]
    return float(np.mean(vals)) if vals else float("nan")

def _v55_power_add_strength_context(g: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str,Any]]:
    """Create prior-only team/program, SOS, conference and rest state.

    The frame contains one oriented row per physical game. Ratings are recorded
    before each game. When historical completion times are absent, release
    outcomes after a conservative 24-hour kickoff embargo; this is a research
    guard, not an asserted observed timestamp or certified feature vintage.
    """
    z=g.copy()
    z["__orig_idx"]=np.arange(len(z))
    z["Game_Date"]=pd.to_datetime(z.get("Game_Date"),errors="coerce",utc=True)
    z=z.sort_values(["Game_Date","Season","Source_Game_ID"],kind="stable").reset_index(drop=True)

    team_rating: dict[str,float]={}
    team_conf: dict[str,str]={}
    # Conference membership is schedule metadata, not an outcome. Preload each
    # season's membership so realignment/new members are correct from Week 0.
    season_conf_maps: dict[int,dict[str,str]]={}
    for _,_r in z.iterrows():
        _sy=int(_v55_power_safe(_r.get("Season"),-1)); _m=season_conf_maps.setdefault(_sy,{})
        _t=_v55_power_norm_text(_r.get("Team_Norm")); _o=_v55_power_norm_text(_r.get("Opponent_Norm")); _tc=_v55_power_norm_text(_r.get("Conference")); _oc=_v55_power_norm_text(_r.get("Opponent_Conference"))
        if _t and _tc: _m[_t]=_tc
        if _o and _oc: _m[_o]=_oc
    conf_resid: dict[str,float]={}
    sos_sum: dict[str,float]={}; sos_n: dict[str,int]={}
    last_date: dict[str,pd.Timestamp]={}
    season_games: dict[str,int]={}
    current_season=None
    rows=[]
    pending=[]

    def release(cutoff):
        # Original numerical updates, released only after the chronology guard.
        # Use pregame opponent ratings for SOS and error; add deltas to current
        # state rather than overwriting a newer update.
        while pending and pending[0][0]<=cutoff:
            _,gd,t,o,tc,oc,tr,orr,actual=pending.pop(0)
            err=float(np.clip(actual-(tr-orr),-V55_POWER_POWER_MARGIN_CAP,V55_POWER_POWER_MARGIN_CAP))
            d=V55_POWER_POWER_K*err
            team_rating[t]=float(team_rating.get(t,0.0)+d)
            team_rating[o]=float(team_rating.get(o,0.0)-d)
            if tc and oc and tc!=oc:
                cd=V55_POWER_CONF_K*err
                conf_resid[tc]=float(conf_resid.get(tc,0.0)+cd)
                conf_resid[oc]=float(conf_resid.get(oc,0.0)-cd)
            sos_sum[t]=float(sos_sum.get(t,0.0)+orr); sos_n[t]=int(sos_n.get(t,0)+1)
            sos_sum[o]=float(sos_sum.get(o,0.0)+tr); sos_n[o]=int(sos_n.get(o,0)+1)
            season_games[t]=int(season_games.get(t,0)+1); season_games[o]=int(season_games.get(o,0)+1)
            last_date[t]=gd; last_date[o]=gd

    for _,r in z.iterrows():
        sy=int(_v55_power_safe(r.get("Season"),-1))
        gd=r.get('Game_Date')
        explicit=pd.to_datetime(r.get('rating_asof_utc'),utc=True,errors='coerce')
        cutoff=min(gd,explicit) if pd.notna(explicit) else gd
        release(cutoff)
        if current_season is None:
            current_season=sy
            team_conf.update(season_conf_maps.get(sy,{}))
        elif sy != current_season:
            if pending:
                raise ValueError('POWER_SOS_SEASON_TRANSITION_WITH_UNRELEASED_FINALS')
            team_rating={k:V55_POWER_OFFSEASON_SHRINK*float(v) for k,v in team_rating.items()}
            conf_resid={k:V55_POWER_CONF_OFFSEASON_SHRINK*float(v) for k,v in conf_resid.items()}
            sos_sum={}; sos_n={}; last_date={}; season_games={}
            current_season=sy
            team_conf.update(season_conf_maps.get(sy,{}))

        t=_v55_power_norm_text(r.get("Team_Norm")); o=_v55_power_norm_text(r.get("Opponent_Norm"))
        tc=_v55_power_norm_text(r.get("Conference")); oc=_v55_power_norm_text(r.get("Opponent_Conference"))
        if t and tc: team_conf[t]=tc
        if o and oc: team_conf[o]=oc
        tr=float(team_rating.get(t,0.0)); orr=float(team_rating.get(o,0.0))
        pwr=tr-orr
        t_sos=(sos_sum.get(t,0.0)/sos_n[t]) if sos_n.get(t,0)>0 else np.nan
        o_sos=(sos_sum.get(o,0.0)/sos_n[o]) if sos_n.get(o,0)>0 else np.nan
        tcm=_v55_power_conference_member_mean(team_rating,team_conf,tc)
        ocm=_v55_power_conference_member_mean(team_rating,team_conf,oc)
        cavg=(tcm-ocm) if np.isfinite(tcm) and np.isfinite(ocm) else np.nan
        cres=float(conf_resid.get(tc,0.0)-conf_resid.get(oc,0.0)) if tc and oc else np.nan
        gd=r.get("Game_Date")
        rt=(gd-last_date[t]).total_seconds()/86400.0 if t in last_date and pd.notna(gd) else np.nan
        ro=(gd-last_date[o]).total_seconds()/86400.0 if o in last_date and pd.notna(gd) else np.nan
        rest_diff=float(np.clip(rt-ro,-14.0,14.0)) if np.isfinite(rt) and np.isfinite(ro) else np.nan
        gp_t=float(season_games.get(t,0)); gp_o=float(season_games.get(o,0))
        mkt=_v55_power_safe(r.get("Market_Open_Margin"))
        home=_v55_power_role_home(r)
        same_conf=float(tc==oc) if tc and oc else np.nan
        rec={
            "Expert_TeamPower":tr,
            "Expert_OppPower":orr,
            "Expert_PowerDiff":pwr,
            "Expert_TeamSOS":t_sos,
            "Expert_OppSOS":o_sos,
            "Expert_SOSDiff":t_sos-o_sos if np.isfinite(t_sos) and np.isfinite(o_sos) else np.nan,
            "Expert_ConferenceMemberPowerDiff":cavg,
            "Expert_CrossConferenceRatingDiff":cres,
            "Expert_TeamVsConference":tr-tcm if np.isfinite(tcm) else np.nan,
            "Expert_OppVsConference":orr-ocm if np.isfinite(ocm) else np.nan,
            "Expert_HomeRole":home,
            "Expert_RestDiffDays":rest_diff,
            "Expert_SameConference":same_conf,
            "Expert_TeamGamesPrior":gp_t,
            "Expert_OppGamesPrior":gp_o,
            "Expert_MinGamesPrior":min(gp_t,gp_o),
            "Expert_EarlyGame":float(min(gp_t,gp_o)<=1.0),
            "Expert_OpenMargin":mkt,
            "Expert_AbsOpenMargin":abs(mkt) if np.isfinite(mkt) else np.nan,
            "Expert_FavoriteRole":float(mkt>0) if np.isfinite(mkt) else np.nan,
            "Expert_PowerVsMarket":pwr-mkt if np.isfinite(mkt) else np.nan,
            "Expert_ConferenceVsMarket":cavg-mkt if np.isfinite(cavg) and np.isfinite(mkt) else np.nan,
            "Expert_PowerUncertainty":1.0/np.sqrt(1.0+min(gp_t,gp_o)),
        }
        rows.append(rec)

        # Queue the final after recording the pregame state. Never update
        # another game's features with a simultaneous or overlapping result.
        actual=_v55_power_safe(r.get("Actual_Margin"))
        if np.isfinite(actual) and t and o:
            pending.append((gd+pd.Timedelta(hours=24),gd,t,o,tc,oc,tr,orr,actual))

    expert=pd.DataFrame(rows,index=z.index)
    for c in expert.columns: z[c]=pd.to_numeric(expert[c],errors="coerce")
    z=z.sort_values("__orig_idx").drop(columns=["__orig_idx"]).reset_index(drop=True)
    cols=list(expert.columns)
    cov={c:float(pd.to_numeric(z[c],errors="coerce").notna().mean()) for c in cols}
    return z,cols,{"feature_count":len(cols),"coverage":cov,"power_k":V55_POWER_POWER_K,"offseason_shrink":V55_POWER_OFFSEASON_SHRINK,"conference_k":V55_POWER_CONF_K}

def _v55_power_new_numeric_models(alpha: float):
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import HistGradientBoostingRegressor
    ridge=Pipeline([
        ("imputer",SimpleImputer(strategy="median",add_indicator=True)),
        ("scale",StandardScaler()),
        ("ridge",Ridge(alpha=float(alpha))),
    ])
    hgb=Pipeline([
        ("imputer",SimpleImputer(strategy="median",add_indicator=False)),
        ("hgb",HistGradientBoostingRegressor(
            loss="squared_error",learning_rate=0.03,max_iter=160,max_leaf_nodes=12,max_depth=3,
            min_samples_leaf=35,l2_regularization=6.0,random_state=2605,
        )),
    ])
    return ridge,hgb


def v55_power_context(records):
    """Original feature equations with a historical overlap embargo."""
    frame=pd.DataFrame(records)
    if frame.empty:
        raise ValueError('POWER_SOS_NO_GAMES')
    if frame.duplicated(['Season','Source_Game_ID']).any():
        raise ValueError('POWER_SOS_DUPLICATE_GAME')
    if pd.to_datetime(frame['Game_Date'],utc=True,errors='coerce').isna().any():
        raise ValueError('POWER_SOS_INVALID_KICKOFF')
    frame['Context_Intercept']=0.0
    context,_,_=_v55_power_add_strength_context(frame)
    return context


def v55_power_fit(records):
    """One fixed fit only, on CFBD finals and explicitly archived openers."""
    if any(int(r['Season']) not in (2022,2023,2024,2025) for r in records):
        raise ValueError('POWER_SOS_TRAINING_SEASON_OUTSIDE_SEAL')
    context=v55_power_context(records)
    features=V55_POWER_RECIPE['features']
    y=pd.to_numeric(context.Actual_Margin,errors='coerce')-pd.to_numeric(context.Market_Open_Margin,errors='coerce')
    good=np.isfinite(y)
    counts=context.loc[good].groupby('Season').size().to_dict()
    if set(counts)!={2022,2023,2024,2025} or min(counts.values())<100:
        raise ValueError('POWER_SOS_INSUFFICIENT_YEAR_COVERAGE:'+str(counts))
    X=context.loc[good,features]
    if not X.notna().any(axis=0).all():
        raise ValueError('POWER_SOS_ALL_NULL_TRAINING_FEATURE:'+str(X.columns[~X.notna().any()].tolist()))
    import sklearn
    from threadpoolctl import threadpool_limits
    ridge,hgb=_v55_power_new_numeric_models(96.0)
    with threadpool_limits(limits=2):
        ridge.fit(X,y.loc[good].to_numpy(float)); hgb.fit(X,y.loc[good].to_numpy(float))
    return {'schema':V55_POWER_SCHEMA,'recipe':V55_POWER_RECIPE,'ridge':ridge,'hgb':hgb,
            'history':records,'training_counts':counts,'training_end_season':2025,
            'source_policy':'CFBD_GAMES_AND_EXPLICIT_CFBD_PROVIDER_SPREAD_OPEN',
            'chronology_policy':'HISTORICAL_KICKOFF_PLUS_24H_EMBARGO__LIVE_FINALS_VISIBLE_AT_AUDIT',
            'sklearn_version':sklearn.__version__,
            'bet_authority':0,'history_sha256':digest(records)}


def v55_power_edges(artifact, records):
    if artifact.get('schema')!=V55_POWER_SCHEMA or artifact.get('recipe')!=V55_POWER_RECIPE or artifact.get('training_end_season')!=2025 or artifact.get('bet_authority')!=0:
        raise ValueError('POWER_SOS_ARTIFACT_CONTRACT_MISMATCH')
    if artifact.get('chronology_policy')!='HISTORICAL_KICKOFF_PLUS_24H_EMBARGO__LIVE_FINALS_VISIBLE_AT_AUDIT':
        raise ValueError('POWER_SOS_CHRONOLOGY_POLICY_MISMATCH')
    if any(int(r['Season'])!=2026 for r in records):
        raise ValueError('POWER_SOS_LIVE_SEASON_OUTSIDE_SCOPE')
    if digest(artifact['history'])!=artifact.get('history_sha256'):
        raise ValueError('POWER_SOS_HISTORY_HASH_MISMATCH')
    context=v55_power_context(artifact['history']+records)
    future=context.loc[context['Actual_Margin'].isna() & context['Season'].eq(2026) & context['Market_Open_Margin'].notna()]
    if future.empty:return {}
    X=future[V55_POWER_RECIPE['features']]
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        pred=.75*artifact['ridge'].predict(X)+.25*artifact['hgb'].predict(X)
    return {str(gid):float(edge) for gid,edge in zip(future.Source_Game_ID,pred) if np.isfinite(edge)}


def v55_power_load(storage_client,bucket):
    import pickle, sklearn
    blob=storage_client.bucket(bucket).blob(V55_POWER_KEY)
    if not blob.exists():return None
    blob.reload()
    generation=blob.generation
    payload=blob.download_as_bytes(if_generation_match=generation)
    sha=hashlib.sha256(payload).hexdigest()
    if sha!=(blob.metadata or {}).get('sha256'):
        raise ValueError('POWER_SOS_ARTIFACT_SHA256_MISMATCH')
    artifact=pickle.loads(payload)  # trusted project-owned immutable artifact
    artifact['artifact_sha256']=sha
    if artifact.get('schema')!=V55_POWER_SCHEMA or artifact.get('recipe')!=V55_POWER_RECIPE:
        raise ValueError('POWER_SOS_ARTIFACT_SCHEMA_MISMATCH')
    if artifact.get('sklearn_version')!=sklearn.__version__:
        raise ValueError('POWER_SOS_SKLEARN_VERSION_MISMATCH')
    return artifact


def v55_power_publish(storage_client,bucket,artifact):
    import pickle
    payload=pickle.dumps(artifact,protocol=4)
    blob=storage_client.bucket(bucket).blob(V55_POWER_KEY)
    blob.metadata={'sha256':hashlib.sha256(payload).hexdigest(),'schema':V55_POWER_SCHEMA}
    # Never replace an existing specialist, even with the explicit fit flag.
    blob.upload_from_string(payload,content_type='application/octet-stream',if_generation_match=0)
    return v55_power_load(storage_client,bucket)




# R26H: original selected-side contract. Never reinterpret a saved side as
# a current home-anchored firing; the original generator votes by source row.
def v55_r26h_original_vote(market, direction, rows):
    if market not in ('spreads','totals','h2h') or direction not in ('PLAY_ON','FADE'):
        raise ValueError('R26H_INVALID_VOTE_CONTRACT')
    if len(rows) not in (1,2) or len({r[0] for r in rows})!=len(rows) or any(r[0] not in ('HOME','AWAY') for r in rows):
        return None,'UNVERIFIED_SOURCE_ROW_MEMBERSHIP'
    if any(type(r[1]) is not bool for r in rows):return None,'UNKNOWN_PREDICATE'
    votes=set()
    for side,fired in rows:
        if not fired:continue
        if market=='totals':votes.add('OVER' if direction=='PLAY_ON' else 'UNDER')
        else:votes.add(side if direction=='PLAY_ON' else {'HOME':'AWAY','AWAY':'HOME'}[side])
    return (next(iter(votes)),'SELECTED') if len(votes)==1 else (None,'CONFLICT_ABSTAIN' if votes else 'NO_FIRE')


def v55_r26h_original_window_evidence(files, rules, native, fixtures, reference_rows):
    """Regrade the original *entire* selected windows, independently of current
    home-anchored replay. No outcome-dependent subset or orientation choice.
    Original row membership/atom values are not inferred from the selected side.
    """
    windows=v55_r26_original_selection_records(files,rules)
    frozen={}; exact={tuple(k) for k in windows['rule_identity_reconciliation']['exact_rule_keys']}
    for r in _csv_bytes(files['season_forward_frozen_rules_v5.csv']):
        m,y,sid=r['market'],int(r['test_season']),r['rule_id'];key=(m,y,sid)
        expected='UNIFIED-'+hashlib.sha256(json.dumps((m.lower(),r['direction'].upper(),tuple(sorted(r['condition_atoms'].split(' AND '))))).encode()).hexdigest()[:24].upper()
        if key in frozen or sid!=expected:raise ValueError('R26H_FROZEN_FINGERPRINT_OR_DUPLICATE')
        frozen[key]=r
    refs=defaultdict(set)
    for r in reference_rows:
        if r.get('stage1_identity_and_final_match') and r.get('field') in ('spread_open','total_open'):
            refs[(int(r['season']),str(r['game_id']),r['field'])].update(v for _,v in r['provider_values'] if num(v) is not None)
    seen=set(); counts=defaultdict(Counter); records=[]; samples=defaultdict(dict); conflicts=set()
    for r in _csv_bytes(files['retrospective_game_decision_ledger_v5.csv']):
        m,y,sid=r['market'],int(r['test_season']),r['rule_id'];key=(m,y,sid); f=frozen.get(key)
        ident=(*key,r['source_game_id']); side=r['rule_decision_side']; direction=r['direction']; c=counts[key]
        if ident in seen or not f or not 2013<=y<=2025 or direction!=f['direction'] or not yes(r['rule_selected_before_test_year']):raise ValueError('R26H_ORIGINAL_WINDOW_MEMBERSHIP_INVALID')
        seen.add(ident);c['original']+=1
        home_side=('OVER' if direction=='PLAY_ON' else 'UNDER') if m=='totals' else ('HOME' if direction=='PLAY_ON' else 'AWAY')
        if side not in (('OVER','UNDER') if m=='totals' else ('HOME','AWAY')):raise ValueError('R26H_ORIGINAL_SIDE_INVALID')
        c['different_home_contract']+=int(side!=home_side)
        anchor=None if m=='totals' else side if direction=='PLAY_ON' else {'HOME':'AWAY','AWAY':'HOME'}[side]
        gid=native.get((y,r['source_game_id']));k=(y,str(gid)); g=fixtures.get(k);line=num(r['archived_market_open_price_unverified']); reason=None
        if not g or g['date']!=r['kickoff_date_unverified'][:10]:reason='CANONICAL_IDENTITY_OR_DATE_UNMATCHED'
        elif m=='h2h':line=None
        elif m=='totals':
            if line is None or line not in refs.get((*k,'total_open'),set()):reason='OPEN_TOTAL_NOT_CORROBORATED'
        elif m=='spreads':
            # Source generator exports a home-preferred row (singletons may be away).
            # Only independently corroborated orientation is accepted; grade is not used to choose.
            options={line,-line} if line is not None else set()
            possible=options & refs.get((*k,'spread_open'),set())
            if g.get('open_spread') is not None and g['open_spread'] in options:possible.add(g['open_spread'])
            if len(possible)!=1:reason='OPEN_SPREAD_ORIENTATION_UNVERIFIED'
            else:line=next(iter(possible))*(1 if side=='HOME' else -1)
        if reason is None:
            calculated=grade(m,side,line,g['hp'],g['ap'])
            if calculated!=r['retrospective_rule_result'] or calculated not in ('WIN','LOSS','PUSH'):reason='GRADE_NOT_RECONCILED'
        if reason is None:
            c['grade_verified']+=1;c['different_contract_grade_verified']+=int(side!=home_side)
            origin=(m,sid);v=(side,line,calculated)
            if k in samples[origin]:conflicts.add((origin,k))
            samples[origin][k]=v
            records.append([m,sid,y,str(gid),side,line,calculated,anchor,side==home_side])
        else:c[reason]+=1
    if conflicts:raise ValueError('R26H_CANONICAL_SAMPLE_COLLISION')
    reports=[]
    for (m,y,sid),r in sorted(frozen.items()):
        c=counts[m,y,sid]
        if c['original']!=int(r['test_unique_games']):raise ValueError('R26H_WINDOW_COUNT_MISMATCH')
        reports.append({'market':m,'rule_id':sid,'season':y,'current_definition_exact':(m,sid) in exact,'counts':dict(c),'complete_original_grade_window':bool(c['original']) and c['grade_verified']==c['original'],'original_row_membership_verified':False,'selection_certified':False})
    totals=Counter()
    for c in counts.values():totals.update(c)
    return {'status':'R26H_ORIGINAL_SELECTED_SIDE_WINDOWS_REVIEWED','windows':reports,'totals':dict(totals),'original_frozen_rule_fingerprints':len(frozen),'original_unique_decisions':len(seen),'original_selection_summary':windows,'records':records,'source_row_membership_certified':False,'selection_certified':False,'bet_authority':0}


if __name__=='__main__':raise SystemExit(main())


def v55_r26f_system_feature_scope(qualification, recipe_audit, library, candidates):
    """Trace each origin's actual frozen inputs. This is a scope assessment,
    not a substitute for independent feature vintage/selection/price review.
    Unknown atom recipes remain unknown, never assumed unaffected.
    """
    recovered=qualification.get('r26_historical_source_recovery') or {}
    chrono=(recovered.get('source') or {}).get('chronology') or {}
    field_checks=chrono.get('fields') or {}
    rules={(r['rule_id'],r['market']):r for r in library}
    replay={(r['system_id'],r['market']):r for r in (recovered.get('replay') or {}).get('rules',[])}
    exact={tuple(x) for x in ((recovered.get('selection') or {}).get('rule_identity_reconciliation') or {}).get('exact_rule_keys',[])}
    models=recipe_audit.get('models') or {}
    reviews={(r['family'],r['system_id'],r['market']):r for r in qualification.get('systems',[])}
    origins=set(reviews)|{tuple(o) for c in candidates for o in c.get('components',[])}|{('SYSTEM_MINER',sid,m) for sid,m in rules}
    direct_review={(r['family'],r['system_id'],r['market']):r for r in (qualification.get('r20_original_evidence_review') or {}).get('systems',[])}
    price_review={(r['family'],r['system_id'],r['market']):r for r in (qualification.get('r23_direct_qualification') or {}).get('systems',[])}
    atom_fields={**_V55_R26_ATOM_FIELDS,'CFBD_CONFERENCE_STREAK_2PLUS':('CFBD_Same_Conference','CFBD_Conference_Game_Streak_Prior')}
    reports={}
    for o in sorted(origins):
        family,sid,market=o;fields=set();unknown=[];identity=False
        if family in ('CORE','STAT'):
            name=f'FULL_{family}_{"total" if market=="totals" else "margin"}'
            m=models.get(name) or {};link=(recipe_audit.get('links') or {}).get('|'.join(o)) or {}
            if recipe_audit.get('status')=='R11_RECIPE_EXPORT_VERIFIED' and sid==('OOF_TOTAL_DIRECTION_V1' if market=='totals' else 'OOF_MARGIN_DIRECTION_V1') and m.get('features') and len(str(m.get('recipe_sha256') or ''))==64:
                fields.update(m['features']);identity=link.get('status')=='RECIPE_AND_REFERENCE_SAMPLE_LINKED'
            else:unknown.append('UNVERIFIED_MODEL_RECIPE')
        elif family=='SYSTEM_MINER':
            rule=rules.get((sid,market)); rr=replay.get((sid,market)) or {}
            if rule:
                fields.update(f for a in rule['atoms'] for f in atom_fields.get(a,()))
                unknown.extend(a for a in rule['atoms'] if a not in atom_fields)
                identity=(market,sid) in exact
                # An unavailable replay does not establish the predicate inputs.
                if not rr:unknown.append('REPLAY_RECORD_UNAVAILABLE')
            else:unknown.append('FROZEN_RULE_NOT_AVAILABLE')
        else:
            unknown.append('ORIGINAL_EXPERT_OR_MARKET_RECIPE_REVIEW_REQUIRED')
        defects=sorted(f for f in fields if 'Conference_Game_Streak_Prior' in f)
        estimator_scope={}
        if family in ('CORE','STAT'):
            estimator_scope=(recipe_audit.get('r26g_estimator_scope') or {}).get(name,{})
        # Keep the declared training fields and OOF review scope unchanged.
        # Final-estimator non-use resolves only the live compatibility concern.
        mismatched=[];uncompared=[];matched=[]
        for f in sorted(fields):
            # Only the exact field or corresponding frozen model DIFF field is
            # used as comparison evidence; never claim proof of pregame vintage.
            result=field_checks.get(f) if f.startswith('CFBD_DIFF_') else field_checks.get('CFBD_DIFF_'+f)
            if not isinstance(result,dict):uncompared.append(f);continue
            counts=result.get('counts') or {}
            if counts.get('value_mismatch',0):mismatched.append(f)
            elif counts.get('matched_finite',0):matched.append(f)
            else:uncompared.append(f)
        status='DEFECT_IN_DECLARED_FEATURE_SCOPE' if defects else 'UNKNOWN_DEPENDENCY_SCOPE' if unknown or not fields else 'NO_KNOWN_STREAK_DEPENDENCY'
        reports[o]={'family':family,'system_id':sid,'market':market,'status':status,'declared_fields':sorted(fields),'unresolved_atoms_or_recipe':unknown,
            'conference_streak_fields':defects,'r26g_final_estimator_scope':estimator_scope,'reconstructed_fields_with_mismatches':mismatched,'fields_with_matching_available_comparisons':matched,'fields_without_comparable_arithmetic':uncompared,
            'original_definition_or_model_sample_linked':identity,'proof_ready':bool(reviews.get(o,{}).get('historical_proof_ready')),
            'proof_holds':reviews.get(o,{}).get('proof_holds',['NO_SAVED_DIRECTION_HISTORY']),
            'original_review_holds':direct_review.get(o,{}).get('direct_review_holds',[]),
            'missing_reference_review_evidence':price_review.get(o,{}).get('missing_evidence',[]),
            'feature_vintage_inferred':False,'selection_validity_inferred':False,'bet_authority':0}
    pass_origins={tuple(o) for r in recovered.get('candidate_reference_research',[]) if r.get('status')=='PASS_R26_NUMERICAL_REFERENCE_RESEARCH' for o in r.get('components',[])}
    for c in candidates:
        entries=[reports[tuple(o)] for o in c.get('components',[]) if tuple(o) in reports]
        c['r26f_feature_scope']={'components':[{'family':e['family'],'system_id':e['system_id'],'market':e['market'],'status':e['status']} for e in entries],
            'contains_declared_streak_dependency':any(e['conference_streak_fields'] for e in entries),'unknown_dependency':any(e['unresolved_atoms_or_recipe'] for e in entries),'qualification_unchanged_by_scope_report':True}
    return {'status':'R26F_SYSTEM_SPECIFIC_FEATURE_AND_PROOF_SCOPE','system_count':len(reports),'scope_counts':dict(Counter(r['status'] for r in reports.values())),
        'numerical_pass_component_scope_counts':dict(Counter(reports[o]['status'] for o in pass_origins if o in reports)),
        'numerically_passing_systems_without_known_streak_dependency':[list(o) for o in sorted(pass_origins) if o in reports and reports[o]['status']=='NO_KNOWN_STREAK_DEPENDENCY'],
        'already_proof_ready_unaffected_systems':[list(o) for o in sorted(reports) if reports[o]['proof_ready'] and reports[o]['status']=='NO_KNOWN_STREAK_DEPENDENCY'],
        'original_approved_reviews_found':(qualification.get('r20_original_evidence_review') or {}).get('explicit_review_records_recovered',0),
        'systems':[reports[o] for o in sorted(reports)],'no_global_feature_defect_veto':True,'no_proof_created_from_arithmetic_alone':True,'bet_authority':0}

# R26I: identity and selected-side research lane. No authority or legacy mutation.
R26I_VOTE_CONTRACT='R26I_PAIRED_PERSPECTIVE_CONFLICT_ABSTAIN_V1'

def v55_r26i_vote(market,direction,home_state,away_state):
    """States are TRUE/FALSE/UNKNOWN. An unknown side is not a negative vote.
    For totals an additional positive cannot reverse the known choice; for team
    markets an unknown opposing perspective must hold the decision."""
    if market not in MARKETS or direction not in ('PLAY_ON','FADE') or any(x not in ('TRUE','FALSE','UNKNOWN') for x in (home_state,away_state)):
        raise ValueError('R26I_INVALID_VOTE_INPUT')
    votes=set()
    for anchor,state in (('HOME',home_state),('AWAY',away_state)):
        if state!='TRUE':continue
        votes.add(('OVER' if direction=='PLAY_ON' else 'UNDER') if market=='totals' else (anchor if direction=='PLAY_ON' else ('AWAY' if anchor=='HOME' else 'HOME')))
    if len(votes)>1:return 'CONFLICT_ABSTAIN',None
    if 'UNKNOWN' in (home_state,away_state) and (market!='totals' or not votes):return 'MISSING_PERSPECTIVE',None
    return ('FIRED',next(iter(votes))) if votes else ('FALSE_CONDITION',None)


def v55_r26i_atom_states(frame,market,rules,evaluator):
    """Only reviewed field contracts; missing numeric or categorical data is
    unknown even if provider coerces NaN to false. No new atom discovery."""
    import pandas as pd
    wanted={a for rule in rules if rule['market']==market for a in rule['atoms']}
    actual={a['name']:a['mask'] for a in evaluator(pd.DataFrame(frame).dropna(axis=1,how='all'),for_live=True,market=market,enforce_support_floor=False) if a['name'] in wanted}
    result=[]
    for i,row in enumerate(frame):
        states={}
        for atom in wanted:
            fields=_V55_R26_ATOM_FIELDS.get(atom)
            if not fields or atom not in actual:continue
            def present(f):
                if f=='Opponent_Subdivision':return str(row.get(f) or '').upper() in ('FBS','FCS','II','III','II/III')
                return num(row.get(f)) is not None
            if not all(present(f) for f in fields):continue
            val=actual[atom][i]
            if pd.isna(val) or val not in (True,False,0,1):continue
            states[atom]=bool(val)
        result.append(states)
    return result


def v55_r26i_rule_state(atoms,rule):
    states=[atoms.get(a) for a in rule['atoms']]
    if any(v is False for v in states):return 'FALSE'
    return 'TRUE' if states and all(v is True for v in states) else 'UNKNOWN'


def v55_r26i_pair_decisions(home,away,market,rules,evaluator):
    hs,as_=v55_r26i_atom_states([home,away],market,rules,evaluator)
    results=[]
    for r in rules:
        if r['market']!=market:continue
        h,a=v55_r26i_rule_state(hs,r),v55_r26i_rule_state(as_,r)
        status,side=v55_r26i_vote(market,r['direction'],h,a)
        results.append({'original_rule_id':r['rule_id'],'contract_rule_id':'R26I-2P-'+digest([R26I_VOTE_CONTRACT,r['rule_id'],market,r['direction'],sorted(r['atoms'])])[:24].upper(),'market':market,'home_state':h,'away_state':a,'status':status,'side':side,'bet_authority':0})
    return results


def v55_r26i_game_crosswalk(decisions,native,fixtures,team_map,raw_games,source_firings=()):
    """Exact native ID OR hash-pinned original source ID OR unique exact
    season/date/team pair from original firing artifacts. No scores, lines,
    outcomes, fuzzy team aliases or nearest-date matching choose identities.
    Raw CFBD-only identities are distinct from pinned canonical matches."""
    from zoneinfo import ZoneInfo
    dates=defaultdict(set); teams=defaultdict(set);aliases=defaultdict(set)
    for r in decisions:
        k=(int(r['test_season']),str(r['source_game_id']).strip())
        dates[k].add(str(r['kickoff_date_unverified'])[:10])
    for r in source_firings:
        k=(int(r['season']),str(r['source_game_id']).strip());t,o=(_canonical_name(r.get(f)) for f in ('source_team','source_opponent'))
        if k in dates and t and o and t!=o:teams[k].add(tuple(sorted((t,o))))
    for (y,gid),members in team_map.items():
        for name,r in members.items():
            n=_canonical_name(name)
            for a in (name,r.get('source_team_label'),r.get('cfbd_team_key')):
                if _canonical_name(a):aliases[y,_canonical_name(a)].add(n)
    for k,g in raw_games.items():
        if g:
            for t in (g['home'],g['away']):aliases[k[0],t].add(t)
    universe={}; index=defaultdict(set)
    for k in sorted(set(fixtures)|set(raw_games)):
        cf=fixtures.get(k); raw=raw_games.get(k)
        if not cf and (not raw or raw.get('completed') is not True):continue
        if cf and raw and raw.get('completed'):
            members=team_map.get(k,{})
            def aliases_for(t):
                member=members.get(t,{})
                return {_canonical_name(v) for v in (t,member.get('source_team_label'),member.get('cfbd_team_key')) if v}
            hs,aws=aliases_for(cf['home']),aliases_for(cf['away'])
            if raw['home'] not in hs or raw['away'] not in aws or raw['home'] in aws or raw['away'] in hs or (cf['hp'],cf['ap'])!=(raw['home_score'],raw['away_score']):
                continue # contradictory independent final/role evidence
        g=dict(cf) if cf else {'home':raw['home'],'away':raw['away'],'hp':int(raw['home_score']),'ap':int(raw['away_score']),'open_spread':None,'date':raw['kick'][:10]}
        g['canonical_role_final_verified']=bool(cf);g['raw_cfbd_verified']=bool(raw and raw.get('completed'))
        allowed={g['date']}
        if raw and raw.get('completed') and (kick:=clock(raw.get('kick'))):
            # Original legacy records are date-only; use only explicit UTC or
            # US Eastern date for the SAME native ID/team pair, never +/- day.
            allowed.update((kick.date().isoformat(),kick.astimezone(ZoneInfo('America/New_York')).date().isoformat()))
            g['kickoff_utc']=kick.isoformat()
        g['identity_dates']=sorted(allowed);universe[k]=g
        pair=tuple(sorted(map(_canonical_name,(g['home'],g['away']))))
        for day in allowed:index[k[0],day,pair].add(k[1])
    out={}; counts=Counter()
    for k,ds in sorted(dates.items()):
        y,sid=k;day=next(iter(ds)) if len(ds)==1 else None;reason=None;method=None;gid=None
        if not day or len(day)!=10:reason='SOURCE_DATE_CONFLICT'
        else:
            direct=set()
            if native.get(k):direct.add(str(native[k]))
            if sid.isdigit():direct.add(sid)
            pairs=set()
            for pair in teams.get(k,set()):
                choices=[aliases.get((y,t),set()) for t in pair]
                if all(len(x)==1 for x in choices):pairs.add(tuple(sorted(next(iter(x)) for x in choices)))
            if len(pairs)>1:reason='ORIGINAL_TEAM_PAIR_CONFLICT'
            elif len(direct)>1:reason='NATIVE_LEGACY_ID_CONFLICT'
            elif direct:
                gid=next(iter(direct));method='EXACT_CFBD_NATIVE_ID' if gid==sid and sid.isdigit() else 'PINNED_LEGACY_SOURCE_ID'
                g=universe.get((y,gid))
                if not g:reason='NO_VERIFIED_CFBD_FINAL_ROLE'
                elif day not in g['identity_dates']:reason='SOURCE_DATE_NOT_CORROBORATED'
                elif pairs and tuple(sorted(map(_canonical_name,(g['home'],g['away'])))) not in pairs:reason='SOURCE_TEAM_PAIR_CONTRADICTION'
            elif len(pairs)==1:
                options=index.get((y,day,next(iter(pairs))),set())
                if len(options)==1:gid=next(iter(options));method='EXACT_ORIGINAL_TEAM_PAIR_AND_DATE'
                else:reason='AMBIGUOUS_TEAM_DATE' if options else 'NO_EXACT_TEAM_DATE'
            else:reason='NO_SOURCE_ID_OR_VERIFIED_PAIR'
        status=reason or ('MATCHED_PINNED_CANONICAL' if universe[y,gid]['canonical_role_final_verified'] else 'MATCHED_CFBD_RAW_ONLY')
        counts[status]+=1
        out[k]={'season':y,'source_game_id':sid,'source_dates':sorted(ds),'game_id':gid if not reason else None,'identity_method':method,'status':status,'canonical_role_final_verified':bool(not reason and universe[y,gid]['canonical_role_final_verified'])}
    return out,universe,dict(counts)


def v55_r26i_regrade_original(decisions,crosswalk,fixtures,reference_rows):
    """Regrade selected side only after identity and independent opener
    corroboration. The historical grade never chooses a line or orientation.
    Raw-only matches are separately marked and cannot replace pinned history."""
    refs=defaultdict(set)
    for r in reference_rows:
        if r.get('field') in ('spread_open','total_open'):
            key=(int(r['season']),str(r['game_id']));g=fixtures.get(key)
            if not g or not (r.get('stage1_identity_and_final_match') or g.get('raw_cfbd_verified')):continue
            refs[(*key,r['field'])].update(v for _,x in r.get('provider_values',[]) if (v:=num(x)) is not None)
    counts=Counter(); records=[]; windows=defaultdict(Counter); physical=Counter(); candidates=[]
    for r in decisions:
        y=int(r['test_season']);m=r['market'];sid=r['rule_id'];side=r['rule_decision_side'];src=str(r['source_game_id']);w=(m,sid,y);c=windows[w];c['original']+=1
        x=crosswalk[y,src];gid=x['game_id'];reason=None;line=num(r['archived_market_open_price_unverified']);home_side=('OVER' if r['direction']=='PLAY_ON' else 'UNDER') if m=='totals' else ('HOME' if r['direction']=='PLAY_ON' else 'AWAY');different=side!=home_side
        if different:c['different_home_contract']+=1
        if not gid:reason=x['status']
        else:
            k=(y,gid);g=fixtures[k];physical[m,sid,y,gid]+=1
            if m=='h2h':line=None
            elif m=='totals':
                if line is None or line not in refs.get((*k,'total_open'),set()):reason='OPEN_TOTAL_NOT_CORROBORATED'
            elif m=='spreads':
                options={line,-line} if line is not None else set();possible=options & refs.get((*k,'spread_open'),set())
                if g.get('open_spread') is not None and g['open_spread'] in options:possible.add(g['open_spread'])
                # Canonical paired opening line can disambiguate an observed
                # absolute line, but never choose using the original outcome.
                if g.get('open_spread') in possible:possible={g['open_spread']}
                if len(possible)!=1:reason='OPEN_SPREAD_ORIENTATION_UNVERIFIED'
                else:line=next(iter(possible))*(1 if side=='HOME' else -1)
            else:reason='UNSUPPORTED_MARKET'
            if not reason:
                outcome=grade(m,side,line,g['hp'],g['ap'])
                if outcome!=r['retrospective_rule_result'] or outcome not in ('WIN','LOSS','PUSH'):reason='GRADE_NOT_RECONCILED'
        candidates.append((w,src,gid,side,line,r['retrospective_rule_result'],different,reason,x['status'],r['direction']))
    for w,src,gid,side,line,outcome,different,reason,identity,direction in candidates:
        m,sid,y=w;c=windows[w]
        if gid and physical[m,sid,y,gid]>1:reason='PHYSICAL_GAME_RULE_COLLISION'
        if reason:c[reason]+=1;counts[reason]+=1;continue
        c['grade_verified']+=1;counts['grade_verified']+=1
        if different:c['different_contract_grade_verified']+=1;counts['different_contract_grade_verified']+=1
        counts[identity]+=1
        anchor=None if m=='totals' else side if direction=='PLAY_ON' else ('AWAY' if side=='HOME' else 'HOME')
        records.append({'market':m,'rule_id':sid,'season':y,'source_game_id':src,'game_id':gid,'side':side,'line':line,'grade':outcome,'anchor':anchor,'aligned_home_contract':not different,'identity_status':identity,'historical_selection_certified':False})
    return records,dict(counts),[{'market':m,'rule_id':sid,'season':y,'counts':dict(c),'complete_grade_window':c['grade_verified']==c['original'],'original_membership_certified':False} for (m,sid,y),c in sorted(windows.items())]


def v55_r26i_compare_historical_pair_votes(decisions,crosswalk,fixtures,raw_games,reference_rows,rules,evaluator,*,conflict_teams=()):
    """Compare the independently evaluated paired contract against original
    selected-side occurrences on the matched historical sample. This does not
    certify original row membership (the generator also accepted singletons),
    nor can a selected-only source establish nonfire completeness."""
    conflict_teams=set(conflict_teams)
    refs=defaultdict(set)
    for r in reference_rows:
        k=(int(r['season']),str(r['game_id']));g=fixtures.get(k)
        if g and (r.get('stage1_identity_and_final_match') or g.get('raw_cfbd_verified')) and r.get('field') in ('spread_open','total_open'):
            refs[(*k,r['field'])].update(v for _,x in r['provider_values'] if (v:=num(x)) is not None)
    games_by_team=defaultdict(list)
    for k,g in raw_games.items():
        if not g or not (kick:=clock(g.get('kick'))):continue
        for t,o,pf,pa in ((g['home'],g['away'],g.get('home_score'),g.get('away_score')),(g['away'],g['home'],g.get('away_score'),g.get('home_score'))):
            games_by_team[k[0],t].append((kick,k[1],pf,pa,g.get('completed') is True))
    for rows in games_by_team.values():rows.sort(key=lambda r:(r[0],r[1]))
    rows=[];keys=[];chosen_lines={}
    for k in sorted({(x['season'],x['game_id']) for x in crosswalk.values() if x['game_id']}):
        g=raw_games.get(k);cf=fixtures.get(k)
        if not g or not cf or not (kick:=clock(g.get('kick'))):continue
        spread=cf.get('open_spread');totals=refs.get((*k,'total_open'),set());spreads=refs.get((*k,'spread_open'),set())
        if spread is None and len(spreads)==1:spread=next(iter(spreads))
        total=next(iter(totals)) if len(totals)==1 else None
        chosen_lines[k]={'spreads':spread,'totals':total}
        frame=[]
        for side,t,o in (('HOME',g['home'],g['away']),('AWAY',g['away'],g['home'])):
            row={'Week':g.get('week'),'Is_Home':int(side=='HOME') if g.get('neutral') is False else None,'Opening_Spread':spread*(1 if side=='HOME' else -1) if spread is not None else None,'Opening_Total':total,
                 'Opponent_Subdivision':str(g.get('away_class' if side=='HOME' else 'home_class') or '').upper()}
            if num(g.get('home_elo')) is not None and num(g.get('away_elo')) is not None:row['CFBD_Matchup_Elo_Adv']=(g['home_elo']-g['away_elo'])*(1 if side=='HOME' else -1)
            for team,prefix in ((t,''),(o,'Opp_')):
                hist=[x for x in games_by_team[k[0],team] if x[0]<kick]
                if (k[0],team) in conflict_teams or not hist or any(not x[4] or x[2] is None or x[3] is None for x in hist) or len({x[0] for x in hist})!=len(hist):continue
                last=hist[-1];margins=[x[2]-x[3] for x in hist];row['Team_WinPct_Prior' if not prefix else 'Opp_WinPct_Prior']=sum(1 if x>0 else .5 if x==0 else 0 for x in margins)/len(hist)
                row[prefix+'Days_Since_Last_Game_System']=(kick-last[0]).total_seconds()/86400
                if not prefix:row.update(Team_Game_Number_Prior=len(hist),Prev_Points_For=last[2],Prev_Points_Against=last[3],Pregame_Prev_SU_Margin=margins[-1])
            frame.append(row)
        keys.append(k);rows.extend(frame)
    if not rows:return {'status':'HOLD_R26I_NO_HISTORICAL_PAIRED_INPUTS','bet_authority':0}
    lookup={k:i for i,k in enumerate(keys)};by_market={};by_rule={(r['market'],r['rule_id']):r for r in rules};evaluated={}
    for m in MARKETS:
        relevant=[r for r in rules if r['market']==m];states=v55_r26i_atom_states(rows,m,relevant,evaluator);evaluated[m]=states
        counts=Counter()
        for i,k in enumerate(keys):
            for r in relevant:
                status,_=v55_r26i_vote(m,r['direction'],v55_r26i_rule_state(states[2*i],r),v55_r26i_rule_state(states[2*i+1],r));counts[status]+=1
        by_market[m]=dict(counts)
    compared=Counter();windows=defaultdict(Counter)
    for r in decisions:
        m,y,sid=r['market'],int(r['test_season']),r['rule_id'];w=windows[m,y,sid];rule=by_rule.get((m,sid));x=crosswalk[y,r['source_game_id']];k=(y,x['game_id']);i=lookup.get(k)
        if not rule or i is None:reason='NO_EXACT_RULE_OR_GAME'
        else:
            h,a=evaluated[m][2*i:2*i+2];status,side=v55_r26i_vote(m,r['direction'],v55_r26i_rule_state(h,rule),v55_r26i_rule_state(a,rule))
            line=num(r['archived_market_open_price_unverified']);expected=chosen_lines[k].get(m)
            if m!='h2h' and (line is None or expected is None or (abs(line)!=abs(expected) if m=='spreads' else line!=expected)):reason='ORIGINAL_OPENER_NOT_EXACT'
            elif status=='FIRED':reason='SELECTED_SIDE_MATCH' if side==r['rule_decision_side'] else 'SELECTED_SIDE_DIFFERENT'
            else:reason=status
        w[reason]+=1;compared[reason]+=1
    return {'status':'R26I_HISTORICAL_PAIRED_VOTES_COMPARED','games':len(keys),'by_market':by_market,'original_decision_comparison':dict(compared),'windows':[{'market':m,'season':y,'rule_id':sid,'counts':dict(c)} for (m,y,sid),c in sorted(windows.items())],'selected_sample_only':True,'original_population_membership_certified':False,'historical_feature_vintage_certified':False,'bet_authority':0}


def v55_r26j_same_contract_overlay(histories,row_verified,existing,baseline_rows,new_rows,exact_rules):
    """Only bridge independently regraded R26I rows that corroborate the exact
    current saved rule occurrence and its independent R7 grade check. R26H-only
    records are not restored by assumption. No old receipt is overwritten.
    Conflicting new rows are isolated at physical rule/game key and source key.
    This supplies reference evidence only, not selection or vintage proof.
    """
    from collections import Counter,defaultdict
    fields=('market','rule_id','season','game_id','side','line','grade','anchor','aligned_home_contract')
    baseline=defaultdict(set);incoming=defaultdict(list);source_keys=defaultdict(set)
    for raw in baseline_rows:
        if len(raw)!=len(fields):raise ValueError('R26J_BAD_R26H_RECORD')
        r=dict(zip(fields,raw));k=(r['market'],r['rule_id'],int(r['season']),str(r['game_id']))
        baseline[k].add(tuple(r[f] for f in fields[4:]))
    for r in new_rows:
        k=(r['market'],r['rule_id'],int(r['season']),str(r['game_id']))
        incoming[k].append(r)
        source_keys[k[:3]+(str(r['source_game_id']),)].add(k)
    merged={o:dict(v) for o,v in existing.items()};added=defaultdict(dict);counts=Counter();conflicts=[]
    for k,rs in incoming.items():
        m,sid,y,g=k;o=('SYSTEM_MINER',sid,m);hk=(y,g)
        values={tuple(r[f] for f in fields[4:]) for r in rs}
        source_conflict=any(len(source_keys[k[:3]+(str(r['source_game_id']),)])!=1 for r in rs)
        if len(rs)!=1 or len(values)!=1 or source_conflict or (k in baseline and baseline[k]!=values):
            counts['CONFLICTING_OR_DUPLICATE_REGRADES']+=len(rs)
            if len(conflicts)<30:conflicts.append(list(k))
            continue
        r=rs[0];v=(r['side'],r['line'],r['grade'])
        if not (2013<=y<=2025 and (m,sid) in exact_rules and r.get('aligned_home_contract') is True and r.get('identity_status') in ('MATCHED_PINNED_CANONICAL','MATCHED_CFBD_RAW_ONLY')):
            counts['DIFFERENT_OR_UNVERIFIED_CONTRACT']+=1;continue
        if m not in ('spreads','totals'):
            counts['MONEYLINE_PRICE_SCOPE_NOT_INFERRED']+=1;continue
        if histories.get(o,{}).get(hk)!=v or row_verified.get(o,{}).get(hk)!=v:
            counts['NO_EXACT_CURRENT_SAVED_AND_VERIFIED_OCCURRENCE']+=1;continue
        if hk in merged.get(o,{}):
            if merged[o][hk]!=v:counts['EXISTING_REFERENCE_CONFLICT']+=1
            else:counts['ALREADY_CORROBORATED']+=1
            continue
        merged.setdefault(o,{})[hk]=v;added[o][hk]=v;counts['NEW_SAME_CONTRACT_REFERENCE']+=1
    return merged,{'status':'R26J_SAME_CONTRACT_REFERENCE_ROWS_CONNECTED','counts':dict(counts),'prior_baseline_records':sum(map(len,baseline.values())),'new_receipt_records':len(new_rows),'baseline_only_keys_retained_in_immutable_source':sum(k not in incoming for k in baseline),'conflict_examples':conflicts,'added_reference_rows':sum(map(len,added.values())),'affected_systems':len(added),'previous_reference_rows_preserved':sum(map(len,existing.values())),'result_reference_rows':sum(map(len,merged.values())),'regression_hold_not_cleared':True,'whole_cohort_required':True,'selection_certified':False,'research_only':True,'bet_authority':0},dict(added)
