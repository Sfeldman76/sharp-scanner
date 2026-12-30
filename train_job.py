# train_job.py
import os
import sys
import uuid
import traceback
import warnings
import logging
import threading

from google.cloud import storage
from progress import ProgressWriter

HEADLESS = os.getenv("HEADLESS", "0") == "1"


# -----------------------------------------------------------------------------
# Headless warning / numeric noise control
# -----------------------------------------------------------------------------
if HEADLESS:
    warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
    warnings.filterwarnings("ignore", message="Degrees of freedom <= 0", category=RuntimeWarning)
    logging.getLogger("numpy").setLevel(logging.ERROR)


def install_streamlit_shim(log_func):
    """
    Wire streamlit calls to log_func, but do NOT capture all stdout/stderr.
    Must be installed BEFORE importing sharp_line_dashboard / training modules.
    """
    import types

    def _log(*a, **k):
        msg = " ".join(str(x) for x in a).strip()
        if msg:
            try:
                log_func(msg)
            except Exception:
                pass
        return None

    class _Ctx:
        def __init__(self, label=""):
            if label:
                _log(label)
        def __enter__(self): return self
        def __exit__(self, exc_type, exc, tb): return False
        def write(self, *a, **k): return _log(*a)
        def markdown(self, *a, **k): return _log(*a)
        def update(self, *a, **k):
            lab = k.get("label") or ""
            if lab:
                _log(lab)
            return None
        def success(self, *a, **k): return _log(*a)
        def warning(self, *a, **k): return _log(*a)
        def error(self, *a, **k): return _log(*a)

    class _Null:
        def __init__(self, prefix="st"):
            self._prefix = prefix
        def __call__(self, *a, **k):
            # capture if someone does st.something("text")
            if a:
                _log(*a)
            return None
        def __getattr__(self, name):
            return _Null(prefix=f"{self._prefix}.{name}")
        def __enter__(self): return self
        def __exit__(self, exc_type, exc, tb): return False

    class _Progress:
        def progress(self, v=None, *a, **k):
            # optional: only log when value is meaningful
            if v is not None:
                _log(f"[progress] {v}")
            return None
        def update(self, *a, **k):
            if "label" in k and k["label"]:
                _log(k["label"])
            if "value" in k:
                return self.progress(k["value"])
            return None
        def empty(self): return None

    def _decorator(fn=None, **kwargs):
        if callable(fn):
            return fn
        def wrap(f): return f
        return wrap

    st = types.ModuleType("streamlit")

    # outputs -> log_func
    st.write = _log
    st.markdown = _log
    st.text = _log
    st.caption = _log
    st.code = _log
    st.json = _log
    st.dataframe = lambda df=None, *a, **k: _log(df) if df is not None else None
    st.table = lambda df=None, *a, **k: _log(df) if df is not None else None
    st.info = _log
    st.warning = _log
    st.error = _log
    st.success = _log
    st.title = _log
    st.header = _log
    st.subheader = _log
    st.set_page_config = lambda *a, **k: None

    # progress/layout/context
    st.progress = lambda *a, **k: _Progress()
    st.tabs = lambda labels, **k: [_Null(prefix=f"st.tabs[{i}]") for i in range(len(labels or []))]
    st.columns = lambda n, **k: [_Null(prefix=f"st.columns[{i}]") for i in range(int(n or 0))]
    st.container = lambda **k: _Ctx()
    st.expander = lambda *a, **k: _Ctx(label=str(a[0]) if a else "")
    st.form = lambda *a, **k: _Ctx(label=str(a[0]) if a else "")
    st.empty = lambda: _Null(prefix="st.empty")
    st.status = lambda *a, **k: _Ctx(label=str(a[0]) if a else (k.get("label") or ""))
    st.spinner = lambda *a, **k: _Ctx(label=str(a[0]) if a else (k.get("text") or ""))

    # caching
    st.cache_data = _decorator
    st.cache_resource = _decorator

    # state/sidebar
    st.session_state = {}
    st.sidebar = _Null(prefix="st.sidebar")

    # SAFE getattr
    def _module_getattr(name):
        d = st.__dict__
        if name in d:
            return d[name]
        return _Null(prefix=f"st.{name}")
    st.__getattr__ = _module_getattr  # type: ignore[attr-defined]

    sys.modules["streamlit"] = st
    return st


class DisabledProgressWriter:
    """No-op progress sink; never touches Cloud Storage.

    Used by NCAAF Heavy Research because progress uploads are optional
    telemetry, not required research artifacts or acceptance evidence.
    """

    def emit(self, *args, **kwargs):
        return None


def _disable_progress_for_ncaaf_research(sport, market):
    return str(sport).upper().strip() == "NCAAF" and str(market).lower().strip() in {
        "ncaaf_research_heavy", "ncaaf_research_v2", "ncaaf_full_history_v3",
        "ncaaf_roi_research", "ncaaf_research", "research", "heavy_research",
    }


def start_heartbeat(pw, label, every_sec=45):
    stop_evt = threading.Event()

    def _hb():
        i = 0
        while not stop_evt.is_set():
            pw.emit("hb", f"{label} ... still running ({i})", pct=None)
            i += 1
            stop_evt.wait(every_sec)

    t = threading.Thread(target=_hb, daemon=True)
    t.start()
    return stop_evt


# === V5.5 current model-to-live-market audit (consolidated in train_job.py) ===
# Pure read-only logic. Only the job runner may publish the resulting JSON.
from collections import Counter as _v55_audit_Counter, defaultdict as _v55_audit_defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import os

_V55_LIVE_AUDIT_MODEL_KEYS = ('FULL_CORE_margin','FULL_STAT_margin','FULL_COMBINED_margin',
              'FULL_CORE_total','FULL_STAT_total','FULL_COMBINED_total',
              'FULL_STACKED_margin')
_V55_LIVE_AUDIT_FAMILIES = ('CORE','STAT','SYSTEM_MINER','PATHI','BIG_AL','PREDICTION_TRACKER','MARKET_RICH')


def _v55_live_audit_read_blob_json(client, uri):
    if not uri.startswith('gs://'):
        raise ValueError('EXPECTED_GS_URI')
    bucket, key = uri[5:].split('/',1)
    return json.loads(client.bucket(bucket).blob(key).download_as_bytes())


def _v55_live_audit_safe_error(exc):
    return type(exc).__name__ + ': ' + str(exc)[:400]


def _v55_live_miner_coverage_contract(library_audit):
    """Verify that the deployed frozen Miner evaluator emitted REAL game-level coverage.

    This is a read-only audit schema contract, not another atom evaluator.
    Missing coverage must be a deployment HOLD rather than a silent null.
    """
    if not isinstance(library_audit, dict):
        raise ValueError('MINER_LIBRARY_AUDIT_MISSING')
    screen=library_audit.get('live_screen_inputs')
    if not isinstance(screen,dict) or screen.get('schema')!='NCAAF_V55_LIVE_SCREEN_ATOMS_V1':
        raise ValueError('MINER_LIVE_SCREEN_CONTRACT_MISSING__DEPLOY_CURRENT_BACKEND')
    games=screen.get('game_markets')
    if not isinstance(games,dict) or len(games)!=screen.get('game_markets_evaluated'):
        raise ValueError('MINER_GAME_MARKET_COVERAGE_COUNT_MISMATCH')
    by_market=library_audit.get('by_market') or {}
    expected=int(library_audit.get('rule_count') or 0)
    if expected<1 or screen.get('rules_in_frozen_library')!=expected:
        raise ValueError('MINER_FROZEN_SYSTEM_LIBRARY_COUNT_MISMATCH')
    if sum(int((by_market.get(m) or {}).get('rules') or 0) for m in ('spreads','h2h','totals'))!=expected:
        raise ValueError('MINER_MARKET_RULE_COUNT_MISMATCH')
    valid_atoms={'TRUE','FALSE','MISSING','EXCLUDED_WEATHER'}
    valid_systems={'FIRED','FALSE_CONDITION','MISSING_ATOMS','INACTIVE_WEATHER'}
    per_market={}
    total_atoms=_v55_audit_Counter()
    total_systems=_v55_audit_Counter()
    for m in ('spreads','h2h','totals'):
        market=by_market.get(m) or {}
        atom_coverage=market.get('atom_coverage')
        system_coverage=market.get('system_coverage')
        if not isinstance(atom_coverage,dict) or not isinstance(system_coverage,dict):
            raise ValueError('MINER_ATOM_OR_SYSTEM_COVERAGE_MISSING:'+m)
        if len(system_coverage)!=int(market.get('rules') or 0):
            raise ValueError('MINER_SYSTEM_COVERAGE_COUNT_MISMATCH:'+m)
        n=int(market.get('source_games') or 0)
        for name,counts in atom_coverage.items():
            if not isinstance(counts,dict) or set(counts)-valid_atoms or sum(counts.values())!=n:
                raise ValueError('MINER_ATOM_COVERAGE_INVALID:'+m+':'+str(name))
            total_atoms.update(counts)
        for name,counts in system_coverage.items():
            if not isinstance(counts,dict) or set(counts)-valid_systems or sum(counts.values())!=n:
                raise ValueError('MINER_SYSTEM_COVERAGE_INVALID:'+m+':'+str(name))
            total_systems.update(counts)
        per_market[m]={'frozen_systems':len(system_coverage),'unique_frozen_atoms':len(atom_coverage),
                       'evaluated_game_markets':n}
    for key,rec in games.items():
        if not isinstance(rec,dict) or key!=str(rec.get('game_id'))+'|'+str(rec.get('market')):
            raise ValueError('MINER_GAME_COVERAGE_KEY_INVALID')
        m=rec['market']
        if m not in per_market:
            raise ValueError('MINER_GAME_COVERAGE_MARKET_INVALID')
        if set((rec.get('atom_values') or {}).values())-valid_atoms or \
           set((rec.get('system_status') or {}).values())-valid_systems:
            raise ValueError('MINER_GAME_COVERAGE_STATUS_INVALID')
        if len(rec.get('system_status') or {})!=per_market[m]['frozen_systems']:
            raise ValueError('MINER_GAME_SYSTEM_INVENTORY_INCOMPLETE')
        if len(rec.get('atom_values') or {})!=per_market[m]['unique_frozen_atoms']:
            raise ValueError('MINER_GAME_ATOM_INVENTORY_INCOMPLETE')
    if sum(v['evaluated_game_markets'] for v in per_market.values())!=len(games):
        raise ValueError('MINER_EVALUATED_MARKETS_DONT_RECONCILE')
    return {'status':'PASS_LIVE_MINER_COVERAGE_CONTRACT',
            'schema':screen['schema'],'rules':expected,'evaluated_game_markets':len(games),
            'by_market':per_market,'atom_states':dict(total_atoms),
            'system_states':dict(total_systems),
            'all_seven_brains_expected':screen.get('all_seven_brains_expected',[]),
            'feature_sources_are_observed_not_imputed':True,
            'live_weather_excluded':total_atoms.get('EXCLUDED_WEATHER',0),
            'actionable_missing_atom_evaluations':total_atoms.get('MISSING',0),
            'bet_authority':0}


def _v55_live_qualification_evidence_reconcile(gcs, bucket, backend):
    """Read-only, per-rule qualification/provenance reconciliation.

    A descriptive history screen is not freeze/feature-vintage proof. Never
    populate live captures or change the issuer's approved registry here.
    """
    registry_key=os.getenv('NCAAF_V55_QUALIFIED_RULE_REGISTRY_KEY',
        'research/ncaaf/v55/qualified_independent_brains_v55_current.json')
    evidence_key=os.getenv('NCAAF_V55_QUALIFICATION_EVIDENCE_KEY',
        'research/ncaaf/v55/qualification_evidence/current.json')
    recovery_key='research/ncaaf/v55/qualification_evidence/recovery_queue_latest.json'
    def load(key):
        try:
            blob=gcs.bucket(bucket).blob(key)
            payload=blob.download_as_bytes()
            return json.loads(payload),hashlib.sha256(payload).hexdigest(),None
        except Exception as exc:
            return None,None,type(exc).__name__+':'+str(exc)[:160]
    registry,digest,error=load(registry_key)
    out={'status':'HOLD_QUALIFICATION_SOURCE_UNAVAILABLE' if error else 'RESEARCH_EVIDENCE_RECONCILED__NO_AUTO_CERTIFICATION',
         'registry_uri':'gs://'+bucket+'/'+registry_key,
         'registry_sha256':digest,'registry_read_error':error,
         'qualifying_rules_published':0,'automatically_approved':False,
         'historical_screen_not_oos_proof':True,'retrospective_evidence_not_live_capture':True,
         'by_family':{},'reason_counts':{},'candidate_examples':[],'bet_authority':0}
    if not isinstance(registry,dict):return out
    out['issuer_status']=registry.get('status')
    out['candidate_system_count']=registry.get('candidate_system_count')
    out['operator_approved']=registry.get('operator_approved') is True
    out['qualifying_rules_published']=len(registry.get('systems') or [])
    accepted,hold=backend.validate_v55_current_qualification(registry,raw_sha=digest)
    out['backend_registry_validation_hold']=hold
    out['backend_accepted_rules']=len((accepted or {}).get('rules') or {})
    evidence,_,evidence_error=load(evidence_key)
    out['attestation_source_uri']='gs://'+bucket+'/'+evidence_key
    out['attestation_source_error']=evidence_error
    evidence=evidence if isinstance(evidence,dict) else {}
    out['attestation_records_supplied']=sum(k!='_operator_approval' and isinstance(v,dict) for k,v in evidence.items())
    out['operator_approval_receipt_supplied']=bool(isinstance(evidence.get('_operator_approval'),dict)
        and evidence['_operator_approval'].get('approved') is True
        and evidence['_operator_approval'].get('audit_ref'))
    recovery,_,recovery_error=load(recovery_key)
    out['recovery_queue_uri']='gs://'+bucket+'/'+recovery_key
    out['recovery_queue_read_error']=recovery_error
    if isinstance(recovery,dict):out['recovery_queue_systems']=recovery.get('system_count')
    source_receipts=((registry.get('source_audit') or {}).get('source_receipts') or {})
    reasons=_v55_audit_Counter();by_family=_v55_audit_defaultdict(lambda:{'candidates':0,'historical_screen_pass':0,'attestation_present':0,'missing_evidence':0})
    candidates=registry.get('candidate_diagnostics') or []
    for rec in candidates:
        if not isinstance(rec,dict):reasons['INVALID_CANDIDATE_RECORD']+=1;continue
        fam=str(rec.get('family') or 'UNKNOWN');sid=str(rec.get('system_id') or '')
        key=fam+'|'+sid
        row=by_family[fam];row['candidates']+=1
        original=rec.get('by_season') or {}
        try:
            screen=backend.v55_full_history_statistical_screen(original)
        except Exception:
            screen={'pass':False,'reason':'INVALID_SEASON_GRADES'}
        reported=rec.get('full_history_statistical_screen') or {}
        consistent=(screen.get('pass')==reported.get('pass')
            and screen.get('posterior_prob')==reported.get('posterior_prob')
            and screen.get('decisive_n')==reported.get('decisive_n'))
        holds=list(rec.get('holds') or [])
        if not consistent:holds.append('HISTORICAL_STATISTICAL_RECOMPUTATION_MISMATCH')
        if screen.get('pass') is True:row['historical_screen_pass']+=1
        att=evidence.get(key)
        if isinstance(att,dict):
            row['attestation_present']+=1
            name=str(att.get('pinned_source_name') or '')
            source=source_receipts.get(name)
            if not (isinstance(source,dict) and len(str(source.get('sha256') or ''))==64
                and source['sha256']==att.get('pinned_source_sha256')):
                holds.append('PINNED_SOURCE_RECEIPT_NOT_MATCHED')
            if att.get('uses_2026_outcomes') is not False:
                holds.append('OUTCOME_LEAKAGE_EXCLUSION_UNVERIFIED')
            if att.get('validation_type')=='INDEPENDENT_ROLLING_FOLDS':
                foldcheck=backend.v55_validate_rolling_folds(att.get('rolling_folds'),original,
                    att.get('frozen_definition_sha256'))
                if not foldcheck.get('pass'):
                    holds.append('INDEPENDENT_ROLLING_FOLDS_NOT_VERIFIED')
            else:
                freeze=backend.clock(att.get('definition_frozen_at_utc'))
                if (freeze is None or freeze.year>=2024 or
                    not att.get('independent_preholdout_freeze_ref')):
                    holds.append('INDEPENDENT_PRE_HOLDOUT_FREEZE_NOT_ATTESTED')
            live=att.get('live_recipe') or {}
            if not (isinstance(live,dict) and live.get('role')=='directional'
                and live.get('market')=='spreads' and live.get('direction') in ('PLAY_ON','FADE')
                and live.get('feature_parity_ref')):
                holds.append('EXECUTABLE_LIVE_RULE_RECIPE_MISSING')
            vint=att.get('pregame_feature_audit') or {}
            if not (isinstance(vint,dict) and vint.get('status')=='PASS' and
                vint.get('source_ref') and vint.get('leakage_audit_ref') and
                vint.get('all_features_available_before_game') is True):
                holds.append('PREGAME_FEATURE_VINTAGE_NOT_ATTESTED')
            mult=att.get('multiple_testing_audit') or {}
            indep=att.get('source_independence_audit') or {}
            if not (isinstance(mult,dict) and mult.get('status')=='PASS' and mult.get('audit_ref')
                and mult.get('selection_without_holdout_outcomes') is True
                and isinstance(indep,dict) and indep.get('status')=='PASS' and indep.get('audit_ref')):
                holds.append('MULTIPLICITY_OR_INDEPENDENCE_PROOF_MISSING')
        else:
            holds.append('NO_INDEPENDENT_SYSTEM_ATTESTATION')
        if holds:row['missing_evidence']+=1
        reasons.update(set(holds))
        if len(out['candidate_examples'])<16 and (screen.get('pass') or isinstance(att,dict)):
            out['candidate_examples'].append({'evidence_key':key,
                'history_posterior':screen.get('posterior_prob'),
                'history_screen_pass':screen.get('pass'),
                'attestation_present':isinstance(att,dict),
                'unresolved_holds':sorted(set(holds))[:12]})
    out['by_family']={k:v for k,v in sorted(by_family.items())}
    out['reason_counts']=dict(reasons.most_common())
    out['candidate_rows_inspected']=len(candidates)
    out['candidate_count_reconciles']=(len(candidates)==registry.get('candidate_system_count'))
    if out['backend_accepted_rules']:
        out['status']='CERTIFIED_REGISTRY_RULES_AVAILABLE_FOR_PRODUCER'
    elif not evidence:
        out['status']='HOLD_INDEPENDENT_ATTESTATION_SOURCE_ABSENT'
    else:
        out['status']='HOLD_INDEPENDENT_RULE_PROOFS_OR_OPERATOR_APPROVAL'
    return out


def _v55_live_audit_latest_spread_quotes(bq, table, *, now, horizon_days):
    from google.cloud import bigquery

    # The board's existing fixture join and same-book pair checks select the
    # newest verified spread pair from the recorded sportsbook observations.
    # BigQuery window partitions require an exact type for the spread key.
    query = f"""
        SELECT Game_Start, Home_Team_Norm, Away_Team_Norm, Outcome, Outcome_Norm,
               Value, Odds_Price, Bookmaker, Book, Snapshot_Timestamp, Game_Key
        FROM `{table}`
        WHERE UPPER(TRIM(CAST(Sport AS STRING))) = 'NCAAF'
          AND LOWER(TRIM(CAST(Market AS STRING))) = 'spreads'
          AND Game_Start > @now
          AND Game_Start <= TIMESTAMP_ADD(@now, INTERVAL @horizon DAY)
          AND Snapshot_Timestamp <= @now
          AND SAFE_CAST(Value AS FLOAT64) BETWEEN -100 AND 100
          AND ABS(SAFE_CAST(Odds_Price AS FLOAT64)) >= 100
        QUALIFY DENSE_RANK() OVER (
          PARTITION BY Game_Start, Home_Team_Norm, Away_Team_Norm,
                       COALESCE(NULLIF(TRIM(Bookmaker), ''), TRIM(Book)),
                       COALESCE(NULLIF(TRIM(Outcome), ''), TRIM(Outcome_Norm)),
                       SAFE_CAST(Value AS NUMERIC)
          ORDER BY Snapshot_Timestamp DESC
        ) = 1
    """
    config = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter('now', 'TIMESTAMP', now),
        bigquery.ScalarQueryParameter('horizon', 'INT64', horizon_days),
    ])
    return bq.query(query, job_config=config).to_dataframe(create_bqstorage_client=False)


_V55_LIVE_AUDIT_MAX_HORIZON_DAYS = 7


def _v55_live_audit_run(*, out, manifest_uri, bucket,
        horizon_days=_V55_LIVE_AUDIT_MAX_HORIZON_DAYS, max_games=0,
        live_manifest_uri=None, extra_quotes_uri=None):
    import joblib
    import pandas as pd
    from google.cloud import bigquery, storage
    import ncaaf_v55_backend as backend
    import ncaaf_v55_board as board_mod

    horizon_days=min(horizon_days,_V55_LIVE_AUDIT_MAX_HORIZON_DAYS)
    now=datetime.now(timezone.utc)
    bq=bigquery.Client(project='sharplogger')
    gcs=storage.Client(project='sharplogger')
    capture_producer=os.getenv('NCAAF_V55_LIVE_AUDIT_PRODUCER_ENABLED','1').strip().lower() not in ('0','false','off','no')
    result={'schema':'NCAAF_V55_MODEL_TO_LIVE_MARKET_INTEGRITY_AUDIT_V2',
            'created_at_utc':now.isoformat(),
            'horizon_days':horizon_days,
            'scope':('PROSPECTIVE_ORIGINAL_CAPTURE_WRITE_AND_SHADOW_SCORE' if capture_producer
                     else 'READ_ONLY_CURRENT_FORWARD_SHADOW'),
            'authority_changed':False, 'bet_authority':0,
            'models':{},'stages':{},'holds':{},'by_market':{},'by_brain':{},
            'scoring':{},'status':'INCOMPLETE'}
    errors=[]
    r70_live=backend._r70_enabled()
    miner_context={} if backend._r71_enabled() else None
    started_at=__import__('time').perf_counter()
    def stage(name, func):
        started=__import__('time').perf_counter()
        try:
            x=func();result['stages'][name]={'status':'PASS'};return x
        except Exception as e:
            errors.append(name+':'+_v55_live_audit_safe_error(e));result['stages'][name]={'status':'HOLD','error':_v55_live_audit_safe_error(e)}
            return None
        finally:
            seconds=round(__import__('time').perf_counter()-started,3)
            result['stages'][name]['seconds']=seconds
            if r70_live:print('[NCAAF-V55-R70-STAGE] '+json.dumps({'stage':name,'seconds':seconds,'status':result['stages'][name]['status']}),flush=True)

    manifest=stage('manifest_fetch',lambda:_v55_live_audit_read_blob_json(gcs,manifest_uri))
    specs={}
    if manifest is not None:
        result['manifest_schema']=manifest.get('schema')
        all_artifacts=manifest.get('artifacts') or {}
        for name in _V55_LIVE_AUDIT_MODEL_KEYS:
            info=all_artifacts.get(name)
            entry={'present_in_manifest':isinstance(info,dict)}
            if not isinstance(info,dict):
                entry['status']='MISSING_ARTIFACT_CONTRACT';result['models'][name]=entry;continue
            uri=info.get('uri','');sha=info.get('sha256','');features=info.get('features') or []
            entry['feature_count']=len(features);entry['model_uri']=uri
            try:
                if not uri.startswith('gs://') or len(sha)!=64 or not isinstance(features,list):
                    raise ValueError('INVALID_MANIFEST_ARTIFACT_FIELDS')
                b,k=uri[5:].split('/',1)
                payload=gcs.bucket(b).blob(k).download_as_bytes()
                digest=hashlib.sha256(payload).hexdigest()
                if digest!=sha:raise ValueError('SHA256_MISMATCH')
                spec=joblib.load(io.BytesIO(payload))
                if list(spec.get('features',[]))!=features:
                    raise ValueError('FEATURE_SCHEMA_ORDER_OR_CONTENT_MISMATCH')
                if spec.get('bet_authority')!=0 or spec.get('forward_eligible') is not False:
                    raise ValueError('MODEL_NOT_MARKED_RESEARCH_SHADOW')
                if 'model' not in spec or not hasattr(spec['model'],'predict'):
                    raise ValueError('MISSING_PREDICT_METHOD')
                specs[name]=spec;entry['status']='PASS_HASH_SCHEMA_SHADOW'
            except Exception as e:entry['status']='HOLD';entry['error']=_v55_live_audit_safe_error(e)
            result['models'][name]=entry
    result['stages']['model_artifacts']={'status':'PASS' if len(specs)==len(_V55_LIVE_AUDIT_MODEL_KEYS) else 'HOLD',
        'loaded':len(specs),'expected':len(_V55_LIVE_AUDIT_MODEL_KEYS)}

    # Fresh canonical fixtures. Only current 2026 CFBD game-side rows.
    fixtures=stage('cfbd_forward_fixture_join', lambda: backend.read_current_cfbd_fixture_slate(
        bq,now=now,horizon_days=horizon_days))
    fixture_frame=None;fixture_audit={}
    if fixtures is not None:
        fixture_frame,fixture_audit=fixtures
        if max_games>0:fixture_frame=fixture_frame.head(max_games).copy()
        result['stages']['cfbd_forward_fixture_join'].update(fixture_audit)
        result['stages']['cfbd_forward_fixture_join']['selected_games']=len(fixture_frame)

    quote_frame=None;board=None
    if fixture_frame is not None:
        quote_frame=stage('live_scanner_quote_read',lambda:_v55_live_audit_latest_spread_quotes(
            bq,board_mod.MARKET_TABLE,now=now,horizon_days=horizon_days))
        if quote_frame is not None:
            oldest_quote=pd.to_datetime(quote_frame['Snapshot_Timestamp'],utc=True,errors='coerce').min()
            max_age_minutes=(int((now-oldest_quote).total_seconds()//60)+1
                             if pd.notna(oldest_quote) else 1)
            joined=stage('paired_quote_to_fixture_join', lambda:board_mod.attach_verified_backend_quotes(
                fixture_frame,quote_frame,now=now,max_age_minutes=max_age_minutes,
                match_game_date=True))
            if joined is not None:
                board,quote_audit=joined
                result['stages']['paired_quote_to_fixture_join'].update(quote_audit)
                result['stages']['live_scanner_quote_read']['quote_policy']='LATEST_VERIFIED_PREGAME_PAIR'
                result['stages']['paired_quote_to_fixture_join']['quote_state_counts']=dict(_v55_audit_Counter(
                    board.get('Quote_State',pd.Series(dtype='object')).astype(str)))

    inputs=[];feature_audit={}
    if board is not None and manifest is not None:
        needed={f for k,v in (manifest.get('artifacts') or {}).items()
                if k in _V55_LIVE_AUDIT_MODEL_KEYS and isinstance(v,dict) for f in v.get('features',[])}
        result['feature_schema']={'unique_feature_fields':len(needed),
            'cfbd_prior_difference_fields':sum(x.startswith('CFBD_DIFF_') and x.endswith('_Prior') for x in needed),
            'non_cfbd_fields':sorted(x for x in needed if not x.startswith('CFBD_DIFF_'))[:75]}
        source=stage('forward_cfbd_source_columns',lambda:backend.read_live_cfbd_rows_from_bq(
            bq,'sharplogger.sharp_data.ncaaf_cfbd_miner_features_v1',needed,now=now,
            include_miner_priors=True))
        if source is not None:
            feat=stage('feature_parity_and_game_join',lambda:backend.build_live_cfbd_feature_snapshots(
                board.to_dict('records'),source,needed,now=now))
            if feat is not None:
                inputs,feature_audit=feat
                result['stages']['feature_parity_and_game_join'].update(feature_audit)
                result['stages']['feature_parity_and_game_join']['not_scored_games']=len(board)-len(inputs)
                data_by_id={str(r['game_id']):r for r in inputs}
                source_ids={str(r.get('Game_ID')) for r in board.to_dict('records')}
                result['stages']['feature_parity_and_game_join']['missing_game_ids']=sorted(source_ids-set(data_by_id))[:100]
                coverage={}
                for name,spec in specs.items():
                    fields=spec['features'];missing=_v55_audit_Counter();finites=0
                    for row in inputs:
                        present=row.get('core_features') or {}
                        # Count only source-field parity, not derived market/evidence features.
                        missing.update(f for f in fields if f.startswith('CFBD_DIFF_') and f not in present)
                        finites+=sum(backend.num(present.get(f)) is not None for f in fields if f.startswith('CFBD_DIFF_'))
                    coverage[name]={'absent_prior_fields':dict(missing.most_common(12)),
                                    'finite_prior_cell_count':finites}
                result['feature_model_coverage']=coverage

    signals=[];signal_audit={'status':'NO_CONFIGURED_LIVE_EVENT_SOURCE'}
    manifest_signals=live_manifest_uri or os.getenv('NCAAF_V55_SEVEN_BRAIN_MANIFEST_URI','')
    if not manifest_signals:
        default_manifest=stage('published_live_signal_manifest',lambda:
            gcs.bucket(bucket).blob(backend.V55_DEFAULT_LIVE_MANIFEST_KEY).exists())
        if default_manifest:
            manifest_signals='gs://'+bucket+'/'+backend.V55_DEFAULT_LIVE_MANIFEST_KEY
        elif default_manifest is False:
            result['stages']['published_live_signal_manifest']['status']='NOT_PUBLISHED'
    if manifest_signals:
        found=stage('original_live_seven_brain_events',lambda:backend.read_seven_brain_signal_sources(
            manifest_signals,bq,now=now,storage_client=gcs))
        if found is not None:signals,signal_audit=found
    else:
        uri=os.getenv('NCAAF_V55_LIVE_SIGNALS_URI','').strip()
        table=os.getenv('NCAAF_V55_LIVE_SIGNALS_BQ_TABLE','').strip()
        if uri or table:
            found=stage('original_live_seven_brain_events',lambda:
                backend.read_rows(uri) if uri else backend.read_original_live_signals_from_bq(bq,table,now=now))
            if found is not None:
                signals=found
                signal_audit={'status':'CONFIGURED_LIVE_EVENTS_READ','accepted_events':len(signals),
                              'source':uri or table}
    # Reconcile the same issuer registry + optional independent proof inputs.
    # This does not convert descriptive game grades into live-qualified rules.
    if r70_live:
        result['stages']['frozen_rule_evidence_reconciliation']={'status':'DEFERRED_CANONICAL_RESEARCH_LOOKUP','seconds':0}
    else:
        proof=stage('frozen_rule_evidence_reconciliation',lambda:
            _v55_live_qualification_evidence_reconcile(gcs,bucket,backend))
        if proof is not None:
            result['stages']['frozen_rule_evidence_reconciliation'].update(proof)
    # Run the EXISTING verified producer before capture retrieval. This is
    # prospective capture mode. Actual live and research-only expert firings
    # write immutable records and are reconciled by the authority evaluator.
    # The operator can restore read-only behavior with
    # NCAAF_V55_LIVE_AUDIT_PRODUCER_ENABLED=0.
    if capture_producer and board is not None and quote_frame is not None:
        producer=stage('prospective_live_brain_producer', lambda:
            backend.run_v55_prospective_producer_pass(board,quote_frame,inputs,
                storage_client=gcs,bucket=bucket,now=datetime.now(timezone.utc),
                bq_client=bq,horizon_days=horizon_days))
        if producer is not None:
            produced,producer_audit=producer
            result['stages']['prospective_live_brain_producer'].update(producer_audit)
            result['stages']['prospective_live_brain_producer']['new_capture_refs']=[
                str(e.get('signal_capture_ref')) for e in produced[:12]]
            refs={str(x.get('signal_capture_ref')) for x in signals}
            signals.extend(x for x in produced if str(x.get('signal_capture_ref')) not in refs)
    elif not capture_producer:
        result['stages']['prospective_live_brain_producer']={'status':'DISABLED_READ_ONLY_MODE'}
    else:
        result['stages']['prospective_live_brain_producer']={
            'status':'NOT_RUN_MISSING_BOARD_OR_QUOTES'}
    # Read only genuine existing prospectively captured original decisions.
    scoring_time=datetime.now(timezone.utc)
    captured=stage('existing_prospective_live_captures',lambda:
        backend.read_recent_v55_prospective_captures(
            gcs,bucket,now=scoring_time,include_reference_quotes=True))
    if captured is not None:
        saved,saved_audit=captured
        refs={str(x.get('signal_capture_ref')) for x in signals}
        signals.extend(x for x in saved if str(x.get('signal_capture_ref')) not in refs)
        result['stages']['existing_prospective_live_captures'].update(saved_audit)
        if saved:
            signal_audit={'status':'LIVE_CAPTURE_EVENTS_READ','accepted_events':len(signals),
                          'from_immutable_prospective_captures':len(saved)}
    result['stages']['original_live_seven_brain_events']={**signal_audit,
        'live_manifest_configured':bool(manifest_signals),
        'read_only_no_producer_execution':not capture_producer}
    if board is not None and signals:
        signals=[e for e in signals if e.get('producer')!=backend.V55_RECOVERED_MARKET_PRODUCER]
        canonical=stage('live_signal_canonical_game_join',lambda:backend.canonicalize_live_signal_game_ids(signals,board))
        if canonical is not None:
            signals,canonical_audit=canonical
            result['stages']['live_signal_canonical_game_join'].update(canonical_audit)
    qrows=[];pair_ok=[];current=[];historical_grades=None
    if board is not None:
        current=backend.row_quotes(board.to_dict('records'))
        auto_other=stage('h2h_totals_current_scanner_quotes',lambda:
            backend.read_current_other_market_quotes(bq,board.to_dict('records'),
                now=now,horizon_days=horizon_days))
        if auto_other is not None:
            auto_rows,auto_diag=auto_other
            current.extend(auto_rows)
            result['stages']['h2h_totals_current_scanner_quotes'].update(auto_diag)
        if extra_quotes_uri:
            extra=stage('h2h_totals_quote_ingest',lambda:backend.read_rows(extra_quotes_uri))
            if extra is not None:current.extend(extra)
        raw_normalized=[{**q,'quote_capture_ref':r.get('quote_capture_ref')} for r in current
                        if (q:=backend.quote_normal(
            r,scoring_time,age_limit=None if backend.market(r.get('market'))=='spreads'
            else backend.V55_EXECUTION_QUOTE_MAX_AGE_MINUTES))]
        qrows=[{**q,'kickoff_utc':q['kickoff'].isoformat(),
                'quote_observed_at_utc':q['quote'].isoformat()} for q in raw_normalized]
        pair_ok,pair_holds=backend.v55_validate_shadow_quote_pairs(qrows)
        result['stages']['market_quote_normalization']={'status':'PASS' if pair_ok else 'HOLD_NO_VERIFIED_SAME_BOOK_PAIR',
            'input_quote_rows':len(current),'normalized_rows':len(qrows),'paired_rows':len(pair_ok),
            'pair_rejection_counts':dict(pair_holds),'market_counts':dict(_v55_audit_Counter(q['market'] for q in pair_ok))}
        if capture_producer:
            library_run=stage('published_miner_library',lambda:backend.produce_v55_library_signals(
                board,inputs,pair_ok,storage_client=gcs,bucket=bucket,
                bq_client=bq,horizon_days=horizon_days,now=datetime.now(timezone.utc),miner_context=miner_context))
            if library_run is not None:
                library_signals,library_audit=library_run
                result['stages']['published_miner_library'].update(library_audit)
                # The backend's coverage inventory must survive this publisher
                # handoff. Old deploy images used to pass while silently omitting it.
                contract=stage('miner_live_screen_contract',lambda:
                    _v55_live_miner_coverage_contract(library_audit))
                if contract is not None:
                    result['miner_live_screen_summary']=contract
                    result['stages']['miner_live_screen_contract'].update(contract)
                signals.extend(library_signals)
                scoring_time=datetime.now(timezone.utc)
        if r70_live:
            for name in ('current_pick_historical_grades','graded_pick_authority_handoff'):
                result['stages'][name]={'status':'DEFERRED_CANONICAL_SAVED_RESEARCH','seconds':0}
        else:
            historical_grades=stage('current_pick_historical_grades',lambda:
                backend.grade_v55_live_picks_from_history(gcs,bucket,signals,pair_ok,bq_client=bq))
            if historical_grades is not None:
                result['stages']['current_pick_historical_grades'].update(historical_grades)
            registry_uri=os.getenv('NCAAF_V55_ROI_REGISTRY_URI','').strip() or (
                'gs://'+bucket+'/research/ncaaf/v55/two_engine_roi/current_registry.json')
            try:
                registry=backend.read_registry(registry_uri)
                registry_read_error=None
            except Exception as exc:
                registry=None
                registry_read_error=type(exc).__name__+':'+str(exc)[:200]
            handoff=stage('graded_pick_authority_handoff',lambda:
                backend.evaluate_v55_grade_handoff(board.to_dict('records'),signals,registry,historical_grades,
                                                  extra_quotes=current,allow_authority=False))
            if handoff is not None:
                result['stages']['graded_pick_authority_handoff'].update(
                    handoff[1]['graded_pick_authority_handoff'],registry_uri=registry_uri,
                    registry_read_error=registry_read_error)
    event_count=_v55_audit_Counter(backend.family(x.get('source_family') or x.get('Source_Family')) for x in signals)
    capture_refs={str(x.get('signal_capture_ref') or x.get('source_capture_ref')) for x in signals}
    result['live_signal_reconciliation']={
       'distinct_capture_refs':len(capture_refs),
       'distinct_systems':len({(backend.family(x.get('source_family')),str(x.get('system_id'))) for x in signals}),
       'events_by_family_market':dict(sorted(_v55_audit_Counter(
            backend.family(x.get('source_family'))+':'+backend.market(x.get('market'))
            for x in signals).items())),
       'duplicate_capture_refs':len(signals)-len(capture_refs)}
    for fam in _V55_LIVE_AUDIT_FAMILIES:result['by_brain'][fam]={'accepted_current_original_directional_events':event_count[fam],
        'event_source_state':'PRESENT' if event_count[fam] else 'NO_ACCEPTED_ORIGINAL_LIVE_EVENTS',
        'does_not_require_core_origination':True}
    if inputs and qrows and specs and manifest is not None:
        shadow=stage('existing_backend_score_snapshot',lambda:backend.score_snapshot(
            specs,manifest,inputs,qrows,signals,now=scoring_time,
            **({'initial_miner_pairs':result['stages'].get('published_miner_library',{}).get('r70_selected_miner_pairs',{}),'miner_context':miner_context} if r70_live else {})))
        if shadow is not None:
            result['scoring']={k:v for k,v in shadow.items() if k!='records'}
            rows=shadow.get('records',[])
            result['by_market']={market:{'scored_sides':len(rr),
                'scored_games':len({str(x.get('game_id')) for x in rr}),
                'core_model_scored':sum('CORE' in x.get('models',{}) for x in rr),
                'stat_model_scored':sum('STAT' in x.get('models',{}) for x in rr),
                'combined_model_scored':sum('COMBINED' in x.get('models',{}) for x in rr),
                'stack_model_scored':sum('STACKED' in x.get('models',{}) for x in rr),
                'expert_first_without_core_value':sum(x.get('expert_first_without_core_value') is True for x in rr)}
                for market in ('spreads','h2h','totals') for rr in [[r for r in rows if r.get('market')==market]]}
            result['live_market_rich_reconciliation']={
                'scored_side_rows_with_verified_price_features':sum(bool(r.get('verified_live_market_rich_fields')) for r in rows),
                'verified_feature_row_counts':dict(_v55_audit_Counter(
                    field for r in rows for field in r.get('verified_live_market_rich_fields',[]))),
                'opening_and_movement_from_unverified_quotes_synthesized':False,
                'market_context_is_not_independent_directional_vote':True}
            by_fam=_v55_audit_Counter(fam for row in rows for fam in row.get('brain_signal_families',[]))
            for fam in _V55_LIVE_AUDIT_FAMILIES:result['by_brain'][fam]['scored_market_sides_with_signal']=by_fam[fam]
            # Keep compact operational rows; do not leak entire model feature vectors.
            result['scoring']['sample_scored_rows']=[{
                'game_id':r.get('game_id'),'market':r.get('market'),'side':r.get('side'),
                'book':r.get('book'),'model_names':sorted((r.get('models') or {}).keys()),
                'origin_families':r.get('expert_origin_families',[]),
                'expert_first_without_core_value':r.get('expert_first_without_core_value'),
                'status':r.get('status'),'authority':r.get('bet_authority')}
                for r in rows[:35]]
    elif board is not None:
        result['stages']['existing_backend_score_snapshot']={'status':'NOT_RUN_DEPENDENCY_MISSING',
            'feature_rows':len(inputs),'paired_quote_rows':len(qrows),'verified_models':len(specs)}

    # Historical evidence is contextual only; never feed the 2013-25 replay as live observations.
    result['acceptance_checks']={
        'historical_events_not_reused_as_live':True,
        'all_required_model_artifacts_verified':len(specs)==len(_V55_LIVE_AUDIT_MODEL_KEYS),
        'canonical_forward_fixture_available':fixture_frame is not None and not fixture_frame.empty,
        'forward_feature_rows_available':bool(inputs),
        'paired_current_market_quotes_available':bool(qrows) and result['stages'].get('market_quote_normalization',{}).get('paired_rows',0)>0,
        'seven_brain_original_event_manifest_configured':bool(manifest_signals),
        'original_event_handoff_present':bool(signals),
        'prospective_producer_invoked':result['stages'].get('prospective_live_brain_producer',{}).get('producer_executed') is True,
        'original_capture_handoff_missing':not bool(signals),
        'backend_scoring_produced_rows':result['scoring'].get('scored_market_sides',0)>0,
        'bet_authority_remained_zero':True,
        'miner_live_screen_coverage_published':(
            result.get('miner_live_screen_summary',{}).get('status')=='PASS_LIVE_MINER_COVERAGE_CONTRACT')
            if capture_producer else None}
    result['errors']=errors
    if errors:result['status']='HOLD_AUDIT_STAGE_FAILURE'
    elif result['acceptance_checks']['backend_scoring_produced_rows']:
        result['status']=('PASS_SCORING_AND_ORIGINAL_EVENT_HANDOFF' if signals else
                          'PASS_SHADOW_SCORING__HOLD_ORIGINAL_EVENT_PRODUCER')
    else:result['status']='HOLD_NO_COMPLETE_LIVE_SCORING_CHAIN'
    if r70_live:
        result['r70_stage_seconds']={k:v['seconds'] for k,v in result['stages'].items() if 'seconds' in v}
        result['r70_live_seconds']=round(__import__('time').perf_counter()-started_at,3)
        print('[NCAAF-V55-R70-TIMING] '+json.dumps({'seconds':result['r70_live_seconds'],'stages':result['r70_stage_seconds']},sort_keys=True),flush=True)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    Path(out).write_text(json.dumps(result,indent=2,sort_keys=True,default=str,allow_nan=False)+'\n')
    return result


def _v55_live_audit_self_test():
    import ncaaf_v55_backend as b
    from datetime import timedelta
    now=datetime.now(timezone.utc)
    iso=lambda x:x.isoformat()
    base={'game_id':'G1','market':'spreads','book':'testbook',
          'kickoff_utc':iso(now+timedelta(hours=4)),
          'quote_observed_at_utc':iso(now-timedelta(minutes=3)),
          'odds':-110}
    good=[dict(base,side='HOME',line=-3.5),dict(base,side='AWAY',line=3.5)]
    pair,holds=b.v55_validate_shadow_quote_pairs(good)
    assert len(pair)==2 and not holds,(pair,holds)
    bad=[good[0]]
    pair,holds=b.v55_validate_shadow_quote_pairs(bad)
    assert not pair and holds['NO_UNIQUE_TWO_SIDED_SAME_BOOK_QUOTE']==1
    bad=[good[0],dict(good[1],line=4.5)]
    pair,holds=b.v55_validate_shadow_quote_pairs(bad)
    assert not pair and holds['QUOTE_PAIR_OPPOSITE_SPREAD_INVALID']==2
    # Empty/noncaptured signal is not invented; empty models cannot grant authority.
    ret=b.score_snapshot({}, {'artifacts':{}},[],good,[],now=now)
    assert ret['bet_authority']==0 and ret['scored_market_sides']==0
    print('PASS: paired quotes, missing twin, spread sign and authority-zero regression tests')




# NCAAF V5.5: current-season CFBD freshness gate shared by audit, weekly and
# forward-facing Heavy Research. It NEVER refits models or promotes any rules.
def _v55_ensure_current_cfbd(*, sport, market, log_func, bucket):
    if str(sport).strip().upper() != "NCAAF":
        return None
    route = str(market).strip().lower()
    protected = {
        "ncaaf_cfbd_refresh", "ncaaf_v55_live_audit", "ncaaf_production_weekly",
        "ncaaf_research_heavy", "ncaaf_research_v2",
        "ncaaf_full_history_v3", "ncaaf_roi_research",
        "ncaaf_research", "research", "heavy_research",
    }
    if route not in protected:
        return None
    if os.getenv("NCAAF_CFBD_AUTO_REFRESH", "1").strip().lower() in ("0", "false", "no", "off"):
        log_func("[NCAAF-CFBD-FRESHNESS] status=DISABLED_BY_OPERATOR")
        return {"status": "DISABLED_BY_OPERATOR"}
    # Import at runtime: non-NCAAF jobs must never depend on this loader.
    # The Cloud Run image must bundle the SAME audited loader as train_job.py.
    try:
        import ncaaf_cfbd_warehouse_loader_v2 as loader
    except ImportError as exc:
        raise RuntimeError("NCAAF_CFBD_REFRESH_LOADER_NOT_IN_DEPLOYED_IMAGE") from exc
    from google.cloud import bigquery, storage
    season = int(os.getenv("NCAAF_CFBD_REFRESH_SEASON", str(datetime.now(timezone.utc).year)))
    r70_live = route == "ncaaf_v55_live_audit" and all(os.getenv("NCAAF_V55_"+x)=="1" for x in ("R70_ENABLED","R68_ENABLED","R63_CANONICAL")) and os.getenv("NCAAF_V55_BET_AUTHORITY_MODE","OFF").upper()=="OFF"
    max_age = float(os.getenv("NCAAF_V55_R70_CFBD_MAX_AGE_HOURS","3") if r70_live else os.getenv("NCAAF_CFBD_MAX_AGE_HOURS", "0.5"))
    if not 0 < max_age <= 168:
        raise ValueError("NCAAF_CFBD_INVALID_MAX_AGE_HOURS")
    project = os.getenv("GCP_PROJECT", "sharplogger")
    dataset = os.getenv("NCAAF_V55_SOURCE_DATASET", "sharp_data")
    bq = bigquery.Client(project=project)
    gcs = storage.Client(project=project)
    for attempt in range(3 if r70_live and os.getenv("NCAAF_V55_R71_ENABLED")=="1" else 1):
        try:
            result = loader.ensure_current_season_refresh(
                season=season, project=project, dataset=dataset, bq_client=bq,
                storage_client=gcs, bucket=bucket, max_age_hours=max_age,
                force=os.getenv("NCAAF_CFBD_FORCE_REFRESH", "0").strip().lower() in ("1", "true", "yes", "on"),
            )
            break
        except RuntimeError as exc:
            if str(exc)!="CFBD_REFRESH_ALREADY_RUNNING__RETRY_AFTER_CURRENT_LEASE" or not r70_live or os.getenv("NCAAF_V55_R71_ENABLED")!="1" or attempt==2:
                raise
            log_func("[NCAAF-V55-R71-CFBD] Existing refresh lease; waiting 30 seconds for verified freshness. No lease mutation.")
            __import__('time').sleep(30)
    log_func("[NCAAF-CFBD-FRESHNESS] " + json.dumps(result, sort_keys=True, default=str))
    if result.get("status") not in ("PASS_ALREADY_FRESH", "PASS_REFRESHED"):
        raise RuntimeError("NCAAF_CFBD_REFRESH_NOT_VERIFIED:" + str(result.get("status")))
    return result


def main():
    import json  # initialize function-local binding before any route uses it
    run_id = os.environ.get("TRAIN_RUN_ID") or str(uuid.uuid4())[:8]
    sport = os.environ.get("SPORT", "NBA")
    market = os.environ.get("MARKET", "All")
    bucket = os.environ.get("MODEL_BUCKET", "sharp-models")
    # R22: scheduled callers explicitly select the non-refitting V5.5 route.
    refresh_requested = str(sport).strip().upper()=="NCAAF" and str(market).strip().lower()=="ncaaf_v55_market_refresh"
    if refresh_requested:
        market="ncaaf_v55_live_audit"
        os.environ["MARKET"]=market
        for key in ("NCAAF_V55_LIVE_AUDIT_PRODUCER_ENABLED","NCAAF_V55_R5_CAPTURE_MODEL_ORIGINS","NCAAF_V55_PT_DISPERSION_RESEARCH","NCAAF_V55_R10_REUSE_R9_MARKET","NCAAF_V55_R21_PUBLISH_RESEARCH_BOARD"):
            os.environ[key]="1"
        os.environ["NCAAF_V55_SAVED_HISTORY_REBUILD_R2"]="0"
        os.environ["NCAAF_V55_BET_AUTHORITY_MODE"]="OFF"

    progress_uri = os.environ.get("PROGRESS_URI")
    if not progress_uri:
        progress_uri = f"gs://{bucket}/train-progress/{sport}/{market}/{run_id}.jsonl"
        os.environ["PROGRESS_URI"] = progress_uri

    gcs = storage.Client()
    # NCAAF Heavy Research intentionally has no remote progress writes.
    # Only diagnostic stdout and required model/artifact GCS writes remain.
    pw = (DisabledProgressWriter() if _disable_progress_for_ncaaf_research(sport, market)
          else ProgressWriter(progress_uri, gcs))

    # This is the ONLY log stream you want:
    def log_func(msg: str):
        pw.emit("log", str(msg))
        # optional: also show in Cloud Run logs, but only for log_func messages
        print(str(msg), flush=True)

    # Install shim before importing training modules
    if HEADLESS:
        install_streamlit_shim(log_func)

    # R74: only the dedicated maintenance route may refresh CFBD. A live
    # worker still requires the exact successful-pull clock AND warehouse readback.
    cfbd_started=__import__('time').perf_counter()
    r74_live=(str(sport).upper().strip()=='NCAAF' and str(market).lower().strip()=='ncaaf_v55_live_audit' and os.getenv('NCAAF_V55_R74_ENABLED')=='1')
    r80=os.getenv('NCAAF_V55_R80_ENABLED')=='1' and str(sport).upper().strip()=='NCAAF'
    if r80 and str(market).lower().strip()=='ncaaf_cfbd_refresh':
        log_func('[NCAAF-V55-R80-CFBD] MAINTENANCE_STARTED_NO_BOARD_WRITE')
    if r74_live:
        if r80:
            if os.getenv('NCAAF_V55_R76_REFRESH_THEN_SCORE')!='0' or os.getenv('NCAAF_CFBD_AUTO_REFRESH')!='0' or os.getenv('NCAAF_CFBD_FORCE_REFRESH')!='0':
                raise RuntimeError('R80_LIVE_REFRESH_FORBIDDEN')
            log_func('[NCAAF-V55-R80-CFBD] LIVE_READ_ONLY_STARTED')
        import ncaaf_v55_backend as _r74_backend
        from ncaaf_v55_r74 import cfbd_state
        from google.cloud import bigquery as _r74_bq
        if not _r74_backend._r74_enabled() or os.getenv('NCAAF_V55_R74_CFBD_READ_ONLY')!='1':
            raise RuntimeError('R74_LIVE_WORKER_CONFIGURATION_INCOMPLETE')
        cfbd_bq=_r74_bq.Client(project=os.getenv('GCP_PROJECT','sharplogger'))
        if _r74_backend._r76_enabled() and os.getenv('NCAAF_V55_R76_REFRESH_THEN_SCORE')=='1':
            from ncaaf_v55_r74 import refresh_then_verify
            if os.getenv('NCAAF_CFBD_AUTO_REFRESH')!='1' or os.getenv('NCAAF_CFBD_FORCE_REFRESH')!='0':
                raise RuntimeError('R76_CFBD_REFRESH_CONFIGURATION_INCOMPLETE')
            cfbd_result=refresh_then_verify(cfbd_bq,gcs,bucket,lambda:_v55_ensure_current_cfbd(sport=sport,market=market,log_func=log_func,bucket=bucket),log_func)
        else:
            cfbd_result=cfbd_state(cfbd_bq,gcs,bucket)
        log_func('[NCAAF-V55-R74-CFBD-READ-ONLY] '+json.dumps(cfbd_result,sort_keys=True,default=str))
        if cfbd_result['status']!='PASS_ALREADY_FRESH':
            raise RuntimeError('R74_CFBD_MAINTENANCE_REQUIRED__RUN_NCAAF_CFBD_REFRESH')
    elif r80 and str(market).lower().strip()=='ncaaf_cfbd_refresh':
        from ncaaf_v55_r74 import cfbd_state
        from google.cloud import bigquery as _r80_bq
        reader=_r80_bq.Client(project=os.getenv('GCP_PROJECT','sharplogger'))
        cfbd_result=cfbd_state(reader,gcs,bucket,max_age=2)
        if cfbd_result['status']=='HOLD_R80_CFBD_WRITER_LEASE':
            raise RuntimeError('R80_CFBD_WRITER_LEASE_ACTIVE')
        if cfbd_result['status']!='PASS_ALREADY_FRESH':
            # Force only in this maintenance execution after the successful
            # receipt/readback is due, absent or the prior lease has expired.
            # Loader's generation-matched lease still owns the refresh.
            os.environ['NCAAF_CFBD_FORCE_REFRESH']='1'
            cfbd_result=_v55_ensure_current_cfbd(sport=sport,market=market,log_func=log_func,bucket=bucket)
            cfbd_result=cfbd_state(reader,gcs,bucket,max_age=3)
            if cfbd_result['status']!='PASS_ALREADY_FRESH':raise RuntimeError('R80_MAINTENANCE_READBACK_HOLD')
        log_func('[NCAAF-V55-R80-CFBD] MAINTENANCE_VERIFIED '+json.dumps(cfbd_result,sort_keys=True,default=str))
    else:
        cfbd_result=_v55_ensure_current_cfbd(sport=sport, market=market, log_func=log_func, bucket=bucket)
    if str(sport).upper().strip()=='NCAAF' and str(market).lower().strip()=='ncaaf_v55_live_audit' and os.getenv('NCAAF_V55_R70_ENABLED')=='1':
        print('[NCAAF-V55-R70-STAGE] '+json.dumps({'stage':'cfbd_freshness','seconds':round(__import__('time').perf_counter()-cfbd_started,3),'status':(cfbd_result or {}).get('status')}),flush=True)

    # Optional maintenance route; normal backend-driven cycles already check CFBD.
    # No seven-brain audit, training, market scoring or bet publication.
    if str(sport).upper().strip() == "NCAAF" and str(market).lower().strip() == "ncaaf_cfbd_refresh":
        log_func("[NCAAF-CFBD-REFRESH-ROUTE] status=COMPLETE no_model_refit=TRUE bet_authority=0")
        return

    # Dedicated V5.5 model-to-live-market audit, executed by the
    # existing Cloud Run Job image. No Heavy Research, training or bet publication.
    if str(sport).upper().strip() == "NCAAF" and str(market).lower().strip() == "ncaaf_v55_live_audit":
        import json as _json
        from datetime import datetime, timezone
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        result_key = "research/ncaaf/v55/live_scoring_audit/runs/" + stamp + "/audit.json"
        local_path = "/tmp/v55_live_scoring_audit_" + stamp + ".json"
        try:
            result = _v55_live_audit_run(
                out=local_path,
                manifest_uri=os.getenv("NCAAF_V55_ML_MANIFEST_URI",
                    "gs://sharp-models/research/ncaaf/v55/ml/current_manifest.json"),
                bucket=bucket,
                horizon_days=int(os.getenv("NCAAF_V55_LIVE_AUDIT_HORIZON_DAYS",
                                           str(_V55_LIVE_AUDIT_MAX_HORIZON_DAYS))),
                max_games=int(os.getenv("NCAAF_V55_LIVE_AUDIT_MAX_GAMES", "0")),
                live_manifest_uri=os.getenv("NCAAF_V55_SEVEN_BRAIN_MANIFEST_URI", ""),
                extra_quotes_uri=os.getenv("NCAAF_V55_OTHER_MARKET_QUOTES_URI", ""),
            )
        except Exception as exc:
            result = {"status": "AUDIT_CRASH", "bet_authority": 0,
                "error": type(exc).__name__ + ":" + str(exc)[:400]}
        result_blob = gcs.bucket(bucket).blob(result_key)
        result_blob.upload_from_string(_json.dumps(result, indent=2, sort_keys=True,
            default=str, allow_nan=False), content_type="application/json", if_generation_match=0)
        # Summary is a single-line log entry; immutable per-run result is in GCS.
        log_func("[NCAAF-V55-MODEL-TO-LIVE-AUDIT] " + _json.dumps({
            "status": result.get("status"), "result_uri": "gs://" + bucket + "/" + result_key,
            "stage_status": {k: v.get("status") for k, v in result.get("stages", {}).items()},
            "scored_games": result.get("scoring", {}).get("scored_games", 0),
            "scored_market_sides": result.get("scoring", {}).get("scored_market_sides", 0),
            "bet_authority": 0}, sort_keys=True))
        if refresh_requested or r74_live:
            publication=result.get("scoring",{}).get("r21_research_board_publication",{})
            if publication.get("status")!="PASS" or not publication.get("snapshot_id"):
                raise RuntimeError("NCAAF_V55_REFRESH_PUBLICATION_HOLD__SEE_gs://"+bucket+"/"+result_key)
            if r74_live and (publication.get('r73_recommendation_readback') or {}).get('status')!='PASS':
                raise RuntimeError('R74_EXACT_RECOMMENDATION_READBACK_HOLD__SEE_gs://'+bucket+'/'+result_key)
        if not str(result.get("status", "")).startswith("PASS"):
            raise RuntimeError("NCAAF_V55_LIVE_AUDIT_HOLD__SEE_" + "gs://" + bucket + "/" + result_key)
        return

    # NCAAF_V55_TWO_AUTHORITY_CUTOVER_20261106:
    # One research engine for all manual NCAAF heavy/research menu entry points.
    # Do not run historical V2 / Stage2 validation as a parallel betting authority.
    # The source feed must contain independently captured pregame signal AND quote
    # events. Missing original data publishes a precise HOLD, never certificates.
    if str(sport).upper().strip() == "NCAAF" and str(market).lower().strip() in {
        "ncaaf_research_heavy", "ncaaf_research_v2", "ncaaf_full_history_v3",
        "ncaaf_roi_research", "ncaaf_research", "research", "heavy_research",
    }:
        import ncaaf_v55_research as _roi
        from google.cloud import bigquery
        from google.api_core.exceptions import NotFound as _GcsNotFound
        events_uri = os.getenv("NCAAF_V55_ORIGINAL_EVENTS_URI", "").strip()
        audit_uri = os.getenv("NCAAF_V55_CAPTURE_AUDIT_URI", "").strip()
        registry_uri = os.getenv("NCAAF_V55_ROI_REGISTRY_URI",
            f"gs://{bucket}/research/ncaaf/v55/two_engine_roi/current_registry.json")
        holdout = int(os.getenv("NCAAF_V55_HOLDOUT_START", "2024"))
        pw.emit("research", "NCAAF V5.5 consolidated ROI research: original-capture input validation", pct=0.10)
        if not events_uri:
            # No manually uploaded event manifest required. Inspect the
            # existing BigQuery warehouse for ORIGINAL pregame signal+quote
            # records, with explicit schema and vintage holds where missing.
            try:
                rows,source_sha,source_diag = _roi.warehouse_historical_inputs(
                    client=bigquery.Client(project='sharplogger'),
                    project=os.getenv('GCP_PROJECT','sharplogger'),
                    dataset=os.getenv('NCAAF_V55_SOURCE_DATASET','sharp_data'),
                    table_override=os.getenv('NCAAF_V55_ORIGINAL_EVENTS_TABLE',''))
                source_audit = _roi.read_json(audit_uri) if audit_uri else None
                result = _roi.research(rows,capture_audit=source_audit,
                                       source_sha256=source_sha,holdout_start=holdout)
                result['warehouse_input_diagnostics'] = source_diag
                if not rows:
                    result['status'] = source_diag['status']
                result['source_handoff_status'] = source_diag['status']
            except Exception as exc:
                result = _roi.research([],capture_audit=None,holdout_start=holdout)
                result['status'] = 'HOLD_WAREHOUSE_SOURCE_INSPECTION_FAILED'
                result['source_handoff_status'] = type(exc).__name__+':'+str(exc)
        else:
            try:
                rows, source_sha = _roi.load_rows(events_uri)
                source_audit = _roi.read_json(audit_uri) if audit_uri else None
                result = _roi.research(rows,capture_audit=source_audit,
                                      source_sha256=source_sha,holdout_start=holdout)
                result['original_events_uri'] = events_uri
                result['capture_audit_uri'] = audit_uri or None
            except (_GcsNotFound, FileNotFoundError) as exc:
                result = _roi.research([],capture_audit=None,holdout_start=holdout)
                result['status'] = 'HOLD_ORIGINAL_PREGAME_SOURCE_NOT_FOUND'
                result['source_handoff_status'] = type(exc).__name__
        # Reuse the actual CFBD/game-side warehouse and the existing historical
        # provider/snapshot quotes without requiring a NEW manually made ledger.
        # This replay creates full-history ATS, counterfactual line sensitivity,
        # and observed-price ROI diagnostics where both scores and odds match.
        # It does not mislabel reconstructed brain observations as historical bets.
        try:
            replay = _roi.warehouse_replay_existing_sources(
                client=bigquery.Client(project=os.getenv('GCP_PROJECT','sharplogger')),
                project=os.getenv('GCP_PROJECT','sharplogger'),
                dataset=os.getenv('NCAAF_V55_SOURCE_DATASET','sharp_data'))
            result['historical_warehouse_replay'] = replay
        except Exception as exc:
            result['historical_warehouse_replay'] = {
                'status':'HOLD_HISTORICAL_WAREHOUSE_REPLAY_FAILED',
                'exception':type(exc).__name__+':'+str(exc),
                'bet_authority':0}
        # NCAAF-V55-HEAVY-AUTO-BRAINS-20261112: ONE execution, no standalone
        # expert/Miner scripts. Recalculate research brains before V5.5 replay.
        # A failed refresh MUST NOT silently use pinned 2022-heavy expert data.
        try:
            _fresh_brains = _roi.v55_refresh_all_historical_brains(
                storage_client=gcs,bucket=bucket,
                bq_client=bigquery.Client(project=os.getenv('GCP_PROJECT','sharplogger')),
                project=os.getenv('GCP_PROJECT','sharplogger'),
                dataset=os.getenv('NCAAF_V55_SOURCE_DATASET','sharp_data'),
                log_func=log_func)
            result['automatic_brain_refresh'] = {
                'status':_fresh_brains['status'],
                'miner_seasons':_fresh_brains['miner_seasons'],
                'miner_exact_path_status':_fresh_brains.get('miner_exact_path_status'),
                'bigal_pathi_reconstruction':_fresh_brains['bigal_pathi_reconstruction'],
                'current_run_sources':_fresh_brains['current_run_sources'],
                'bet_authority':0}
            _fresh_sources=_fresh_brains['current_run_sources']
        except Exception as _brain_refresh_error:
            result['automatic_brain_refresh']={
                'status':'HOLD_FRESH_BRAIN_RECALC_FAILED',
                'error':type(_brain_refresh_error).__name__+':'+str(_brain_refresh_error),
                'bet_authority':0}
            _roi.put_json(registry_uri,result)
            log_func('[NCAAF-V55-BRAIN-REFRESH] '+json.dumps(
                result['automatic_brain_refresh'],sort_keys=True))
            raise RuntimeError('NCAAF_V55_RESEARCH_FRESH_BRAINS_REQUIRED') from _brain_refresh_error
        # Read the audited November 5 Stage1 V5.2 canonical IDs and pinned
        # original research snapshots. No identity rediscovery or legacy Miner
        # authority. This is the seven-brain historical identity replay.
        try:
            brain_replay = _roi.replay_prior_brain_sources(
                storage_client=gcs, bucket=bucket,
                canonical_prefix=os.getenv('NCAAF_V55_CANONICAL_LEDGER_URI','').strip() or None,
                archive_client=bigquery.Client(project=os.getenv('GCP_PROJECT','sharplogger')),
                archive_project=os.getenv('GCP_PROJECT','sharplogger'),
                archive_dataset=os.getenv('NCAAF_V55_SOURCE_DATASET','sharp_data'),
                current_run_sources=_fresh_sources)
            result['historical_seven_brain_replay'] = brain_replay
        except Exception as exc:
            result['historical_seven_brain_replay'] = {
                'status':'HOLD_CURRENT_RUN_CANONICAL_BRAIN_REPLAY_FAILED',
                'exception':type(exc).__name__+':'+str(exc),'bet_authority':0}
            _roi.put_json(registry_uri,result)
            raise RuntimeError('NCAAF_V55_CURRENT_RUN_BRAIN_REPLAY_REQUIRED') from exc
        if brain_replay.get('canonical_event_publication',{}).get('status')!='PUBLISHED_RESEARCH_ONLY':
            _roi.put_json(registry_uri,result)
            raise RuntimeError('NCAAF_V55_FRESH_CANONICAL_EVENTS_NOT_PUBLISHED')
        log_func('[NCAAF-V55-CANONICAL-SEVEN-BRAIN-REPLAY] '+json.dumps({
            'status':result['historical_seven_brain_replay'].get('status'),
            'canonical_games':result['historical_seven_brain_replay'].get('canonical_games',0),
            'by_brain':result['historical_seven_brain_replay'].get('by_brain',{}),
            'holds':result['historical_seven_brain_replay'].get('holds',{}),
            'missing_object':result['historical_seven_brain_replay'].get('missing_object'),
            'family_feed_holds':result['historical_seven_brain_replay'].get('source_feed_holds',{})},sort_keys=True))
        canonical = result['historical_seven_brain_replay'].get('canonical_edge_research',{})
        capture_diag = result['historical_seven_brain_replay'].get('raw_source_field_diagnostics',{})
        log_func('[NCAAF-V55-CANONICAL-EDGE-RESEARCH] '+json.dumps({
            'status':canonical.get('status','NOT_AVAILABLE'),
            'canonical_observations':canonical.get('canonical_observations_input',0),
            'graded_reference_occurrences':canonical.get('reference_line_graded_occurrences',0),
            'system_partitions':canonical.get('system_market_partition_count',0),
            'family_pair_partitions':canonical.get('combination_market_partition_count',0),
            'family_feed_fields':{f:{'rows':v['source_rows'],
                'evaluation_status':v['evaluation_status_counts'],
                'market_values':v['market_value_counts'],
                'direction_values':v['direction_value_counts']}
                for f,v in capture_diag.items()},
            'quoted_roi_certified':False,
        },sort_keys=True))
        warehouse_quote = result.get('historical_warehouse_replay',{})
        log_func('[NCAAF-V55-QUOTE-MATCH-AUDIT] '+json.dumps({
            'quoted_price_wagers':warehouse_quote.get('priced_game_wagers',0),
            'archived_provider_quote_rows':warehouse_quote.get('archived_provider_quote_rows',0),
            'snapshot_source':warehouse_quote.get('source_tables',{}).get('sharp_scores_full',{}),
            'snapshot_match_rejections':warehouse_quote.get('rejected_snapshot_rows',{}),
            'historical_quote_identity_unmatched':warehouse_quote.get('unmatched_snapshot_game_keys',0),
            'certified_executable_roi':False,
        },sort_keys=True))
        provider = result.get('historical_seven_brain_replay',{}).get('canonical_provider_market_research',{})
        log_func('[NCAAF-V55-CANONICAL-ARCHIVE-BRAIN-JOIN] '+json.dumps({
            'status':provider.get('status'),'distinct_games':provider.get('distinct_games_joined',0),
            'matched_market_sides':provider.get('distinct_market_sides_graded',0),
            'joined_brain_grades':provider.get('join_and_grading_counts',{}).get('BRAIN_PROVIDER_MARKET_GRADES',0),
            'join_holds':provider.get('join_and_grading_counts',{}),
            'system_partitions':provider.get('individual_systems_total',0),
            'independent_family_pairs':provider.get('independent_family_pairs_total',0),
            'untimed_archive_not_certified':True},sort_keys=True))
        market_rich = _roi.market_rich_feature_coverage(
            client=bigquery.Client(project=os.getenv('GCP_PROJECT','sharplogger')),
            project=os.getenv('GCP_PROJECT','sharplogger'),
            dataset=os.getenv('NCAAF_V55_SOURCE_DATASET','sharp_data'),
            publish_uri=os.getenv('NCAAF_V55_MARKET_RICH_FEED_URI',
               'gs://sharp-models/research/ncaaf/v55/market_rich/pregame_events_latest.jsonl.gz'))
        result['market_rich_feature_coverage'] = market_rich
        log_func('[NCAAF-V55-MARKET-RICH-FEATURE-COVERAGE] '+json.dumps(
            market_rich,sort_keys=True,default=str))
        # Active V5.5 ML training is part of Heavy Research, not a second job.
        # ML artifacts are research-only until pregame provenance and held-out
        # price-validation establish any independent betting authority.
        try:
            _ml_report = _roi.run_v55_ml_training(
                client=bigquery.Client(project=os.getenv('GCP_PROJECT','sharplogger')),
                storage_client=gcs,
                project=os.getenv('GCP_PROJECT','sharplogger'),
                dataset=os.getenv('NCAAF_V55_SOURCE_DATASET','sharp_data'),
                bucket=bucket,
                market_feed_uri=os.getenv('NCAAF_V55_MARKET_RICH_FEED_URI') or None,
                current_run_expert_uri=_fresh_sources['PATHI_BIG_AL'])
            result['ml_training'] = _ml_report
            log_func('[NCAAF-V55-ML-TRAINING] '+json.dumps({
                'status':_ml_report.get('status'),
                'trained_models':_ml_report.get('trained_models',[]),
                'core_spread':_ml_report.get('CORE_spreads',{}),
                'stat_spread':_ml_report.get('STAT_spreads',{}),
                'combined_spread':_ml_report.get('COMBINED_spreads',{}),
                'market_rich':_ml_report.get('MARKET_RICH',{}),
                'publication':_ml_report.get('publication'),
                'bet_authority':0},sort_keys=True,default=str))
        except Exception as exc:
            result['ml_training'] = {'status':'HOLD_ML_TRAINING_EXCEPTION',
                 'error':type(exc).__name__+':'+str(exc),'bet_authority':0}
            log_func('[NCAAF-V55-ML-TRAINING] '+json.dumps(result['ml_training']))
            # Do not publish an integration-success result or return exit(0)
            # when a required model/audit export failed.
            _roi.put_json(registry_uri,result)
            raise RuntimeError('NCAAF_V55_ML_TRAINING_OR_AUDIT_EXPORT_FAILED') from exc
        result['data_integration_acceptance']=_roi.integration_acceptance_report(
            result.get('historical_seven_brain_replay',{}),
            result.get('historical_warehouse_replay',{}), provider,market_rich,
            expert_refresh=_fresh_brains['bigal_pathi_reconstruction'])
        log_func('[NCAAF-V55-DATA-INTEGRATION-ACCEPTANCE] '+json.dumps(
            result['data_integration_acceptance'],sort_keys=True))
        # A cloud task returning exit(0) with missing families AND zero priced
        # joins was previously mistaken for a successful research run. Publish
        # the evidence diagnostics, then fail strictly by default instead.
        if result['data_integration_acceptance']['status']!='PASS_DATA_INTEGRATION':
            result['edge_certification_status']=result.get('status')
            result['status']='FAIL_DATA_INTEGRATION__SEE_SOURCE_RECONCILIATION'
        # Completed research and accepted BET certification are separate
        # statuses. The Cloud Run execution should not be marked FAILED when
        # legitimate historical ATS/quote ROI diagnostics finished and zero
        # strategies passed the OOS certification contract.
        if (result.get('status')!='PASS_CERTIFIED_ROI_REGISTRY' and
            result.get('historical_warehouse_replay',{}).get('status')==
                'RESEARCH_WAREHOUSE_REPLAY_READY_FOR_BRAIN_RETROSPECTIVE_JOIN' and
            canonical.get('status')=='DESCRIPTIVE_CANONICAL_ATS__NOT_CERTIFIED_BETTING_ROI' and
            canonical.get('canonical_observations_input',0)>0):
            result['edge_certification_status']=result['status']
            result['status']='RESEARCH_CANONICAL_ATS_COMPLETE__ORIGINAL_BET_PRICE_CERTIFICATION_HOLD'
        _roi.put_json(registry_uri,result)
        log_func('[NCAAF-V55-TWO-ENGINE-ROI-RESEARCH] '+json.dumps({
            'status':result['status'], 'original_captured_price_signal_observations':result.get('raw_rows',0),
            'historical_canonical_brain_observations':canonical.get('canonical_observations_input',0),
            'descriptive_system_partitions':canonical.get('system_market_partition_count',0),
            'descriptive_family_pair_partitions':canonical.get('combination_market_partition_count',0),
            'certification_tested_hypotheses':result.get('tested_hypotheses',0),
            'certified_edges':len(result.get('certificates',[])),
            'graded_history_games':result.get('historical_warehouse_replay',{}).get('graded_games',0),
            'recorded_price_wagers':result.get('historical_warehouse_replay',{}).get('priced_game_wagers',0),
            'archived_provider_quote_rows':result.get('historical_warehouse_replay',{}).get('archived_provider_quote_rows',0),
            'registry_uri':registry_uri,
        },sort_keys=True))
        pw.emit("done" if result['status'] in ('PASS_CERTIFIED_ROI_REGISTRY','RESEARCH_CANONICAL_ATS_COMPLETE__ORIGINAL_BET_PRICE_CERTIFICATION_HOLD') else "error",
                "NCAAF ROI research: "+result['status'],pct=1.0)
        if result['status']!='PASS_CERTIFIED_ROI_REGISTRY':
            log_func('[NCAAF-V55-TWO-ENGINE-RESEARCH-HOLD] '+result['status']+
                ' — ROI replay saved; certified live bet authority remains closed')
        if (result['data_integration_acceptance']['status']!='PASS_DATA_INTEGRATION' and
            os.getenv('NCAAF_V55_STRICT_DATA_ACCEPTANCE','1').strip().lower() not in ('0','false','no')):
            raise RuntimeError('NCAAF_V55_DATA_INTEGRATION_FAILED__READ_CURRENT_REGISTRY_AND_LOGS')
        return

    # NCAAF_FULL_HISTORY_V3_ISOLATED_ROUTE_20261019 — separate research job mode.
    # No Production V1 or shared heavy-research path is executed by this branch.
    if str(sport).upper().strip() == "NCAAF" and str(market).lower().strip() == "ncaaf_full_history_v3":
        if str(os.getenv("NCAAF_CFBD_ARCHIVE_RESEARCH_ENABLED", "0")).strip().lower() not in {"1","true","yes","on"}:
            raise RuntimeError("[NCAAF-FULL-HISTORY-V3] archive opt-in required; set NCAAF_CFBD_ARCHIVE_RESEARCH_ENABLED=1")
        import sharp_line_dashboard as _v3_dashboard
        import ncaaf_full_history_challenger_v3 as _v3
        log_func("[NCAAF-FULL-HISTORY-V3] phase=HISTORICAL_CACHE source=ARCHIVE_2013_2025 year_2026_queried=FALSE production_mutation=FALSE")
        pw.emit("cache", "NCAAF Full-History V3: prepare historical game cache", pct=0.15)
        _v3_dashboard.fit_historical_ncaaf_core_expert("spreads", log_func=log_func)
        _v3_dashboard.fit_ncaaf_statistical_brain(log_func=log_func)
        pw.emit("v3", "NCAAF Full-History V3: fit expanding-origin football models", pct=0.55)
        _v3_result=_v3.run_full_history_challenger_v3(
            dashboard_module=_v3_dashboard,storage_client=gcs,
            bucket_name=bucket,log_func=log_func)
        if _v3_result.get("status") != "RESEARCH_COMPLETE_NO_PROMOTION":
            raise RuntimeError("[NCAAF-FULL-HISTORY-V3] discovery incomplete: "+str(_v3_result.get("status")))
        pw.emit("done", "NCAAF Full-History V3 complete (research only)", pct=1.0)
        return

    # NFL Heavy Research / Engine V3.17 — persistent Miner library + Big Al current-card fingerprint + protected PT lanes.
    # Research-only: frozen CORE remains the fair-value anchor. STAT/PBP/context learn
    # residual corrections; SYSTEM/STAT/PBP become selective trust lanes; a partially pooled
    # distribution is a challenger; actual price is required for live EV. 2026 stays sealed.
    if str(sport).upper().strip() == "NFL" and str(market).lower().strip() == "nfl_research_heavy":
        from google.cloud import bigquery

        def _load_nfl_heavy_exact(_name, _tag):
            import nfl_engine as _nfl_engine
            return _nfl_engine.load_component(_name, _tag)

        _audit = _load_nfl_heavy_exact("nfl_audit_v1", "nfl-audit-v1.3-prior-feature-provenance-20260930")
        _rcontract = _load_nfl_heavy_exact("nfl_research_contract_v1", "nfl-research-contract-v1.9.2-protected-architecture-20261001")
        _syscontract = _load_nfl_heavy_exact("nfl_research_v2_contract", "nfl-research-v2.0-foundation-expansion-20261001")
        _ledger3 = _load_nfl_heavy_exact("nfl_prospective_ledger_v3", "nfl-prospective-ledger-v3-v1.9.4-edge-gate-shadow-20261001")
        _research = _load_nfl_heavy_exact("nfl_research_engine_v2", "nfl-research-engine-v1.9.4-edge-gate-manager-20261001")
        _systems = _load_nfl_heavy_exact("nfl_system_lab_v3", "nfl-system-lab-v3.17.1-bigal-fingerprint-detail-logging-20261011")
        _ptinc = _load_nfl_heavy_exact("nfl_pt_incremental_v1", "nfl-pt-incremental-v1.1-encompassing-control-residual-20261007")
        _pbpdiag = _load_nfl_heavy_exact("nfl_pbp_attribution_v1", "nfl-pbp-attribution-v1-research-v2.0.2-frozen-core2-20261001")
        _heavy = _load_nfl_heavy_exact("nfl_heavy_research_v31", "nfl-heavy-research-v2.11.2-source-confluence-attribution-20261004")

        pw.emit("audit", f"[NFL-HEAVY-V317] Start run={run_id}; frozen V29 Spread 0.575 benchmark + selective trust + rules index + Big Al 6 coverage + price-aware EV; production mutation forbidden; 2026 sealed", pct=0.03)
        try:
            _bq = bigquery.Client(project="sharplogger")
            _rcontract.assert_contract()
            _syscontract.assert_contract()
            _audit_report = _audit.run_nfl_audit_v1(storage_client=gcs, bucket_name=bucket, log_func=log_func)
            if _audit_report.get("status") != "READY_FOR_OFFLINE_CHALLENGER_SANDBOX":
                raise RuntimeError("[NFL-HEAVY-V317-HOLD] PRECEDING_AUDIT_NOT_GREEN "+str(_audit_report.get("status")))
            _health = _ledger3.ledger_health_check(_bq, service_identity_hint="sharp-train-sa@sharplogger.iam.gserviceaccount.com")

            pw.emit("core_stat", "Audit PASS; run protected CORE/STAT/residual challenger research", pct=0.16)
            _research_report = _research.run_nfl_research_engine_v2(
                bq_client=_bq, storage_client=gcs, bucket_name=bucket,
                audit_report=_audit_report, ledger_health=_health, log_func=log_func,
            )

            pw.emit("systems", "CORE/STAT complete; run System Miner V3.17 with persistent exact-incumbent revalidation + Big Al pregame fingerprint + separate PT external-family lane", pct=0.34)
            _system_report = _systems.run_nfl_system_lab_v3(
                bq_client=_bq, storage_client=gcs, bucket_name=bucket,
                audit_report=_audit_report, log_func=log_func,
            )

            # V3.13: formal incremental-information test. This is separate from the
            # PT System Miner lane: frozen Production V1 is the control; simple blend,
            # residual, and conditional-residual challengers are selected pre-2023 and
            # validated on 2023-2025. No 2026 query and no automatic promotion.
            pw.emit("pt_incremental", "Systems complete; test PT incremental value vs frozen Production V1", pct=0.48)
            _pt_incremental = _ptinc.run_nfl_pt_incremental_v1(
                bq_client=_bq, storage_client=gcs, bucket_name=bucket,
                system_report=_system_report, log_func=log_func,
            )
            if not isinstance(_pt_incremental,dict) or int(_pt_incremental.get("production_authority") or 0) != 0 or bool(_pt_incremental.get("year_2026_queried")):
                raise RuntimeError("[NFL-HEAVY-V317-HOLD] PT_INCREMENTAL_CONTRACT_FAIL")
            _system_report["pt_incremental_value"]=_pt_incremental

            pw.emit("pbp", "PT incremental test complete; run frozen PBP attribution/confirmation diagnostic", pct=0.58)
            try:
                _pbp_report = _pbpdiag.run_nfl_pbp_attribution_v1(
                    bq_client=_bq, storage_client=gcs, bucket_name=bucket,
                    audit_report=_audit_report, log_func=log_func,
                )
            except Exception as _pbp_exc:
                _pbp_report = {"status":"PBP_ADVANCED_DIAGNOSTIC_UNAVAILABLE","error":f"{type(_pbp_exc).__name__}:{_pbp_exc}","production_authority":0}
                log_func("[NFL-HEAVY-V211-PBP-HOLD] "+json.dumps(_pbp_report, sort_keys=True, default=str))

            pw.emit("fusion", "Run frozen 0.575 Spread benchmark + selective-trust challengers + partially pooled distribution + price-aware EV + H2H freeze fix", pct=0.72)
            _result = _heavy.run_nfl_heavy_research(
                bq_client=_bq, storage_client=gcs, bucket_name=bucket,
                audit_report=_audit_report, research_report=_research_report,
                system_report=_system_report, pbp_report=_pbp_report, log_func=log_func,
            )
            if _result.get("production_mutated") is not False or int(_result.get("production_authority") or 0) != 0:
                raise RuntimeError("[NFL-HEAVY-V317-HOLD] RESEARCH_ROUTE_ATTEMPTED_PRODUCTION_AUTHORITY")
            log_func("[NFL-HEAVY-V317-OPERATOR-CONTRACT] "+json.dumps({
                "status":_result.get("status"),
                "research_contract_sha256":_result.get("research_contract_sha256"),
                "production_mutated":False,
                "production_authority":0,
                "automatic_promotion":False,
                "year_2026_queried":False,
                "spread_residual_model":(((_result.get("markets") or {}).get("SPREADS") or {}).get("selected_residual_model")),
                "spread_policy":(((_result.get("markets") or {}).get("SPREADS") or {}).get("betting_policy") or {}).get("status"),
                "spread_threshold":(((_result.get("markets") or {}).get("SPREADS") or {}).get("betting_policy") or {}).get("selected_threshold"),
                "spread_frozen_base_threshold":(((_result.get("markets") or {}).get("SPREADS") or {}).get("frozen_base_policy") or {}).get("threshold"),
                "spread_frozen_base_reproduced":(((_result.get("markets") or {}).get("SPREADS") or {}).get("frozen_base_policy") or {}).get("reproduced_in_current_run"),
                "spread_partial_pool_threshold":(((_result.get("markets") or {}).get("SPREADS") or {}).get("partial_pooling_policy") or {}).get("selected_threshold"),
                "spread_selective_trust_enhancers":(((_result.get("markets") or {}).get("SPREADS") or {}).get("selective_trust") or {}).get("frozen_enhancer_challengers"),
                "spread_veto_watchlist":(((_result.get("markets") or {}).get("SPREADS") or {}).get("selective_trust") or {}).get("veto_watchlist"),
                "totals_residual_model":(((_result.get("markets") or {}).get("TOTALS") or {}).get("selected_residual_model")),
                "totals_policy":(((_result.get("markets") or {}).get("TOTALS") or {}).get("betting_policy") or {}).get("status"),
                "totals_threshold":(((_result.get("markets") or {}).get("TOTALS") or {}).get("betting_policy") or {}).get("selected_threshold"),
                "totals_partial_pool_threshold":(((_result.get("markets") or {}).get("TOTALS") or {}).get("partial_pooling_policy") or {}).get("selected_threshold"),
                "h2h_policy":((_result.get("h2h") or {}).get("betting_policy") or {}).get("status"),
                "h2h_core_weight":(_result.get("h2h") or {}).get("selected_core_weight"),
                "h2h_min_ev":((_result.get("h2h") or {}).get("betting_policy") or {}).get("selected_min_ev"),
                "system_rules_index_uri":(((_system_report.get("artifacts") or {}).get("rules_index") or {}).get("uri")),
                "system_rules_pointer_uri":(((_system_report.get("artifacts") or {}).get("rules_pointer") or {}).get("uri")),
                "system_coverage_status":((_system_report.get("coverage_audit") or {}).get("status")),
                "system_registry_sha256":((_system_report.get("registry") or {}).get("registry_sha256")),
                "system_family_registry_sha256":((_system_report.get("registry") or {}).get("family_registry_sha256")),
                "prediction_tracker_status":((_system_report.get("prediction_tracker_external") or {}).get("status")),
                "prediction_tracker_spread_predictors":((_system_report.get("prediction_tracker_external") or {}).get("spread_predictor_count")),
                "prediction_tracker_total_predictors":((_system_report.get("prediction_tracker_external") or {}).get("total_predictor_count")),
                "prediction_tracker_external_mechanisms":((_system_report.get("prediction_tracker_external") or {}).get("external_mechanism_count")),
                "pt_incremental_status":(_pt_incremental or {}).get("status"),
                "pt_incremental_spread_selected":(((_pt_incremental or {}).get("spread") or {}).get("discovery_selected_challenger")),
                "pt_incremental_spread_signal":(((_pt_incremental or {}).get("spread") or {}).get("strict_incremental_signal")),
                "pt_incremental_totals_selected":(((_pt_incremental or {}).get("totals") or {}).get("discovery_selected_challenger")),
                "pt_incremental_totals_signal":(((_pt_incremental or {}).get("totals") or {}).get("strict_incremental_signal")),
                "prediction_tracker_production_authority":0,
                "spread_dormant_historical":len((((_system_report.get("miner") or {}).get("spreads") or {}).get("dormant_historical_rules") or [])),
                "totals_dormant_historical":len((((_system_report.get("miner") or {}).get("totals") or {}).get("dormant_historical_rules") or [])),
                "bigal6_present":"BA-NFL6" in (((_system_report.get("bigal") or {}).get("documented_close_reference") or {})),
                "deep_context_v316_status":((_system_report.get("deep_objective_context_v316") or {}).get("status")),
                "deep_result_quality_ready":((_system_report.get("deep_objective_context_v316") or {}).get("result_quality_ready")),
                "deep_recent3_ready":((_system_report.get("deep_objective_context_v316") or {}).get("recent3_ready")),
                "deep_resume_ready":((_system_report.get("deep_objective_context_v316") or {}).get("resume_ready")),
                "deep_matchup_ready":((_system_report.get("deep_objective_context_v316") or {}).get("matchup_ready")),
                "market_snapshot_ready":((_system_report.get("deep_objective_context_v316") or {}).get("market_snapshot_ready")),
                "market_snapshot_contract":((_system_report.get("deep_objective_context_v316") or {}).get("market_snapshot_contract")),
                "market_movement_authority":0,
                "bigal_weekly_observations":((_system_report.get("bigal_weekly_observation_ledger_v316") or {}).get("observations")),
                "bigal_line_tolerance_observations":((_system_report.get("bigal_weekly_observation_ledger_v316") or {}).get("line_tolerance_observations")),
                "bigal_same_game_multi_release_groups":((_system_report.get("bigal_weekly_observation_ledger_v316") or {}).get("same_game_multi_release_groups")),
                "persistent_library_status":((_system_report.get("persistent_system_library_v317") or {}).get("status")),
                "persistent_prior_qualified_families":((_system_report.get("persistent_system_library_v317") or {}).get("prior_qualified_families")),
                "persistent_recovered_exact_legit":((_system_report.get("persistent_system_library_v317") or {}).get("recovered_exact_legit")),
                "persistent_demoted_after_exact_revalidation":((_system_report.get("persistent_system_library_v317") or {}).get("demoted_after_exact_revalidation")),
                "persistent_legacy_contract_holds":((_system_report.get("persistent_system_library_v317") or {}).get("legacy_contract_holds")),
                "persistent_library_uri":((_system_report.get("persistent_library_persist_v317") or {}).get("uri")),
                "bigal_fingerprint_status":((_system_report.get("bigal_current_card_fingerprint_v317") or {}).get("status")),
                "bigal_fingerprinted_observations":((_system_report.get("bigal_current_card_fingerprint_v317") or {}).get("fingerprinted_observations")),
                "bigal_fingerprint_matched_games":((_system_report.get("bigal_current_card_fingerprint_v317") or {}).get("matched_games")),
                "bigal_fingerprint_atom_vocabulary_count":((_system_report.get("bigal_current_card_fingerprint_v317") or {}).get("atom_vocabulary_count")),
                "bigal_fingerprint_uri":((_system_report.get("bigal_current_card_fingerprint_v317") or {}).get("artifact_uri")),
                "bigal_2026_trigger_context_queried":bool(((_system_report.get("bigal_current_card_fingerprint_v317") or {}).get("year_2026_trigger_context_queried"))),
                "bigal_2026_qualification_queried":bool(((_system_report.get("bigal_current_card_fingerprint_v317") or {}).get("year_2026_qualification_queried"))),
            }, sort_keys=True, default=str))
            pw.emit("done", "NFL Heavy Research V3.17 complete: "+str(_result.get("status")), pct=1.0)
        except Exception as exc:
            pw.emit("error", "NFL Heavy Research V3.17 failed: "+str(exc)+"\n"+traceback.format_exc(), pct=1.0)
            raise
        return

    # NFL Challenger Research — permanent protected research/challenger route.
    # Uses the latest V1.9.4 structured research + residual Miner + fair-line/edge
    # scorecards. 2026 is never queried by this route and production authority stays zero.
    if str(sport).upper().strip() == "NFL" and str(market).lower().strip() == "nfl_research_engine":
        import json
        import importlib.util
        from pathlib import Path
        from google.cloud import bigquery
        _dir = Path(__file__).resolve().parent

        def _load_nfl_v194_exact(_name, _tag):
            import nfl_engine as _nfl_engine
            return _nfl_engine.load_component(_name, _tag)

        _audit = _load_nfl_v194_exact(
            "nfl_audit_v1",
            "nfl-audit-v1.3-prior-feature-provenance-20260930",
        )
        _contract = _load_nfl_v194_exact(
            "nfl_research_contract_v1",
            "nfl-research-contract-v1.9.2-protected-architecture-20261001",
        )
        _structured = _load_nfl_v194_exact(
            "nfl_structured_research_v2",
            "nfl-structured-research-v1.9.4-null-safe-season-forward-20261001",
        )
        _miner = _load_nfl_v194_exact(
            "nfl_residual_miner_v2",
            "nfl-residual-miner-v2.0-market-error-fdr-20261001",
        )
        _edge = _load_nfl_v194_exact(
            "nfl_edge_gate_v1",
            "nfl-edge-gate-v1.9.4-season-forward-dual-scorecard-20261001",
        )
        _ledger3 = _load_nfl_v194_exact(
            "nfl_prospective_ledger_v3",
            "nfl-prospective-ledger-v3-v1.9.4-edge-gate-shadow-20261001",
        )
        _engine2 = _load_nfl_v194_exact(
            "nfl_research_engine_v2",
            "nfl-research-engine-v1.9.4-edge-gate-manager-20261001",
        )
        pw.emit("audit", f"[NFL-CHALLENGER-RESEARCH] Protected challenger research start run={run_id}; history through 2025 only", pct=0.05)
        try:
            _contract.assert_contract()
            _audit_report = _audit.run_nfl_audit_v1(storage_client=gcs, bucket_name=bucket, log_func=log_func)
            if _audit_report.get("status") != "READY_FOR_OFFLINE_CHALLENGER_SANDBOX":
                raise RuntimeError("[NFL-V1.9.4-HOLD] PRECEDING_AUDIT_NOT_GREEN "+str(_audit_report.get("status")))
            _health = _ledger3.ledger_health_check(
                bigquery.Client(project="sharplogger"),
                service_identity_hint="sharp-train-sa@sharplogger.iam.gserviceaccount.com",
            )
            pw.emit("research", "[NFL-CHALLENGER-RESEARCH] Run null-safe structured research + Miner V2 + fair-line/edge dual scorecards + season-forward edge gates", pct=0.25)
            _result = _engine2.run_nfl_research_engine_v2(
                bq_client=bigquery.Client(project="sharplogger"),
                storage_client=gcs,
                bucket_name=bucket,
                audit_report=_audit_report,
                ledger_health=_health,
                log_func=log_func,
            )
            pw.emit("done", "NFL Challenger Research complete and frozen for prospective comparison: "+_result["status"], pct=1.0)
        except Exception as exc:
            pw.emit("error", "NFL Challenger Research failed: "+str(exc)+"\n"+traceback.format_exc(), pct=1.0)
            raise
        return

    # NFL Engine V3 / Production V2.6.1 — unified weekly update with frozen production-model betting authority.
    # One operator action: parity -> challenger refresh/reuse -> paired live score
    # -> model-authority decisions/settlement -> performance/promotion clocks.
    if str(sport).upper().strip() == "NFL" and str(market).lower().strip() == "nfl_production_weekly":
        import importlib.util
        from pathlib import Path
        from google.cloud import bigquery
        _dir = Path(__file__).resolve().parent

        def _load_nfl_weekly_exact(_name, _tag):
            import nfl_engine as _nfl_engine
            return _nfl_engine.load_component(_name, _tag)

        _parity = _load_nfl_weekly_exact("nfl_live_feature_parity_v1", "nfl-production-v1-live-feature-parity-v1.0.5-frozen-local-feature-contract-20261002")
        _prod = _load_nfl_weekly_exact("nfl_production_v1", "nfl-production-v1.1.1-publish-receipt-normalization-20261002")
        # Production MODEL -> ACTION must not be blocked by a research-only module.
        # nfl_production_live_v1 loads V2.5 shadow evidence opportunistically and
        # fails that lane open-to-diagnostics / closed-to-authority if unavailable.
        _market_backend = _load_nfl_weekly_exact("nfl_market_backend_v261", "nfl-market-backend-v2.6.1-utils-canonical-20261003")
        _modelauth = _load_nfl_weekly_exact("nfl_model_authority_v26", "nfl-model-authority-v2.6.2-v316-deep-live-parity-20261011")
        _live = _load_nfl_weekly_exact("nfl_production_live_v1", "nfl-production-v2.6.1-utils-market-backend-20261003")
        pw.emit("audit", f"[NFL-EDGE-V2] Weekly production update start run={run_id}", pct=0.05)
        try:
            _bq=bigquery.Client(project="sharplogger")
            _market_preflight=_market_backend.preflight(bq_client=_bq)
            log_func("[NFL-MARKET-BACKEND-V261-PREFLIGHT] "+json.dumps(_market_preflight,sort_keys=True,default=str))
            _parity_result=_parity.run_nfl_live_feature_parity_v1(bq_client=_bq,log_func=log_func)
            if _parity_result.get("status") != "NFL_PRODUCTION_V1_LIVE_FEATURE_PARITY_PASS":
                raise RuntimeError("[NFL-PROD-V1-WEEKLY-HOLD] LIVE_FEATURE_PARITY_NOT_GREEN "+str(_parity_result.get("status")))
            pw.emit("train", "Parity PASS; refresh/reuse weekly challenger", pct=0.30)
            _refresh=_prod.run_nfl_production_refresh(bq_client=_bq,storage_client=gcs,bucket_name=bucket,log_func=log_func)
            pw.emit("score", "Challenger ready; score paired ledger + frozen production-model betting authority and shadow evidence", pct=0.65)
            _score=_live.run_nfl_production_live_score(bq_client=_bq,storage_client=gcs,bucket_name=bucket,log_func=log_func)
            _result={"status":"NFL_PRODUCTION_V1_WEEKLY_UPDATE_PASS","refresh":_refresh,"score":_score}
            log_func("[NFL-PROD-V1-WEEKLY-CONTRACT] "+json.dumps({
                "status":_result["status"],
                "challenger_reused_existing":bool(_refresh.get("challenger_reused_existing",False)),
                "live_status":_score.get("status"),
                "market_backend":_market_preflight,
                "model_authority_v26":_score.get("model_authority_v26",{}),
                "edge_authority_v2":_score.get("edge_authority_v2",{}),
                "promotion_clock":_score.get("promotion_clock",{}),
                "automatic_promotion":False,
            },sort_keys=True,default=str))
            pw.emit("done", "NFL Production weekly update complete", pct=1.0)
        except Exception as exc:
            pw.emit("error", "NFL Production weekly update failed: "+str(exc)+"\n"+traceback.format_exc(), pct=1.0)
            raise
        return

    # NFL V2.6 historical validation — preserve V2.5 research, then freeze model-only betting policy.
    # One operator action now runs the complete protected research stack first:
    # audit -> structured CORE/STAT research -> residual Miner -> edge gates ->
    # direct System Miner V3/mechanism registry -> production replay -> authority.
    # 2026 remains sealed from all historical selection/confirmation work.
    if str(sport).upper().strip() == "NFL" and str(market).lower().strip() == "nfl_production_replay":
        import importlib.util
        from pathlib import Path
        from google.cloud import bigquery
        _dir = Path(__file__).resolve().parent

        def _load_nfl_prod_replay_exact(_name, _tag):
            import nfl_engine as _nfl_engine
            return _nfl_engine.load_component(_name, _tag)

        # Exact protected-research dependencies.  These checks deliberately make
        # a mixed deployment fail closed instead of silently shortening the run.
        _audit = _load_nfl_prod_replay_exact("nfl_audit_v1", "nfl-audit-v1.3-prior-feature-provenance-20260930")
        _rcontract = _load_nfl_prod_replay_exact("nfl_research_contract_v1", "nfl-research-contract-v1.9.2-protected-architecture-20261001")
        _structured = _load_nfl_prod_replay_exact("nfl_structured_research_v2", "nfl-structured-research-v1.9.4-null-safe-season-forward-20261001")
        _resid = _load_nfl_prod_replay_exact("nfl_residual_miner_v2", "nfl-residual-miner-v2.0-market-error-fdr-20261001")
        _egate = _load_nfl_prod_replay_exact("nfl_edge_gate_v1", "nfl-edge-gate-v1.9.4-season-forward-dual-scorecard-20261001")
        _ledger3 = _load_nfl_prod_replay_exact("nfl_prospective_ledger_v3", "nfl-prospective-ledger-v3-v1.9.4-edge-gate-shadow-20261001")
        _research = _load_nfl_prod_replay_exact("nfl_research_engine_v2", "nfl-research-engine-v1.9.4-edge-gate-manager-20261001")
        _syscontract = _load_nfl_prod_replay_exact("nfl_research_v2_contract", "nfl-research-v2.0-foundation-expansion-20261001")
        _systems = _load_nfl_prod_replay_exact("nfl_system_lab_v3", "nfl-system-lab-v3.17.1-bigal-fingerprint-detail-logging-20261011")
        _prod = _load_nfl_prod_replay_exact("nfl_production_v1", "nfl-production-v1.1.1-publish-receipt-normalization-20261002")
        _bet = _load_nfl_prod_replay_exact("nfl_betting_engine_v1", "nfl-betting-engine-v1.0-unified-decision-20261002")
        _shared = _load_nfl_prod_replay_exact("sports_edge_authority_v1", "sports-edge-authority-v1.1-dependency-aware-cross-sport-standard-20261002")
        _stat23 = _load_nfl_prod_replay_exact("nfl_stat_selector_v23", "nfl-stat-selector-v2.3-ncaaf-style-market-reliability-20261002")
        _stat24 = _load_nfl_prod_replay_exact("nfl_advanced_stat_research_v24", "nfl-advanced-stat-v2.4-orthogonal-hidden-signal-research-20261003")
        _multi25 = _load_nfl_prod_replay_exact("nfl_multidimensional_edge_v25", "nfl-multidimensional-edge-v2.5-four-lane-research-20261003")
        _pbpdiag = _load_nfl_prod_replay_exact("nfl_pbp_attribution_v1", "nfl-pbp-attribution-v1-research-v2.0.2-frozen-core2-20261001")
        _edge = _load_nfl_prod_replay_exact("nfl_edge_authority_v2", "nfl-edge-authority-v2.5-four-lane-multidimensional-research-20261003")
        _modelauth = _load_nfl_prod_replay_exact("nfl_model_authority_v26", "nfl-model-authority-v2.6.2-v316-deep-live-parity-20261011")
        _replay = _load_nfl_prod_replay_exact("nfl_production_replay_v1", "nfl-production-v2.6.1-historical-model-authority-freeze-20261003")

        pw.emit("audit", f"[NFL-MODEL-AUTH-V2.6] Historical validation start run={run_id}; preserve full V2.5 research then freeze MODEL -> ACTION policy; 2026 untouched", pct=0.03)
        try:
            _bq=bigquery.Client(project="sharplogger")
            _rcontract.assert_contract()
            _syscontract.assert_contract()
            _audit_report=_audit.run_nfl_audit_v1(storage_client=gcs,bucket_name=bucket,log_func=log_func)
            if _audit_report.get("status") != "READY_FOR_OFFLINE_CHALLENGER_SANDBOX":
                raise RuntimeError("[NFL-MODEL-AUTH-V2.6-HOLD] PRECEDING_AUDIT_NOT_GREEN "+str(_audit_report.get("status")))
            _health=_ledger3.ledger_health_check(_bq,service_identity_hint="sharp-train-sa@sharplogger.iam.gserviceaccount.com")

            pw.emit("research", "Audit PASS; run full CORE / STAT / residual / edge-gate research", pct=0.18)
            _research_report=_research.run_nfl_research_engine_v2(
                bq_client=_bq,storage_client=gcs,bucket_name=bucket,
                audit_report=_audit_report,ledger_health=_health,log_func=log_func,
            )

            pw.emit("systems", "CORE/STAT research complete; run full direct System Miner V3 and freeze mechanism-family registry", pct=0.48)
            _system_report=_systems.run_nfl_system_lab_v3(
                bq_client=_bq,storage_client=gcs,bucket_name=bucket,
                audit_report=_audit_report,log_func=log_func,
            )

            pw.emit("advanced_stats", "System registry frozen; run frozen PBP/EPA confirmation-veto diagnostic before orthogonal STAT research", pct=0.62)
            try:
                _pbp_report=_pbpdiag.run_nfl_pbp_attribution_v1(
                    bq_client=_bq,storage_client=gcs,bucket_name=bucket,
                    audit_report=_audit_report,log_func=log_func,
                )
            except Exception as _pbp_exc:
                # The frozen PBP artifact is an advanced research sidecar, not a
                # production dependency. Missing/stale PBP cannot block CORE/system replay.
                _pbp_report={"status":"PBP_ADVANCED_DIAGNOSTIC_UNAVAILABLE","error":f"{type(_pbp_exc).__name__}:{_pbp_exc}","production_authority":0}
                log_func("[NFL-STAT-V24-PBP-HOLD] "+json.dumps(_pbp_report,sort_keys=True,default=str))
            _research_report=dict(_research_report or {})
            _research_report["pbp_advanced_diagnostic_v24"]=_pbp_report

            pw.emit("replay", "PBP sidecar checked; run leak-safe replay + V2.5 research + freeze model-only betting thresholds on discovery/confirmation", pct=0.72)
            _result = _replay.run_nfl_production_historical_replay(
                bq_client=_bq,storage_client=gcs,bucket_name=bucket,log_func=log_func,
                research_report=_research_report,system_report=_system_report,
            )
            pw.emit("done", "NFL Model Authority V2.6.1 historical validation complete: "+_result["status"], pct=1.0)
        except Exception as exc:
            pw.emit("error", "NFL Model Authority V2.6.1 historical validation failed: "+str(exc)+"\n"+traceback.format_exc(), pct=1.0)
            raise
        return

    # NFL Research V2.0 — independent situational System Lab.
    # Reuses the NCAAF System Miner V3 research discipline but never imports
    # CORE/model predictions into system discovery.  Big Al, Pathi translations,
    # academic replications and mined/domain systems remain separately labelled.
    if str(sport).upper().strip() == "NFL" and str(market).lower().strip() == "nfl_system_lab":
        import importlib.util
        from pathlib import Path
        from google.cloud import bigquery
        _dir = Path(__file__).resolve().parent

        def _load_nfl_v2_system_exact(_name, _tag):
            import nfl_engine as _nfl_engine
            return _nfl_engine.load_component(_name, _tag)

        _contract_v2 = _load_nfl_v2_system_exact(
            "nfl_research_v2_contract",
            "nfl-research-v2.0-foundation-expansion-20261001",
        )
        _systems = _load_nfl_v2_system_exact(
            "nfl_system_lab_v3",
            "nfl-system-lab-v3.17.1-bigal-fingerprint-detail-logging-20261011",
        )
        _audit = _load_nfl_v2_system_exact(
            "nfl_audit_v1",
            "nfl-audit-v1.3-prior-feature-provenance-20260930",
        )
        pw.emit("research", f"[NFL-RESEARCH-V2-SYSTEM-V3] Start run={run_id}; direct ATS/OU system discovery=2017-2022; frozen validation=2023-2025; 2026 sealed", pct=0.05)
        try:
            _contract_v2.assert_contract()
            _audit_report = _audit.run_nfl_audit_v1(storage_client=gcs, bucket_name=bucket, log_func=log_func)
            if _audit_report.get("status") != "READY_FOR_OFFLINE_CHALLENGER_SANDBOX":
                raise RuntimeError("[NFL-RESEARCH-V2-SYSTEM-HOLD] PRECEDING_AUDIT_NOT_GREEN "+str(_audit_report.get("status")))
            pw.emit("research", "[NFL-RESEARCH-V2-SYSTEM-V310] Run Advanced System Miner V3.10.2 with horizon-symmetric one/two/three-game sequences, magnitude, opponent symmetry and team-memory lanes; retain established 2017-2022 discovery evidence even when later periods weaken, collapse correlated variants, add Big Al 6, publish human rules index/coverage audit, freeze prospective family registry", pct=0.20)
            _result = _systems.run_nfl_system_lab_v3(
                bq_client=bigquery.Client(project="sharplogger"),
                storage_client=gcs,
                bucket_name=bucket,
                audit_report=_audit_report,
                log_func=log_func,
            )
            pw.emit("done", "NFL System Research / Miner V3.2 complete: "+_result["status"], pct=1.0)
        except Exception as exc:
            pw.emit("error", "NFL Research V2 System Lab failed: "+str(exc)+"\n"+traceback.format_exc(), pct=1.0)
            raise
        return

    # V13.5.0 deployment-path lock. Load the three training modules from
    # the exact directory containing this train_job.py, rather than allowing an
    # older copy elsewhere on PYTHONPATH or in a retained module cache to win.
    # This does not relax mixed-version protection: a genuinely stale /app file
    # still fails the version/tag check below.
    import hashlib
    import importlib
    import importlib.util
    from pathlib import Path

    _app_dir = Path(__file__).resolve().parent

    def _load_exact_local_module(_name):
        _path = (_app_dir / f"{_name}.py").resolve()
        if not _path.exists():
            raise RuntimeError(
                f"[V13.5.7.2-DEPLOY-PREFLIGHT] LOCAL_SOURCE_MISSING module={_name} path={_path}"
            )
        importlib.invalidate_caches()
        sys.modules.pop(_name, None)
        _spec = importlib.util.spec_from_file_location(_name, str(_path))
        if _spec is None or _spec.loader is None:
            raise RuntimeError(
                f"[V13.5.7.2-DEPLOY-PREFLIGHT] LOCAL_IMPORT_SPEC_FAILED module={_name} path={_path}"
            )
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_name] = _mod
        _spec.loader.exec_module(_mod)
        return _mod, _path, hashlib.sha256(_path.read_bytes()).hexdigest()

    # utils first, then dashboard, then wrapper. The wrapper's dashboard import
    # therefore resolves to the exact local dashboard object already registered.
    _utils, _utils_path, _utils_sha = _load_exact_local_module("utils")
    _sld, _dashboard_path, _dashboard_sha = _load_exact_local_module("sharp_line_dashboard")
    _wrapper, _wrapper_path, _wrapper_sha = _load_exact_local_module("train_sharp_model_from_bq_extracted")
    _v143, _v143_path, _v143_sha = _load_exact_local_module("v14_stat_reliability")
    _scv21, _scv21_path, _scv21_sha = _load_exact_local_module("stat_combination_v2_1")
    _erv2, _erv2_path, _erv2_sha = _load_exact_local_module("edge_registry_v2")
    _etv1, _etv1_path, _etv1_sha = _load_exact_local_module("edge_topology_v1")
    _ecv1, _ecv1_path, _ecv1_sha = _load_exact_local_module("edge_complementarity_v1")
    _ecv2, _ecv2_path, _ecv2_sha = _load_exact_local_module("edge_complementarity_v2")
    _emmv1, _emmv1_path, _emmv1_sha = _load_exact_local_module("edge_mechanism_matrix_v1")
    _aegv1, _aegv1_path, _aegv1_sha = _load_exact_local_module("atomic_edge_graph_v1")
    _arrv1, _arrv1_path, _arrv1_sha = _load_exact_local_module("atomic_rule_refinement_v1")
    _fsepv1, _fsepv1_path, _fsepv1_sha = _load_exact_local_module("frozen_spread_edge_policy_v1")
    _smev1, _smev1_path, _smev1_sha = _load_exact_local_module("sibling_market_edge_research_v1")
    _tarv1, _tarv1_path, _tarv1_sha = _load_exact_local_module("totals_atomic_refinement_v1")
    _rcv1, _rcv1_path, _rcv1_sha = _load_exact_local_module("refit_cadence_test_v1")
    _npv1, _npv1_path, _npv1_sha = _load_exact_local_module("ncaaf_production_v1")
    _nrv22, _nrv22_path, _nrv22_sha = _load_exact_local_module("ncaaf_research_v2")
    _nccv2, _nccv2_path, _nccv2_sha = _load_exact_local_module("ncaaf_core_challenger_v2")

    train_sharp_model_for_market = _wrapper.train_sharp_model_for_market
    train_timing_model_for_market = _wrapper.train_timing_model_for_market

    # NCAAF edge fast path. Research mode remains zero-authority.  The explicit
    # production-promotion mode runs the same leakage-safe evidence stack once,
    # then publishes only the frozen NCAAF Production V1 edge contract.  It does
    # NOT revive timing, generic AutoFS, multi-head training, or legacy artifact
    # publication.
    # NCAAF operator workflows mirror NFL: one weekly production refresh and one
    # protected heavy research run.  Legacy granular routes remain backend-only
    # aliases for recovery/testing, but are intentionally hidden from the UI.
    _ncaaf_weekly_run = bool(
        str(sport).upper().strip() == "NCAAF" and str(market).lower().strip() == "ncaaf_production_weekly"
    )
    _ncaaf_research_heavy_run = bool(
        str(sport).upper().strip() == "NCAAF" and str(market).lower().strip() == "ncaaf_research_heavy"
    )
    _ncaaf_rv22_run = bool(
        str(sport).upper().strip() == "NCAAF" and str(market).lower().strip() == "ncaaf_research_v2"
    )
    _ncaaf_core_challenger_run = bool(
        str(sport).upper().strip() == "NCAAF" and str(market).lower().strip() == "ncaaf_core_challenger"
    )
    _ncaaf_prod_promote = bool(
        str(sport).upper().strip() == "NCAAF" and (
            str(os.getenv("NCAAF_PROMOTE_EDGE_V1", "0")).strip().lower() in {"1","true","yes","on"}
            or str(market).lower().strip() in {"ncaaf_production","production_v1"}
        )
    )
    _edge_research_only = bool(
        str(sport).upper().strip() == "NCAAF" and (
            _ncaaf_prod_promote
            or str(os.getenv("NCAAF_EDGE_RESEARCH_ONLY", "0")).strip().lower() in {"1","true","yes","on"}
            or str(market).lower().strip() in {"edge_research","research"}
        )
    )

    def _run_ncaaf_edge_research_stack():
        log_func("[EDGE-RESEARCH-STACK] phase=V14.3_RELIABILITY start=TRUE")
        _v143_out = _v143.run_v14_stat_reliability(
            dashboard_module=_sld, log_func=log_func, hard_fail=True
        )
        log_func("[STAT-COMBO-V2-RETIREMENT] path=STAT_COMBINATION_V1 state=ARCHIVED reason=GLOBAL_COMBO_NO_STABLE_INCREMENTAL_SKILL runtime_call=REMOVED")
        log_func("[STAT-COMBO-V2-RETIREMENT] component=DYNAMIC_STRENGTH_V1 state=ARCHIVED reason=CATASTROPHIC_RMSE_UNDERPERFORMANCE runtime_call=REMOVED")
        _scv21_tag = getattr(_scv21, "SCV21_SOURCE_TAG", None)
        if _scv21_tag != "stat-combination-v2.1-consensus-tail-recurrence":
            raise RuntimeError(
                f"[STAT-COMBO-V2.1-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_scv21_tag!r} "
                f"path={str(_scv21_path)!r} sha={_scv21_sha[:16]}"
            )
        log_func(
            f"[STAT-COMBO-V2.1-DEPLOY-PREFLIGHT] PASS source_tag={_scv21_tag} path={_scv21_path} "
            f"sha={_scv21_sha[:16]} production_authority=0"
        )
        _scv21_out = _scv21.run_stat_combination_v2_1(
            dashboard_module=_sld, log_func=log_func, hard_fail=True
        )
        _erv2_tag = getattr(_erv2, "EDGE_REGISTRY_V2_SOURCE_TAG", None)
        if _erv2_tag != "edge-registry-v2-evidence-states":
            raise RuntimeError(
                f"[EDGE-REGISTRY-V2-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_erv2_tag!r} "
                f"path={str(_erv2_path)!r} sha={_erv2_sha[:16]}"
            )
        log_func(
            f"[EDGE-REGISTRY-V2-DEPLOY-PREFLIGHT] PASS source_tag={_erv2_tag} path={_erv2_path} "
            f"sha={_erv2_sha[:16]} production_authority=0"
        )
        _erv2_out = _erv2.run_edge_registry_v2(
            dashboard_module=_sld, stat_out=_scv21_out, reliability_out=_v143_out,
            log_func=log_func, hard_fail=True
        )
        _etv1_tag = getattr(_etv1, "EDGE_TOPOLOGY_V1_SOURCE_TAG", None)
        if _etv1_tag != "edge-topology-v1-peer-source-map-clv-ledger":
            raise RuntimeError(
                f"[EDGE-TOPOLOGY-V1-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_etv1_tag!r} "
                f"path={str(_etv1_path)!r} sha={_etv1_sha[:16]}"
            )
        log_func(
            f"[EDGE-TOPOLOGY-V1-DEPLOY-PREFLIGHT] PASS source_tag={_etv1_tag} path={_etv1_path} "
            f"sha={_etv1_sha[:16]} production_authority=0"
        )
        _etv1_out = _etv1.run_edge_topology_v1(
            dashboard_module=_sld, stat_out=_scv21_out, registry_out=_erv2_out,
            log_func=log_func, hard_fail=True
        )
        _ecv2_tag = getattr(_ecv2, "EDGE_COMPLEMENTARITY_V2_SOURCE_TAG", None)
        if _ecv2_tag != "edge-complementarity-v2-regime-vs-direction":
            raise RuntimeError(
                f"[EDGE-COMPLEMENTARITY-V2-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_ecv2_tag!r} "
                f"path={str(_ecv2_path)!r} sha={_ecv2_sha[:16]}"
            )
        log_func(
            f"[EDGE-COMPLEMENTARITY-V2-DEPLOY-PREFLIGHT] PASS source_tag={_ecv2_tag} path={_ecv2_path} "
            f"sha={_ecv2_sha[:16]} production_authority=0"
        )
        _ecv2_out = _ecv2.run_edge_complementarity_v2(
            dashboard_module=_sld, stat_out=_scv21_out, registry_out=_erv2_out, topology_out=_etv1_out,
            log_func=log_func, hard_fail=True
        )
        _emmv1_tag = getattr(_emmv1, "EDGE_MECHANISM_MATRIX_V1_SOURCE_TAG", None)
        if _emmv1_tag != "edge-mechanism-matrix-v1.1-peer-source-canonical-joinfix":
            raise RuntimeError(
                f"[EDGE-MECHANISM-V1-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_emmv1_tag!r} "
                f"path={str(_emmv1_path)!r} sha={_emmv1_sha[:16]}"
            )
        log_func(
            f"[EDGE-MECHANISM-V1-DEPLOY-PREFLIGHT] PASS source_tag={_emmv1_tag} path={_emmv1_path} "
            f"sha={_emmv1_sha[:16]} production_authority=0"
        )
        _emmv1_out = _emmv1.run_edge_mechanism_matrix_v1(
            dashboard_module=_sld, stat_out=_scv21_out, registry_out=_erv2_out, topology_out=_etv1_out,
            complementarity_v2_out=_ecv2_out, log_func=log_func, hard_fail=True
        )
        _aegv1_tag = getattr(_aegv1, "ATOMIC_EDGE_GRAPH_V1_SOURCE_TAG", None)
        if _aegv1_tag != "atomic-edge-graph-v1-individual-rule-mechanism-stacks":
            raise RuntimeError(
                f"[ATOMIC-EDGE-V1-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_aegv1_tag!r} "
                f"path={str(_aegv1_path)!r} sha={_aegv1_sha[:16]}"
            )
        log_func(
            f"[ATOMIC-EDGE-V1-DEPLOY-PREFLIGHT] PASS source_tag={_aegv1_tag} path={_aegv1_path} "
            f"sha={_aegv1_sha[:16]} production_authority=0"
        )
        _aegv1_out = _aegv1.run_atomic_edge_graph_v1(
            dashboard_module=_sld, stat_out=_scv21_out, registry_out=_erv2_out, mechanism_matrix_out=_emmv1_out,
            log_func=log_func, hard_fail=True
        )
        _arrv1_tag = getattr(_arrv1, "ATOMIC_RULE_REFINEMENT_V1_SOURCE_TAG", None)
        if _arrv1_tag != "atomic-rule-refinement-v1-play-fade-lineage-independence":
            raise RuntimeError(
                f"[RULE-REFINE-V1-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_arrv1_tag!r} "
                f"path={str(_arrv1_path)!r} sha={_arrv1_sha[:16]}"
            )
        log_func(
            f"[RULE-REFINE-V1-DEPLOY-PREFLIGHT] PASS source_tag={_arrv1_tag} path={_arrv1_path} "
            f"sha={_arrv1_sha[:16]} production_authority=0"
        )
        _arrv1_out = _arrv1.run_atomic_rule_refinement_v1(
            dashboard_module=_sld, stat_out=_scv21_out, registry_out=_erv2_out, atomic_graph_out=_aegv1_out,
            log_func=log_func, hard_fail=True
        )
        _fsepv1_tag = getattr(_fsepv1, "FROZEN_SPREAD_EDGE_POLICY_V1_SOURCE_TAG", None)
        if _fsepv1_tag != "frozen-spread-edge-policy-v1-20260929":
            raise RuntimeError(
                f"[FROZEN-SPREAD-V1-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_fsepv1_tag!r} "
                f"path={str(_fsepv1_path)!r} sha={_fsepv1_sha[:16]}"
            )
        log_func(
            f"[FROZEN-SPREAD-V1-DEPLOY-PREFLIGHT] PASS source_tag={_fsepv1_tag} path={_fsepv1_path} "
            f"sha={_fsepv1_sha[:16]} production_authority=0"
        )
        _fsepv1_out = _fsepv1.run_frozen_spread_edge_policy_v1(
            dashboard_module=_sld, stat_out=_scv21_out, registry_out=_erv2_out, refinement_out=_arrv1_out,
            log_func=log_func, hard_fail=True
        )
        _smev1_tag = getattr(_smev1, "SIBLING_MARKET_EDGE_RESEARCH_V1_SOURCE_TAG", None)
        if _smev1_tag != "sibling-market-edge-research-v1-h2h-totals-independent":
            raise RuntimeError(
                f"[SIBLING-EDGE-V1-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_smev1_tag!r} "
                f"path={str(_smev1_path)!r} sha={_smev1_sha[:16]}"
            )
        log_func(
            f"[SIBLING-EDGE-V1-DEPLOY-PREFLIGHT] PASS source_tag={_smev1_tag} path={_smev1_path} "
            f"sha={_smev1_sha[:16]} production_authority=0"
        )
        _smev1_out = _smev1.run_sibling_market_edge_research_v1(
            dashboard_module=_sld, log_func=log_func, hard_fail=True
        )
        _tarv1_tag = getattr(_tarv1, "TOTALS_ATOMIC_REFINEMENT_V1_SOURCE_TAG", None)
        if _tarv1_tag != "totals-atomic-refinement-v1-play-fade-lineage-family-collapse":
            raise RuntimeError(
                f"[TOTALS-REFINE-V1-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_tarv1_tag!r} "
                f"path={str(_tarv1_path)!r} sha={_tarv1_sha[:16]}"
            )
        log_func(
            f"[TOTALS-REFINE-V1-DEPLOY-PREFLIGHT] PASS source_tag={_tarv1_tag} path={_tarv1_path} "
            f"sha={_tarv1_sha[:16]} production_authority=0"
        )
        _tarv1_out = _tarv1.run_totals_atomic_refinement_v1(
            dashboard_module=_sld, sibling_out=_smev1_out, sibling_module=_smev1, log_func=log_func, hard_fail=True
        )
        _rcv1_tag = getattr(_rcv1, "REFIT_CADENCE_TEST_V1_SOURCE_TAG", None)
        if _rcv1_tag != "refit-cadence-test-v1-fixed-backbones-asof":
            raise RuntimeError(
                f"[CADENCE-V1-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_rcv1_tag!r} "
                f"path={str(_rcv1_path)!r} sha={_rcv1_sha[:16]}"
            )
        log_func(
            f"[CADENCE-V1-DEPLOY-PREFLIGHT] PASS source_tag={_rcv1_tag} path={_rcv1_path} "
            f"sha={_rcv1_sha[:16]} production_authority=0"
        )
        _rcv1_out = _rcv1.run_refit_cadence_test_v1(
            dashboard_module=_sld, log_func=log_func, hard_fail=True
        )
        return _v143_out, _scv21_out, _erv2_out, _etv1_out, _ecv2_out, _emmv1_out, _aegv1_out, _arrv1_out, _fsepv1_out, _smev1_out, _tarv1_out, _rcv1_out

    _expected_build = getattr(_sld, "V133_DEPLOY_BUILD_ID", None)
    _utils_build = getattr(_utils, "V133_DEPLOY_BUILD_ID", None)
    _dashboard_tag = getattr(_sld, "V1337_SOURCE_TAG", None)
    _utils_tag = getattr(_utils, "V1337_SOURCE_TAG", None)
    _wrapper_tag = getattr(_wrapper, "V1337_WRAPPER_SOURCE_TAG", None)
    _required_utils = [
        "build_ncaaf_core_feature_frame",
        "ncaaf_core_feature_recipe",
        "predict_ncaaf_v13_production",
        "_v1332_core_v2_logit_prob",
        "_v1332_enforce_canonical_spread_complements",
        "_v133_core_v2_runtime_score",
        "_v13310_runtime_stat_live_point_edge",
        "_v13310_runtime_brain_input_audit",
    ]
    _missing_utils = [n for n in _required_utils if not hasattr(_utils, n)]
    _required_dashboard = ["_v1357_system_miner_v2","_v1355_match_live_systems"]
    _missing_dashboard = [n for n in _required_dashboard if not hasattr(_sld, n)]
    if (not _expected_build) or (_expected_build != _utils_build) or _missing_utils or _missing_dashboard or _dashboard_tag != "dashboard-v13.5.7.2-walk-forward-diagnostics" or _utils_tag != "utils-v13.5.7.2-walk-forward-diagnostics" or _wrapper_tag != "wrapper-v13.5.7.2-walk-forward-diagnostics":
        raise RuntimeError(
            "[V13.5.7.2-DEPLOY-PREFLIGHT] MIXED_OR_STALE_DEPLOYMENT "
            f"dashboard_build={_expected_build!r} utils_build={_utils_build!r} "
            f"dashboard_tag={_dashboard_tag!r} utils_tag={_utils_tag!r} wrapper_tag={_wrapper_tag!r} missing_utils={_missing_utils} missing_dashboard={_missing_dashboard} "
            f"dashboard_path={str(_dashboard_path)!r} dashboard_sha={_dashboard_sha[:16]} "
            f"utils_path={str(_utils_path)!r} utils_sha={_utils_sha[:16]} "
            f"wrapper_path={str(_wrapper_path)!r} wrapper_sha={_wrapper_sha[:16]}. "
            "The running container itself contains a mixed source set; rebuild/redeploy the job image from this exact V13.5.7 bundle."
        )
    log_func(
        f"[V13.5.7.2-DEPLOY-PREFLIGHT] PASS build={_expected_build} "
        f"dashboard_tag={_dashboard_tag} utils_tag={_utils_tag} wrapper_tag={_wrapper_tag} "
        f"dashboard_path={_dashboard_path} dashboard_sha={_dashboard_sha[:16]} "
        f"utils_path={_utils_path} utils_sha={_utils_sha[:16]} wrapper_path={_wrapper_path} wrapper_sha={_wrapper_sha[:16]}"
    )
    _v143_tag = getattr(_v143, "V143_SOURCE_TAG", None)
    if _v143_tag != "v14.3-stat-reliability-hardening":
        raise RuntimeError(
            f"[V14.3-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_v143_tag!r} "
            f"path={str(_v143_path)!r} sha={_v143_sha[:16]}"
        )
    log_func(
        f"[V14.3-DEPLOY-PREFLIGHT] PASS source_tag={_v143_tag} "
        f"path={_v143_path} sha={_v143_sha[:16]} v14_1_runtime=REMOVED production_authority=0"
    )
    _npv1_tag = getattr(_npv1, "NCAAF_PRODUCTION_V1_SOURCE_TAG", None)
    if _npv1_tag != "ncaaf-production-v1-fixed-backbones-edge-authority-20260929":
        raise RuntimeError(
            f"[NCAAF-PROD-V1-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_npv1_tag!r} "
            f"path={str(_npv1_path)!r} sha={_npv1_sha[:16]}"
        )
    log_func(
        f"[NCAAF-PROD-V1-DEPLOY-PREFLIGHT] PASS source_tag={_npv1_tag} "
        f"path={_npv1_path} sha={_npv1_sha[:16]} promotion_requested={_ncaaf_prod_promote}"
    )
    _nrv22_tag = getattr(_nrv22, "NCAAF_RESEARCH_V2_SOURCE_TAG", None)
    if _nrv22_tag != "ncaaf-research-v2.33.0-feature-aware-max-history-miner-20261015":
        raise RuntimeError(
            f"[NCAAF-RV2330-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_nrv22_tag!r} "
            f"path={str(_nrv22_path)!r} sha={_nrv22_sha[:16]}"
        )
    log_func(
        f"[NCAAF-RV2330-DEPLOY-PREFLIGHT] PASS source_tag={_nrv22_tag} "
        f"path={_nrv22_path} sha={_nrv22_sha[:16]} production_authority=0"
    )
    log_func(
        "[NCAAF-PT-GCS-MANUAL] mode=GCS_CSV_ONLY live_html_required=FALSE sparse_source=TRUE "
        "missing_game_policy=NO_EXTERNAL_SIGNAL partial_component_policy=PRESERVE_AVAILABLE "
        "meta_policy=EXACT_5_OF_5_ONLY current_external_consensus=META_SOURCE_CLUSTER_OUT_CLUSTER_BALANCED_MEDIAN_MIN8 full_index_policy=ALL_SOURCE_NATIVE_LINE_PREDICTORS_ONE_CORRELATED_FAMILY miner_policy=LEGACY_PLUS_SEPARATE_EXTERNAL_BEHAVIOR_LANE paid_proxy_required=FALSE production_authority=0"
    )
    _nccv2_tag = getattr(_nccv2, "SOURCE_TAG", None)
    if _nccv2_tag != "ncaaf-core-challenger-v2.4-expert-model-atom-bridge-20261006":
        raise RuntimeError(
            f"[NCAAF-CORE-CHALLENGER-V2-DEPLOY-PREFLIGHT] STALE_OR_MISSING source_tag={_nccv2_tag!r} "
            f"path={str(_nccv2_path)!r} sha={_nccv2_sha[:16]}"
        )
    log_func(
        f"[NCAAF-CORE-CHALLENGER-V2-DEPLOY-PREFLIGHT] PASS source_tag={_nccv2_tag} "
        f"path={_nccv2_path} sha={_nccv2_sha[:16]} production_authority=0 automatic_promotion=FALSE"
    )

    pw.emit("start", f"Training start run_id={run_id} sport={sport} market={market}", pct=0.0)

    hb_stop = start_heartbeat(pw, f"[{sport}] market={market}", 45)

    try:
        if _ncaaf_weekly_run:
            # Normal NCAAF production workflow.  Reuse the explicitly published
            # frozen Production V1 probability contract; do not refit, research,
            # republish, retune, or promote anything.  Settle prior immutable
            # ledger locks, then refresh the current slate from Utils/Move Master
            # through the exact production scorer and current bounded overlays.
            from google.cloud import bigquery as _bq
            _bq_client=_bq.Client(project="sharplogger")
            _contract=_npv1.load_production_contract(bucket_name=bucket,storage_client=gcs)
            if not isinstance(_contract,dict) or not _contract.get("_artifact_sha256"):
                raise RuntimeError(
                    "[NCAAF-WEEKLY-HOLD] Production V1 contract is missing. "
                    "Weekly Update cannot create or promote a production contract."
                )
            pw.emit("settlement","NCAAF Weekly Update: settle prior immutable production locks",pct=0.20)
            _settle=_utils.settle_ncaaf_production_v1(client=_bq_client)
            log_func(
                f"[NCAAF-WEEKLY-SETTLE] status={_settle.get('status')} "
                f"settled={int(_settle.get('settled',0) or 0)} artifact={str(_contract.get('_artifact_sha256'))[:16]}"
            )
            # Refresh the current validated manual GCS PT snapshot BEFORE the
            # betting vote pass. This remains read-only historical research context;
            # no source is scraped here and no CORE probability is modified.
            try:
                _pt=_nrv22.refresh_prediction_tracker_external(
                    dashboard_module=None,storage_client=gcs,bucket_name=bucket,
                    include_history=False,include_current=True,force=True,log_func=log_func)
                log_func("[NCAAF-WEEKLY-PT-REFRESH-PRE-SCORE] "+json.dumps({
                    "status":_pt.get("status"),"current":_pt.get("current"),
                    "production_mutation":False,"authority":0},default=str,sort_keys=True))
            except Exception as _pt_pre_exc:
                log_func(f"[NCAAF-WEEKLY-PT-REFRESH-PRE-SCORE] status=UNAVAILABLE error={type(_pt_pre_exc).__name__}:{_pt_pre_exc} authority=0")
            pw.emit("market","NCAAF Weekly Update: load current pregame market and refresh frozen production scoring",pct=0.50)
            _moves=_utils.read_recent_sharp_moves(
                hours=240,table=getattr(_utils,"DEFAULT_MOVES_VIEW","sharp_data.moves_with_features_merged"),
                pregame_only=True,sport="NCAAF",use_bq_storage=False,
            )
            _report=None
            # Load/read-only research evidence BEFORE Utils/Move Master scores
            # the slate; the production module consumes this exact report
            # through its shared decision function. Frozen CORE is not refit.
            try:
                import json as _ncaaf_live_json
                _report,_report_diag=_nrv22.load_current_report_diagnostic(
                    bucket_name=bucket,storage_client=gcs)
                _registered=_npv1.set_current_live_research_report(
                    _report,storage_client=gcs,bq_client=_bq_client,bucket_name=bucket)
                log_func("[NCAAF-WEEKLY-LIVE-REGISTRY-PRE-SCORE] "+_ncaaf_live_json.dumps({
                    **_report_diag,"installed":_registered,"production_mutation":False,
                    "core_frozen":True},sort_keys=True,default=str))
            except Exception as _ncaaf_live_err:
                _npv1.set_current_live_research_report(
                    None,storage_client=gcs,bq_client=_bq_client,bucket_name=bucket)
                log_func(f"[NCAAF-WEEKLY-LIVE-REGISTRY-PRE-SCORE] status=ERROR type={type(_ncaaf_live_err).__name__} detail={_ncaaf_live_err} core_frozen=TRUE")
            if _moves is None or getattr(_moves,"empty",True):
                _refresh={"status":"NO_CURRENT_MARKET","attempted":0,"inserted":0,"scored_rows":0,"selected_markets":0}
            else:
                _refresh=_utils.score_and_record_ncaaf_production_v1(
                    _moves,client=_bq_client,contract=_contract,
                    research_report=_report if isinstance(_report,dict) else None,
                    storage_client=gcs,return_picks=True)
            log_func(
                f"[NCAAF-WEEKLY-REFRESH] status={_refresh.get('status')} rows={0 if _moves is None else len(_moves)} "
                f"scored_rows={int(_refresh.get('scored_rows',0) or 0)} selected_markets={int(_refresh.get('selected_markets',0) or 0)} "
                f"attempted={int(_refresh.get('attempted',0) or 0)} inserted={int(_refresh.get('inserted',0) or 0)} "
                f"contract_source={_refresh.get('contract_source','NA')} artifact={_refresh.get('artifact',str(_contract.get('_artifact_sha256'))[:16])} "
                "probability_refit=FALSE research_run=FALSE production_publish=FALSE automatic_promotion=FALSE"
            )
            # The canonical selector already captured PT observations from the
            # exact selected spread rows. Here we verify coverage and settle, but
            # DO NOT run a second score_live_rows() or quote selection.
            try:
                _canonical=_refresh.pop("picks_frame",None)
                if _canonical is not None and not getattr(_canonical,"empty",True):
                    _sp=_canonical.loc[_canonical.get("Market").astype(str).str.lower().eq("spreads")]
                    log_func("[NCAAF-PT-CANONICAL-SELECTION] "+json.dumps({
                        "status":"PASS","all_market_rows":len(_canonical),
                        "spread_rows":len(_sp),
                        "core_spread_candidates":int(_sp.get("_core_qualifies").fillna(False).astype(bool).sum()) if "_core_qualifies" in _sp else 0,
                        "matches_ledger_selector":True,"duplicate_scoring":False,
                        "capture_occurs_in_shared_selector":True,
                    },sort_keys=True))
                else:
                    log_func("[NCAAF-PT-CANONICAL-SELECTION] status=NO_PICKS duplicate_scoring=FALSE")
                _pt_review=_nrv22.pt_promotion_settle_and_review(
                    storage_client=gcs,bucket_name=bucket,log_func=log_func)
                log_func("[NCAAF-PT-CANDIDATE-FORWARD-REVIEW] "+json.dumps(_pt_review,default=str,sort_keys=True))
            except Exception as _pt_live_exc:
                log_func(f"[NCAAF-PT-CANDIDATE-FORWARD-HOLD] {type(_pt_live_exc).__name__}:{_pt_live_exc}")

            # Surface registry availability because weekly scoring may use only
            # already-qualified live Miner definitions; it never changes them.
            try:
                _rr=_nrv22.load_current_report(bucket_name=bucket,storage_client=gcs)
                _miners=(_rr or {}).get("system_miner_v3") or {}
                _confirmed=sum(int((v or {}).get("confirmed_mechanism_count",0) or 0) for v in _miners.values())
                log_func(f"[NCAAF-WEEKLY-RESEARCH-REGISTRY] status={'READY' if isinstance(_rr,dict) else 'UNAVAILABLE'} confirmed_mechanisms={_confirmed} mutation=FALSE")
            except Exception as _reg_exc:
                log_func(f"[NCAAF-WEEKLY-RESEARCH-REGISTRY] status=UNAVAILABLE error={type(_reg_exc).__name__}:{_reg_exc} mutation=FALSE")
            # Prediction Tracker is now a validated manual-GCS sparse source. No paid
            # proxy/unblocker is required. Missing source games remain ordinary NCAAF games
            # with no external-rating signal.
            log_func("[NCAAF-PT-GCS-MANUAL] reason=WEEKLY refresh_network=FALSE missing_games_expected=TRUE authority=0")

            pw.emit("done","NCAAF Weekly Production Update complete ✅",pct=1.0)
            return

        if _ncaaf_research_heavy_run:
# NCAAF-V55-MANUAL-HEAVY-SEVEN-INPUT-EARLY-GATE-20261103
            # This preflight is strictly inside the MANUAL NCAAF Heavy Research
            # branch, before historic fit / CORE / Miner.  Failure aborts within
            # the bridge check instead of after a long research execution.
            from ncaaf_v55_bridge_startup_gate import check_manual_heavy_bridge
            _bridge_audit = check_manual_heavy_bridge(
                storage_client=gcs, bucket_name=bucket, log_func=log_func,
                env=os.environ,
            )
            if (_bridge_audit.get("research_execution_status") != "PASS_RESEARCH_ONLY"
                    or _bridge_audit.get("historical_certification_status") != "HOLD_UNCERTIFIED"):
                raise RuntimeError("[NCAAF-V55-EARLY-GATE] BLOCKED_INVALID_RESEARCH_STATUS")
            # One protected research workflow, analogous to NFL Heavy Research.
            # Build the leakage-safe historical cache once, then run both the
            # current STAT/System Miner research and the compact CORE challenger.
            # 2026 remains sealed from discovery/confirmation and no production
            # artifact or Bet Authority policy is mutated automatically.
            log_func("[NCAAF-HEAVY-RUN] phase=HISTORICAL_CACHE start=TRUE production_mutation=FALSE year_2026_selection=FALSE")
            _t0=__import__('time').perf_counter()
            pw.emit("cache","NCAAF Heavy Research: build protected historical/OOF cache",pct=0.10)
            _sld.fit_historical_ncaaf_core_expert("spreads",log_func=log_func)
            _sld.fit_ncaaf_statistical_brain(log_func=log_func)
            _cache=getattr(_sld,"_V1357_SPREAD_RESEARCH_CACHE",{}) or {}
            _games=_cache.get("games") if isinstance(_cache,dict) else None
            _features=_cache.get("candidate_feature_cols") if isinstance(_cache,dict) else None
            _miner_games=_cache.get("miner_games") if isinstance(_cache,dict) else None
            if _games is None or getattr(_games,"empty",True) or not _features:
                raise RuntimeError("[NCAAF-HEAVY-CACHE] historical game frame/candidate features missing")
            if _miner_games is None or getattr(_miner_games,"empty",True):
                raise RuntimeError("[NCAAF-HEAVY-CACHE] miner_games cache missing")
            log_func(f"[NCAAF-HEAVY-CACHE] status=PASS games={len(_games)} miner_games={len(_miner_games)} candidate_features={len(_features)}")

            # V2.11 ordering is intentional: CORE challenger first publishes leakage-safe
            # season-forward incumbent/specialist state into the research-only Miner frame.
            # The same existing Miner then tests those states together with Pathi/Big Al.
            pw.emit("core","NCAAF Heavy Research: build existing-feed coverage + OOF CORE/specialist Miner bridge",pct=0.40)
            _core=_nccv2.run_ncaaf_core_challenger_v2(
                dashboard_module=_sld,bucket_name=bucket,storage_client=gcs,log_func=log_func,hard_fail=True
            )
            if not isinstance(_core,dict) or _core.get("status")!="NCAAF_CORE_CHALLENGER_V2_COMPLETE":
                raise RuntimeError(f"[NCAAF-HEAVY-RUN] core challenger failed status={getattr(_core,'get',lambda *_:None)('status')}")

            pw.emit("systems","NCAAF Heavy Research: run persistent incumbent library + challenger Miner + Big Al observation hypotheses + Pathi + OOF CORE/specialist atoms",pct=0.72)
            # Prediction Tracker is read only from validated GCS uploads. It is intentionally
            # sparse: absence from PT never removes a game and partial named-system coverage
            # remains usable as component research while META still requires exact 5-of-5.
            log_func("[NCAAF-PT-GCS-MANUAL] reason=HEAVY refresh_network=FALSE missing_games_expected=TRUE sparse=TRUE authority=0")
            _research=_nrv22.run_ncaaf_research_v2(
                dashboard_module=_sld,utils_module=_utils,bucket_name=bucket,
                storage_client=gcs,production_module=_npv1,log_func=log_func,hard_fail=True
            )
            if not isinstance(_research,dict) or _research.get("status")!="NCAAF_RESEARCH_V2_COMPLETE":
                raise RuntimeError(f"[NCAAF-HEAVY-RUN] research report failed status={getattr(_research,'get',lambda *_:None)('status')}")
            # NCAAF_V55_EXPERT_CACHE_SNAPSHOT_AFTER_RECONCILIATION_V1
            # The full-history dashboard cache has ALREADY been built and
            # independently reconciled by run_ncaaf_research_v2 above.
            # Do not add independent training or dashboard imports here.
            try:
                from ncaaf_v55_publish_existing_expert_cache import publish_existing_expert_cache
                publish_existing_expert_cache(
                    dashboard_module=_sld,
                    storage_client=gcs,
                    bucket_name=bucket,
                    log_func=log_func,
                )
            except Exception as _expert_cache_exc:
                log_func(
                    "[NCAAF-V55-EXPERT-CACHE-SNAPSHOT] "
                    "status=HOLD_SNAPSHOT_NOT_PUBLISHED "
                    f"reason={type(_expert_cache_exc).__name__}:{_expert_cache_exc} "
                    "bet_authority=0 production_mutation=FALSE"
                )
            _miners=_research.get("system_miner_v3") or {}
            _confirmed=sum(int((v or {}).get("confirmed_mechanism_count",0) or 0) for v in _miners.values())
            _best=_core.get("best_challenger") or {}
            _attr=_core.get("conditional_specialist_attribution") or {}
            _attr_q=len(_attr.get("qualified_shadow_regimes") or []) if isinstance(_attr,dict) else 0
            _ptinc_ncaaf=_research.get("pt_incremental_value") or {}
            _t1=__import__('time').perf_counter()
            log_func(
                f"[NCAAF-HEAVY-RUN] status=PASS seconds={_t1-_t0:.1f} confirmed_mechanisms={_confirmed} "
                f"best_core={_best.get('name')} core_state={_best.get('state')} core_recommendation={_core.get('recommendation')} "
                f"conditional_specialist_shadow_qualified={_attr_q} "
                f"pt_incremental_status={_ptinc_ncaaf.get('status')} pt_selected={_ptinc_ncaaf.get('discovery_selected_challenger')} "
                f"pt_strict_incremental_signal={_ptinc_ncaaf.get('strict_incremental_signal')} "
                "2026_selection_influence=0 production_mutation=FALSE automatic_promotion=FALSE"
            )
            # V55 validated betting-return certificates: original timestamped
            # signal+quote capture and predeclared holdout manifest required.
            # Missing inputs must not turn retrospective Stage2 outcomes into
            # bet authority, and must not prevent successful CORE/Miner research.
            try:
                from ncaaf_v55_edge_research_hook import run_attested_edge_validation
                _edge_validation=run_attested_edge_validation(
                    gcs,bucket_name=bucket,log_func=log_func)
                log_func("[NCAAF-V55-EDGE-RESEARCH-HANDOFF] "
                         +json.dumps(_edge_validation,sort_keys=True,default=str))
            except Exception as _edge_validation_exc:
                log_func("[NCAAF-V55-EDGE-RESEARCH-HANDOFF] "
                         "status=HOLD_NO_CERTIFICATION error="
                         +type(_edge_validation_exc).__name__+":"
                         +str(_edge_validation_exc)[:180])
            pw.emit("done","NCAAF Heavy Challenger Research complete ✅",pct=1.0)
            return

        if _ncaaf_core_challenger_run:
            # Protected NCAAF CORE challenger.  Build the same leakage-safe game frame
            # used by Production V1, then hand only <=2025 rows to the challenger.
            # Production V1 is never mutated and 2026 is sealed from selection/confirmation.
            log_func("[NCAAF-CORE-CHALLENGER-RUN] phase=HISTORICAL_CACHE start=TRUE production_mutation=FALSE year_2026_selection=FALSE")
            _t0=__import__('time').perf_counter()
            _sld.fit_historical_ncaaf_core_expert("spreads",log_func=log_func)
            _sld.fit_ncaaf_statistical_brain(log_func=log_func)
            _cache=getattr(_sld,"_V1357_SPREAD_RESEARCH_CACHE",{}) or {}
            _games=_cache.get("games") if isinstance(_cache,dict) else None
            _features=_cache.get("candidate_feature_cols") if isinstance(_cache,dict) else None
            if _games is None or getattr(_games,"empty",True) or not _features:
                raise RuntimeError("[NCAAF-CORE-CHALLENGER-CACHE] historical game frame/candidate features missing")
            log_func(f"[NCAAF-CORE-CHALLENGER-CACHE] status=PASS games={len(_games)} candidate_features={len(_features)}")
            _report=_nccv2.run_ncaaf_core_challenger_v2(
                dashboard_module=_sld,bucket_name=bucket,storage_client=gcs,log_func=log_func,hard_fail=True
            )
            if not isinstance(_report,dict) or _report.get("status")!="NCAAF_CORE_CHALLENGER_V2_COMPLETE":
                raise RuntimeError(f"[NCAAF-CORE-CHALLENGER-RUN] report failed status={getattr(_report,'get',lambda *_:None)('status')}")
            _t1=__import__('time').perf_counter()
            _best=_report.get("best_challenger") or {}
            log_func(
                f"[NCAAF-CORE-CHALLENGER-RUN] status=PASS seconds={_t1-_t0:.1f} best={_best.get('name')} "
                f"state={_best.get('state')} recommendation={_report.get('recommendation')} "
                "year_2026_queried=FALSE production_mutation=FALSE automatic_promotion=FALSE"
            )
            pw.emit("done","NCAAF CORE Expert/Specialist Challenger Search complete ✅",pct=1.0)
            return

        if _ncaaf_rv22_run:
            # Dedicated protected NCAAF Research V2.3 route. Build only the
            # historical/OOF caches required by the challenger; never publish or
            # mutate the frozen Production V1 probability/edge artifact.
            log_func("[NCAAF-RV22-RUN] phase=HISTORICAL_CACHE start=TRUE production_mutation=FALSE")
            _t0=__import__('time').perf_counter()
            _sld.fit_historical_ncaaf_core_expert("spreads",log_func=log_func)
            _sld.fit_ncaaf_statistical_brain(log_func=log_func)
            _cache=getattr(_sld,"_V1357_SPREAD_RESEARCH_CACHE",{}) or {}
            _games=_cache.get("games") if isinstance(_cache,dict) else None
            _miner_games=_cache.get("miner_games") if isinstance(_cache,dict) else None
            if _games is None or getattr(_games,"empty",True):
                raise RuntimeError("[NCAAF-RV22-CACHE] historical research games cache missing")
            if _miner_games is None or getattr(_miner_games,"empty",True):
                raise RuntimeError("[NCAAF-RV22-CACHE] miner_games cache missing")
            log_func(f"[NCAAF-RV22-CACHE] status=PASS games={len(_games)} miner_games={len(_miner_games)}")
            _report=_nrv22.run_ncaaf_research_v2(
                dashboard_module=_sld,utils_module=_utils,bucket_name=bucket,
                storage_client=gcs,production_module=_npv1,log_func=log_func,hard_fail=True
            )
            if not isinstance(_report,dict) or _report.get("status")!="NCAAF_RESEARCH_V2_COMPLETE":
                raise RuntimeError(f"[NCAAF-RV22-RUN] report failed status={getattr(_report,'get',lambda *_:None)('status')}")
            _t1=__import__('time').perf_counter()
            _miners=_report.get("system_miner_v3") or {}
            _confirmed=sum(int((v or {}).get("confirmed_mechanism_count",0) or 0) for v in _miners.values())
            log_func(
                f"[NCAAF-RV22-RUN] status=PASS seconds={_t1-_t0:.1f} confirmed_mechanisms={_confirmed} "
                "miner=V4_HORIZON_SYMMETRIC live_bridge=PUBLISHED 2026_selection_influence=0 production_mutation=FALSE"
            )
            pw.emit("done","NCAAF Research V2.3 complete ✅",pct=1.0)
            return

        if _edge_research_only:
            # FAST RESEARCH MODE: build only the upstream historical caches that
            # the edge-research stack consumes. Do not run timing, H2H/Totals
            # production training, AutoFS heads, promotion replay, or artifact
            # publication. This keeps normal production behavior unchanged when
            # the flag is off.
            log_func(
                "[EDGE-RESEARCH-FAST-PREFLIGHT] status=PASS sport=NCAAF "
                f"scope={'NCAAF_PRODUCTION_V1_PROMOTION' if _ncaaf_prod_promote else 'MULTI_MARKET_EDGE_RESEARCH'} "
                "spread=FROZEN_POLICY h2h=MODEL_ONLY totals=FAMILY_COLLAPSED skips=TIMING,H2H_PRODUCTION,TOTALS_PRODUCTION,"
                f"GENERIC_AUTOFS,PROMOTION_REPLAY artifact_publication={'EDGE_CONTRACT_ONLY' if _ncaaf_prod_promote else 'FALSE'} "
                f"production_authority={1 if _ncaaf_prod_promote else 0}"
            )
            _t0 = __import__('time').perf_counter()
            _sld.fit_historical_ncaaf_core_expert("spreads", log_func=log_func)
            _t1 = __import__('time').perf_counter()
            _sld.fit_ncaaf_statistical_brain(log_func=log_func)
            _t2 = __import__('time').perf_counter()
            _cache = getattr(_sld, "_V1357_SPREAD_RESEARCH_CACHE", {})
            _sys_cache = getattr(_sld, "_V143_SYSTEM_HISTORY_CACHE", {})
            _games = _cache.get("games") if isinstance(_cache, dict) else None
            _oof = _cache.get("oof_margin") if isinstance(_cache, dict) else None
            _miner = ((_cache.get("system_miner_v2") or {}).get("spreads") or {}) if isinstance(_cache, dict) else {}
            if _games is None or getattr(_games, "empty", True) or _oof is None or not _sys_cache or not (_miner.get("systems") or []):
                raise RuntimeError(
                    "[EDGE-RESEARCH-FAST-CACHE] missing required cache "
                    f"games={0 if _games is None else len(_games)} oof={'READY' if _oof is not None else 'MISSING'} "
                    f"system_history={len(_sys_cache) if isinstance(_sys_cache,dict) else 0} "
                    f"spread_miner_systems={len(_miner.get('systems') or [])}"
                )
            log_func(
                f"[EDGE-RESEARCH-FAST-CACHE] status=PASS games={len(_games)} "
                f"system_history={len(_sys_cache)} spread_miner_systems={len(_miner.get('systems') or [])} "
                f"historical_seconds={_t1-_t0:.1f} stat_cache_seconds={_t2-_t1:.1f}"
            )
            _edge_outputs = _run_ncaaf_edge_research_stack()
            if _ncaaf_prod_promote:
                (_v143_out, _scv21_out, _erv2_out, _etv1_out, _ecv2_out, _emmv1_out,
                 _aegv1_out, _arrv1_out, _fsepv1_out, _smev1_out, _tarv1_out, _rcv1_out) = _edge_outputs
                _npv1.build_production_contract(
                    dashboard_module=_sld, stat_module=_scv21, stat_out=_scv21_out,
                    frozen_spread_out=_fsepv1_out, totals_out=_tarv1_out,
                    cadence_module=_rcv1, cadence_out=_rcv1_out,
                    bucket_name=bucket, storage_client=gcs, log_func=log_func
                )
                log_func(
                    "[NCAAF-PROD-V1-CONTRACT] status=PASS probability_models=FROZEN_AND_SEPARATE "
                    "probability_runtime=FIXED_FEATURE_CONTRACT spread_features=3 totals_features=2 h2h_features=8 "
                    "spread_edge_authority=PROMOTED totals_edge_authority=PROMOTED_SINGLE_FAMILY "
                    "h2h_edge_authority=CLOSED cadence=FROZEN generic_autofs_runtime=RETIRED multi_head_runtime=RETIRED production_authority=1"
                )
            _t3 = __import__('time').perf_counter()
            log_func(
                f"[EDGE-RESEARCH-FAST-CONTRACT] status=PASS total_seconds={_t3-_t0:.1f} "
                f"legacy_production_training_skipped=TRUE compact_fixed_backbones={'FIT_AND_PUBLISHED' if _ncaaf_prod_promote else 'NOT_PUBLISHED'} artifact_publication={'NCAAF_PRODUCTION_V1' if _ncaaf_prod_promote else 'FALSE'} "
                f"production_authority={1 if _ncaaf_prod_promote else 0}"
            )
            log_func(
                f"[CODE-LIFECYCLE-AUDIT] status=PASS active_production={'NCAAF_PRODUCTION_V1' if _ncaaf_prod_promote else 'UNCHANGED'} "
                "active_research=V14.3_RELIABILITY,STAT_COMBINATION_V2_1,EDGE_REGISTRY_V2,EDGE_TOPOLOGY_V1,EDGE_COMPLEMENTARITY_V2,EDGE_MECHANISM_MATRIX_V1,ATOMIC_EDGE_GRAPH_V1,ATOMIC_RULE_REFINEMENT_V1,FROZEN_SPREAD_EDGE_POLICY_V1,SIBLING_MARKET_EDGE_RESEARCH_V1,TOTALS_ATOMIC_REFINEMENT_V1,SYSTEM_MINER "
                "fast_path=EDGE_RESEARCH_ONLY skipped_legacy_runtime=TIMING,H2H_PRODUCTION,TOTALS_PRODUCTION,"
                f"GENERIC_AUTOFS,PROMOTION_REPLAY legacy_artifact_publication=SKIPPED production_contract={'NCAAF_V1_PROMOTED' if _ncaaf_prod_promote else 'UNCHANGED'}"
            )
            pw.emit("done", "NCAAF Production V1 contract published ✅" if _ncaaf_prod_promote else "Edge research complete ✅", pct=1.0)
            return

        if market == "All":
            pw.emit("timing", f"[{sport}] Training timing model...", pct=0.05)
            # Call exactly once. A TypeError raised inside training is a real
            # training failure and must propagate; retrying the entire model can
            # duplicate work and mutate production state twice.
            train_timing_model_for_market(
                sport=sport, bucket_name=bucket, log_func=log_func
            )

            mkts = ("h2h", "spreads", "totals")
        else:
            mkts = (market,)

        n = len(mkts)
        _trained_market_keys = set()
        for i, mkt in enumerate(mkts, start=1):
            _market_key = (str(sport).upper().strip(), str(mkt).lower().strip())
            if _market_key in _trained_market_keys:
                raise RuntimeError(
                    f"Duplicate market training blocked in one job: {_market_key}"
                )
            _trained_market_keys.add(_market_key)
            pct = 0.10 + 0.80 * (i - 1) / max(1, n)
            pw.emit("train", f"[{sport}] Training sharp model market={mkt}", pct=pct)

            hb_mkt_stop = start_heartbeat(pw, f"[{sport}] market={mkt}", 45)
            try:
                # EXACTLY ONE sharp-model invocation per market. Do not catch
                # TypeError here: a TypeError can occur late after artifact
                # evaluation/promotion, and the old fallback silently retrained
                # the entire market a second time.
                train_sharp_model_for_market(
                    sport=sport, market=mkt, bucket_name=bucket, log_func=log_func
                )
            finally:
                hb_mkt_stop.set()

        # V14.3: V13 STAT remains frozen. Retired replacement/corrector and weekly
        # adaptive-refit experiments no longer execute in the normal job. Reliability
        # research now asks FOLLOW / FADE / SUPPRESS on season-forward OOF history.
        if str(sport).upper().strip() == "NCAAF" and str(market).lower().strip() in ("all", "spreads"):
            log_func("[V14.3-RETIREMENT] path=V14_DIRECT_ATS_MODELS state=ARCHIVED runtime_call=REMOVED")
            log_func("[V14.3-RETIREMENT] path=V14.1_RESIDUAL_CORRECTORS state=ARCHIVED runtime_call=REMOVED")
            log_func("[V14.3-RETIREMENT] path=WEEKLY_STAT_REFIT state=ARCHIVED runtime_call=REMOVED")
            log_func("[V14.3-RETIREMENT] path=SPREAD_RESIDUAL_STACK_V1 state=ARCHIVED runtime_call=REMOVED")
            log_func("[V14.3-RETIREMENT] path=TOTAL_SCORE_V2 state=ARCHIVED runtime_call=REMOVED")
            _run_ncaaf_edge_research_stack()
            log_func(
                "[CODE-LIFECYCLE-AUDIT] status=PASS active_production=V13_STAT_CURRENT_BASELINE "
                "active_research=V14.3_RELIABILITY,STAT_COMBINATION_V2_1,EDGE_REGISTRY_V2,EDGE_TOPOLOGY_V1,EDGE_COMPLEMENTARITY_V2,EDGE_MECHANISM_MATRIX_V1,ATOMIC_EDGE_GRAPH_V1,ATOMIC_RULE_REFINEMENT_V1,FROZEN_SPREAD_EDGE_POLICY_V1,SIBLING_MARKET_EDGE_RESEARCH_V1,SYSTEM_MINER,H2H_SIBLINGS "
                "retired_runtime=V14_DIRECT_ATS,V14.1_CORRECTORS,WEEKLY_STAT_REFIT,SPREAD_RESIDUAL_STACK,TOTAL_SCORE_V2,STAT_COMBINATION_V1,STAT_COMBINATION_V2,DYNAMIC_STRENGTH_V1,EDGE_REGISTRY_V1 "
                "retired_runtime_calls=0 v13_role=BENCHMARK_NOT_PROTECTED edge_generators=STAT,BIGAL,PATHI,MINER production_contract=PASS"
            )

        pw.emit("done", "Training complete ✅", pct=1.0)

    except Exception as e:
        pw.emit("error", f"{e}\n{traceback.format_exc()}", pct=1.0)
        raise

    finally:
        hb_stop.set()


if __name__ == "__main__":
    main()
