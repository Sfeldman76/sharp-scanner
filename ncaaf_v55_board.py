# NCAAF_V55_REGISTRY_MARKET_GUARDED_FIX_20261102: safe source-checked registry version + snapshot display only
"""NCAAF V5.5 backend-only model publication and scanner-quote handoff.

The current backend builds the upcoming slate from canonical CFBD forward games.
The quote bridge uses independently validated scanner prices. No legacy weekly
scorer, legacy publication path, or V1 fallback.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import unicodedata
import os
import uuid
from datetime import datetime, timezone

TABLE = os.getenv("NCAAF_V55_BOARD_TABLE", "sharplogger.sharp_data.ncaaf_v55_live_board")
SOURCE_STATUS = "COMPLETE_V55_INDEPENDENT_WEEKLY_SHADOW"
# Explicit project-owner decision: V5.5 replaces V1 as the *betting selection*
# authority. This is intentionally not represented as independently calibrated.
V55_POLICY_ID = "V55-UNIFIED-SEVEN-BRAIN-VALIDATED-BETTING-EDGE-20261106-R1"
V55_POLICY_STATUS = "OOS_VALIDATED_BETTING_EDGE_AUTHORITY"
V55_BOARD_READER_REVISION = "R10"
V55_R4_READER_POLICY = "V55-UNIFIED-SEVEN-BRAIN-FULL-HISTORY-REPRICING-R4"
V55_R4_READER_STATUS = "VERIFIED_FULL_HISTORY_CURRENT_PRICE_AUTHORITY"
V55_R4_READER_BASIS = "AUDITED_HISTORICAL_CONDITIONAL_WIN_RATE_REPRICED_AT_LIVE_ODDS"
V55_POLICY_MAX_BETS = 3
V55_POLICY_MIN_EV = 0.02
V55_POLICY_MIN_MARGIN_POINTS = 5.0
V55_POLICY_MIN_CONDITIONAL_PROB = 0.60
V55_POLICY_MAX_QUOTE_AGE_MINUTES = 90



def _utcnow():
    return datetime.now(timezone.utc)


def _json_default(obj):
    try:
        import numpy as np
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.bool_): return bool(obj)
    except ImportError:
        pass
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def _verify_audit(audit):
    if not isinstance(audit, dict):
        raise RuntimeError("V55_AUDIT_NOT_DICTIONARY")
    if audit.get("status") != SOURCE_STATUS:
        raise RuntimeError("V55_WEEKLY_NOT_VERIFIED:" + str(audit.get("status")))
    if audit.get("production_v1_probabilities_used") is not False:
        raise RuntimeError("V55_PROBABILITY_PROVENANCE_UNVERIFIED")
    authority = audit.get("v55_bet_authority", 0)
    if authority not in (0, 1):
        raise RuntimeError("V55_AUTHORITY_INVALID_VALUE")
    if authority == 1:
        policy=(audit.get("v55_authority_policy_id"),audit.get("v55_authority_policy_status"),audit.get("v55_authority_probability_basis"))
        allowed={(V55_POLICY_ID,V55_POLICY_STATUS,"NOT_USED__VALIDATED_OUT_OF_SAMPLE_BETTING_RETURNS"),
                 (V55_R4_READER_POLICY,V55_R4_READER_STATUS,V55_R4_READER_BASIS)}
        if (policy not in allowed
                or int(audit.get("v55_authorized_bet_rows") or 0) < 1
                or int(audit.get("v55_authorized_bet_rows") or 0) > V55_POLICY_MAX_BETS):
            raise RuntimeError("V55_UNREVIEWED_BET_AUTHORITY_NONZERO")
    return True


def _ensure_table(client):
    from google.cloud import bigquery
    from google.api_core.exceptions import NotFound
    try:
        existing = client.get_table(TABLE)
        cols = {f.name for f in existing.schema}
        expected = {"snapshot_id", "published_at", "record_kind", "payload_json", "audit_json", "row_count", "payload_sha256", "publication_type"}
        if not expected.issubset(cols):
            raise RuntimeError("V55_BQ_TABLE_SCHEMA_MISMATCH:" + ",".join(sorted(expected-cols)))
        return
    except NotFound:
        pass
    fields = [
        bigquery.SchemaField("snapshot_id", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("published_at", "TIMESTAMP", mode="REQUIRED"),
        bigquery.SchemaField("record_kind", "STRING", mode="REQUIRED"),
        bigquery.SchemaField("payload_json", "STRING"),
        bigquery.SchemaField("audit_json", "STRING"),
        bigquery.SchemaField("row_count", "INT64"),
        bigquery.SchemaField("payload_sha256", "STRING"),
        bigquery.SchemaField("publication_type", "STRING"),
    ]
    client.create_table(bigquery.Table(TABLE, schema=fields), exists_ok=True)


def _verify_authorized_rows(weekly,audit):
    """Verify exact authorized market rows independently of cloud I/O."""
    _verify_audit(audit)
    if "V55_Bet_Authority" in weekly.columns:
        bet_rows = weekly.loc[weekly["V55_Bet_Authority"].eq(1)]
        if len(bet_rows) != int(audit.get("v55_authorized_bet_rows", 0) or 0):
            raise RuntimeError("V55_AUTHORIZED_ROW_COUNT_DISAGREEMENT")
        if bool(len(bet_rows)) != bool(audit.get("v55_bet_authority",0)):
            raise RuntimeError("V55_AUTHORITY_AUDIT_FLAG_DISAGREEMENT")
        if len(bet_rows) > V55_POLICY_MAX_BETS:
            raise RuntimeError("V55_AUTHORIZED_ROW_CAP_EXCEEDED")
        if len(bet_rows) and bet_rows["V55_Bet_Key"].nunique()!=len(bet_rows):
            raise RuntimeError("V55_DUPLICATED_AUTHORIZED_GAME_SIDE")
        for _, bet in bet_rows.iterrows():
            if (str(bet.get("V55_Bet_Decision")) not in ("BET", "STRONG BET")
                    or bet.get("V55_Authority_Policy_Id") != audit.get("v55_authority_policy_id")
                    or bet.get("V55_Authority_State") != audit.get("v55_authority_policy_status")
                    or (bet.get("V55_Edge_Validation_Basis")=="R4_AUDITED_HISTORICAL_EXPECTED_CURRENT_RETURN" and
                        (audit.get("v55_authority_policy_id")!=V55_R4_READER_POLICY or not str(bet.get("V55_Historical_Qualification_ID") or "").strip()))
                    or not str(bet.get("Quote_State") or "").startswith("FRESH_")
                    or _price(bet.get("V55_Policy_EV")) is None
                    or _price(bet.get("V55_Policy_EV")) < V55_POLICY_MIN_EV
                    or (str(bet.get("V55_Selected_Market") or "spreads") != "h2h" and _price(bet.get("Current_Spread")) is None)
                    or not _valid_american(bet.get("Odds_American"))
                    or not str(bet.get("Selected_Team") or "").strip()):
                raise RuntimeError("V55_AUTHORIZED_BET_ROW_INVALID")
            if audit.get('v55_authority_policy_id')==V55_R4_READER_POLICY:
                m=str(bet.get('V55_Selected_Market') or '')
                side=str(bet.get('V55_Research_Selected_Side') or '')
                line=_price(bet.get('Current_Spread'))
                if (m not in ('spreads','h2h','totals') or side not in (('OVER','UNDER') if m=='totals' else ('HOME','AWAY'))
                        or (m=='h2h' and line is not None) or (m!='h2h' and line is None)):
                    raise RuntimeError('V55_R10_MARKET_SIDE_LINE_INVALID')
                if bet.get('V55_Edge_Validation_Basis')=='R4_AUDITED_HISTORICAL_EXPECTED_CURRENT_RETURN':
                    cert=str(bet.get('V55_Historical_Qualification_ID') or '')
                    if len(cert)!=64 or cert!=str(bet.get('V55_Validated_Edge_Certificate_ID') or ''):
                        raise RuntimeError('V55_R10_HISTORICAL_CERTIFICATE_MISMATCH')
                    try:cs=json.loads(bet.get('V55_Unified_Candidates_JSON') or '[]')
                    except (ValueError,TypeError):raise RuntimeError('V55_R10_INVALID_CANDIDATE_PAYLOAD')
                    matching=[c for c in cs if isinstance(c,dict) and c.get('bet_authority')==1
                              and c.get('game_id')==str(bet.get('Game_ID') or bet.get('game_id'))
                              and c.get('market')==m and c.get('side')==side and c.get('certificate_id')==cert
                              and c.get('historical_qualification_id')==cert and len(str(c.get('historical_sample_sha256') or ''))==64
                              and str(c.get('price_book') or '').lower()==str(bet.get('Backend_Quote_Book') or '').lower()
                              and _price(c.get('price_odds'))==_price(bet.get('Odds_American'))
                              and _price(c.get('price_spread'))==line and c.get('quote_utc')==bet.get('Backend_Quote_Timestamp')
                              and c.get('oldest_pair_quote_observed_at_utc')==bet.get('V55_Authority_Quote_Age_Basis_UTC')
                              and _price(c.get('validated_roi'))==_price(bet.get('V55_Policy_EV'))]
                    if len(matching)!=1:raise RuntimeError('V55_R10_EXACT_CANDIDATE_NOT_FOUND')
            confirmed=int(_price(bet.get('Confirm_Count')) or 0)
            # Use the structured support list rather than splitting system IDs
            # on every delimiter. A model-only component is never a vote.
            try:
                support_keys=json.loads(bet.get('V55_Qualified_Evidence_Detail_JSON') or '[]')
            except (ValueError,TypeError):
                support_keys=[]
            if (not isinstance(support_keys,list) or not support_keys
                or any(not isinstance(k,str) or k.partition('|')[0] not in ('SYSTEM_MINER','PATHI','BIG_AL','PREDICTION_TRACKER','MARKET_RICH') or not k.partition('|')[2] for k in support_keys)
                or confirmed!=len(support_keys) or len(set(support_keys))!=confirmed
                or '|'.join(support_keys)!=bet.get('V55_Independent_Support_Keys')):
                raise RuntimeError('V55_MODEL_ONLY_OR_INVALID_SYSTEM_SUPPORT')
            opposed=int(_price(bet.get('Oppose_Count')) or 0)
            if (confirmed < (2 if bet.get('V55_Bet_Decision')=='STRONG BET' else 1)
                    or opposed>0
                    or not str(bet.get('V55_Qualified_Evidence_Detail_JSON') or '').startswith('[')
                    or not str(bet.get('V55_Independent_Support_Keys') or '').strip()):
                raise RuntimeError('V55_BET_WITHOUT_AUDITABLE_INDEPENDENT_CONFIRMATION')
    elif int(audit.get("v55_bet_authority") or 0):
        raise RuntimeError("V55_MISSING_AUTHORIZED_ROW_SCHEMA")
    return True


# R26L4: lossless bounded transport for large board snapshots. Existing small
# DATA/COMPLETE snapshots remain readable; no schema migration is required.
_V55_PART_CHARS = 400_000
_V55_MAX_WIRE_BYTES = 8_000_000


def _v55_wire_bytes(record):
    return len(json.dumps(record, ensure_ascii=True, allow_nan=False).encode('utf-8'))


def _v55_board_data_records(base, payload):
    single = {**base, 'record_kind':'DATA', 'payload_json':payload, 'audit_json':None}
    if len(payload.encode('utf-8')) <= _V55_MAX_WIRE_BYTES and _v55_wire_bytes(single) <= _V55_MAX_WIRE_BYTES:
        return [single]
    parts = [payload[i:i+_V55_PART_CHARS] for i in range(0,len(payload),_V55_PART_CHARS)]
    records = [{**base, 'record_kind':f'DATA_PART:{i:08d}:{len(parts):08d}',
                'payload_json':part, 'audit_json':None} for i,part in enumerate(parts)]
    if any(_v55_wire_bytes(r)>_V55_MAX_WIRE_BYTES for r in records):
        raise RuntimeError('V55_BOARD_PART_WIRE_LIMIT')
    return records


def _v55_reassemble_board_data(rows, identity):
    # identity can be a COMPLETE row or an expected publication namespace.
    if not rows:
        raise RuntimeError('V55_BQ_PUBLICATION_INCOMPLETE_OR_MISSING')
    for r in rows:
        if (str(r.snapshot_id)!=str(identity.snapshot_id) or r.payload_sha256!=identity.payload_sha256
                or r.row_count!=identity.row_count or r.publication_type!=identity.publication_type
                or not isinstance(r.payload_json,str)):
            raise RuntimeError('V55_BQ_SNAPSHOT_IDENTITY_MISMATCH')
    if len(rows)==1 and rows[0].record_kind=='DATA':
        payload=rows[0].payload_json
    else:
        parts={}; total=None
        for r in rows:
            m=re.fullmatch(r'DATA_PART:(\d{8}):(\d{8})',str(r.record_kind))
            if not m:raise RuntimeError('V55_BQ_INVALID_DATA_PART')
            i,n=map(int,m.groups())
            if n<1 or i>=n or i in parts or (total is not None and total!=n):
                raise RuntimeError('V55_BQ_INVALID_DATA_PART')
            total=n;parts[i]=r.payload_json
        if len(parts)!=total:raise RuntimeError('V55_BQ_MISSING_DATA_PART')
        payload=''.join(parts[i] for i in range(total))
    if hashlib.sha256(payload.encode('utf-8')).hexdigest()!=identity.payload_sha256:
        raise RuntimeError('V55_BQ_SNAPSHOT_HASH_MISMATCH')
    return payload


def _r82b_publication_owner(audit):
    """Validate Cloud Run writer identity before a DATA or COMPLETE write.

    Local/offline tests retain their existing path. In production a service
    must never publish, even if revision flags are missing. The existing
    canonical NCAAF live job remains the only Cloud Run publisher.
    """
    service=os.getenv('K_SERVICE','').strip()
    job=os.getenv('CLOUD_RUN_JOB','').strip()
    if service:
        raise RuntimeError('R82B_CLOUD_RUN_SERVICE_BOARD_WRITE_BLOCKED:'+service)
    if not job:
        return None
    if (job!='sharp-train-job' or os.getenv('SPORT','').strip().upper()!='NCAAF'
            or os.getenv('MARKET','').strip().lower()!='ncaaf_v55_live_audit'
            or os.getenv('NCAAF_V55_R74_DISPATCH')=='1'
            or os.getenv('NCAAF_V55_R74_ENABLED')!='1'
            or not isinstance(audit,dict)
            or audit.get('r74_backend_revision')!='R74'
            or audit.get('r74_publication_route')!='CANONICAL_LIVE_JOB'):
        raise RuntimeError('R82B_NONCANONICAL_JOB_BOARD_WRITE_BLOCKED:'+job)
    return {'revision':'R82B','job':job,
            'execution':os.getenv('CLOUD_RUN_EXECUTION',''),
            'marker':os.getenv('NCAAF_V55_R68_AUDIT_RUN_ID',''),
            'market':'ncaaf_v55_live_audit'}


def publish_dataframe(weekly, audit, *, bq_client=None, publication_type="WEEKLY"):
    """Publish a whole V5.5 forecast only after its source assertions pass.

    A DATA row contains the exact V5.5 DataFrame. A COMPLETE record is inserted
    only after DATA succeeded. Readers require both, row count and SHA-256 parity.
    This is a display journal, not a substitute for immutable bet/settlement logs.
    """
    owner=_r82b_publication_owner(audit)
    if owner is not None:
        audit={**audit,'r82b_publication_owner':owner}
    import pandas as pd
    from google.cloud import bigquery
    _verify_audit(audit)
    if not isinstance(weekly, pd.DataFrame):
        raise RuntimeError("V55_FORECAST_NOT_DATAFRAME")
    if len(weekly) > 10000:
        raise RuntimeError("V55_BOARD_UNEXPECTED_ROW_VOLUME")
    _verify_authorized_rows(weekly,audit)
    import os
    if os.getenv('NCAAF_V55_R74_ENABLED')=='1' or audit.get('r74_backend_revision')=='R74':
        if (audit.get('r74_backend_revision')!='R74' or audit.get('r74_publication_route')!='CANONICAL_LIVE_JOB'
                or audit.get('r73_backend_revision')!='R73' or audit.get('r281_direct_decision',{}).get('revision')!='R68'
                or audit.get('r281_direct_decision',{}).get('status')!='PASS_DIRECT_DECISION_TEST'
                or not audit.get('r74_decision_at_utc') or 'r73_expected_recommendations' not in audit):
            raise RuntimeError('R74_LEGACY_OR_INCOMPLETE_PUBLICATION_BLOCKED')
        at=_utcnow()
        decided=_timestamp(audit['r74_decision_at_utc'])
        if pd.isna(decided) or decided.to_pydatetime()>at:raise RuntimeError('R74_INVALID_DECISION_CLOCK')
        rr=r73_recommendation_readback(weekly,{**audit,'publication_status':'PASS','published_at_utc':at.isoformat()},now=at)
        if rr['status']!='PASS':raise RuntimeError('R74_PREPUBLICATION_RECOMMENDATION_MISMATCH:'+str(rr)[:300])
    publication_type = str(publication_type).upper()
    if publication_type not in ("WEEKLY", "MARKET_REFRESH"):
        raise ValueError("V55_INVALID_PUBLICATION_TYPE")
    safe = weekly.copy().replace([float("inf"), -float("inf")], None)
    # to_json converts datetimes/NaN to transport-safe values; do not synthesize
    # missing price fields or normalize data away from the model's own results.
    payload = safe.to_json(orient="records", date_format="iso", date_unit="ms")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    snapshot_id = uuid.uuid4().hex
    now = _utcnow().isoformat()
    audit_json = json.dumps(audit, default=_json_default, sort_keys=True, allow_nan=False)
    if len(audit_json.encode("utf-8")) > 400000:
        raise RuntimeError("V55_AUDIT_PAYLOAD_TOO_LARGE")
    base = {"snapshot_id":snapshot_id, "published_at":now,
            "row_count":int(len(weekly)), "payload_sha256":digest,
            "publication_type":publication_type}
    client = bq_client or bigquery.Client(project="sharplogger")
    _ensure_table(client)
    records = _v55_board_data_records(base,payload)
    try:
        for data in records:
            errors = client.insert_rows_json(TABLE,[data],row_ids=[snapshot_id+":"+data["record_kind"]])
            if errors:raise RuntimeError("V55_BQ_DATA_WRITE_FAILED:"+str(errors)[:600])
    except Exception as exc:
        # No silent fallback to V1, no dashboard cache masquerading as a publish.
        if "bigquery.tables.updateData" in str(exc) or "Access Denied: Table" in str(exc):
            raise RuntimeError(
                "V55_BQ_WRITE_PERMISSION_DENIED: table="+TABLE+
                "; the Cloud Run execution service account needs BigQuery write "
                "access (bigquery.tables.updateData), normally via "
                "roles/bigquery.dataEditor on dataset sharplogger.sharp_data. "
                "Check that the table exists and its schema is correct. "
                "The saved V5.5 forecast can be republished without a CORE refit."
            ) from exc
        raise
    if errors:
        raise RuntimeError("V55_BQ_DATA_WRITE_FAILED:" + str(errors)[:600])
    # Verify actual persisted bytes, not only their stored hash metadata.
    from types import SimpleNamespace
    q = f"SELECT snapshot_id,record_kind,payload_json,payload_sha256,row_count,publication_type FROM `{TABLE}` WHERE snapshot_id=@sid AND (record_kind='DATA' OR STARTS_WITH(record_kind,'DATA_PART:'))"
    cfg=bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("sid","STRING",snapshot_id)])
    for attempt in range(4):
        matches=list(client.query(q,job_config=cfg).result())
        try:
            restored=_v55_reassemble_board_data(matches,SimpleNamespace(**base))
            if restored!=payload:raise RuntimeError('V55_BQ_DATA_READBACK_MISMATCH')
            break
        except RuntimeError:
            if attempt==3:raise
            import time
            time.sleep(1.0)
    logging.info('[NCAAF-V55-R26L4-BOARD-TRANSPORT] payload_bytes=%d parts=%d max_record_wire_bytes=%d',len(payload.encode('utf-8')),len(records),max(map(_v55_wire_bytes,records)))
    commit = {**base, "record_kind":"COMPLETE", "payload_json":None,"audit_json":audit_json}
    try:
        errors=client.insert_rows_json(TABLE,[commit],row_ids=[snapshot_id+":COMPLETE"])
    except Exception as exc:
        if "bigquery.tables.updateData" in str(exc) or "Access Denied: Table" in str(exc):
            raise RuntimeError(
                "V55_BQ_COMMIT_WRITE_PERMISSION_DENIED: table="+TABLE+
                "; service account needs bigquery.tables.updateData on dataset sharplogger.sharp_data. "
                "Only COMPLETE snapshots are displayed; the partial DATA row cannot appear."
            ) from exc
        raise
    if errors:
        raise RuntimeError("V55_BQ_COMMIT_FAILED:" + str(errors)[:600])
    result={"status":"PASS","snapshot_id":snapshot_id,"rows":int(len(weekly)),
            "priced_games":int(audit.get("priced_games",0) or 0),"type":publication_type,
            "published_at":now,"v55_bet_authority":int(audit.get("v55_bet_authority",0) or 0),
            "authorized_bets":int(audit.get("v55_authorized_bet_rows",0) or 0)}
    if audit.get("r74_backend_revision")=="R74":
        result.update(r74_backend_revision="R74",r74_decision_at_utc=audit["r74_decision_at_utc"])
        if audit.get("r75_backend_revision")=="R75":result["r75_backend_revision"]="R75"
        if audit.get("r76_backend_revision")=="R76":result["r76_backend_revision"]="R76"
        if audit.get("r80_backend_revision")=="R80":result["r80_backend_revision"]="R80"
        if audit.get("r80b_backend_revision")=="R80B":result["r80b_backend_revision"]="R80B"
    if owner is not None:result['r82b_publication_owner']=owner
    logging.info("[NCAAF-V55-BOARD-PUBLISH] %s",json.dumps(result,sort_keys=True))
    return result


# Retired weekly/market-refresh paths removed. The current backend alone publishes.

def read_published_latest(*, bq_client=None, max_market_age_minutes=180,refresh_quotes=True):
    """Read newest COMPLETE V5.5 publication from BigQuery; never infer bets."""
    from google.cloud import bigquery
    import pandas as pd
    client=bq_client or bigquery.Client(project="sharplogger")
    # Once a complete R74 snapshot exists, a legacy writer (even an older
    # deployed image) cannot make its later write the displayed snapshot.
    # Order canonical decisions by evaluation time, not by completion order.
    # Stale canonical snapshots still go through the existing freshness mask.
    # Explicit rollback is available only via a dashboard environment switch.
    import os
    canonical_order=("""
        CASE WHEN JSON_VALUE(audit_json,'$.r74_backend_revision')='R74'
          AND JSON_VALUE(audit_json,'$.r74_publication_route')='CANONICAL_LIVE_JOB'
          AND SAFE_CAST(JSON_VALUE(audit_json,'$.r74_decision_at_utc') AS TIMESTAMP) IS NOT NULL
          THEN 1 ELSE 0 END DESC,
        CASE WHEN JSON_VALUE(audit_json,'$.r74_backend_revision')='R74'
          AND JSON_VALUE(audit_json,'$.r74_publication_route')='CANONICAL_LIVE_JOB'
          THEN SAFE_CAST(JSON_VALUE(audit_json,'$.r74_decision_at_utc') AS TIMESTAMP) ELSE published_at END DESC,
        """ if os.getenv('NCAAF_V55_R74_ALLOW_LEGACY_BOARD')!='1' else '')
    q=f"""SELECT snapshot_id,published_at,record_kind,payload_json,audit_json,
              row_count,payload_sha256,publication_type
        FROM `{TABLE}`
        WHERE snapshot_id=(SELECT snapshot_id FROM `{TABLE}`
                           WHERE record_kind='COMPLETE'
                           ORDER BY {canonical_order} published_at DESC,snapshot_id DESC LIMIT 1)"""
    rows=list(client.query(q).result())
    commits=[r for r in rows if r.record_kind=='COMPLETE']
    if len(commits)!=1:raise RuntimeError('V55_BQ_PUBLICATION_INCOMPLETE_OR_MISSING')
    commit=commits[0]
    payload=_v55_reassemble_board_data([r for r in rows if r.record_kind!='COMPLETE'],commit)
    audit=json.loads(commit.audit_json)
    _verify_audit(audit)
    vals=json.loads(payload)
    if not isinstance(vals,list) or len(vals)!=int(commit.row_count):
        raise RuntimeError("V55_BQ_ROW_COUNT_MISMATCH")
    frame=pd.DataFrame(vals)
    _verify_authorized_rows(frame,audit)
    published=pd.to_datetime(commit.published_at,utc=True,errors="coerce")
    if pd.isna(published):
        raise RuntimeError("V55_BQ_PUBLISHED_AT_INVALID")
    age=(_utcnow()-published.to_pydatetime()).total_seconds()/60.0
    stale=age>max_market_age_minutes or age< -5
    if stale:
        # Model-only slate may remain visible; current price/EV/action must not.
        price_fields={"Current_Spread","Odds_American","CORE_Cover_Probability","CORE_Edge","CORE_EV","CORE_Project_Cover_Points","V55_Bet_Decision","Market_Rich_Sharp_Move","Market_Rich_Limit","Quote_State",
             "Selected_Team","Backend_Home_Spread","Backend_Away_Spread",
             "Backend_Home_Odds_American","Backend_Away_Odds_American",
             "Backend_Quote_Book","Backend_Quote_Timestamp",
             "V55_Raw_Cover_Prob","V55_Raw_EV","V55_Raw_Edge",
             "V55_Research_Selected_Team","V55_Research_Lean_Team",
             "V55_Research_Decision","V55_Probability_State",
            "V55_Authority_State","V55_Bet_Key","V55_Policy_EV",
            "V55_Policy_Win_Prob","V55_Policy_Push_Prob",
            "V55_Policy_Lose_Prob","V55_Policy_Edge","V55_Policy_Stake_Units",
            "V55_Authority_Policy_Id",
             "V55_Research_Selected_Side","V55_Home_Raw_Prob",
             "V55_Away_Raw_Prob","V55_Home_Raw_EV","V55_Away_Raw_EV",
             "V55_Trigger_Context","V55_Trigger_Context_Authority",
             "V55_Qualified_Evidence_Detail_JSON",
             "V55_Active_System_Names","V55_Independent_Support_Keys",
             "V55_Independent_Conflict_Keys",
             "Backend_Model_Lean_Side","Backend_Model_Lean_Points",
             "Backend_Projected_Home_Cover_Points","Backend_Projected_Away_Cover_Points",
             "CORE_EV","CORE_Edge","CORE_Cover_Probability","Book"}
        for col in price_fields.intersection(frame.columns):
            frame[col]=None
        frame["Quote_State"]="STALE_BACKEND_SNAPSHOT"
        # Never label a prior publication's time-dependent raw overlays as live.
        for raw_col in V55_RAW_OVERLAY_COLUMNS:
            if raw_col in frame.columns:
                frame[raw_col]=None
        frame["V55_Raw_Overlay_State"]="STALE_BACKEND_SNAPSHOT"
        frame["V55_Probability_State"]="STALE_BACKEND_SNAPSHOT"
        frame["V55_Research_Decision"]="NO_CURRENT_QUOTE__STALE"
        frame["V55_Bet_Decision"]="NO CURRENT QUOTE — STALE"
        frame["V55_Bet_Authority"]=0
        # Nested quote-bearing JSON was not included in the old stale mask.
        for col in ('V55_Unified_Candidates_JSON','V55_R21_Historical_Candidates_JSON',
                    'V55_Current_Pick_Historical_Grades_JSON','V55_ML_Full_History_Shadow_JSON','V55_R22_Forecasts_JSON','V55_R26L_Opinions_JSON','V55_R52_Scenarios_JSON'):
            if col in frame.columns:frame[col]='[]'
        # Expired publications cannot retain seemingly active qualified votes.
        for col in ("Confirm_Count","Oppose_Count"):
            if col in frame.columns: frame[col]=0
        for col in ("Confirm_Families","Oppose_Families"):
            if col in frame.columns: frame[col]=None
        for col in VALID_BRAIN_FAMILIES:
            if col in frame.columns: frame[col]="STALE_BACKEND_SNAPSHOT"
    # Expire an authorized quote independently of the board publication age.
    if not stale and "V55_Bet_Authority" in frame.columns:
        from ncaaf_v55_backend import V55_EXECUTION_QUOTE_MAX_AGE
        missing=pd.Series(index=frame.index,dtype="object")
        quoted=pd.to_datetime(frame.get("Backend_Quote_Timestamp",missing),utc=True,errors="coerce")
        oldest=pd.to_datetime(frame.get("V55_Authority_Quote_Age_Basis_UTC",missing),
                              utc=True,errors="coerce").fillna(quoted)
        kicks=pd.to_datetime(frame.get("Game_Start_UTC",
                    pd.Series(index=frame.index,dtype="object")),utc=True,errors="coerce")
        current=pd.Timestamp(_utcnow())
        expired=frame["V55_Bet_Authority"].eq(1) & (
            quoted.isna() | kicks.isna() | (quoted>current) |
            (oldest>quoted) | (current-oldest>V55_EXECUTION_QUOTE_MAX_AGE) |
            (kicks<=current))
        if expired.any():
            frame.loc[expired,"V55_Bet_Authority"]=0
            frame.loc[expired,"V55_Bet_Decision"]="BET_EXPIRED_RECHECK_QUOTE"
            frame.loc[expired,"V55_Authority_State"]="EXPIRED_MARKET_AUTHORITY"
            frame.loc[expired,"V55_Policy_Stake_Units"]=None
            for col in ('V55_Qualified_Evidence_Detail_JSON','V55_Active_System_Names',
                        'V55_Independent_Support_Keys','V55_Independent_Conflict_Keys',
                        'Confirm_Families','Oppose_Families'):
                if col in frame.columns:frame.loc[expired,col]=None
            for col in VALID_BRAIN_FAMILIES:
                if col in frame.columns:frame.loc[expired,col]='QUOTE_EXPIRED_REEVALUATE'
    # Prospective V7 labels have an independent 15-minute quote TTL. Even if
    # V55 authority and the board snapshot remain fresh, shadow BETs may not.
    if 'V7_Shadow_Decision' in frame.columns:
        v7_q=pd.to_datetime(frame.get('Backend_Quote_Timestamp',
                pd.Series(index=frame.index,dtype='object')),utc=True,errors='coerce')
        v7_k=pd.to_datetime(frame.get('Game_Start_UTC',
                pd.Series(index=frame.index,dtype='object')),utc=True,errors='coerce')
        v7_t=pd.Timestamp(_utcnow())
        v7_expired=(frame['V7_Shadow_Decision'].isin(('BET','STRONG BET')) &
            (v7_q.isna() | v7_k.isna() | (v7_q>v7_t) |
             (v7_t-v7_q>pd.Timedelta(minutes=15)) | (v7_k<=v7_t) | stale))
        if v7_expired.any():
            frame.loc[v7_expired,'V7_Shadow_Decision']='EXPIRED_SHADOW_PRICE'
            frame.loc[v7_expired,'V7_Shadow_Reason']='EXPIRED_QUOTE_REEVALUATE_IN_BACKEND'
            frame.loc[v7_expired,'V7_Shadow_Strength']=None
            frame.loc[v7_expired,'V7_Shadow_Evidence_JSON']='[]'
    active_count=int(frame["V55_Bet_Authority"].eq(1).sum()) if "V55_Bet_Authority" in frame else 0
    strong_count=int((frame.get("V55_Bet_Decision",pd.Series(dtype="object"))=="STRONG BET").sum()) if active_count else 0
    meta={**audit,"publication_status":"STALE_MARKET" if stale else "PASS",
          "publication_type":str(commit.publication_type),
          "published_at_utc":published.isoformat(),"published_age_minutes":round(age,1),
          "published_rows":len(frame),"snapshot_id":str(commit.snapshot_id),
          "v55_bet_authority":1 if active_count else 0,
          "v55_authorized_bet_rows":active_count,
          "v55_strong_bet_rows":strong_count}
    if refresh_quotes and meta.get("r75_backend_revision")=="R75":
        from ncaaf_v55_r75 import read_confirmations
        meta["r75_quote_confirmations"]=read_confirmations(frame,meta,client,_utcnow())
    return frame,meta


# ----- Backend scanner quote adapter (single-module V5.5 deployment) -----


import math
import re
import unicodedata

MARKET_TABLE = "sharplogger.sharp_data.sharp_moves_master"
QUOTE_MAX_AGE_MINUTES = 180
KICKOFF_TOLERANCE_MINUTES = 60


# Explicit equivalents and generic mascot stripping are intentionally separate.
# No fuzzy matching: a verified matchup needs BOTH teams, home/away orientation,
# an unambiguous sportsbook identity and compatible kickoff time.
SCHOOL_EQUIVALENTS = {
    "sam houston state": "sam houston",
    "app state": "appalachian state",
    "appalachian st": "appalachian state",
    "uconn": "connecticut",
    "umass": "massachusetts",
    "massachusetts amherst": "massachusetts",
    "nc state": "north carolina state",
    "n c state": "north carolina state",
    "north carolina st": "north carolina state",
    "ole miss": "mississippi",
    "southern miss": "southern mississippi",
    "usm": "southern mississippi",
    "miami oh": "miami ohio",
    "miami of ohio": "miami ohio",
    "miami florida": "miami",
    "miami fl": "miami",
    "usc": "southern california",
    "south carolina": "south carolina",
    "smu": "southern methodist",
    "tcu": "texas christian",
    "ucf": "central florida",
    "fau": "florida atlantic",
    "fiu": "florida international",
    "utsa": "texas san antonio",
    "utep": "texas el paso",
    "unlv": "nevada las vegas",
    "byu": "brigham young",
    "lsu": "louisiana state",
    "ul monroe": "louisiana monroe",
    "ulm": "louisiana monroe",
    "louisiana lafayette": "louisiana",
    "ul lafayette": "louisiana",
    "ul louisiana": "louisiana",
    "middle tennessee state": "middle tennessee",
    "mtsu": "middle tennessee",
    "western kentucky": "western kentucky",
    "wku": "western kentucky",
    "boise st": "boise state",
    "san jose st": "san jose state",
    "fresno st": "fresno state",
    "florida st": "florida state",
    "penn st": "penn state",
    "iowa st": "iowa state",
    "kansas st": "kansas state",
    "michigan st": "michigan state",
    "mississippi st": "mississippi state",
    "ohio st": "ohio state",
    "oklahoma st": "oklahoma state",
    "oregon st": "oregon state",
    "washington st": "washington state",
    "utah st": "utah state",
    "texas st": "texas state",
    "texas am": "texas a and m",
    "texas a m": "texas a and m",
    "texas a and m": "texas a and m",
    "hawaii": "hawaii",
    "hawai i": "hawaii",
    "army west point": "army",
    "navy midshipmen": "navy",
    "ohio university": "ohio",
    "ohio u": "ohio",
    "texas a m": "texas a and m",
    "texas a and m": "texas a and m",
    "texas a and m university": "texas a and m",
    "texas a m university": "texas a and m",
    "cal": "california",
    "cal berkeley": "california",
    "pitt": "pittsburgh",
    "pittsburgh university": "pittsburgh",
    "western michigan university": "western michigan",
    "ucla": "ucla",
    "university of connecticut": "connecticut",
    "army west point black knights": "army",
}

# Mascots are suffixes, never entire-school substrings. Longer first protects
# "golden eagles" from the shorter "eagles" suffix, etc.
NCAAF_MASCOTS = tuple(sorted({m.strip() for m in """
    jaguars, bearkats,
    black knights, blue devils, golden hurricane, fighting irish, fighting illini,
    fighting hawks, rainbow warriors, golden eagles, golden flashes, golden gophers,
    green wave, red wolves, red raiders, redhawks, mean green, blue raiders,
    blue hens, blue jays, scarlet knights, crimson tide, fighting camels,
    raging cajuns, ragin cajuns, horned frogs, fighting hawks, fighting scots,
    mountaineers, minutemen, monarchs, bulldogs, wildcats, tigers, lions, cougars,
    spartans, buckeyes, wolverines, broncos, mustangs, knights, owls, pirates,
    flames, dukes, huskies, cavaliers, cardinals, eagles, falcons, bears,
    bruins, boilermakers, panthers, terrapins, hoosiers, badgers, gators,
    seminoles, volunteers, hurricanes, cowboys, cowgirls, roadrunners, aggies,
    hornets, bobcats, beavers, buffaloes, bulls, lobos, warriors, ramblers,
    rams, tar heels, hilltoppers, razorbacks, rebels, commodores, trojans,
    gamecocks, yellow jackets, demons, demon deacons, jayhawks, longhorns,
    redbirds, bulldogs, redhawks, thundering herd, sun devils, greenies,
    vandals, chanticleers, rockets, zips, retrievers, warhawks, shockers,
    orange, wolfpack, wolf pack, wolfpack, bluejays, midshipmen, nittany lions,
    49ers, miners, golden bears, fighting saints, green knights, golden knights,
    fighting broncos, aztecs, rainbow warriors, golden panthers,
    cardinal, hawkeyes, ducks, utes, cyclones, sooners, cornhuskers,
    hokies, bearcats, gophers, jackrabbits, bison, spiders, blazers,
    huskers, chippewas, broncs, bobcats, owls, red hawks, blue raiders,
    lumberjacks, terriers, penguins, penguins, purple aces, leathernecks,
    skyhawks, sycamores, salukis, mocs, governors, colonels, racers,
    paladins, buccaneers, seahawks, grizzlies, grizz, red foxes,
    nittany lions, minutewomen, privateers, ragin cajuns, rainbow wahine,
    bulls, blue hose, horned frogs, crusaders, bantams, pioneers,
    vandals, grizzlies, demon deacons, blazers, lancers, terrapins,
    greyhounds, matadors, seawolves, red storm, big green, samurai,
""".split(",") if m.strip()}, key=len, reverse=True))


def _basic_team(value):
    if value is None:
        return ""
    val = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    val = val.lower().replace("&", " and ")
    val = re.sub(r"[^a-z0-9]+", " ", val)
    return " ".join(val.split())


def _norm_team(value):
    school = _basic_team(value)
    if not school or school in ("none", "nan", "null"):
        return ""
    school = SCHOOL_EQUIVALENTS.get(school, school)
    for mascot in NCAAF_MASCOTS:
        suffix = " " + mascot.strip()
        if school.endswith(suffix):
            school = school[:-len(suffix)].strip()
            break
    return SCHOOL_EQUIVALENTS.get(school, school)


def _cfbd_midnight_placeholder(kickoff):
    """Detect the CFBD unknown-time midnight ET sentinel, not arbitrary mismatches."""
    import pandas as pd
    k=pd.to_datetime(kickoff, utc=True, errors='coerce')
    return bool(pd.notna(k) and k.tz_convert('America/New_York').hour == 0
                and k.tz_convert('America/New_York').minute == 0)


def _verified_market_placeholder_repair(candidates, forecast_kick, home, away):
    """Use sportsbook kickoff only for an unequivocal, future, two-sided matchup.

    The CFBD midnight placeholder must never be used to price an unrelated
    same-date game. Require the exact oriented teams and a unique market kickoff.
    """
    import pandas as pd
    if not _cfbd_midnight_placeholder(forecast_kick) or candidates.empty:
        return None
    near=candidates.loc[(candidates['_kick']-forecast_kick).abs().le(pd.Timedelta(hours=26))
                       &candidates['_home'].eq(home)&candidates['_away'].eq(away)]
    market_kicks=near['_kick'].dropna().drop_duplicates()
    if len(market_kicks) != 1:
        return None
    market_kick=market_kicks.iloc[0]
    same_event=near.loc[near['_kick'].eq(market_kick)]
    if _paired_spread(same_event,home,away) is None:
        return None
    return market_kick


def _matchup_teams(row):
    """Return (home, away), orientation_known. Prefer CFBD Home/Away fields."""
    home = _norm_team(row.get("Home") or row.get("Home_Team") or row.get("Home_Team_Norm"))
    away = _norm_team(row.get("Away") or row.get("Away_Team") or row.get("Away_Team_Norm"))
    if home and away and home != away:
        return (home, away), True
    value = str(row.get("Matchup") or "").strip()
    m = re.match(r"^(.+?)\s+(?:@|at)\s+(.+)$", value, flags=re.I)
    if m:
        return (_norm_team(m.group(2)), _norm_team(m.group(1))), True
    m = re.match(r"^(.+?)\s+vs\.?\s+(.+)$", value, flags=re.I)
    if m:
        return (_norm_team(m.group(1)), _norm_team(m.group(2))), False
    return ("", ""), False


def _timestamp(value):
    import pandas as pd
    return pd.to_datetime(value, errors="coerce", utc=True)


def _price(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _valid_american(value):
    price = _price(value)
    return price is not None and (price <= -100 or price >= 100) and abs(price) <= 100000


def read_scanner_quotes(bq_client, *, minutes=QUOTE_MAX_AGE_MINUTES, horizon_days=14):
    """Read the existing BigQuery sportsbook feed, never an independent API."""
    from google.cloud import bigquery
    if not 5 <= minutes <= 1440:
        raise ValueError("quote window must be 5..1440 minutes")
    query = f"""
    SELECT Game_Start,Home_Team_Norm,Away_Team_Norm,Outcome,Outcome_Norm,
           Value,Odds_Price,Bookmaker,Book,Snapshot_Timestamp,Game_Key
    FROM `{MARKET_TABLE}`
    WHERE UPPER(TRIM(CAST(Sport AS STRING)))='NCAAF'
      AND LOWER(TRIM(CAST(Market AS STRING)))='spreads'
      AND Game_Start > CURRENT_TIMESTAMP()
      AND Game_Start <= TIMESTAMP_ADD(CURRENT_TIMESTAMP(), INTERVAL @horizon DAY)
      AND Snapshot_Timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @minutes MINUTE)
      AND Snapshot_Timestamp <= CURRENT_TIMESTAMP()
      AND Snapshot_Timestamp < Game_Start
      AND SAFE_CAST(Value AS FLOAT64) IS NOT NULL
      AND SAFE_CAST(Odds_Price AS FLOAT64) IS NOT NULL
    """
    # Lightweight optional as-of trigger context. These are NOT qualified OOS
    # confirmations and are never used as training inputs or probability shifts.
    optional=("BigAl_Side_Support_Count","BigAl_Side_Conflict_Count",
              "Pathi_System_Count","Pathi_Active_Text","NCAAF_Stat_Active",
              "System_Side_Consensus_Count","System_Side_Conflict_Count")
    try:
        present={f.name for f in bq_client.get_table(MARKET_TABLE).schema}
        extra=[c for c in optional if c in present]
    except Exception:
        extra=[]
    if extra:
        query=query.replace("SELECT Game_Start,", "SELECT "+",".join(extra)+",Game_Start,",1)
    cfg = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ScalarQueryParameter("minutes", "INT64", minutes),
        bigquery.ScalarQueryParameter("horizon", "INT64", horizon_days),
    ])
    return bq_client.query(query, job_config=cfg).to_dataframe(create_bqstorage_client=False)


def _paired_spread(book_quotes, home, away):
    """Best fresh *paired* market per bookmaker and kickoff, not mixed books.

    Treat unmatched/mismatched 2-sided markets as not executable. Ensure the
    home and away spread signs are consistent and timestamps are near each other.
    """
    import pandas as pd
    choices=[]
    for (book,kick), grp in book_quotes.groupby(["_book", "_kick"], dropna=True):
        homes = grp.loc[grp["_selected"].eq(home)].sort_values("_snap",ascending=False)
        aways = grp.loc[grp["_selected"].eq(away)].sort_values("_snap",ascending=False)
        if homes.empty or aways.empty:
            continue
        # Select the freshest consistent pair, not a mixture of different
        # alternate lines or timestamps from a different round of quoting.
        for _, h in homes.head(4).iterrows():
            valid_away = aways[(aways["_line"].add(float(h["_line"]))).abs().le(0.01)]
            valid_away = valid_away[(valid_away["_snap"]-h["_snap"]).abs().le(pd.Timedelta(minutes=15))]
            if valid_away.empty:
                continue
            a=valid_away.iloc[0]
            newest=max(h["_snap"],a["_snap"])
            choices.append((newest,str(book),h,a))
            break
    if not choices:
        return None
    if book_quotes["_kick"].nunique()>1:
        best=max(p[0] for p in choices)
        if len({p[2]["_kick"] for p in choices if p[0]==best})>1:
            return None
    choices.sort(key=lambda p:(p[0],p[1]),reverse=True)
    return choices[0][2], choices[0][3]


def attach_verified_backend_quotes(forecasts, quotes, *, now=None,
                                   max_age_minutes=QUOTE_MAX_AGE_MINUTES,
                                   match_game_date=False):
    """Attach backend market evidence without inventing a V5.5 betting pick.

    Missing Selected_Team is normal for the independent CORE-only forecast. A
    two-sided sportsbook matchup can be identified and priced independently.
    This stage does not authorize bets or synthesize probability/EV estimates.
    """
    import pandas as pd
    if not isinstance(forecasts, pd.DataFrame):
        raise TypeError("forecasts must be a DataFrame")
    out = forecasts.copy()
    report = {
        "backend_price_source": MARKET_TABLE,
        "backend_quotes_read": len(quotes) if isinstance(quotes,pd.DataFrame) else 0,
        "core_forecast_rows":len(out), "upcoming_forecast_rows":0,
        "matched_quote_rows":0, "priced_games":0, "paired_two_sided_games":0,
        "unmatched_forecast_rows":0,"ambiguous_quote_rows":0,
        "unresolved_forecast_identity":0,"no_matching_game":0,
        "no_selected_side_quote":0,"no_two_sided_spread":0,
        "stale_or_invalid_quote_rows":0,"unmatched_examples":[],
        "identity_examples":[], "status":"NO_UPCOMING_FORECASTS",
        "unique_available_market_games":0,"no_market_participant_pairs":0,
        "partial_team_identity_matches":0,"no_valid_kickoff_match":0,
    }
    if out.empty:
        return out,report
    # Any previous model price or unverified EV must not survive a backend
    # refresh. Keep model-only home-margin and standard deviation unchanged.
    for col in (
        "Current_Spread","Odds_American","CORE_Cover_Probability","CORE_Edge",
        "CORE_EV","CORE_Project_Cover_Points","Backend_Quote_Book",
        "Backend_Quote_Timestamp","Backend_Quote_Game_Key",
        "Backend_Home_Spread","Backend_Away_Spread","Backend_Home_Odds_American",
        "Backend_Away_Odds_American","Backend_Home_Book","Backend_Away_Book",
        "Backend_Home_Quote_UTC","Backend_Away_Quote_UTC",
        "Backend_Projected_Home_Cover_Points","Backend_Projected_Away_Cover_Points",
        "Backend_Model_Lean_Side","Backend_Model_Lean_Points",
        "V55_Trigger_Context","V55_Trigger_Context_Authority",
    ):
        out[col]=None
    out['V55_Original_CFBD_Kickoff_UTC']=None
    out['V55_Kickoff_Verification']='UNCHANGED_CFBD_KICKOFF'
    out["Quote_State"]="NO_VERIFIED_BACKEND_QUOTE"
    out["V55_Bet_Decision"]="RESEARCH_ONLY_NO_AUTHORITY"
    out["V55_Bet_Authority"]=0
    now=_timestamp(now if now is not None else datetime.now(timezone.utc))
    if pd.isna(now):
        raise ValueError("invalid now")
    if "Game_Start_UTC" not in out.columns:
        report["status"]="V55_MISSING_KICKOFF_FIELD"
        return out,report
    kickoff=pd.to_datetime(out["Game_Start_UTC"],errors="coerce",utc=True)
    # A default CFBD midnight kickoff is not necessarily a real kickoff.
    # Keep its forecast eligible briefly after midnight; ONLY a future paired
    # sportsbook market can replace the placeholder with the actual event time.
    placeholders=kickoff.map(_cfbd_midnight_placeholder)
    upcoming=((kickoff.gt(now) & kickoff.le(now+pd.Timedelta(days=14))) |
              (placeholders & kickoff.ge(now-pd.Timedelta(hours=26))
               &kickoff.le(now+pd.Timedelta(days=14))))
    report['cfbd_midnight_placeholder_games']=int((upcoming & placeholders).sum())
    report['verified_market_kickoff_repairs']=0
    if match_game_date:
        report['fixture_match_policy']='EXACT_HOME_AWAY_AND_EASTERN_GAME_DATE'
        report['same_date_kickoff_versions_resolved']=0
    report['alias_normalization_version']='V55_EXPLICIT_SCHOOL_MASCOT_20261022'
    report["upcoming_forecast_rows"]=int(upcoming.sum())
    if not upcoming.any():
        return out,report
    required={"Game_Start","Home_Team_Norm","Away_Team_Norm","Outcome",
              "Value","Odds_Price","Snapshot_Timestamp"}
    if not isinstance(quotes,pd.DataFrame) or not required.issubset(quotes.columns):
        report["status"]="BACKEND_QUOTE_SCHEMA_MISSING"
        report["missing_backend_fields"]=sorted(required-set(getattr(quotes,"columns",[])))
        report["unmatched_forecast_rows"]=report["upcoming_forecast_rows"]
        return out,report
    q=quotes.copy()
    q["_kick"]=pd.to_datetime(q["Game_Start"],errors="coerce",utc=True)
    q["_snap"]=pd.to_datetime(q["Snapshot_Timestamp"],errors="coerce",utc=True)
    q["_home"]=q["Home_Team_Norm"].map(_norm_team)
    q["_away"]=q["Away_Team_Norm"].map(_norm_team)
    q["_selected"]=q["Outcome"].map(_norm_team)
    if "Outcome_Norm" in q.columns:
        missing=q["_selected"].eq("")
        q.loc[missing,"_selected"]=q.loc[missing,"Outcome_Norm"].map(_norm_team)
    q["_line"]=pd.to_numeric(q["Value"],errors="coerce")
    q["_american"]=pd.to_numeric(q["Odds_Price"],errors="coerce")
    b1=q["Bookmaker"] if "Bookmaker" in q.columns else pd.Series("",index=q.index)
    b2=q["Book"] if "Book" in q.columns else pd.Series("",index=q.index)
    q["_book"]=b1.fillna("").astype(str).str.lower().str.strip()
    q.loc[q["_book"].isin(["", "nan","none"]),"_book"]=b2.fillna("").astype(str).str.lower().str.strip()
    valid=(q["_kick"].gt(now)&q["_kick"].le(now+pd.Timedelta(days=14))&
           q["_snap"].le(now)&q["_snap"].lt(q["_kick"])&
           q["_snap"].ge(now-pd.Timedelta(minutes=max_age_minutes))&
           q["_home"].ne("")&q["_away"].ne("")&q["_home"].ne(q["_away"])&
           (q["_selected"].eq(q["_home"])|q["_selected"].eq(q["_away"]))&
           q["_line"].between(-100,100)&
           q["_american"].map(_valid_american)&q["_book"].ne(""))
    report["stale_or_invalid_quote_rows"]=int((~valid).sum())
    q=q.loc[valid].copy()
    if q.empty:
        report["status"]="NO_VALID_FRESH_BACKEND_QUOTES"
        report["unmatched_forecast_rows"]=report["upcoming_forecast_rows"]
        return out,report
    q=(q.sort_values("_snap",ascending=False)
       .drop_duplicates(["_home","_away","_kick","_book","_selected","_line"],keep="first"))
    q["_team_pair"]=q.apply(lambda r:tuple(sorted((r["_home"],r["_away"]))),axis=1)
    report['unique_available_market_games']=len(q[['_home','_away','_kick']].drop_duplicates())
    counted=set()
    def note(idx,reason):
        if len(report["unmatched_examples"])<10:
            report["unmatched_examples"].append({
                "matchup":str(out.at[idx,"Matchup"])[:100] if "Matchup" in out.columns else "",
                "selected":str(out.at[idx,"Selected_Team"])[:60] if "Selected_Team" in out.columns else "",
                "kickoff_utc":str(kickoff.loc[idx]),"reason":reason,
            })
    for idx in out.index[upcoming]:
        row=out.loc[idx]
        (home,away), oriented=_matchup_teams(row)
        selected=_norm_team(row.get("Selected_Team"))
        if not home or not away or home==away:
            report["unresolved_forecast_identity"]+=1
            out.at[idx,"Quote_State"]="UNRESOLVED_V55_GAME_IDENTITY"
            note(idx,"UNRESOLVED_GAME_IDENTITY")
            continue
        cand=q.loc[q["_team_pair"].map(lambda p:p==tuple(sorted((home,away))))]
        if cand.empty:
            report["no_matching_game"]+=1
            report['no_market_participant_pairs']+=1
            near_home=(q['_home'].eq(home) | q['_away'].eq(home)).any()
            near_away=(q['_home'].eq(away) | q['_away'].eq(away)).any()
            if near_home or near_away:
                report['partial_team_identity_matches']+=1
                out.at[idx,'Quote_State']='NO_EXACT_TWO_TEAM_MARKET_PAIR__CHECK_ALIAS_OR_FIXTURE'
                note(idx,'PARTIAL_NAME_MATCH__VERIFY_ALIAS_OR_MARKET_FIXTURE')
            else:
                out.at[idx,'Quote_State']='NO_CURRENT_MARKET_FOR_THIS_TEAM_PAIR'
                note(idx,'NO_MARKET_TEAM_PAIR_IN_CURRENT_SPORTSBOOK_FEED')
            continue
        if match_game_date:
            game_date=kickoff.loc[idx].tz_convert('America/New_York').date()
            same_date=cand.loc[cand['_kick'].dt.tz_convert('America/New_York').dt.date.eq(game_date)
                               &cand['_home'].eq(home)&cand['_away'].eq(away)]
            pair=_paired_spread(same_date,home,away) if oriented else None
            if pair is None:
                report['no_valid_kickoff_match']+=1
                report['no_matching_game']+=1
                out.at[idx,'Quote_State']='NO_VERIFIED_TWO_SIDED_SAME_DATE_SPREAD'
                note(idx,'NO_VERIFIED_SAME_DATE_PAIRED_MARKET')
                continue
            chosen_kick=pair[0]['_kick']
            cand=same_date.loc[same_date['_kick'].eq(chosen_kick)]
            if same_date['_kick'].nunique()>1:
                report['same_date_kickoff_versions_resolved']+=1
            if kickoff.loc[idx]!=chosen_kick:
                out.at[idx,'V55_Original_CFBD_Kickoff_UTC']=kickoff.loc[idx].isoformat()
                out.at[idx,'Game_Start_UTC']=chosen_kick.isoformat()
                out.at[idx,'V55_Kickoff_Verification']='VERIFIED_TWO_SIDED_SPORTSBOOK_SAME_GAME_DATE'
                report['verified_market_kickoff_repairs']+=1
        exact=cand if match_game_date else cand.loc[
            (cand["_kick"]-kickoff.loc[idx]).abs().le(pd.Timedelta(minutes=KICKOFF_TOLERANCE_MINUTES))]
        kickoff_repaired=False
        if exact.empty and oriented:
            repaired=_verified_market_placeholder_repair(cand,kickoff.loc[idx],home,away)
            if repaired is not None and pd.notna(repaired) and repaired>now:
                exact=cand.loc[cand['_kick'].eq(repaired)]
                kickoff_repaired=True
        cand=exact
        if cand.empty:
            report["no_matching_game"]+=1
            report['no_valid_kickoff_match']+=1
            out.at[idx,'Quote_State']='NO_VERIFIED_KICKOFF_MATCH__CFBD_TIME_OR_DIFFERENT_MARKET_EVENT'
            note(idx,"KICKOFF_OUTSIDE_TOLERANCE" if not _cfbd_midnight_placeholder(kickoff.loc[idx])
                 else "CFBD_PLACEHOLDER_WITHOUT_UNIQUE_PAIRED_FUTURE_MARKET")
            continue
        if oriented:
            cand=cand.loc[cand["_home"].eq(home)&cand["_away"].eq(away)]
            if cand.empty:
                report["unresolved_forecast_identity"]+=1
                out.at[idx,"Quote_State"]="HOME_AWAY_ORIENTATION_CONFLICT"
                note(idx,"HOME_AWAY_ORIENTATION_CONFLICT")
                continue
        unique_games=cand[["_home","_away","_kick"]].drop_duplicates()
        if len(unique_games)!=1:
            report["ambiguous_quote_rows"]+=1
            out.at[idx,"Quote_State"]="AMBIGUOUS_BACKEND_GAME"
            note(idx,"AMBIGUOUS_GAME_OR_KICKOFF")
            continue
        actual_home=str(unique_games.iloc[0]["_home"])
        actual_away=str(unique_games.iloc[0]["_away"])
        pair=_paired_spread(cand,actual_home,actual_away)
        if kickoff_repaired:
            # Source correction is observable and used by subsequent raw-overlay,
            # policy and game-side identity matching. The original is preserved.
            out.at[idx,'V55_Original_CFBD_Kickoff_UTC']=kickoff.loc[idx].isoformat()
            out.at[idx,'Game_Start_UTC']=unique_games.iloc[0]['_kick'].isoformat()
            out.at[idx,'V55_Kickoff_Verification']='VERIFIED_TWO_SIDED_SPORTSBOOK_REPLACED_CFBD_MIDNIGHT_PLACEHOLDER'
            report['verified_market_kickoff_repairs']+=1
        # Unselected CORE forecast: matching paired game prices is possible and
        # desirable, but a model betting side must NOT be guessed or invented.
        if not selected:
            if pair is None:
                report["no_two_sided_spread"]+=1
                out.at[idx,"Quote_State"]="MATCHED_GAME_NO_VERIFIED_TWO_SIDED_SPREAD"
                note(idx,"NO_SAME_BOOK_TWO_SIDED_SPREAD")
                continue
            h,a=pair
            for side,label in ((h,"Home"),(a,"Away")):
                out.at[idx,"Backend_"+label+"_Spread"]=float(side["_line"])
                out.at[idx,"Backend_"+label+"_Odds_American"]=float(side["_american"])
                out.at[idx,"Backend_"+label+"_Book"]=side["_book"]
                out.at[idx,"Backend_"+label+"_Quote_UTC"]=side["_snap"].isoformat()
            out.at[idx,"Backend_Quote_Book"]=h["_book"]
            out.at[idx,"Backend_Quote_Timestamp"]=max(h["_snap"],a["_snap"]).isoformat()
            out.at[idx,"Backend_Quote_Game_Key"]=str(h.get("Game_Key") or "")
            trigger_context={}
            for t in ("BigAl_Side_Support_Count","BigAl_Side_Conflict_Count",
                      "Pathi_System_Count","Pathi_Active_Text","NCAAF_Stat_Active",
                      "System_Side_Consensus_Count","System_Side_Conflict_Count"):
                val=h.get(t)
                if val is not None and str(val).lower() not in ("nan","none","null",""):
                    trigger_context[t]=_json_default(val)
            if trigger_context:
                out.at[idx,"V55_Trigger_Context"]=json.dumps(trigger_context,sort_keys=True)
            out.at[idx,"V55_Trigger_Context_Authority"]="UNQUALIFIED_PRE_GAME_CONTEXT_ONLY"
            out.at[idx,"Quote_State"]="FRESH_TWO_SIDED_BACKEND_PRICE_NO_SELECTED_TEAM"
            # Quotes are available; V5.5 has not selected a betting side or
            # calculated approved probabilities/EV. Never label this NO_QUOTE.
            if "V55_Research_Priority" in out.columns:
                out.at[idx,"V55_Research_Priority"]="VERIFIED_PAIRED_QUOTE__NO_BET_AUTHORITY"
            report["paired_two_sided_games"]+=1
            margin=_price(row.get("CORE_Projected_Home_Margin"))
            if oriented and margin is not None:
                he=margin+float(h["_line"])
                ae=-margin+float(a["_line"])
                out.at[idx,"Backend_Projected_Home_Cover_Points"]=he
                out.at[idx,"Backend_Projected_Away_Cover_Points"]=ae
                out.at[idx,"Backend_Model_Lean_Side"]=home if he>=ae else away
                out.at[idx,"Backend_Model_Lean_Points"]=abs(he)
        else:
            if selected not in (home,away):
                report["unresolved_forecast_identity"]+=1
                out.at[idx,"Quote_State"]="SELECTED_SIDE_NOT_PARTICIPANT"
                note(idx,"SELECTED_SIDE_NOT_PARTICIPANT")
                continue
            s=cand.loc[cand["_selected"].eq(selected)].sort_values("_snap",ascending=False)
            if s.empty:
                report["no_selected_side_quote"]+=1
                note(idx,"NO_QUOTE_FOR_SELECTED_SIDE")
                continue
            chosen=s.iloc[0]
            out.at[idx,"Current_Spread"]=float(chosen["_line"])
            out.at[idx,"Odds_American"]=float(chosen["_american"])
            out.at[idx,"Backend_Quote_Book"]=chosen["_book"]
            out.at[idx,"Backend_Quote_Timestamp"]=chosen["_snap"].isoformat()
            out.at[idx,"Backend_Quote_Game_Key"]=str(chosen.get("Game_Key") or "")
            out.at[idx,"Quote_State"]="FRESH_VERIFIED_SELECTED_SIDE_BACKEND_SPREAD"
            if "V55_Research_Priority" in out.columns:
                out.at[idx,"V55_Research_Priority"]="VERIFIED_SELECTED_SIDE_QUOTE__NO_BET_AUTHORITY"
            margin=_price(row.get("CORE_Projected_Home_Margin"))
            if oriented and margin is not None:
                points=(margin if selected==home else -margin)+float(chosen["_line"])
                out.at[idx,"CORE_Project_Cover_Points"]=points
            if pair is not None:
                report["paired_two_sided_games"]+=1
        report["matched_quote_rows"]+=1
        counted.add((tuple(sorted((actual_home,actual_away))),str(unique_games.iloc[0]["_kick"])))
        if len(report["identity_examples"])<6:
            report["identity_examples"].append({"forecast":str(row.get("Matchup")),
                "market_home":str(cand.iloc[0]["Home_Team_Norm"]),
                "market_away":str(cand.iloc[0]["Away_Team_Norm"]),
                "selected_side_present":bool(selected)})
    report["priced_games"]=len(counted)
    report["unmatched_forecast_rows"]=report["upcoming_forecast_rows"]-report["matched_quote_rows"]
    report["status"]="PASS" if counted else "NO_MATCHING_UPCOMING_MODEL_AND_BACKEND_PRICES"
    return out,report


# V5.5 raw pregame evidence is DISPLAY CONTEXT, not qualified evidence or betting authority.
# Its source is the existing scanner-enriched BigQuery market view, never V1
# probabilities, an independent odds API, or a dashboard computation.
V55_RAW_OVERLAY_TABLE = os.getenv('NCAAF_V55_RAW_OVERLAY_TABLE', 'sharplogger.sharp_data.moves_with_features_merged')
V55_RAW_OVERLAY_FIELDS = (
    'BigAl_Active_Text', 'BigAl_Side_Support_Count', 'BigAl_Side_Conflict_Count',
    'Pathi_Active_Text', 'Pathi_System_Count', 'System_Signals_Text',
    'NCAAF_RV2_System_Summary', 'NCAAF_RV2_Research_System_Summary',
    'NCAAF_RV22_Miner_Research_Votes', 'Miner_System_Summary', 'Miner_System_Count',
    'System_Side_Consensus_Count', 'System_Side_Conflict_Count',
    'NCAAF_Stat_Active', 'NCAAF_Stat_Trust',
    'PT_Consensus_Side', 'PT_Consensus', 'Prediction_Tracker_Consensus',
    'Open_Value', 'Line_Move_From_Open', 'Line_Move_30m', 'Line_Move_60m',
    'Sharp_Book_Move_60m', 'Sharp_Soft_Divergence',
    'Sharp_Consensus_Direction', 'Crossed_Key_3_Last60m',
    'Crossed_Key_7_Last60m', 'Crossed_Key_10_Last60m',
    'Crossed_Key_14_Last60m', 'Key_Cross_Confirmed_By_Sharp_Books',
    'Opening_Limit', 'Current_vs_Best_Line',
    # Structured directional, historically qualified Miner votes, if published.
    'NCAAF_RV22_Miner_Votes', 'NCAAF_Miner_Live_Authority_Policy',
    'Value', 'Odds_Price',
)
V55_RAW_OVERLAY_COLUMNS = (
    'V55_Raw_BigAl', 'V55_Raw_Pathi', 'V55_Raw_Miner',
    'V55_Raw_STAT', 'V55_Raw_PT', 'V55_Raw_Market_Rich',
    'V55_Raw_Overlay_State', 'V55_Raw_Overlay_Source',
    'V55_Raw_Overlay_AsOf_UTC', 'V55_Raw_Overlay_Detail_JSON',
)


def _v55_raw_clean(value):
    """Serialize pregame evidence safely without turning NaN into signals."""
    if value is None:
        return None
    try:
        import pandas as pd
        if not isinstance(value, (list, dict)) and bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (list, dict)):
        return json.dumps(value, default=_json_default, ensure_ascii=False)[:1200]
    s = str(value).strip()
    return s[:1200] if s and s.lower() not in ('nan', 'none', 'null', '—', '-') else None


def _v55_raw_named(row, field, count_field=None):
    if field in row.index:
        name = _v55_raw_clean(row.get(field))
        if name:
            return name[:240]
        count = _price(row.get(count_field)) if count_field in row.index else None
        return (f'{int(count)} unnamed triggers' if count and count > 0 else
                'NONE_REPORTED' if count is not None else 'NONE_REPORTED')
    count = _price(row.get(count_field)) if count_field in row.index else None
    if count is not None:
        return f'{int(count)} unnamed triggers' if count > 0 else '0 (no names in feed)'
    return 'NOT_PUBLISHED'


def _v55_raw_rich(row):
    names = (
        ('Line_Move_From_Open', 'Open→Now'), ('Line_Move_30m', '30m'),
        ('Line_Move_60m', '60m'), ('Sharp_Book_Move_60m', 'Sharp60'),
        ('Sharp_Soft_Divergence', 'Sharp/Soft'),
    )
    vals = []
    for col, label in names:
        if col in row.index:
            v = _price(row.get(col))
            if v is not None:
                vals.append(f'{label} {v:+.1f}')
    for col, label in (
        ('Crossed_Key_3_Last60m', 'Crossed 3'),
        ('Crossed_Key_7_Last60m', 'Crossed 7'),
        ('Crossed_Key_10_Last60m', 'Crossed 10'),
        ('Crossed_Key_14_Last60m', 'Crossed 14'),
    ):
        if col in row.index and (_price(row.get(col)) or 0) > 0:
            vals.append(label)
    return ' | '.join(vals[:6]) if vals else 'NOT_PUBLISHED'



def _v55_rich_from_market_snapshots(same_book, anchor, expected_spread):
    """Observed market movement; DISPLAY ONLY, never a qualification/vote.

    Uses only the existing scanner source, same kickoff/side/book market rows
    already matched by the caller. Does not use later quotes, synthetic openers,
    or the recalculated runtime snapshots. A reported 30/60/120m movement
    requires a stored quote within 15 minutes BEFORE the requested lookback.
    """
    import pandas as pd
    if not isinstance(same_book, pd.DataFrame) or same_book.empty:
        return 'NOT_PUBLISHED'
    at = _timestamp(anchor)
    line = _price(expected_spread)
    if pd.isna(at) or line is None:
        return 'NOT_PUBLISHED'
    need = {'Value', '_snap', 'V55_Overlay_Actual_Source'}
    if not need.issubset(same_book.columns):
        return 'NOT_PUBLISHED'
    h = same_book.loc[
        same_book['V55_Overlay_Actual_Source'].astype(str).eq(V55_RAW_OVERLAY_TABLE)
        & same_book['_snap'].notna()
        & same_book['_snap'].le(at)
        & same_book['_snap'].lt(same_book['_kick'])
    ].copy()
    if h.empty:
        return 'NOT_PUBLISHED'
    h['_price'] = pd.to_numeric(h['Value'], errors='coerce')
    h = h.loc[h['_price'].notna()].copy()
    if h.empty:
        return 'NOT_PUBLISHED'
    # An alternate spread at the same time is not the same price path.
    # Discard ambiguous timestamp groups rather than comparing alternate lines.
    n = h.groupby('_snap')['_price'].transform('nunique')
    h = h.loc[n.eq(1)].sort_values('_snap').drop_duplicates('_snap', keep='last')
    if h.empty:
        return 'NOT_PUBLISHED'
    current = h.loc[
        h['_price'].sub(line).abs().le(.001)
        & (at - h['_snap']).le(pd.Timedelta(minutes=15))
    ]
    if current.empty:
        return 'NOT_PUBLISHED'
    selected = current.sort_values('_snap').iloc[-1]
    current_at = selected['_snap']
    vals = []
    opener = _price(selected.get('Open_Value'))
    if opener is not None:
        vals.append(f'Open→Now {line-opener:+.1f}')
    for minutes, label in ((30,'30m'),(60,'60m'),(120,'120m')):
        cutoff = current_at - pd.Timedelta(minutes=minutes)
        old = h.loc[
            h['_snap'].le(cutoff)
            & h['_snap'].ge(cutoff - pd.Timedelta(minutes=15))
        ]
        if old.empty:
            continue
        earlier = old.iloc[-1]
        vals.append(f'{label} {line-float(earlier["_price"]):+.1f}')
    return ' | '.join(vals[:6]) if vals else 'NOT_PUBLISHED'

def _v55_read_enriched_pregame_overlays(bq_client, *, horizon_days=14, lookback_minutes=720,
                                          qualified_brain_registry=None):
    """Recover legacy system overlays from the actual enriched scoring source.

    The unscored market view may have prices but not the legacy system columns.
    Try the saved scored feed as well, and retain source provenance. Each source
    is schema-inspected and bounded per game/side/book, not a 25k global bias.
    """
    import pandas as pd
    base_fields={'Game_Start','Home_Team_Norm','Away_Team_Norm',
                 'Outcome','Snapshot_Timestamp','Sport','Market'}
    qualified_fields=set()
    if isinstance(qualified_brain_registry,dict):
        for rule in (qualified_brain_registry.get('rules') or {}).values():
            qualified_fields.add(rule['signal'])
            if rule.get('ready_field'):qualified_fields.add(rule['ready_field'])
    sources=[V55_RAW_OVERLAY_TABLE]
    for candidate in ('sharplogger.sharp_data.sharp_scores_with_features',
                      'sharplogger.sharp_data.moves_with_features_merged'):
        if candidate not in sources:sources.append(candidate)
    pieces=[];statuses=[];failures=[]
    for source in sources:
        if not re.fullmatch(r'[A-Za-z_][\w-]*\.[A-Za-z_][\w-]*\.[A-Za-z_][\w-]*',source):
            failures.append('BAD_TABLE_ID');continue
        try:
            schema={f.name for f in bq_client.get_table(source).schema}
        except Exception as exc:
            failures.append(source.rsplit('.',1)[-1]+':SCHEMA_'+type(exc).__name__);continue
        if not base_fields.issubset(schema):
            failures.append(source.rsplit('.',1)[-1]+':MISSING_IDENTITY');continue
        optional=list(dict.fromkeys(x for x in (*V55_RAW_OVERLAY_FIELDS,'Bookmaker','Book','Open_Value',
                         *sorted(qualified_fields)) if x in schema and x not in base_fields))
        if not optional:
            failures.append(source.rsplit('.',1)[-1]+':NO_OVERLAY_COLUMNS');continue
        if 'Bookmaker' in schema and 'Book' in schema:
            book_expr="COALESCE(NULLIF(TRIM(CAST(Bookmaker AS STRING)), ''), NULLIF(TRIM(CAST(Book AS STRING)), ''), '')"
        elif 'Bookmaker' in schema:
            book_expr="COALESCE(CAST(Bookmaker AS STRING), '')"
        elif 'Book' in schema:
            book_expr="COALESCE(CAST(Book AS STRING), '')"
        else:book_expr="''"
        fields=list(sorted(base_fields))+optional
        sql=f"""SELECT {','.join('`'+x+'`' for x in fields)}
          FROM `{source}`
          WHERE UPPER(TRIM(CAST(Sport AS STRING)))='NCAAF'
            AND LOWER(TRIM(CAST(Market AS STRING)))='spreads'
            AND Game_Start > CURRENT_TIMESTAMP()
            AND Game_Start <= TIMESTAMP_ADD(CURRENT_TIMESTAMP(), INTERVAL {int(horizon_days)} DAY)
            AND Snapshot_Timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL {int(lookback_minutes)} MINUTE)
            AND Snapshot_Timestamp <= CURRENT_TIMESTAMP()
            AND Snapshot_Timestamp < Game_Start
          QUALIFY ROW_NUMBER() OVER (
             PARTITION BY Game_Start, Home_Team_Norm, Away_Team_Norm, Outcome, {book_expr}
             ORDER BY Snapshot_Timestamp DESC) <= 12
          ORDER BY Game_Start, Snapshot_Timestamp DESC LIMIT 25000"""
        try:
            frame=bq_client.query(sql).to_dataframe(create_bqstorage_client=False)
        except Exception as exc:
            logging.warning('[NCAAF-V55-RAW-OVERLAY-QUERY-ERROR] table=%s %s: %s',
                            source,type(exc).__name__,str(exc)[:350])
            failures.append(source.rsplit('.',1)[-1]+':QUERY_'+type(exc).__name__);continue
        if frame.empty:
            statuses.append(source.rsplit('.',1)[-1]+':EMPTY');continue
        frame['V55_Overlay_Actual_Source']=source
        pieces.append(frame)
        statuses.append(source.rsplit('.',1)[-1]+':'+str(len(frame))+'rows')
    if not pieces:
        return pd.DataFrame(),'NO_LIVE_OVERLAY_ROWS__'+','.join((failures+statuses)[:5])
    merged=pd.concat(pieces,ignore_index=True,sort=False)
    return merged,'PASS_MULTI_SOURCE__'+';'.join(statuses)+'__FAILURES:'+','.join(failures[:3])


def attach_v55_raw_pregame_overlays(board, enrich, *, source_status='PASS', now=None):
    """Display actual named research overlays without granting them bet authority.

    Unlike betting decisions, display can show an explicitly marked cross-book
    or home-side context record. Market Rich is ALWAYS sportsbook-and-side
    specific; verified voting continues to use independent exact join functions.
    Past timestamps are never inferred from the current clock.
    """
    import pandas as pd
    out=board.copy()
    for col in V55_RAW_OVERLAY_COLUMNS:
        out[col]=None
    out['V55_Raw_Overlay_State']='NO_LIVE_SYSTEM_CONTEXT'
    report={'status':source_status,'priced_sides':0,'unpriced_games':0,
        'matched_raw_overlays':0,'matched_same_book_side':0,
        'cross_book_display_only':0,'home_side_display_only':0,
        'unpriced_display_only':0,'source_rows':0,'matched_game_context':0,
        'source_has_structured_miner_votes':False,
        'source_has_named_miner_text':False,'structured_miner_vote_rows':0,
        'quote_count_context_rows':0,'named_big_al_rows':0,
        'named_pathi_rows':0,'named_miner_rows':0,'rich_rows':0,
        'no_game_context':0,'no_usable_context_at_quote':0}
    if out.empty:return out,report
    now=_timestamp(now or datetime.now(timezone.utc))
    has_source=isinstance(enrich,pd.DataFrame) and not enrich.empty
    if has_source:
        required={'Game_Start','Home_Team_Norm','Away_Team_Norm','Outcome','Snapshot_Timestamp'}
        if not required.issubset(enrich.columns):
            has_source=False;report['status']='SOURCE_REQUIRED_IDENTITY_MISSING'
        else:
            e=enrich.copy()
            e['_kick']=pd.to_datetime(e['Game_Start'],utc=True,errors='coerce')
            e['_snap']=pd.to_datetime(e['Snapshot_Timestamp'],utc=True,errors='coerce')
            e['_home']=e['Home_Team_Norm'].map(_norm_team)
            e['_away']=e['Away_Team_Norm'].map(_norm_team)
            e['_side']=e['Outcome'].map(_norm_team)
            e=e.loc[e['_home'].ne('') & e['_away'].ne('') & e['_side'].ne('')
                   & e['_snap'].notna() & e['_kick'].notna()
                   & e['_snap'].lt(e['_kick']) & e['_snap'].le(now)].copy()
            report['source_rows']=len(e)
            report['source_has_structured_miner_votes']='NCAAF_RV22_Miner_Votes' in e.columns
            report['source_has_named_miner_text']=bool({'NCAAF_RV2_System_Summary','Miner_System_Summary','System_Signals_Text'}&set(e.columns))
            if 'Bookmaker' in e.columns or 'Book' in e.columns:
                a=e['Bookmaker'] if 'Bookmaker' in e.columns else pd.Series('',index=e.index)
                b=e['Book'] if 'Book' in e.columns else pd.Series('',index=e.index)
                e['_book']=a.fillna('').astype(str).str.lower().str.strip()
                e['_book']=e['_book'].mask(e['_book'].isin(('', 'nan','none')),
                                         b.fillna('').astype(str).str.lower().str.strip())
            else:e['_book']=''
    for idx,r in out.iterrows():
        quote=_timestamp(r.get('Backend_Quote_Timestamp'))
        kick=_timestamp(r.get('Game_Start_UTC'))
        if pd.isna(kick) or not now<kick:continue
        priced=not pd.isna(quote) and quote<=now and quote<kick
        if priced:report['priced_sides']+=1
        else:report['unpriced_games']+=1
        prior=_v55_raw_clean(r.get('V55_Trigger_Context'))
        context={}
        if priced and prior:
            try:context=json.loads(prior)
            except (TypeError,ValueError):pass
        if context:
            report['quote_count_context_rows']+=1
            ba1=context.get('BigAl_Side_Support_Count');ba2=context.get('BigAl_Side_Conflict_Count')
            if _price(ba1) is not None or _price(ba2) is not None:
                out.at[idx,'V55_Raw_BigAl']=f'HOME quote counts: support {ba1 or 0}, opposition {ba2 or 0} (unnamed)'
            pa=context.get('Pathi_System_Count')
            if _price(pa) is not None:out.at[idx,'V55_Raw_Pathi']=f'HOME quote systems: {pa} (unnamed)'
            sy1=context.get('System_Side_Consensus_Count');sy2=context.get('System_Side_Conflict_Count')
            if _price(sy1) is not None or _price(sy2) is not None:
                out.at[idx,'V55_Raw_Miner']=f'HOME quote system counts: support {sy1 or 0}, opposition {sy2 or 0} (not Miner IDs)'
            out.at[idx,'V55_Raw_Overlay_State']='QUOTE_HOME_SIDE_COUNTS_ONLY'
            out.at[idx,'V55_Raw_Overlay_Source']=MARKET_TABLE
        if not has_source:continue
        (home,away),oriented=_matchup_teams(r)
        selected=_norm_team(r.get('V55_Research_Lean_Team') or r.get('Selected_Team'))
        # Pure CORE-only, two-sided priced games may not have a selected lean.
        # Show a canonical HOME-side system evaluation for completeness only;
        # no recommendation or qualifying vote is inferred from this fallback.
        no_core_side=selected not in (home,away)
        if not oriented:continue
        if no_core_side:selected=home
        exact_market_kick=(e['_kick']-kick).abs().le(pd.Timedelta(minutes=KICKOFF_TOLERANCE_MINUTES))
        # Miner research snapshots can still contain the original CFBD midnight
        # sentinel. Permit this ONLY for display context, NEVER qualified votes.
        original_kick=_timestamp(r.get('V55_Original_CFBD_Kickoff_UTC'))
        if pd.notna(original_kick) and 'V55_Source_Type' in e.columns:
            original_snapshot=(e['V55_Source_Type'].fillna('').astype(str)
                .eq('HEADLESS_MINER_SNAPSHOT_DISPLAY_ONLY'))
            exact_market_kick |= (original_snapshot &
                (e['_kick']-original_kick).abs().le(pd.Timedelta(minutes=KICKOFF_TOLERANCE_MINUTES)))
        v=e.loc[e['_home'].eq(home)&e['_away'].eq(away)&exact_market_kick]
        if v.empty:report['no_game_context']+=1;continue
        report['matched_game_context']+=1
        # A priced bet can only display information known AT THAT PRICE.
        anchor=quote if priced else now
        direct=(v.get('V55_Live_Computed_On_Current_Quote',pd.Series(False,index=v.index)).fillna(False).eq(True)
                &v['_snap'].ge(anchor)&v['_snap'].le(now)
                &(now-v['_snap']).le(pd.Timedelta(minutes=5)))
        v=v.loc[(v['_snap'].le(anchor)
            &(anchor-v['_snap']).le(pd.Timedelta(minutes=720 if not priced else 240))) | direct]
        if v.empty:report['no_usable_context_at_quote']+=1;continue
        book=str(r.get('Backend_Quote_Book') or '').lower().strip()
        same_side=v.loc[v['_side'].eq(selected)]
        same_book=same_side.loc[same_side['_book'].eq(book)] if book else same_side.iloc[0:0]
        # Prefer an exact displayed quote, then cross-book selected side, then
        # canonically oriented HOME context explicitly labeled as such.
        if not same_book.empty:chosen=same_book;status='MATCHED_PRE_GAME_ENRICHED_SIDE__UNQUALIFIED';report['matched_same_book_side']+=1
        elif not same_side.empty:chosen=same_side;status='CROSS_BOOK_GAME_SYSTEM_CONTEXT_DISPLAY_ONLY';report['cross_book_display_only']+=1
        else:
            chosen=v.loc[v['_side'].eq(home)]
            if chosen.empty:continue
            status='HOME_SIDE_CONTEXT_NOT_SELECTED_BET_SIDE';report['home_side_display_only']+=1
        if no_core_side:
            status='MODEL_ONLY_HOME_CONTEXT_NO_SELECTED_BET_SIDE'
        if not priced:
            status='UNPRICED_GAME_SYSTEM_CONTEXT_DISPLAY_ONLY';report['unpriced_display_only']+=1
        elif not no_core_side and bool(chosen.get('V55_Live_Computed_On_Current_Quote',pd.Series(False,index=chosen.index)).fillna(False).eq(True).any()):
            status='LIVE_SYSTEM_RECOMPUTED_AT_REFRESH__QUOTE_EXECUTION_RECHECK_REQUIRED'
        # Prefer the most recent available named observation, rather than the
        # most recent EMPTY odds refresh that wiped the research fields.
        def richness(rec):
            present=0
            for field in ('NCAAF_RV2_System_Summary','NCAAF_RV2_Research_System_Summary','Miner_System_Summary',
                          'BigAl_Active_Text','Pathi_Active_Text','System_Signals_Text',
                          'NCAAF_RV22_Miner_Votes'):
                z=_v55_raw_clean(rec.get(field))
                if z and z not in ('—','[]','{}'):
                    present+=1
            return present
        candidates=chosen.copy()
        candidates['_richness']=candidates.apply(richness,axis=1)
        candidates['_live_engine']=candidates.get('V55_Live_Computed_On_Current_Quote',pd.Series(False,index=candidates.index)).fillna(False).eq(True).astype(int)
        # Named context up to 240m old is preferable to fresh empty rows,
        # but NEVER preferable to quote-exact qualified event matching.
        picked=candidates.sort_values(['_live_engine','_richness','_snap'],ascending=False).iloc[0]
        out.at[idx,'V55_Raw_BigAl']=_v55_raw_named(picked,'BigAl_Active_Text','BigAl_Side_Support_Count')
        out.at[idx,'V55_Raw_Pathi']=_v55_raw_named(picked,'Pathi_Active_Text','Pathi_System_Count')
        summary=_v55_raw_clean(picked.get('NCAAF_RV2_System_Summary'))
        if not summary or summary in ('—','NONE_REPORTED'):
            summary=_v55_raw_clean(picked.get('Miner_System_Summary'))
        # Structured original miner events are DISPLAYED as named research
        # events, but are NOT automatically qualified by this display bridge.
        votes=_v55_parse_structured_votes(picked.get('NCAAF_RV22_Miner_Votes'))
        report['structured_miner_vote_rows']+=len(votes)
        if votes:
            names=[f"{x.get('family_id')} → {x.get('target')}"
                   for x in votes if isinstance(x,dict) and x.get('family_id') and x.get('target')]
            if names:summary=' | '.join(names[:8])
        if not summary:
            shadow=_v55_raw_clean(picked.get('NCAAF_RV2_Research_System_Summary'))
            if shadow and shadow not in ('—','NONE_REPORTED'):
                summary='[RESEARCH/SHADOW DISPLAY ONLY] '+shadow
        if not summary:
            system_text=_v55_raw_clean(picked.get('System_Signals_Text'))
            if system_text:
                names=[x.strip() for x in system_text.split('|')
                       if x.strip().upper().startswith(('MINER ','MINER:','NCAAF_RV2','NCAAF_RV22'))]
                if names:summary=' | '.join(names[:8])
        out.at[idx,'V55_Raw_Miner']=summary[:500] if summary else _v55_raw_named(picked,'Miner_System_Summary','Miner_System_Count')
        # A legacy exact-book odds refresh may contain zero research columns.
        # Preserve the separate, original Miner research snapshot as a
        # secondary *display-only* source (never as quote-matched authority).
        miner_value=str(out.at[idx,'V55_Raw_Miner'] or '')
        if miner_value in ('NOT_PUBLISHED','NONE_REPORTED','—','0 (no names in feed)') or 'unnamed' in miner_value:
            if 'V55_Source_Type' in v.columns:
                source_type=v['V55_Source_Type'].fillna('').astype(str)
                research_only=v.loc[source_type.eq('HEADLESS_MINER_SNAPSHOT_DISPLAY_ONLY')
                    &v['_snap'].le(anchor)&v['_snap'].lt(kick)]
                if not research_only.empty:
                    rr=research_only.sort_values('_snap',ascending=False).iloc[0]
                    names=_v55_raw_clean(rr.get('NCAAF_RV2_System_Summary'))
                    votes=_v55_parse_structured_votes(rr.get('NCAAF_RV22_Miner_Votes'))
                    if not names or names=='—':
                        names=_v55_raw_clean(rr.get('NCAAF_RV2_Research_System_Summary'))
                        if names and names != '—':
                            names='[SHADOW] '+names
                    if not names or names=='—':
                        names=' | '.join(f"{q.get('family_id')} → {q.get('target')}"
                            for q in votes if isinstance(q,dict) and q.get('family_id') and q.get('target'))
                    if names:
                        out.at[idx,'V55_Raw_Miner']='[RESEARCH GAME CONTEXT ONLY] '+names[:450]
                        report['structured_miner_vote_rows']+=len(votes)
        system_text=_v55_raw_clean(picked.get('System_Signals_Text'))
        if system_text:
            bits=[x.strip() for x in system_text.split('|') if x.strip()]
            for col,prefix in (('V55_Raw_BigAl','BIG AL'),('V55_Raw_Pathi','PATHI')):
                val=str(out.at[idx,col] or '')
                if val in ('NOT_PUBLISHED','NONE_REPORTED') or 'unnamed' in val:
                    named=[x for x in bits if x.upper().startswith(prefix+' ')]
                    if named:out.at[idx,col]=' | '.join(named[:8])[:240]
        active=_price(picked.get('NCAAF_Stat_Active'))
        trust=_price(picked.get('NCAAF_Stat_Trust'))
        if active is not None:
            out.at[idx,'V55_Raw_STAT']=('ACTIVE'+(f' trust={trust:.2f}' if trust is not None else '') if active>0 else 'NOT_ACTIVE')
        for pc in ('PT_Consensus_Side','PT_Consensus','Prediction_Tracker_Consensus'):
            z=_v55_raw_clean(picked.get(pc))
            if z:out.at[idx,'V55_Raw_PT']=z[:240];break
        # Only match movement to actual bookmaker AND execution side;
        # nothing from cross-book or home-only rows can look executable.
        if priced and not same_book.empty:
            richrow=same_book.sort_values('_snap',ascending=False).iloc[0]
            rich_value=_v55_raw_rich(richrow)
            if rich_value=='NOT_PUBLISHED':
                rich_value=_v55_rich_from_market_snapshots(
                    same_book,anchor,r.get('Current_Spread'))
            out.at[idx,'V55_Raw_Market_Rich']=rich_value
        else:out.at[idx,'V55_Raw_Market_Rich']='NOT_VERIFIED_FOR_EXECUTION_BOOK'
        raw={k:_v55_raw_clean(picked.get(k)) for k in V55_RAW_OVERLAY_FIELDS if k in picked.index}
        raw={k:v for k,v in raw.items() if v is not None}
        raw.update({'display_side':str(picked.get('Outcome')),
                    'display_book':str(picked.get('_book')),
                    'display_only':True,'selected_team':str(r.get('Selected_Team')),
                    'verified_quote_book':book if priced else None})
        out.at[idx,'V55_Raw_Overlay_Detail_JSON']=json.dumps(raw,ensure_ascii=False,sort_keys=True)
        out.at[idx,'V55_Raw_Overlay_AsOf_UTC']=picked['_snap'].isoformat()
        out.at[idx,'V55_Raw_Overlay_Source']=str(picked.get('V55_Overlay_Actual_Source') or V55_RAW_OVERLAY_TABLE)
        out.at[idx,'V55_Raw_Overlay_State']=status
        report['matched_raw_overlays']+=1
        for col,key in [('V55_Raw_BigAl','named_big_al_rows'),('V55_Raw_Pathi','named_pathi_rows'),
                        ('V55_Raw_Miner','named_miner_rows'),('V55_Raw_Market_Rich','rich_rows')]:
            value=str(out.at[idx,col] or '')
            if value and value not in ('NOT_PUBLISHED','NONE_REPORTED','NOT_VERIFIED_FOR_EXECUTION_BOOK') and 'unnamed' not in value and not value.startswith('0 ('):
                report[key]+=1
    return out,report



def _v55_read_headless_miner_system_snapshot(*,storage_client=None,bucket_name=None,now=None):
    """Read original live Miner rows; verify book/line/timing before authority.

    Legacy snapshots remain display-only. The 2026 original-source format can
    qualify ONLY after the separate frozen OOS rule+exact-quote checks.
    """
    import pandas as pd
    blob='research/ncaaf/v55/live_miner_system_context/latest.json'
    try:
        if storage_client is None:
            from google.cloud import storage
            storage_client=storage.Client()
        bucket=bucket_name or os.getenv('MODEL_BUCKET','sharp-models')
        raw=storage_client.bucket(bucket).blob(blob).download_as_bytes()
        if len(raw)>6_000_000:return pd.DataFrame(),'MINER_SNAPSHOT_TOO_LARGE'
        doc=json.loads(raw)
        if not isinstance(doc,dict) or doc.get('source') not in ('NCAAF_RV22_HEADLESS_MINER_OUTPUT_DISPLAY_ONLY','NCAAF_RV22_ORIGINAL_LIVE_SYSTEMS') or doc.get('authority') is not False:
            return pd.DataFrame(),'MINER_SNAPSHOT_PROVENANCE_REJECTED'
        t=_timestamp(doc.get('generated_at_utc'));now=_timestamp(now or datetime.now(timezone.utc))
        if pd.isna(t) or pd.isna(now) or t>now or (now-t).total_seconds()>12*3600:
            return pd.DataFrame(),'MINER_SNAPSHOT_STALE_OR_FUTURE'
        rows=doc.get('rows')
        if not isinstance(rows,list) or len(rows)>1800:return pd.DataFrame(),'MINER_SNAPSHOT_INVALID_ROWS'
        source=pd.DataFrame(rows)
        required={'Game_Start','Home_Team_Norm','Away_Team_Norm','Outcome',
                  'Snapshot_Timestamp','NCAAF_RV22_Miner_Votes'}
        if not required.issubset(source.columns):return pd.DataFrame(),'MINER_SNAPSHOT_REQUIRED_FIELDS_MISSING'
        # Old snapshots carried only names; newer snapshots preserve the
        # original quote identity. Require the signed producer schema AND the
        # original timestamp/book/price before sending to authority verification.
        trusted=(doc.get('source')=='NCAAF_RV22_ORIGINAL_LIVE_SYSTEMS' and
                 str(doc.get('source_module') or '').startswith('ncaaf-research-v2.'))
        if not trusted:
            source=source.drop(columns=[x for x in ('Bookmaker','Book','Value','Odds_Price') if x in source.columns])
            source['V55_Original_Quote_Provenance_Verified']=False
        else:
            marked=source.get('V55_Original_Quote_Provenance_Verified',pd.Series(False,index=source.index))
            mask=marked.map(lambda x:x is True or str(x).lower()=='true')
            for c in ('Value','Snapshot_Timestamp','Outcome'):
                if c not in source:mask &=False
            if not {'Book','Bookmaker'}.intersection(source):mask &=False
            source['V55_Original_Quote_Provenance_Verified']=mask
            if 'Value' in source:source.loc[~mask,'Value']=None
            for bookcol in ('Book','Bookmaker'):
                if bookcol in source:source.loc[~mask,bookcol]=None
        source['V55_Source_Type']='HEADLESS_MINER_SNAPSHOT_DISPLAY_ONLY'
        source['V55_Overlay_Actual_Source']='gs://'+bucket+'/'+blob
        return source,('PASS_MARKET_PROVENANCE_CHECKED' if trusted else 'PASS_DISPLAY_ONLY')
    except Exception as exc:
        return pd.DataFrame(),'MINER_SNAPSHOT_UNAVAILABLE:'+type(exc).__name__



# V55 DIRECT LIVE BRAINS — run the legacy *feature evaluators*, not legacy V1
# scoring. The earlier V5.5 bridge only queried saved features from market
# views; those views are not populated by the independent CORE execution path.
def _v55_direct_current_quote_rows(board, market, *, now=None, exact_pair=False):
    """Select ONLY this board's verified sportsbook/book/side/line quote pairs.

    Do not evaluate unrelated stale book quotes, synthesize prices, or use a
    hypothetical CFBD scheduled kickoff in place of the verified market event.
    """
    import pandas as pd
    at = _timestamp(now or _utcnow())
    if not isinstance(board,pd.DataFrame) or not isinstance(market,pd.DataFrame) or market.empty:
        return pd.DataFrame(), {'status':'NO_VERIFIED_MARKET_FRAME','games':0,'rows':0}
    req={'Home_Team_Norm','Away_Team_Norm','Game_Start','Outcome','Value','Snapshot_Timestamp'}
    if not req.issubset(market.columns):
        return pd.DataFrame(),{'status':'MISSING_QUOTE_COLUMNS','missing':sorted(req-set(market.columns)),'games':0,'rows':0}
    q=market.copy()
    q['_home']=q['Home_Team_Norm'].map(_norm_team)
    q['_away']=q['Away_Team_Norm'].map(_norm_team)
    q['_side']=q['Outcome'].map(_norm_team)
    q['_kick']=pd.to_datetime(q['Game_Start'],utc=True,errors='coerce')
    q['_obs']=pd.to_datetime(q['Snapshot_Timestamp'],utc=True,errors='coerce')
    bk=q.get('Bookmaker',pd.Series('',index=q.index)).fillna('').astype(str).str.lower().str.strip()
    alt=q.get('Book',pd.Series('',index=q.index)).fillna('').astype(str).str.lower().str.strip()
    q['_book']=bk.mask(bk.isin(('','nan','none')),alt)
    q['_spread']=pd.to_numeric(q['Value'],errors='coerce')
    if exact_pair:
        q['_odds']=pd.to_numeric(q.get('Odds_Price'),errors='coerce')
        if 'Outcome_Norm' in q:
            missing=q['_side'].eq('')
            q.loc[missing,'Outcome']=q.loc[missing,'Outcome_Norm']
            q.loc[missing,'_side']=q.loc[missing,'Outcome'].map(_norm_team)
    found=[]; games=0
    for _,r in board.iterrows():
        if not str(r.get('Quote_State') or '').startswith('FRESH_'):
            continue
        (home,away),oriented=_matchup_teams(r)
        if not oriented:continue
        kick=_timestamp(r.get('Game_Start_UTC'))
        anchor=_timestamp(r.get('Backend_Quote_Timestamp'))
        book=str(r.get('Backend_Quote_Book') or '').lower().strip()
        hv=_price(r.get('Backend_Home_Spread'))
        av=_price(r.get('Backend_Away_Spread'))
        if not (book and pd.notna(kick) and pd.notna(anchor) and anchor<=at<kick
                and hv is not None and av is not None and abs(hv+av)<.01):
            continue
        parts=q.loc[q['_home'].eq(home)&q['_away'].eq(away)&q['_book'].eq(book)
            &(q['_kick']-kick).abs().le(pd.Timedelta(minutes=KICKOFF_TOLERANCE_MINUTES))
            &q['_obs'].le(anchor)&(anchor-q['_obs']).le(pd.Timedelta(minutes=15))]
        if parts.empty:continue
        chosen=[]
        for side,spread,label in ((home,hv,'Home'),(away,av,'Away')):
            opt=parts.loc[parts['_side'].eq(side)&parts['_spread'].sub(spread).abs().le(.001)]
            if exact_pair:
                stamp=_timestamp(r.get('Backend_'+label+'_Quote_UTC'))
                odds=_price(r.get('Backend_'+label+'_Odds_American'))
                if pd.isna(stamp) or odds is None:
                    chosen=[];break
                opt=opt.loc[opt['_obs'].eq(stamp)&opt['_odds'].eq(odds)]
                if opt['_kick'].nunique()!=1:
                    chosen=[];break
            if opt.empty:chosen=[];break
            hit=opt.sort_values('_obs',ascending=False).iloc[0].copy()
            hit['V55_Is_Regular_Season']=r.get('V55_Is_Regular_Season')
            if exact_pair:
                hit['V55_Quote_Game_ID']=r.get('Game_ID')
                hit['V55_Quote_Book']=book
            chosen.append(hit)
        if len(chosen)!=2:continue
        if exact_pair and (chosen[0]['_kick']!=chosen[1]['_kick'] or
                           max(hit['_obs'] for hit in chosen)!=anchor):
            continue
        if abs((chosen[0]['_obs']-chosen[1]['_obs']).total_seconds())>900:continue
        games+=1
        found.extend(chosen)
    if not found:return pd.DataFrame(),{'status':'NO_EXACT_BOOK_TWO_SIDED_PAIRS','games':0,'rows':0}
    rows=pd.DataFrame(found).drop_duplicates(subset=['_home','_away','_kick','_side','_book','_spread'],keep='last')
    # These are original odds, not model/V1 features. The live evaluation runs
    # against completed-game history and cannot infer any current-game result.
    rows['Sport']='NCAAF';rows['Market']='spreads'
    rows['Game']=rows['Away_Team_Norm'].astype(str)+' @ '+rows['Home_Team_Norm'].astype(str)
    rows['V55_Original_Quote_Timestamp']=rows['Snapshot_Timestamp']
    rows['V55_Original_Quote_Provenance_Verified']=True
    rows['V55_Source_Type']='LIVE_ENGINE_RECALCULATED'
    return rows.drop(columns=[c for c in rows.columns if c.startswith('_')],errors='ignore'),{
        'status':'PASS','games':games,'rows':len(rows),'source':'ORIGINAL_VERIFIED_SCANNER_BOOK_QUOTES'}


def _v55_evaluate_existing_live_systems(board, market, *, bq_client,
                                         storage_client=None, bucket_name=None, now=None,
                                         utils_module=None, miner_module=None):
    """Restore former NCAAF/NFL-style live system evaluation on V5.5 quotes.

    Models are not loaded/refit here. Big Al/Pathi and Miner are evaluated by
    their existing implementations against CURRENT verified sportsbook sides;
    final qualification happens later via independent frozen research registries.
    """
    import pandas as pd
    from types import SimpleNamespace
    import time
    t0=time.monotonic()
    quote_rows,audit=_v55_direct_current_quote_rows(board,market,now=now)
    audit.update({'big_al_pathi':'NOT_RUN','miner':'NOT_RUN','named_big_al_rows':0,
                  'named_pathi_rows':0,'named_miner_rows':0,'miner_vote_rows':0,
                  'miner_report_status':'NOT_LOADED'})
    if quote_rows.empty:return quote_rows,audit
    try:
        if utils_module is None:import utils as utils_module
        # PARITY: the existing NCAAF backend defaults to all available history.
        # Do not silently truncate its Big Al/Pathi state to two years when the
        # original NFL/NCAAF multi-brain workflow uses the frozen full history.
        # This only recalculates live SYSTEM FEATURES; CORE remains V5.5 frozen.
        updated=utils_module.attach_pathi_bigal_backend_features(quote_rows,'NCAAF',days_back=None)
        if not isinstance(updated,pd.DataFrame) or len(updated)!=len(quote_rows):
            raise RuntimeError('LEGACY_LIVE_ENRICHMENT_ROW_COUNT_CHANGED')
        quote_rows=updated
        audit['big_al_pathi']='PASS' if any(c in quote_rows for c in ('BigAl_Active_Text','Pathi_Active_Text','System_Signals_Text')) else 'NO_SYSTEM_FIELDS_PRODUCED'
        # Football key-number concepts existed in the older Pathi feature
        # engine but did not appear in Pathi_Active_Text. Show real computed
        # flags separately; these are descriptive context, NOT qualified votes.
        fb_flags=tuple(c for c in ('Pathi_FB_Dog_Below_Key_3','Pathi_FB_Dog_Below_Key_7',
            'Pathi_FB_Dog_10_Plus','Pathi_FB_Dog_Above_7','Pathi_FB_Dog_Hook_Above_3',
            'Pathi_FB_Dog_Hook_Above_7','Pathi_FB_Dog_Hook_Above_10',
            'Pathi_FB_Favorite_Below_Key_3','Pathi_FB_Favorite_Below_Key_7',
            'Pathi_FB_Favorite_Below_Key_10','Pathi_FB_Moved_Through_Key') if c in quote_rows)
        audit['pathi_football_flag_columns']=len(fb_flags)
        audit['pathi_football_context_rows']=0
        if fb_flags:
            for _ix,_r in quote_rows.iterrows():
                _flags=[c.removeprefix('Pathi_FB_').replace('_',' ') for c in fb_flags
                    if _price(_r.get(c))==1]
                if not _flags:continue
                audit['pathi_football_context_rows']+=1
                _old=str(_r.get('Pathi_Active_Text') or '—').strip()
                if _old in ('—','','nan','None'):
                    quote_rows.at[_ix,'Pathi_Active_Text']='[FOOTBALL RESEARCH CONTEXT ONLY] '+ ' | '.join(_flags[:5])
        exact=quote_rows.get('System_Signals_Text',pd.Series('',index=quote_rows.index)).fillna('').astype(str)
        audit['big_al_exact_firings']=int(exact.str.contains('BIG AL ',regex=False).sum())
        audit['pathi_exact_firings']=int(exact.str.contains('PATHI ',regex=False).sum())
    except Exception as exc:
        audit['big_al_pathi']='ERROR:'+type(exc).__name__+':'+str(exc)[:130]
        logging.exception('[NCAAF-V55-LIVE-BRAIN-CALC] stage=BIGAL_PATHI')
    # Try original confirmed Miner evaluator directly — no separate headless
    # job needs to publish an orphaned snapshot for V5.5 to see its triggers.
    try:
        if miner_module is None:import ncaaf_research_v2 as miner_module
        report, rep_status = miner_module.load_current_report_diagnostic(
            storage_client=storage_client,
            bucket_name=bucket_name or os.getenv('MODEL_BUCKET','sharp-models'))
        audit['miner_report_status']=str(rep_status.get('status') or 'UNKNOWN')
        cross_version_shadow=False
        if report is None and audit['miner_report_status']=='SOURCE_TAG_MISMATCH':
            # A valid prior V2.x library may still evaluate original named
            # RESEARCH triggers. Do not pretend its version is the current
            # frozen authority: zero all qualified vote fields after scoring.
            try:
                from google.cloud import storage as _storage
                _sc=storage_client or _storage.Client()
                _bucket=bucket_name or os.getenv('MODEL_BUCKET','sharp-models')
                _raw=_sc.bucket(_bucket).blob(miner_module.REPORT_CURRENT_BLOB).download_as_bytes()
                _old=json.loads(_raw)
                _created=_timestamp(_old.get('created_utc'))
                if (isinstance(_old,dict)
                        and str(_old.get('source_tag') or '').startswith('ncaaf-research-v2.')
                        and isinstance(_old.get('system_miner_v3'),dict)
                        and pd.notna(_created) and _created<=_timestamp(now or _utcnow())):
                    report=_old
                    cross_version_shadow=True
                    audit['miner_report_status']='OLD_V2_VERSION_RESEARCH_DISPLAY_ONLY'
            except Exception as exc:
                audit['cross_version_read_error']=type(exc).__name__
        if isinstance(report,dict):
            ctx=SimpleNamespace(bq_client=bq_client,
                HISTORICAL_NCAAF_CORE_VIEW='sharplogger.sharp_data.ncaaf_historical_core_training_vw',
                gcs_client=storage_client,GCS_BUCKET=bucket_name or os.getenv('MODEL_BUCKET','sharp-models'))
            evaluated=miner_module.attach_live_miner_votes(quote_rows,report,dashboard_module=ctx)
            if not isinstance(evaluated,pd.DataFrame) or len(evaluated)!=len(quote_rows):
                raise RuntimeError('LIVE_MINER_EVALUATOR_CHANGED_ROW_COUNT')
            quote_rows=evaluated
            if cross_version_shadow:
                quote_rows['NCAAF_RV22_Miner_Votes']=[[] for _ in range(len(quote_rows))]
                quote_rows['NCAAF_RV2_System_Count']=0
                quote_rows['NCAAF_RV2_System_Summary']='—'
            audit['miner']='PASS_SHADOW_CROSS_VERSION' if cross_version_shadow else 'PASS'
        else:audit['miner']='REPORT_NOT_READY:'+audit['miner_report_status']
    except Exception as exc:
        audit['miner']='ERROR:'+type(exc).__name__+':'+str(exc)[:130]
        logging.exception('[NCAAF-V55-LIVE-BRAIN-CALC] stage=MINER')
    # We KNOW the time when these signals were evaluated. Do not backdate their
    # observation to the bookmaker's earlier quote timestamp.
    evaluated_at=_timestamp(now or _utcnow())
    quote_rows['Snapshot_Timestamp']=evaluated_at
    quote_rows['V55_Live_Computed_On_Current_Quote']=True
    for c,k in (('BigAl_Active_Text','named_big_al_rows'),
                ('Pathi_Active_Text','named_pathi_rows'),
                ('NCAAF_RV2_Research_System_Summary','named_miner_rows')):
        if c in quote_rows:
            v=quote_rows[c].fillna('').astype(str).str.strip()
            audit[k]=int((~v.isin(('', '—','nan','None','NOT_PUBLISHED'))).sum())
    if 'NCAAF_RV22_Miner_Votes' in quote_rows:
        audit['miner_vote_rows']=sum(len(_v55_parse_structured_votes(v)) for v in quote_rows['NCAAF_RV22_Miner_Votes'])
    if 'NCAAF_RV22_Miner_Research_Votes' in quote_rows:
        audit['miner_shadow_vote_rows']=sum(len(_v55_parse_structured_votes(v)) for v in quote_rows['NCAAF_RV22_Miner_Research_Votes'])
    audit['elapsed_seconds']=round(time.monotonic()-t0,2)
    audit['status']='PASS_LIVE_SYSTEM_EVALUATION' if audit['big_al_pathi']=='PASS' or audit['miner'].startswith('PASS') else 'NO_EVALUATOR_COMPLETED'
    return quote_rows,audit


def _v55_live_quote_time_eligible(live_rows, quote_time, now, *, max_quote_age=None):
    """Allow post-quote live evaluation ONLY if its original price is recent.

    Original pre-quote archived signals continue under the legacy as-of rule.
    This guard prevents re-timestamping an old quote to invent betting authority.
    """
    import pandas as pd
    if max_quote_age is None:
        max_quote_age=pd.Timedelta(minutes=15)
    obs=pd.to_datetime(live_rows['Snapshot_Timestamp'],utc=True,errors='coerce')
    original=pd.to_datetime(live_rows.get('V55_Original_Quote_Timestamp',pd.Series(index=live_rows.index,dtype='object')),utc=True,errors='coerce')
    marked=live_rows.get('V55_Live_Computed_On_Current_Quote',pd.Series(False,index=live_rows.index)).fillna(False).eq(True)
    return (marked & original.notna() & original.le(quote_time)
            &(quote_time-original).le(pd.Timedelta(minutes=15))
            &((now-quote_time)<=max_quote_age)
            &obs.ge(quote_time)&obs.le(now)
            &(now-obs).le(pd.Timedelta(minutes=5)))

def bridge_weekly_prices(weekly, audit, *, bq_client, log_func=None, storage_client=None, bucket_name=None):
    """Enforce one backend price authority for both weekly and market refresh."""
    import json
    import pandas as pd
    log = log_func or logging.info
    # Never rewrite a rejected model's provenance into a seeming clean audit.
    if audit.get("production_v1_probabilities_used") is True or audit.get("v55_bet_authority",0)!=0:
        raise RuntimeError("V55_UNTRUSTED_SOURCE_PROVENANCE_OR_BET_AUTHORITY")
    try:
        market = read_scanner_quotes(bq_client)
    except Exception as exc:
        # Failure is visible, and the output is model-only. No old prices survive.
        market = pd.DataFrame()
        error = f"{type(exc).__name__}:{str(exc)[:180]}"
    else:
        error = None
    out, diag = attach_verified_backend_quotes(weekly, market)
    if error:
        diag["backend_read_error"] = error
        diag["status"] = "BACKEND_QUERY_ERROR_FAIL_CLOSED"
    updated = dict(audit)
    # Preserve the model provenance contract. The join stage has its OWN status;
    # replacing audit['status'] with PASS would block publication entirely.
    updated.update({k: v for k, v in diag.items() if k != "status"})
    updated["market_price_join_status"] = diag["status"]
    # Legacy model audit no_market_match was computed before the verified
    # backend bridge. Publish a consistent, horizon-scoped market coverage count.
    updated["no_market_match"] = int(diag["unmatched_forecast_rows"])
    updated["outside_pricing_window_forecast_rows"] = max(
        0,int(diag["core_forecast_rows"])-int(diag["upcoming_forecast_rows"]))
    updated["status"] = audit.get("status")
    updated["v55_bet_authority"] = 0
    updated["price_authority"] = "SHARP_SCANNER_BIGQUERY_ONLY"
    updated["price_join_semantics"] = "FRESH_QUOTE_MATCH_PLUS_INDEPENDENT_RESEARCH_ONLY"
    # Model is unchanged. Calculate both spread sides entirely on the backend
    # and attach qualified evidence only when independently sourced and vetted.
    calibration, cal_problem = read_v55_oos_calibration()
    out, research = evaluate_v55_spread_research(out,calibration=calibration)
    if cal_problem:
        research["calibration_unavailable_reason"] = cal_problem
    live_system_rows,live_system_audit=_v55_evaluate_existing_live_systems(
        out,market,bq_client=bq_client,storage_client=storage_client,
        bucket_name=bucket_name)
    updated['v55_live_system_evaluation']=live_system_audit
    # Shared enriched feed: raw overlays are display-only; ONLY a separately
    # authenticated, research-registry-matched directional vote can count.
    other_registry, other_registry_problem = read_v55_long_history_brain_registry(
        storage_client=storage_client,bucket_name=bucket_name)
    # NCAAF_V55_CERTIFIED_HANDOFF_20261104: retains ORIGINAL frozen OOS validator; never promotes shadow triggers.
    from ncaaf_v55_certified_evidence_handoff import connect_independent_registry
    other_registry, other_registry_problem, _v55_independent_delivery = connect_independent_registry(
        other_registry, other_registry_problem,
        validator=_v55_validate_long_history_brain_registry,
        storage_client=storage_client, bucket_name=bucket_name)
    updated['v55_certified_independent_delivery'] = _v55_independent_delivery
    overlay_frame, overlay_source_status = _v55_read_enriched_pregame_overlays(
        bq_client,qualified_brain_registry=other_registry)
    # Independently published live Miner identifiers are merged for RAW display
    # only. They are never used by the qualified vote extractor, which continues
    # to require real quote/price/provenance and the frozen research registry.
    miner_display_frame, miner_display_status = _v55_read_headless_miner_system_snapshot(
        storage_client=storage_client,bucket_name=bucket_name)
    display_frames=[x for x in (live_system_rows,overlay_frame,miner_display_frame)
                    if isinstance(x,pd.DataFrame) and not x.empty]
    raw_display_frame=(pd.concat(display_frames,ignore_index=True,sort=False)
                       if display_frames else pd.DataFrame())
    out, raw_overlays = attach_v55_raw_pregame_overlays(
        out,raw_display_frame,source_status=overlay_source_status)
    raw_overlays['headless_miner_snapshot_status']=miner_display_status
    raw_overlays['headless_miner_snapshot_rows']=len(miner_display_frame)
    updated["v55_raw_overlay_audit"] = raw_overlays
    explicit_events, evidence_problem = read_v55_qualified_evidence(bq_client)
    registry, registry_problem = read_v55_research_miner_registry(
        storage_client=storage_client,bucket_name=bucket_name)
    # NCAAF_V55_CERTIFIED_HANDOFF_20261104: only fresh full-history certified mechanisms may vote.
    from ncaaf_v55_certified_evidence_handoff import connect_miner_registry
    registry, registry_problem, _v55_miner_delivery = connect_miner_registry(
        registry, registry_problem, storage_client=storage_client,
        bucket_name=bucket_name)
    updated['v55_certified_miner_delivery'] = _v55_miner_delivery
    # Original legacy Miner evaluator already produces the correct validated
    # mechanism IDs. Its GCS handoff is admitted only when ORIGINAL book, line,
    # observation timestamp, and pregame provenance are intact.
    miner_authority_rows=(pd.concat([overlay_frame,live_system_rows],ignore_index=True,sort=False)
        if not live_system_rows.empty else overlay_frame)
    if isinstance(miner_display_frame,pd.DataFrame) and not miner_display_frame.empty:
        checked=miner_display_frame.loc[
            miner_display_frame.get('V55_Original_Quote_Provenance_Verified',
                pd.Series(False,index=miner_display_frame.index)).eq(True)]
        if not checked.empty:
            miner_authority_rows=pd.concat([miner_authority_rows,checked],ignore_index=True,sort=False)
    # Two-sided candidate discovery uses the original, verified matched-home/
    # away backend quotes; the legacy single-side authority routine is intact.
    # A verified opposite-side brain signal is no longer discarded merely
    # because CORE leaned to the other team.
    from ncaaf_v55_any_brain_candidates import build_two_sided_scan
    try:
        brain_scan_sides = build_two_sided_scan(out)
        brain_scan_input = pd.concat([out,brain_scan_sides],ignore_index=True,sort=False)
        brain_scan_build_status = 'PASS'
    except Exception as exc:
        brain_scan_sides = pd.DataFrame()
        brain_scan_input = out
        brain_scan_build_status = 'FAIL_CLOSED_'+type(exc).__name__
        log('[NCAAF-V55-ANY-BRAIN-SCAN-BUILD-ERROR] '+type(exc).__name__)
    miner_events, miner_audit = derive_v55_miner_qualified_events(
        brain_scan_input,miner_authority_rows,registry)
    miner_audit['direct_runtime_rows']=len(live_system_rows)
    miner_audit['original_snapshot_provenance_rows']=max(0,len(miner_authority_rows)-len(overlay_frame)-len(live_system_rows))
    other_authority_rows=(pd.concat([overlay_frame,live_system_rows],ignore_index=True,sort=False)
        if not live_system_rows.empty else overlay_frame)
    other_events, other_audit = derive_v55_other_qualified_events(
        brain_scan_input,other_authority_rows,other_registry)
    # Externally ingested evidence rows are admissible only if backed by a
    # matching frozen rule. String statuses in a live table are not a certificate.
    vetted_explicit, explicit_gate = validate_v55_external_qualified_events(
        explicit_events,other_registry)
    event_frames=[x for x in (vetted_explicit,miner_events,other_events)
                  if isinstance(x,pd.DataFrame) and not x.empty]
    combined_events=pd.concat(event_frames,ignore_index=True) if event_frames else None
    # V7: attach actual frozen OOS sample/rate from the ALREADY verified registry.
    # Never trust n/rate claimed by a live vote or a descriptive overlay.
    if isinstance(combined_events,pd.DataFrame) and not combined_events.empty:
        independent_rules=(other_registry or {}).get('rules',{}) if isinstance(other_registry,dict) else {}
        miner_rules=(registry or {}).get('mechanisms',{}) if isinstance(registry,dict) else {}
        def _v7_registry_metric(event):
            fam=str(event.get('Source_Family') or '').upper()
            sid=str(event.get('Signal_Family') or '')
            found=independent_rules.get((fam,sid))
            if found is None and fam in ('SYSTEM_MINER','PREDICTION_TRACKER'):
                found=miner_rules.get(sid)
            if found is None:return (None,None,False)
            n=_price(found.get('n'));rate=_price(found.get('rate'))
            if n is None or rate is None or n<60 or not 0.50<=rate<=1.0:
                return (None,None,False)
            return (int(n),float(rate),True)
        _v7_metrics=combined_events.apply(_v7_registry_metric,axis=1)
        combined_events=combined_events.copy()
        combined_events['V7_Historical_N']=[x[0] for x in _v7_metrics]
        combined_events['V7_Historical_Rate']=[x[1] for x in _v7_metrics]
        combined_events['V7_Historical_Verified']=[x[2] for x in _v7_metrics]
    out, brain = attach_v55_qualified_evidence(out,combined_events)
    # Display labels come from the SAME frozen Miner research registry that
    # qualified each event. Keep original mechanism IDs in the evidence JSON
    # and in the system-ID field; never manufacture votes from friendly names.
    out = _v55_annotate_miner_rule_names(out, registry)
    brain['miner_registry_status']=registry_problem or 'PASS'
    brain['miner_live_bridge']=miner_audit
    brain['other_brain_registry_status']=other_registry_problem or 'PASS'
    brain['long_history_other_brain_bridge']=other_audit
    brain['external_evidence_gate']=explicit_gate
    brain['long_history_reference']='2013-2025; pre-2026 independent evidence only'
    if evidence_problem:
        brain["additional_evidence_table_status"] = evidence_problem
    updated.update({k:v for k,v in research.items() if k!="status"})
    updated["research_decision_status"]=research["status"]
    updated.update(brain)
    # The original model source audit is immutable: price/research statuses
    # must never replace it with a generic PASS marker.
    # Governance handoff is independent of the model's immutable, shadow-only
    # training audit. Only the published V5.5 decision policy can grant bets.
    # V55_UNIFIED_NOV4_HANDOFF_R2
    # Use existing NOV4 brain_scan_input validators unchanged. Do not add a second Miner evaluation.
    from ncaaf_v55_unified_authority import load_gcs_artifacts, evaluate_v55_unified
    _unified_miner = None
    _unified_cert = None
    _unified_artifact_hold = None
    try:
        _unified_storage = storage_client
        if _unified_storage is None:
            from google.cloud import storage as _unified_storage_mod
            _unified_storage = _unified_storage_mod.Client()
        _unified_miner, _unified_cert = load_gcs_artifacts(
            _unified_storage, bucket_name or os.getenv('MODEL_BUCKET','sharp-models'))
    except Exception as _unified_exc:
        # Missing pinned research must not be invented or kill the entire PRICE board.
        # With no certified file, the unified engine can publish candidates but no bets.
        _unified_artifact_hold = type(_unified_exc).__name__ + ':' + str(_unified_exc)[:180]
    # Candidate origination is game-side evidence discovery only. It cannot
    # mutate owner betting authority, model probabilities, or staking amounts.
    # Live Miner vote rows are research observations, NOT frozen OOS authority.
    from ncaaf_v55_shadow_signal_bridge import build_shadow_events
    try:
        shadow_events, shadow_bridge_audit = build_shadow_events(
            live_system_rows, brain_scan_sides)
    except Exception as exc:
        shadow_events = pd.DataFrame()
        shadow_bridge_audit = {'status':'FAIL_CLOSED_SHADOW_SOURCE',
                               'error':type(exc).__name__,'authority':0}
        log('[NCAAF-V55-SHADOW-SIGNAL-ERROR] '+type(exc).__name__)
    # Independent-source structured signals are research-only, never votes.
    from ncaaf_v55_other_shadow_signals import build_other_shadow_events
    try:
        # V55_PRODUCER_HANDOFF_V1: structure explicit per-family JSON payloads.
        # This stage is discovery only; original-quote verification happens below.
        from ncaaf_v55_producer_handoff import normalize_producer_signals
        # V55_LIVE_SOURCE_CONNECTORS_V1: real play-on-side producer signals.
        # No contextual feature or independent vote is granted betting authority.
        from ncaaf_v55_live_source_connectors import attach_live_source_signals
        source_live_rows, live_source_audit = attach_live_source_signals(live_system_rows)
        other_live_rows, producer_handoff_audit = normalize_producer_signals(source_live_rows)
        other_shadow_events, other_shadow_audit = build_other_shadow_events(
            other_live_rows, brain_scan_sides)
        other_shadow_audit['producer_handoff'] = producer_handoff_audit
        other_shadow_audit['live_source_connectors'] = live_source_audit
    except Exception as exc:
        other_shadow_events = pd.DataFrame()
        other_shadow_audit = {'status':'FAIL_CLOSED_OTHER_BRAIN_SHADOW',
                              'error':type(exc).__name__, 'authority':0}
        log('[NCAAF-V55-OTHER-SHADOW-ERROR] '+type(exc).__name__)
    shadow_all_frames=[x for x in (shadow_events,other_shadow_events)
                       if isinstance(x,pd.DataFrame) and not x.empty]
    combined_shadow_events=(pd.concat(shadow_all_frames,ignore_index=True,sort=False)
                            if shadow_all_frames else pd.DataFrame())
    # The other-source producers have ALREADY verified their original quote,
    # game and signal clock. Normalize as research-only input; the common
    # decision engine rechecks current book, price, side, and observation time.
    from ncaaf_v55_unified_authority import normalize_prospective_shadow_events
    _unified_shadow_events = normalize_prospective_shadow_events(combined_shadow_events)
    _unified_frames = []
    if isinstance(combined_events, pd.DataFrame) and not combined_events.empty:
        # Vetted explicit events + exact registry-matched Miner/other events already
        # passed the EXISTING V5.5 pregame/frozen-rule check above.
        _unified_verified_events = combined_events.copy()
        _unified_verified_events['Registry_Verified'] = True
        _unified_frames.append(_unified_verified_events)
    if isinstance(explicit_events, pd.DataFrame) and not explicit_events.empty:
        _unified_unqualified_events = explicit_events.copy()
        _unified_unqualified_events['Registry_Verified'] = False
        _unified_frames.append(_unified_unqualified_events)
    if not _unified_shadow_events.empty:
        _unified_frames.append(_unified_shadow_events)
    _unified_events = pd.concat(_unified_frames, ignore_index=True, sort=False) if _unified_frames else None
    out, policy = evaluate_v55_unified(
        out, _unified_events, miner_library=_unified_miner,
        certification=_unified_cert, live_feature_rows=live_system_rows)
    policy['v55_unified_artifact_hold'] = _unified_artifact_hold
    updated.update(policy)
    # Compatibility fields and the detail audit are a lossless PROJECTION of
    # the one already-published unified decision/evidence record. Never run a
    # second candidate selector with a different evidence feed.
    from ncaaf_v55_any_brain_candidates import project_unified_candidates
    out, any_brain_audit = project_unified_candidates(out)
    any_brain_audit['two_sided_scan_build'] = brain_scan_build_status

    # Any-Brain handoff observability. Research-only; never changes authority.
    def _ab_event_count(frame):
        return int(len(frame)) if isinstance(frame, pd.DataFrame) else 0

    handoff = {
        'two_sided_scan_rows': _ab_event_count(brain_scan_sides),
        'miner_qualified_event_rows': _ab_event_count(miner_events),
        'other_qualified_event_rows': _ab_event_count(other_events),
        'external_event_rows': _ab_event_count(explicit_events),
        'vetted_external_event_rows': _ab_event_count(vetted_explicit),
        'combined_qualified_event_rows': _ab_event_count(combined_events),
        'vetted_two_sided_rows': (
            _ab_event_count(qualified_two_sides)
            if 'qualified_two_sides' in locals() else 0
        ),
        'vetted_two_sided_confirmations': (
            int(pd.to_numeric(
                qualified_two_sides.get('Confirm_Count',
                    pd.Series(dtype=float)),
                errors='coerce'
            ).fillna(0).gt(0).sum())
            if 'qualified_two_sides' in locals()
            else 0
        ),
        'miner_bridge_status': miner_audit.get('status'),
        'miner_vote_rejections': miner_audit.get('vote_rejections', {}),
        'other_bridge_status': other_audit.get('status'),
        'external_gate_status': explicit_gate.get('status')
            if isinstance(explicit_gate, dict) else str(explicit_gate),
        'live_evaluator_status': live_system_audit.get('status'),
        'live_big_al_pathi_status': live_system_audit.get('big_al_pathi'),
        'research_only_live_signal_bridge': 'CONNECTED_TO_UNIFIED_ENGINE',
        'bet_authority_changed': False,
    }

    updated['v55_any_brain_handoff_diagnostics'] = handoff
    log('[NCAAF-V55-ANY-BRAIN-HANDOFF] ' +
        json.dumps(handoff, sort_keys=True, default=str))

    updated['v55_any_brain_shadow_bridge'] = shadow_bridge_audit
    updated['v55_other_brain_shadow_bridge'] = other_shadow_audit
    log('[NCAAF-V55-OTHER-SHADOW-HANDOFF] '+json.dumps(other_shadow_audit,sort_keys=True,default=str))
    updated['v55_any_brain_candidate_discovery']=any_brain_audit
    log('[NCAAF-V55-ANY-BRAIN-DISCOVERY] '+json.dumps(any_brain_audit,sort_keys=True))
    # V7 independently shops existing backend bookmaker quotes. The V5.5
    # authorized price and policy are IMMUTABLE at this stage.
    try:
        out, rec_audit = attach_v7_recreational_same_line_quotes(out,market)
    except Exception as exc:
        rec_audit={'status':'FAIL_CLOSED_RECREATIONAL_PRICE_SHOP',
                   'error':type(exc).__name__}
        log('[NCAAF-V7-REC-SHOP-ERROR] '+type(exc).__name__)
    updated['v7_recreational_pricing']=rec_audit
    # Distinguish actual attested live mechanisms from raw descriptive data.
    # 2,546 historical V6.5 hypotheses are NOT implicitly executable triggers.
    sources={}
    system_ids=set()
    for raw in out.get('V55_Qualified_Evidence_Detail_JSON',pd.Series(dtype=object)).dropna():
        try:items=json.loads(raw)
        except (ValueError,TypeError):continue
        if not isinstance(items,list):continue
        for e in items:
            if not isinstance(e,dict) or e.get('historical_source') not in ('FROZEN_V55_REGISTRY_MATCH','VALIDATED_PREGAME_BETTING_EDGE'):continue
            fam=str(e.get('source') or '').upper()
            sid=str(e.get('system_id') or '')
            if not fam or not sid:continue
            system_ids.add((fam,sid));sources[fam]=sources.get(fam,0)+1
    coverage={'verified_live_system_ids':len(system_ids),
         'verified_ids_by_family':{k:sum(1 for f,_ in system_ids if f==k)
                                   for k in sorted(sources)},
         'verified_firings_by_family':sources,
         'miner_registry_mechanisms':len((registry or {}).get('mechanisms',{})),
         'other_brain_registry_rules':len((other_registry or {}).get('rules',{})),
         'other_registry_status':other_registry_problem or 'PASS',
         'other_live_match_status':other_audit.get('status'),
         'raw_bigal_rows':int(out.get('V55_Raw_BigAl',pd.Series(dtype=object)).fillna('').astype(str).str.contains('SPREAD ENHANCER',case=False,regex=False).sum()),
         'raw_pathi_rows':int(out.get('V55_Raw_Pathi',pd.Series(dtype=object)).fillna('').astype(str).str.contains('FOOTBALL RESEARCH CONTEXT',case=False,regex=False).sum()),
         'research_v65_candidates_are_not_live_verified':True,
         'v7_side_scope':'V7_LEGACY_SELECTED_SIDE__V55_ANY_BRAIN_TWO_SIDED_CANDIDATES_SEPARATE'}
    coverage['status']=('MULTI_SOURCE_ACTIVE' if len(sources)>1
          else 'SINGLE_SOURCE_LIVE_REGISTRY_COVERAGE' if sources
          else 'ZERO_ATTESTED_LIVE_EVIDENCE')
    updated['v7_live_brain_coverage']=coverage
    # V7 cannot block established V55 quote publication or mutate V55 stake
    # authority if the new PROSPECTIVE SHADOW selector encounters bad inputs.
    try:
        out, v7_shadow = apply_v7_prospective_shadow_policy(out)
    except Exception as exc:
        v7_shadow={'policy':V7_SHADOW_POLICY_ID,'status':'FAIL_CLOSED_V7_SHADOW_EXCEPTION',
                   'error':type(exc).__name__,'bet_authority':0}
        out['V7_Shadow_Decision']='SHADOW_UNAVAILABLE'
        out['V7_Bet_Authority']=0
        log('[NCAAF-V7-PROSPECTIVE-SHADOW-ERROR] ' + type(exc).__name__)
    updated['v7_prospective_shadow'] = v7_shadow
    log('[NCAAF-V7-PROSPECTIVE-SHADOW] ' + json.dumps(v7_shadow,sort_keys=True))
    updated["status"]=audit["status"]
    updated["price_join_semantics"] = "FRESH_QUOTES_V55_OWNER_DIRECTED_DECISION"
    log("[NCAAF-V55-LIVE-SYSTEM-EVALUATION] " + json.dumps(live_system_audit,sort_keys=True))
    log("[NCAAF-V55-BACKEND-PRICE-BRIDGE] " + json.dumps(diag,sort_keys=True))
    log("[NCAAF-V55-RESEARCH-SIDE-EV] " + json.dumps(research,sort_keys=True))
    log("[NCAAF-V55-INDEPENDENT-BRAIN-EVIDENCE] " + json.dumps(brain,sort_keys=True))
    log("[NCAAF-V55-RAW-OVERLAYS] " + json.dumps(raw_overlays,sort_keys=True))
    log("[NCAAF-V55-OWNER-AUTHORITY] " + json.dumps(policy,sort_keys=True))
    return out, updated


# ----- V5.5 independent spread research; NEVER betting authority -----

VALID_BRAIN_FAMILIES = ("STAT", "BIG_AL", "PATHI", "SYSTEM_MINER", "PREDICTION_TRACKER")


def _normal_cdf(z):
    """Normal approximation from the V5.5 *own* residual SD, not V1."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _american_net(decimal_american):
    v=_price(decimal_american)
    if v is None or not _valid_american(v):
        return None
    return v/100.0 if v>=100 else 100.0/abs(v)


def _validate_oos_calibration(bundle):
    """Fail closed: a residual SD fitted on 2013-25 is NOT OOS calibration.

    Only a separately certified chronological, held-out V5.5 validation bundle
    may be used in the calibrated fields. No fitting occurs during repricing.
    """
    if not isinstance(bundle,dict):
        return None
    if bundle.get("status")!="PASS_OOS_LOCKED" or bundle.get("core_model")!="NONLINEAR_HGB":
        return None
    if bundle.get("validation_method")!="CHRONOLOGICAL_OUT_OF_FOLD":
        return None
    if bundle.get("model_source")!="CFBD_ONLY_V55":
        return None
    if bundle.get("production_v1_probabilities_used") is not False:
        return None
    n=_price(bundle.get("validated_games"))
    if n is None or n<500 or n!=int(n):
        return None
    if not re.fullmatch(r"[0-9a-f]{64}",str(bundle.get("oof_predictions_sha256") or "")):
        return None
    if not re.fullmatch(r"[0-9a-f]{64}",str(bundle.get("artifact_sha256") or "")):
        return None
    brier=_price(bundle.get("brier_score"))
    ece=_price(bundle.get("ece"))
    if brier is None or not 0<brier<0.25 or ece is None or not 0<=ece<=0.05:
        return None
    scale=_price(bundle.get("residual_scale"))
    bias=_price(bundle.get("margin_bias"))
    if scale is None or not 5<=scale<=35 or bias is None or abs(bias)>10:
        return None
    train_cutoff=_timestamp(bundle.get("calibration_qualified_at_utc"))
    if str(train_cutoff) == 'NaT' or train_cutoff.year>2025:
        return None
    return {"residual_scale":scale,"margin_bias":bias,
            "calibration_id":str(bundle.get("calibration_id") or "")[:128]}


def read_v55_oos_calibration():
    """Optional immutable GCS calibration *artifact*; never learn from live bets.

    The canonical 2013-25 research artifact is not present in this supplied
    source tree. No artifact is silently generated or treated as validated.
    """
    uri=os.getenv("NCAAF_V55_OOS_CALIBRATION_GCS_URI","").strip()
    if not uri:
        return None,"NO_INDEPENDENT_OOS_CALIBRATION_ARTIFACT_CONFIGURED"
    if not uri.startswith("gs://") or "/" not in uri[5:]:
        return None,"INVALID_CALIBRATION_GCS_URI"
    try:
        from google.cloud import storage
        bucket,key=uri[5:].split("/",1)
        raw=storage.Client().bucket(bucket).blob(key).download_as_bytes()
        if len(raw)>200_000:
            return None,"OVERSIZED_CALIBRATION_ARTIFACT"
        b=json.loads(raw)
        candidate=_validate_oos_calibration(b)
        return (candidate,None) if candidate else (None,"OOS_CALIBRATION_CONTRACT_REJECTED")
    except Exception as exc:
        return None,"CALIBRATION_ACCESS_ERROR:"+type(exc).__name__


def evaluate_v55_spread_research(frame, *, calibration=None):
    """Backend-only paired spread comparison, shadow-only with explicit provenance.

    V55_Raw_* is a NORMAL RESIDUAL APPROXIMATION, NOT a calibrated probability.
    CORE_Cover_Probability/CORE_EV are published ONLY with vetted OOS calibration.
    No decision or model field ever changes bet authority or production V1.
    """
    import pandas as pd
    out=frame.copy()
    fields=("V55_Research_Lean_Team","V55_Research_Selected_Team",
            "V55_Research_Selected_Side","V55_Research_Decision",
            "V55_Raw_Cover_Prob","V55_Raw_EV","V55_Raw_Edge",
            "V55_Home_Raw_Prob","V55_Away_Raw_Prob",
            "V55_Home_Raw_EV","V55_Away_Raw_EV",
            "V55_Probability_State","V55_Calibration_Id")
    for key in fields:
        out[key]=None
    # Never carry earlier model's unverified probability or selected wager into
    # this backend-only market refresh. Every row is recomputed or withheld.
    for key in ("CORE_Cover_Probability","CORE_Edge","CORE_EV","Selected_Team",
                "Current_Spread","Odds_American","CORE_Project_Cover_Points"):
        out[key]=None
    audited_calibration=_validate_oos_calibration(calibration)
    stats={"status":"PASS_RESEARCH_SHADOW","paired_quotes":0,
           "raw_side_estimates":0,"positive_raw_ev_leans":0,
           "selected_research_sides":0,"oos_calibrated":0,
           "calibration_state":"LOCKED_OOS" if audited_calibration else "UNAVAILABLE_UNCALIBRATED",
           "core_refit":False,"v55_bet_authority":0,"production_v1_probabilities_used":False}
    for i,r in out.iterrows():
        if not str(r.get("Quote_State") or "").startswith("FRESH_"):
            out.at[i,"V55_Research_Decision"]="NO_VERIFIED_QUOTE"
            out.at[i,"V55_Probability_State"]="NOT_EVALUABLE_NO_QUOTE"
            continue
        home_line=_price(r.get("Backend_Home_Spread"))
        away_line=_price(r.get("Backend_Away_Spread"))
        home_odds=_american_net(r.get("Backend_Home_Odds_American"))
        away_odds=_american_net(r.get("Backend_Away_Odds_American"))
        if any(v is None for v in (home_line,away_line,home_odds,away_odds)):
            out.at[i,"V55_Research_Decision"]="NO_VERIFIED_TWO_SIDED_QUOTE"
            continue
        if abs(home_line+away_line)>0.01:
            out.at[i,"V55_Research_Decision"]="INCONSISTENT_SIDES"
            continue
        stats["paired_quotes"]+=1
        mu=_price(r.get("CORE_Projected_Home_Margin"))
        sigma=_price(r.get("CORE_Residual_SD"))
        hname=str(r.get("Home") or "").strip()
        aname=str(r.get("Away") or "").strip()
        if not hname or not aname:
            matchup=str(r.get("Matchup") or "")
            m=re.match(r"^(.+?)\s+@\s+(.+)$",matchup)
            if m: aname,hname=m.group(1),m.group(2)
        if mu is None or sigma is None or not 4<=sigma<=50 or not hname or not aname:
            out.at[i,"V55_Research_Decision"]="CORE_DISTRIBUTION_OR_IDENTITY_NOT_VERIFIED"
            out.at[i,"V55_Probability_State"]="NOT_EVALUABLE_MISSING_SD"
            continue
        if str(r.get("CORE_Model"))!="NONLINEAR_HGB":
            out.at[i,"V55_Research_Decision"]="UNVERIFIED_CORE_MODEL"
            continue
        # Continuous normal assumption: push probability is not estimated.
        hp=_normal_cdf((mu+home_line)/sigma)
        ap=1-hp
        hev=hp*home_odds-(1-hp)
        aev=ap*away_odds-(1-ap)
        out.at[i,"V55_Home_Raw_Prob"]=hp
        out.at[i,"V55_Away_Raw_Prob"]=ap
        out.at[i,"V55_Home_Raw_EV"]=hev
        out.at[i,"V55_Away_Raw_EV"]=aev
        out.at[i,"V55_Probability_State"]="UNVALIDATED_NORMAL_RESIDUAL_APPROXIMATION"
        choose_home=(hev>=aev)
        side=hname if choose_home else aname
        p=hp if choose_home else ap
        ev=hev if choose_home else aev
        spread=home_line if choose_home else away_line
        odds=_price(r.get("Backend_Home_Odds_American" if choose_home else "Backend_Away_Odds_American"))
        out.at[i,"V55_Research_Lean_Team"]=side
        out.at[i,"V55_Raw_Cover_Prob"]=p
        out.at[i,"V55_Raw_EV"]=ev
        out.at[i,"V55_Raw_Edge"]=p-(1/(1+(home_odds if choose_home else away_odds)))
        stats["raw_side_estimates"]+=1
        if ev>0:
            stats["positive_raw_ev_leans"]+=1
        # These side/price fields are research decisions, not actionable bets.
        if ev<=0:
            out.at[i,"V55_Research_Decision"]="MODEL_ONLY__NO_POSITIVE_RAW_EV"
            out.at[i,"V55_Research_Priority"]="MATCHED_QUOTE__MODEL_ONLY"
            continue
        out.at[i,"Selected_Team"]=side
        out.at[i,"V55_Research_Selected_Team"]=side
        out.at[i,"Quote_State"]="FRESH_TWO_SIDED_BACKEND_PRICE_RESEARCH_SIDE"
        out.at[i,"V55_Research_Selected_Side"]="HOME" if choose_home else "AWAY"
        out.at[i,"Current_Spread"]=spread
        out.at[i,"Odds_American"]=odds
        out.at[i,"Book"]=r.get("Backend_Quote_Book")
        out.at[i,"CORE_Project_Cover_Points"]=(mu+home_line if choose_home else -mu+away_line)
        out.at[i,"V55_Research_Decision"]="UNVALIDATED_NORMAL_MODEL_LEAN_ONLY"
        out.at[i,"V55_Research_Priority"]="RAW_MODEL_RESEARCH_LEAN__NO_BET_AUTHORITY"
        stats["selected_research_sides"]+=1
        # Independent OOS validation is a required separate input. The weekly
        # run's retrospective residual SD is NOT sufficient to populate CORE_*.
        if audited_calibration:
            z=((mu-audited_calibration["margin_bias"])+home_line)/audited_calibration["residual_scale"]
            cal_p=_normal_cdf(z)
            if not choose_home: cal_p=1-cal_p
            net=home_odds if choose_home else away_odds
            out.at[i,"CORE_Cover_Probability"]=cal_p
            out.at[i,"CORE_Edge"]=cal_p-1/(1+net)
            out.at[i,"CORE_EV"]=cal_p*net-(1-cal_p)
            out.at[i,"V55_Probability_State"]="INDEPENDENT_CHRONOLOGICAL_OOS_RESIDUAL_CALIBRATION"
            out.at[i,"V55_Calibration_Id"]=audited_calibration["calibration_id"]
            out.at[i,"V55_Research_Decision"]="CALIBRATED_RESEARCH_ONLY_NO_BET_AUTHORITY"
            stats["oos_calibrated"]+=1
    # No-pick diagnostics distinguish healthy matched markets from actual
    # missing CORE distributions or no-positive-EV outcomes. Never synthesize
    # a side merely to make the main table nonblank.
    matched=out.get('Quote_State',pd.Series('',index=out.index)).fillna('').astype(str).str.startswith('FRESH_TWO_SIDED_')
    unselected=matched & out.get('V55_Research_Selected_Side',pd.Series(index=out.index,dtype='object')).isna()
    stats['priced_games_without_core_selection']=int(unselected.sum())
    stats['no_pick_reason_counts']=(out.loc[unselected,'V55_Research_Decision'].fillna('NOT_REPORTED')
                                    .value_counts().to_dict())
    stats['no_pick_matchups']=[{'matchup':str(r.get('Matchup') or ''),
                                'reason':str(r.get('V55_Research_Decision') or 'NOT_REPORTED')}
                               for _,r in out.loc[unselected].head(25).iterrows()]
    out["V55_Bet_Authority"]=0
    out["V55_Bet_Decision"]="RESEARCH_ONLY_NO_AUTHORITY"
    return out,stats



# ----- Historical frozen-system -> timestamped V5.5 game-side evidence bridge -----
V55_RESEARCH_MINER_REPORT_BLOB = "research/ncaaf/v2/current_report.json"
V55_RESEARCH_MINER_POLICY = "NCAAF_MINER_LIVE_AUTHORITY_V2_20_SOURCE_NEUTRAL_STRONG_VALIDATED_20261007"
V55_RESEARCH_MINER_SUPPORTED_POLICIES = frozenset((
    V55_RESEARCH_MINER_POLICY,
    'NCAAF_MINER_LIVE_AUTHORITY_V2_21_HISTORICAL_DEEP_QUALIFICATION_20261028',
))


def read_v55_research_miner_registry(*, storage_client=None, bucket_name=None):
    """Read the immutable pre-2026 qualification *criteria* from the research report.

    The report may have been published in 2026; its discovery/confirmation
    seasons must be <=2025. No 2026 ATS/game outcome is permitted to qualify a
    system. This bridge never executes researcher pickle payloads.
    """
    try:
        if storage_client is None:
            from google.cloud import storage
            storage_client=storage.Client()
        client=storage_client
        bucket=bucket_name or os.getenv('MODEL_BUCKET','sharp-models')
        blob=client.bucket(bucket).blob(V55_RESEARCH_MINER_REPORT_BLOB)
        raw=blob.download_as_bytes()
        report=json.loads(raw)
        if not isinstance(report,dict):return None,'RESEARCH_REPORT_NOT_OBJECT'
        if report.get('status')!='NCAAF_RESEARCH_V2_COMPLETE':return None,'RESEARCH_REPORT_NOT_COMPLETE'
        if not str(report.get('source_tag') or '').startswith('ncaaf-research-v2.'):
            return None,'RESEARCH_REPORT_PROVENANCE_UNVERIFIED'
        if int(report.get('discovery_max_season',9999))>2023:return None,'DISCOVERY_NOT_FROZEN'
        if sorted(int(x) for x in report.get('confirmation_seasons',[]))!=[2024,2025]:return None,'CONFIRMATION_YEARS_NOT_FROZEN'
        frozen_policy=(report.get('miner_live_authority_policy') or {}).get('policy')
        if frozen_policy not in V55_RESEARCH_MINER_SUPPORTED_POLICIES:return None,'RESEARCH_POLICY_MISMATCH'
        if (report.get('miner_live_authority_policy') or {}).get('uses_2026_selection') is not False:return None,'2026_SELECTION_UNVERIFIED'
        created=_timestamp(report.get('created_utc'))
        if created is None or str(created)=='NaT':return None,'RESEARCH_REPORT_TIMESTAMP_MISSING'
        mechanisms={}
        for rec in (report.get('system_miner_v3') or {}).get('spreads',{}).get('mechanism_families',[]):
            mid=str(rec.get('mechanism_id') or '')
            cond=[str(c) for c in rec.get('representative_conditions') or []]
            if not mid or not cond or mid in mechanisms:continue
            if any(x.startswith(('CORE_OOF_','SPEC_','CFBD_WEATHER_')) for x in cond):continue
            # Match the original NCAAF _miner_live_authority_eligible contract:
            # a legacy contract hold is not automatically a demotion if the
            # exact previously frozen incumbent retained live eligibility.
            # A genuinely non-evaluable hold stays out, and all of the OOS,
            # disjointness, threshold, identity, and price checks still apply.
            _inc_status=str(rec.get('incumbent_revalidation_status') or '')
            if _inc_status=='HOLD_NOT_EVALUABLE':continue
            if (_inc_status=='LEGACY_CONTRACT_HOLD' and
                rec.get('incumbent_prior_live_authority_eligible',
                        rec.get('live_authority_eligible',False)) is not True):continue
            if rec.get('confirmation_pass') is not True or rec.get('live_authority_eligible') is not True:continue
            if rec.get('live_authority_policy')!=frozen_policy:continue
            if rec.get('split_audit',{}).get('disjoint') is not True:continue
            if int(rec.get('confirmation_n') or 0)<60 or float(rec.get('confirmation_rate') or 0)<0.53:continue
            if rec.get('meta_constituent_overlap_guard','PASS')!='PASS':continue
            if rec.get('market')!='spreads':continue
            mechanisms[mid]={
                'target':rec.get('direction'),
                'evidence_family_key':str(rec.get('evidence_family_key') or mid),
                'rule':' AND '.join(cond),
                'n':int(rec.get('confirmation_n')),
                'rate':float(rec.get('confirmation_rate')),
            }
        return {'mechanisms':mechanisms,'policy':frozen_policy,'created_utc':created,
                'report_sha256':hashlib.sha256(raw).hexdigest(),
                'uri':f'gs://{bucket}/{V55_RESEARCH_MINER_REPORT_BLOB}'},None
    except Exception as exc:
        return None,'RESEARCH_REGISTRY_READ_FAILED:'+type(exc).__name__


def _v55_parse_structured_votes(value):
    """Parse JSON/repeated-record vote fields without inferring votes from counts."""
    if isinstance(value,str):
        try:value=json.loads(value)
        except (TypeError,ValueError):return []
    if isinstance(value,tuple):value=list(value)
    if not isinstance(value,list) and hasattr(value,'tolist'):
        value=value.tolist()
    if not isinstance(value,list):return []
    cleaned=[]
    for v in value:
        if isinstance(v,dict):cleaned.append(v)
        elif hasattr(v,'as_py') and isinstance(v.as_py(),dict):cleaned.append(v.as_py())
    return cleaned


def derive_v55_miner_qualified_events(board, live_rows, registry, *, now=None):
    """Join frozen system IDs to live *directional* pregame triggers.

    The upstream live Miner must publish NCAAF_RV22_Miner_Votes. Never create
    confirmations from raw named text, Big Al ratings, counts, or historical
    system inventory alone. A trigger and its certified historical rule must
    both exist, and the report must predate the observed pregame signal.
    """
    import pandas as pd
    cols=('Game_ID','Game_Start_UTC','Source_Family','Signal_Family',
          'Evidence_Family_Key','Signal_Side','Observed_At_UTC',
          'Qualified_At_UTC','Qualification_Status','OOS_Status',
          'Direction_Verified','Provenance_Status')
    audit={'status':'NO_MINER_EVENTS','report_mechanisms':0,'live_source_rows':0,
           'structured_vote_rows':0,'matched_game_sides':0,'qualified_events':0,
           'source':'sharplogger.sharp_data.moves_with_features_merged',
           'distinct_games':0,'distinct_mechanisms':0,
           'qualified_support':0,'qualified_conflicts':0,'vote_rejections':{},
           'candidate_book_spread_pairs':0,'votes_considered':0}
    empty=pd.DataFrame(columns=cols)
    if not isinstance(registry,dict):
        audit['status']='RESEARCH_REGISTRY_UNAVAILABLE_FAIL_CLOSED';return empty,audit
    rules=registry.get('mechanisms') or {}
    audit['report_mechanisms']=len(rules)
    audit['research_registry_sha256']=registry.get('report_sha256')
    audit['research_registry_uri']=registry.get('uri')
    if not rules:
        audit['status']='NO_HISTORICALLY_QUALIFIED_SPREAD_MECHANISMS';return empty,audit
    if not isinstance(live_rows,pd.DataFrame) or live_rows.empty:
        audit['status']='NO_LIVE_SOURCE_ROWS';return empty,audit
    needed={'NCAAF_RV22_Miner_Votes','Game_Start','Home_Team_Norm',
            'Away_Team_Norm','Snapshot_Timestamp','Outcome','Value'}
    if 'NCAAF_RV22_Miner_Votes' not in live_rows.columns:
        audit['status']='STRUCTURED_LIVE_MINER_VOTES_NOT_PUBLISHED';return empty,audit
    if not needed.issubset(live_rows.columns):
        audit['status']='LIVE_MARKET_IDENTITY_OR_SPREAD_UNAVAILABLE';return empty,audit
    audit['live_source_rows']=len(live_rows)
    live=live_rows.copy()
    live['_kick']=pd.to_datetime(live['Game_Start'],utc=True,errors='coerce')
    live['_obs']=pd.to_datetime(live['Snapshot_Timestamp'],utc=True,errors='coerce')
    live['_home']=live['Home_Team_Norm'].map(_norm_team)
    live['_away']=live['Away_Team_Norm'].map(_norm_team)
    live['_side']=live['Outcome'].map(_norm_team)
    emit=[]
    report_time=_timestamp(registry['created_utc'])
    now=_timestamp(now or datetime.now(timezone.utc))
    if pd.isna(report_time) or report_time>now:
        audit['status']='REGISTRY_TIME_INVALID_OR_FUTURE';return empty,audit
    # One event per (game, mechanism, direction), retaining latest valid sighting.
    dedup={}
    def reject(reason):
        reasons=audit['vote_rejections']
        reasons[reason]=reasons.get(reason,0)+1
    for _,r in board.iterrows():
        selected=_norm_team(r.get('Selected_Team'))
        if not selected:continue
        (home,away),oriented=_matchup_teams(r)
        if not oriented or selected not in (home,away):continue
        quote=_timestamp(r.get('Backend_Quote_Timestamp'))
        kick=_timestamp(r.get('Game_Start_UTC'))
        if pd.isna(quote) or pd.isna(kick) or not quote<kick or not quote<=now:continue
        gid=str(r.get('Game_ID') or '')
        selected_spread=_price(r.get('Current_Spread'))
        if not gid or selected_spread is None:continue
        # An OOS-qualified mechanism can oppose CORE. Evaluate both sides of
        # the SAME book's paired event; do not discard the opposing team's rule.
        hits=live.loc[(live['_home']==home)&(live['_away']==away)
              &live['_side'].isin((home,away))
              &(live['_kick']-kick).abs().le(pd.Timedelta(minutes=KICKOFF_TOLERANCE_MINUTES))
              &live['_obs'].le(now)&live['_obs'].lt(kick)&live['_obs'].ge(report_time)
              &((live['_obs'].le(quote)&(quote-live['_obs']).le(pd.Timedelta(minutes=90)))
                |_v55_live_quote_time_eligible(live,quote,now))]
        # For the opposite side, the verified executable spread is negated.
        # Require exact book, side, and spread; never transpose a stale price.
        expected=hits['_side'].eq(selected).map({True:selected_spread,False:-selected_spread})
        hits=hits.loc[pd.to_numeric(hits['Value'],errors='coerce').sub(expected).abs().le(.001)]
        # The derived Miner rule may depend on market spread or role. Use the
        # EXACT sportsbook attached to the V5.5 selection, not another book.
        book=str(r.get('Backend_Quote_Book') or '').lower().strip()
        if book and ('Bookmaker' in hits or 'Book' in hits):
            b1=hits['Bookmaker'] if 'Bookmaker' in hits else pd.Series('',index=hits.index)
            b2=hits['Book'] if 'Book' in hits else pd.Series('',index=hits.index)
            hb=b1.fillna('').astype(str).str.lower().str.strip()
            hb=hb.mask(hb.isin(('','nan','none')),b2.fillna('').astype(str).str.lower().str.strip())
            hits=hits.loc[hb.eq(book)]
        if hits.empty:continue
        audit['candidate_book_spread_pairs']+=1
        audit['matched_game_sides']+=1
        for _,x in hits.iterrows():
            votes=_v55_parse_structured_votes(x['NCAAF_RV22_Miner_Votes'])
            audit['structured_vote_rows']+=len(votes)
            for v in votes:
                audit['votes_considered']+=1
                mid=str(v.get('family_id') or '')
                rule=rules.get(mid)
                if rule is None:reject('SYSTEM_ID_NOT_IN_FROZEN_REGISTRY');continue
                if str(v.get('source_type') or '').upper()!='MINER':reject('SOURCE_TYPE_NOT_MINER');continue
                if str(v.get('market') or '').lower()!='spreads':reject('NOT_SPREAD_MARKET');continue
                if v.get('live_authority_eligible') is not True:reject('LIVE_AUTHORITY_FALSE');continue
                if v.get('live_authority_policy')!=registry.get('policy'):reject('POLICY_VERSION_MISMATCH');continue
                if v.get('evidence_level')!='STRONG_VALIDATED':reject('NOT_STRONG_VALIDATED');continue
                if str(v.get('evidence_family_key') or '')!=rule['evidence_family_key']:reject('FAMILY_KEY_MISMATCH');continue
                if str(v.get('rule') or '')!=rule['rule']:reject('RULE_CONDITIONS_MISMATCH');continue
                try:
                    vote_n=int(v.get('confirmation_n') or 0)
                    vote_rate=float(v.get('confirmation_rate') or 0)
                except (TypeError,ValueError,OverflowError):reject('VOTE_SAMPLE_METRICS_INVALID');continue
                if vote_n!=rule['n']:reject('HOLDOUT_SAMPLE_COUNT_MISMATCH');continue
                if not math.isfinite(vote_rate) or abs(vote_rate-rule['rate'])>1e-8:reject('HOLDOUT_RATE_MISMATCH');continue
                target=_norm_team(v.get('target'))
                if target not in (home,away):reject('VOTE_TARGET_TEAM_MISMATCH');continue
                expected_target=home if rule['target']=='PLAY_ON' else away if rule['target']=='FADE' else None
                if expected_target is None or target!=expected_target:reject('FROZEN_DIRECTION_MISMATCH');continue
                obs=x['_obs'];key=(gid,mid,target)
                source_family=('PREDICTION_TRACKER' if v.get('uses_external_ratings_family') is True
                               else 'SYSTEM_MINER')
                direct=x.get('V55_Live_Computed_On_Current_Quote') is True
                source_status='PRE_GAME_VERIFIED_LIVE_RECALCULATED' if direct else 'PRE_GAME_VERIFIED'
                payload=dict(zip(cols,(gid,kick.isoformat(),source_family,mid,
                    rule['evidence_family_key'],target,obs.isoformat(),
                    report_time.isoformat(),'QUALIFIED_OOS','PASS',
                    True,source_status)))
                if direct:payload['Observed_Quote_UTC']=str(x.get('V55_Original_Quote_Timestamp'))
                if key not in dedup or obs>_timestamp(dedup[key]['Observed_At_UTC']):dedup[key]=payload
    emit=list(dedup.values())
    audit['qualified_events']=len(emit)
    audit['qualified_support']=sum(_norm_team(x['Signal_Side'])==_norm_team(
        board.loc[board['Game_ID'].astype(str).eq(x['Game_ID']),'Selected_Team'].iloc[0])
        for x in emit)
    audit['qualified_conflicts']=len(emit)-audit['qualified_support']
    audit['distinct_games']=len({x['Game_ID'] for x in emit})
    audit['distinct_mechanisms']=len({x['Signal_Family'] for x in emit})
    audit['status']='PASS' if emit else ('MATCHED_LIVE_ROWS_NO_QUALIFIED_TRIGGER' if audit['matched_game_sides'] else 'NO_VERIFIED_SAME_SIDE_ASOF_LIVE_ROWS')
    return pd.DataFrame(emit).reindex(columns=list(cols)+['Observed_Quote_UTC'] if any('Observed_Quote_UTC' in r for r in emit) else list(cols)),audit



# Historical independent brain governance: 2013-2023 discovery, 2024-2025
# confirmation, 2026 sealed for prospective monitoring. The historical model
# does NOT create events: a PRE-GAME, book/line-aligned, named live trigger must
# also be observed. These rules must be exported by audited Heavy Research,
# not invented from non-directional overlay counts.
V55_LONG_HISTORY_BRAIN_BLOB = 'research/ncaaf/v55/qualified_independent_brains_2013_2025.json'
V55_LONG_HISTORY_POLICY = 'V55-FROZEN-INDEPENDENT-BRAINS-2013-2025-R1'
V55_NONMINER_FAMILIES = ('BIG_AL','PATHI','STAT','PREDICTION_TRACKER')


def _v55_validate_long_history_brain_registry(doc, *, raw_sha='', now=None):
    """Validate a research-generated frozen independent system qualification.

    Each entry needs an auditable 2024/2025 out-of-sample result and the
    exact pregame flag/column contract. In particular, descriptive Pathi/BigAl
    trust scores and the 2026 season are NOT qualification certificates.
    """
    if not isinstance(doc,dict) or doc.get('status')!='FROZEN_OOS_QUALIFIED':
        return None,'BRAIN_REGISTRY_NOT_FROZEN_OOS'
    if doc.get('policy')!=V55_LONG_HISTORY_POLICY or doc.get('operator_approved') is not True:
        return None,'BRAIN_REGISTRY_POLICY_OR_APPROVAL_MISSING'
    try:
        first=int(doc['history_first_season']);last=int(doc['discovery_last_season'])
        confirmations=sorted(int(v) for v in doc['confirmation_seasons'])
    except (TypeError,KeyError,ValueError):
        return None,'BRAIN_REGISTRY_SEASONS_MISSING'
    if first>2013 or last>2023 or confirmations!=[2024,2025] or doc.get('uses_2026_outcomes') is not False:
        return None,'BRAIN_REGISTRY_LEAKAGE_OR_HISTORY_GAP'
    try:
        observed=sorted(int(v) for v in (doc.get('source_audit') or {})['observed_seasons'])
    except (KeyError,TypeError,ValueError):
        return None,'BRAIN_REGISTRY_HISTORICAL_SEASON_COVERAGE_MISSING'
    if observed!=list(range(2013,2026)):
        return None,'BRAIN_REGISTRY_2013_2025_SEASON_COVERAGE_INCOMPLETE'
    created=_timestamp(doc.get('created_utc'))
    at=_timestamp(now or datetime.now(timezone.utc))
    if created is None or str(created)=='NaT' or created>at:
        return None,'BRAIN_REGISTRY_FUTURE_OR_MISSING_DATE'
    rules={};rejects={}
    for entry in doc.get('systems',[]):
        if not isinstance(entry,dict):continue
        fam=str(entry.get('family') or '').upper()
        sid=str(entry.get('system_id') or '')
        key=(fam,sid)
        if not sid or fam not in V55_NONMINER_FAMILIES or key in rules:continue
        try:
            n=int(entry.get('confirmation_n') or 0)
            rate=float(entry.get('confirmation_rate') or 0)
        except (TypeError,ValueError,OverflowError):continue
        oos=entry.get('by_season') or {}
        try:
            y2024=oos.get('2024') or {};y2025=oos.get('2025') or {}
            y1=int(y2024['n']); y2=int(y2025['n'])
            rate1=float(y2024['rate']);rate2=float(y2025['rate'])
        except (KeyError,TypeError,ValueError):continue
        # Independent holdout certification AND source/vintage audit.
        if not (entry.get('oos_pass') is True and entry.get('split_disjoint') is True
                and entry.get('pregame_feature_vintage_pass') is True
                and entry.get('source_neutral') is True
                and entry.get('role')=='directional'
                and entry.get('uses_2026_outcomes') is False
                and entry.get('overlap_audit')=='PASS'
                and entry.get('multiple_testing_audit')=='PASS'
                and n==y1+y2 and n>=60 and rate>=0.53
                and y1>=15 and y2>=15
                and 0<=rate1<=1 and 0<=rate2<=1
                and abs((rate1*y1+rate2*y2)/n-rate)<0.001):
            rejects[fam]=rejects.get(fam,0)+1
            continue
        field=str(entry.get('live_signal_field') or '')
        typ=str(entry.get('live_signal_type') or 'FLAG').upper()
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}',field) or typ not in ('FLAG','SIDE'):
            continue
        if typ=='FLAG' and not field.startswith(('BigAl_','Pathi_','NCAAF_Stat_')):
            continue
        ready=str(entry.get('data_ready_field') or '')
        if ready and not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}',ready):
            continue
        if fam=='BIG_AL' and not field.startswith('BigAl_'):continue
        if fam=='PATHI' and not field.startswith('Pathi_'):continue
        if fam=='STAT' and not field.startswith('NCAAF_Stat_'):continue
        if fam=='PREDICTION_TRACKER' and typ!='SIDE':continue
        if str(entry.get('direction')) not in ('PLAY_ON','FADE'):continue
        rules[key]={'family':fam,'id':sid,'signal':field,'signal_type':typ,
                    'direction':entry['direction'], 'n':n,'rate':rate,
                    'key':str(entry.get('evidence_family_key') or fam),
                    'ready_field':ready,
                    'qualified_at':created, 'report_sha256':raw_sha}
    return {'rules':rules,'created_utc':created,'report_sha256':raw_sha,
            'source_seasons':'2013-2025','rejected_by_family':rejects},None


def read_v55_long_history_brain_registry(*, storage_client=None,bucket_name=None):
    try:
        if storage_client is None:
            from google.cloud import storage
            storage_client=storage.Client()
        bucket=bucket_name or os.getenv('MODEL_BUCKET','sharp-models')
        raw=storage_client.bucket(bucket).blob(V55_LONG_HISTORY_BRAIN_BLOB).download_as_bytes()
        obj=json.loads(raw)
        result,problem=_v55_validate_long_history_brain_registry(
            obj,raw_sha=hashlib.sha256(raw).hexdigest())
        if result:result['uri']=f'gs://{bucket}/{V55_LONG_HISTORY_BRAIN_BLOB}'
        return result,problem
    except Exception as exc:
        return None,'BRAIN_REGISTRY_UNAVAILABLE:'+type(exc).__name__


def derive_v55_other_qualified_events(board, live_rows, registry, *, now=None,
                                      reference_quote=False, max_quote_age=None):
    """Re-evaluate Big Al, Pathi, STAT, PT on the CURRENT booked spread.

    No V1 model probabilities, historical 2026 outcomes, raw unnamed counts, or
    context-only rules can create a confirmation. Missing named source columns
    or historical OOS registry => zero events and explicit audit status.
    """
    import pandas as pd
    columns=('Game_ID','Game_Start_UTC','Source_Family','Signal_Family',
       'Evidence_Family_Key','Signal_Side','Observed_At_UTC','Qualified_At_UTC',
       'Qualification_Status','OOS_Status','Direction_Verified',
       'Provenance_Status','Observed_Book','Observed_Spread','Registry_SHA256')
    empty=pd.DataFrame(columns=columns)
    report={'status':'NO_QUALIFIED_NONMINER_EVENTS','registry_systems':0,
        'live_signal_columns':0,'matched_games':0,'qualified_events':0,
        'qualified_by_brain':{},'source_seasons':'2013-2025',
        'raw_display_does_not_grant_authority':True}
    if not isinstance(registry,dict):
        report['status']='HISTORICAL_BRAIN_REGISTRY_UNAVAILABLE';return empty,report
    rules=registry.get('rules') or {}
    report['registry_systems']=len(rules)
    if not rules:
        report['status']='NO_FROZEN_OOS_BRAIN_SYSTEMS';return empty,report
    if not isinstance(live_rows,pd.DataFrame) or live_rows.empty:
        report['status']='NO_LIVE_GAME_SIDE_SIGNAL_SOURCE';return empty,report
    needed={'Game_Start','Home_Team_Norm','Away_Team_Norm','Outcome',
            'Snapshot_Timestamp','Value'}
    if not needed.issubset(live_rows.columns) or not {'Bookmaker','Book'}.intersection(live_rows.columns):
        report['status']='MISSING_LIVE_IDENTITY_BOOK_OR_SPREAD';return empty,report
    fields={v['signal'] for v in rules.values()}
    report['live_signal_columns']=len(fields & set(live_rows.columns))
    trace_big_al=reference_quote and any(rule['family']=='BIG_AL' for rule in rules.values())
    if not fields.intersection(live_rows.columns) and not trace_big_al:
        report['status']='QUALIFIED_RULE_FIELDS_NOT_PUBLISHED';return empty,report
    live=live_rows.copy()
    if 'Sport' in live.columns:
        live=live.loc[live['Sport'].astype(str).str.upper().eq('NCAAF')]
    if 'Market' in live.columns:
        live=live.loc[live['Market'].astype(str).str.lower().eq('spreads')]
    if live.empty:
        report['status']='NO_NCAAF_SPREAD_SOURCE_ROWS';return empty,report
    live['_kick']=pd.to_datetime(live['Game_Start'],utc=True,errors='coerce')
    live['_obs']=pd.to_datetime(live['Snapshot_Timestamp'],utc=True,errors='coerce')
    live['_home']=live['Home_Team_Norm'].map(_norm_team)
    live['_away']=live['Away_Team_Norm'].map(_norm_team)
    live['_side']=live['Outcome'].map(_norm_team)
    if 'Bookmaker' not in live.columns:
        live['Bookmaker']=live['Book']
    live['_book']=live['Bookmaker'].fillna('').astype(str).str.lower().str.strip()
    if 'Book' in live:
        fallback=live['Book'].fillna('').astype(str).str.lower().str.strip()
        live['_book']=live['_book'].mask(live['_book'].isin(('', 'nan','none')),fallback)
    live['_spread']=pd.to_numeric(live['Value'],errors='coerce')
    at=_timestamp(now or datetime.now(timezone.utc))
    dedup={}
    big_al_checks={}
    missing_big_al_flags=set()
    from collections import Counter
    r41_rule_receipts={}
    r41=os.getenv('NCAAF_V55_R41_ENABLED','0')=='1' and os.getenv('NCAAF_V55_BET_AUTHORITY_MODE','OFF')=='OFF'
    if r41:
        r41_rule_receipts={rule['id']:Counter() for rule in rules.values()}
        report['r41_rule_receipts']=r41_rule_receipts
    for _,r in board.iterrows():
        selected=_norm_team(r.get('Selected_Team'))
        (home,away),oriented=_matchup_teams(r)
        qt=_timestamp(r.get('Backend_Quote_Timestamp'))
        kick=_timestamp(r.get('Game_Start_UTC'))
        chosen_spread=_price(r.get('Current_Spread'))
        book=str(r.get('Backend_Quote_Book') or '').lower().strip()
        gid=str(r.get('Game_ID') or '')
        if not (oriented and selected in (home,away) and gid and book and chosen_spread is not None):continue
        if pd.isna(qt) or pd.isna(kick) or pd.isna(at) or not qt<=at<kick:continue
        if reference_quote:
            original=pd.to_datetime(live['V55_Original_Quote_Timestamp'],utc=True,errors='coerce')
            timing=(live['V55_Live_Computed_On_Current_Quote'].eq(True)
                    &live['V55_Quote_Game_ID'].astype(str).eq(gid)
                    &original.le(qt)&(qt-original).le(pd.Timedelta(minutes=15))
                    &live['_obs'].ge(qt)&live['_obs'].le(at))
        else:
            timing=((live['_obs'].le(qt)&(qt-live['_obs']).le(pd.Timedelta(minutes=90)))
                    |_v55_live_quote_time_eligible(live,qt,at,max_quote_age=max_quote_age))
        hits=live.loc[(live['_home']==home)&(live['_away']==away)
          &(live['_kick']-kick).abs().le(pd.Timedelta(minutes=KICKOFF_TOLERANCE_MINUTES))
          &live['_book'].eq(book)&live['_obs'].lt(kick)&timing]
        if hits.empty:continue
        report['matched_games']+=1
        for rule in rules.values():
            field=rule['signal']
            if r41:
                rr=r41_rule_receipts[rule['id']]
                rr['matched_anchor_evaluations']+=1
                if field not in hits.columns:rr['signal_field_missing']+=1
            if reference_quote and rule['family']=='BIG_AL':
                if field not in hits.columns:
                    missing_big_al_flags.add(field)
                for _,hit in hits.iterrows():
                    if hit['_side'] not in (home,away):
                        continue
                    expected=chosen_spread if hit['_side']==selected else -chosen_spread
                    if pd.isna(hit['_spread']) or abs(hit['_spread']-expected)>.001:
                        continue
                    phase=_price(r.get('V55_Is_Regular_Season'))
                    side_phase=_price(hit.get('V55_Is_Regular_Season'))
                    ready=_price(hit.get(rule['ready_field']))
                    flag=_price(hit.get(field))
                    if r41 and os.getenv('NCAAF_V55_R42_ENABLED','0')=='1' and phase in (0,1) and side_phase in (0,1) and phase!=side_phase:
                        reason='conflicting_phase'
                    elif r41 and os.getenv('NCAAF_V55_R42_ENABLED','0')=='1' and phase==0 and side_phase==0:
                        reason='verified_postseason_not_applicable'
                    elif phase!=1 or side_phase!=1:
                        reason='regular_season_unverified'
                    elif ready is None:
                        reason='readiness_missing'
                    elif ready!=1:
                        reason='readiness_false'
                    elif flag is None:
                        reason='ready_flag_missing'
                    elif flag==1:
                        reason='ready_flag_true'
                    else:
                        reason='ready_flag_false'
                    key=(gid,hit['_side'],book,hit['V55_Original_Quote_Timestamp'])
                    big_al_checks.setdefault(rule['id'],{})[key]=reason
            if field not in hits.columns:continue
            research_only=rule.get('historical_screen_only') is True
            if reference_quote and not research_only:
                continue
            if research_only:
                if reference_quote and rule['family']=='PATHI':
                    src=hits
                else:
                    if _price(r.get('V55_Is_Regular_Season'))!=1 or 'V55_Is_Regular_Season' not in hits:continue
                    src=hits.loc[pd.to_numeric(hits['V55_Is_Regular_Season'],errors='coerce').eq(1)]
            else:
                src=hits.loc[hits['_obs'].ge(rule['qualified_at'])]
            if src.empty:
                if r41:rr['ineligible_phase_or_vintage']+=1
                continue
            if rule['ready_field']:
                if rule['ready_field'] not in src.columns:
                    if r41:rr['readiness_field_missing']+=1
                    continue
                ready=pd.to_numeric(src[rule['ready_field']],errors='coerce')
                if r41:
                    rr['readiness_null_rows']+=int(ready.isna().sum());rr['readiness_false_rows']+=int((ready.notna() & ready.ne(1)).sum())
                src=src.loc[ready.eq(1)]
            if rule['signal_type']=='FLAG':
                flag=pd.to_numeric(src[field],errors='coerce')
                if r41:
                    rr['predicate_null_rows']+=int(flag.isna().sum());rr['predicate_false_rows']+=int((flag.notna() & flag.ne(1)).sum());rr['predicate_true_rows']+=int(flag.eq(1).sum())
                src=src.loc[flag.eq(1)]
            elif rule['signal_type']=='SIDE':
                src=src.loc[src[field].map(_norm_team).eq(src['_side'])]
            if src.empty:continue
            for _,hit in src.iterrows():
                side=hit['_side'];direction=side if rule['direction']=='PLAY_ON' else (away if side==home else home)
                needed_spread=chosen_spread if side==selected else -chosen_spread
                if side not in (home,away) or abs(hit['_spread']-needed_spread)>0.001:continue
                if direction not in (home,away):continue
                key=(gid,rule['family'],rule['id'],direction)
                direct=hit.get('V55_Live_Computed_On_Current_Quote') is True
                source_status='PRE_GAME_VERIFIED_LIVE_RECALCULATED' if direct else 'PRE_GAME_VERIFIED'
                record=dict(zip(columns,(gid,kick.isoformat(),rule['family'],rule['id'],
                    rule['key'],direction,hit['_obs'].isoformat(),
                    None if research_only else rule['qualified_at'].isoformat(),
                    'HISTORICAL_RESEARCH_ONLY' if research_only else 'QUALIFIED_OOS',
                    'NOT_CERTIFIED' if research_only else 'PASS',True,source_status,book,
                    float(hit['_spread']),rule.get('report_sha256') or registry.get('report_sha256'))))
                if direct:record['Observed_Quote_UTC']=str(hit.get('V55_Original_Quote_Timestamp'))
                if 'V55_Recorded_Opening_Spread' in hit:
                    record['V55_Recorded_Opening_Spread']=hit['V55_Recorded_Opening_Spread']
                if r41:rr['exact_directional_rows']+=1
                if key not in dedup or hit['_obs']>_timestamp(dedup[key]['Observed_At_UTC']):dedup[key]=record
    emit=list(dedup.values())
    report['qualified_events']=len(emit)
    if big_al_checks:
        from collections import Counter
        readiness={}
        for sid,checks in big_al_checks.items():
            counts=Counter(checks.values())
            readiness[sid]={'distinct_verified_quote_sides':len(checks),
                'verified_regular_season_sides':(sum(counts[name] for name in ('readiness_missing',
                    'readiness_false','ready_flag_missing','ready_flag_true','ready_flag_false'))
                    if r41 and os.getenv('NCAAF_V55_R43_ENABLED','0')=='1' else len(checks)-counts['regular_season_unverified']),
                'rule_ready_sides':sum(counts[name] for name in (
                    'ready_flag_missing','ready_flag_true','ready_flag_false')),
                'sides_by_status':dict(counts)}
        report['big_al_input_readiness_by_rule']=readiness
        revenge='BigAl_CF2_LateSeasonRevengeDog'
        if revenge in readiness:
            report['big_al_input_readiness']=readiness[revenge]
    if missing_big_al_flags:
        report['missing_big_al_flag_columns']=sorted(missing_big_al_flags)
    for x in emit:
        fam=x['Source_Family'];report['qualified_by_brain'][fam]=report['qualified_by_brain'].get(fam,0)+1
    report['status']='PASS' if emit else 'NO_MATCHING_QUALIFIED_PREGAME_RULE_FIRINGS'
    extras=[name for name in ('Observed_Quote_UTC','V55_Recorded_Opening_Spread')
            if any(name in record for record in emit)]
    return pd.DataFrame(emit).reindex(columns=list(columns)+extras),report


def read_v55_qualified_evidence(bq_client):
    """Optional V5.5-specific, pregame/OOS-vetted events. No V1 vote reuse.

    Explicitly opt in using a preexisting validated evidence table; never
    auto-create or infer schema for unvetted 2026 triggers.
    """
    table=os.getenv("NCAAF_V55_QUALIFIED_EVIDENCE_TABLE", "").strip()
    if not table:
        return None,"NO_V55_QUALIFIED_EVIDENCE_TABLE_CONFIGURED"
    if not re.fullmatch(r"[a-zA-Z0-9_-]+\.[a-zA-Z0-9_]+\.[a-zA-Z0-9_]+",table):
        return None,"BAD_EVIDENCE_TABLE_ID"
    try:
        df=bq_client.query(f"SELECT * FROM `{table}` WHERE Game_Start_UTC > CURRENT_TIMESTAMP() AND Game_Start_UTC < TIMESTAMP_ADD(CURRENT_TIMESTAMP(), INTERVAL 14 DAY)").to_dataframe(create_bqstorage_client=False)
        return df,None
    except Exception as exc:
        return None,"EVIDENCE_READ_ERROR:"+type(exc).__name__


def validate_v55_external_qualified_events(events,registry):
    """Prevent an arbitrary BigQuery row from self-authorizing a named system."""
    import pandas as pd
    audit={'status':'NONE','read':len(events) if isinstance(events,pd.DataFrame) else 0,'verified':0}
    if not isinstance(events,pd.DataFrame) or events.empty:
        return None,audit
    if not isinstance(registry,dict):
        audit['status']='NO_FROZEN_BRAIN_REGISTRY';return None,audit
    required={'Source_Family','Signal_Family','Evidence_Family_Key',
              'Registry_SHA256','Observed_Book','Observed_Spread',
              'Game_ID','Game_Start_UTC','Signal_Side','Observed_At_UTC',
              'Qualified_At_UTC','Qualification_Status','OOS_Status',
              'Direction_Verified','Provenance_Status'}
    if not required.issubset(events.columns):
        audit['status']='EVENT_CONTRACT_MISSING';return None,audit
    rules=registry.get('rules') or {}
    rows=[]
    for _,row in events.iterrows():
        fam=str(row.get('Source_Family') or '').upper()
        sid=str(row.get('Signal_Family') or '')
        rule=rules.get((fam,sid))
        if not rule:continue
        qt=_timestamp(row.get('Qualified_At_UTC'))
        if (str(row.get('Evidence_Family_Key'))!=rule['key']
          or str(row.get('Registry_SHA256'))!=rule['report_sha256']
          or pd.isna(qt) or qt!=rule['qualified_at']):continue
        rows.append(row.to_dict())
    audit['verified']=len(rows)
    audit['status']='PASS' if rows else 'NO_FROZEN_REGISTRY_MATCH'
    return pd.DataFrame(rows) if rows else None,audit


def attach_v55_qualified_evidence(frame,events, *, now=None):
    """Only independently qualified sources may confirm or oppose V5.5 CORE.

    Exact CFBD game ID, kickoff, directional team, qualification using
    historically frozen 2013–2025 evidence, observation <= quote time,
    verified pregame provenance, and unique source family are mandatory.
    """
    import pandas as pd
    out=frame.copy()
    # Quarantine every unvetted legacy/live source. Votes in saved weekly GCS
    # payload have no authority unless they pass the exact V5.5 event contract.
    for key in ("Confirm_Count","Oppose_Count"):
        out[key]=0
    for key in ("Confirm_Families","Oppose_Families"):
        out[key]=None
    for family in VALID_BRAIN_FAMILIES:
        out[family]="NOT_EVALUABLE"
    out['V55_Independent_Support_Keys']=None
    out['V7_Trusted_Evidence_Events']=0
    out['V55_Independent_Conflict_Keys']=None
    out['V55_Active_System_Names']=None
    out['V55_Miner_Qualified_System_Count']=0
    out['V55_Miner_Independent_Family_Count']=0
    out['V55_Miner_Independent_Family_Keys']=None
    report={"evidence_state":"NOT_EVALUABLE_NO_VERIFIED_EVENTS",
            "rows_read":len(events) if isinstance(events,pd.DataFrame) else 0,
            "qualified_events_used":0,"multi_family":0,"conflict_games":0,
            "source_family_cap":1,"v55_bet_authority":0,
            "miner_independent_family_policy":"ONE_VERIFIED_UNDERLYING_FAMILY_ONE_VOTE"}
    required={"Game_ID","Game_Start_UTC","Source_Family","Signal_Family","Signal_Side",
              "Observed_At_UTC","Qualified_At_UTC","Qualification_Status",
              "OOS_Status","Direction_Verified","Provenance_Status"}
    if not isinstance(events,pd.DataFrame) or not required.issubset(events.columns):
        return out,report
    ev=events.copy()
    ev["_obs"]=pd.to_datetime(ev["Observed_At_UTC"],utc=True,errors="coerce")
    ev["_qualified"]=pd.to_datetime(ev["Qualified_At_UTC"],utc=True,errors="coerce")
    ev["_kick"]=pd.to_datetime(ev["Game_Start_UTC"],utc=True,errors="coerce")
    ev["_family"]=ev["Source_Family"].astype(str).str.upper().str.strip()
    ev["_game_id"]=ev["Game_ID"].astype(str)
    ev['_original_quote']=pd.to_datetime(ev.get('Observed_Quote_UTC',pd.Series(index=ev.index,dtype='object')),utc=True,errors='coerce')
    observed_now=_timestamp(now or _utcnow())
    def check(v): return v is True or str(v).lower() in ("true","1")
    valid=(ev["_family"].isin(VALID_BRAIN_FAMILIES)
           &ev["Qualification_Status"].eq("QUALIFIED_OOS")
           &ev["OOS_Status"].eq("PASS")
           &ev["Provenance_Status"].isin(("PRE_GAME_VERIFIED","PRE_GAME_VERIFIED_LIVE_RECALCULATED"))
           &ev["Direction_Verified"].map(check)
           &ev["_qualified"].lt(ev["_kick"])
           &ev["_obs"].lt(ev["_kick"])
           &ev["_obs"].ge(ev["_qualified"]))
    ev=ev.loc[valid]
    if ev.empty:
        report["evidence_state"]="NO_VALID_V55_OOS_EVENTS"
        return out,report
    report["evidence_state"]="EVALUATED_V55_OOS_EVENTS"
    out["V55_Qualified_Evidence_Detail_JSON"]=None
    report["qualified_event_rows_validated"]=int(len(ev))
    for i,r in out.iterrows():
        selected=_norm_team(r.get("Selected_Team"))
        gid=str(r.get("Game_ID") or "")
        quote_time=_timestamp(r.get("Backend_Quote_Timestamp"))
        kick=_timestamp(r.get("Game_Start_UTC"))
        (home,away),_= _matchup_teams(r)
        if not selected or not gid or pd.isna(quote_time) or pd.isna(kick):
            continue
        archived=(ev['Provenance_Status'].eq('PRE_GAME_VERIFIED')&ev['_obs'].le(quote_time))
        # A live evaluator cannot backdate itself to the quote snapshot.
        # Admit it only with an unchanged recent sportsbook quote and a recent
        # 2026 PREGAME evaluation, then maintain exact family/line constraints.
        live=(ev['Provenance_Status'].eq('PRE_GAME_VERIFIED_LIVE_RECALCULATED')
              &ev['_original_quote'].notna()
              &ev['_original_quote'].le(quote_time)
              &(quote_time-ev['_original_quote']).le(pd.Timedelta(minutes=15))
              &ev['_obs'].ge(quote_time)
              &(ev['_obs']-quote_time).le(pd.Timedelta(minutes=15))
              &ev['_obs'].le(observed_now)
              &(observed_now-ev['_obs']).le(pd.Timedelta(minutes=5))
              &((observed_now-quote_time)<=pd.Timedelta(minutes=15)))
        relevant=ev.loc[(ev["_game_id"]==gid)&ev["_kick"].eq(kick)&(archived|live)].copy()
        # Explicit Big Al/Pathi/STAT/PT event must be sourced to the same
        # sportsbook and spread; the legacy Miner producer performs these
        # checks before emission. A quoted event cannot self-verify.
        if not relevant.empty:
            source_book=str(r.get('Backend_Quote_Book') or '').lower().strip()
            value=_price(r.get('Current_Spread'))
            keep=[]
            for _,evrow in relevant.iterrows():
                family=str(evrow.get('_family') or '')
                if family=='SYSTEM_MINER':
                    keep.append(True);continue
                book=str(evrow.get('Observed_Book') or '').lower().strip()
                spread=_price(evrow.get('Observed_Spread'))
                # The source market row is allowed to be the opposite team for
                # a FADE system; explicit evidence must be on the chosen side.
                keep.append(bool(source_book and book==source_book and
                                 spread is not None and value is not None and
                                 abs(abs(spread)-abs(value))<=0.001))
            relevant=relevant.loc[keep]
        if relevant.empty:
            continue
        # Show distinct frozen mechanism IDs separately from distinct qualified
        # underlying families. A pile of overlapping rules cannot inflate the
        # independent-confirmation count.
        _minervotes=relevant.loc[relevant['_family'].eq('SYSTEM_MINER')]
        if not _minervotes.empty:
            _minerids={str(x).strip() for x in _minervotes['Signal_Family'].tolist()
                       if str(x).strip() and str(x).lower()!='nan'}
            _minerfamilykeys={str(x).strip().upper() for x in
                              _minervotes.get('Evidence_Family_Key',pd.Series('',index=_minervotes.index)).tolist()
                              if pd.notna(x) and str(x).strip()}
            out.at[i,'V55_Miner_Qualified_System_Count']=len(_minerids)
            out.at[i,'V55_Miner_Independent_Family_Count']=len(_minerfamilykeys)
            out.at[i,'V55_Miner_Independent_Family_Keys']='|'.join(sorted(_minerfamilykeys))
        # Independent-voter components: connect events that share a source brain
        # OR an underlying evidence family. This prevents duplicate Miner votes,
        # PT/Miner external ratings double counting, and mixed-direction signals
        # from a single brain being treated as independent confirmations.
        relevant['_dependency']=relevant.apply(
            lambda z:str(z.get('Evidence_Family_Key') or z.get('_family') or '').strip().upper(),axis=1)
        records=relevant.to_dict('records')
        parents=list(range(len(records)))
        def root(i):
            while parents[i]!=i:
                parents[i]=parents[parents[i]];i=parents[i]
            return i
        def union(i,j):
            a=root(i);b=root(j)
            if a!=b:parents[b]=a
        seen_source={};seen_dep={}
        for ix,evr in enumerate(records):
            f=evr['_family'];d=evr['_dependency']
            # Preserve the one-vote cap per *underlying* independent Miner
            # evidence family, not per producer. Two OOS-qualified Miner
            # mechanisms with distinct frozen family keys may be distinct
            # confirmations. Correlated Miner variants with the same key
            # remain a single vote. PT/Miner sharing an evidence key still
            # collapses to one component via seen_dep.
            # Legacy/missing keys must fail closed, never create many votes.
            source_key=(f+'::'+d if f=='SYSTEM_MINER' and d and
                        d not in ('NAN','NONE','NULL','') else f)
            if source_key in seen_source:union(ix,seen_source[source_key])
            if d in seen_dep:union(ix,seen_dep[d])
            seen_source[source_key]=ix;seen_dep[d]=ix
        components={}
        for ix,evr in enumerate(records):components.setdefault(root(ix),[]).append(evr)
        support=set();opposition=set();conflicts=set()
        independent_support=set();independent_oppose=set()
        for component in components.values():
            dirs={_norm_team(v['Signal_Side']) for v in component}
            dirs.discard('')
            if not dirs or not dirs.issubset({home,away}):continue
            brains={v['_family'] for v in component}
            label='+'.join(sorted(brains))
            if len(dirs)>1:
                independent_oppose.add(label)
                opposition.update(brains);conflicts.update(brains)
            elif next(iter(dirs))==selected:
                independent_support.add(label);support.update(brains)
            else:
                independent_oppose.add(label);opposition.update(brains)
        support.difference_update(conflicts)
        # Source-specific provenance, signal ID and timing remain inspectable.
        evidence_details=[]
        for _,ee in relevant.iterrows():
            evidence_details.append({"source":str(ee.get("Source_Family")),
                "system_id":str(ee.get("Signal_Family")),
                "direction":str(ee.get("Signal_Side")),
                "observed_utc":str(ee.get("Observed_At_UTC")),
                "qualified_utc":str(ee.get("Qualified_At_UTC")),
                "evidence_family_key":str(ee.get("Evidence_Family_Key") or "") if pd.notna(ee.get("Evidence_Family_Key")) else "",
                "historical_n":int(ee.get("V7_Historical_N")) if _price(ee.get("V7_Historical_N")) is not None and 0 <= _price(ee.get("V7_Historical_N")) <= 100000 else None,
                "historical_ats_rate":float(ee.get("V7_Historical_Rate")) if _price(ee.get("V7_Historical_Rate")) is not None and 0 <= _price(ee.get("V7_Historical_Rate")) <= 1 else None,
                "historical_source":"FROZEN_V55_REGISTRY_MATCH" if str(_v55_raw_clean(ee.get("V7_Historical_Verified")) or "").lower() in ("true","1") else "UNATTESTED"})
        out.at[i,"V7_Trusted_Evidence_Events"]=sum(e.get("historical_source")=="FROZEN_V55_REGISTRY_MATCH" for e in evidence_details)
        out.at[i,"V55_Qualified_Evidence_Detail_JSON"]=json.dumps(evidence_details[:20],sort_keys=True)
        for family in VALID_BRAIN_FAMILIES:
            if family in support:
                out.at[i,family]="QUALIFIED_SUPPORT"
            elif family in opposition:
                out.at[i,family]="QUALIFIED_INTERNAL_CONFLICT_VETO" if family in conflicts else "QUALIFIED_OPPOSE"
        report["qualified_events_used"]+=len(independent_support)+len(independent_oppose)
        out.at[i,"Confirm_Count"]=len(independent_support-independent_oppose)
        out.at[i,"Oppose_Count"]=len(independent_oppose)
        out.at[i,"V55_Independent_Support_Keys"]='|'.join(sorted(independent_support-independent_oppose))
        out.at[i,"V55_Independent_Conflict_Keys"]='|'.join(sorted(independent_oppose))
        out.at[i,"V55_Active_System_Names"]=' | '.join(sorted({
            str(v) for v in relevant['Signal_Family'].tolist() if str(v).strip()}))[:700]
        out.at[i,"Confirm_Families"]="|".join(sorted(support)) if support else None
        out.at[i,"Oppose_Families"]="|".join(sorted(opposition)) if opposition else None
        if independent_oppose:
            report["conflict_games"]+=1
            out.at[i,"V55_Research_Decision"]="RESEARCH_CONFLICT__VETO"
        elif len(independent_support)>=2:
            report["multi_family"]+=1
            out.at[i,"V55_Research_Decision"]="MULTI_FAMILY_RESEARCH_SUPPORT__NO_BET_AUTHORITY"
    out["V55_Bet_Authority"]=0
    out["V55_Bet_Decision"]="RESEARCH_ONLY_NO_AUTHORITY"
    return out,report


def _v55_annotate_miner_rule_names(board, registry):
    """Presentation only: turn opaque frozen Miner IDs into readable rules.

    Reads only the already-validated historical registry. The rules never alter
    qualified-event rows, authority counts, CORE values, or selections.
    """
    import pandas as pd
    if not isinstance(board,pd.DataFrame):return board
    out=board.copy()
    if 'V55_Active_System_Names' not in out: return out
    out['V55_Active_System_Rules']=None
    rules=(registry or {}).get('mechanisms') if isinstance(registry,dict) else None
    if not isinstance(rules,dict) or not rules:return out
    for idx,record in out.iterrows():
        active=str(record.get('V55_Active_System_Names') or '')
        mids=[x.strip() for x in active.split('|') if x.strip() and x.strip() not in ('nan','None')]
        readable=[]
        for mid in mids:
            entry=rules.get(mid)
            if not isinstance(entry,dict):continue
            rule=str(entry.get('rule') or '').strip()
            if rule:readable.append(f'{mid}: {rule}')
        if readable:out.at[idx,'V55_Active_System_Rules']=' | '.join(readable)[:1300]
        raw=str(record.get('V55_Raw_Miner') or '')
        # The live research context also benefits from names; preserve the ID,
        # displayed team and original provenance, and limit large table strings.
        if raw and raw not in ('None','nan','NOT_PUBLISHED'):
            for mid in sorted(rules, key=len,reverse=True):
                if mid in raw and isinstance(rules[mid],dict):
                    label=str(rules[mid].get('rule') or '').strip()
                    if label and '[' not in raw.split(mid,1)[-1][:3]:
                        raw=raw.replace(mid,mid+' ['+label[:105]+']')
            out.at[idx,'V55_Raw_Miner']=raw[:1300]
    return out


# ----- Explicit V5.5 betting-selection promotion: owner-directed, provisional -----

def _v55_integer_margin_win_push_loss(mu, sigma, line):
    """Continuity-corrected discrete football margin approximation.

    Computes probability of winning, pushing and losing the selected spread.
    Retrospective residual scale is not a calibrated probability distribution.
    Integer-margin push mass is modeled explicitly rather than treated as loss.
    """
    if not all(math.isfinite(float(v)) for v in (mu,sigma,line)) or sigma<=0:
        raise ValueError("invalid projected margin distribution")
    # Only integer and half-point US football spreads are supported.
    if abs(2*line-round(2*line))>1e-7:
        raise ValueError("unsupported fractional point spread")
    target=-float(line)
    if abs(target-round(target))<1e-8:
        high=target+0.5
        low=target-0.5
        p_win=1-_normal_cdf((high-mu)/sigma)
        p_lose=_normal_cdf((low-mu)/sigma)
        p_push=max(0.0,1-p_win-p_lose)
    else:
        boundary=math.ceil(target)-0.5
        p_win=1-_normal_cdf((boundary-mu)/sigma)
        p_push=0.0
        p_lose=1-p_win
    return p_win,p_push,p_lose


def _v55_bet_key(row):
    """Stable across 30m repricing: same game, market and bet side."""
    key="|".join(("NCAAF","V55","SPREADS",
        str(row.get("Game_ID") or "").strip(),
        str(row.get("Game_Start_UTC") or "").strip(),
        _norm_team(row.get("Selected_Team"))))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:28]


# V7 is an operational, PRICE-CHECKED PROSPECTIVE SHADOW POLICY running on
# the existing V5.5 board. It must never alter V55 bet authority or stake units.
V7_SHADOW_POLICY_ID = 'NCAAF_V7_BRAIN_LED_AND_CORE_LED_PROSPECTIVE_R1_20261026'
V7_SHADOW_MAX_PER_SNAPSHOT = 100  # observational cap only; V5.5 wager cap remains 3


# Sharp books remain valuable PRICE DISCOVERY sources; user-facing execution
# research should separately identify fresh, legally accessible recreational
# books. This allowlist is deliberately only an identity classification, never
# a claim that the user can wager at any particular book or jurisdiction.
V7_RECREATIONAL_BOOK_ALIASES = frozenset((
    'draftkings', 'fanduel', 'betmgm', 'caesars', 'caesars_sportsbook',
    'bet365', 'betrivers', 'fanatics', 'fanatics_sportsbook', 'espnbet',
    'espn_bet', 'the_score_bet', 'hardrockbet', 'hard_rock_bet',
    'betfred_us', 'betparx', 'ballybet', 'pointsbetus', 'pointsbet_us',
    'sportsbook_draftkings', 'sportsbook_fanduel',
))


def _v7_book_id(value):
    return re.sub(r'[^a-z0-9_]+', '', str(value or '').lower().replace(' ', '_').replace('-', '_'))


def attach_v7_recreational_same_line_quotes(board, market, *, now=None):
    """Independent V7 price shopping; NO changes to V5.5's selected prices.

    Only fresh, paired, same-book, same-spread quotes enter the recreational
    comparison. We do not rank different point spreads by their moneyline odds
    or use one sportsbook for one side and another for the opposite side.
    Missing rec-book coverage is visible, not silently replaced by Pinnacle.
    """
    import pandas as pd
    if not isinstance(board, pd.DataFrame):raise TypeError('V7_PRICE_BOARD_NOT_FRAME')
    out=board.copy()
    defaults={
        'V7_Rec_Price_Status':'NO_FRESH_RECREATIONAL_MATCH',
        'V7_Rec_Book':None,'V7_Rec_Spread':None,
        'V7_Rec_Odds_American':None,'V7_Rec_Quote_Timestamp':None,
        'V7_Rec_Price_Improvement':None,
        'V7_Rec_Paired_Quote':False,
    }
    for field,default in defaults.items():out[field]=default
    report={'status':'NO_RECREATIONAL_BOOK_QUOTES','input_board_rows':len(out),
            'rec_books_present':[],'rec_same_line_paired_games':0,
            'rec_better_than_reference_games':0,'rec_reference_or_worse_games':0,
            'unmatched_same_line_games':0,'reference_sharp_books':{},
            'quote_age_limit_minutes':15,
            'does_not_modify_v55_executable_or_authority_fields':True}
    if not isinstance(market,pd.DataFrame) or market.empty:return out,report
    needed={'Game_Start','Home_Team_Norm','Away_Team_Norm','Outcome',
            'Value','Odds_Price','Snapshot_Timestamp'}
    if not needed.issubset(market.columns):
        report['status']='MISSING_MARKET_QUOTE_FIELDS';return out,report
    now=_timestamp(now or _utcnow())
    if pd.isna(now):report['status']='INVALID_EVALUATION_TIME';return out,report
    q=market.copy()
    q['_kick']=pd.to_datetime(q['Game_Start'],errors='coerce',utc=True)
    q['_snap']=pd.to_datetime(q['Snapshot_Timestamp'],errors='coerce',utc=True)
    q['_home']=q['Home_Team_Norm'].map(_norm_team)
    q['_away']=q['Away_Team_Norm'].map(_norm_team)
    q['_selected']=q['Outcome'].map(_norm_team)
    b1=q['Bookmaker'] if 'Bookmaker' in q else pd.Series('',index=q.index)
    b2=q['Book'] if 'Book' in q else pd.Series('',index=q.index)
    q['_book']=b1.fillna('').astype(str).str.lower().str.strip()
    q.loc[q['_book'].isin(('', 'nan','none')),'_book']=b2.fillna('').astype(str).str.lower().str.strip()
    q['_book_id']=q['_book'].map(_v7_book_id)
    q['_spread']=pd.to_numeric(q['Value'],errors='coerce')
    q['_odds']=pd.to_numeric(q['Odds_Price'],errors='coerce')
    q=q.loc[(q['_book_id'].isin(V7_RECREATIONAL_BOOK_ALIASES))
      &q['_snap'].between(now-pd.Timedelta(minutes=15),now)
      &q['_snap'].lt(q['_kick'])
      &q['_kick'].gt(now)
      &q['_selected'].ne('')
      &q['_odds'].map(_valid_american)
      &q['_spread'].between(-100,100)].copy()
    report['rec_books_present']=sorted(q['_book_id'].unique().tolist())
    if q.empty:return out,report
    report['status']='RECREATIONAL_QUOTES_PRESENT'
    # Search bounded to actual 2026 forecast matchups. No requirement to have
    # every book represented: only paired quotes can support an execution price.
    q['_match']=list(zip(q['_home'],q['_away']))
    game_groups={k:g for k,g in q.groupby('_match',sort=False)}
    for idx,r in out.iterrows():
        selected=_norm_team(r.get('Selected_Team'))
        (home,away),oriented=_matchup_teams(r)
        kick=_timestamp(r.get('Game_Start_UTC'))
        refspread=_price(r.get('Current_Spread'))
        refodds=_price(r.get('Odds_American'))
        refbook=_v7_book_id(r.get('Backend_Quote_Book'))
        if refbook:report['reference_sharp_books'][refbook]=report['reference_sharp_books'].get(refbook,0)+1
        if (not oriented or selected not in (home,away) or pd.isna(kick)
            or refspread is None or refodds is None):continue
        group=game_groups.get((home,away))
        if group is None:continue
        group=group.loc[(group['_kick']-kick).abs().le(
            pd.Timedelta(minutes=KICKOFF_TOLERANCE_MINUTES))]
        if group.empty:continue
        paired=[]
        for book,bookrows in group.groupby('_book_id',sort=False):
            sides=bookrows.loc[bookrows['_selected'].eq(selected)
                &bookrows['_spread'].sub(refspread).abs().le(.001)]
            if sides.empty:continue
            other=(away if selected==home else home)
            opposite=bookrows.loc[bookrows['_selected'].eq(other)
                &bookrows['_spread'].add(refspread).abs().le(.001)]
            if opposite.empty:continue
            for _,sr in sides.sort_values('_snap',ascending=False).head(8).iterrows():
                compatible=opposite.loc[(opposite['_snap']-sr['_snap']).abs().le(
                    pd.Timedelta(minutes=15))]
                if compatible.empty:continue
                other_row=compatible.sort_values('_snap',ascending=False).iloc[0]
                # Quoted prices must be from the same live pregame market.
                paired.append((float(sr['_odds']),min(sr['_snap'],other_row['_snap']),
                               str(book),sr))
                break
        if not paired:
            report['unmatched_same_line_games']+=1
            out.at[idx,'V7_Rec_Price_Status']='REC_PRICE_EXISTS_DIFFERENT_LINE_OR_UNPAIRED'
            continue
        # At the SAME spread, higher American odds always pay more.
        paired.sort(key=lambda x:(x[0],x[1],x[2]),reverse=True)
        rec_american,_,book,quote=paired[0]
        out.at[idx,'V7_Rec_Price_Status']='FRESH_PAIRED_IDENTICAL_SPREAD'
        out.at[idx,'V7_Rec_Book']=book
        out.at[idx,'V7_Rec_Spread']=float(quote['_spread'])
        out.at[idx,'V7_Rec_Odds_American']=rec_american
        out.at[idx,'V7_Rec_Quote_Timestamp']=quote['_snap'].isoformat()
        out.at[idx,'V7_Rec_Price_Improvement']=rec_american-refodds
        out.at[idx,'V7_Rec_Paired_Quote']=True
        report['rec_same_line_paired_games']+=1
        if rec_american>refodds:report['rec_better_than_reference_games']+=1
        else:report['rec_reference_or_worse_games']+=1
    return out,report


def _v7_empirical_price_score(n, observed_rate, american):
    """Shrink pre-2026 verified ATS results toward 50%, then compare with price.

    Not a certified EV estimate: archived historical quote timing remains a hold.
    Return None when evidence or current executable quote is not usable.
    """
    net=_american_net(american)
    if net is None or n is None or observed_rate is None:return None
    try:n=float(n);p=float(observed_rate)
    except (ValueError,TypeError,OverflowError):return None
    if not 60<=n<=100000 or not .50<=p<=1.0 or not math.isfinite(n+p):return None
    shrink=(p*n+20.)/(n+40.)
    return {'sample':int(n),'observed_rate':p,'shrunk_rate':shrink,
            'break_even':1./(1.+net),'conservative_surplus':shrink-1./(1.+net)}


def apply_v7_prospective_shadow_policy(frame, *, now=None):
    """Evaluate every NCAAF backend board using verified LIVE signals only.

    Real-time game identity, quote freshness, source-family independence, and
    historical registry matching are mandatory. Distinct historical systems
    sharing a source/family are never treated as independent confirmations.
    The V7 labels are prospective research recommendations ONLY. The existing
    V55 owner authority routine remains entirely unchanged.
    """
    import pandas as pd
    if not isinstance(frame,pd.DataFrame):raise TypeError('V7_BOARD_NOT_FRAME')
    out=frame.copy()
    now=_timestamp(now or datetime.now(timezone.utc))
    if pd.isna(now):raise ValueError('V7_INVALID_TIME')
    initial={
      'V7_Shadow_Decision':'PASS','V7_Shadow_Path':'NONE',
      'V7_Shadow_Reason':'NO_EVALUATION','V7_Shadow_Evidence_JSON':'[]',
      'V7_Shadow_Strength':None,'V7_Shadow_Break_Even':None,
      'V7_Shadow_Eligible_Families':0,'V7_Shadow_Quote_Age_Min':None,
      'V7_Shadow_Stake_Units':0.0,'V7_Bet_Authority':0,
      'V7_Shadow_Policy_Id':V7_SHADOW_POLICY_ID,'V7_Shadow_Bet_Key':None,
      'V7_Shadow_Evaluated_At_UTC':now.isoformat(),
      'V7_Shadow_Execution_Book':None,'V7_Shadow_Execution_Odds':None,
      'V7_Shadow_Price_Classification':'NO_VERIFIED_EXECUTION_PRICE'}
    for field,value in initial.items():out[field]=value
    audit={'policy':V7_SHADOW_POLICY_ID,'status':'PROSPECTIVE_SHADOW_ONLY',
           'input_rows':len(out),'bet_authority':0,'stake_units':0,
           'pricing_passed':0,'historically_qualified_rows':0,
           'proposed_bets':0,'strong_bets':0,'brain_led':0,'core_led':0,
           'fade_requires_opposite_quote':0,'conflict_passes':0,
           'price_integrity_holds':0,'duplicate_games_passed':0,
           'labeled_bets_are_not_formally_authorized':True,
           'uses_only_registry_attested_verified_pregame_events':True,
           'reference_only_shadow_bets':0,'recreational_same_line_shadow_bets':0,
           'qualified_system_ids_selected':[],
           'v55_owner_authority_unchanged':True}
    candidates=[]
    for idx,row in out.iterrows():
        gid=str(row.get('Game_ID') or '').strip()
        kick=_timestamp(row.get('Game_Start_UTC'))
        quote=_timestamp(row.get('Backend_Quote_Timestamp'))
        quote_state=str(row.get('Quote_State') or '')
        age=(now-quote).total_seconds()/60. if pd.notna(quote) else None
        out.at[idx,'V7_Shadow_Quote_Age_Min']=age
        if (not gid or not quote_state.startswith('FRESH_TWO_SIDED_')
            or pd.isna(kick) or pd.isna(quote) or not quote<=now<kick
            or not kick<=now+pd.Timedelta(days=7) or age is None or age>15):
            out.at[idx,'V7_Shadow_Reason']='HOLD_MISSING_OR_STALE_PAIRED_PRICE'
            audit['price_integrity_holds']+=1;continue
        spread=_price(row.get('Current_Spread'))
        reference_odds=_price(row.get('Odds_American'))
        # Research evaluates a recreational paired quote at the IDENTICAL
        # spread where available. Otherwise Pinnacle/sharp remains a reference,
        # not an assertion of a user-executable recreational price.
        rec_ok=(str(row.get('V7_Rec_Price_Status') or '')==
                'FRESH_PAIRED_IDENTICAL_SPREAD'
                and bool(row.get('V7_Rec_Paired_Quote'))
                and _price(row.get('V7_Rec_Spread')) is not None
                and spread is not None
                and abs(_price(row.get('V7_Rec_Spread'))-spread)<.001
                and pd.notna(_timestamp(row.get('V7_Rec_Quote_Timestamp')))
                and 0<=(now-_timestamp(row.get('V7_Rec_Quote_Timestamp'))).total_seconds()/60<=15)
        odds=(_price(row.get('V7_Rec_Odds_American')) if rec_ok
              else reference_odds)
        book=(str(row.get('V7_Rec_Book') or '') if rec_ok
              else str(row.get('Backend_Quote_Book') or ''))
        out.at[idx,'V7_Shadow_Execution_Book']=book
        out.at[idx,'V7_Shadow_Execution_Odds']=odds
        out.at[idx,'V7_Shadow_Price_Classification']=(
            'RECREATIONAL_PAIRED_SAME_SPREAD' if rec_ok else
            'REFERENCE_BOOK_ONLY__RECREATIONAL_NOT_CONFIRMED')
        if (spread is None or odds is None or not _valid_american(odds)
            or not -135<=odds<=145 or not book.strip()
            or not str(row.get('Selected_Team') or '').strip()
            or str(row.get('V55_Research_Selected_Side') or '') not in ('HOME','AWAY')):
            out.at[idx,'V7_Shadow_Reason']='HOLD_SIDE_BOOK_OR_PRICE_UNVERIFIED'
            audit['price_integrity_holds']+=1;continue
        (home,away),oriented=_matchup_teams(row)
        expected_team=home if str(row.get('V55_Research_Selected_Side'))=='HOME' else away
        if not oriented or _norm_team(row.get('Selected_Team'))!=expected_team:
            out.at[idx,'V7_Shadow_Reason']='HOLD_PHYSICAL_GAME_SIDE_IDENTITY'
            audit['price_integrity_holds']+=1;continue
        audit['pricing_passed']+=1
        if str(row.get('CORE_Model') or '')!='NONLINEAR_HGB':
            out.at[idx,'V7_Shadow_Reason']='HOLD_CORE_MODEL_PROVENANCE';continue
        try:details=json.loads(row.get('V55_Qualified_Evidence_Detail_JSON') or '[]')
        except (ValueError,TypeError):details=[]
        if not isinstance(details,list):details=[]
        team=_norm_team(row.get('Selected_Team'))
        vetted=[];unmatched=[]
        for evidence in details:
            if not isinstance(evidence,dict):continue
            if (evidence.get('historical_source') not in ('FROZEN_V55_REGISTRY_MATCH','VALIDATED_PREGAME_BETTING_EDGE')
                or _norm_team(evidence.get('direction'))!=team):
                unmatched.append(evidence);continue
            metric=_v7_empirical_price_score(evidence.get('historical_n'),
                      evidence.get('historical_ats_rate'),odds)
            if metric is None:continue
            # Dependency keys preserve source-family independence, not vote totals.
            family=str(evidence.get('source') or '').upper().strip()
            dep=str(evidence.get('evidence_family_key') or family).upper().strip()
            if not family or not dep:continue
            vetted.append({**metric,'source':family,'dependency':dep,
                           'system_id':str(evidence.get('system_id') or '')})
        # No raw overlays, text mentions, or unverified counts can create V7 bets.
        if vetted:audit['historically_qualified_rows']+=1
        # One strongest rule per source, then collapse additional shared
        # evidence-family keys. Do not add correlated rule rates together.
        vetted.sort(key=lambda e:(-e['conservative_surplus'],-e['sample'],e['system_id']))
        used_src=set();used_dep=set();independent=[]
        for e in vetted:
            if e['source'] not in used_src and e['dependency'] not in used_dep:
                independent.append(e)
                used_src.add(e['source']);used_dep.add(e['dependency'])
        # Respect the stronger transitive-dependency graph already computed
        # by the authenticated V55 evidence bridge. A chain of overlapping
        # source keys must not count as two independent confirmations.
        verified_family_cap=int(_price(row.get('Confirm_Count')) or 0)
        if verified_family_cap < len(independent):
            independent=independent[:verified_family_cap]
        out.at[idx,'V7_Shadow_Evidence_JSON']=json.dumps(independent,sort_keys=True)
        out.at[idx,'V7_Shadow_Eligible_Families']=len(independent)
        opposing=int(_price(row.get('Oppose_Count')) or 0)
        if opposing:
            audit['conflict_passes']+=1
            out.at[idx,'V7_Shadow_Reason']='PASS_VERIFIED_OPPOSITION_NO_AUTOMATIC_FADE'
            # The available odds apply to the CORE-selected side, never to the
            # opposite side. An independent opposite-side quote is necessary.
            if len(unmatched):
                out.at[idx,'V7_Shadow_Path']='POTENTIAL_FADE_REPRICE_REQUIRED'
                audit['fade_requires_opposite_quote']+=1
            continue
        if not independent:
            out.at[idx,'V7_Shadow_Reason']='PASS_NO_PRICE_QUALIFIED_INDEPENDENT_EVIDENCE'
            continue
        best=independent[0]
        out.at[idx,'V7_Shadow_Strength']=best['conservative_surplus']
        out.at[idx,'V7_Shadow_Break_Even']=best['break_even']
        projected=_price(row.get('CORE_Projected_Home_Margin'))
        core_side=str(row.get('V55_Research_Selected_Side'))
        model_pts=(projected if core_side=='HOME' else -projected)+spread if projected is not None else None
        # Crucial: low CORE edge cannot veto historically qualified brains.
        has_core_edge=bool(model_pts is not None and model_pts>=2.0)
        core_prob_est=None
        sigma=_price(row.get('CORE_Residual_SD'))
        if model_pts is not None and sigma is not None and 8<=sigma<=30:
            try:
                win,push,loss=_v55_integer_margin_win_push_loss(
                    projected if core_side=='HOME' else -projected,sigma,spread)
                core_prob_est=win*_american_net(odds)-loss
            except (ValueError,OverflowError,TypeError):pass
        path='CORE_LED' if has_core_edge else 'BRAIN_LED_WEAK_CORE'
        # No CORE result can be graded in V6.5; here we distinguish genuinely
        # absent forecasts from forecasts with a small model-market difference.
        if projected is None:path='BRAIN_LED_NO_CORE_PROJECTION'
        out.at[idx,'V7_Shadow_Path']=path
        # Bet rule: evidence must clear actual book breakeven AFTER shrinkage;
        # CORE-led path additionally requires an uncalibrated model EV floor.
        # This is a shadow selection threshold, not a guaranteed positive EV.
        confirmed=[e for e in independent if e['conservative_surplus']>=0.008]
        if not confirmed:
            out.at[idx,'V7_Shadow_Reason']='WATCH_EVIDENCE_BELOW_PRICE_THRESHOLD'
            continue
        if has_core_edge and (core_prob_est is None or core_prob_est<0.025):
            out.at[idx,'V7_Shadow_Reason']='WATCH_CORE_PRICE_MODEL_NOT_POSITIVE'
            continue
        if len(confirmed)>=2 and confirmed[1]['conservative_surplus']>=0.015:
            decision='STRONG BET'
        else:
            decision='BET'
        # Conservative optional ceiling on shadow candidates per snapshot.
        # Stakes remain zero even for STRONG BET.
        candidates.append((len(confirmed),best['conservative_surplus'],
                           core_prob_est if core_prob_est is not None else float('-inf'),
                           gid,idx,decision,path))
    candidates.sort(key=lambda x:(-x[0],-x[1],-x[2],x[3]))
    chosen_games=set()
    for rank,(_,_,_,gid,idx,decision,path) in enumerate(candidates):
        if gid in chosen_games:
            out.at[idx,'V7_Shadow_Reason']='PASS_DUPLICATE_PHYSICAL_GAME'
            audit['duplicate_games_passed']+=1;continue
        chosen_games.add(gid)
        if len(chosen_games)>V7_SHADOW_MAX_PER_SNAPSHOT:
            out.at[idx,'V7_Shadow_Reason']='PASS_SHADOW_SNAPSHOT_CAP';continue
        out.at[idx,'V7_Shadow_Decision']=decision
        out.at[idx,'V7_Shadow_Reason']=(
          'RESEARCH_REC_PRICE_CHECKED_REGISTRY_EVIDENCE' if
          out.at[idx,'V7_Shadow_Price_Classification']=='RECREATIONAL_PAIRED_SAME_SPREAD'
          else 'SHADOW_REFERENCE_BOOK_PRICE__NOT_VERIFIED_REC_EXECUTION')
        if out.at[idx,'V7_Shadow_Price_Classification']=='RECREATIONAL_PAIRED_SAME_SPREAD':
            audit['recreational_same_line_shadow_bets']+=1
        else:audit['reference_only_shadow_bets']+=1
        try:
            evid=json.loads(out.at[idx,'V7_Shadow_Evidence_JSON'] or '[]')
            audit['qualified_system_ids_selected'].extend(str(e.get('system_id')) for e in evid)
        except (ValueError,TypeError,AttributeError):pass
        out.at[idx,'V7_Shadow_Bet_Key']=_v55_bet_key(out.loc[idx])
        audit['proposed_bets']+=1
        audit['strong_bets']+=int(decision=='STRONG BET')
        audit['brain_led']+=int(path.startswith('BRAIN_LED'))
        audit['core_led']+=int(path=='CORE_LED')
    audit['qualified_system_ids_selected']=sorted(set(
        x for x in audit['qualified_system_ids_selected'] if x))[:50]
    audit['unique_selected_historical_systems']=len(audit['qualified_system_ids_selected'])
    audit['evidence_concentration_status']=(
        'SINGLE_VERIFIED_SYSTEM_ACROSS_SELECTIONS' if
        audit['proposed_bets']>1 and audit['unique_selected_historical_systems']==1
        else 'MULTIPLE_SYSTEMS_OR_FEW_SELECTIONS')
    return out,audit


def apply_v55_owner_betting_policy(frame, *, now=None, enabled=None):
    """V5.5 CORE + independently qualified systems, prior NCAAF decision ladder.

    CORE-only edges become CANDIDATE, one qualified independent supporter BET,
    two different supporting evidence families STRONG BET. Every verified
    opposition vetoes. Never describe uncalibrated probabilities as OOS.
    Set NCAAF_V55_BET_AUTHORITY_MODE=OFF as an immediate kill switch.
    """
    import pandas as pd
    out=frame.copy()
    # Explicit default follows the current owner's instruction; scheduler runs
    # the policy at the next market refresh, with no new dropdown/job.
    mode=str(os.getenv("NCAAF_V55_BET_AUTHORITY_MODE","USER_DIRECTED_PROVISIONAL")).upper().strip()
    active=(mode=="USER_DIRECTED_PROVISIONAL") if enabled is None else bool(enabled)
    now=_timestamp(now if now is not None else datetime.now(timezone.utc))
    if pd.isna(now): raise ValueError("INVALID_POLICY_TIME")
    new_fields=("V55_Authority_State","V55_Authority_Policy_Id","V55_Bet_Key",
        "V55_Policy_Win_Prob","V55_Policy_Push_Prob","V55_Policy_Lose_Prob",
        "V55_Policy_EV","V55_Policy_Edge","V55_Policy_Model_Edge_Points",
        "V55_Policy_Stake_Units","V55_Policy_Quote_Age_Min","V55_Authority_Hold_Reason")
    for k in new_fields: out[k]=None
    out["V55_Bet_Decision"]="PASS"
    out["V55_Bet_Authority"]=0
    status={"v55_authority_policy_id":V55_POLICY_ID,
        "v55_authority_policy_status":V55_POLICY_STATUS if active else "DISABLED_BY_OPERATOR",
        "v55_authority_probability_basis":"UNVALIDATED_CFBD_V55_NORMAL_MARGIN",
        "v55_authorized_bet_rows":0,"v55_strong_bet_rows":0,
        "v55_candidate_rows":0,"v55_authority_evaluable":0,"v55_bet_authority":0,
        "v55_max_bets_per_snapshot":V55_POLICY_MAX_BETS,
        "v55_policy_min_ev":V55_POLICY_MIN_EV,
        "v55_policy_min_margin_points":V55_POLICY_MIN_MARGIN_POINTS,
        "v55_automatic_wager_execution":False,"v55_v1_selector_used":False,
        "v55_policy_status":"NO_AUTHORIZED_BETS",
        "v55_decision_ladder":"CORE_CANDIDATE__ONE_SUPPORT_BET__TWO_SUPPORT_STRONG",
        "v55_research_historical_seasons":"2013-2025_PRE_2026_ONLY"}
    if not active:
        out["V55_Bet_Decision"]="AUTHORITY_DISABLED"
        return out,status
    candidates=[]
    for i,r in out.iterrows():
        if not str(r.get("Quote_State") or "").startswith("FRESH_TWO_SIDED_"):
            out.at[i,"V55_Authority_Hold_Reason"]="NO_VERIFIED_TWO_SIDED_QUOTE"
            out.at[i,"V55_Bet_Decision"]="RESEARCH_ONLY_NO_AUTHORITY"
            continue
        if str(r.get("CORE_Model"))!="NONLINEAR_HGB":
            out.at[i,"V55_Authority_Hold_Reason"]="UNVERIFIED_MODEL"
            continue
        if str(r.get("V55_Research_Selected_Side") or "") not in ("HOME","AWAY"):
            out.at[i,"V55_Authority_Hold_Reason"]="NO_PROVISIONAL_RESEARCH_SIDE"
            continue
        kick=_timestamp(r.get("Game_Start_UTC"))
        qt=_timestamp(r.get("Backend_Quote_Timestamp"))
        if pd.isna(kick) or pd.isna(qt) or not now<kick<=now+pd.Timedelta(days=7) or not qt<=now or qt>=kick:
            out.at[i,"V55_Authority_Hold_Reason"]="INVALID_OR_OUT_OF_HORIZON_KICKOFF_QUOTE"
            continue
        quote_age=(now-qt).total_seconds()/60.0
        if quote_age>V55_POLICY_MAX_QUOTE_AGE_MINUTES:
            out.at[i,"V55_Authority_Hold_Reason"]="QUOTE_OLDER_THAN_POLICY_LIMIT"
            continue
        if _price(r.get("CORE_Feature_Coverage")) is None or _price(r.get("CORE_Feature_Coverage"))<0.95:
            out.at[i,"V55_Authority_Hold_Reason"]="INSUFFICIENT_CORE_FEATURE_COVERAGE"
            continue
        if _price(r.get("Oppose_Count")) is not None and _price(r.get("Oppose_Count"))>0:
            out.at[i,"V55_Authority_Hold_Reason"]="VERIFIED_INDEPENDENT_CONFLICT_VETO"
            out.at[i,"V55_Bet_Decision"]="VETO"
            continue
        if (not str(r.get("Game_ID") or "").strip()
                or not str(r.get("Selected_Team") or "").strip()
                or not str(r.get("Backend_Quote_Book") or "").strip()):
            out.at[i,"V55_Authority_Hold_Reason"]="UNPRICED_OR_UNIDENTIFIED_SIDE"
            continue
        spread=_price(r.get("Current_Spread"))
        american=_price(r.get("Odds_American"))
        mu=_price(r.get("CORE_Projected_Home_Margin"))
        sigma=_price(r.get("CORE_Residual_SD"))
        if any(v is None for v in (spread,american,mu,sigma)) or not 8<=sigma<=30 or not _valid_american(american):
            out.at[i,"V55_Authority_Hold_Reason"]="INVALID_DISTRIBUTION_OR_EXECUTABLE_PRICE"
            continue
        if not -125<=american<=130:
            out.at[i,"V55_Authority_Hold_Reason"]="PRICE_OUTSIDE_POLICY_BAND"
            continue
        side=str(r.get("V55_Research_Selected_Side"))
        side_mu=mu if side=="HOME" else -mu
        model_points=side_mu+spread
        try: pw,pp,pl=_v55_integer_margin_win_push_loss(side_mu,sigma,spread)
        except (ValueError,OverflowError):
            out.at[i,"V55_Authority_Hold_Reason"]="UNSUPPORTED_SPREAD_TICK"
            continue
        net=_american_net(american)
        if net is None: continue
        ev=pw*net-pl
        conditional=pw/(pw+pl) if pw+pl>0 else 0
        edge=conditional-1/(1+net)
        out.at[i,"V55_Policy_Win_Prob"]=pw
        out.at[i,"V55_Policy_Push_Prob"]=pp
        out.at[i,"V55_Policy_Lose_Prob"]=pl
        out.at[i,"V55_Policy_EV"]=ev
        out.at[i,"V55_Policy_Edge"]=edge
        out.at[i,"V55_Policy_Model_Edge_Points"]=model_points
        out.at[i,"V55_Policy_Quote_Age_Min"]=round(quote_age,1)
        status["v55_authority_evaluable"]+=1
        if (ev<V55_POLICY_MIN_EV or model_points<V55_POLICY_MIN_MARGIN_POINTS
                or conditional<V55_POLICY_MIN_CONDITIONAL_PROB):
            out.at[i,"V55_Authority_Hold_Reason"]="BELOW_CONSERVATIVE_PROVISIONAL_BET_THRESHOLDS"
            out.at[i,"V55_Bet_Decision"]="CANDIDATE" if ev>0.08 and model_points>=3 else "PASS"
            if out.at[i,"V55_Bet_Decision"]=="CANDIDATE":status["v55_candidate_rows"]+=1
            continue
        # Original NCAAF ladder: CORE candidate is NOT automatically a BET.
        # One genuinely independent historically qualified supporter is needed
        # for BET, and two independent supporting evidence families for STRONG.
        verified=int(_price(r.get('Confirm_Count')) or 0)
        if verified<1:
            out.at[i,'V55_Bet_Decision']='CANDIDATE'
            out.at[i,'V55_Authority_Hold_Reason']='CORE_ONLY__NEEDS_QUALIFIED_INDEPENDENT_CONFIRMATION'
            status['v55_candidate_rows']+=1
            continue
        # Eligible rows are ranked before applying a deterministic cap. Never
        # turn a stale or non-verifiable quote into a formal recommendation.
        candidates.append((float(ev),float(model_points),str(r.get("Game_ID")),i))
    candidates.sort(key=lambda x:(-x[0],-x[1],x[2]))
    for rank,(_,_,_,i) in enumerate(candidates):
        if rank>=V55_POLICY_MAX_BETS:
            out.at[i,"V55_Bet_Decision"]="CANDIDATE"
            out.at[i,"V55_Authority_Hold_Reason"]="MAX_THREE_MODEL_BETS_PER_SNAPSHOT"
            status["v55_candidate_rows"]+=1
            continue
        r=out.loc[i]
        qualified=int(_price(r.get("Confirm_Count")) or 0)
        decision="STRONG BET" if qualified>=2 else "BET"
        out.at[i,"V55_Bet_Decision"]=decision
        out.at[i,"V55_Bet_Authority"]=1
        out.at[i,"V55_Authority_State"]=V55_POLICY_STATUS
        out.at[i,"V55_Authority_Policy_Id"]=V55_POLICY_ID
        out.at[i,"V55_Bet_Key"]=_v55_bet_key(r)
        out.at[i,"V55_Policy_Stake_Units"]=0.5 if qualified>=2 else 0.25
        out.at[i,"V55_Authority_Hold_Reason"]=None
        status["v55_authorized_bet_rows"]+=1
        if qualified>=2: status["v55_strong_bet_rows"]+=1
    status["v55_bet_authority"]=1 if status["v55_authorized_bet_rows"] else 0
    status["v55_policy_status"]="USER_DIRECTED_PROVISIONAL_BETS_PUBLISHED" if status["v55_authorized_bet_rows"] else "NO_BETS_PASSED_POLICY"
    return out,status


# R21: read-only dashboard route for the existing authoritative publication.
def r21_dashboard_rows(frame, meta, *, now=None):
    """Project the verified snapshot into separate slate and candidate views.

    Research rows are never bets. Expired quotes cannot appear as current even
    if the publication itself is recent. Only published authority is displayed.
    """
    from datetime import timedelta
    from ncaaf_v55_backend import V55_EXECUTION_QUOTE_MAX_AGE
    at=now or _utcnow(); stale=meta.get('publication_status')!='PASS'
    slate=[]; candidate=[]
    def parse_time(x):
        try:
            v=datetime.fromisoformat(str(x).replace('Z','+00:00'))
            return v.astimezone(timezone.utc) if v.tzinfo else None
        except (ValueError,TypeError):return None
    published=parse_time(meta.get('published_at_utc'))
    if published is None or not -5 <= (at-published).total_seconds()/60 <= 180:stale=True
    for r in frame.to_dict('records'):
        gid=str(r.get('Game_ID') or r.get('game_id') or '')
        kickoff=parse_time(r.get('Game_Start_UTC'))
        if not kickoff or kickoff<=at:continue
        matchup=str(r.get('Matchup') or '')
        authorized=not stale and r.get('V55_Bet_Authority')==1
        action=str(r.get('V55_Bet_Decision')) if authorized else ('STALE' if stale else 'NO AUTHORIZED BET')
        slate.append({'Game time (ET)':kickoff.astimezone(__import__('zoneinfo').ZoneInfo('America/New_York')).strftime('%a %b %d %I:%M %p'),
                      'Matchup':matchup,'Action':action,'Market':r.get('V55_Selected_Market') if authorized else None,
                      'Pick':r.get('Selected_Team') if authorized else None,'Odds':r.get('Odds_American') if authorized else None,
                      'Expected return':r.get('V55_Policy_EV') if authorized else None})
        if stale:continue
        try: items=json.loads(r.get('V55_Unified_Candidates_JSON') or '[]')
        except (TypeError,ValueError):items=[]
        if not isinstance(items,list):items=[]
        reference_counts={}
        try: details=json.loads(r.get('V55_R21_Historical_Candidates_JSON') or '[]')
        except (TypeError,ValueError):details=[]
        for h in details if isinstance(details,list) else []:
            if not isinstance(h,dict):continue
            flag=h.get('r18_direct_reference_qualification') or {}
            if flag.get('status')!='DIRECT_REFERENCE_CURRENT_SCREEN_PASS':continue
            key=(h.get('market'),h.get('side'),h.get('book'),h.get('line'),h.get('odds'),parse_time(h.get('quote_observed_at_utc')))
            reference_counts[key]=reference_counts.get(key,0)+1
        for c in items:
            if not isinstance(c,dict) or str(c.get('game_id'))!=gid:continue
            quote=parse_time(c.get('quote_utc')); oldest=parse_time(c.get('oldest_pair_quote_observed_at_utc'))
            if not (oldest and quote and oldest<=quote<=at<kickoff and at-oldest<=V55_EXECUTION_QUOTE_MAX_AGE):continue
            is_auth=authorized and c.get('bet_authority')==1
            qualified=bool(c.get('certificate_id') and c.get('validation_basis') and int(c.get('qualified_independent_families') or 0)>0 and c.get('status') not in ('CERTIFIED_OPPOSING_SIDE_VETO',))
            status='AUTHORIZED BET' if is_auth else 'QUALIFIED EDGE — NOT AUTHORIZED' if qualified else 'RESEARCH ONLY'
            refkey=(c.get('market'),c.get('side'),c.get('price_book'),c.get('price_spread'),c.get('price_odds'),quote)
            candidate.append({'Matchup':matchup,'Market':c.get('market'),'Side':c.get('team') or c.get('side'),
                'Book':c.get('price_book'),'Line':c.get('price_spread'),'Odds':c.get('price_odds'),
                'Brains':', '.join(c.get('origins') or []),'Status':status,'Reference screen passes (research)':reference_counts.get(refkey,0),
                'Expected return':c.get('validated_roi') if qualified or is_auth else None,
                'Hold':'; '.join(c.get('r4_qualification_holds') or []) or c.get('hold') or c.get('status')})
    return slate,candidate


def render_r21_published_board(st, frame, meta):
    slate,candidates=r21_dashboard_rows(frame,meta)
    st.subheader('NCAAF V5.5 — Unified Seven-Brain Board')
    st.caption('Verified backend publication · Spread / Moneyline / Totals · Research candidates are not bets.')
    stale=meta.get('publication_status')!='PASS' or (bool(slate) and all(x['Action']=='STALE' for x in slate))
    if stale:st.warning('Published snapshot is stale. Current prices, signals and betting actions are hidden until a new backend publication completes.')
    elif meta.get('r21_board_mode')=='RESEARCH_BOARD_AUTHORITY_OFF':st.info('Current research publication. Betting authority is OFF.')
    st.caption('Published: '+str(meta.get('published_at_utc','unknown'))+' · Snapshot: '+str(meta.get('snapshot_id','unknown')))
    q=meta.get('r21_qualification') or {}
    cols=st.columns(5)
    for col,label,value in zip(cols,('Upcoming games','Current candidate sides','Qualified edges (not bets)','Authorized bets','Verified historical systems'),
        (len(slate),len(candidates),sum(x['Status']=='QUALIFIED EDGE — NOT AUTHORIZED' for x in candidates),
         sum(x['Action'] in ('BET','STRONG BET') for x in slate),q.get('verified_reference_systems','—'))):col.metric(label,value)
    if slate:st.dataframe(slate,use_container_width=True,hide_index=True)
    else:st.info('No upcoming fixtures in this verified publication.')
    if not stale:
        st.markdown('**Qualified / authorized edges**')
        eligible=[c for c in candidates if c['Status']!='RESEARCH ONLY']
        if eligible:st.dataframe(eligible,use_container_width=True,hide_index=True)
        else:st.caption('No current qualified edges in this publication.')
        with st.expander('Any-brain candidates — research only',expanded=True):
            research=[c for c in candidates if c['Status']=='RESEARCH ONLY']
            if research:st.dataframe(research,use_container_width=True,hide_index=True)
            else:st.caption('No current research candidates.')
    if q:
        with st.expander('Historical qualification and seven-brain reconciliation'):
            st.json(q,expanded=False)


def r22_research_detail_rows(frame, meta, *, now=None):
    """Separate research forecast and historical diagnostic exports; never bets."""
    from ncaaf_v55_backend import V55_EXECUTION_QUOTE_MAX_AGE
    at=now or _utcnow()
    def dt(value):
        try:
            t=datetime.fromisoformat(str(value).replace('Z','+00:00'))
            return t.astimezone(timezone.utc) if t.tzinfo else None
        except (TypeError,ValueError):return None
    pub=dt(meta.get('published_at_utc'))
    if meta.get('publication_status')!='PASS' or pub is None or not -5<=(at-pub).total_seconds()/60<=180:return [],[]
    def load(value):
        try:
            v=json.loads(value or '[]');return v if isinstance(v,list) else []
        except (TypeError,ValueError):return []
    forecasts=[];history=[]
    for row in frame.to_dict('records'):
        kick=dt(row.get('Game_Start_UTC'))
        if not kick or kick<=at:continue
        matchup=row.get('Matchup')
        for f in load(row.get('V55_R22_Forecasts_JSON')):
            quote=dt(f.get('quote_observed_at_utc')); oldest=dt(f.get('oldest_pair_quote_observed_at_utc'))
            if not (oldest and quote and oldest<=quote<=at and at-oldest<=V55_EXECUTION_QUOTE_MAX_AGE):continue
            for brain,model in (f.get('models') or {}).items():
                forecasts.append({'Matchup':matchup,'Market':f.get('market'),'Side':f.get('side'),'Book':f.get('book'),
                    'Line':f.get('quoted_line'),'Odds':f.get('quoted_odds'),'Brain':brain,
                    'Projected home margin / total':model.get('predicted_home_margin_or_total'),
                    'Research probability':model.get('shadow_probability'),'Research expected return':model.get('shadow_ev_per_unit'),
                    'Captured brains':', '.join(f.get('brain_signal_families') or []),'Status':'RESEARCH ONLY'})
        for h in load(row.get('V55_R21_Historical_Candidates_JSON')):
            q=dt(h.get('quote_observed_at_utc'))
            if not q or not q<=at or at-q>V55_EXECUTION_QUOTE_MAX_AGE:continue
            diag=h.get('r6_reference_diagnostic') or {}; screen=diag.get('screen') or h.get('historical_price_screen') or {}
            ref=h.get('r18_direct_reference_qualification') or {}
            history.append({'Matchup':matchup,'Market':h.get('market'),'Side':h.get('side'),'Book':h.get('book'),
                'Line':h.get('line'),'Odds':h.get('odds'),'Systems':'; '.join('|'.join(map(str,c)) for c in h.get('components') or []),
                'Wins':screen.get('wins'),'Losses':screen.get('losses'),'Pushes':screen.get('pushes'),
                'Posterior':screen.get('posterior_prob'),'Reference status':ref.get('status'),
                'Qualification':'QUALIFIED — NOT AUTHORIZED' if h.get('eligible') else 'RESEARCH ONLY',
                'Holds':'; '.join(h.get('holds') or [])})
    return forecasts,history


def render_r22_published_board(st, frame, meta):
    import pandas as pd
    return render_r26l_published_board(st,frame,meta)

def _r82_saved_scope_display_proof(meta, opinion, joint, members, proof):
    """Accept only the existing R82 research-only decision receipt.
    Do not promote, reprice, certify, or infer any additional recommendation.
    """
    if (meta.get('r281_direct_decision',{}).get('revision')!='R68'
        or joint.get('research_disposition')!='R82_SAVED_SCOPE_MATCH'
        or len(members)!=1 or opinion.get('brain')!='SYSTEM_MINER'
        or opinion.get('market')!='spreads'
        or proof.get('method')!='R82_FIXED_RULE_QUOTED_REFERENCE'
        or proof.get('selection_verified') is not False
        or proof.get('reference_timestamp_verified') is not False
        or proof.get('rule_equivalence') is not True
        or proof.get('pregame_feature_lineage') is not True
        or proof.get('authority')!=0):
        return False
    from ncaaf_v55_r82 import TARGETS
    from ncaaf_v55_r66 import key
    def pin(x):
        return isinstance(x,str) and len(x)==64 and all(c in '0123456789abcdef' for c in x)
    database=meta.get('r281_direct_decision',{}).get('r63_database_sha256')
    if (opinion.get('system') not in TARGETS or not pin(database)
        or database!=proof.get('database_sha256') or not pin(proof.get('scope_sha256'))
        or not pin(joint.get('sample_sha256'))):
        return False
    try:
        return proof.get('scope_key')==key(members[0],'spreads',opinion.get('side'),opinion.get('line'))
    except (ValueError,TypeError,OverflowError):
        return False


def _r82c_wlp_record(source, n_key='games'):
    """Return an internally consistent historical sample, never a substitute."""
    if not isinstance(source,dict):return None
    w,l,p,n=(source.get(k) for k in ('wins','losses','pushes',n_key))
    if not all(type(x) is int and x>=0 for x in (w,l,p,n)) or not n or w+l+p!=n:return None
    return (w,l,p,n)


def _r82c_matched_history(opinion):
    """Use one explicit matched scope, including for held/PASS rows.

    Historical reference and paper WLP are never a fallback for a missing
    matched scenario. Older verified price-specific lanes may use their own
    exact opinion WLP instead of the newer R76 presentation receipt.
    """
    def pct(x):
        v=_price(x)
        return f'{v:.1%}' if v is not None else '—'
    missing={'Matched Scenario W-L-P':'—','Matched Scenario N':None,
        'Matched Scenario Win %':'—','Matched Scenario Bayesian confidence':'—',
        'Matched Scenario EV':'—','Matched Scenario lower EV':'—','Matched Scenario projected win probability':'—',
        'Matched Scenario status':'No saved matched scenario'}
    if not isinstance(opinion,dict):return missing
    ref=opinion.get('r90_reference') or {}
    scope90=ref.get('scope') or {}
    def recovered():
        values=_r82c_wlp_record(scope90)
        if not values or ref.get('authority')!=0 or any(ref.get(k)!=opinion.get(k) for k in ('market','side','book','line','odds')):return missing
        w,l,p,n=values
        return {'Matched Scenario W-L-P':f'{w}-{l}-{p}','Matched Scenario N':n,
            'Matched Scenario Win %':pct(w/(w+l) if w+l else None),
            'Matched Scenario Bayesian confidence':pct(scope90.get('posterior')),
            'Matched Scenario EV':pct(scope90.get('research_ev')),'Matched Scenario lower EV':pct(scope90.get('research_lower_ev')),
            'Matched Scenario projected win probability':'—','Matched Scenario status':scope90['basis']+' — reference only; selection/vintage not certified'}
    if opinion.get('forecast_only') is True or (opinion.get('brain') in ('CORE','STAT') and opinion.get('r88_forecast_scope_verified') is not True):
        return recovered()
    scope=opinion.get('r76_scope') or {}
    lane=opinion.get('historical_lane')
    direct=_r82c_wlp_record(opinion,'sample_games') if lane in ('R48_RANGE','R58_JOINT_RANGE','R18_PINNED_DIRECT_REFERENCE','R38_SCOPED_OPEN_TOTAL_REFERENCE') else None
    matched=_r82c_wlp_record(scope)
    if (matched and isinstance(scope,dict) and scope.get('basis') in ('r66_scope','r65_scope')
            and scope.get('side')==opinion.get('side')
            and _price(scope.get('line'))==_price(opinion.get('line'))
            and _price(scope.get('odds')) is not None
            and _price(scope.get('odds'))==_price(opinion.get('odds'))
            and (opinion.get('market')=='h2h' or _price(scope.get('line')) is not None)
            and (direct is None or direct==matched)):
        w,l,p,n=matched
        posterior,ev,lower=(scope.get(k) for k in ('posterior','research_ev','research_lower_ev'))
        if direct and opinion.get('decision') in ('TEST BET','TEST STRONG BET','SCOPED TEST BET'):
            # For a published recommendation the exact decision values are
            # the authority over presentation receipts at that same WLP.
            posterior,ev,lower=(opinion.get(k) for k in ('posterior','reference_return','reference_lower_return'))
        status=scope.get('status') or 'Saved matched research scope'
    elif direct:
        w,l,p,n=direct
        posterior,ev,lower=(opinion.get(k) for k in ('posterior','reference_return','reference_lower_return'))
        status='Published price-specific research scope'
    else:return recovered()
    return {'Matched Scenario W-L-P':f'{w}-{l}-{p}','Matched Scenario N':n,
        'Matched Scenario Win %':pct(w/(w+l) if w+l else None),
        'Matched Scenario Bayesian confidence':pct(posterior),
        'Matched Scenario EV':pct(ev),'Matched Scenario lower EV':pct(lower),
        'Matched Scenario projected win probability':pct((opinion.get('r46_projection') or {}).get('win')) if direct else '—',
        'Matched Scenario status':status}


def _r82c_full_system_history(reference):
    values=_r82c_wlp_record(reference)
    if not values:return {'Full System W-L-P':'—','Full System N':None,'Full System Win %':'—','Full System basis':'No saved full-system reference','Full System ROI at assumed -110':'—','Recorded Full System ROI':'—'}
    w,l,p,n=values
    def pct(x):
        v=_price(x)
        return f'{v:.1%}' if v is not None else '—'
    return {'Full System W-L-P':f'{w}-{l}-{p}','Full System N':n,
        'Full System Win %':f'{w/(w+l):.1%}' if w+l else '—',
        'Full System basis':reference.get('basis') or 'Saved historical reference',
        'Full System ROI at assumed -110':pct(reference.get('assumed_minus110_roi')),'Recorded Full System ROI':pct(reference.get('actual_price_roi'))}


_R82C_MATCHED_COLUMNS=['Matched Scenario W-L-P','Matched Scenario Win %','Matched Scenario N',
    'Matched Scenario Bayesian confidence','Matched Scenario EV','Matched Scenario lower EV','Matched Scenario projected win probability','Matched Scenario status']
_R82C_FULL_COLUMNS=['Full System W-L-P','Full System Win %','Full System N','Full System basis','Full System ROI at assumed -110','Recorded Full System ROI']


def r26l_decision_rows(frame, meta, *, now=None):
    """Read only backend-ranked opinions. Never turn a research row into a bet."""
    from ncaaf_v55_backend import V55_EXECUTION_QUOTE_MAX_AGE
    from zoneinfo import ZoneInfo
    at=now or _utcnow()
    published=_timestamp(meta.get('published_at_utc'))
    fresh=meta.get('publication_status')=='PASS' and not __import__('pandas').isna(published) and -5<=(at-published.to_pydatetime()).total_seconds()/60<=180
    result=[]; details=[]
    def time(x):
        t=_timestamp(x);return None if __import__('pandas').isna(t) else t.to_pydatetime()
    def percent(x):
        v=_price(x);return f'{v:.1%}' if v is not None else '—'
    def selection(r,m,side,line):
        team=r.get('Home_Team') if side=='HOME' else r.get('Away_Team') if side=='AWAY' else side.title()
        if not team or str(team).lower() in ('nan','none'):
            away,_,home=str(r.get('Matchup') or '').partition(' @ ')
            team=home if side=='HOME' else away if side=='AWAY' else side.title()
        ln=_price(line)
        return str(team)+(' ML' if m=='h2h' else (f' {ln:+g}' if m=='spreads' else f' {ln:g}') if ln is not None else '')
    frame=_r52_chronological_frame(frame)
    for r in frame.to_dict('records'):
        kick=time(r.get('Game_Start_UTC'))
        if not kick or kick<=at:continue
        base={'Game time (ET)':kick.astimezone(ZoneInfo('America/New_York')).replace(tzinfo=None),'Game':str(r.get('Matchup') or ''),'_r52_kickoff_utc':kick}
        auth=fresh and r.get('V55_Bet_Authority')==1 and r.get('V55_Bet_Decision') in ('BET','STRONG BET')
        if auth:
            q=time(r.get('Backend_Quote_Timestamp')); oldest=time(r.get('V55_Authority_Quote_Age_Basis_UTC'))
            auth=bool(q and oldest and oldest<=q<=at<kick and at-oldest<=V55_EXECUTION_QUOTE_MAX_AGE)
        auth_market=r.get('V55_Selected_Market') if auth else None
        if auth:
            result.append({**base,'Market':auth_market,'Best opinion':selection(r,auth_market,r.get('V55_Research_Selected_Side') or '',r.get('Current_Spread')),'Odds':r.get('Odds_American'),'Book':r.get('Backend_Quote_Book'),
                'Brain':'Published qualified evidence','System':r.get('V55_Active_System_Names') or 'See qualified evidence','Why':'Backend authorized; see exact qualified evidence','Historical W-L-P':'—','Win %':'—','N':None,'Bayesian confidence':'—','Model probability':'—','Research EV':'—','Certified EV':percent(r.get('V55_Policy_EV')),'Support':r.get('Confirm_Families'),'Opposition':r.get('Oppose_Families'),'Decision':r['V55_Bet_Decision'],'Certification':'Certified'} )
        try: opinions=json.loads(r.get('V55_R26L_Opinions_JSON') or '[]') if fresh else []
        except (ValueError,TypeError):opinions=[]
        seen=set()
        for o in opinions if isinstance(opinions,list) else []:
            if not isinstance(o,dict):continue
            m=o.get('market');side=o.get('side');q=time(o.get('quote_utc'));old=time(o.get('oldest_quote_utc'))
            from ncaaf_v55_r75 import effective_old
            display_old,continuity=effective_old(r.get('Game_ID') or r.get('game_id'),o,meta,at,old)
            if display_old is None:continue
            if (m not in ('spreads','totals','h2h') or m==auth_market or m in seen or o.get('bet_authority')!=0 or o.get('decision') not in ('UNCERTIFIED','PASS — CONFLICT','PASS — STAY AWAY','TEST BET','TEST STRONG BET','FORECAST ONLY','SCOPED TEST BET','PASS','NO MATCH') or
                side not in (('OVER','UNDER') if m=='totals' else ('HOME','AWAY')) or time(o.get('kickoff_utc'))!=kick or not (q and old and old<=q<=at<kick and at-display_old<=V55_EXECUTION_QUOTE_MAX_AGE) or
                not _valid_american(o.get('odds')) or (m!='h2h' and _price(o.get('line')) is None) or not o.get('system') or not o.get('signal_capture_ref') or not o.get('definition_sha256')):continue
            if meta.get('r281_direct_decision',{}).get('revision') in ('R41','R42','R43','R44','R46','R47','R48','R49','R50','R51','R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68') and at-display_old>__import__('datetime').timedelta(minutes=60):continue
            if o.get('historical_lane')=='R41_POOLED_DESCRIPTIVE_ONLY':
                if o.get('decision')!='UNCERTIFIED' or o.get('direct_test_eligible') or any(o.get(k) is not None for k in ('reference_return','reference_lower_return','reference_win_probability','model_probability','model_ev')):continue
            r46=meta.get('r281_direct_decision',{}).get('revision') in ('R46','R47','R48','R49','R50','R51','R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68')
            range48=meta.get('r281_direct_decision',{}).get('revision') in ('R48','R49','R50','R51','R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68')
            band=o.get('r48_range') or {}
            if range48 and o.get('decision') in ('TEST BET','TEST STRONG BET'):
                if (o.get('historical_lane') not in ('R48_RANGE','R58_JOINT_RANGE') or band.get('range_pass') is not True or not band.get('games')
                    or band.get('games')!=band.get('verified') or band.get('sample_sha256')!=o.get('sample_sha256')
                    or band.get('price_holds')!=[] or band.get('authority')!=0
                    or band.get('replay_ev')!=o.get('reference_return') or (o.get('r46_projection') or {}).get('r48_range')!=band):continue
            if o.get('decision')=='PASS — STAY AWAY':
                proof=o.get('r58_stay_away_proof') or {}
                if not (meta.get('r281_direct_decision',{}).get('revision') in ('R58','R63','R64','R65','R66','R68') and o.get('historical_lane')=='R58_STAY_AWAY' and proof.get('action')=='STAY_AWAY' and proof.get('authority')==0 and proof.get('source_ref') and len(str(proof.get('qualification_sha256') or ''))==64 and time(proof.get('validated_at_utc')) and time(proof['validated_at_utc'])<q and all(proof.get(k)==o.get(k) for k in ('market','side','line')) and o.get('direct_test_eligible') is False and o.get('direct_holds')==['RESEARCH_STAY_AWAY']):continue
            if o.get('historical_lane')=='R58_JOINT_RANGE' and o.get('decision')=='TEST BET':
                j=o.get('r58_joint_proof') or {};members=j.get('components') or [];joint_selection=j.get('selection') or {}
                if (meta.get('r281_direct_decision',{}).get('revision') not in ('R58','R63','R64','R65','R66','R68') or (o.get('brain')!='CROSS_BRAIN' if len(members)==2 else not (len(members)==1 and members[0].split('|')[0] not in ('CORE','STAT') and members[0].split('|')[:3]==[o.get('brain'),o.get('system'),m] and members[0].split('|')[-1]==o.get('definition_sha256'))) or j.get('authority')!=0 or j.get('decision')!='TEST BET' or j.get('holds')!=[] or not (_r82_saved_scope_display_proof(meta,o,j,members,joint_selection) or (meta.get('r281_direct_decision',{}).get('revision')=='R68' and len(members)==1 and j.get('research_disposition')=='R68_SAVED_SCOPE_MATCH' and joint_selection.get('method')=='R68_SAVED_SCOPE' and type(joint_selection.get('selection_verified')) is bool and joint_selection.get('rule_equivalence') is True and joint_selection.get('pregame_feature_lineage') is True and joint_selection.get('authority')==0 and len(str(joint_selection.get('scope_sha256','')))==64) or (joint_selection.get('selection_verified') is True and joint_selection.get('method')=='R58B_FROZEN_RESEARCH_LOOKUP' and len(str(joint_selection.get('qualification_key') or ''))==64 and len(str(joint_selection.get('qualification_sha256') or ''))==64 and joint_selection.get('source_ref') and time(joint_selection.get('validated_at_utc')) and time(joint_selection['validated_at_utc'])<q)) or len(members) not in (1,2) or len({x.split('|')[0] for x in members})!=len(members) or len(j.get('component_captures',[]))!=len(members) or not all(j['component_captures']) or j.get('sample_sha256')!=o.get('sample_sha256') or any(j.get(a)!=o.get(b) for a,b in (('market','market'),('side','side'),('book','book'),('line','line'),('odds','odds'),('quote','quote_utc'),('kickoff','kickoff_utc')))):continue
            if r46 and o.get('decision') in ('TEST BET','TEST STRONG BET'):
                projection=o.get('r46_projection') or {}
                if (not projection or projection.get('history')!=[] or projection.get('price')!=[]
                    or projection.get('win')!=o.get('reference_win_probability')
                    or projection.get('ev')!=o.get('reference_return')
                    or projection.get('lower_ev')!=o.get('reference_lower_return')
                    or projection.get('posterior')!=o.get('posterior')
                    or o.get('forecast_only') is not False):continue
            if not r46 or str(o.get('brain') or '').upper() in ('CORE','STAT'):
                if str(o.get('brain') or '').upper() in ('CORE','STAT'):
                    # Old snapshots may carry obsolete test labels. Never display
                    # standalone model forecasts as test bets or system support.
                    o={**o,'decision':'FORECAST ONLY','direct_system_valid':False,'direct_test_eligible':False,'direct_holds':['MODEL_FORECAST_ONLY'],'supporting_brains':[],'opposing_brains':[]}
                else:
                    o={**o,'supporting_brains':[x for x in (o.get('supporting_brains') or []) if str(x).upper() not in ('CORE','STAT')], 'opposing_brains':[x for x in (o.get('opposing_brains') or []) if str(x).upper() not in ('CORE','STAT')]}
            if o.get('decision')=='SCOPED TEST BET':
                scoped=meta.get('r38_final') or {}; historical=scoped.get('historical') or {}; system=historical.get('system') or {}; ev=_price(o.get('reference_return')); lower=_price(o.get('reference_lower_return')); posterior=_price(o.get('posterior')); captured=time(o.get('decision_at_utc')); opener=_price((o.get('opening_reference') or {}).get('median_open_total')); ln=_price(o.get('line'))
                if not (scoped.get('status')=='PASS_R38_SCOPED_INTEGRATION' and scoped.get('revision')=='R38' and historical.get('scoped_historical_eligible') is True and historical.get('production_qualified') is False and historical.get('global_selection_control_established') is False and scoped.get('bet_authority')==0 and o.get('bet_authority')==0 and o.get('brain')=='SYSTEM_MINER' and m=='totals' and side=='UNDER' and o.get('system')==system.get('system_id') and o.get('definition_sha256')==system.get('definition_sha256') and o.get('sample_sha256')==system.get('historical_sample_sha256') and o.get('historical_lane')=='R38_SCOPED_OPEN_TOTAL_REFERENCE' and o.get('direct_system_valid') is False and o.get('direct_test_eligible') is False and o.get('original_event_created_prospectively') is True and captured and q<=captured<=at<kick and at-display_old<=__import__('datetime').timedelta(minutes=60) and opener is not None and opener>=58 and ln is not None and ln>=opener and ev is not None and ev>=.02 and lower is not None and lower>0 and posterior is not None and posterior>=.8 and str(o.get('signal_capture_ref','')).startswith(str(scoped.get('capture_uri') or '!')+'#') and 'GLOBAL_RULE_FAMILY_AND_DATA_SCOPE_SELECTION_NOT_CONTROLLED' in (o.get('direct_holds') or [])):continue
                if scoped.get('r39_revision')=='R39':
                    ref=o.get('opening_reference') or {}; bounds=ref.get('observed_median_sensitivity') or []
                    if len(bounds)!=2 or None in (_price(bounds[0]),_price(bounds[1])) or not 58<=_price(bounds[0])<=opener<=_price(bounds[1])<=ln or ref.get('policy')!='R39_EARLIEST_EXPLICIT_PROVIDER_MEDIAN':continue
            if o.get('decision') in ('TEST BET','TEST STRONG BET'):
                if o.get('decision')=='TEST STRONG BET':
                    support=o.get('r31_independent_support') or {}
                    if not (meta.get('r281_direct_decision',{}).get('revision') in ('R31','R32','R33','R41','R42','R43','R44','R46','R47','R48','R49','R50','R51','R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68') and support.get('verified_disjoint_groups_and_games') is True and support.get('brain') not in ('CORE','STAT',o.get('brain'),None) and support.get('sample_sha256')!=o.get('sample_sha256') and len(str(support.get('sample_sha256') or ''))==64 and support.get('system') and support.get('signal_capture_ref')):continue
                ev=_price(o.get('reference_return'));lower=_price(o.get('reference_lower_return'));posterior=_price(o.get('posterior'))
                if not (meta.get('r281_direct_decision',{}).get('status')=='PASS_DIRECT_DECISION_TEST' and o.get('direct_system_valid') is True and o.get('direct_test_eligible') is True and not o.get('direct_holds') and not o.get('opposing_brains') and at-display_old<=__import__('datetime').timedelta(minutes=60 if meta.get('r281_direct_decision',{}).get('revision') in ('R33','R41','R42','R43','R44','R46','R47','R48','R49','R50','R51','R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68') else 30 if meta.get('r281_direct_decision',{}).get('revision') in ('R29','R30','R31','R32') else 15) and ev is not None and ev>=0.02 and lower is not None and lower>0 and posterior is not None and posterior>=0.8 and o.get('historical_lane') in (('R48_RANGE','R58_JOINT_RANGE') if range48 else ('R18_PINNED_DIRECT_REFERENCE',)) and len(str(o.get('sample_sha256') or ''))==64):continue
            seen.add(m);w=_price(o.get('wins'));l=_price(o.get('losses'));p=_price(o.get('pushes'))
            hist=o.get('r75_saved_history') or {}
            reference=hist.get('reference') or (o.get('r90_reference') or {}).get('full') or {};paper=hist.get('paper') or {}
            shown=reference or paper
            has_scope=None not in (w,l,p)
            if not has_scope and shown:
                w,l,p=(_price(shown.get(k)) for k in ('wins','losses','pushes'))
            history_basis=('Saved price-specific scope' if has_scope else shown.get('basis') or 'No saved W-L-P reference')
            if has_scope and o.get('historical_lane')=='R52_SCENARIO_ONLY':history_basis=str(o.get('basis') or 'Saved reference')
            winpct=w/(w+l) if w is not None and l is not None and w+l else None
            hist_n=o.get('sample_games') if has_scope else shown.get('games')
            hist_posterior=o.get('posterior') if has_scope else shown.get('posterior')
            def wlp(x):return '-'.join(str(x[k]) for k in ('wins','losses','pushes')) if all(x.get(k) is not None for k in ('wins','losses','pushes')) else '—'
            quote_status='Reconfirmed unchanged; last full decision retained' if continuity and display_old!=old else 'Original decision quote'

            trigger=o.get('r76_trigger') or {};scope=o.get('r76_scope') or {}
            trigger_values=trigger.get('values') or {}
            values_text='; '.join(str(group)+': '+', '.join(str(k)+'='+format(v,'.6g') if isinstance(v,(int,float)) else str(k)+'='+str(v) for k,v in vals.items()) for group,vals in trigger_values.items()) if trigger_values else '—'
            hold_text=', '.join((o.get('direct_holds') or []))
            if scope.get('numerical_price_pass') is True and o.get('decision')=='PASS':
                hold_text='Numerical price screen passed; '+(hold_text or 'research decision remains PASS')
            source84=o.get('r84_evidence') or {}
            r84_text=(f"{source84['component']} inputs {source84['recovered']}/{source84['games']}; component condition {source84['component_matches']}/{source84['games']}; all atoms replayed {source84['all_atoms_replayed']}/{source84['games']}" if source84 else '—')
            source85=o.get('r85_evidence') or {};replay85=source85.get('scope_replay') or {};cached85=source85.get('cached_sample') or {}
            if replay85:r84_text+=f"; R85 frozen rule replay {replay85['all_atoms_replayed']}/{replay85['games']} (vintage/selection unverified)"
            if cached85:r84_text+=f"; original sample hash verified ({cached85['games']} games)"
            r86=o.get('r86_evidence') or {}
            if meta.get('r86_backend_revision')=='R86':
                from ncaaf_v55_r86 import category as gap_category,source as gap_source
                if r86.get('pathi'):r84_text+='; R86 Pathi 12/12 retrospective firings, raw pregame replay unverified'
                if r86.get('native_definition_hash_matches'):r84_text+='; exact native definition hash found'
                if r86.get('selection_candidate_rows'):r84_text+=f"; {r86['selection_candidate_rows']} prior-selection candidate rows (scope unverified)"
                gap_holds=list(o.get('direct_holds') or [])
                gap_text='; '.join(dict.fromkeys(gap_category(h)+': '+gap_source(h) for h in gap_holds)) or '—'
                gap_categories=sorted({gap_category(h) for h in gap_holds})
            else:gap_text='—';gap_categories=[]
            r88=o.get('r88_evidence') or {}
            if meta.get('r88_backend_revision')=='R88' and r88.get('exact_sample_recovered'):
                if r88.get('comparison_status')=='R82_CORRECTED_SCOPE_LEGACY_COMPARISON' or (scope.get('status')=='R82_CORRECTED_SCOPE' and r88.get('matched_metrics_agree') is False):
                    r84_text+=f"; R88 legacy reference ({r88['reference_games']} games); active matched statistics use corrected R82 scope"
                elif r88.get('matched_metrics_agree') is False:
                    r84_text+=f"; R88 recovered reference ({r88['reference_games']} games); active metrics not reconciled"
                    gap_text=('' if gap_text=='—' else gap_text+'; ')+'Reference metrics differ from active scope'
                    gap_categories.append('VERIFICATION REQUIRED')
                else:
                    r84_text+=f"; R88 exact historical sample verified ({r88['reference_games']} games)" 
                if r88.get('priority'):
                    gap_text=('' if gap_text=='—' else gap_text+'; ')+'Original frozen rule found; selection-control not certified'
                    if o.get('decision')=='PASS' and not any(gap_category(h)=='PERFORMANCE FAIL' for h in (o.get('direct_holds') or [])):
                        gap_categories=sorted(set(gap_categories)|{'VERIFICATION REQUIRED'})
            if o.get('r91_evidence'):
                from ncaaf_v55_r91 import display as r91_display
                description=r91_display(o['r91_evidence'])
                if description:r84_text+=('; ' if r84_text!='—' else '')+description
            detail={**base,**o,'Pick':selection(r,m,side,o.get('line')),'_r73_game_id':str(r.get('Game_ID') or r.get('game_id') or '')};details.append(detail)
            result.append({**base,'Market':m,'Best opinion':detail['Pick'],'Odds':o.get('odds'),'Book':o.get('book'),'Brain':o.get('brain'),'System':o.get('system'),'Why':o.get('why'),
                'Trigger':trigger.get('description') or '—','Rule direction':trigger.get('direction') or '—','Trigger perspective':', '.join(trigger.get('trigger_perspective') or []) or '—','Trigger values':values_text,'Matched scope W-L-P':wlp(scope),'Matched scope EV':percent(scope.get('research_ev')),'Matched scope lower EV':percent(scope.get('research_lower_ev')),'Decision reason':hold_text or o.get('basis'),'Matched source recovery':r84_text,'Evidence gaps':gap_text,'_r86_gap_categories':gap_categories,
                'Historical W-L-P':f'{int(w)}-{int(l)}-{int(p)}' if None not in (w,l,p) else '—','Win %':percent(winpct),'N':hist_n,'Historical N':hist_n,'Historical basis':history_basis,'Full-history W-L-P':wlp(reference),'Paper W-L-P':wlp(paper),'Quote verification':quote_status,
                **_r82c_matched_history(o),**_r82c_full_system_history(reference),
                'Bayesian confidence':percent(hist_posterior),'Model forecast EV':percent(o.get('model_ev')),'Model probability':percent(o.get('model_probability')),'Research EV':percent(o.get('reference_return') if o.get('reference_return') is not None else o.get('model_ev')),
                'Certified EV':'—','Support':', '.join(o.get('supporting_brains') or []),'Opposition':', '.join(o.get('opposing_brains') or []),
                'Comparison range':f"{band['low']:g} to {band['high']:g}" if band.get('low') is not None else '—',
                'Exact N':band.get('exact_games'),'Range N':band.get('games'),'Verified N':band.get('verified'),
                'Rule N':band.get('full_rule_games'),'Changed grades':band.get('changed'),
                'Recorded paper ROI':percent(paper.get('actual_price_roi') if paper else (o.get('r46_record') or {}).get('paper_roi')),
                'Paper games':(o.get('r46_record') or {}).get('games') or paper.get('games'),
                'Recorded historical ROI':percent(shown.get('actual_price_roi')),'Historical ROI at assumed -110':percent(reference.get('assumed_minus110_roi')),
                'Paper through UTC':(o.get('r46_record') or {}).get('through'),
                'Independent support':', '.join(o.get('r46_support') or []) or '—',
                'Forecast ROI at assumed -110':percent((o.get('r46_model_return') or {}).get('hypothetical_roi_per_decision')),
                'Matched win probability':percent((o.get('r46_projection') or {}).get('win')),
                'Decision':'PASS' if r46 and o.get('decision') in ('UNCERTIFIED','FORECAST ONLY') and meta.get('r281_direct_decision',{}).get('revision')not in ('R63','R64','R65','R66','R68') else o.get('decision'),'Certification':('Forecast input — not standalone betting evidence' if o.get('decision')=='FORECAST ONLY' else 'Scoped research test only — not globally qualified' if o.get('decision')=='SCOPED TEST BET' else ('Saved scope — selection control verified' if (o.get('r58_joint_proof') or {}).get('selection',{}).get('selection_verified') else 'Saved scope — selection control not independently established') if (o.get('r58_joint_proof') or {}).get('research_disposition')=='R68_SAVED_SCOPE_MATCH' else 'Valid system — test only' if o.get('decision') in ('TEST BET','TEST STRONG BET') else 'Restrictions: '+', '.join(o.get('direct_holds') or []) if 'direct_holds' in o and o.get('direct_holds') else 'Uncertified — '+str(o.get('basis')))})
        if not auth and not seen:
            # Only assert NO MATCH when the backend actually published that
            # disposition. A missing/stale publication is not a no-match.
            try:scenario=json.loads(r.get('V55_R52_Scenarios_JSON') or '[]')
            except (ValueError,TypeError):scenario=[]
            no_match=bool(fresh and meta.get('r281_direct_decision',{}).get('revision') in ('R58','R63','R64','R65','R66','R68') and isinstance(scenario,list) and scenario and all(isinstance(x,dict) and x.get('decision')=='NO MATCH' for x in scenario))
            r86_game_holds=((meta.get('r86_summary') or {}).get('per_game_hold_counts') or {}).get(str(r.get('Game_ID') or r.get('game_id') or ''),{}) if meta.get('r86_backend_revision')=='R86' else {}
            r86_unranked='; '.join(str(h)+': '+str(n) for h,n in sorted(r86_game_holds.items(),key=lambda x:(-x[1],x[0])))
            result.append({**base,'Evidence gaps':r86_unranked or '—','Market':'—','Best opinion':'—','Decision':'STALE' if not fresh else 'NO MATCH' if no_match else 'PASS' if r.get('V55_R21_Priced_Game') else 'NO DATA','Why':'No fresh publication' if not fresh else 'No ranked opinion meeting research display criteria' if r.get('V55_R21_Priced_Game') else 'No verified priced fixture','Certification':'Not applicable'})
    for row in result:
        if meta.get('r85_backend_revision')=='R85':
            if row.get('Decision')=='PASS':
                reasons=str(row.get('Decision reason') or '')
                data_prefixes=('MISSING_','UNVERIFIED','NOT_IMPLEMENTED','UNAVAILABLE','NOT_VERIFIED','UNRESOLVED','R84_','LIVE_INPUT_HOLD','LOOKUP_UNAVAILABLE','NO_SAVED_PASSING_RESEARCH_DECISION','JOINT_RESEARCH_HOLD_COMPONENT_VALIDATION','NATIVE_ORIGINAL_REFERENCE_LINE_AND_EXECUTABLE_SCOPE_NOT_SAVED','NO_EXACT_HISTORICAL_REFERENCE')
                if (any(x in reasons for x in data_prefixes) and 'SAVED_NEGATIVE_REFERENCE_NOT_AUTHORIZED' not in reasons) or row.get('Why')=='No ranked opinion meeting research display criteria':row['Decision']='DATA HOLD'
            if row.get('Decision') in ('TEST BET','TEST STRONG BET') and row.get('Matched Scenario status')=='NUMERICAL_SCREEN_NOT_PASSED':
                row['Matched Scenario status']='SAVED DECISION ACCEPTED; reference screen not passed'
        if meta.get('r86_backend_revision')=='R86':
            cats=set(row.get('_r86_gap_categories') or [])
            if row.get('Why')=='No ranked opinion meeting research display criteria' and row.get('Decision') in ('PASS','DATA HOLD'):
                row['Decision']='NO RANKED OPINION';row['Evidence gaps']='No ranked opinion published; candidate holds: '+row['Evidence gaps'] if row.get('Evidence gaps') not in (None,'','—') else 'No ranked opinion published; inspect full candidate diagnostics'
            elif row.get('Decision') in ('PASS','DATA HOLD'):
                reasons=str(row.get('Decision reason') or '')
                if cats.intersection({'DATA NOT CONNECTED','VERIFICATION REQUIRED','REVIEW REQUIRED'}):row['Decision']='DATA HOLD'
                elif 'SAVED_NEGATIVE_REFERENCE_NOT_AUTHORIZED' in reasons:row['Decision']='PASS'
                elif 'SAVED DECISION ABSENT' in cats:row['Decision']='NO SAVED DECISION'
                elif 'NO SAVED MATCH' in cats:row['Decision']='NO MATCH'
                elif 'PERFORMANCE FAIL' in cats:row['Decision']='PASS'
                elif 'FORECAST ONLY' in cats:row['Decision']='FORECAST ONLY'
                elif not cats:row['Decision']='NO RANKED OPINION'
            row.pop('_r86_gap_categories',None)
        else:row.pop('_r86_gap_categories',None)
        for k,v in {**_r82c_matched_history({}),**_r82c_full_system_history({})}.items():
            row.setdefault(k,v)
    market_order={'spreads':0,'h2h':1,'totals':2}
    result.sort(key=lambda r:(r['_r52_kickoff_utc'],r['Game'].casefold(),market_order.get(r.get('Market'),3)))
    details.sort(key=lambda r:(r['_r52_kickoff_utc'],r['Game'].casefold(),market_order.get(r.get('market'),3)))
    for r in result+details:r.pop('_r52_kickoff_utc',None)
    if meta.get('r281_direct_decision',{}).get('revision')=='R68':
        for r in result:
            r['Recommendation']='BET' if r.get('Decision') in ('TEST BET','TEST STRONG BET') else 'NO MATCH' if r.get('Decision')=='NO MATCH' else 'PASS' if r.get('Decision') not in ('STALE','NO DATA','DATA HOLD','NO RANKED OPINION','NO SAVED DECISION') else r['Decision']
            if meta.get('r86_backend_revision')=='R86' and r.get('Decision')=='FORECAST ONLY':r['Recommendation']='FORECAST ONLY'
    return result,details


def _r52_chronological_frame(frame):
    if 'Game_Start_UTC' not in frame:return frame
    import pandas as pd
    out=frame.copy()
    out['_r52_kickoff_order']=pd.to_datetime(out['Game_Start_UTC'],utc=True,errors='coerce')
    out['_r52_game_order']=out.get('Matchup',pd.Series('',index=out.index)).fillna('').astype(str).str.casefold()
    return out.sort_values(['_r52_kickoff_order','_r52_game_order'],kind='stable',na_position='last').drop(columns=['_r52_kickoff_order','_r52_game_order'])


def r52_scenario_board(frame,meta,*,now=None):
    # Show only the exact publication and fresh original pairs. Stale evidence
    # remains in the downloadable cloud audit rather than appearing live.
    import pandas as pd
    at=now or _utcnow()
    if meta.get('publication_status')!='PASS' or meta.get('r281_direct_decision',{}).get('revision') not in ('R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68'):return []
    pub=_timestamp(meta.get('published_at_utc'))
    if pd.isna(pub) or not -5<=(at-pub.to_pydatetime()).total_seconds()/60<=180:return []
    result=[]
    for r in _r52_chronological_frame(frame).to_dict('records'):
        k=_timestamp(r.get('Game_Start_UTC'))
        if pd.isna(k) or k.to_pydatetime()<=at:continue
        try:items=json.loads(r.get('V55_R52_Scenarios_JSON') or '[]')
        except (ValueError,TypeError):continue
        for x in items if isinstance(items,list) else []:
            if not isinstance(x,dict) or x.get('authority')!=0 or not x.get('paired'):continue
            q=_timestamp(x.get('oldest_quote')); observed=_timestamp(x.get('quote'));kick=_timestamp(x.get('kickoff'))
            if pd.isna(q) or pd.isna(observed) or pd.isna(kick) or kick!=k or not q<=observed<=at or not 0<=(at-q.to_pydatetime()).total_seconds()<=3600:continue
            result.append({'_r52_kickoff_utc':k,'Game time (ET)':k.tz_convert('America/New_York').tz_localize(None).to_pydatetime(),'Game':r.get('Matchup'),
                'Market':x.get('market'),'Side':x.get('side'),'Brain':x.get('brain'),'System':x.get('system'),'Trigger':(x.get('r76_trigger') or {}).get('description'),'Rule direction':(x.get('r76_trigger') or {}).get('direction'),'Line':x.get('line'),'Odds':x.get('odds'),'Book':x.get('book'),
                'History basis':x.get('basis'),'Historical N':x.get('games'),'Wins':x.get('wins'),'Losses':x.get('losses'),'Pushes':x.get('pushes'),'Historical posterior':x.get('posterior'),
                'Paper evidence':x.get('paper_basis'),'Recorded paper games':x.get('paper_games'),'Recorded paper ROI':x.get('paper_roi'),'Matched range N':x.get('range_games'),'Research EV':x.get('range_ev'),'Numerical screen':('Passed — research' if x.get('range_pass') is True else 'Not passed' if x.get('range_games') else None),
                'Archived expert N':(x.get('r55_expert_reference') or {}).get('games'),'Archived expert W':(x.get('r55_expert_reference') or {}).get('wins'),'Archived expert L':(x.get('r55_expert_reference') or {}).get('losses'),'Archive opener grade matches':(x.get('r55_expert_reference') or {}).get('canonical_open_agrees'),
                'Historical ROI (assumed -110)':x.get('r65_historical_roi_assumed_minus110'),'Saved scope status':x.get('r65_scope_status'),'Research direction':x.get('r65_scope_action'),'Scope W-L-P':(' / '.join(str(x.get(k)) for k in ('r65_scope_wins','r65_scope_losses','r65_scope_pushes')) if x.get('r65_scope_wins') is not None else None),'Research lower EV':x.get('r65_projected_lower_ev'),
                **({'Recovered history':(x.get('r66_reference') or {}).get('basis'),'Recovered games':(x.get('r66_reference') or {}).get('regraded_rows'),'Recovered W-L-P':' / '.join(str((x.get('r66_reference') or {}).get(k)) for k in ('wins','losses','pushes')) if (x.get('r66_reference') or {}).get('wins') is not None else None,'Recovered ROI (assumed -110)':(x.get('r66_reference') or {}).get('assumed_minus110_roi'),'Recovered scope games':(x.get('r66_scope') or {}).get('games'),'Recovered scope W-L-P':' / '.join(str((x.get('r66_scope') or {}).get(k)) for k in ('wins','losses','pushes')) if (x.get('r66_scope') or {}).get('wins') is not None else None,'Recovered research EV':(x.get('r66_scope') or {}).get('research_ev'),'Recovered lower EV':(x.get('r66_scope') or {}).get('research_lower_ev'),'Recovered numerical pass (not a bet)':(x.get('r66_scope') or {}).get('numerical_price_pass'),'Recovered source holds':'; '.join((x.get('r66_scope') or {}).get('holds') or [])} if x.get('r66_reference') else {}),
                **({'R84 recovered inputs':(x['r84_evidence']['recovered']),'R84 matched N':x['r84_evidence']['games'],'R84 component matches':x['r84_evidence']['component_matches'],'R84 all-atom replay':x['r84_evidence']['all_atoms_replayed']} if x.get('r84_evidence') else {}),
                **({'R90 full W-L-P': ' / '.join(str(x['r90_reference']['full'].get(k)) for k in ('wins','losses','pushes')),
                    'R90 full N':x['r90_reference']['full'].get('games'),
                    'R90 matched W-L-P':' / '.join(str(x['r90_reference']['scope'].get(k)) for k in ('wins','losses','pushes')) if x['r90_reference']['scope'] else None,
                    'R90 matched N':x['r90_reference']['scope'].get('games'),'R90 matched EV':x['r90_reference']['scope'].get('research_ev'),
                    'R90 matched lower EV':x['r90_reference']['scope'].get('research_lower_ev'),'R90 matched posterior':x['r90_reference']['scope'].get('posterior'),
                    'R90 numerical screen (reference only)':x['r90_reference']['scope'].get('numerical_price_pass'),
                    'R90 source':x['r90_reference']['scope'].get('basis'),'R90 proof status':x['r90_reference']['status']} if x.get('r90_reference') else {}),
                'Decision':x.get('decision'),'Hold':'; '.join((x.get('history_holds') or [])+(x.get('price_holds') or []))})
    result.sort(key=lambda x:(x['_r52_kickoff_utc'],str(x['Game']).casefold(),{'spreads':0,'h2h':1,'totals':2}.get(x['Market'],3),str(x['Brain']),str(x['System']),str(x['Side'])))
    for r in result:r.pop('_r52_kickoff_utc',None)
    return result


def r73_recommendation_key(game,o):
    """Exact backend-selected match; include market side/price and rule identity."""
    return [str(game or ''),o.get('market'),o.get('side'),o.get('book'),_price(o.get('line')),_price(o.get('odds')),o.get('brain'),o.get('system')]


def r73_recommendation_readback(frame,meta,*,now=None,details=None):
    from collections import Counter
    if details is None:_,details=r26l_decision_rows(frame,meta,now=now)
    expected=meta.get('r73_expected_recommendations')
    visible=[r73_recommendation_key(d.get('_r73_game_id'),d) for d in details if d.get('decision') in ('TEST BET','TEST STRONG BET')]
    expected_counts=Counter(tuple(x) for x in expected or [])
    actual_counts=Counter(tuple(x) for x in visible)
    status=('LEGACY_SNAPSHOT_NO_R73_EXPECTATION' if expected is None else 'PASS' if meta.get('publication_status')=='PASS' and expected_counts==actual_counts else 'HOLD_RECOMMENDATION_DISPLAY_MISMATCH')
    return {'status':status,'snapshot_id':meta.get('snapshot_id'),'expected_count':len(expected or []),'visible_count':len(visible),
            'missing':[list(x) for x in (expected_counts-actual_counts).elements()],
            'unexpected':[list(x) for x in (actual_counts-expected_counts).elements()]}


def render_r26l_published_board(st,frame,meta):
    import pandas as pd
    decision,details=r26l_decision_rows(frame,meta)
    fast=(meta.get('r281_direct_decision') or {}).get('revision')=='R68'
    slate,candidates=([],[]) if fast else r21_dashboard_rows(frame,meta)
    if fast:
        at=_utcnow();slate=[r for r in frame.to_dict('records') if (k:=_timestamp(r.get('Game_Start_UTC'))) is not None and k>at]
    q=meta.get('r21_qualification') or {}
    st.subheader('NCAAF V5.5 — Decision Board')
    st.caption('Best available research opinion per priced game and market. Research estimates are not certified betting recommendations. Publication: '+str(meta.get('published_at_utc','unknown')))
    if meta.get('publication_status')!='PASS':st.warning('Stale publication: current opinions and prices are hidden.')
    elif 'V55_R26L_Opinions_JSON' not in frame.columns:st.warning('This snapshot predates R26L. A fresh R26L backend publication is required for ranked opinions.')
    elif meta.get('r281_direct_decision',{}).get('revision')=='R68' and meta.get('r281_direct_decision',{}).get('status')=='PASS_DIRECT_DECISION_TEST':st.info('R68 saved research matched to current prices — '+str(sum(r.get('Recommendation')=='BET' for r in decision))+' current research recommendations. Selection validation is shown per row; betting authority OFF.')
    elif meta.get('r281_direct_decision',{}).get('status')=='PASS_DIRECT_DECISION_TEST':st.info((meta['r281_direct_decision'].get('revision') if meta['r281_direct_decision'].get('revision') in ('R29','R30','R31','R32','R33','R41','R42','R43','R44','R46','R47','R48','R49','R50','R51','R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68') else 'R28.1')+' direct qualification test — '+str(meta['r281_direct_decision'].get('valid_systems',0))+' valid systems; TEST BET / TEST STRONG BET are simulations only. Betting authority OFF.')
    elif meta.get('r21_board_mode')=='RESEARCH_BOARD_AUTHORITY_OFF':st.info('Betting authority OFF — uncertified research only.')
    if fast:
        st.subheader('Current research BET recommendations')
        receipt=r73_recommendation_readback(frame,meta,details=details)
        bets=[r for r in decision if r.get('Recommendation')=='BET']
        st.caption(('R80B board' if meta.get('r80b_backend_revision')=='R80B' else 'R80 board' if meta.get('r80_backend_revision')=='R80' else 'R76 board' if meta.get('r76_backend_revision')=='R76' else 'R75 board' if meta.get('r75_backend_revision')=='R75' else 'R74 board' if meta.get('r74_backend_revision')=='R74' else 'R73 board')+' · Snapshot '+str(meta.get('snapshot_id','unknown'))+' · '+str(len(bets))+' current recommendations · Betting authority OFF. Research returns are estimates, not guaranteed or certified wins.')
        if bets:
            cols=['Recommendation','Game time (ET)','Game','Best opinion','Odds','Book']+_R82C_MATCHED_COLUMNS+['Brain','Certification']
            if meta.get('r75_backend_revision')=='R75':cols+=['Quote verification']
            if meta.get('r76_backend_revision')=='R76':cols+=['Trigger','Rule direction']
            cols+=_R82C_FULL_COLUMNS
            st.dataframe(pd.DataFrame(bets).reindex(columns=cols),use_container_width=True,hide_index=True)
        else:st.info('No current research BET rows meet the existing display checks.')
        if receipt['status']=='HOLD_RECOMMENDATION_DISPLAY_MISMATCH':
            st.warning(f"Published {receipt['expected_count']} research BET rows; currently visible {receipt['visible_count']}. A quote may have expired, a game may have started, or a display check rejected the row. Expired or changed quotes are not treated as current; unchanged quotes require fresh observations.")
        elif receipt['status']=='LEGACY_SNAPSHOT_NO_R73_EXPECTATION':
            st.caption('Previous backend snapshot: a successful R73 refresh is needed for exact recommendation readback.')
    if meta.get('publication_status')=='PASS' and meta.get('r281_direct_decision',{}).get('revision') in ('R46','R47','R48','R49','R50','R51','R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68'):
        with st.expander('Historical evidence by brain'):
            st.caption('CORE and STAT remain forecast only. The -110 sensitivity uses decisive outcomes only and does not establish a return at recorded prices.')
            brain_key='r52_by_brain' if meta['r281_direct_decision'].get('revision')=='R68' else 'r46_by_brain'
            st.dataframe(pd.DataFrame.from_dict(meta['r281_direct_decision'].get(brain_key,{}),orient='index').fillna(0),use_container_width=True)
            linked=(meta.get('r281_direct_decision') or {}).get('r51_current',[])
            if linked:
                st.caption('Research only. Games and paper ROI use earlier settled captures of the same definition. Matched counts use the same side and nearby lines. Archive-only counts lack proof of the original trigger. Multiple books can cover one game.')
                evidence=pd.DataFrame(linked).drop(columns=['odds','book','authority'],errors='ignore').drop_duplicates()
                st.dataframe(evidence,use_container_width=True,hide_index=True)
    historical44=(meta.get('r281_direct_decision') or {}).get('r44_historical') or {}
    if historical44 and meta.get('publication_status')=='PASS':
        if historical44.get('status')=='EVALUATED':
            st.caption(f"Historical statistical passes {historical44.get('statistically_qualified',0)} · Methodology passes {historical44.get('methodology_passes',0)} · Fully qualified {historical44.get('direct_valid',0)}")
        else:st.warning('R44 historical evidence is incomplete. Review the audit receipt.')
    if meta.get('r38_final',{}).get('status')=='PASS_R38_SCOPED_INTEGRATION' and meta.get('publication_status')=='PASS':st.info(('R40' if meta.get('r38_final',{}).get('r40_revision')=='R40' else 'R39' if meta.get('r38_final',{}).get('r39_revision')=='R39' else 'R38')+': one restricted-family historical system linked. SCOPED TEST BET is a research simulation, not a fully qualified bet. Betting authority OFF.')
    cols=st.columns(5)
    is_r68=meta.get('r281_direct_decision',{}).get('revision')=='R68'
    last_label='Research recommendations' if is_r68 else 'Historical systems passed'
    last_value=sum(r.get('Recommendation')=='BET' for r in decision) if is_r68 else q.get('statistically_qualified_reference_systems','—')
    for col,label,value in zip(cols,('Upcoming games','Priced games','Ranked research opinions','Authorized bets',last_label),(len(slate),q.get('scored_games','—'),len(details),sum(r.get('Decision') in ('BET','STRONG BET') for r in decision),last_value)):col.metric(label,value)
    views=['Decision Board','Seven Brains','Historical Research','Diagnostics']
    if fast:
        from contextlib import nullcontext
        active=views.index(st.radio('View',views,horizontal=True,key='r70_board_view',label_visibility='collapsed'))
        tabs=[nullcontext() for _ in views]
    else:
        active=None
        tabs=st.tabs(views)
    if active is None or active==0:
        with tabs[0]:
            if decision:
                df=pd.DataFrame(decision)
                show=['Game time (ET)','Game','Market','Best opinion','Odds','Book']+_R82C_MATCHED_COLUMNS+['Decision','Decision reason','Brain','System','Certification','Why','Model probability','Model forecast EV']
                if meta.get('r281_direct_decision',{}).get('revision') in ('R46','R47','R48','R49','R50','R51','R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68'):
                    if meta['r281_direct_decision']['revision'] in ('R48','R49','R50','R51','R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68'):
                        show.extend(['Comparison range','Rule N','Exact N','Range N','Verified N','Changed grades'])
                    show.extend(['Recorded paper ROI','Paper games','Paper through UTC','Independent support','Forecast ROI at assumed -110'])
                if meta.get('r281_direct_decision',{}).get('revision')=='R68':show.insert(0,'Recommendation')
                if meta.get('r84_backend_revision')=='R84':show.insert(show.index('Decision reason')+1,'Matched source recovery')
                if meta.get('r86_backend_revision')=='R86':show.insert(show.index('Decision reason')+1,'Evidence gaps')
                show+=_R82C_FULL_COLUMNS
                if meta.get('r75_backend_revision')=='R75':
                    show+=['Paper W-L-P','Quote verification']
                if meta.get('r76_backend_revision')=='R76':
                    show[show.index('Why'):show.index('Why')]=['Trigger','Rule direction','Trigger perspective','Trigger values']
                for c in show:
                    if c not in df:df[c]=None
                st.dataframe(df[show],use_container_width=True,hide_index=True,column_config={'Why':st.column_config.TextColumn('Why',width='large'),'System':st.column_config.TextColumn('System',width='medium'),'Certification':st.column_config.TextColumn('Certification',width='large')})
                if meta.get('r281_direct_decision',{}).get('revision') in ('R46','R47','R48','R49','R50','R51','R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68'):
                    st.caption('Matched Scenario is the saved side/line sample evaluated at the current quote. Win % excludes pushes; N includes them. A blank match means no matched sample is available, not zero wins. Full System is the separate broader reference. Matched numerical results can remain PASS when evidence or selection controls are held. Recorded paper ROI cannot qualify a recommendation.')
                    if meta['r281_direct_decision']['revision'] in ('R48','R49','R50','R51','R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68'):
                        st.caption('Range replay uses historical final scores at the displayed line. Range N counts nearby saved lines. Verified N counts accepted pregame grade references. R49 includes pinned archive lines without exact timestamps. Pooled opinions show whole-rule records. Replay returns are hypothetical.')
                    else:st.caption('The matched probability and research EV use historical results for this side and line at the displayed odds. PASS includes unverified matches. Only independent, qualified support at the same quote can produce TEST STRONG BET.')
                else:st.caption('Ranking fixes the historical source lane before comparing outcomes, then prioritizes passing research screens by lower repriced return, posterior and sample size. CORE and STAT are forecast inputs only; passing system opinions take priority. Opposing passing system directions remain PASS — CONFLICT. Reference return is hypothetical, not historical realized ROI; model EV uses a different probability basis. Support is descriptive, not certified independence.')
            else:st.caption('No upcoming fixtures in this verified publication.')
            if details:
                with st.expander('Selected opinion evidence and specific certification holds',expanded=False):
                    st.dataframe(pd.DataFrame([{k:d.get(k) for k in ('Game','Pick','brain','system','basis','historical_lane','sample_games','posterior_baseline','reference_win_probability','reference_return','reference_lower_return','model_ev','supporting_brains','opposing_brains','r46_record','r46_joint','quote_utc','signal_capture_ref','definition_sha256','sample_sha256','holds')} for d in details]),use_container_width=True,hide_index=True)
    if active is None or active==1:
        with tabs[1]:
            f=q.get('r26k_unified_grade_by_family') or {}; h=q.get('r26k_system_qualification_by_family') or {}; counts=q.get('exact_current_capture_counts') or {}
            st.dataframe([{'Brain':b,'Current captures':counts.get(b,0),'Picks traced':f.get(b,{}).get('traced_picks',0),'Research graded':f.get(b,{}).get('any_research_graded_picks',0),'Statistical passes':h.get(b,{}).get('statistical_passes',0),'Linked passes':h.get(b,{}).get('linked_statistical_passes',0),'Proofs ready':h.get(b,{}).get('production_proofs_ready',0)} for b in ('CORE','STAT','SYSTEM_MINER','PATHI','BIG_AL','PREDICTION_TRACKER','MARKET_RICH')],use_container_width=True,hide_index=True)
            if meta.get('r281_direct_decision',{}).get('revision') in ('R52','R53','R54','R55','R56','R57','R58','R63','R64','R65','R66','R68'):
                st.markdown('**All triggered live systems**')
                sr=r52_scenario_board(frame,meta)
                st.caption('One row per current game, side, market and rule definition. Unbound archived history is descriptive; only the existing final decision engine can qualify a test bet.')
                if sr:st.dataframe(pd.DataFrame(sr),use_container_width=True,hide_index=True)
                else:st.caption('No fresh paired R52 scenarios in this publication. Review the full audit and producer coverage.')
            if fast:_,candidates=r21_dashboard_rows(frame,meta)
            with st.expander('All current brain/quote candidates',expanded=False):
                if candidates:st.dataframe(pd.DataFrame(candidates),use_container_width=True,hide_index=True)
    if active is None or active==2:
        with tabs[2]:
            st.caption('Historical statistical passes do not grant betting authority. Exact sample, definition, selection controls, feature vintage and price scope still matter.')
            st.write({'Verified historical systems':q.get('verified_reference_systems',0),'Statistically passing':q.get('statistically_qualified_reference_systems',0),'Production proofs ready':q.get('historical_proof_ready',0),'Verified methodology':q.get('verified_methodology_count',0)})
            if q.get('historical_hold_counts'):st.dataframe([{'Hold':k,'Count':v} for k,v in sorted(q['historical_hold_counts'].items(),key=lambda x:-x[1])],use_container_width=True,hide_index=True)
            with st.expander('Full historical system evidence',expanded=False):
                _,history=r22_research_detail_rows(frame,meta)
                if history:
                    hd=pd.DataFrame(history);st.dataframe(hd,use_container_width=True,hide_index=True)
                    st.download_button('Download historical evidence',hd.to_csv(index=False),file_name='ncaaf_r26l_history.csv',mime='text/csv',key='r26l_history')
    if active is None or active==3:
        with tabs[3]:
            with st.expander('All model forecasts and individual sportsbook quotes',expanded=False):
                forecasts,_=r22_research_detail_rows(frame,meta)
                if forecasts:
                    fd=pd.DataFrame(forecasts);st.dataframe(fd,use_container_width=True,hide_index=True)
                    st.download_button('Download forecasts',fd.to_csv(index=False),file_name='ncaaf_r26l_forecasts.csv',mime='text/csv',key='r26l_forecasts')
            with st.expander('Full publication and qualification diagnostics',expanded=False):st.json(q,expanded=False)

