"""R74: scanner dispatches the existing canonical Cloud Run job, never publishes.
The only new writes are Cloud Run executions; the worker owns board publication.
"""
import os,json,uuid
from datetime import datetime,timezone
JOB='projects/sharplogger/locations/us-east4/jobs/sharp-train-job'
URL='https://run.googleapis.com/v2/'+JOB
ENV={'NCAAF_V55_BET_AUTHORITY_MODE': 'OFF', 'NCAAF_V55_CUTOVER_MODE': 'RESEARCH_BOARD', 'NCAAF_V55_R21_PUBLISH_RESEARCH_BOARD': '1', 'NCAAF_V55_LIVE_AUDIT_PRODUCER_ENABLED': '1', 'NCAAF_V55_R5_CAPTURE_MODEL_ORIGINS': '1', 'NCAAF_V55_R10_REUSE_R9_MARKET': '1', 'NCAAF_V55_PT_DISPERSION_RESEARCH': '1', 'NCAAF_V55_SAVED_HISTORY_REBUILD_R2': '0', 'NCAAF_V55_R281_DECISION_TEST': '1', 'NCAAF_V55_R33_DIRECT_ONLY': '1', 'NCAAF_V55_R54_RECORD_INPUTS': '1', 'NCAAF_V55_R63_CANONICAL': '1', 'NCAAF_V55_R67_ENABLED': '0', 'NCAAF_V55_R68_DATABASE_SHA256': 'a41903f6c23cba23c2d02a72b5608a2e7e1df77db2259e53bf7957c5ea32bc23', 'NCAAF_V55_RESEARCH_REGISTRY_URI': 'gs://sharp-models/research/ncaaf/v55/qualification_evidence/persistent_research_registry/bdc8782c4169dc545d9b03b3ad5d2f16a13a232c81e44b4e4cc41a1604a03dc6.json.gz', 'NCAAF_V55_RESEARCH_REGISTRY_SHA256': 'bdc8782c4169dc545d9b03b3ad5d2f16a13a232c81e44b4e4cc41a1604a03dc6', 'NCAAF_V55_SAVED_HISTORY_URI': 'gs://sharp-models/research/ncaaf/v55/unified_historical_evidence/r2/67606d264ea4944a31c2b44774d967afed659414abb94853bac3955d97c52537.json.gz', 'NCAAF_V55_SAVED_HISTORY_SHA256': '67606d264ea4944a31c2b44774d967afed659414abb94853bac3955d97c52537', 'NCAAF_V55_R29_ENABLED': '1', 'NCAAF_V55_R30_ENABLED': '1', 'NCAAF_V55_R31_ENABLED': '1', 'NCAAF_V55_R32_ENABLED': '1', 'NCAAF_V55_R33_ENABLED': '1', 'NCAAF_V55_R38_ENABLED': '1', 'NCAAF_V55_R39_ENABLED': '1', 'NCAAF_V55_R40_ENABLED': '1', 'NCAAF_V55_R41_ENABLED': '1', 'NCAAF_V55_R42_ENABLED': '1', 'NCAAF_V55_R43_ENABLED': '1', 'NCAAF_V55_R44_ENABLED': '1', 'NCAAF_V55_R46_ENABLED': '1', 'NCAAF_V55_R47_ENABLED': '1', 'NCAAF_V55_R48_ENABLED': '1', 'NCAAF_V55_R49_ENABLED': '1', 'NCAAF_V55_R50_ENABLED': '1', 'NCAAF_V55_R51_ENABLED': '1', 'NCAAF_V55_R52_ENABLED': '1', 'NCAAF_V55_R53_ENABLED': '1', 'NCAAF_V55_R54_ENABLED': '1', 'NCAAF_V55_R55_ENABLED': '1', 'NCAAF_V55_R58_ENABLED': '1', 'NCAAF_V55_R64_ENABLED': '1', 'NCAAF_V55_R65_ENABLED': '1', 'NCAAF_V55_R66_ENABLED': '1', 'NCAAF_V55_R68_ENABLED': '1', 'SPORT': 'NCAAF', 'MARKET': 'ncaaf_v55_live_audit', 'TRAIN_MODE': '0', 'NCAAF_CFBD_ARCHIVE_RESEARCH_ENABLED': '0', 'NCAAF_CFBD_AUTO_REFRESH': '0', 'NCAAF_CFBD_FORCE_REFRESH': '0', 'NCAAF_V55_R70_ENABLED': '1', 'NCAAF_V55_R71_ENABLED': '1', 'NCAAF_V55_R72_ENABLED': '1', 'NCAAF_V55_R73_ENABLED': '1', 'NCAAF_V55_R70_CFBD_MAX_AGE_HOURS': '3', 'NCAAF_V55_RESEARCH_STATUS_ENABLED': '0', 'NCAAF_V55_RESEARCH_STATUS_PUBLISH': '0', 'NCAAF_V55_R26_RECOVER_HISTORY': '0', 'NCAAF_V55_R26I_PHASE1': '0', 'NCAAF_V55_R26G_REVIEW_SYSTEMS': '0', 'NCAAF_V55_R26G_VERIFY_BIGAL': '0', 'NCAAF_V55_R25_VERIFY_CFBD_CHRONOLOGY': '0', 'NCAAF_V55_R74_ENABLED': '1', 'NCAAF_V55_R74_DISPATCH': '0', 'NCAAF_V55_R74_CFBD_READ_ONLY': '1', 'NCAAF_V55_R74_CFBD_MAX_AGE_HOURS': '3', 'NCAAF_V55_R74_MAINTENANCE_DUE_HOURS': '2.5'}
def utcnow():return datetime.now(timezone.utc)

def resolve_cfbd_season(now=None):
    """One football season for refresh, fixture lookup and scoring.

    July 1 Eastern is the offseason preparation boundary; January bowl
    and playoff fixtures remain in the preceding season. Explicit operator
    overrides are retained for verified repair/maintenance executions.
    """
    from zoneinfo import ZoneInfo
    at=now or utcnow()
    if at.tzinfo is None or at.utcoffset() is None:raise ValueError('R89_SEASON_TIMEZONE_REQUIRED')
    explicit=os.getenv('NCAAF_CFBD_REFRESH_SEASON')
    if explicit is not None and explicit.strip():
        value=int(explicit)
        if not 1900<=value<=2100:raise ValueError('R89_INVALID_CFBD_SEASON')
        return value
    local=at.astimezone(ZoneInfo('America/New_York'))
    return local.year if local.month>=7 else local.year-1

def worker_env(route='ncaaf_v55_live_audit',marker=None,*,r76=True,r78=False,r79=False,r80=False,now=None):
    if route not in ('ncaaf_v55_live_audit','ncaaf_cfbd_refresh'):raise ValueError('R74_INVALID_ROUTE')
    values={**ENV,'NCAAF_V55_R75_ENABLED':'1','MARKET':route,'NCAAF_V55_R68_AUDIT_RUN_ID':marker or uuid.uuid4().hex}
    values['NCAAF_CFBD_REFRESH_SEASON']=str(resolve_cfbd_season(now))
    if route=='ncaaf_cfbd_refresh':
        values.update(NCAAF_V55_R74_CFBD_READ_ONLY='0',NCAAF_CFBD_AUTO_REFRESH='1',
                      NCAAF_CFBD_FORCE_REFRESH='0',NCAAF_CFBD_MAX_AGE_HOURS=ENV['NCAAF_V55_R74_MAINTENANCE_DUE_HOURS'])
    if r76:
        values['NCAAF_V55_R76_ENABLED']='1'
        values['NCAAF_V55_R78_ENABLED']='1' if r78 and route=='ncaaf_v55_live_audit' else '0'
        values['NCAAF_V55_R79_ENABLED']='1' if r79 and route=='ncaaf_v55_live_audit' else '0'
        if route=='ncaaf_v55_live_audit':values.update(NCAAF_V55_R76_REFRESH_THEN_SCORE='1',NCAAF_CFBD_AUTO_REFRESH='1',NCAAF_V55_R70_CFBD_MAX_AGE_HOURS=ENV['NCAAF_V55_R74_MAINTENANCE_DUE_HOURS'])
    if r80:
        if not r76:raise ValueError('R80_REQUIRES_R76')
        values.update(NCAAF_V55_R80_ENABLED='1',NCAAF_V55_R80B_SPREAD_REPAIR='1',NCAAF_V55_R79_ENABLED='1' if route=='ncaaf_v55_live_audit' else '0',
                      NCAAF_V55_R78_ENABLED='0',NCAAF_V55_R76_REFRESH_THEN_SCORE='0',
                      NCAAF_V55_R74_MAINTENANCE_DUE_HOURS='2',NCAAF_V55_R70_CFBD_MAX_AGE_HOURS='3')
        if route=='ncaaf_v55_live_audit':values.update(NCAAF_CFBD_AUTO_REFRESH='0',NCAAF_V55_R74_CFBD_READ_ONLY='1')
        else:values.update(NCAAF_CFBD_MAX_AGE_HOURS='2')
    else:values.update(NCAAF_V55_R80_ENABLED='0',NCAAF_V55_R80B_SPREAD_REPAIR='0')
    values['NCAAF_V55_R82_ENABLED']='0'
    values['NCAAF_V55_R84_ENABLED']='0'
    values['NCAAF_V55_R88_ENABLED']='0'
    if r80 and route=='ncaaf_v55_live_audit' and os.getenv('NCAAF_V55_R82_ENABLED')=='1':
        pin=os.getenv('NCAAF_V55_R82_DATABASE_SHA256','')
        if len(pin)!=64 or any(c not in '0123456789abcdef' for c in pin):raise ValueError('R82_PIN_REQUIRED')
        values.update(NCAAF_V55_R82_ENABLED='1',NCAAF_V55_R68_DATABASE_SHA256=pin)
        if os.getenv('NCAAF_V55_R84_ENABLED')=='1':values['NCAAF_V55_R84_ENABLED']='1'
        if os.getenv('NCAAF_V55_R88_ENABLED')=='1':
            if values['NCAAF_V55_R84_ENABLED']!='1':raise ValueError('R88_REQUIRES_R84')
            values['NCAAF_V55_R88_ENABLED']='1'
    return values

def cfbd_state(bq,gcs,bucket,*,max_age=None,verify=True,now=None):
    # Same validated completed-pull clock and warehouse checks as the existing loader.
    import ncaaf_cfbd_warehouse_loader_v2 as loader
    at=now or utcnow()
    season=resolve_cfbd_season(at)
    project=os.getenv('GCP_PROJECT','sharplogger')
    dataset=os.getenv('NCAAF_V55_SOURCE_DATASET','sharp_data')
    table=loader.DEFAULT_TABLE
    max_age=float(max_age if max_age is not None else ENV['NCAAF_V55_R74_CFBD_MAX_AGE_HOURS'])
    if not 0<max_age<=168:raise ValueError('R74_INVALID_CFBD_MAX_AGE')
    if os.getenv('NCAAF_V55_R80_ENABLED')=='1':
        # Do not treat a partially refreshed archive as a completed warehouse
        # generation. An outstanding writer lease is never removed by live scoring.
        lease=gcs.bucket(bucket).blob('research/ncaaf/v55/cfbd_refresh/active_lease.json')
        if lease.exists():
            lease.reload()
            document=json.loads(lease.download_as_text(if_generation_match=int(lease.generation)))
            until=datetime.fromisoformat(document['expires_utc'].replace('Z','+00:00'))
            if until.tzinfo is None:raise ValueError('R80_LEASE_TIME_INVALID')
            return {'status':'HOLD_R80_CFBD_WRITER_LEASE' if until>at else 'HOLD_R80_CFBD_EXPIRED_WRITER_LEASE','age_hours':None,'season':season,'api_calls':0,'expires_utc':until.isoformat()}
        stamp=loader._cfbd_verified_refresh_clock(gcs,bucket,season=season,project=project,dataset=dataset,table=table)
        source='VERIFIED_SUCCESS_RECEIPT'
    else:stamp,source=loader._cfbd_effective_refresh_clock(bq,gcs,bucket,season=season,project=project,dataset=dataset,table=table)
    age=(at-stamp).total_seconds()/3600 if stamp else None
    out={'status':'HOLD_R74_CFBD_MAINTENANCE_REQUIRED','age_hours':round(age,3) if age is not None else None,
         'latest_games_pull_utc':stamp.isoformat() if stamp else None,'freshness_source':source,'season':season,'api_calls':0}
    if age is None or age<0 or age>max_age:return out
    if verify:
        fixtures=loader._cfbd_verify_current_season(bq,project,dataset,table,season)
        out.update(fixtures)
        if fixtures['r26f_conference_streak']['status']!='PASS_R26F_CONFERENCE_STREAK_WAREHOUSE_READBACK':return out
    out['status']='PASS_ALREADY_FRESH'
    return out

def active_executions(session):
    # Fail closed if listing fails or is truncated. No speculative duplicate run.
    token=None;active=[]
    for _ in range(30):
        args={'pageSize':100}
        if token:args['pageToken']=token
        resp=session.get(URL+'/executions',params=args,timeout=25)
        resp.raise_for_status();doc=resp.json()
        for e in doc.get('executions',[]):
            terminal=any(c.get('type')=='Completed' and c.get('state') in ('CONDITION_SUCCEEDED','CONDITION_FAILED') for c in e.get('conditions',[]))
            if not e.get('completionTime') and not terminal:
                active.append(e.get('name','UNKNOWN'))
        token=doc.get('nextPageToken')
        if active or not token:return active
    raise RuntimeError('R74_EXECUTION_LIST_TRUNCATED')

def dispatch(*,storage_client=None,bq_client=None,bucket_name=None,log_func=None,session=None,r76=True):
    import logging
    log=log_func or logging.info
    from google.cloud import bigquery,storage
    bucket=bucket_name or os.getenv('MODEL_BUCKET','sharp-models')
    if session is None:
        import google.auth
        from google.auth.transport.requests import AuthorizedSession
        credentials,_=google.auth.default(scopes=['https://www.googleapis.com/auth/cloud-platform'])
        session=AuthorizedSession(credentials)
    r80=os.getenv('NCAAF_V55_R80_ENABLED')=='1'
    summary={'status':'PASS','rows':0,'priced_games':0,'publication_pending':True,'bet_authority':0,'revision':'R80' if r80 else 'R76' if r76 else 'R74'}
    try:
        active=active_executions(session)
        if active:
            summary.update(dispatch_status='EXISTING_JOB_ACTIVE',active_executions=active)
        else:
            decision_at=utcnow()
            # Maintenance is a separate existing job route. Use the verified age
            # to launch it before the worker's stricter 3h read-only cutoff.
            if r80:
                state=cfbd_state(bq_client or bigquery.Client(project='sharplogger'),
                                 storage_client or storage.Client(project='sharplogger'),bucket,max_age=2,verify=False,now=decision_at)
                if state['status']=='HOLD_R80_CFBD_WRITER_LEASE':
                    summary.update(status='HOLD_R80_CFBD_WRITER_LEASE',dispatch_status='NO_LIVE_OR_MAINTENANCE_DISPATCH',cfbd=state)
                    log('[NCAAF-V55-R74-DISPATCH] '+json.dumps(summary,sort_keys=True,default=str))
                    return summary
                route='ncaaf_v55_live_audit' if state['status']=='PASS_ALREADY_FRESH' else 'ncaaf_cfbd_refresh'
            elif r76:
                state={'status':'CHECK_IN_CANONICAL_LIVE_WORKER'}
                route='ncaaf_v55_live_audit'
            else:
                state=cfbd_state(bq_client or bigquery.Client(project='sharplogger'),
                                 storage_client or storage.Client(project='sharplogger'),bucket,max_age=float(ENV['NCAAF_V55_R74_MAINTENANCE_DUE_HOURS']),now=decision_at)
                route='ncaaf_v55_live_audit' if state['status']=='PASS_ALREADY_FRESH' else 'ncaaf_cfbd_refresh'
            env=worker_env(route,r76=r76,r80=r80,now=decision_at)
            request={'overrides':{'containerOverrides':[{'env':[{'name':k,'value':v} for k,v in env.items()]}]}}
            # No POST retry: on an ambiguous network failure the next scanner
            # cycle will list current executions first.
            result=session.post(URL+':run',json=request,timeout=25)
            result.raise_for_status()
            op=result.json()
            if not op.get('name') or op.get('error'):raise RuntimeError('R74_JOB_OPERATION_NOT_ACCEPTED')
            summary.update(dispatch_status='LIVE_JOB_DISPATCHED' if route=='ncaaf_v55_live_audit' else 'CFBD_MAINTENANCE_DISPATCHED',
                           operation=op['name'],route=route,marker=env['NCAAF_V55_R68_AUDIT_RUN_ID'],cfbd=state)
    except Exception as exc:
        summary.update(status='HOLD_R74_DISPATCH',dispatch_status='HOLD_NO_LEGACY_FALLBACK',error=type(exc).__name__+':'+str(exc)[:350])
    log('[NCAAF-V55-R74-DISPATCH] '+json.dumps(summary,sort_keys=True,default=str))
    return summary

def refresh_then_verify(bq,gcs,bucket,refresh,log):
    """One existing live job: check due age, refresh only if due, verify readback."""
    before=cfbd_state(bq,gcs,bucket,max_age=float(ENV['NCAAF_V55_R74_MAINTENANCE_DUE_HOURS']))
    if before['status']=='PASS_ALREADY_FRESH':
        log('[NCAAF-V55-R76-CFBD] FRESH_NO_MAINTENANCE')
        return before
    result=refresh()
    if result.get('status') not in ('PASS_ALREADY_FRESH','PASS_REFRESHED'):
        raise RuntimeError('R76_CFBD_REFRESH_NOT_VERIFIED')
    verified=cfbd_state(bq,gcs,bucket)
    if verified['status']!='PASS_ALREADY_FRESH':raise RuntimeError('R76_CFBD_POST_REFRESH_READBACK_HOLD')
    log('[NCAAF-V55-R76-CFBD] VERIFIED_MAINTENANCE_THEN_SCORE')
    return verified
