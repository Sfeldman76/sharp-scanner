"""Immutable research lookup. No production proof creation or authorization."""
import json, hashlib, gzip, math, os
from collections import Counter, defaultdict
from datetime import timedelta
from functools import lru_cache

SCHEMA='V55_R26L3_PERSISTENT_RESEARCH_REGISTRY_V1'

def sha_bytes(raw):return hashlib.sha256(raw).hexdigest()
def encode(doc):return json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def line_key(side,line):
    x=float(line)
    return side+'|'+(0.0 if x==0 else x).hex()

def build(docs,hashes,history,systems,q,b,history_sha):
    records={}; indexed=0
    passing={r['key']:r for r in systems}
    for key,h in sorted(history.items()):
        _,screen=b._v55_r4_history_screen(h)
        fam,sid,m=key.split('|'); s=passing.get(key,{})
        rec={'family':fam,'system_id':sid,'market':m,'historical_sample_sha256':b.sha(b._v55_r4_occurrence_rows(h)),
             'historical_screen':screen,'sample_games':len(h),'statistical_qualification':s.get('statistical_qualification','NOT_QUALIFIED_FOR_ATS_TOTALS'),
             'definition_sha256':s.get('declared_definition_sha256'),'production_holds':s.get('production_evidence_holds',['STATISTICAL_OR_MARKET_SCOPE_HOLD']),
             'reference_basis_counts':s.get('historical_reference_basis_counts',{}),'atoms':s.get('source_scope',{}).get('atoms',[]),
             'production_certified':False,'strata':{}}
        if rec['definition_sha256'] and key in passing:
            if fam in ('CORE','STAT'):
                link=q['r11_model_recipe_linkage']['links'][key]
                rec['model_artifact_sha256']=link['model_artifact_sha256'];rec['recipe_sha256']=link['recipe_sha256']
            if fam=='SYSTEM_MINER':rec['library_sha256']=hashes[2]
            groups=defaultdict(dict)
            for k,v in h.items():groups[line_key(v[0],v[1])][k]=v
            for lk,g in groups.items():
                _,ss=b._v55_r4_history_screen(g)
                # Calculate posterior and push-adjusted quantities once; current quote changes only return.
                metrics=b._v55_r4_current_ev(g,100)
                if metrics is None:continue
                rec['strata'][lk]={'sample_sha256':b.sha(b._v55_r4_occurrence_rows(g)),'sample_games':len(g),'screen':ss,
                    'win_probability':metrics['win_probability'],'push_probability':metrics['push_probability'],'lose_probability':metrics['lose_probability'],
                    'conditional_win_probability':metrics['conditional_win_probability'],'conditional_win_lower_80':metrics['conditional_win_lower_80'],
                    'wins':metrics['wins'],'losses':metrics['losses'],'pushes':metrics['pushes']}
            indexed+=1
        records[key]=rec
    return {'schema':SCHEMA,'history_sha256':history_sha,'source_hashes':hashes,'systems':records,'indexed_systems':indexed,
            'policy':{'min_decisions':b.V55_HISTORY_MIN_DECISIONS,'min_seasons':b.V55_HISTORY_MIN_SEASONS,'posterior_min':.8,'ev_min':b.V55_R4_MIN_EV,'price_scope':'EXACT_SIDE_AND_LINE','research_quote_max_minutes':15},'bet_authority':0}

def decode(raw,pin,history_sha,b):
    if sha_bytes(raw)!=pin:raise ValueError('REGISTRY_HASH_MISMATCH')
    doc=json.loads(gzip.decompress(raw))
    if doc['schema']!=SCHEMA or doc['bet_authority']!=0 or doc['history_sha256']!=history_sha:raise ValueError('REGISTRY_SCHEMA_OR_HISTORY_DRIFT')
    if doc['policy']!={'min_decisions':b.V55_HISTORY_MIN_DECISIONS,'min_seasons':b.V55_HISTORY_MIN_SEASONS,'posterior_min':.8,'ev_min':b.V55_R4_MIN_EV,'price_scope':'EXACT_SIDE_AND_LINE','research_quote_max_minutes':15}:raise ValueError('REGISTRY_POLICY_DRIFT')
    if any(r['production_certified'] is not False for r in doc['systems'].values()):raise ValueError('REGISTRY_UNEXPECTED_CERTIFICATION')
    return doc

@lru_cache(maxsize=2)
def _read(uri,pin):
    from google.cloud import storage
    bucket,key=uri[5:].split('/',1)
    return storage.Client().bucket(bucket).blob(key).download_as_bytes()

def load(history_sha,b):
    uri=os.environ.get('NCAAF_V55_RESEARCH_REGISTRY_URI','');pin=os.environ.get('NCAAF_V55_RESEARCH_REGISTRY_SHA256','')
    if not uri.startswith('gs://sharp-models/') or len(pin)!=64:raise ValueError('REGISTRY_PIN_REQUIRED')
    return decode(_read(uri,pin),pin,history_sha,b)

def lookup(doc,key,side,line,odds,b):
    r=doc['systems'].get(key)
    if not r or not r['definition_sha256']:return None
    if line is None or not math.isfinite(line) or line*2!=round(line*2):return None
    s=r['strata'].get(line_key(side,line));net=b.profit(odds)
    if not s or net is None:return None
    p=s['win_probability'];l=s['lose_probability'];decisive=1-s['push_probability'];lo=s['conditional_win_lower_80']
    metrics={k:s[k] for k in ('wins','losses','push_probability','pushes','win_probability','lose_probability','conditional_win_probability','conditional_win_lower_80')}
    metrics.update(n=s['sample_games'],repriced_roi=p*net-l,repriced_lower_roi=decisive*(lo*net-(1-lo)))
    return {'mode':'R18_PINNED_DIRECT_REFERENCE','sample_sha256':s['sample_sha256'],'sample_games':s['sample_games'],'screen':s['screen'],'hypothetical_current_price_return':metrics,'numerical_pass':bool(s['screen']['pass'] and metrics['repriced_roi']>=b.V55_R4_MIN_EV and metrics['repriced_lower_roi']>0),'research_registry_lookup':True,'bet_authority':0}

def live_picks(doc,events,shadow,at,b):
    """Only original executed captures against an exact fresh paired market.
    No historical rule firing inferred; no automatic certification."""
    quotes={};bad=set();counts=Counter();index={};conflict=set()
    for f in shadow.get('records',[]):
        k=(b._v55_r4_quote_key(f,proposal=True),b.clock(f.get('kickoff_utc')));qt=k[0][-1];old=b.clock(f.get('oldest_pair_quote_observed_at_utc'));kick=k[1]
        if not(qt and old and kick and old<=qt<=at<kick and at-old<=timedelta(minutes=15) and b.profit(k[0][5]) is not None):continue
        if k in quotes and quotes[k]!=f:bad.add(k)
        quotes[k]=f
    # Verify both price sides really exist in the same book, line and kickoff.
    groups=defaultdict(list)
    for k,f in quotes.items():
        if k in bad:continue
        gid,m,side,book,line,odds,qt=k[0]
        if m not in ('spreads','totals') or line is None:continue
        groups[(gid,m,book,abs(line) if m=='spreads' else line,k[1])].append(k)
    paired=set()
    for group,ks in groups.items():
        a,c=('HOME','AWAY') if group[1]=='spreads' else ('OVER','UNDER')
        xs=[k for k in ks if k[0][2]==a];ys=[k for k in ks if k[0][2]==c]
        if len(xs)!=1 or len(ys)!=1:continue
        x,y=xs[0],ys[0]
        if group[1]=='spreads' and abs(x[0][4]+y[0][4])>1e-8:continue
        if abs((x[0][-1]-y[0][-1]).total_seconds())>900:continue
        paired.update((x,y))
    for e in events:
        if not isinstance(e,dict):continue
        fam=b.family(e.get('source_family'));sid=b.s(e.get('system_id'));m=b.market(e.get('market'));key='|'.join((fam,sid,m));r=doc['systems'].get(key)
        if not r or not r['definition_sha256']:counts['NO_LINKED_REGISTRY_SYSTEM']+=1;continue
        k=(b._v55_r4_quote_key(e),b.clock(e.get('kickoff_utc')));obs=b.clock(e.get('signal_observed_at_utc'));ref=b.s(e.get('signal_capture_ref'))
        if k not in paired or not(ref and obs and k[0][-1]<=obs<=at<k[1] and b.s(e.get('quote_capture_ref')) and b.truth(e.get('direction_verified')) and e.get('original_event_created_prospectively') is True):counts['CAPTURE_OR_FRESH_PAIR_HOLD']+=1;continue
        if e.get('frozen_definition_sha256')!=r['definition_sha256']:counts['DEFINITION_DRIFT']+=1;continue
        if fam=='SYSTEM_MINER':
            if e.get('producer')!=b.V55_LIBRARY_MINER_PRODUCER or e.get('rule_registry_sha256')!=r.get('library_sha256'):counts['MINER_SOURCE_DRIFT']+=1;continue
        elif fam in ('CORE','STAT'):
            if e.get('model_artifact_sha256')!=r.get('model_artifact_sha256') or e.get('model_recipe_sha256')!=r.get('recipe_sha256') or not b._v55_r14_model_reference_capture_valid(e,e,at):counts['MODEL_RECIPE_OR_CAPTURE_DRIFT']+=1;continue
        else:counts['UNSUPPORTED_ORIGIN']+=1;continue
        d=lookup(doc,key,k[0][2],k[0][4],k[0][5],b)
        if not d:counts['NO_EXACT_REFERENCE_STRATUM']+=1;continue
        z=(key,k,ref)
        item={'source_family':fam,'system_id':sid,'market':m,'game_id':k[0][0],'side':k[0][2],'book':k[0][3],'line':k[0][4],'odds':k[0][5],
              'quote_observed_at_utc':k[0][-1].isoformat(),'kickoff_utc':k[1].isoformat(),'signal_capture_ref':ref,'qualification_holds':r['production_holds'],
              'r26j_live_grade':{'status':'R26J_LIVE_REFERENCE_GRADED','lanes':[d]},'bet_authority':0}
        if z in index and index[z]!=item:conflict.add(z)
        index[z]=item
    picks=[v for k,v in index.items() if k not in conflict]
    counts['LOOKUP_MATCHED']=len(picks);counts['NUMERICAL_PASS']=sum(p['r26j_live_grade']['lanes'][0]['numerical_pass'] for p in picks);counts['DUPLICATE_CONFLICT']=len(conflict)
    return picks,dict(counts)
