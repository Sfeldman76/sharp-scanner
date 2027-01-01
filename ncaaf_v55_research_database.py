"""R63 single immutable saved-research generation. No research is run by load().
Only the research-side writer may assemble and publish a generation.
"""
import gzip
import hashlib
import json
import os
import re
from pathlib import Path

SCHEMA = 'NCAAF_V55_SINGLE_RESEARCH_DATABASE_R63'
PREFIX = 'research/ncaaf/v55/research_database'
CURRENT = PREFIX + '/current.json'
BRAINS = ('BIG_AL','CORE','MARKET_RICH','PATHI','PREDICTION_TRACKER','STAT','SYSTEM_MINER')

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def encode(doc):
    return gzip.compress(canonical(doc),mtime=0)

def checked(raw,pin):
    if not isinstance(pin,str) or len(pin)!=64 or digest(raw)!=pin:
        raise ValueError('R63_DATABASE_HASH_MISMATCH')
    return json.loads(gzip.decompress(raw) if raw.startswith(b'\x1f\x8b') else raw)

def validate(doc):
    if doc.get('schema')!=SCHEMA or doc.get('bet_authority')!=0:
        raise ValueError('R63_DATABASE_SCHEMA')
    runtime=doc['runtime_registry']; research=doc['saved_decisions']; sources=doc['sources']
    if (research['base_registry_sha256']!=sources['persistent_registry']['input_sha256']
        or research['history_sha256']!=runtime['history_sha256']
        or research.get('schema')!='R58B_FROZEN_JOINT_REGISTRY_V1'
        or research.get('bet_authority')!=0
        or not isinstance(research['qualified'],dict) or not isinstance(research['coverage'],dict)):
        raise ValueError('R63_DECISION_SCOPE_DRIFT')
    # Every retained source has a digest of its parsed content. The original
    # byte SHA was checked by the writer before parsing.
    for name,source in sources.items():
        if 'document' in source and digest(canonical(source['document']))!=source['content_sha256']:
            raise ValueError('R63_SOURCE_CONTENT_DRIFT:'+name)
    for k,r in doc['runtime_identities'].items():
        if k!='|'.join((r['brain'],r['system'],r['market'],r['definition_sha256'])):
            raise ValueError('R63_IDENTITY_DRIFT')
    for sid,r in doc.get('r64_native_records',{}).items():
        identity='|'.join(('SYSTEM_MINER',sid,r['market'],r['definition_sha256']))
        if identity not in doc['runtime_identities'] or sid!=r['system'] or r.get('authority')!=0 or r.get('executable_disposition')!='PASS' or r.get('source_sha256')!=sources['miner_report']['input_sha256']:
            raise ValueError('R64_NATIVE_RECORD_DRIFT')
    facts=doc.get('r65_source_facts')
    if facts is not None:
        if digest(canonical(facts))!=doc.get('r65_source_facts_sha256') or facts['history_sha256']!=runtime['history_sha256'] or facts['registry_sha256']!=sources['persistent_registry']['input_sha256']:
            raise ValueError('R65_SOURCE_FACT_DRIFT')
        for ident,r in facts['items'].items():
            base=runtime['systems'].get('|'.join(ident.split('|')[:3]),{})
            if ident not in doc['runtime_identities'] or base.get('definition_sha256')!=ident.split('|')[-1] or base.get('historical_sample_sha256')!=r.get('sample_sha256'):raise ValueError('R65_FACT_IDENTITY_DRIFT')
    recovered=doc.get('r66_recovered')
    if recovered is not None:
        if digest(canonical(recovered))!=doc.get('r66_recovered_sha256'):raise ValueError('R66_REFERENCE_HASH_DRIFT')
        from ncaaf_v55_r66 import validate as validate_recovered
        validate_recovered(doc,recovered)
    if digest(canonical(runtime))!=doc['runtime_sha256'] or digest(canonical(research))!=doc['decisions_sha256'] or sources['saved_decisions']['content_sha256']!=doc['decisions_sha256']:
        raise ValueError('R63_PROJECTION_DRIFT')
    if 'r82_spread_research' in doc:
        from ncaaf_v55_r82 import validate as validate_r82
        validate_r82(doc,__import__(__name__))
    if 'r83_source_recovery' in doc or 'r84_matched_evidence' in doc:
        from ncaaf_v55_r84 import validate as validate_r84
        validate_r84(doc)
    if 'r85_recovered_evidence' in doc:
        from ncaaf_v55_r85 import validate as validate_r85
        validate_r85(doc)
    if "r86_reconciled_evidence" in doc:
        from ncaaf_v55_r86 import validate as validate_r86
        validate_r86(doc)
    if "r88_consolidated_evidence" in doc:
        from ncaaf_v55_r88 import validate as validate_r88
        validate_r88(doc)
    if "r90_restored_reference" in doc:
        from ncaaf_v55_r90 import validate as validate_r90
        validate_r90(doc)
    return doc

def load_bytes(raw,pin):
    return validate(checked(raw,pin))

def view(doc,pin):
    """The same document supplies the identity index AND saved decisions.
    No external history/cache, legacy registry, or research engine is read.
    """
    from ncaaf_v55_r85 import projection
    from ncaaf_v55_r86 import projection as r86_projection
    from ncaaf_v55_r88 import projection as r88_projection
    from ncaaf_v55_r90 import projection as r90_projection
    return {**doc['runtime_registry'],**r90_projection(doc,pin),**projection(doc,pin),**r86_projection(doc,pin),**r88_projection(doc,pin),'r63_canonical_mode':True,
            'r84_load_status':'LOADED' if 'r84_matched_evidence' in doc else 'UNAVAILABLE',
            'r84_scopes':doc.get('r84_matched_evidence',{}).get('scopes',{}),
            'r84_evidence_sha256':doc.get('r84_matched_evidence_sha256'),
            'r66_reference_load_status':'LOADED' if 'r66_recovered' in doc else 'UNAVAILABLE',
            'r81_spread_summary':doc.get('r81_integrity',{}).get('systems',{}),
            'r82_records':doc.get('r82_spread_research',{}).get('records',{}),'r82_scopes':doc.get('r82_spread_research',{}).get('scopes',{}),
            'r66_records':doc.get('r66_recovered',{}).get('records',{}),'r66_scopes':doc.get('r66_recovered',{}).get('scopes',{}),
            'r65_source_facts':doc.get('r65_source_facts',{}),'r65_expert_references':doc.get('r65_expert_references',{}),
            'r64_native_records':doc.get('r64_native_records',{}),'r64_final_research_results':doc.get('r64_final_research_results',{}),
            'r63_database_sha256':pin,'r63_runtime_identities':doc['runtime_identities'],
            'r63_library_sha256':doc['sources']['live_miner_library']['input_sha256'],
            'r63_archived_references':doc['sources']['r46_archive']['document']['systems'],
            'r58_joint_records':doc['saved_decisions']['qualified'],
            'r58_joint_coverage':doc['saved_decisions']['coverage'],
            'r63_saved_assessments':doc['saved_decisions'].get('research_assessments',{}),
            'r58_joint_load_status':'LOADED','r58_joint_registry_pin':pin}

def load_current(client=None,bucket='sharp-models'):
    if client is None:
        from google.cloud import storage
        client=storage.Client()
    b=client.bucket(bucket)
    # R68 production uses the exact immutable generation tested live. The
    # published pointer is untouched; missing/mismatched input fails closed.
    if os.getenv('NCAAF_V55_R68_ENABLED')=='1':
        pin=os.getenv('NCAAF_V55_R68_DATABASE_SHA256','')
        if not re.fullmatch(r'[0-9a-f]{64}',pin):
            raise ValueError('R68_PINNED_DATABASE_REQUIRED')
        path=PREFIX+'/generations/'+pin+'.json.gz'
        doc=load_bytes(b.blob(path).download_as_bytes(),pin)
        if not doc.get('r66_recovered'):
            raise ValueError('R68_RECOVERED_REFERENCES_REQUIRED')
        if os.getenv('NCAAF_V55_R82_ENABLED')=='1' and not doc.get('r82_spread_research'):raise ValueError('R82_RESEARCH_REQUIRED')
        if os.getenv('NCAAF_V55_R84_ENABLED')=='1' and not doc.get('r84_matched_evidence'):raise ValueError('R84_MATCHED_EVIDENCE_REQUIRED')
        if os.getenv('NCAAF_V55_R88_ENABLED')=='1' and not doc.get('r88_consolidated_evidence'):raise ValueError('R88_EVIDENCE_REQUIRED')
        return view(doc,pin)
    pointer=json.loads(b.blob(CURRENT).download_as_bytes())
    pin=pointer['sha256']; path=PREFIX+'/generations/'+pin+'.json.gz'
    if pointer.get('schema')!=SCHEMA or pointer.get('object')!=path:
        raise ValueError('R63_POINTER_DRIFT')
    return view(load_bytes(b.blob(path).download_as_bytes(),pin),pin)

def publish(raw,pin,client=None,bucket='sharp-models',expected_generation=0):
    """Explicit research-side publication. CAS prevents overwriting someone
    else's refresh; immutable generations preserve rollback. No live writes."""
    doc=load_bytes(raw,pin)
    if client is None:
        from google.cloud import storage
        client=storage.Client()
    b=client.bucket(bucket);path=PREFIX+'/generations/'+pin+'.json.gz'
    blob=b.blob(path)
    if blob.exists():
        if digest(blob.download_as_bytes())!=pin:raise ValueError('R63_IMMUTABLE_COLLISION')
    else:
        blob.upload_from_string(raw,content_type='application/gzip',if_generation_match=0)
    p=b.blob(CURRENT)
    p.upload_from_string(canonical({'schema':SCHEMA,'sha256':pin,'object':path}),content_type='application/json',if_generation_match=expected_generation)
    return {'sha256':pin,'uri':'gs://'+bucket+'/'+path,'pointer':'gs://'+bucket+'/'+CURRENT,
            'saved_decisions':len(doc['saved_decisions']['qualified'])}
