"""R94 exact source recovery receipt; evidence-only, no eligibility changes."""
import hashlib,json,base64,zlib
from functools import lru_cache
PIN='e9013a247b085c123c4e03af8c20e833cccd35fb6036f1029db31b5beb604b49'
DIGEST='15b064775ec7a90707bd1d6a271bdd0ef7a1928909df305a3dfb24b903656cdd'
PACKED='eJy9lNtu20YQht+F13Sx54PuGImKBchSIMlJnKJYzJ4cArRIUHTaIva7d+iLOoLjIGiBgLwgdxcz8//zzX4t4H783A3N+HcxI2URYQQPp+T65ljMimQJ5cCE9sTIQBkPIhEO2QRGkuE8hBC5zF4RrjIlzEbPqZc+4YrwwhZl0eXcNsfk0pcmpmNI7vQZmFQY3CQNGkNI7hnPIUFUWQSdo88QSJA6cqat19nzoEIUgehoLORgYraCGwx+Cl2fTsXsa7G/2R/qK3e12tS7h828qpYXV/X88mJBuHhDLefq4dQPmOP0wJSIJlnQhBsmPEbXglPFjGK4xHVWmpsgTAbjNUAGxo1HzcnEqL2iU7pz1/J927oT3PXtN/KCBW6kiUpbHlGk8CYyk5K0WnGLj1BecgATooeUJQ1aWioxGydESoLybuFuUkdtWUzmjU/5fqnUspiahyWQ3yT2cmhumyO07ktzHOE2uZCGsclNisUsQ3tKZdEPTTe4vgeHJcQmwDgpMNNGNxEwuDtchqNLf0EYn9zrx7Ozk9qnvr5w1MTADMvEe0t01ox51JSUQAsl1SlmE4VB+kJkhCBTwKWAgDxFyxWTbAImtSmMTXd0oTuOQ9d+R8LzmdMI4z2WVGx3q7erTbV2m+qwel+7zfbgqnfvdtv39WKKisLwVPWhupn+xg7lvPCA8rIYocU2urHDj7NNMu0Nt2l0f7Z9MfudslKX5I/H8rzb15vVclUvLoyS86Xk1byypuJa6uWy0qZ6brwWQoG3lHhJGVH4ImoCbI7RaiGRNkgMh80EG4WK1IAQ0RqqffZCKfuTjHuGExlCBkt5ZpoGUJLYlLXywEkGbFVOjFmkjdIQbMILwihtLFYTFMnPjDP6OuO/TvW/uOv/hTt5FXdqXvBOXsPdA3rrBSDaOVFrhODW47CyrDzzaDD3hmaFVzIViiWpFXqM1y4DSwIN6b/jvrxer93lan/Y7m7cvl7X80O9cIfL3fb67aVjhEmcAFd/rOYHt9xtP9Ubt9yuF263/bD/2XEgP5iGCYbzceClmcbh8fEfkLoUew=='
@lru_cache(maxsize=1)
def evidence():
    data=zlib.decompress(base64.b64decode(PACKED,validate=True))
    if hashlib.sha256(data).hexdigest()!=DIGEST:raise ValueError('R94_RECEIPT_DRIFT')
    d=json.loads(data)
    if d['database_pin']!=PIN or d['authority']!=0:raise ValueError('R94_PIN')
    return d
def compare(reg,identity,market,side,line,prior):
    if reg.get('r63_database_sha256')!=PIN or reg.get('r90_database_pin')!=PIN or market!='spreads':return None
    if prior.get('status')=='R82_CORRECTED_SCOPE' or prior.get('authority')!=0:return None
    e=evidence()['scopes'].get(identity)
    if not e or (e['side'],e['line'],e['games'])!=(side,line,prior.get('games')) or e['target_wlp']!=[prior.get(x) for x in ('wins','losses','pushes')]:return None
    from ncaaf_v55_r66 import key
    scope=reg.get('r66_scopes',{}).get(key(identity,market,side,line),{})
    if (scope.get('identity'),scope.get('side'),scope.get('line'),scope.get('scope_sample_sha256'),scope.get('sample_sha256'),scope.get('history_games'))!=(identity,side,line,e['scope_sample_sha256'],e['full_sample_sha256'],e['games']):return None
    return dict(e,source_sha256=evidence()['offline_evidence_sha256'])
def display(e):
    if not e:return ''
    n=e['games']
    if e['talent_total_predicates']:
        return f'R94: {n}/{n} talent + opening-total numeric predicates; {e["provider_median_exact"]}/{n} ledger/median opens equal; original selection/vintage not certified'
    return f'R94: PT Pi Ratings {e["pt_predicates"]}/{n}; stored PPA/drive {e["stored_ppa_predicates"]}/{n}; prior-only CFBD {e["prior_ppa_predicates"]}/{n}; original native not approved'
