"""R94 exact source recovery receipt; evidence-only, no eligibility changes."""
import hashlib,json,base64,zlib
from functools import lru_cache
PIN='e9013a247b085c123c4e03af8c20e833cccd35fb6036f1029db31b5beb604b49'
DIGEST='37bd5a62efb74619b42981597ce95f7135b1fe33d0c9b3617668d5136615b13d'
PACKED='eNq9lFtv20YQhf8Ln+Vi7xe9sRIVC5ClQJKTukWxmL05BGiRIGm3Rez/nqGLxHEdF2kfAuqB2l3O7nfmnP1YwO34oe3r8a9iTmZFhBE8DMl19amYF8kSyoEJ7YmRgTIeRCIcsgmMJMN5CCFymb0iXGVKmI2eUy99whHhhS1mRZtzU5+SS3d1TKeQ3PABmFRYnAiTsGTOGcuCFppFqUOQIgRPlQZJCdXSEshSyMhoCoRSIyWxkSkWDRYfQtuloZh/LA5Xh2N14S7W22p/v12U5ersolqcny0JFz9Ty7m6H7o+QRzumRLRJAuacMOE9zxowaliRjEc4jorzU0QJoPxGiAD48YjczIxaq/otN1z1fJt07gBbrrmK7xggRtpotKWxyC58CYyk5K0WnGLj1BecgATooeUJQ0ISyXuxglBSsS7hpuJjtpZMYk3Pu73Q1FnxdQ8PAL5SWIv+/q6PkHj7urTCNfJhdSPda5TLOYZmiHNiq6v2951Hbj0J4TR3UFz+8igvp7D48U6wPiZruvbyR69u8FxOP397aO03fhi8WPTX8htYmCGZeK9JTprxjwCJyVQX0l1itlEYdCaITJCPOPApYCQo4+WKybZ5KbUpDDW7cmF9jT2bfMNvqc1wwjjLR6p2O3Xb9bbcuO25XH9rnLb3dGVb9/ud++q5VQVwXBV+b68mv6NLeJ8U4QRGuyxG1t8eTZJprn+Oo3uj6Yr5r9RNtMz8vvD7LkVLrfr1bpanhklFyvJy0VpTcm11KtVqU355AothAJvKfGSMqLwhz4UYHOMVguJVoTERNAm2ChUpAaEiNZQ7bMXStnvDIDHjNoQMljKM9M0gMLspqyVB04yYKtyYsyiFSkNwSa8PYzSxuJpgiL5KQCMvh6AH0f9JQv6P2fhH918xe7UvPA7ec3uHlBbLwCtnRO1RghuPSaZZeWZR4G5NzQrvK+pUCxJrVBjvJMZWBJoSP/f7qvLzcadrw/H3f7KHapNtThWS3c83+8u35w7RpjEBLjql3JxdKv97tdq61a7zdLtd+8P3xsH8i9pmMzwPA58ZqY4PDx8Av6THF4='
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
    return f'R94: PT Pi Ratings {e["pt_predicates"]}/{n}; stored PPA/drive {e["stored_ppa_predicates"]}/{n}; prior-only CFBD {e["prior_ppa_predicates"]}/{n} predicates, {e["prior_ppa_exact_values"]}/{n} exact values; original native not approved; selection/vintage not certified'
