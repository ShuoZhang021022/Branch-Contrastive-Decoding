"""Validate and seal blinded labels before joining them with any scores."""
import datetime
import hashlib
import json
from pathlib import Path

base=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
cases={x['blind_id']:x for x in read(base/'review_blinded.json')}
annotations=[]
for line in (base/'annotations_blinded.tsv').read_text(encoding='utf-8').splitlines():
    bid,*rest=line.split('\t')
    assert bid in cases and len(rest)==4,(bid,rest)
    codes=rest[:3];reason=rest[3]
    rivals={}
    for i,code in enumerate(codes):
        if i==cases[bid]['selected']:
            assert code=='-';continue
        label,confidence,incompatibility=code.split(':')
        assert label in ('L','S','M','D','U') and confidence in ('H','M','L') and incompatibility in ('Y','N','U')
        rivals[str(i)]=dict(label=label,confidence=confidence,visible_surface_incompatibility=incompatibility)
    assert len(rivals)==2 and reason
    annotations.append(dict(blind_id=bid,rivals=rivals,rationale=reason))
assert len(annotations)==100 and len({x['blind_id'] for x in annotations})==100
assert set(cases)=={x['blind_id'] for x in annotations}
output=base/'annotations_frozen.json'
assert not output.exists(),'Never overwrite the sealed annotations'
output.write_text(json.dumps(annotations,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [base/'review_blinded.json',base/'annotation_rules.txt',base/'annotations_blinded.tsv',output]}
seal=dict(sealed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
          sample_slots=100,rival_comparisons=200,annotator='Assistant model-assisted textual review',
          scores_and_groups_revealed_at_sealing=False,sha256=hashes)
(base/'annotation_seal.json').write_text(json.dumps(seal,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(seal,ensure_ascii=False,indent=2))
