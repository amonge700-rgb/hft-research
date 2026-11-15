import json
import mph
from inspect_model import SOURCE,OUT

client=mph.start(cores=8,version='6.4'); model=client.load(SOURCE)
comp=model.java.component('comp1'); geom=comp.geom('geom1')
tags=['air','core']+[f'{s}{i}' for s in ('P','S') for i in range(1,5)]
for tag in tags: geom.feature(tag).set('selresult','on')
geom.run()
result={'named':{},'physics_tags':[str(x) for x in comp.physics().tags()],'geometry_unit':str(geom.lengthUnit())}
for tag in tags:
    for suffix in ('dom','bnd'):
        name=f'geom1_{tag}_{suffix}'
        try: result['named'][name]=[int(x) for x in comp.selection(name).entities()]
        except Exception as exc: result['named'][name]={'error':str(exc)}
for key in ('getVertex','getEdge','getSD'):
    try: result[key]=str(getattr(geom,key)())
    except Exception as exc: result[key]={'error':str(exc)}
(OUT/'named_bindings.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False),flush=True)
