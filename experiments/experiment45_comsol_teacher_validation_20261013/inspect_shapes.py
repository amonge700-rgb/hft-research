import json
import mph
from inspect_model import ROOT,OUT

client=mph.start(cores=2,version='6.4'); model=client.load(ROOT/'models/rlc_verified_current_anchor.mph')
physics=model.java.component('comp1').physics('mef'); result={}
for tag in physics.prop().tags():
    tag=str(tag); prop=physics.prop(tag)
    result[tag]={str(key):str(prop.getString(str(key))) for key in prop.properties() if str(prop.getValueType(str(key)))=='String'}
    for key in prop.properties():
        key=str(key)
        if key not in result[tag]:
            try: result[tag][key]=str(prop.get(key))
            except Exception: result[tag][key]='unavailable'
(OUT/'rlc_discretization.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result),flush=True)
