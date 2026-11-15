from pathlib import Path
import json, hashlib, time, argparse
import mph

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'experiment20_comsol_turn_matrix_teacher_20260915/model/revisions/exp20_teacher_4p4_axisym_C_LM_converged_terminal_verified.mph'
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)

def walk(node,depth=0):
    item={'tag':node.tag(),'name':node.name(),'type':node.type()}
    try: item['properties']={str(k):str(v) for k,v in node.properties().items()}
    except Exception as exc: item['properties_error']=str(exc)
    try: item['selection_entities']=[int(x) for x in node.java.selection().entities()]
    except Exception: pass
    if depth<3: item['children']=[walk(x,depth+1) for x in node.children()]
    return item

def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,default=SOURCE); p.add_argument('--output',default='source_inspection.json'); args=p.parse_args()
    tic=time.perf_counter(); client=mph.start(cores=4,version='6.4'); model=client.load(args.source)
    result={'source':str(args.source),'source_sha256':hashlib.sha256(args.source.read_bytes()).hexdigest(),'parameters':model.parameters()}
    for group in ('geometries','materials','physics','studies','datasets','functions','selections','couplings'):
        try: result[group]=walk(model/group)
        except Exception as exc: result[group]={'error':str(exc)}
    result['seconds']=time.perf_counter()-tic
    (OUT/args.output).write_text(json.dumps(result,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    print('Inspection saved',result['seconds'],flush=True)

if __name__=='__main__': main()
