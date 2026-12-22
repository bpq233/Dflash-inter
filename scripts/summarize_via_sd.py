"""Verify matched prompts and summarize paired strict and routed GSM8K runs."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from qwen_adapter.data import atomic_json
from qwen_adapter.evaluate import answer_value


def load(path,mode):
    parts = [json.loads(p.read_text()) for p in sorted(path.glob('shard-*.json'))]
    cfg = parts[0]['settings']
    assert len(parts)==cfg['shards'] and all(p['settings']==cfg for p in parts)
    rows = sorted([r for part in parts for r in part['rows']],key=lambda r:r['ordinal'])
    assert [r['ordinal'] for r in rows] == list(range(cfg['samples']))
    return cfg,rows,[r['runs'][mode] for r in rows],[p['parity'] for p in parts]


def summarize(runs, refs, routed):
    steps = [s for r in runs for s in r['rounds']]
    full = [s for s in steps if s.get('action','full')=='full']
    n, m = len(steps),len(runs)
    length = sum(len(r['tokens']) for r in runs)
    seconds = sum(r['seconds'] for r in runs)
    accepted = sum(s['accepted'] for s in steps)
    proposed = sum(s['proposed'] for s in steps)
    total_direct = sum(s.get('direct',0) for s in steps)
    prefill = sum(r['prefill_seconds'] for r in runs)
    values = [answer_value(r['text']) for r in runs]
    correct = [v is not None and v==ref for v,ref in zip(values,refs,strict=True)]
    metric = dict(examples=m,correct=sum(correct),accuracy=sum(correct)/m,output_tokens=length,
                  max_length=max(len(r['tokens']) for r in runs),hit_limit=sum(len(r['tokens'])==2048 for r in runs),
                  total_request_seconds=seconds,mean_latency=seconds/m,tokens_per_second=length/seconds,
                  decode_only_tokens_per_second=(length-m)/(seconds-prefill),prefill_seconds=prefill,
                  prefill_calls=m,dflash_calls=n,light_calls=n if routed else 0,full_calls=len(full),
                  full_calls_per_1k_tokens=1000*len(full)/length,full_calls_per_request=len(full)/m,
                  bypass_rounds=n-len(full),bypass_fraction=1-len(full)/n,
                  proposed=proposed,accepted=accepted,acceptance_rate=accepted/proposed,
                  accepted_per_round=accepted/n,committed_per_round=(length-m)/n,
                  direct_tokens=total_direct,direct_per_round=total_direct/n,
                  direct_fraction_of_output=total_direct/(length-m),
                  direct_per_nonempty_round=total_direct/max(1,sum(s.get('direct',0)>0 for s in steps)),
                  stage_ms_per_round={k:sum(r['stage_ms'][k] for r in runs)/n for k in runs[0]['stage_ms']},
                  deep_input_positions=sum(s['deep'] for s in full),kv_bytes=runs[0]['kv_bytes'])
    eos = set(json.loads((Path("/data/share/Qwen3-8B")/"generation_config.json").read_text())['eos_token_id'])
    metric['finished_correct'] = sum(ok and r['tokens'][-1] in eos for ok,r in zip(correct,runs))
    metric['finished_accuracy'] = metric['finished_correct']/m
    metric['eos_finished'] = sum(r['tokens'][-1] in eos for r in runs)
    if routed:
        metric.update(actions=Counter(s['action'] for s in steps),
                      via_8b_accepted=sum(s['extra'] for s in full),
                      via_8b_ends=Counter(s['reason'] for s in full),
                      direct_histogram=Counter(s['direct'] for s in steps),
                      lag_positions=sum(s['lag'] for s in full),
                      full_calls_with_lag=sum(s['lag']>0 for s in full),
                      max_lag=max((s['lag'] for s in full),default=0),
                      raw_history_bytes=runs[0]['history_bytes'])
        assert total_direct+metric['via_8b_accepted']==accepted
        assert length==m+accepted+metric['actions']['rewrite']+metric['actions']['light_bonus']+sum(s['reason']!='terminal' for s in full)
    return metric,values,correct


def main(root,folder):
    c1,rows,a,_ = load(root/'direct','direct')
    c2,other,b,checks = load(root/folder,'routed')
    for key in set(c1)&set(c2)-{'mode'}:
        assert c1[key]==c2[key], key
    data = json.loads(Path(f"data/gsm8k-test-100-seed{c1['seed']}.json").read_text())['samples']
    assert [r['index'] for r in rows]==[r['index'] for r in other]==[r['index'] for r in data]
    refs = [answer_value(r['answer']) for r in data]
    assert None not in refs
    x,va,ca = summarize(a,refs,False)
    y,vb,cb = summarize(b,refs,True)
    diff = dict(speedup=y['tokens_per_second']/x['tokens_per_second'],
                full_calls_reduction=1-y['full_calls']/x['full_calls'],
                same_tokens=sum(i['tokens']==j['tokens'] for i,j in zip(a,b)),
                same_numeric_answer=sum(i==j and i is not None for i,j in zip(va,vb)),
                lost=sum(i and not j for i,j in zip(ca,cb)),gained=sum(j and not i for i,j in zip(ca,cb)))
    summary = dict(settings=c2,strict=x,routed=y,comparison=diff,checks=checks)
    atomic_json(root/folder/'summary.json',summary)
    with (root/folder/'questions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['gsm8k_index','gold','strict_answer','routed_answer','strict_correct','routed_correct',
                    'strict_tokens','routed_tokens','strict_seconds','routed_seconds','strict_full','routed_draft',
                    'routed_light','routed_full','direct_per_round','question'])
        for i,s in enumerate(data):
            t=b[i]['rounds']
            w.writerow([s['index'],refs[i],va[i],vb[i],ca[i],cb[i],len(a[i]['tokens']),len(b[i]['tokens']),
                        a[i]['seconds'],b[i]['seconds'],len(a[i]['rounds']),len(t),len(t),
                        sum(r['action']=='full' for r in t),sum(r['direct'] for r in t)/len(t),s['question']])
    print(json.dumps(dict(strict=x,routed=y,comparison=diff),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--folder',default='routed-03-05')
    args=p.parse_args()
    main(args.root,args.folder)
