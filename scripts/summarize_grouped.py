"""Compare grouped DFlash candidates with a paired strict GSM8K baseline."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from qwen_adapter.data import atomic_json
from qwen_adapter.evaluate import answer_value
from scripts.summarize_via_sd import load


def final_number(text):
    """Prefer the explicit numeric answer over trailing explanation quantities."""
    section = re.split(r"(?i)final\s+answer\s*[:：]",text)[-1]
    boxes = re.findall(r"\\boxed\s*\{([^{}]+)\}",section)
    if boxes:
        value = answer_value(boxes[-1])
        if value is not None:
            return value
    if section != text:
        number = re.search(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*-?\d+)?",section)
        if number:
            return answer_value(number.group())
    return answer_value(text)


def aggregate(runs, correct, grouped, eos, maximum, group_rounds=None):
    groups = [g for r in runs for g in r['rounds']]
    calls = [s for g in groups for s in g['steps']]
    n = len(groups)
    tokens = sum(len(r['tokens']) for r in runs)
    elapsed = sum(r['seconds'] for r in runs)
    for r in runs:
        assert not eos.intersection(r['tokens'][:-1])
        assert len(r['tokens']) <= maximum
        assert r['tokens'][-1] in eos or len(r['tokens']) == maximum
        assert len(r['tokens']) == 1+sum(g['accepted']+(g['reason']!='terminal') for g in r['rounds'])
    accepted = sum(g['accepted'] for g in groups)
    candidates = sum(g['passed'] for g in groups)
    result = dict(examples=len(runs),correct=sum(correct),accuracy=sum(correct)/len(runs),
                  output_tokens=tokens,seconds=elapsed,mean_latency=elapsed/len(runs),
                  eos_finished=sum(r['tokens'][-1] in eos for r in runs),
                  tokens_per_second=tokens/elapsed,prefill_calls=len(runs),
                  dflash_calls=len(calls),adapter_calls=len(calls) if grouped else 0,
                  full_calls=n,group_sizes=Counter(len(g['steps']) for g in groups),
                  candidates_per_group=candidates/n,accepted_per_group=accepted/n,
                  committed_per_group=(tokens-len(runs))/n,total_candidates=candidates,
                  total_accepted=accepted,acceptance_rate=accepted/candidates,
                  deep_input_positions=sum(g['deep'] for g in groups),
                  stage_ms_per_group={k:sum(r['stage_ms'][k] for r in runs)/n for k in runs[0]['stage_ms']},
                  kv_bytes=runs[0]['kv_bytes'])
    if grouped:
        if group_rounds is None:
            group_rounds = max(len(g["steps"]) for g in groups)
        if 'non_top1' in groups[0]:
            assert all(0 <= g['non_top1'] <= g['accepted'] for g in groups)
            result['non_top1'] = sum(g['non_top1'] for g in groups)
            result['non_top1_fraction'] = result['non_top1']/max(1,accepted)
        for g in groups:
            assert g['deep']==1+g['passed']
            assert 1<=len(g['steps'])<=group_rounds
            assert g['passed']==sum(s['passed']+s['bridge'] for s in g['steps'])
            assert g['accepted']==sum(s['accepted_draft']+(s.get('bridge_result')=='accepted') for s in g['steps'])
        result['passed_per_adapter']=sum(s['passed'] for s in calls)/len(calls)
        result['bridges']={k:Counter(s['bridge_result'] for s in calls if s.get('bridge_kind')==k)
                           for k in ('rewrite','bonus')}
        result['by_round']=[]
        for i in range(group_rounds):
            col=[g['steps'][i] for g in groups if len(g['steps'])>i]
            if not col:
                break
            reached = sum(all(s['bridge_result']=='accepted' for s in g['steps'][:i])
                          for g in groups if len(g['steps'])>i)
            result['by_round'].append(dict(round=i+1,calls=len(col),
                reached=reached,reached_fraction=reached/len(col),
                passed_per_call=sum(s['passed'] for s in col)/len(col),
                accepted_draft_per_call=sum(s['accepted_draft'] for s in col)/len(col),
                accepted_including_bridges_per_call=sum(s['accepted_draft']+
                    (s.get('bridge_result')=='accepted') for s in col)/len(col)))
    return result


def main(dest):
    a,rows,base,_ = load(dest.parent/'direct','direct')
    b,other,trial,checks = load(dest,'grouped')
    for k in (set(a)&set(b))-{'mode','group_rounds','provisional_taps','verification'}:
        assert a[k]==b[k],k
    data=json.loads(Path(f"data/gsm8k-test-{b['samples']}-seed{b['seed']}.json").read_text())['samples']
    assert [r['index'] for r in rows]==[r['index'] for r in other]==[r['index'] for r in data]
    eos=set(json.loads((Path(b['target'])/'generation_config.json').read_text())['eos_token_id'])
    refs=[answer_value(r['answer']) for r in data]
    assert None not in refs
    va,vb=([final_number(r['text']) for r in runs] for runs in (base,trial))
    ca,cb=([v==ref for v,ref in zip(vals,refs,strict=True)] for vals in (va,vb))
    first=aggregate(base,ca,False,eos,b['maximum'])
    second=aggregate(trial,cb,True,eos,b['maximum'],b['group_rounds'])
    comparison=dict(full_reduction=1-second['full_calls']/first['full_calls'],
                    throughput_ratio=second['tokens_per_second']/first['tokens_per_second'],
                    identical_tokens=sum(x['tokens']==y['tokens'] for x,y in zip(base,trial)),
                    identical_answers=sum(x==y and x is not None for x,y in zip(va,vb)),
                    changed_correctness=[data[i]['index'] for i in range(len(data)) if ca[i]!=cb[i]])
    changes={}
    for name,runs,values in [('strict',base,va),('grouped',trial,vb)]:
        changes[name]=[dict(index=data[i]['index'],old=str(answer_value(r['text'])),
                            new=str(values[i]),gold=str(refs[i]))
                       for i,r in enumerate(runs) if answer_value(r['text'])!=values[i]]
    summary=dict(settings=b,strict=first,grouped=second,comparison=comparison,checks=checks,
                 answer_extraction_changes=changes)
    atomic_json(dest/'comparison.json',summary)
    with (dest/'questions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['index','gold','strict','grouped','strict_correct','grouped_correct','identical_tokens',
                    'strict_full_calls','grouped_full_calls','light_calls','strict_seconds','grouped_seconds','question'])
        for i,r in enumerate(data):
            x,y=base[i],trial[i]
            w.writerow([r['index'],refs[i],va[i],vb[i],ca[i],cb[i],x['tokens']==y['tokens'],
                        len(x['rounds']),len(y['rounds']),sum(len(g['steps']) for g in y['rounds']),
                        x['seconds'],y['seconds'],r['question']])
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    main(parser.parse_args().dest)
