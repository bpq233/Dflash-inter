"""Paired 100-question DFlash benchmarks, using the same scorer for all modes."""
import csv
import json
from pathlib import Path

from qwen_adapter.data import atomic_json
from scripts.summarize_via_sd import load
from scripts.summarize_grouped import aggregate, answer_value, final_number

ROOT = Path("results/via-sd-076400-gsm8k100")
WEIGHTS = {'default': '/data/share/zlab_qwen3_8b_dflash_b16',
           'front15':'checkpoints/dflash-front15-qwen3-vllm/step-076400'}
MODES = ['direct','direct-target01','grouped-3-07-target01','grouped-3-03-target01','grouped-3-01-target01']


def compare():
    data = json.loads(Path('data/gsm8k-test-100-seed42.json').read_text())['samples']
    refs = [answer_value(x['answer']) for x in data]
    assert len(data)==100 and None not in refs
    summary, items, overview = {}, [], []
    baseline = None
    for folder in MODES:
        grouped = folder.startswith('grouped')
        mode = 'grouped' if grouped else 'direct'
        results, answers, paired = {}, {}, {}
        for model,weights in WEIGHTS.items():
            path = (ROOT/'default' if model=='default' else ROOT)/folder
            cfg, rows, runs, checks = load(path, mode)
            if baseline is None:
                baseline=cfg
            for k in ('checkpoint','samples','maximum','graphs','capacity','seed','target',
                      'dtype','shards','proposals','batch_size','thinking','draft_dtype','adapter_dtype','exit_layer'):
                assert cfg[k]==baseline[k],k
            assert cfg['draft']==weights and cfg['mode']==mode
            assert cfg['group_rounds']==(3 if grouped else 1)
            assert cfg.get('target_threshold')==(.1 if folder.endswith('target01') else None)
            assert cfg.get('screen_threshold')==(int(folder.split('-')[2])/10 if grouped else None)
            assert [r['index'] for r in rows]==[s['index'] for s in data]
            taps=json.loads((Path(weights)/'config.json').read_text())['dflash_config']['target_layer_ids']
            assert cfg.get('draft_taps',taps)==taps
            if grouped:
                assert all(c['grouped_graph_matches_eager'] for c in checks)
                assert cfg['provisional_taps']==[t for t in taps if t>=15]
            eos=set(json.loads((Path(cfg['target'])/'generation_config.json').read_text())['eos_token_id'])
            vals=[final_number(r['text']) for r in runs]
            valid=[r['tokens'][-1] in eos and v==ref for r,v,ref in zip(runs,vals,refs,strict=True)]
            m=aggregate(runs,valid,grouped,eos,cfg['maximum'],cfg['group_rounds'])
            groups=[g for r in runs for g in r['rounds']]
            if cfg.get('target_threshold'):
                m['non_top1']=sum(g['non_top1'] for g in groups)
            if grouped:
                m['accepted_draft_per_light']=sum(s['accepted_draft'] for g in groups for s in g['steps'])/m['adapter_calls']
            results[model]=dict(metrics=m,config=cfg,feature_indices=taps,checks=checks)
            answers[model]=vals,valid,runs
            overview.append(dict(mode=folder,model=model,**{k:v for k,v in m.items() if isinstance(v,(int,float))}))
        for i,row in enumerate(data):
            entry={'mode':folder,'index':row['index'],'gold':str(refs[i])}
            for model,(vals,valid,runs) in answers.items():
                entry.update({model+'_answer':str(vals[i]),model+'_correct':valid[i],
                              model+'_tokens':len(runs[i]['tokens']),model+'_seconds':runs[i]['seconds'],
                              model+'_8B_calls':len(runs[i]['rounds'])})
            entry['same_tokens']=answers['default'][2][i]['tokens']==answers['front15'][2][i]['tokens']
            items.append(entry)
        trial=items[-len(data):]
        paired['same_tokens']=sum(r['same_tokens'] for r in trial)
        paired['same_answer']=sum(r['default_answer']==r['front15_answer'] for r in trial)
        paired['accuracy_changes']=[r['index'] for r in trial if r['default_correct']!=r['front15_correct']]
        for k in ['tokens_per_second','accepted_per_group','mean_latency']:
            paired[k+'_ratio_front15_over_default']=results['front15']['metrics'][k]/results['default']['metrics'][k]
        summary[folder]=dict(**results,paired=paired)
    atomic_json(ROOT/'weights-comparison.json',summary)
    for name,rows in [('weights-summary',overview),('weights-questions',items)]:
        with (ROOT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
    for r in overview:
        print(r['mode'],r['model'],*(round(r.get(k,0),3) for k in
            ('correct','eos_finished','passed_per_adapter','accepted_draft_per_light','accepted_per_group',
             'committed_per_group','acceptance_rate','full_calls','tokens_per_second','mean_latency','adapter_calls')))


if __name__=='__main__':
    compare()
