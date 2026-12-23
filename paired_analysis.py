"""Paired group bootstrap: estimate evaluation-sample uncertainty, not training variance."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from qevasion_transfer import adapt, get_data, SEED


def macro_f1(y, p, k):
    matrix = np.bincount(k*y+p,minlength=k*k).reshape(k,k)
    denominator = matrix.sum(0)+matrix.sum(1)
    return np.divide(2*np.diag(matrix),denominator,out=np.zeros(k,dtype=float),where=denominator>0).mean()


def paired_group_ci(gold, pred_a, pred_b, groups, n_class, seed=2026, repetitions=2000):
    unique, group_id = np.unique(groups,return_inverse=True)
    members = [np.flatnonzero(group_id==g) for g in range(len(unique))]
    rng = np.random.default_rng(seed)
    differences=[]
    for _ in range(repetitions):
        index=np.concatenate([members[i] for i in rng.integers(0,len(members),len(members))])
        differences.append(macro_f1(gold[index],pred_a[index],n_class)-macro_f1(gold[index],pred_b[index],n_class))
    return {'observed_difference':float(macro_f1(gold,pred_a,n_class)-macro_f1(gold,pred_b,n_class)),
            'interval_95_percent':np.quantile(differences,[.025,.975]).tolist(),
            'groups':len(unique),'repetitions':repetitions,'seed':seed}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('.'))
    parser.add_argument('--results',type=Path,default=Path('results'))
    args=parser.parse_args()
    _,qe,_,qn=get_data(args.cache)
    qe=adapt(qe,'qe').reset_index(drop=True)
    qn=adapt(qn,'qn')
    qn=train_test_split(qn,train_size=1000,stratify=qn.label,random_state=SEED)[0].reset_index(drop=True)
    base=args.results/'baseline';eff=args.results/'efficiency'
    a=pd.read_csv(base/'predictions_improved.csv');b=pd.read_csv(base/'predictions_tfidf.csv')
    label_map={'Clear Reply':0,'Ambivalent Reply':1,'Clear Non-Reply':2}
    assert np.array_equal(a.gold.map(label_map),qe.label) and a.gold.equals(b.gold)
    source=paired_group_ci(qe.label.to_numpy(),a.prediction.map(label_map).to_numpy(),b.prediction.map(label_map).to_numpy(),qe.group.to_numpy(),3)
    a=pd.read_csv(eff/'predictions_tfidf_full_100_seed42.csv');b=pd.read_csv(eff/'predictions_tfidf_matched_100_seed42.csv')
    assert np.array_equal(a.idx,qn.idx) and a.idx.equals(b.idx) and a.gold.equals(b.gold)
    target=paired_group_ci(a.gold.to_numpy(),a.prediction.to_numpy(),b.prediction.to_numpy(),qn.group.to_numpy(),2)
    payload={'qe_improved_minus_tfidf':source,'qn_full_minus_3000':target}
    (args.results/'paired_bootstrap.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps(payload,indent=2))

if __name__=='__main__':main()
