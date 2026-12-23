"""Reproducible target-domain data efficiency experiment.

Full QNLI training pool: TF-IDF + LR at 10/30/100 percent.
Matched 3000-sample pool: TF-IDF and frozen MiniLM + LR at 10/30/100 percent.
All settings use the exact same 1000-example labeled evaluation subset as the
previous QEvasion experiment. The raw data and model are downloaded separately.
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import AutoModel, AutoTokenizer

from qevasion_transfer import (adapt, combine, encode, get_data, lr, tfidf_model,
                               MODEL, MODEL_REV, QE_REV, QN_REV, SEED, BINARY)

RATIOS = (0.1, 0.3, 1.0)
SEEDS = (42, 43, 44)


def nested_indices(labels, seed):
    """Stratify independently by class; smaller pools are strict subsets."""
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(np.flatnonzero(labels == c)) for c in (0, 1)]
    result = {}
    for ratio in RATIOS:
        selected = [order[:max(1, int(round(len(order) * ratio)))] for order in orders]
        result[ratio] = np.sort(np.concatenate(selected))
    return result


def fit_score(name, ratio, seed, index, y_train, y_test, output, ids, records,
              train_text=None, test_text=None, embeddings=None, test_embeddings=None):
    start = time.perf_counter()
    if name.startswith('tfidf'):
        estimator = tfidf_model(2, 'balanced')
        inputs = [train_text[i] for i in index]
        estimator.fit(inputs, y_train[index])
        probabilities = estimator.predict_proba(test_text)
        dimension = len(estimator[0].vocabulary_)
    else:
        estimator = lr()
        estimator.fit(embeddings[index], y_train[index])
        probabilities = estimator.predict_proba(test_embeddings)
        dimension = embeddings.shape[1]
    predictions = probabilities.argmax(axis=1)
    report = classification_report(y_test, predictions, labels=[0, 1],
                                   target_names=BINARY, output_dict=True, zero_division=0)
    record = {'model':name, 'ratio':ratio, 'seed':seed, 'n_train':len(index),
              'n_positive':int((y_train[index]==0).sum()), 'dimension':dimension,
              'accuracy':float(accuracy_score(y_test,predictions)),
              'macro_f1':float(report['macro avg']['f1-score']),
              'macro_p':float(report['macro avg']['precision']),
              'macro_r':float(report['macro avg']['recall']),
              'train_eval_seconds':time.perf_counter()-start,
              'confusion':confusion_matrix(y_test,predictions,labels=[0,1]).tolist(),
              'class_report':report}
    records.append(record)
    tag = f'{name}_{int(ratio*100)}_seed{seed}'
    pd.DataFrame({'idx':ids,'gold':y_test,'prediction':predictions,
                  'p_answer_bearing':probabilities[:,0],
                  'p_not_answer_bearing':probabilities[:,1]}).to_csv(output/f'predictions_{tag}.csv',index=False)
    print(f'{tag:32s} n={len(index):6d} acc={record["accuracy"]:.4f} f1={record["macro_f1"]:.4f} sec={record["train_eval_seconds"]:.2f}',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('cache'))
    parser.add_argument('--output',type=Path,default=Path('results/efficiency'))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(4)
    _,_,raw_train,raw_validation=get_data(args.cache)
    train,validation=adapt(raw_train,'qn'),adapt(raw_validation,'qn')
    train=train.loc[~train.group.isin(validation.group)&~train.pair_key.isin(validation.pair_key)].drop_duplicates('pair_key')
    matched=train_test_split(train,train_size=3000,stratify=train.label,random_state=SEED)[0].reset_index(drop=True)
    test=train_test_split(validation,train_size=1000,stratify=validation.label,random_state=SEED)[0].reset_index(drop=True)
    full=train.reset_index(drop=True)
    assert not set(full.group)&set(validation.group)
    y_test=test.label.to_numpy();ids=test.idx.to_numpy();test_text=combine(test)
    print(f'QNLI original train={len(raw_train)} validation={len(raw_validation)}; eligible={len(full)}; test={len(test)}',flush=True)
    print(f'Eligible class counts={full.label.value_counts().sort_index().to_dict()}; matched pool={len(matched)}; test={test.label.value_counts().sort_index().to_dict()}',flush=True)
    pd.DataFrame({'idx':ids,'gold':y_test}).to_csv(args.output/'test_ids.csv',index=False)
    records=[]
    for name,pool in [('tfidf_full',full),('tfidf_matched',matched)]:
        labels=pool.label.to_numpy();texts=combine(pool)
        for seed in SEEDS:
            for ratio,index in nested_indices(labels,seed).items():
                if ratio==1 and seed!=SEED:continue
                fit_score(name,ratio,seed,index,labels,y_test,args.output,ids,records,
                          train_text=texts,test_text=test_text)

    local=args.cache/'model'
    model_path=str(local) if (local/'config.json').exists() else MODEL
    kwargs={} if model_path!=MODEL else {'revision':MODEL_REV}
    tokenizer=AutoTokenizer.from_pretrained(model_path,**kwargs)
    model=AutoModel.from_pretrained(model_path,**kwargs).eval()
    before=time.perf_counter()
    embeddings=encode(matched,model,tokenizer);test_embeddings=encode(test,model,tokenizer)
    encoding_seconds=time.perf_counter()-before
    labels=matched.label.to_numpy()
    for seed in SEEDS:
        for ratio,index in nested_indices(labels,seed).items():
            if ratio==1 and seed!=SEED:continue
            fit_score('minilm_matched',ratio,seed,index,labels,y_test,args.output,ids,records,
                      embeddings=embeddings,test_embeddings=test_embeddings)
    df=pd.DataFrame([{k:v for k,v in row.items() if k not in ('confusion','class_report')} for row in records])
    df.to_csv(args.output/'runs.csv',index=False)
    summary=df.groupby(['model','ratio'],sort=True).agg(
        runs=('seed','size'),n_train=('n_train','first'),accuracy_mean=('accuracy','mean'),
        accuracy_std=('accuracy','std'),macro_f1_mean=('macro_f1','mean'),
        macro_f1_std=('macro_f1','std'),seconds_mean=('train_eval_seconds','mean')).reset_index()
    # Full-pool 100% results are identical by construction; no resampling variance.
    summary[['accuracy_std','macro_f1_std']]=summary[['accuracy_std','macro_f1_std']].fillna(0)
    summary.to_csv(args.output/'summary.csv',index=False)
    payload={'qe_revision':QE_REV,'qn_revision':QN_REV,'model_revision':MODEL_REV,
             'full_train_before':len(raw_train),'full_train_eligible':len(full),
             'full_class_counts':{str(k):int(v) for k,v in full.label.value_counts().items()},
             'matched_pool':len(matched),'test_size':len(test),'test_class_counts':{str(k):int(v) for k,v in test.label.value_counts().items()},
             'ratios':RATIOS,'seeds':SEEDS,'encoding_seconds':encoding_seconds,
             'elapsed_seconds':time.perf_counter()-start,'records':records,
             'summary':summary.to_dict('records')}
    (args.output/'metrics.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),dpi=180)
    for name,label,color in [('tfidf_full','TF-IDF full QNLI','#315b87'),('tfidf_matched','TF-IDF (3k pool)','#a65b32'),('minilm_matched','MiniLM (3k pool)','#33866d')]:
        data=summary.loc[summary.model==name]
        for ax,metric,title in [(axes[0],'macro_f1','Macro-F1'),(axes[1],'accuracy','Accuracy')]:
            ax.errorbar(data.n_train,data[metric+'_mean'],yerr=data[metric+'_std'],marker='o',capsize=4,label=label,color=color)
            ax.set(xscale='log',xlabel='Number of labeled target training pairs',ylabel=title)
            ax.grid(alpha=.22);ax.legend(fontsize=8)
    axes[0].axhline(.3404,linestyle='--',color='gray',linewidth=1,label='Source direct transfer')
    axes[0].legend(fontsize=8);fig.tight_layout();fig.savefig(args.output/'learning_curves.png');plt.close(fig)
    print(summary.to_string(index=False),flush=True)
    print(f'Encoding {encoding_seconds:.2f} s; total elapsed={payload["elapsed_seconds"]:.2f} s',flush=True)


if __name__=='__main__':main()
