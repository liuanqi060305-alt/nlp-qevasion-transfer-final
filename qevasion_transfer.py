"""QEvasion and QNLI reproducible text-pair experiment (CPU-sized baseline).
Install: pip install datasets==3.2.0 transformers==4.47.1 torch pandas scikit-learn matplotlib pyarrow
Run: python qevasion_transfer.py --cache ./data_cache --output ./run1
Run again with --output ./run2 for a fresh-process reproduction.
"""
import argparse
import hashlib
import json
import platform
import random
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

SEED = 42
QE_REV = '3afc18f0b582b3cfdb927822cff57ddc6e871f9c'
QN_REV = 'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c'
MODEL = 'sentence-transformers/paraphrase-MiniLM-L3-v2'
MODEL_REV = '4ca70771034acceecb2e72475f72050fcdde4ddc'
CLASSES = ['Clear Reply','Ambivalent Reply','Clear Non-Reply']
BINARY = ['answer-bearing','not-answer-bearing']


def normalize(s):
    return ' '.join(str(s).lower().split())


def adapt(frame, dataset):
    if dataset == 'qe':
        frame = frame.assign(text_a=frame.question, text_b=frame.interview_answer,
                             label=frame.clarity_label.map({'Clear Reply':0,'Ambivalent':1,'Clear Non-Reply':2}),
                             group=frame.url)
    else:
        frame = frame.assign(text_a=frame.question, text_b=frame.sentence,
                             label=frame.label, group=frame.question.map(normalize))
    frame = frame.copy()
    frame['pair_key'] = [normalize(a)+'\0'+normalize(b) for a,b in zip(frame.text_a,frame.text_b)]
    frame['answer_key'] = frame.text_b.map(normalize)
    frame['q_len'] = frame.text_a.str.split().str.len()
    frame['a_len'] = frame.text_b.str.split().str.len()
    assert frame.label.notna().all() and not (frame.q_len.eq(0)|frame.a_len.eq(0)).any()
    frame['label'] = frame.label.astype(int)
    return frame


def get_data(cache):
    paths = [cache/'data'/f'{task}_{split}.parquet' for task,split in [('qe','train'),('qe','test'),('qn','train'),('qn','validation')]]
    if all(p.exists() for p in paths):
        return [pd.read_parquet(p) for p in paths]
    from datasets import load_dataset
    qe = load_dataset('ailsntua/QEvasion', revision=QE_REV)
    qn = load_dataset('nyu-mll/glue','qnli', revision=QN_REV)
    return [qe['train'].to_pandas(),qe['test'].to_pandas(),qn['train'].to_pandas(),qn['validation'].to_pandas()]


def raw_stats(df):
    return dict(n=len(df), missing=int(df[['text_a','text_b','label']].isna().any(axis=1).sum()),
                avg_q=float(df.q_len.mean()), avg_a=float(df.a_len.mean()),
                max_q=int(df.q_len.max()),max_a=int(df.a_len.max()),
                duplicates=int(df.pair_key.duplicated().sum()),
                counts={str(k):int(v) for k,v in df.label.value_counts().sort_index().items()},
                missing_by_field={k:int(v) for k,v in df.isna().sum().items()},
                fields={k:str(v) for k,v in df.dtypes.items()})


def clean_training(train,test):
    # No shared interview, exact normalized answer, or conflicting duplicated pair.
    group_mask=train.group.isin(test.group)
    answer_mask=train.answer_key.isin(test.answer_key)
    keep=train.loc[~(group_mask|answer_mask)].copy()
    conflicts=keep.groupby('pair_key').label.nunique()
    conflicting=keep.pair_key.isin(conflicts[conflicts>1].index)
    cleaned=keep.loc[~conflicting].drop_duplicates('pair_key').reset_index(drop=True)
    return cleaned,dict(shared_groups=int(len(set(train.group)&set(test.group))), group_rows=int(group_mask.sum()),
                        shared_answer_rows=int(answer_mask.sum()),conflict_rows=int(conflicting.sum()),
                        total_removed=int(len(train)-len(cleaned)))


def combine(df):
    return ('QUESTION '+df.text_a+' ANSWER '+df.text_b).tolist()


def tfidf_model(ngram, weight):
    return make_pipeline(TfidfVectorizer(ngram_range=(1,ngram), min_df=2, max_features=30000,
                                       sublinear_tf=True, lowercase=True),
                         LogisticRegression(C=2, max_iter=1000, class_weight=weight, random_state=SEED))


def lr(weight='balanced'):
    return LogisticRegression(C=2,max_iter=1000,class_weight=weight,random_state=SEED)


def encode(df,model,tokenizer):
    arr=[]
    for start in range(0,len(df),32):
        part=df.iloc[start:start+32]
        inputs=tokenizer(part.text_a.tolist(),part.text_b.tolist(),padding=True,truncation='longest_first',
                         max_length=128,return_tensors='pt')
        with torch.inference_mode():
            hidden=model(**inputs).last_hidden_state
            mask=inputs['attention_mask'].unsqueeze(-1)
            pooled=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
            arr.append(torch.nn.functional.normalize(pooled,p=2,dim=1).cpu().numpy())
        if start%512==0: print(f'Encoding {start}/{len(df)}',flush=True)
    return np.concatenate(arr)


def features(df):
    rows=[]
    for q,a in zip(df.text_a,df.text_b):
        qwords=set(re.findall(r'\w+',q.lower())); awords=set(re.findall(r'\w+',a.lower()))
        rows.append([np.log1p(len(q.split())),np.log1p(len(a.split())),len(qwords&awords)/max(1,len(qwords)),
                     len(qwords&awords)/max(1,len(qwords|awords)),int('?' in a),int(bool(re.search(r"\b(don't know|cannot|can't|no comment|not going to)\b",a.lower())))])
    return np.asarray(rows)


def evaluate(name,gold,prob,classes,df,out,results):
    pred=prob.argmax(1)
    report=classification_report(gold,pred,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0)
    cm=confusion_matrix(gold,pred,labels=list(range(len(classes))))
    result={'accuracy':accuracy_score(gold,pred),'macro_p':report['macro avg']['precision'],
            'macro_r':report['macro avg']['recall'],'macro_f1':report['macro avg']['f1-score'],
            'class_report':report,'cm':cm.tolist()}
    results[name]=result
    output=pd.DataFrame({'sample_index':df.index,'gold':[classes[i] for i in gold],'prediction':[classes[i] for i in pred],
                         'group':df.group,'question':df.text_a,'answer':df.text_b})
    for i,c in enumerate(classes): output['p_'+c]=prob[:,i]
    output.to_csv(out/f'predictions_{name}.csv',index=False,encoding='utf-8-sig')
    print(f'{name:22s} Accuracy={result["accuracy"]:.4f} Macro-F1={result["macro_f1"]:.4f}',flush=True)
    return pred


def charts(qtrain,qtest,out,best,results):
    short=['Clear','Ambivalent','Non-reply']
    fig,axs=plt.subplots(1,2,figsize=(12,4.6),dpi=150)
    c1=qtrain.label.value_counts();c2=qtest.label.value_counts();pos=np.arange(3)
    axs[0].bar(pos-.18,[c1.get(k,0) for k in range(3)],.36,label='Clean train')
    axs[0].bar(pos+.18,[c2.get(k,0) for k in range(3)],.36,label='Official test')
    axs[0].set_xticks(pos,short,rotation=22,ha='right');axs[0].set_ylabel('Samples');axs[0].legend();axs[0].set_title('Clarity labels')
    counts=qtrain.evasion_label.value_counts().sort_values()
    axs[1].barh(counts.index,counts.values,color='#527fa6')
    axs[1].set_xlabel('Samples');axs[1].set_title('Evasion strategies (train only)')
    axs[1].text(.98,.03,'Test: all 308 strategy labels blank',transform=axs[1].transAxes,ha='right',fontsize=8)
    fig.tight_layout();fig.savefig(out/'labels.png');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),dpi=150)
    for ax,field in zip(axs,['q_len','a_len']):
        ax.boxplot([qtrain.loc[qtrain.label==i,field] for i in range(3)],tick_labels=short,showfliers=False);ax.set_ylabel('Whitespace-separated tokens');ax.set_title('Question length' if field=='q_len' else 'Answer length')
    fig.tight_layout();fig.savefig(out/'lengths.png');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,4),dpi=150)
    for ax,model in zip(axs,['tfidf',best]):
        cm=np.array(results[model]['cm']);ax.imshow(cm,cmap='Blues');ax.set_xticks(range(3),short,rotation=25,ha='right');ax.set_yticks(range(3),short);ax.set_xlabel('Prediction');ax.set_ylabel('Gold');ax.set_title(model)
        for i in range(3):
            for j in range(3): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.tight_layout();fig.savefig(out/'confusion.png');plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cache',type=Path,default=Path('data_cache'));parser.add_argument('--output',type=Path,default=Path('qevasion_results'));args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(4)
    a,b,c,d=get_data(args.cache); a,b=adapt(a,'qe'),adapt(b,'qe'); c,d=adapt(c,'qn'),adapt(d,'qn')
    stats={'raw_qe_train':raw_stats(a),'raw_qe_test':raw_stats(b),'raw_qn_train':raw_stats(c),'raw_qn_validation':raw_stats(d)}
    train,leakage=clean_training(a,b);test=b.reset_index(drop=True)
    # Small, fixed CPU-scale QNLI sample. Official validation is the labeled test source.
    c=c.loc[~c.group.isin(d.group)&~c.pair_key.isin(d.pair_key)].drop_duplicates('pair_key')
    qn_train=train_test_split(c,train_size=3000,stratify=c.label,random_state=SEED)[0].reset_index(drop=True)
    qn_test=train_test_split(d,train_size=1000,stratify=d.label,random_state=SEED)[0].reset_index(drop=True)
    stats.update(clean_qe_train=raw_stats(train),qe_test=raw_stats(test),qn_train=raw_stats(qn_train),qn_test=raw_stats(qn_test),leakage=leakage,
                 train_presidents={str(k):int(v) for k,v in train.president.value_counts().items()},
                 train_interviews=int(train.group.nunique()),test_interviews=int(test.group.nunique()),
                 length_by_label=train.groupby('label')[['q_len','a_len']].median().to_dict(),
                 evasion_train=train.evasion_label.value_counts().to_dict(),evasion_test=test.evasion_label.value_counts().to_dict())
    print(f'QEvasion raw {len(a)}/{len(b)}, clean {len(train)}/{len(test)}; {leakage}',flush=True)
    print(f'QE labels: {stats["clean_qe_train"]["counts"]}, test {stats["qe_test"]["counts"]}',flush=True)
    print(f'QNLI sample {len(qn_train)}/{len(qn_test)}; official validation labels used',flush=True)
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(train,train.label,train.group))
    results={};validation=[];train_text=combine(train);test_text=combine(test)
    for n in [1,2]:
        for weight in [None,'balanced']:
            pipeline=tfidf_model(n,weight);pipeline.fit([train_text[i] for i in tr],train.label.iloc[tr]);p=pipeline.predict([train_text[i] for i in va]);f=classification_report(train.label.iloc[va],p,labels=[0,1,2],output_dict=True,zero_division=0)['macro avg']['f1-score'];validation.append({'ngram':n,'weight':weight,'macro_f1':f})
    chosen=max(validation,key=lambda row:row['macro_f1']);print('Grouped validation:',validation,flush=True)
    tfidf=tfidf_model(chosen['ngram'],chosen['weight']);tfidf.fit(train_text,train.label)
    counts=np.bincount(train.label,minlength=3);majority=np.zeros((len(test),3));majority[:,counts.argmax()]=1
    evaluate('majority',test.label.to_numpy(),majority,CLASSES,test,out,results)
    evaluate('tfidf',test.label.to_numpy(),tfidf.predict_proba(test_text),CLASSES,test,out,results)
    local=args.cache/'model';model_path=str(local) if (local/'config.json').exists() else MODEL
    kwargs={} if model_path!=MODEL else {'revision':MODEL_REV}
    tokenizer=AutoTokenizer.from_pretrained(model_path,**kwargs);model=AutoModel.from_pretrained(model_path,**kwargs).eval()
    et=encode(train,model,tokenizer);ev=encode(test,model,tokenizer)
    pretrained=lr();pretrained.fit(et,train.label);evaluate('pretrained',test.label.to_numpy(),pretrained.predict_proba(ev),CLASSES,test,out,results)
    scaler=StandardScaler();ft=scaler.fit_transform(features(train));fv=scaler.transform(features(test));improved=lr();improved.fit(np.hstack([et,ft]),train.label);evaluate('improved',test.label.to_numpy(),improved.predict_proba(np.hstack([ev,fv])),CLASSES,test,out,results)
    # Direct transfer: collapse P(Ambivalent)+P(Non-Reply) to the negative QNLI class.
    prob=tfidf.predict_proba(combine(qn_test));direct=np.column_stack([prob[:,0],prob[:,1]+prob[:,2]])
    evaluate('direct_transfer',qn_test.label.to_numpy(),direct,BINARY,qn_test,out,results)
    qn_major=np.zeros((len(qn_test),2));qn_major[:,np.bincount(qn_train.label).argmax()]=1
    evaluate('qn_majority',qn_test.label.to_numpy(),qn_major,BINARY,qn_test,out,results)
    adapted=tfidf_model(chosen['ngram'],chosen['weight']);adapted.fit(combine(qn_train),qn_train.label);evaluate('adapted_transfer',qn_test.label.to_numpy(),adapted.predict_proba(combine(qn_test)),BINARY,qn_test,out,results)
    best=max(['tfidf','pretrained','improved'],key=lambda k:results[k]['macro_f1'])
    pred=pd.read_csv(out/f'predictions_{best}.csv');pred['answer_len']=test.a_len;pred['correct']=pred.gold==pred.prediction
    groups=pred.groupby('group').agg(n=('correct','size'),accuracy=('correct','mean')).sort_values('n',ascending=False)
    stats['top_test_groups']=groups.head(5).reset_index().to_dict('records')
    stats['length_group_accuracy']={k:{'n':int(len(v)),'accuracy':float(v.correct.mean())} for k,v in [('short',pred.loc[pred.answer_len<=test.a_len.median()]),('long',pred.loc[pred.answer_len>test.a_len.median()])]}
    stats['test_answer_median']=float(test.a_len.median())
    wrong=pred.loc[~pred.correct].copy();wrong.to_csv(out/'errors_best.csv',index=False,encoding='utf-8-sig')
    charts(train,test,out,best,results)
    keys=['accuracy','macro_p','macro_r','macro_f1'];pd.DataFrame([dict(model=k,**{j:v[j] for j in keys}) for k,v in results.items()]).to_csv(out/'metrics.csv',index=False)
    metadata={'seed':SEED,'qe_revision':QE_REV,'qn_revision':QN_REV,'model':MODEL,'model_revision':MODEL_REV,'python':platform.python_version(),'torch':torch.__version__,'sklearn':sklearn.__version__,'pandas':pd.__version__,'max_length':128,'batch_size':32,'chosen_tfidf':chosen,'validation':validation,'tfidf_dimension':len(tfidf[0].vocabulary_),'embedding_dimension':int(et.shape[1]),'runtime_seconds':time.perf_counter()-start,'best_on_test':best,'stats':stats,'results':results}
    (out/'metrics.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Best observed:',best,'confusion=',results[best]['cm'],flush=True)
    print(f'Elapsed {metadata["runtime_seconds"]:.2f}s; predictions.csv per model and metrics.json written.',flush=True)


if __name__=='__main__': main()
