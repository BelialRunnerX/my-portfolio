import csv,json,numpy as np,xml.etree.ElementTree as ET
from spectra import ROOT,LABELS,load,table,split,ids,xy,detrend,predict,f1
def main():
    p=ROOT/'results';j=json.loads((p/'metrics.json').read_text())
    rows,audit=load();tr,te=split(table(rows,'beck'));B,t=xy(te)
    assert (len(rows),len(tr),len(te))==(79,30,17) and audit==j['audit']
    assert ids(tr).isdisjoint(ids(te)) and ids(tr).isdisjoint(j['split']['ASD_screen'])
    assert [r[0] for r in te]==j['split']['test']
    q=predict(detrend(B),np.load(p/'cnn_weights.npz',allow_pickle=False))
    csvrows=list(csv.DictReader((p/'predictions.csv').open()))
    assert [(r['specimen'],r['truth'],r['all_residual_cnn']) for r in csvrows]==[(r[0],LABELS[a],LABELS[b]) for r,a,b in zip(te,t,q)]
    assert f1(t,q)==j['full_scores']['all_residual_cnn']
    assert len(list(csv.DictReader((p/'provenance.csv').open())))==79
    for key in ['frozen_cnn_keep','retrain_selected_only_lr']:
      assert len(j[key]['random'])==40 and len(j[key]['contiguous'])==26
    for f in ('spectra','masking','confusion'):ET.parse(p/(f+'.svg'))
    print('PASS: source, specimen split, 79 provenance rows, frozen weights, CSV/metric agreement, masking controls and figure XML')
if __name__=='__main__':main()
