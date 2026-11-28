import argparse,numpy as np
from spectra import ROOT,LABELS,GRID,load,table,split,detrend,predict
def main():
    cli=argparse.ArgumentParser(description='Frozen CNN inference on a held Beckman accession.')
    cli.add_argument('accession',nargs='?');a=cli.parse_args()
    rows,_=load();_,te=split(table(rows,'beck'));groups={r[0]:r for r in te}
    if a.accession is None:
        print('Held accessions: '+', '.join(groups));return
    if a.accession.upper() not in groups:cli.error('Not a held accession.')
    g,t,x=groups[a.accession.upper()]
    w=np.load(ROOT/'results/cnn_weights.npz',allow_pickle=False)
    assert list(w['labels'])==list(LABELS) and np.array_equal(w['wavelength_nm'],GRID)
    print(f'{g}: predicted {LABELS[predict(detrend(x[None,:]),w)[0]]}; dataset label {LABELS[t]}')
if __name__=='__main__':main()
