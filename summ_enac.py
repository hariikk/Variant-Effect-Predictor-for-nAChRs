import pandas as pd, numpy as np, ast, sys
def load(d):
    r=pd.read_csv(d+'/results.csv'); pc=np.array([ast.literal_eval(x) for x in r.per_class_f1]); r[['f1_lof','f1_nne','f1_gof']]=pc; return r
for d in sys.argv[1:]:
    try: r=load(d)
    except Exception as e: print(d,'missing'); continue
    print('\n',d, 'rows',len(r))
    g=r.groupby('condition')[['macro_f1','accuracy','f1_lof','f1_nne','f1_gof']].mean().round(3); print(g.to_string())
    p=r.pivot_table(index=['seed','fold'],columns='condition',values='macro_f1')
    if {'human_only','mixed'}<=set(p.columns):
        from scipy.stats import wilcoxon
        dlt=p.mixed-p.human_only; print('mixed-human macro delta %.3f  wilcoxon p=%.3f'%(dlt.mean(),wilcoxon(dlt).pvalue))
