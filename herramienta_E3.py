"""FIN443 E3. Adaptación declarada de pautas D4/D5 y enunciado D6, con IA."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2
from scipy.optimize import brentq
from scipy.special import xlogy


def retornos(d, rut):
    cart=pd.read_csv(d/'carteras_E3.csv',dtype={'rut':str})
    normalize=lambda s:s.replace('.','').replace('-','').lower().strip()
    cart=cart[cart.rut.map(normalize)==normalize(rut)]
    if len(cart)!=20 or cart.id.nunique()!=20 or not np.isclose(cart.peso.sum(),1,atol=1e-5):
        raise ValueError('Cartera inválida: revise RUT y pesos')
    ma=pd.read_csv(d/'maestro_emisores.csv',dtype=str)
    s=pd.read_csv(d/'precios_SCL.csv',sep=';',decimal=',').rename(columns={'cierre':'precio'})
    s['fecha']=pd.to_datetime(s.fecha,format='%d/%m/%Y').dt.strftime('%Y-%m-%d'); s['bolsa']='SCL'
    n=pd.read_csv(d/'precios_NYC.csv').rename(columns={'date':'fecha','close':'precio'}); n['bolsa']='NYC'
    cols=['fecha','ticker','precio','version','bolsa']; x=pd.concat([s[cols],n[cols]],ignore_index=True)
    dates=pd.Index(sorted(x.fecha.unique()),name='fecha')
    x=x.sort_values(['fecha','ticker','version'],ascending=[True,True,False],kind='stable').drop_duplicates(['fecha','ticker'])
    x=x.merge(ma[['ticker','id','desde','hasta']],on='ticker',how='left'); x=x[(x.fecha>=x.desde)&(x.fecha<=x.hasta)].copy()
    sal=pd.read_csv(d/'salidas_de_bolsa.csv',sep=';',decimal=','); x=x.merge(sal[['id','ultimo_dia']],on='id',how='left'); x=x[x.ultimo_dia.isna()|(x.fecha<=x.ultimo_dia)].copy()
    fx=pd.read_csv(d/'tipo_cambio.csv',sep=';',decimal=','); fx['fecha']=pd.to_datetime(fx.fecha,format='%d-%m-%Y').dt.strftime('%Y-%m-%d'); fx=fx.sort_values('fecha').set_index('fecha').clp_por_usd
    x['fx']=np.where(x.bolsa=='SCL',fx.reindex(x.fecha,method='ffill').to_numpy(),1.)
    ev=pd.read_csv(d/'eventos_corporativos.csv').merge(ma[['ticker','id','desde','hasta']],on='ticker',how='left'); ev=ev[(ev.fecha>=ev.desde)&(ev.fecha<=ev.hasta)]
    for typ,col,default in [('SPLIT','k',1.),('DIVIDENDO','div',0.)]:
        e=ev[ev.tipo==typ].drop_duplicates(['id','fecha'],keep='last').set_index(['id','fecha']).valor
        x[col]=e.reindex(pd.MultiIndex.from_frame(x[['id','fecha']])).fillna(default).to_numpy()
    x=x.sort_values(['id','fecha']); usd=x.precio/x.fx; prev=usd.groupby(x.id).shift()
    x['total']=(x.precio*x.k+x['div'])/x.fx/prev-1; x['precio_ret']=x.precio*x.k/x.fx/prev-1
    rr=x[['fecha','id','total','precio_ret']].dropna(subset=['total'])
    finals=[]
    for row in sal.itertuples():
        j=dates.searchsorted(row.ultimo_dia,side='right')
        if j<len(dates) and row.id in set(ma.id): finals.append((dates[j],row.id,row.retorno_final,row.retorno_final))
    rr=pd.concat([rr,pd.DataFrame(finals,columns=rr.columns)],ignore_index=True)
    market=rr.groupby('fecha').total.mean().reindex(dates,fill_value=0.)
    w=cart.set_index('id').peso
    c=rr[rr.id.isin(w.index)].drop_duplicates(['fecha','id'],keep='last').copy()
    c[['total','precio_ret']]=c[['total','precio_ret']].mul(c.id.map(w),axis=0)
    p=c.groupby('fecha')[['total','precio_ret']].sum().reindex(dates,fill_value=0.)
    p['mercado']=market
    return p


def tests(I, confidence):
    I=np.asarray(I,dtype=int); n=len(I); k=I.sum(); p=1-confidence
    def ll(a,b,prob): return xlogy(a,1-prob)+xlogy(b,prob)
    uc=max(0.,2*(ll(n-k,k,k/n)-ll(n-k,k,p)))
    a,b=I[:-1],I[1:]; counts=np.bincount(2*a+b,minlength=4); n00,n01,n10,n11=counts
    p01=n01/max(n00+n01,1); p11=n11/max(n10+n11,1); p1=(n01+n11)/sum(counts)
    ind=max(0.,2*(ll(n00,n01,p01)+ll(n10,n11,p11)-ll(n00+n10,n01+n11,p1)))
    return chi2.sf(uc,1),chi2.sf(uc+ind,2)


def d4(p,par):
    x=p.loc[par.inicio:]; r=x.total.to_numpy(); L=-r; m=x.mercado.to_numpy(); a=par.alfa; v=int(par.ventana); z=norm.ppf(a)
    q=np.quantile(L,a); sd=L.std(ddof=1)
    wins=np.lib.stride_tricks.sliding_window_view(L,v)[:-1]; h=np.quantile(wins,a,axis=1); normal=wins.mean(axis=1)+z*wins.std(axis=1,ddof=1)
    s0=np.var(r[:v],ddof=1); ew=g=s0; vh=[]; vg=[]
    for t in range(v,len(r)):
        vh.append(z*np.sqrt(ew)); vg.append(z*np.sqrt(g))
        ew=par['lambda']*ew+(1-par['lambda'])*r[t]**2
        g=(1-par.garch_alfa-par.garch_beta)*s0+par.garch_alfa*r[t]**2+par.garch_beta*g
    bt={}
    for name,pred in [('Histórico',h),('Normal',normal),('RiskMetrics',vh),('GARCH',vg)]:
        I=L[v:]>pred; k,cc=tests(I,a); bt[name]={'incumplimientos':int(I.sum()),'kupiec':k,'christoffersen':cc,'n':len(I)}
    k=bt['Histórico']['kupiec']; cc=bt['Histórico']['christoffersen']
    return dict(N_DIAS=len(r),RET_ACUM=np.prod(1+r)-1,VAR_HIST=q,ES_HIST=L[L>=q].mean(),VAR_NORMAL=L.mean()+sd*z,ES_NORMAL=L.mean()+sd*norm.pdf(z)/(1-a),BT_INCUMPL_HIST=bt['Histórico']['incumplimientos'],KUPIEC_PVALOR=k,CHRIST_PVALOR_CC=cc,BETA_MERCADO=np.cov(r,m,ddof=1)[0,1]/np.var(m,ddof=1)),bt


def nss(t,t1,t2):
    t=np.atleast_1d(t); u=t/t1; w=t/t2; f=-np.expm1(-u)/u; g=-np.expm1(-w)/w
    return np.column_stack([np.ones(len(t)),f,f-np.exp(-u),g-np.exp(-w)])


def d5(d,p,par):
    a=pd.read_csv(d/'tasas_mercado.csv',comment='#').sort_values(['instrumento','version'],ascending=[True,False]).drop_duplicates('instrumento'); a=a[a.estado=='ok']
    y=np.where(a.tasa>.3,a.tasa/100,a.tasa); t=np.where(a.unidad=='dias',a.plazo/365,np.where(a.unidad=='meses',a.plazo/12,a.plazo))
    z=np.where(a.convencion=='continua',y,np.where(a.convencion=='efectiva_anual',np.log1p(y),2*np.log1p(y/2)))
    best=np.inf
    for t1 in np.arange(.25,5.01,.25):
        for t2 in np.arange(5.5,20.01,.5):
            X=nss(t,t1,t2); b=np.linalg.lstsq(X,z,rcond=None)[0]; err=np.sum((z-X@b)**2)
            if err<best-1e-18: best=err; fit=(t1,t2,b)
    def curve(t): return nss(t,fit[0],fit[1])@fit[2]
    rf=curve(par['T'])[0]; T=par['T']; S=par.S0; K=S*par.k_put; v=int(par.ventana)
    h=p.loc[par.inicio:par.fecha_valoracion]; r=h.precio_ret.to_numpy(); q=np.log1p((h.total-h.precio_ret).iloc[-252:].sum()); sig=np.std(r[-v:],ddof=1)*np.sqrt(252)
    s0=np.var(r[:v],ddof=1); ga=par.garch_alfa; gb=par.garch_beta; g=s0
    for ret in r[v:]: g=(1-ga-gb)*s0+ga*ret**2+gb*g
    phi=ga+gb; days=par.horizonte_dias; sigma=np.sqrt(252*(s0+(g-s0)*(1-phi**days)/(days*(1-phi))))
    def bs(k):
        d1=(np.log(S/k)+(rf-q+sigma**2/2)*T)/(sigma*np.sqrt(T)); d2=d1-sigma*np.sqrt(T)
        return k*np.exp(-rf*T)*norm.cdf(-d2)-S*np.exp(-q*T)*norm.cdf(-d1), S*np.exp(-q*T)*norm.cdf(d1)-k*np.exp(-rf*T)*norm.cdf(d2), -np.exp(-q*T)*norm.cdf(-d1)
    put,_,delta=bs(K); kc=brentq(lambda k:bs(k)[1]-put,S,10*S)
    bonds=pd.read_csv(d/'bonos_fondo.csv'); fv=pd.Timestamp(par.fecha_valoracion); ts=[]; cfs=[]
    for b in bonds.itertuples():
        end=pd.Timestamp(b.vencimiento); j=0
        while True:
            date=end-pd.DateOffset(months=j*(12//int(b.frecuencia)))
            if date<=fv: break
            ts.append((date-fv).days/365); cfs.append(b.nominal_usd_mm*b.cupon_anual_pct/100/b.frecuencia+(b.nominal_usd_mm if j==0 else 0)); j+=1
    ts=np.array(ts); cfs=np.array(cfs); zr=curve(ts)
    def pv(sh): return np.sum(cfs*np.exp(-(zr+sh)*ts))
    P=pv(0); up=pv(.0001); down=pv(-.0001)
    return dict(R_T=rf,Q_DIVIDENDOS=q,SIGMA_HIST=sig,BS_PUT=put,PUT_DELTA=delta,COLLAR_K_CALL=kc,VALOR_BONOS=P,DURACION_MOD=(down-up)/(2*P*.0001),CONVEXIDAD=(up+down-2*P)/(P*.0001**2),CAMBIO_SHOCK_REAL=pv(par.shock_pb/10000)/P-1)


def d6(d,p,par):
    x=p.loc[par.inicio:]; r=x.total.to_numpy(); m=x.mercado.to_numpy(); n=int((x.index<=par.fin_estimacion).sum()); v=int(par.ventana)
    tb=pd.read_csv(d/'tbill_3m.csv'); tb['DATE']=pd.to_datetime(tb.DATE,format='%m/%d/%Y').dt.strftime('%Y-%m-%d'); tb['DTB3']=pd.to_numeric(tb.DTB3,errors='coerce'); tb=tb.dropna(subset=['DTB3']).sort_values('DATE').set_index('DATE'); rf=tb.DTB3.reindex(x.index,method='ffill').to_numpy()/100/252
    e=(r-rf)[:n]; em=(m-rf)[:n]; L=int(4*(n/100)**(2/9)); centered=e-e.mean(); V=centered@centered/n
    for j in range(1,L+1): V+=2*(1-j/(L+1))*(centered[j:]@centered[:-j])/n
    X=np.column_stack([np.ones(n),em]); coef=np.linalg.lstsq(X,e,rcond=None)[0]; u=e-X@coef; U=X*u[:,None]; cov=U.T@U
    for j in range(1,L+1):
        z=U[j:].T@U[:-j]; cov+=(1-j/(L+1))*(z+z.T)
    inv=np.linalg.inv(X.T@X); se=np.sqrt(np.diag(inv@cov@inv))
    s0=np.var(r[:n],ddof=1); pairs=[(a/100,b/100) for a in range(1,31) for b in range(50,99) if a+b<99.5]; A,B=np.array(pairs).T; omega=(1-A-B)*s0; g=np.full(len(A),s0); ll=np.zeros(len(A))
    for ret in r[:n]: ll+=-.5*(np.log(2*np.pi*g)+ret**2/g); g=omega+A*ret**2+B*g
    best=np.argmax(ll); a,b=pairs[best]; ew=g=s0; h2=[]; g2=[]
    for ret in r:
        h2.append(ew); g2.append(g); ew=par['lambda']*ew+(1-par['lambda'])*ret**2; g=(1-a-b)*s0+a*ret**2+b*g
    hist=np.array([np.var(r[t-v:t],ddof=1) for t in range(n,len(r))]); hs=[hist,np.array(h2[n:]),np.array(g2[n:])]; Q=[np.mean(np.log(h)+r[n:]**2/h) for h in hs]
    return dict(T_CLASICO=e.mean()/(e.std(ddof=1)/np.sqrt(n)),T_NW=e.mean()/np.sqrt(V/n),ALFA_ANUAL=252*coef[0],T_ALFA_NW=coef[0]/se[0],GARCH_ALFA=a,GARCH_BETA=b,QLIKE_HIST=Q[0],QLIKE_EWMA=Q[1],QLIKE_GARCH=Q[2],MEJOR_MODELO=int(np.argmin(Q)+1))


def main():
    if len(sys.argv)!=4: raise SystemExit('Uso: python herramienta_E3.py carpeta_datos RUT carpeta_salida')
    d=Path(sys.argv[1]); out=Path(sys.argv[3]); out.mkdir(parents=True,exist_ok=True)
    p=retornos(d,sys.argv[2]); par=lambda f:pd.read_csv(d/f).iloc[0]
    m,bt=d4(p,par('parametros_riesgo.csv')); m.update(d5(d,p,par('parametros_D5.csv'))); m.update(d6(d,p,par('parametros_D6.csv')))
    assert len(m)==30 and np.isfinite(list(m.values())).all()
    pd.DataFrame(m.items(),columns=['metrica','valor']).to_csv(out/'resultados_E3.csv',index=False,float_format='%.15g')
    pd.DataFrame.from_dict(bt,orient='index').rename_axis('modelo').to_csv(out/'backtest_E3.csv')
    print('30 métricas escritas en',out/'resultados_E3.csv')

if __name__=='__main__': main()
