"""Fit fixed-budget critics and compare errors on identical held-out episodes."""
import json
import jax
import jax.numpy as jnp
import numpy as np
import optax
from mycormarl.algos.ppo import ActorCritic
from mycormarl.soil.observations import SoilObservationGrid
from mycormarl.training import _atomic_write



def score(root, progress):
    protocol=json.loads((root/'protocol.json').read_text())
    report_path = root / "report.json"
    if report_path.exists():
        prior = json.loads(report_path.read_text())
        if prior.get("status") == "complete" and prior["protocol"] == protocol:
            return prior
    compare_soil = protocol["settings"].get("compare_soil", False)
    modes = ("compact", "compact_soil") if compare_soil else ("local", "compact", "clock_residual")
    baseline = modes[0]
    fit_seeds=protocol["settings"]["critic_fit_seeds"]
    updates=protocol["settings"]["critic_fit_updates"]
    batch=protocol["settings"]["critic_fit_minibatch_size"]
    agents=('plant','fungus')
    report=dict(protocol=protocol,baseline=baseline,fit_seeds=fit_seeds,fit_updates=updates,
                fit_minibatch_size=batch,fit_lr=1e-3,
                gate=dict(required_rmse_reduction=.10,maximum_rmse_regression=.05,
                          complete_both_frozen_policies=True),results={},episodes=[])
    files=sorted(root.glob('*.npz'))
    for p in files:
        with np.load(p) as e:
            report['episodes'].append(json.loads(str(e['metadata'])))
    report['rejected']=[json.loads(p.read_text()) for p in sorted(root.glob('*-rejected.json'))]

    def fit_model(features, y, held, seed, residual):
        model=ActorCritic(activation='tanh',critic_time_residual=residual)
        key=jax.random.PRNGKey(seed)
        params=model.init(key,jnp.zeros(6),features[0])
        for field in ('critic_value','critic_clock_value'):
            if field in params['params']:
                params['params'][field]=jax.tree.map(jnp.zeros_like,params['params'][field])
        optimizer=optax.adam(1e-3)
        dummy_obs=jnp.zeros(6)
        def loss(weights,x,y):
            v=model.apply(weights,jnp.broadcast_to(dummy_obs,(len(x),6)),x)[1]
            return ((v-y)**2).mean()
        def one(i,carry):
            weights,state=carry
            indices=jax.random.randint(jax.random.fold_in(key,i),(batch,),0,len(y))
            grad=jax.grad(loss)(weights,features[indices],y[indices])
            delta,state=optimizer.update(grad,state)
            return optax.apply_updates(weights,delta),state
        params,_=jax.jit(lambda params:jax.lax.fori_loop(
            0,updates,one,(params,optimizer.init(params))))(params)
        return np.asarray(model.apply(params,jnp.zeros((len(held),6)),held)[1])

    def errors(pred,test,mask):
        e=pred-test
        def row(sel):
            x=e[sel]
            y=test[sel]
            return dict(count=int(len(x)),rmse=float(np.sqrt(np.mean(x**2))) if len(x) else None,
                        mae=float(np.mean(abs(x))) if len(x) else None,
                        bias=float(np.mean(x)) if len(x) else None,
                        target_variance=float(np.var(y)) if len(y) else None)
        phase=np.arange(test.shape[1])[None,:]*4//test.shape[1]
        return dict(pooled=row(mask),quarter=[row(mask&(phase==q)) for q in range(4)],
                    episode=[row(mask & (np.arange(len(test))[:,None]==i)) for i in range(len(test))])

    for reference in ('initial','early'):
        fit_ids=[i for i in protocol['fit_ids'] if (root/f'{reference}-{i}.npz').exists()]
        test_ids=[i for i in protocol['test_ids'] if (root/f'{reference}-{i}.npz').exists()]
        if len(fit_ids) < len(protocol["fit_ids"]) or len(test_ids) < len(protocol["test_ids"]):
            continue
        progress("scoring_frozen_policy", policy=reference, seed=None)
        def load(ids):
            frames=[]
            for seed in ids:
                with np.load(root/f'{reference}-{seed}.npz') as e:
                    frames.append(tuple(e[key] for key in ('global_obs','returns','active')))
            return tuple(np.stack(col) for col in zip(*frames,strict=True))
        xf,yf,vf=load(fit_ids)
        xt,yt,vt=load(test_ids)
        results=report['results'][reference]=dict(fit_ids=fit_ids,test_ids=test_ids,agents={})
        for index,agent in enumerate(agents):
            fit=yf[:,:,index]
            test=yt[:,:,index]
            mask=vf[:,:,index]
            test_mask=vt[:,:,index]
            scale=max(float(np.std(fit[mask])),1e-8)
            rows=results['agents'][agent]={}
            alive_count=mask.sum(axis=0)
            time_prediction=np.divide(np.where(mask,fit,0).sum(axis=0),np.maximum(alive_count,1))
            time_prediction=np.interp(np.arange(len(alive_count)),np.flatnonzero(alive_count),
                                      time_prediction[alive_count>0])
            rows['time_only']=errors(np.broadcast_to(time_prediction,test.shape),test,test_mask)
            columns=(np.arange(xf.shape[-1])>=1+6*index)&(np.arange(xf.shape[-1])<7+6*index)
            for mode in modes:
                if mode == "local":
                    chosen = columns
                elif compare_soil and mode == "compact":
                    chosen = np.arange(xf.shape[-1]) < xf.shape[-1] - SoilObservationGrid.feature_count
                else:
                    chosen = np.ones(xf.shape[-1], bool)
                x0=jnp.asarray(xf[mask]*chosen)
                x1=jnp.asarray(xt.reshape((-1,xt.shape[-1]))*chosen)
                y=jnp.asarray(fit[mask]/scale,dtype=jnp.float32)
                trials=[]
                for seed in fit_seeds:
                    pred=fit_model(x0,y,x1,seed,mode=='clock_residual').reshape(test.shape)*scale
                    trials.append(errors(pred,test,test_mask))
                rows[mode]=dict(trials=trials,
                        median_rmse=float(np.median([r['pooled']['rmse'] for r in trials])))
                print(reference,agent,mode,rows[mode]['median_rmse'],flush=True)
        _atomic_write(root/'report.json',(json.dumps(report,indent=2,allow_nan=False)+'\n').encode())

    if set(report['results'])=={'initial','early'}:
        passes={}
        for mode in modes[1:]:
            changes=[r['agents'][agent][mode]['median_rmse']/r['agents'][agent][baseline]['median_rmse']-1
                     for r in report['results'].values() for agent in agents]
            passes[mode]=dict(rmse_changes=changes,
                              passes=min(changes)<=-.10 and max(changes)<=.05)
        report['gate_results']=passes
    report['status'] = 'complete'
    _atomic_write(root/'report.json',(json.dumps(report,indent=2,allow_nan=False)+'\n').encode())

    return report
