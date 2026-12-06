"""Render development-only comparisons, paired effects and optimization curves."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRIMARY = ('day_1_2_k10', 10, 'previous')
LABELS = {'eegnet':'EEGNet','deepconvnet':'DeepConvNet','conformer':'EEG-Conformer',
          'tsmmf':'TSMMF-inspired','spectral':'Spectral CNN','ridge_spectral':'Temporal spectral ridge','ridge_pooled':'Pooled spectral ridge',
          'cdra_linear_v1':'Linear CDRA V1','cdra_neural_v1':'Neural CDRA V1',
          'population_v1':'Population physiology V1','ratings_population_v1':'Ratings + population V1',
          'global_mean':'Global mean','stimulus':'Stimulus + theme','ratings_only':'Ratings only'}


def label(name):
    if name in LABELS:
        return LABELS[name]
    model, objective = name.removesuffix('_ratings').rsplit('_',1)
    return LABELS.get(model,model)+' · '+objective+(' + ratings' if name.endswith('_ratings') else '')


def finish(fig, path):
    fig.savefig(path, dpi=190, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def render(output, records):
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                         'axes.labelcolor':'#253447','axes.titlecolor':'#172938'})
    data = pd.DataFrame(records)
    name,k,arm = PRIMARY
    base = data.loc[data.panel.eq(name) & data.dose.eq(k) & data.arm.eq(arm)].copy()
    main = base.loc[~base.model.str.endswith('_direct_ratings')].sort_values('macro_mae',ascending=False)
    if main.empty:
        return
    n, q = int(main.ids.iloc[0]), int(main.queries.iloc[0])
    subtitle = f'Day 1 → Day 2 · k = 10 previous-day ratings · {n} participants · {q} queries'
    fig, ax = plt.subplots(figsize=(9.,max(4.,.34*len(main)+1.3)),layout='constrained')
    colors = np.where(main.model.isin(['stimulus','ratings_only']),'#dd7949','#3b6998')
    y = np.arange(len(main))
    ax.barh(y,main.macro_mae,color=colors,alpha=.92)
    ax.set_yticks(y,[label(key) for key in main.model])
    ax.bar_label(ax.containers[0],fmt='%.3f',padding=4,fontsize=9)
    ax.set_xlim(0,main.macro_mae.max()*1.12)
    ax.set_xlabel('Participant-macro MAE (arousal rating points)')
    ax.set_title('HABS development baseline comparison\n'+subtitle,loc='left',pad=10)
    finish(fig,output/'baseline_comparison.png')

    paired = base.loc[base.model.str.endswith('_residual_ratings') | base.model.isin(
        ['stimulus','ratings_only','population_v1','ratings_population_v1','cdra_linear_v1','cdra_neural_v1'])]
    paired = paired.sort_values('delta_ratings',ascending=False)
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(12,max(4.,.39*len(paired)+1.2)),layout='constrained')
    for suffix, ax, title in zip(('stim','ratings'),axes,('Against stimulus + theme','Against ratings only')):
        center = paired['delta_'+suffix].to_numpy()
        lower, upper = np.array(paired['ci_'+suffix].tolist()).T
        y = np.arange(len(paired))
        ax.hlines(y,lower,upper,color='#3b6998',linewidth=2)
        ax.scatter(center,y,color='#224677',s=30,zorder=3)
        ax.axvline(0,color='#263747',linestyle='--',alpha=.7)
        ax.set_yticks(y,[label(key) for key in paired.model])
        ax.set_title(title)
        ax.set_xlabel('Paired ΔMAE (negative favors the model)')
        ax.grid(axis='x',alpha=.15)
    fig.suptitle('Participant-paired effects with 95% bootstrap intervals\n'+subtitle)
    finish(fig,output/'paired_effects.png')

    dose_response(data,output,'day_1_2_k10','calibration_dose_response.png')
    if data.panel.eq('day_1_2_k20').any():
        dose_response(data,output,'day_1_2_k20','calibration_dose_response_k20.png')

    histories = sorted(path for path in output.glob('*/history.csv')
                       if path.with_name('metrics.json').is_file())
    if histories:
        fig, axes = plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for path in histories:
            hist = pd.read_csv(path)
            axes[0].plot(hist.epoch,hist.train_huber,label=label(path.parent.name))
            axes[1].plot(hist.epoch,hist.val_macro_mae,label=label(path.parent.name))
        for axis, title in zip(axes,['Training Huber loss','Independent development macro MAE']):
            axis.set_title(title)
            axis.set_xlabel('Epoch')
            axis.grid(alpha=.15)
        axes[1].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=8)
        finish(fig,output/'training_curves.png')


def dose_response(data, output, panel, filename):
    fixed = {'stimulus','ratings_only','cdra_neural_v1'}
    fixed.update(key for key in data.model.unique() if key.endswith('_residual_ratings'))
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(12,5),layout='constrained')
    for axis, calibration in zip(axes,['previous','same_day']):
        tab = data.loc[data.panel.eq(panel) & data.arm.eq(calibration) & data.model.isin(fixed)]
        for model, vals in tab.groupby('model'):
            axis.plot(vals.dose,vals.macro_mae,marker='o',label=label(model))
        axis.set_xticks(sorted(tab.dose.unique()))
        axis.set_xlabel('Calibration ratings')
        axis.set_title(calibration.replace('_',' ').title())
        axis.grid(alpha=.2)
    axes[0].set_ylabel('Participant-macro MAE')
    axes[1].legend(loc='upper left',bbox_to_anchor=(1.01,1),frameon=False,fontsize=8)
    tab = data.loc[data.panel.eq(panel)]
    n, q = tab.iloc[0][['ids','queries']]
    fig.suptitle(f'Day 1 → Day 2 calibration · {n} participants · {q} fixed queries')
    finish(fig,output/filename)
