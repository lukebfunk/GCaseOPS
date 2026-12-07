# from functools import partial
import numpy as np
import pandas as pd

from .constants import *
from .utils import groupby_histogram, groupby_reduce_concat
from scipy.stats import ecdf, wasserstein_distance, ks_2samp, ttest_ind, median_abs_deviation

import seaborn as sns
import matplotlib.pyplot as plt

def normalize_robust(df,control_query='gene_symbol_0=="nontargeting"'):
    df_control = df.query(control_query)
    medians = np.nanmedian(df_control,axis=0)
    mads = median_abs_deviation(df_control,scale='normal',nan_policy='omit',axis=0)
    return (df-medians)/mads

def delta_auc(sample, control, absolute=False, normalize=False):       
    control_ecdf = ecdf(control).cdf
    sample_ecdf = ecdf(sample).cdf
    
    evaluation_points = np.sort(np.concatenate([control_ecdf.quantiles,sample_ecdf.quantiles]))

    vals = control_ecdf.evaluate(evaluation_points)-sample_ecdf.evaluate(evaluation_points)
    
    if absolute:
        vals = np.abs(vals)
    
    if normalize:
        eval_min, eval_max = evaluation_points.min(),evaluation_points.max()
        norm_evaluation_points = (evaluation_points-eval_min)/(eval_max-eval_min)
        return np.trapz(vals, x=norm_evaluation_points)
    else:
        return np.trapz(vals, x=evaluation_points)

def process_rep(df, value='dapi_gfp_corr_nucleus',
               sgRNA_index=('sgRNA_name', 'gene_symbol')):
    """Calculate statistics for one replicate. "w_dist" corresponds to 
    "sgRNA translocation defect" in 2019 paper.
    
    Example:

    sample_index = ['replicate', 'stimulant', 'well']
    genes = ['MYD88', 'TRADD', 'nontargeting']
    stats = (df_cells
     .groupby(sample_index)
     .apply(process_rep).reset_index()
    )
    """
    sgRNA_index = list(sgRNA_index)
    nt = df.query('gene_symbol == "non-targeting"')[value]
    w_dist = lambda x: wasserstein_distance(x, nt)
    ks_test = lambda x: ks_2samp(x, nt)
    t_test = lambda x: ttest_ind(x, nt)

    return (df
     .groupby(sgRNA_index)[value]
     .pipe(groupby_reduce_concat, 'mean', 'count', 
           w_dist=w_dist, ks_test=ks_test, t_test=t_test)
     .assign(ks_pval=lambda x: x['ks_test'].apply(lambda y: y.pvalue))
     .assign(ks_stat=lambda x: x['ks_test'].apply(lambda y: y.statistic))
     .assign(ttest_pval=lambda x: x['t_test'].apply(lambda y: y.pvalue))
     .assign(ttest_stat=lambda x: x['t_test'].apply(lambda y: y.statistic))
    )


def score_genes_simple(df_stats):
    """Score genes by average translocation defect.
    """
    df_gene_stats = (df_stats
     .groupby(['gene_symbol', 'stimulant'])
     .apply(lambda x: x.eval('mean * count').sum() / x['count'].sum())
     .rename('mean')
     .reset_index()
     .pivot_table(index='gene_symbol', columns='stimulant', values='mean')
    )
    for col in df_gene_stats:
        df_gene_stats[f'{col}_rank'] = df_gene_stats[col].rank().astype(int)
    return df_gene_stats


def score_genes(df_stats):
    pass

def median_polish(df, info_cols, epsilon=0.01, max_iterations=10):
    df.loc[:,'row'] = df.loc[:,'well'].str[:1]
    df.loc[:,'col'] = df.loc[:,'well'].str[1:]
    df_residuals = df.set_index(info_cols+['row','col']).copy()

    df_running_row_medians = pd.DataFrame(
        np.zeros((df_residuals.index.get_level_values('row').nunique(),len(df_residuals.columns))),
        index = df_residuals.index.get_level_values('row').unique(),
        columns = df_residuals.columns
    )

    df_running_col_medians = pd.DataFrame(
        np.zeros((df_residuals.index.get_level_values('col').nunique(),len(df_residuals.columns))),
        index = df_residuals.index.get_level_values('col').unique(),
        columns = df_residuals.columns
    )

    s_global_offset = df_running_row_medians.iloc[0].rename('global_offset')
    s_previous_sum = df_running_col_medians.sum().copy()

    for i in range(max_iterations):
        # translated from https://github.com/SurajGupta/r-source/blob/master/src/library/stats/R/medpolish.R

        # take the row medians
        df_row_medians = df_residuals.groupby(['row']).median()
        s_col_medians_median = df_running_col_medians.median() # row of column medians

        # subtract row medians from data (median scrape)
        arr = []
        for (_,df_row),(_,s_row_median) in zip(df_residuals.groupby('row'),df_row_medians.groupby('row')):
            arr.append(df_row-s_row_median)
        df_residuals = pd.concat(arr)

        # update running medians
        df_running_row_medians += df_row_medians
        df_running_col_medians -= s_col_medians_median

        # update global offset
        s_global_offset += s_col_medians_median
        
        # take the col medians
        df_col_medians = df_residuals.groupby(['col']).median()
        s_row_medians_median = df_running_row_medians.median() # column of row medians

        # subtract col medians from data
        arr = []
        for (_,df_col),(_,s_col_median) in zip(df_residuals.groupby('col'),df_col_medians.groupby('col')):
            arr.append(df_col-s_col_median)
        df_residuals = pd.concat(arr)

        # update running medians
        df_running_col_medians += df_col_medians 
        df_running_row_medians -= s_row_medians_median

        # update global offset
        s_global_offset += s_row_medians_median

        s_current_sum = df_residuals.abs().sum()

        if all(np.isclose(s_current_sum,np.zeros(s_current_sum.shape))) | all(abs(s_current_sum-s_previous_sum) < (epsilon*s_current_sum)):
            break
        else:
            s_previous_sum = s_current_sum
    print(f'{i+1} total iterations run.')
    return df_residuals, df_running_row_medians, df_running_col_medians, s_global_offset

def apply_median_polish_transform(df, info_cols, df_row_offsets, df_col_offsets, s_global_offsets):
    df['row'] = df['well'].str[:1]
    df['col'] = df['well'].str[1:]
    df_residuals = df.set_index(info_cols+['row','col']).copy()

    arr = []

    for (_,df_row),(_,s_row_offset) in zip(df_residuals.groupby('row'),df_row_offsets.groupby('row')):
        for (_,df_well),(_,s_col_offset) in zip(df_row.groupby('col'),df_col_offsets.groupby('col')):
            arr.append(df_well-s_row_offset-s_col_offset-s_global_offsets)
    
    return pd.concat(arr)

def plot_simple_distributions(data,feature,df_control,replicate_col='sgRNA_name_0',ax=None,color=None,
                              control_kwargs=dict(),condition_kwargs=dict(),**kwargs):
    control_alpha = control_kwargs.pop('alpha',0.25)
    control_color = control_kwargs.pop('color','gray')
    condition_fill = condition_kwargs.pop('fill',False)
    ax = sns.histplot(df_control,x=feature,
                      alpha=control_alpha,color=control_color,**control_kwargs,
                      element='step',stat='proportion',**kwargs,ax=ax)
    for _,df_rep in data.groupby(replicate_col):
        sns.histplot(df_rep,x=feature,
                     fill=condition_fill,**condition_kwargs,
                     element='step',stat='proportion',color=color,**kwargs,ax=ax)
    return ax

def plot_distributions(df_cells, gene, feature, col, bins, gene_col='gene_symbol',
        control_query=None, hue=None, col_order=None, row=None, row_order=None, cumulative=True,
        backend='plt', fg_kws=dict(), hist_kws=dict()):
    if control_query is not None:
        # assert hue is not None
        df_neg = (df_cells
        .query(control_query))#.assign(**{hue:'control'}))
        df_plot = df_cells.query(f'{gene_col} == @gene')
        # df_plot = pd.concat([df_neg, df_gene])
    else:
        df_plot = df_cells

    hist_kws.update(dict(bins=bins,
                    cumulative=cumulative))
    if backend == 'plt':
        # histtype=hist_kws.pop('histtype','step')
        # density=hist_kws.pop('density',True)
        hist_kws['histtype'] = hist_kws.pop('histtype','step')
        hist_kws['density'] = hist_kws.pop('density',True)
        plot_func = plt.hist
        # plot_func = partial(plt.hist,
        #     histtype=histtype,
        #     density=density)
    elif backend == 'sns':
        hist_kws['element'] = hist_kws.pop('element','step')
        plot_func = sns.histplot
        # plot_func = partial(sns.histplot,
        #     element=hist_kws.pop('element','step'))

    fg = (df_plot
    .pipe(sns.FacetGrid, hue=hue, col_order=col_order,
        col=col, row=row, row_order=row_order,**fg_kws)
    .map(plot_func, feature, **hist_kws)
    )
    if control_query is not None:
        for ax in fg.axes.flat:
            ax.set_yticks([])
            right_ax = ax.twinx()
            if backend=='plt':
                right_ax.hist(df_neg[feature],histtype=histtype,density=density,color='gray',alpha=0.5,**hist_kws)
            elif backend=='sns':
                plot_func(df_neg[feature],**hist_kws,color='gray',alpha=0.25,edgecolor=None,ax=right_ax)
            right_ax.set_yticks([])
            right_ax.set_ylabel('')
    return fg

def plot_distributions_cell2019(df_cells, gene):
    
    df_neg = (df_cells
     .query('gene_symbol == "nt"').assign(sgRNA_name='nt'))
    df_gene = df_cells.query('gene_symbol == @gene')
    df_plot = pd.concat([df_neg, df_gene])

    replicates = sorted(set(df_plot['replicate']))
    bins = np.linspace(-1, 1, 100)
    hist_kws = dict(bins=bins, histtype='step', density=True, 
                    cumulative=True)
    row_order = 'TNFa', 'IL1b'
    fg = (df_plot
     .pipe(sns.FacetGrid, hue='sgRNA_name', col_order=replicates,
           col='replicate', row='stimulant', row_order=row_order)
     .map(plt.hist, 'dapi_gfp_corr_nuclear', **hist_kws)
    )
    
    return fg


# OLD (pre-binned)

def cells_to_distributions(df_cells, bins, column='dapi_gfp_corr_nuclear'):
    """
    
    Make sure to .dropna() first.
    """
    index = [GENE_SYMBOL, SGRNA_NAME, REPLICATE, STIMULANT]
    return (df_cells
     .pipe(groupby_histogram, index, column, bins)
     )


def plot_distributions_old(df_dist):
    """Old plotting function. 
    Plots from data that is already binned. Pre-filter for gene symbol of
    interest and LG non-targeting guides (shown individually).
    """

    # sgRNA names
    hue_order = (df_dist.reset_index()['sgRNA_name'].value_counts()
        .pipe(lambda x: natsorted(set(x.index))))
    colors = iter(sns.color_palette(n_colors=10))
    palette, legend_data = [], {}
    for name in hue_order:
        palette += ['black' if name.startswith('LG') else colors.next()]
        legend_data[name] = patches.Patch(color=palette[-1], label=name)


    
    def plot_lines(**kwargs):
        df = kwargs.pop('data')
        color = kwargs.pop('color')
        ax = plt.gca()
        (df
         .filter(regex='\d')
         .T.plot(ax=ax, color=color)
        )

    fg = (df_dist
     .pipe(normalized_cdf)
     .reset_index()
     .pipe(sns.FacetGrid, row='stimulant', hue='sgRNA_name', col='replicate', 
           palette=palette, hue_order=hue_order)
     .map_dataframe(plot_lines)
     .set_titles("{row_name} rep. {col_name}")
     .add_legend(legend_data=legend_data)
    )
    return fg
