from natsort import natsorted
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def plot_mapping_vs_threshold(df_reads, barcodes, threshold_var='peak',ax=None, **kwargs):
    """Plot the mapping rate and number of mapped spots against varying thresholds of 
    peak intensity, quality score, or a user-defined metric.

    Parameters
    ----------
    df_reads : pandas DataFrame
        Table of extracted reads from Snake.call_reads(). Can be concatenated results from
        multiple tiles, wells, etc.

    barcodes : list or set of strings
        Expected barcodes from the pool library design.

    threshold_var : string, default 'peak'
        Variable to apply varying thresholds to for comparing mapping rates. Standard variables are
        'peak' and 'QC_min'. Can also use a user-defined variable, but must be a column of the df_reads
        table.

    ax : None or matplotlib axis object, default None
        Optional. If not None, this is an axis object to plot on. Helpful when plotting on 
        a subplot of a larger figure.

    Other Parameters
    ----------------
    **kwargs
        Keyword arguments passed to sns.lineplot()
    
    Returns
    -------
    df_summary : pandas DataFrame
        Summary table of thresholds and associated mapping rates, number of spots mapped used for plotting.
    """
    # exclude spots not in cells
    df_passed = df_reads.copy().query('cell>0')

    # map reads
    df_passed.loc[:,'mapped'] = df_passed['barcode'].isin(barcodes)

    # define thresholds range
    if df_reads[threshold_var].max()<100:
        thresholds = np.array(range(0,int(np.quantile(df_passed[threshold_var],q=0.99)*1000)))/1000
    else:
        thresholds = list(range(0,int(np.quantile(df_passed[threshold_var],q=0.99)),10))

    # iterate over thresholds
    mapping_rate =[]
    spots_mapped = []
    for threshold in thresholds:
        df_passed = df_passed.query('{} > @threshold'.format(threshold_var))
        spots_mapped.append(df_passed[df_passed['mapped']].pipe(len))
        mapping_rate.append(df_passed[df_passed['mapped']].pipe(len)/df_passed.pipe(len))

    df_summary = pd.DataFrame(np.array([thresholds,mapping_rate,spots_mapped]).T,
        columns=['{}_threshold'.format(threshold_var),'mapping_rate','mapped_spots'])
    
    # plot
    if not ax:
        ax = sns.lineplot(data=df_summary, x='{}_threshold'.format(threshold_var), y='mapping_rate',**kwargs);
    else:
        sns.lineplot(data=df_summary, x='{}_threshold'.format(threshold_var), y='mapping_rate', ax=ax, **kwargs);
    ax.set_ylabel('mapping rate',fontsize=18);
    ax.set_xlabel('{} threshold'.format(threshold_var),fontsize=18);
    ax_right = ax.twinx()
    sns.lineplot(data=df_summary, x='{}_threshold'.format(threshold_var), y='mapped_spots', ax=ax_right, color='coral',**kwargs)
    ax_right.set_ylabel('mapped spots',fontsize=18);
    plt.legend(ax.get_lines()+ax_right.get_lines(),['mapping rate','mapped spots'],loc=7);

    return df_summary

def plot_count_heatmap(df,tile='tile',shape='square',plate='6W',return_summary=False,**kwargs):
    """Plot the count of items in df by well and tile in a convenient plate layout.
    Useful for evaluating cell and read counts across wells. The colorbar label can 
    be modified with:
        axes[0,0].get_figure().axes[-1].set_ylabel(LABEL)
    
    Parameters
    ----------
    df : pandas DataFrame

    tile : str, default 'tile'
        The column name to be used to group tiles, as sometimes 'site' is used.

    shape : str, default 'square'
        Shape of subplot for each well used in plot_plate_heatmap

    plate : {'6W','24W','96W'}
        Plate type for plot_plate_heatmap

    return_summary : boolean, default False
        If true, returns df_summary

    Other Parameters
    ----------------
    **kwargs
        Keyword arguments passed to plot_plate_heatmap()

    Returns
    -------
    df_summary : pandas DataFrame
        DataFrame used for plotting
        optional output, only returns if return_summary=True

    axes : np.array of matplotlib Axes objects
    """
    df_summary = (df
                  .groupby(['well',tile])
                  .size()
                  .rename('count')
                  .to_frame()
                  .reset_index()
                 )

    axes = plot_plate_heatmap(df_summary,shape=shape,plate=plate,**kwargs)

    if return_summary:
        return df_summary,axes
    return axes

def plot_cell_mapping_heatmap(df_cells, df_sbs_info, barcodes, mapping_to='one', shape='square', plate='6W',
    return_summary=False,**kwargs):
    """Plot the mapping rate of cells by well and tile in a convenient plate layout.

    Parameters
    ----------
    df_cells : pandas DataFrame
        DataFrame of all cells output from sbs mapping pipeline, e.g., concatenated outputs for all tiles and wells 
        of Snake.call_cells().

    df_sbs_info : pandas DataFrame
        DataFrame of all cells segmented from sbs images, e.g., concatenated outputs for all tiles and wells of 
        Snake.extract_phenotype_minimal(data_phenotype=nulcei,nuclei=nuclei) often used as sbs_cell_info rule in 
        Snakemake.

    barcodes : list, set of strings, or dictionary
        Expected barcodes from the pool library design. If different libraries in different wells, then can use a
        dictionary mapping {'well':[barcodes]}.

    mapping_to : {'one', 'any'}
        Cells to include as 'mapped'. 'one' only includes cells mapping to a single barcode, 'any' includes cells
        mapping to at least 1 barcode.

    shape : str, default 'square'
        Shape of subplot for each well used in plot_plate_heatmap

    plate : {'6W','24W','96W'}
        Plate type for plot_plate_heatmap

    return_summary : boolean, default False
        If true, returns df_summary

    Other Parameters
    ----------------
    **kwargs
        Keyword arguments passed to plot_plate_heatmap()

    Returns
    -------
    df_summary : pandas DataFrame
        DataFrame used for plotting
        optional output, only returns if return_summary=True

    axes : np.array of matplotlib Axes objects
    """
    if isinstance(barcodes,dict):
        arr = []
        for well, df_well in df_cells.groupby('well'):
            df_well.loc[:,['mapped_0','mapped_1']] = (
                df_well[['cell_barcode_0','cell_barcode_1']]
                .isin(barcodes[well])
                .values)
            arr.append(df_well)
        df_cells = pd.concat(arr)
    else:
        df_cells.loc[:,['mapped_0','mapped_1']] = (
            df_cells[['cell_barcode_0','cell_barcode_1']]
            .isin(barcodes)
            .values)

    df = (df_sbs_info[['well','tile','cell']]
           .merge(df_cells[['well','tile','cell','mapped_0','mapped_1']],
                  how='left',
                  on=['well','tile','cell']
                 )
          )

    if mapping_to == 'one':
        metric = 'fraction of cells mapping to 1 barcode'
        df = df.assign(mapped = lambda x: x[['mapped_0','mapped_1']].sum(axis=1)==1)
    elif mapping_to == 'any':
        metric = 'fraction of cells mapping to >=1 barcode'
        df = df.assign(mapped = lambda x: x[['mapped_0','mapped_1']].sum(axis=1)>0)
    else:
        raise ValueError(f'mapping_to={mapping_to} not implemented')

    df_summary = (df
                  .groupby(['well','tile'])
                  ['mapped']
                  .value_counts(normalize=True)
                  .rename(metric)
                  .to_frame()
                  .reset_index()
                  .query('mapped')
                  .drop(columns='mapped')
                 )

    axes = plot_plate_heatmap(df_summary,shape=shape,plate=plate,**kwargs)

    if return_summary:
        return df_summary,axes
    return axes

def plot_read_mapping_heatmap(df_reads, barcodes, shape='square', plate='6W', return_summary=False, **kwargs):
    """Plot the mapping rate of reads by well and tile in a convenient plate layout.

    Parameters
    ----------
    df_reads: pandas DataFrame
        DataFrame of all reads output from sbs mapping pipeline, e.g., concatenated outputs for all tiles and wells 
        of Snake.call_reads().

    barcodes : list or set of strings
        Expected barcodes from the pool library design.

    shape : str, default 'square'
        Shape of subplot for each well used in plot_plate_heatmap

    plate : {'6W','24W','96W'}
        Plate type for plot_plate_heatmap

    return_summary : boolean, default False
        If true, returns df_summary

    Other Parameters
    ----------------
    **kwargs
        Keyword arguments passed to plot_plate_heatmap()

    Returns
    -------
    df_summary : pandas DataFrame
        DataFrame used for plotting
        optional output, only returns if return_summary=True

    axes : np.array of matplotlib Axes objects
    """
    if isinstance(barcodes,dict):
        arr = []
        for well, df_well in df_reads.groupby('well'):
            df_well.loc[:,'mapped'] = (
                df_well[['barcode']]
                .isin(barcodes[well])
                .values)
            arr.append(df_well)
        df_reads = pd.concat(arr)
    else:
        df_reads.loc[:,'mapped'] = df_reads['barcode'].isin(barcodes)

    df_summary  = (df_reads
                   .groupby(['well','tile'])
                   ['mapped']
                   .value_counts(normalize=True)
                   .rename('fraction of reads mapping')
                   .to_frame()
                   .reset_index()
                   .query('mapped')
                   .drop(columns='mapped')
                  )

    axes = plot_plate_heatmap(df_summary, shape=shape, plate=plate, **kwargs)

    if return_summary:
        return df_summary,axes
    return axes

def plot_sbs_ph_matching_heatmap(df_merge, df_info, target='sbs', shape='square', plate='6W',
    return_summary=False, **kwargs):
    """Plot the rate of matching segmented cells between phenotype and SBS datasets by well and tile 
    in a convenient plate layout.

    Parameters
    ----------
    df_merge: pandas DataFrame
        DataFrame of all matched cells, e.g., concatenated outputs for all tiles and wells 
        of Snake.merge_triangle_hash(). Expects 'tile' and 'cell_0' columns to correspond to phenotype data and
        'site', 'cell_1' columns to correspond to sbs data.

    df_info : pandas DataFrame
        DataFrame of all cells segmented from either phenotype or sbs images, e.g., concatenated outputs for all tiles and wells of 
        Snake.extract_phenotype_minimal(data_phenotype=nulcei,nuclei=nuclei) often used as sbs_cell_info rule in 
        Snakemake.

    target : {'sbs','phenotype'}
        Which dataset to use as the target, e.g., if target='sbs' plots fraction of cells in each sbs tile that match to 
        a phenotype cell. Should match the information stored in df_info; if df_info is a table of all segmented cells from 
        sbs tiles then target should be set as 'sbs'.

    shape : str, default 'square'
        Shape of subplot for each well used in plot_plate_heatmap. Default infers shape based on value of target.

    plate : {'6W','24W','96W'}
        Plate type for plot_plate_heatmap

    return_summary : boolean, default False
        If true, returns df_summary

    Other Parameters
    ----------------
    **kwargs
        Keyword arguments passed to plot_plate_heatmap()

    Returns
    -------
    df_summary : pandas DataFrame
        DataFrame used for plotting
        optional output, only returns if return_summary=True

    axes : np.array of matplotlib Axes objects
    """
    if target == 'sbs':
        merge_cols = ['site','cell_1']
        source = 'phenotype'
        if not shape:
            shape = '6W_sbs'
    elif target == 'phenotype':
        merge_cols = ['tile','cell_0']
        source = 'sbs'
        if not shape:
            shape = '6W_ph'
    else:
        raise ValueError('target = {} not implemented'.format(target))

    df_summary = (df_info
                   .rename(columns={'tile':merge_cols[0],'cell':merge_cols[1]})
                   [['well']+merge_cols]
                   .merge(df_merge[['well']+merge_cols+['distance']],
                        how='left',on=['well']+merge_cols)
                   .assign(matched=lambda x: x['distance'].notna())
                   .groupby(['well']+merge_cols[:1])
                   ['matched']
                   .value_counts(normalize=True)
                   .rename('fraction of {} cells matched to {} cells'.format(target,source))
                   .to_frame()
                   .reset_index()
                   .query('matched==True')
                   .drop(columns='matched')
                   .rename(columns={merge_cols[0]:'tile'})
                  )
    axes = plot_plate_heatmap(df_summary, shape=shape, plate=plate, **kwargs)

    if return_summary:
        return df_summary,axes
    return axes

def define_grid(df,shape,snake_sites=True,start=0):
    # define grid for plotting
    if isinstance(shape,pd.DataFrame):
        try:
            shape = shape.sort_values('tile')
            grid_mins = shape[['x_position','y_position']].min().values
            grid_deltas = shape[['x_position','y_position']].diff().dropna().abs().apply(lambda x: x[x>0].median()).fillna(1).values

            shape[['x_grid_index','y_grid_index']] = ((shape[['x_position','y_position']]-grid_mins)/grid_deltas).round().astype(int)
            
            r,c = shape[['y_grid_index','x_grid_index']].nunique()
            grid = np.empty((r,c))
            grid[:] = np.NaN
            grid[shape['y_grid_index'],shape['x_grid_index']] = shape['tile'].tolist()
            return grid
        except KeyError:
            shape = 'square'

    tiles = max(df['tile'].nunique(),int(df['tile'].max()+1-start))
    if shape == 'square':
        r = c = int(np.ceil(np.sqrt(tiles)))
        grid = np.empty(r*c)
        grid[:] = np.NaN
        grid[:tiles]=range(start,tiles+start)
        grid = grid.reshape(r,c)
    else:
        if shape == '6W_ph':
            rows = [7,13,17,21,25,27,29,31,33,33,35,35,37,37,39,39,39,41,41,41,41,
                    41,41,41,39,39,39,37,37,35,35,33,33,31,29,27,25,21,17,13,7]
        elif shape == '6W_sbs':
            rows = [5,9,13,15,17,17,19,19,21,21,21,21,21,19,19,17,17,15,13,9,5]
        elif isinstance(shape,list):
            rows = shape
        else:
            raise ValueError('{} shape not implemented, can pass custom shape as a' 
                'list specifying number of sites per row'.format(shape))
        
        r,c = len(rows),max(rows)
        grid = np.empty((r,c))
        grid[:] = np.NaN

        next_site = 0
        for row,row_sites in enumerate(rows):
            start = int((c-row_sites)/2)
            grid[row,start:start+row_sites] = range(next_site,next_site+row_sites)
            next_site += row_sites

    if snake_sites:
        grid[1::2] = grid[1::2, ::-1]

    return grid

def plot_plate_heatmap(df, metric=None, shape='square', plate='6W', snake_sites=True, start=0, subplot_kwargs=dict(), cbar_space=0.1, **kwargs): 
    """Plot the rate of matching segmented cells between phenotype and SBS datasets by well and tile 
    in a convenient plate layout.

    Parameters
    ----------
    df: pandas DataFrame
        Summary DataFrame of values to plot, expects one row for each (well, tile) combination.

    metric : str, default None
        Column of `df` to use for plotting the heatmap. If None, attempts to infer based on column names.

    shape : {'square','6W_ph','6W_sbs',list,pd.DataFrame}, default 'square'
        Shape of subplot for each well. 
            'square' infers dimensions of the smallest square that fits the number of sites.
            '6W_ph' and '6W_sbs' use a common  6 well tile map from a Nikon Ti2/Elements set-up with 20X and 10X objectives,
                respectively. 
            Alternatively, a list can be passed containing the number of sites in each row of a tile layout. This is mapped
                into a centered shape within a rectangle. Unused corners of this rectangle are plotted as NaN. The summation
                of this list should equal the total number of sites.
            Finally, a pandas DataFrame can be passed including columns `well`, `tile`, `x_position`, `y_position` that specifies
                the imaging grid of the acquisition.

    plate : {'6W','24W','96W'}
        Plate type for plot_plate_heatmap

    snake_sites : boolean, default True
        If true, plots tiles in a snake order similar to the order of sites acquired by many high throughput 
        microscope systems.

    start : int, default 0
        Starting index of tile numbers, commonly 0 or 1.

    Other Parameters
    ----------------
    subplot_kwargs : dict
        Keyword arguments passed to matplotlib.pyplot.subplots()

    **kwargs
        Keyword arguments passed to matplotlib.pyplot.imshow()

    Returns
    -------
    axes : np.array of matplotlib Axes objects
    """
    import string            
    
    # infer metric to plot if necessary
    if not metric:
        metric = [col for col in df.columns if col not in ['plate','well','tile']]
        if len(metric)!=1:
            raise ValueError('Cannot infer metric to plot, can pass metric column name explicitly to metric kwarg')
        metric = metric[0]
    
    # define subplots layout
    if df['well'].nunique()==1:
        wells = df['well'].unique()
        fig,axes = plt.subplots(1,1,
            figsize=subplot_kwargs.pop('figsize',(10,10)),
            **subplot_kwargs
            )
        axes = np.array([axes])
    elif plate=='6W':
        wells = [f'{r}{c}' for r in string.ascii_uppercase[:2] for c in range(1,4)]
        fig,axes = plt.subplots(2,3,
            figsize=subplot_kwargs.pop('figsize',(15,10)),
            gridspec_kw=subplot_kwargs.pop('gridspec_kw',{'hspace':0.1}),
            **subplot_kwargs)
    elif plate=='24W':
        wells = [f'{r}{c}' for r in string.ascii_uppercase[:4] for c in range(1,7)]
        fig,axes = plt.subplots(4,6,
            figsize=subplot_kwargs.pop('figsize',(15,10)),
            **subplot_kwargs)
    elif plate=='96W':
        wells = [f'{r}{c}' for r in string.ascii_uppercase[:8] for c in range(1,13)]
        fig,axes = plt.subplots(8,12,
            figsize=subplot_kwargs.pop('figsize',(15,10)),
            **subplot_kwargs)
    else:
        wells = natsorted(df['well'].unique())
        try:
            nr,nc = plate
        except:
            nr = nc = int(np.ceil(np.sqrt(len(wells))))
            if (nr - 1) * nc >= len(wells):
                nr -= 1
        if nr*nc < len(wells):
            raise ValueError(f'subplot shape with plate = {plate} incompatible with {len(wells)} wells.')
        fig,axes = plt.subplots(
            subplot_kwargs.pop('nrows',nr),
            subplot_kwargs.pop('ncols',nc),
            figsize=subplot_kwargs.pop('figsize',(15,10)),
            **subplot_kwargs)
    
    # define colorbar min and max    
    cmin,cmax = (kwargs.pop('vmin',df[metric].min()),kwargs.pop('vmax',df[metric].max()))

    # plot wells
    for ax,well in zip(axes.reshape(-1),wells):
        df_well = df.query('well==@well')
        if df_well.pipe(len)>0:
            if isinstance(shape,pd.DataFrame):
                try:
                    shape_ = shape.query('well==@well')
                except:
                    shape_ = 'square'
            else:
                shape_ = shape
            grid = define_grid(df_well,shape_,snake_sites=snake_sites, start=start)
            values = np.empty_like(grid)
            values[:] = np.NaN
            for _,s_tile in df_well.iterrows():
                values[grid==s_tile['tile']] = s_tile[metric]
            plot = ax.imshow(values,
                vmin=cmin,
                vmax=cmax,
                cmap = kwargs.pop('cmap','inferno'),
                **kwargs)
        ax.set_title('Well {}'.format(well),fontsize=24)
        ax.axis('off')
    
    fig.subplots_adjust(right=(1-cbar_space))
    cbar_ax = fig.add_axes([0.95, 0.15, 0.025, 0.7])
    try:
        cbar = fig.colorbar(plot,cax=cbar_ax)
    except:
        # plot variable empty, no data plotted
        raise ValueError('No data to plot')
    cbar.set_label(metric,fontsize=18)
    cbar_ax.yaxis.set_ticks_position('left')
    
    return axes, cbar

def summarize_unmapped_reads(df_reads,barcodes,by_well=False):
    from collections import Counter
    from difflib import ndiff
    from re import findall
    from scipy.spatial.distance import hamming

    from ops.pool_design import distance_prefix

    if by_well:
        arr = []
        for well,df_well in df_reads.groupby('well'):
            cycles = len(df_well['barcode'].iloc[0])
            df_well.loc[:,'mapped'] = df_well['barcode'].isin([b[:cycles] for b in barcodes])
            arr.append(df_well)
        df_reads = pd.concat(arr)
    else:
        cycles = len(df_reads['barcode'].iloc[0])
        df_reads.loc[:,'mapped'] = df_reads['barcode'].isin([b[:cycles] for b in barcodes])
    
    df_summary = df_reads.query('~mapped')['barcode'].value_counts().rename('count').rename_axis('barcode').to_frame()

    ndiff_filter = lambda x: ('-' in x)|('+' in x)
    ndiff_pat = "\'- [GTAC]\', \'\+ [GTAC]\'"

    results = []
    for barcode in df_summary.index:
        cycles = len(barcode)
        p_distances = np.array([distance_prefix(barcode+'N',true[:cycles+1]) for true in barcodes]) # needs but ignores extra base
        p_closest_barcode = barcodes[p_distances.argmin()][:cycles]
        p_min_distance = p_distances.min()

        h_distances = np.array([hamming(list(barcode),list(true[:cycles])) for true in barcodes])
        h_closest_barcode = barcodes[h_distances.argmin()][:cycles]
        h_min_distance = int(h_distances.min()*cycles)

        p_diff = list(ndiff(p_closest_barcode,barcode))
        h_diff = np.array(list(h_closest_barcode))==np.array(list(barcode))

        result = {'barcode':barcode,'levenshtein_min_distance':p_min_distance,'levenshtein_closest_barcode':p_closest_barcode,
                                    'hamming_min_distance':h_min_distance,'hamming_closest_barcode':h_closest_barcode}
        for ix in (h_diff==0).nonzero()[0]:
            result[f'{h_closest_barcode[ix]}>{barcode[ix]}'] = 1 + result.get(f'{h_closest_barcode[ix]}>{barcode[ix]}',0)
            result[f'cycle_{ix+1}_mismatch'] = True
        result.update(Counter(filter(ndiff_filter,p_diff)))
        results += [result]

    df_summary = pd.concat([df_summary,pd.DataFrame(results).set_index('barcode')],axis=1)

    df_summary.columns = [c.replace('- ','missing_') if ',' not in c else c for c in df_summary.columns]
    df_summary.columns = [c.replace('+ ','miscalled_') if ',' not in c else c for c in df_summary.columns]

    return df_summary[list(df_summary.columns[:5])+sorted(df_summary.columns[5:])].fillna({c:False for c in df_summary.columns if 'cycle' in c}).fillna(0)

def plot_miscalled_matrix(df_unmapped_summary,figsize=(4.5,5)):
    from itertools import product
    from matplotlib.colors import to_rgb

    all_indices = list(product(*(list('ACGT'),)*2))
    columns = ['>'.join(bases) for bases in all_indices if bases[0]!=bases[1]]
    used_indices = np.array([bases[0]!=bases[1] for bases in all_indices]).nonzero()[0]
    
    matrix = np.zeros((4,4))
    matrix[np.unravel_index(used_indices,(4,4))] = (df_unmapped_summary[columns].values.T*df_unmapped_summary['count'].values).sum(axis=1)
    order = [2, 3, 0, 1]
    matrix = pd.DataFrame(matrix,columns=list('ACGT'),index=list('ACGT')).iloc[order,order].values
    total_expected = matrix.sum(axis=1)[:,None]
    total_miscalled = matrix.sum(axis=0)
    matrix = matrix/total_expected
    matrix[np.eye(4,dtype=bool)] = np.nan

    fig, _ = plt.subplots(figsize=figsize)
    im = plt.imshow(matrix,vmin=0, vmax=0.5,cmap='inferno')
    ax = im.axes
    cbar = plt.colorbar(ax=ax,use_gridspec=True,shrink=0.8)
    cbar.ax.tick_params(labelsize=12)
    for i,row in enumerate(matrix):
        for j,col in enumerate(row):
            color = 'w' if col <0.4 else 'k'
            if col == col:
                text = ax.text(j, i, "%.3f"%col,
                                ha="center", va="center", color=color)

    ax.set_xticks([0,1,2,3])
    ax.set_xticklabels([f'{f:.2f}' for f in total_miscalled.flatten()/total_miscalled.sum()])
    ax.set_yticks([0,1,2,3])
    ax.set_yticklabels([f'{f:.2f}' for f in total_expected.flatten()/total_expected.sum()],
                        rotation=90,va='center')

    channel_info = [
    ('G', '572 nm', '#0F8040'), 
    ('T', '615 nm', '#ED1E24'), 
    ('A', '680 nm', '#B9519F'), 
    ('C', '732 nm', '#6ECDDD'),
    ]
    label_colors = [to_rgb(row[2]) for row in channel_info]
        
    xlabel_ax = plt.axes([0.125,0.1175,0.62,0.015])
    xlabel_ax.set_xticks([0,1,2,3])
    xlabel_ax.set_xticklabels(['G','T','A','C'])
    xlabel_ax.set_yticks([])
    xlabel_ax.imshow(np.array(label_colors)[None],aspect='auto')
    xlabel_ax.set_xlabel('Miscalled base')

    ylabel_ax = plt.axes([0.025,0.216,0.015,0.558])
    ylabel_ax.set_yticks([0,1,2,3])
    ylabel_ax.set_yticklabels(['G','T','A','C'])
    ylabel_ax.set_xticks([])
    ylabel_ax.imshow(np.array(label_colors)[:,None],aspect='auto')
    ylabel_ax.set_ylabel('Base call in nearest barcode')

    return fig, matrix

