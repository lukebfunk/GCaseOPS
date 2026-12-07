"""Interface to cellpose
"""
from cellpose.models import Cellpose
import fire
import numpy as np
import contextlib
import sys

from ops.annotate import relabel_array
from ops.utils import QuitError
from skimage.measure import regionprops
from skimage.segmentation import clear_border



def segment_cellpose(dapi, cyto, nuclei_diameter, cell_diameter, gpu=False, 
                     net_avg=False, cyto_model='cyto', reconcile='consensus', logscale=True,
                     remove_edges=True):
    """How to disable the logger?
    """
    # import logging
    # logging.getLogger('cellpose').setLevel(logging.WARNING)

    if logscale:
        cyto = image_log_scale(cyto)
    img = np.array([dapi, cyto])

    model_dapi = Cellpose(model_type='nuclei', gpu=gpu, net_avg=net_avg)
    model_cyto = Cellpose(model_type=cyto_model, gpu=gpu, net_avg=net_avg)
    
    nuclei, _, _, _ = model_dapi.eval(img, channels=[1, 0], diameter=nuclei_diameter)
    cells, _, _, _  = model_cyto.eval(img, channels=[2, 1], diameter=cell_diameter)

    if remove_edges:
        nuclei = clear_border(nuclei)
        cells = clear_border(cells)

    print(f'found {nuclei.max()} nuclei before reconciling', file=sys.stderr)
    print(f'found {cells.max()} cells before reconciling', file=sys.stderr)
    if reconcile != "disabled":
        nuclei, cells = reconcile_nuclei_cells(nuclei, cells, how=reconcile)
    print(f'found {cells.max()} nuclei/cells after reconciling', file=sys.stderr)

    return nuclei, cells


def segment_cellpose_rgb(rgb, nucleus_diameter, cyto_diameter, nuclei=True, cells=True, gpu=False, 
                     net_avg=False, cyto_model='cyto', reconcile='consensus', logscale=True,
                     remove_edges=True, return_flows=False, nuclei_eval_kwargs=dict(), cyto_eval_kwargs=dict()):
    if nuclei:
        model_dapi = Cellpose(model_type='nuclei', gpu=gpu, net_avg=net_avg)
        nuclei, nuclei_flows, _, _ = model_dapi.eval(rgb, channels=[3, 0], diameter=nucleus_diameter, **nuclei_eval_kwargs)
        print(f'found {nuclei.max()} nuclei before removing edges', file=sys.stderr)
        if remove_edges:
            nuclei = clear_border(nuclei)
    if cells:
        model_cyto = Cellpose(model_type=cyto_model, gpu=gpu, net_avg=net_avg)
        cells, cells_flows, _, _  = model_cyto.eval(rgb, channels=[2, 3], diameter=cyto_diameter, **cyto_eval_kwargs)
        print(f'found {cells.max()} cells before removing edges', file=sys.stderr)
        if remove_edges:
            cells = clear_border(cells)

    if (reconcile != "disabled") & (nuclei is not False) & (cells is not False):
        print(f'found {nuclei.max()} nuclei before reconciling', file=sys.stderr)
        print(f'found {cells.max()} cells before reconciling', file=sys.stderr)
        nuclei, cells = reconcile_nuclei_cells(nuclei, cells, how=reconcile)
        total = cells.max()
    else:
        if nuclei is not False:
            nuclei = relabel_array(nuclei, {label: i + 1 for i, label in enumerate(np.unique(nuclei[nuclei>0]))}).astype(int)
            total = nuclei.max()
        if cells is not False:
            cells  = relabel_array(cells,  {label: i + 1 for i, label in enumerate(np.unique(cells[cells>0]))}).astype(int)
            total = cells.max()

    print(f'found {total} final nuclei/cells', file=sys.stderr)

    if return_flows:
        return nuclei, nuclei_flows, cells, cells_flows
    else:
        return nuclei, cells

def estimate_diameters(rgb, gpu=False, net_avg=False, cyto_model='cyto'):
    model_dapi = Cellpose(model_type='nuclei', gpu=gpu, net_avg=net_avg)
    model_cyto = Cellpose(model_type=cyto_model, gpu=gpu, net_avg=net_avg)
    
    nuclei_diam, _ = model_dapi.sz.eval(rgb, channels=[3, 0])
    cell_diam, _  = model_cyto.sz.eval(rgb, channels=[2, 3])

    return nuclei_diam, cell_diam

def estimate_diameters_cli(file, gpu=False, net_avg=False, cyto_model='cyto'):
    from skimage.io import imread
    rgb = imread(file)
    n_d, c_d = estimate_diameters(rgb, gpu=gpu, net_avg=net_avg, cyto_model=cyto_model)
    print(f'Nuclei diameter: {n_d:.2f}\nCell diameter: {c_d:.2f}')

def image_log_scale(data, bottom_percentile=10, floor_threshold=50, ignore_zero=True):
    data = data.astype(float)
    if ignore_zero:
        data_perc = data[data > 0]
    else:
        data_perc = data
    bottom = np.percentile(data_perc, bottom_percentile)
    data[data < bottom] = bottom
    scaled = np.log10(data - bottom + 1)
    # cut out the noisy bits
    floor = np.log10(floor_threshold)
    scaled[scaled < floor] = floor
    return scaled - floor


def reconcile_nuclei_cells(nuclei, cells, how='consensus'#, erode_nuclei=5
    ):
    """Only keep nucleus, cell pairs that exclusively overlap each other. 
    Reindex both integer masks from 1.

    Parameters
    ----------

    nuclei : np.ndarray
        nuclei mask

    cells : np.ndarray
        cell mask

    how : str, {'consensus','contained_in_cells'}
        with 'consensus', cells are only kept if both cell and nuclei label matchings 
        are unique. With 'contained_in_cells', multiple nuclei for a single cell are kept 
        but merged. Only uses centroid of nuclei to determine cell membership.
    """
    from skimage.morphology import erosion

    def get_unique_label_map(regions,keep_multiple=False,keep_zeros=False):
        d = {}
        for r in regions:
            masked = r.intensity_image[r.intensity_image > 0]
            labels = np.unique(masked)
            if keep_multiple:
                d[r.label] = labels
            elif len(labels) <= 1:
                if (len(labels)==0) & (keep_zeros):
                    d[r.label] = labels
                elif len(labels)==1:
                    d[r.label] = labels[0]
        return d   

    nuclei_eroded = center_pixels(nuclei)
    # erode, then set any changed pixel to background (separate touching regions)
    # selem = np.ones((erode_nuclei, erode_nuclei))
    # changed = erosion(nuclei, selem)
    # nuclei_eroded = nuclei.copy()
    # nuclei_eroded[nuclei != changed] = 0

    if how=='maximal':
        nucleus_map = get_unique_label_map(regionprops(nuclei_eroded, intensity_image=cells),keep_zeros=True)
        cell_map = get_unique_label_map(regionprops(cells,  intensity_image=nuclei_eroded),keep_multiple=True,keep_zeros=True)
    elif how=='contained_in_cells':
        nucleus_map = get_unique_label_map(regionprops(nuclei_eroded, intensity_image=cells))
        cell_map = get_unique_label_map(regionprops(cells,  intensity_image=nuclei_eroded),keep_multiple=True)
    elif how=='contained_or_alone':
        nucleus_map = get_unique_label_map(regionprops(nuclei_eroded, intensity_image=cells),keep_zeros=True)
        cell_map = get_unique_label_map(regionprops(cells,  intensity_image=nuclei_eroded),keep_multiple=True)
    elif how=='consensus':
        nucleus_map = get_unique_label_map(regionprops(nuclei_eroded, intensity_image=cells))
        cell_map = get_unique_label_map(regionprops(cells,  intensity_image=nuclei_eroded))
    else:
        raise ValueError(f'Method of cell/nucleus segmentation reconciliation, `how`=={how} not recognized.')

    keep = []
    try:
        max_label = max(cell_map)+1
    except:
        max_label = 1
    for nucleus,cell in nucleus_map.items():
        try:
            if how=='contained_in_cells':
                if nucleus in cell_map[cell]:
                    keep += [[nucleus,cell]]
            elif how in ['maximal','contained_or_alone']:
                if isinstance(cell,np.ndarray):
                    if len(cell)==0:
                        cell = max_label
                        max_label+=1
                keep += [[nucleus,cell]]
            elif how=='consensus':
                if cell_map[cell] == nucleus:
                    keep += [[nucleus,cell]]
        except KeyError:
            pass

    if how == 'maximal':
        cell_remap = [] # make sure these no-nulcei cells are the highest labels
        for cell,nucleus in cell_map.items():
            if isinstance(nucleus,np.ndarray):
                if len(nucleus)==0:
                    new = max_label
                    max_label+=1
                    cell_remap += [[cell,new]]
                else:
                    cell_remap += [[cell,cell]]

    if len(keep) == 0:
        return np.zeros_like(nuclei), np.zeros_like(cells)

    keep_nuclei, keep_cells = zip(*keep)

    if how in ['contained_in_cells','contained_or_alone']:
        nuclei = relabel_array(nuclei, {nuclei_label:cell_label for nuclei_label,cell_label in keep})
        cells[~np.isin(cells,keep_cells)] = 0
        if how == 'contained_or_alone':
            cells[(cells==0)&(nuclei!=0)] = nuclei[(cells==0)&(nuclei!=0)]
        labels,cell_indices = np.unique(cells,return_inverse=True)
        _,nuclei_indices = np.unique(nuclei,return_inverse=True)
        cells = np.arange(0,labels.shape[0])[cell_indices.reshape(*cells.shape)]
        nuclei = np.arange(0,labels.shape[0])[nuclei_indices.reshape(*nuclei.shape)]
    elif how=='maximal':
        nuclei = relabel_array(nuclei, {nuclei_label:cell_label for nuclei_label,cell_label in keep})
        cells = relabel_array(cells, {old:new for old,new in cell_remap})
        cells[(cells==0)&(nuclei!=0)] = nuclei[(cells==0)&(nuclei!=0)]
        cell_labels,cell_indices = np.unique(cells,return_inverse=True)
        nuclei_labels,nuclei_indices = np.unique(nuclei,return_inverse=True)
        labels = max(cell_labels.shape[0],nuclei_labels.shape[0])
        cells = np.arange(0,labels)[cell_indices.reshape(*cells.shape)]
        nuclei = np.arange(0,labels)[nuclei_indices.reshape(*nuclei.shape)]
    else:
        nuclei = relabel_array(nuclei, {label: i + 1 for i, label in enumerate(keep_nuclei)})
        cells  = relabel_array(cells,  {label: i + 1 for i, label in enumerate(keep_cells)})
    nuclei, cells = nuclei.astype(int), cells.astype(int)
    return nuclei, cells


def center_pixels(label_image):
    ultimate = np.zeros_like(label_image)
    for r in regionprops(label_image):
        i, j = np.array(r.bbox).reshape(2,2).mean(axis=0).astype(int)
        ultimate[i, j] = r.label
    return ultimate

if __name__ == '__main__':
    commands = {
        'estimate_diameters': estimate_diameters_cli
    }
    try:
        fire.Fire(commands)
    except QuitError:
        sys.exit(1)