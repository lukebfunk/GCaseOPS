import inspect
import itertools
import functools
import os
import warnings

warnings.filterwarnings('ignore', message='numpy.dtype size changed')
warnings.filterwarnings('ignore', message='regionprops and image moments')
warnings.filterwarnings('ignore', message='non-tuple sequence for multi')
warnings.filterwarnings('ignore', message='precision loss when converting')

import numpy as np
import pandas as pd
import re
import skimage.io
import skimage.morphology
import ops.annotate
import ops.features
import ops.process
import ops.io
import ops.in_situ
import ops.utils
from .process import Align

try:
    from ops.intake import oir
except ImportError:
    pass

class Snake():
    """Container class for methods that act directly on data (names start with
    underscore) and methods that act on arguments from snakemake (e.g., filenames
    provided instead of image and table data). The snakemake methods (no underscore)
    are automatically loaded by `Snake.load_methods`.
    """

    # ALIGNMENT AND SEGMENTATION
    @staticmethod
    def _apply_illumination_correction(data,correction):
        assert correction.ndim == data.ndim == 3, 'Correction data must have dimensions CHANNEL, I, J'
        return (data/correction).astype(np.uint16)

    @staticmethod
    def _zproject(data,method='max',axis=0,return_zslices=False):
        in_dim = data.ndim
        if method=='max':
            projected = data.max(axis=axis)
            zslices = {'zslice':'max'}
        elif method=='laplacian_variance':
            while data.ndim<5:
                # force CYCLES, CHANNELS, Z, I, J
                data = data[None]
            # assert data.ndim==4, 'zproject method `laplacian_variance` only implemented for images with 4 dimensions'
            # as suggested here: https://forum.image.sc/t/finding-focused-slices/27741/2
            import cv2
            arr = []
            zslices = dict()
            for c,cycle in enumerate(data):
                cycle_arr = []
                for n,ch in enumerate(np.moveaxis(cycle,-3,0)):
                    vals = [np.var(cv2.Laplacian(d,cv2.CV_64F,ksize=3)) for d in ch]
                    zslice_index = np.argmax(vals)
                    zslices.update({f'ch{n}_zslice':zslice_index,'cycle':c, f'ch{n}_maxlv':vals[zslice_index]})
                    cycle_arr.append(ch[zslice_index])
                arr.append(np.array(cycle_arr))
            projected = np.array(arr)
        else:
            raise ValueError(f'zproject method "{method}" not implemented.')
        
        while (projected.ndim>(in_dim-1)) & (projected.shape[0]==1):
            projected = projected[0]
        
        if return_zslices:
            return projected,zslices
        else:
            return projected
    
    def _laplacian_variance(data, wildcards):
        assert data.ndim==4, 'zproject method `laplacian_variance` only implemented for images with 4 dimensions'
        import cv2
        arr = []
        zslices = dict()
        for n,ch in enumerate(np.moveaxis(data,-3,0)):
            vals = {f'zslice_{s}':np.var(cv2.Laplacian(d,cv2.CV_64F,ksize=3)) for s,d in enumerate(ch)}
            vals.update({'channel':n})
            arr.append(vals)

        df_laplacian_variance = pd.DataFrame(arr)
        for k,v in sorted(wildcards.items()):
                df_laplacian_variance[k] = v
        return df_laplacian_variance

    @staticmethod
    def _align_SBS(
        data,
        correction=False,
        method='DAPI',
        upsample_factor=2,
        window=2,
        cutoff=1,
        normalization_percentile=70,
        align_within_cycles=True,
        align_channels=slice(1, None),
        keep_trailing=False,
        zproject=False,
        zproject_method="max",
        remove_channels=None,
        return_offsets=False,
        wildcards=None
    ):
        """Rigid alignment of sequencing cycles and channels. 

        Parameters
        ----------

        data : numpy array
            Image data, expected dimensions of (CYCLE, CHANNEL, I, J).

        correction: numpy array or False, default False
            If a numpy array, divides the raw data by this illumination correction image prior to aligning. The 
            correction is applied after resolving `keep_trailing` and inconsistent numbers of channels per cycle,
            dimensions may not automatically match in these cases.

        method : {'DAPI','SBS_mean'}, default 'DAPI'
            Method for aligning 'data' across cycles. 'DAPI' uses cross-correlation between subsequent cycles
            of DAPI images, assumes sequencing channels are aligned to DAPI images. 'SBS_mean' uses the
            mean background signal from the SBS channels to determine image offsets between cycles of imaging,
            again using cross-correlation.

        upsample_factor : int, default 2
            Subpixel alignment is done if `upsample_factor` is greater than one (can be slow).
            Parameter passed to skimage.feature.register_translation.

        window : int, default 2
            A centered subset of data is used if `window` is greater than one. The size of the removed border is
            int((x/2.) * (1 - 1/float(window))).

        cutoff : float, default 1
            Threshold for removing extreme values from SBS channels when using method='SBS_mean'. Channels are normalized
            to the 70th percentile, and normalized values greater than `cutoff` are replaced by `cutoff`.

        align_within_cycles : bool or tuple of 2-tuples, default True
            If True, aligns channels defined by `align_channels` within cycles prior to across-cycle alignment. Aligning 
            within cycles is particularly useful for cases where images for all stage positions are acquired for one SBS 
            channel at a time, i.e., acquisition order of channels(positions). If a tuple of 2-tuples are provided, these
            are used as pre-computed channel offsets (e.g., calculated using a bead slide).

        align_channels : slice object, list of indices, or None, default slice(1,None)
            Defines channels to align to each other within cycles when `align_within_cycles`==True, and channels to use 
            for across-cycle alignment when `method`=='SBS_mean'.

        keep_trailing : boolean, default True
            If True, keeps only the minimum number of trailing channels across cycles. E.g., if one cycle contains 6 channels,
            but all others have 5, only uses trailing 5 channels for alignment.
        
        zproject : boolean, default False
            If True, max-projects the input data along the z-dimension, one cycle at a time (cycles can have different 
            numbers of slices).

        zproject_method : str, default "max"
            Defines the method of z-projection.

        remove_channels : list of int, default None
            If not None, removes the channels as defined by the indices in the list. Occurs after `keep_trailing` is applied.
        
        return_offset : bool, default True
            If `True`, return a pandas DataFrame containing the compute offsets applied to `data_2` to align
            with `data_1`.

        wildcards : dict, default None
            If `return_offset` is `True`, wildcards dictionary is required. In the snakemake pipeline, this
            contains metadata (e.g., well, tile identities).

        Returns
        -------

        aligned : numpy array
            Aligned image data, same dimensions as `data` unless `data` contained different numbers of channels between cycles
            and keep_trailing=True.
        """
        channels = [x.shape[-3] for x in data]

        if keep_trailing:
            data = [x[...,-min(channels):,:,:] for x in data]
            consistent_channels = [True,]*len(data)
        elif not all(consistent_channels := [ch==channels[0] for ch in channels]):
            # different number of channels per round,
            # likely no DAPI in later rounds
            data = [np.concatenate([data[0][...,:1,:,:],x],axis=-3) 
                    if x.shape[-3]!=channels[0] else x for x in data]

        data = np.array(data) # Snakemake passes a list of np.ndarray objects
        
        if zproject:
            data = Snake._zproject(data,method=zproject_method,axis=1)

        if remove_channels is not None:
            data = data[:,[c for c in range(data.shape[1]) if c not in remove_channels]]

        assert data.ndim==4, 'Input data must have dimensions CYCLE, CHANNEL, I, J'

        if isinstance(correction,np.ndarray):
            assert correction.ndim == 3, 'Correction data must have dimensions CHANNEL, I, J'
            data = (data/correction[None]).astype(np.uint16)

        # align SBS channels for each cycle
        aligned = data.copy()

        if isinstance(align_within_cycles,(tuple,list)):
            assert len(align_within_cycles) == data.shape[1], "Length of offsets provided as "+ \
                "`align_within_cycles` must be equal to the number of channels."
            aligned = np.array(
                [Align.apply_offsets(x,align_within_cycles) for x in aligned])
        elif align_within_cycles:
            align_it = lambda x: Align.align_within_cycle(
                x, window=window, upsample_factor=upsample_factor)
            aligned[:, align_channels] = np.array(
                [align_it(x) for x in aligned[:, align_channels]])
            
        if aligned.shape[0]==1: # single cycle, no cross-cycle alignment required
            if return_offsets:
                df_offset = pd.DataFrame(np.array([[0,0]]),columns=['i','j'])
                df_offset['cycle'] = df_offset.index + 1
                for k,v in sorted(wildcards.items()):
                    df_offset[k] = v
                return aligned, df_offset
            else:
                return aligned

        if method == 'DAPI':
            # align cycles using the DAPI channel
            aligned,offsets = Align.align_between_cycles(aligned, channel_index=0, 
                                window=window, upsample_factor=upsample_factor,return_offsets=True)
        elif method == 'SBS_mean':
            if align_channels is None:
                raise ValueError('`align_channels` must be a slice object or list of indices '
                    'when `method`=="SBS_mean", not None.')
            # calculate cycle offsets using the average of SBS channels
            target = Align.apply_window(aligned[:, align_channels], window=window).max(axis=1)
            normed = Align.normalize_by_percentile(target,q_norm=normalization_percentile)
            normed[normed > cutoff] = cutoff
            offsets = Align.calculate_offsets(normed, upsample_factor=upsample_factor)
            # apply cycle offsets to each channel
            for channel in range(aligned.shape[1]):
                if channel == 0:
                    # don't apply offsets to DAPI copied from first cycle
                    aligned[consistent_channels, channel] = Align.apply_offsets(
                        aligned[consistent_channels, channel], offsets[consistent_channels])
                else:
                    aligned[:, channel] = Align.apply_offsets(aligned[:, channel], offsets)
        
        if return_offsets:
            assert wildcards is not None, 'Must supply wildcards to return offsets table'
            df_offset = pd.DataFrame(offsets,columns=['i','j'])
            df_offset['cycle'] = df_offset.index + 1
            for k,v in sorted(wildcards.items()):
                df_offset[k] = v
            return aligned, df_offset
        else:
            return aligned

    @staticmethod
    def _align_by_DAPI(data_1, data_2, zproject=False, zproject_method="max", correction=False,
                       channel_index_1=0, channel_index_2=0, upsample_factor=2, autoscale=True,
                       return_offset=False, wildcards=None):
        """Align the second image to the first, using the channel at position 
        `channel_index`. The first channel is usually DAPI.

        Parameters
        ----------

        data_1 : numpy array
            Image data to align to, expected dimensions of (CHANNEL, I, J).

        data_2 : numpy array
            Image data to align, expected dimensions of ([Z], CHANNEL, I, J).

        zproject: bool, default False
            Perform maximum intensity projection along the Z axis for data_2.
        
        zproject_method : str, default "max"
            Defines the method of z-projection.

        correction : numpy array or False, default False
            If a numpy array, divides the raw data_2 by this illumination correction image prior to aligning.

        channel_index_1 : int, default 0
            DAPI channel index for `data_1`

        channel_index_2 : int, default 0
            DAPI channel index for `data_2`

        upsample_factor : int, default 2
            Subpixel alignment is done if `upsample_factor` is greater than one (can be slow).
            Parameter passed to skimage.feature.register_translation.

        autoscale : bool, default True
            Automatically scale `data_2` prior to alignment. Offsets are applied to 
            the unscaled image so no resolution is lost.

        return_offset : bool, default True
            If `True`, return a pandas DataFrame containing the compute offsets applied to `data_2` to align
            with `data_1`.

        wildcards : dict, default None
            If `return_offset` is `True`, wildcards dictionary is required. In the snakemake pipeline, this
            contains metadata (e.g., well, tile identities).

        Returns
        -------

        aligned : numpy array
            `data_2` with calculated offsets applied to all channels.
        """
        if zproject:
            data_2 = Snake._zproject(data_2,method=zproject_method,axis=0)

        if isinstance(correction,np.ndarray):
            assert correction.ndim == data_2.ndim == 3, 'Correction data must have dimensions CHANNEL, I, J'
            data_2 = (data_2/correction).astype(np.uint16)

        images = [data_1[channel_index_1], data_2[channel_index_2]]
        if autoscale:
            images[1] = ops.utils.match_size(images[1], images[0].shape)

        _, offset = ops.process.Align.calculate_offsets(images, upsample_factor=upsample_factor)
        if autoscale:
            offset *= data_2.shape[-1] / data_1.shape[-1]

        offsets = [offset] * len(data_2)
        aligned = ops.process.Align.apply_offsets(data_2, offsets)
        if return_offset:
            assert wildcards is not None, 'Must supply wildcards to return offsets table'
            df_offset = pd.DataFrame(offset[None],columns=['i','j'])
            for k,v in sorted(wildcards.items()):
                df_offset[k] = v
            return aligned, df_offset
        else:
            return aligned
    
    @staticmethod
    def _align_phenotype_channels(data,target,source,riders=[],mode='cross-correlation',offsets=[(0,0)],upsample_factor=2, window=2, remove=False):
        data_ = data.copy()
        assert data_.ndim == 3, 'Phenotype data must have dimensions CHANNEL, I, J'

        if mode=='cross-correlation':
            windowed = Align.apply_window(data_[[target,source]],window)
            offsets = Align.calculate_offsets(windowed,upsample_factor=upsample_factor)

            if not isinstance(riders,list):
                riders = [riders]
            full_offsets = np.zeros((data_.shape[0],2))
            full_offsets[[source]+riders] = offsets[1]
            aligned = Align.apply_offsets(data_, full_offsets)

            if remove == 'target':
                channel_order = list(range(data.shape[-3]))
                channel_order.remove(source)
                channel_order.insert(target+1,source)
                aligned = aligned[...,channel_order,:,:]
                aligned = remove_channels(aligned, target)
            elif remove == 'source':
                aligned = remove_channels(aligned, source)
        elif mode=='pre-computed':
            assert len(offsets)==data_.shape[0], 'Length of pre-computed offsets must be equal to the number of channels.'
            aligned = Align.apply_offsets(data_,offsets)

        return aligned
    
    @staticmethod
    def _get_alignment_offsets(data, target, source, wildcards, upsample_factor=2, window=2):
        data_ = data.copy()
        assert data_.ndim == 3, 'Phenotype data must have dimensions CHANNEL, I, J'

        windowed = Align.apply_window(data_[[target,source]],window)
        offsets = Align.calculate_offsets(windowed,upsample_factor=upsample_factor)
        df_offsets = pd.DataFrame(offsets[1:],columns=['i','j'])

        for k,v in sorted(wildcards.items()):
            df_offsets[k] = v
        return df_offsets
        
    @staticmethod
    def _segment_nuclei(data, threshold, area_min, area_max, smooth=1.35, radius=15):
        """Find nuclei from DAPI. Uses local mean filtering to find cell foreground from aligned
        but unfiltered data, then filters identified regions by mean intensity threshold and area ranges.

        Parameters
        ----------

        data : numpy array
            Image data, expected dimensions of (CHANNEL, I, J) with the DAPI channel in channel index 0.
            Can also be a single-channel DAPI image of dimensions (I,J).

        threshold : float
            Foreground regions with mean DAPI intensity greater than `threshold` are labeled
            as nuclei.

        area_min, area_max : floats
            After individual nuclei are segmented from foreground using watershed algorithm, nuclei with
            `area_min` < area < `area_max` are retained.

        smooth : float, default 1.35
            Size of gaussian kernel used to smooth the distance map to foreground prior to watershedding.

        radius : float, default 15
            Radius of disk used in local mean thresholding to identify foreground.

        Returns
        -------

        nuclei : numpy array, dtype uint16
            Labeled segmentation mask of nuclei, dimensions are same as trailing two dimensions of `data`.
        """
        if isinstance(data, list):
            dapi = data[0]
        elif data.ndim == 3:
            dapi = data[0]
        else:
            dapi = data

        if threshold == "otsu":
            from mahotas.thresholding import otsu
            threshold = otsu(dapi)

        kwargs = dict(threshold=lambda x: threshold, 
            area_min=area_min, area_max=area_max,
            smooth=smooth, radius=radius)

        # skimage precision warning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nuclei = ops.process.find_nuclei(dapi, **kwargs)
        return nuclei.astype(np.uint16)

    @staticmethod
    def _segment_nuclei_stack(dapi, threshold, area_min, area_max, smooth=1.35, radius=15):
        """Find nuclei from a nuclear stain (e.g., DAPI). Expects data to have shape (I, J) 
        (segments one image) or (N, I, J) (segments a series of DAPI images).
        """
        kwargs = dict(threshold=lambda x: threshold, 
            area_min=area_min, area_max=area_max,
            smooth=smooth, radius=radius)

        find_nuclei = ops.utils.applyIJ(ops.process.find_nuclei)
        # skimage precision warning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nuclei = find_nuclei(dapi, **kwargs)
        return nuclei.astype(np.uint16)

    @staticmethod
    def _segment_cells(data, nuclei, threshold, remove_edges=True):
        """Segment cells from aligned data. Matches cell labels to nuclei labels.
        Note that labels can be skipped, for example if cells are touching the 
        image boundary.

        Parameters
        ----------

        data : numpy array
            Image data to use for cell boundary segmentation, expected dimensions of (CYCLE, CHANNEL, I, J),
            (CHANNEL, I, J), or (I,J). Takes minimum intensity over cycles, followed by mean intensity over
            channels if both are present. If channels are present, but not cycles, takes median over channels.

        nuclei : numpy array, dtype uint16
            Labeled segmentation mask of nuclei, dimensions are same as trailing two dimensions of `data`. Uses
            nuclei as seeds for watershedding and matches cell labels to nuclei labels.

        threshold : float
            Threshold used on `data` after reduction to 2 dimensions to identify cell boundaries.

        Returns
        -------

        cells : numpy array, dtype uint16
            Labeled segmentation mask of cell boundaries, dimensions are same as trailing dimensions of `data`.
            Labels match `nuclei` labels.
        """
        from scipy.ndimage import binary_fill_holes

        if data.ndim == 4:
            # no DAPI, min over cycles, mean over channels
            mask = data[:, 1:].min(axis=0).mean(axis=0)
        elif data.ndim == 3:
            mask = np.median(data[1:], axis=0)
        elif data.ndim == 2:
            mask = data
        else:
            raise ValueError
        
        if threshold == "otsu":
            from mahotas.thresholding import otsu
            threshold = otsu(mask)

        mask = mask > threshold
        mask = binary_fill_holes(mask)
        try:
            # skimage precision warning
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cells = ops.process.find_cells(nuclei, mask, remove_boundary_cells=remove_edges)
        except ValueError:
            print('segment_cells error -- no cells')
            cells = nuclei

        return cells

    @staticmethod
    def _segment_cell_2019(data, dapi_index, cyto_index, nuclei_threshold, nuclei_area_min, nuclei_area_max,
                           cell_threshold, segment_cells=True, nuclei_radius=15, nucleus_watershed_smooth=1.35,
                           logscale=False, floor_threshold=50, bottom_percentile=10, blur=None, remove_edges=True):
        """Combine morphological segmentation of nuclei and cells to have the same 
        interface as _segment_cellpose.
        """
        if nuclei_radius=="None":
            nuclei_radius=None
        if logscale:
            prep = Snake._prepare_cellpose(data, dapi_index, cyto_index, logscale=logscale,
                    floor_threshold=floor_threshold, bottom_percentile=bottom_percentile, blur=blur)
            dapi,cyto = prep[...,-1],prep[...,1]
        else:
            dapi = data[0]
            cyto = data
        nuclei = Snake._segment_nuclei(dapi, nuclei_threshold, nuclei_area_min, nuclei_area_max, radius=nuclei_radius, smooth=nucleus_watershed_smooth)
        if segment_cells:
            cells = Snake._segment_cells(cyto, nuclei, cell_threshold, remove_edges=remove_edges)
        else:
            cells = nuclei.copy()
        return nuclei, cells

    @staticmethod
    def _segment_cellpose(data, dapi_index, cyto_index, nucleus_diameter, cyto_diameter, nuclei=True, cells=True,
                          logscale=True, floor_threshold=50, bottom_percentile=10, dapi_percentile=99.5, blur=None,
                          reconcile='consensus', remove_edges=True, nuclei_eval_kwargs=dict(), cyto_eval_kwargs=dict()):
        from ops.cellpose import segment_cellpose_rgb
        if nucleus_diameter=="None":
            nucleus_diameter=None
        if cyto_diameter=="None":
            cyto_diameter=None

        rgb = Snake._prepare_cellpose(data, dapi_index, cyto_index, logscale=logscale,
                floor_threshold=floor_threshold, bottom_percentile=bottom_percentile, dapi_percentile=dapi_percentile, blur=blur)
        nuclei, cells = segment_cellpose_rgb(rgb, nucleus_diameter, cyto_diameter, nuclei, cells, remove_edges=remove_edges,
                                             reconcile=reconcile, nuclei_eval_kwargs=nuclei_eval_kwargs,
                                             cyto_eval_kwargs=cyto_eval_kwargs)
        
        if nuclei is False:
            nuclei = cells
        if cells is False:
            cells = nuclei

        return nuclei, cells
    
    def _segment_hybrid(data, dapi_index, cyto_index, nucleus_diameter, nuclei_min_area, nuclei_max_area, logscale=True, floor_threshold=50, bottom_percentile=10,
                        blur=None, remove_edges=True, nuclei_eval_kwargs=dict(), cell_threshold=100
                        ):
        from ops.cellpose import segment_cellpose_rgb
        from scipy.ndimage import binary_fill_holes
        
        if nucleus_diameter=="None":
            nucleus_diameter=None

        # prepare input image
        rgb = Snake._prepare_cellpose(data, dapi_index, cyto_index, logscale=logscale,
                floor_threshold=floor_threshold, bottom_percentile=bottom_percentile, blur=blur)
        
        # segment nulcei with cellpose
        nuclei, _ = segment_cellpose_rgb(rgb, nucleus_diameter=nucleus_diameter, cyto_diameter=None, nuclei=True, cells=False,
                                             remove_edges=remove_edges, nuclei_eval_kwargs=nuclei_eval_kwargs)
        nuclei = ops.process.filter_by_region(nuclei, lambda r: nuclei_min_area < r.area < nuclei_max_area, threshold= lambda x: x)

        # segment cells by watershed
        if cell_threshold=='otsu':
            from mahotas.thresholding import otsu
            mask = rgb[:,:,1]>otsu(rgb[:,:,1])
        else:
            mask = rgb[:,:,1]>cell_threshold
        # mask = skimage.morphology.binary_opening(mask,skimage.morphology.disk(10))
        mask = binary_fill_holes(mask)
        try:
            # skimage precision warning
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cells = ops.process.find_cells(nuclei, mask, remove_boundary_cells=remove_edges)
        except ValueError:
            print('segment_cells error -- no cells')
            cells = nuclei

        return nuclei, cells

        
    @staticmethod
    def _prepare_cellpose(data, dapi_index, cyto_index, logscale=True, floor_threshold=50, bottom_percentile=10, blur=None, dapi_percentile=99.5):
        """Export three-channel RGB image for use with cellpose GUI (e.g., to select
        cell diameter). Nuclei are exported to blue (cellpose channel=3), cytoplasm to
        green (cellpose channel=2).

        Unfortunately the cellpose GUI sometimes has issues loading tif files, so this 
        exports to PNG, which has limited dynamic range. Cellpose performs internal 
        scaling based on 10th and 90th percentiles of the input.
        """
        from ops.cellpose import image_log_scale
        from skimage import img_as_ubyte

        if blur == 'None':
            blur = None

        assert (data.ndim==3)|(data.ndim==4), 'Input data must have dimensions CHANNELS, I, J or CYCLES, CHANNELS, I, J'
        if data.ndim==3:
            dapi = data[dapi_index]
        elif data.ndim==4:
            dapi = data[0,dapi_index]
        if isinstance(cyto_index,int):
            if data.ndim==3:
                cyto = data[cyto_index]
            elif data.ndim==4:
                cyto = np.median(data[:,cyto_index],axis=0)
        elif cyto_index=='median':
            if data.ndim==3:
                cyto = np.median(data[1:],axis=0)
            elif data.ndim==4:
                cyto = np.median(data[:,1:],axis=(0,1))
        else:
            raise ValueError(f'Invalid value cyto_index=={cyto_index}, must be int or "median"')
        blank = np.zeros_like(dapi)

        if blur is not None:
            cyto = skimage.filters.gaussian(cyto,sigma=blur,preserve_range=True)

        if logscale:
            cyto = image_log_scale(cyto, floor_threshold=floor_threshold, bottom_percentile=bottom_percentile)
            cyto /= cyto.max() # for ubyte conversion
        else:
            cyto = cyto.astype(float) / cyto.max()

        dapi_upper = np.percentile(dapi, dapi_percentile)
        dapi = dapi / dapi_upper
        dapi[dapi > 1] = 1
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Downcasting uint16 to uint8 without scaling')
            red, green, blue = img_as_ubyte(blank), img_as_ubyte(cyto), img_as_ubyte(dapi)
        return np.array([red, green, blue]).transpose([1, 2, 0])
    
    @staticmethod
    def _estimate_cellpose_diameters(data,wildcards):
        from ops.cellpose import estimate_diameters
        nucleus,cell = estimate_diameters(data)
        df_diameters = pd.DataFrame([{'nucleus':nucleus,'cell':cell}])

        for k,v in sorted(wildcards.items()):
            df_diameters[k] = v
        return df_diameters
    
    # IN SITU

    @staticmethod
    def _transform_log(data, sigma=1, skip_index=None):
        """Apply Laplacian-of-Gaussian filter from scipy.ndimage.

        Parameters
        ----------

        data : numpy array
            Aligned SBS image data, expected dimensions of (CYCLE, CHANNEL, I, J).

        sigma : float, default 1
            size of gaussian kernel used in Laplacian-of-Gaussian filter

        skip_index : None or int, default None
            If an int, skips transforming a channel (e.g., DAPI with `skip_index=0`).

        Returns
        -------

        loged : numpy array
            LoG-ed `data`
        """
        data = np.array(data)
        loged = ops.process.log_ndi(data, sigma=sigma)
        if skip_index is not None:
            loged[..., skip_index, :, :] = data[..., skip_index, :, :]
        return loged

    @staticmethod
    def _compute_std(data, remove_index=None, method='std'):
        """Use standard deviation over cycles, followed by mean across channels
        to estimate sequencing read locations. If only 1 cycle is present, takes
        standard deviation across channels.

        Parameters
        ----------

        data : numpy array
            LoG-ed SBS image data, expected dimensions of (CYCLE, CHANNEL, I, J).

        remove_index : None or int, default None
            Index of `data` to remove from subsequent analysis, generally any non-SBS channels (e.g., DAPI)

        Returns
        -------

        consensus : numpy array
            Standard deviation score for each pixel, dimensions of (I,J).
        """
        if remove_index is not None:
            data = remove_channels(data, remove_index)

        # for 1-cycle experiments
        if len(data.shape)==3:
            data = data[:,None,...]

        # leading_dims = tuple(range(0, data.ndim - 2))
        # consensus = np.std(data, axis=leading_dims)
        if method == "max":
            consensus = np.max(data,axis=0).mean(axis=0)
        else:
            consensus = np.std(data, axis=0).mean(axis=0)

        return consensus
    
    @staticmethod
    def _find_peaks(data, width=5, remove_index=None):
        """Find local maxima and label by difference to next-highest neighboring
        pixel. Conventionally this is used to estimate SBS read locations by inputting
        the standard deviation score as returned by Snake.compute_std().

        Parameters
        ----------

        data : numpy array
            2D image data

        width : int, default 5
            Neighborhood size for finding local maxima.

        remove_index : None or int, default None
            Index of `data` to remove from subsequent analysis, generally any non-SBS channels (e.g., DAPI)

        Returns
        -------

        peaks : numpy array
            Local maxima scores, dimensions same as `data`. At a maximum, the value is max - min in the defined
            neighborhood, elsewhere zero.
        """
        if remove_index is not None:
            data = remove_channels(data, remove_index)

        if data.ndim == 2:
            data = [data]

        peaks = [ops.process.find_peaks(x, n=width) 
                    if x.max() > 0 else x 
                    for x in data]
        peaks = np.array(peaks).squeeze()
        return peaks

    @staticmethod
    def _max_filter(data, width, remove_index=None):
        """Apply a maximum filter in a window of `width`. Conventionally operates on Laplacian-of-Gaussian
        filtered SBS data, dilating sequencing channels to compensate for single-pixel alignment error.

        Parameters
        ----------

        data : numpy array
            Image data, expected dimensions of (..., I, J) with up to 4 total dimenions.

        width : int
            Neighborhood size for max filtering

        remove_index : None or int, default None
            Index of `data` to remove from subsequent analysis, generally any non-SBS channels (e.g., DAPI)

        Returns
        -------

        maxed : numpy array
            Maxed `data` with preserved dimensions.
        """
        import scipy.ndimage.filters

        if data.ndim == 2:
            data = data[None, None]
        if data.ndim == 3:
            data = data[None]

        if remove_index is not None:
            data = remove_channels(data, remove_index)
        
        maxed = scipy.ndimage.filters.maximum_filter(data, size=(1, 1, width, width))
    
        return maxed

    @staticmethod
    def _extract_bases(maxed, peaks, cells, threshold_peaks, wildcards,
                       df_offsets=None, bases='GTAC'):
        """Find the signal intensity from `maxed` at each point in `peaks` above 
        `threshold_peaks`. Output is labeled by `wildcards` (e.g., well and tile) and 
        label at that position in integer mask `cells`.

        Parameters
        ----------

        maxed : numpy array
            Base intensity at each point, output of Snake.max_filter(), expected dimenions
            of (CYCLE, CHANNEL, I, J).

        peaks : numpy array
            Peaks/local maxima score for each pixel, output of Snake.find_peaks().

        cells : numpy array, dtype uint16
            Labeled segmentation mask of cell boundaries for labeling reads.

        threshold_reads : float
            Threshold for `peaks` for identifying candidate sequencing reads.

        wildcards : dict
            Metadata to include in output table, e.g., well, tile, etc. In Snakemake, use wildcards
            object.

        bases : string, default 'GTAC'
            Order of bases corresponding to the order of acquired SBS channels in `maxed`.

        Returns
        -------

        df_bases : pandas DataFrame
            Table of all candidate sequencing reads with intensity of each base for every cycle,
            (I,J) position of read, and metadata from `wildcards`.
        """
        while maxed.ndim<4:
            maxed = maxed[None]

        if len(bases) != maxed.shape[1]:
            error = 'Sequencing {0} bases {1} but maxed data had shape {2}'
            raise ValueError(error.format(len(bases), bases, maxed.shape))

        # "cycle 0" is reserved for phenotyping
        cycles = list(range(1, maxed.shape[0] + 1))
        bases = list(bases)

        if df_offsets is not None:
            min_i, min_j = np.floor(df_offsets[['i','j']].min()).astype(int)
            max_i, max_j = np.ceil(df_offsets[['i','j']].max()).astype(int)
            if min_i>0 | min_j>0 | max_i>maxed.shape[-2] | max_j>maxed.shape[-1]:
                raise ValueError('Alignment offsets not compatible with input image shape.')
            maxed = maxed[...,-min_i:maxed.shape[-2]-max_i,-min_j:maxed.shape[-1]-max_j]
            peaks = peaks[-min_i:peaks.shape[-2]-max_i,-min_j:peaks.shape[-1]-max_j]
            cells = cells[-min_i:cells.shape[-2]-max_i,-min_j:cells.shape[-1]-max_j]
        else:
            min_i, min_j = (0,0)

        values, labels, positions = (
            ops.in_situ.extract_base_intensity(maxed, peaks, cells, threshold_peaks))

        df_bases = ops.in_situ.format_bases(values, labels, positions, cycles, bases)
        df_bases[['i','j']] = df_bases[['i','j']] + (-min_i,-min_j)

        for k,v in sorted(wildcards.items()):
            df_bases[k] = v

        return df_bases
    
    @staticmethod
    def _extract_background(aligned, cells, bases, sbs_cycles, wildcards):
        assert aligned.ndim == 4, 'Input data must have dimensions T [or CYCLE], CHANNEL, I, J'

        base_features = ['mean','median','max','min','int','std','lower-quartile','mad','upper-quartile']
        feature_names = [[f'c{index}_{feature}',f'{channel}_{feature}'] 
                    for index,channel in zip(range(1,len(bases)+1),bases)
                    for feature in base_features]
        
        features = ops.features.make_feature_dict(feature_names)

        int_cycles = []
        for cycle in sbs_cycles:
            if isinstance(cycle,int):
                int_cycles.append(cycle)
            elif isinstance(cycle,str):
                int_cycles.append(int(re.split('[-_]',cycle)[0]))

        arr = []
        for cycle, cycle_name, data_cycle in zip(int_cycles,sbs_cycles,aligned):
            arr += [(Snake._extract_features(data_cycle, cells, wildcards, features=features).assign(cycle=cycle,cycle_name=cycle_name))]

        return pd.concat(arr)
    
    @staticmethod
    def _extract_do_intensity(reads, do_aligned, peaks, cells, width, threshold_peaks, df_offsets=None):
        if reads is None:
            return None
        do = Snake._max_filter(do_aligned,width,remove_index=0)
        df_do = (
            Snake._extract_bases(do, peaks, cells, threshold_peaks, df_offsets=df_offsets, wildcards={}, bases='N')
            .drop(columns=['channel','cycle'])
            .rename(columns={'intensity':'DO_intensity'})
        )
        df_reads_do = (
            reads
            .merge(df_do,how='left',on=['cell','read','i','j'])
        )
        return df_reads_do

    @staticmethod
    def _call_reads(df_bases, peaks=None, correction='cells'):
        """Call reads by compensating for channel cross-talk and calling the base
        with highest corrected intensity for each cycle. This "median correction"
        is performed independently for each tile.

        Parameters
        ----------

        df_bases : pandas DataFrame
            Table of base intensity for all candidate reads, output of Snake.extract_bases()

        peaks : None or numpy array, default None
            Peaks/local maxima score for each pixel (output of Snake.find_peaks()) to be included
            in the df_reads table for downstream QC or other analysis. If None, does not include
            peaks scores in returned df_reads table.

        correction_only_in_cells : boolean, default True
            If true, restricts median correction/compensation step to account only for reads that
            are within a cell, as defined by the cell segmentation mask passed into
            Snake.extract_bases(). Often identified spots outside of cells are not true sequencing
            reads.

        Returns
        -------

        df_reads : pandas DataFrame
            Table of all reads with base calls resulting from SBS compensation and related metadata.
        """
        if df_bases is None:
            return pd.DataFrame(columns=['read','cell','i','j'])
        elif correction=='cells':
            if len(df_bases.query('cell > 0')) == 0:
                return pd.DataFrame(columns=['read','cell','i','j'])
        
        cycles = len(set(df_bases['cycle']))
        channels = len(set(df_bases['channel']))

        df_reads = (df_bases
            .pipe(ops.in_situ.clean_up_bases)
            .pipe(ops.in_situ.do_median_call, cycles, channels=channels,
                correction=correction)
            )

        if peaks is not None:
            i, j = df_reads[['i', 'j']].values.T
            df_reads['peak'] = peaks[i, j]

        return df_reads
    
    @staticmethod
    def _call_bases(df_bases,correction='cells', bases='GTAC'):
        if df_bases is None:
            return pd.DataFrame(columns=['read','cell','i','j'])
        elif correction=='cells':
            if len(df_bases.query('cell > 0')) == 0:
                return pd.DataFrame(columns=['read','cell','i','j'])
        
        cycles = len(set(df_bases['cycle']))
        channels = len(set(df_bases['channel']))

        df_reads = (df_bases
            .pipe(ops.in_situ.clean_up_bases)
            .pipe(ops.in_situ.do_median_call, cycles, channels=channels,
                correction=correction)
            )
        
        df_raw = (df_bases
        .pivot_table(index = ['well', 'tile', 'cell', 'read', 'cycle'], 
                    columns='channel', values='intensity')
        .assign(correction='before')
        )

        if correction=='cells':
            # first obtain transformation matrix W
            X_ = ops.in_situ.dataframe_to_values(df_bases.query('cell > 0'))
            _, W = ops.in_situ.transform_medians(X_.reshape(-1, channels))

            # then apply to all data
            X = ops.in_situ.dataframe_to_values(df_bases)
            Y = W.dot(X.reshape(-1, channels).T).T.astype(int)
        elif correction=='all':
            X = ops.in_situ.dataframe_to_values(df_bases)
            Y, W = ops.in_situ.transform_medians(X.reshape(-1, channels))
        else:
            Y = ops.in_situ.dataframe_to_values(df_bases).reshape(-1, channels)

        df_corrected = (pd.DataFrame(Y, columns=sorted(bases), index=df_raw.index)
        .assign(call=lambda x: x.columns[np.argmax(x.values, axis=1)],
                Q=lambda x: ops.in_situ.quality(x[sorted(bases)].values),
                confidence=lambda x: x[sorted(bases)].values.max(axis=1)/np.clip(x[sorted(bases)].values,a_min=0,a_max=None).sum(axis=1)
                )
        .assign(correction='after')
        )

        df_called_bases = (df_raw
        .assign(call=df_corrected['call'],
                Q=lambda x: ops.in_situ.quality(x[sorted(bases)].values),
                confidence=lambda x: x[sorted(bases)].values.max(axis=1)/np.clip(x[sorted(bases)].values,a_min=0,a_max=None).sum(axis=1)
                )
        .pipe(lambda x: pd.concat([x, df_corrected]))
        .reset_index()
        )

        return df_called_bases
    
    def _spot_statistics(df_reads, df_nuclei_info, df_sbs_info, cells, nuclei, data):
        from scipy.spatial.distance import pdist, cdist
        from scipy.ndimage import distance_transform_edt

        if (df_reads is None) | (df_nuclei_info is None):
            return pd.DataFrame()

        df_spots = df_reads.copy()

        # nucleus label
        df_spots['nucleus'] = nuclei[tuple(df_spots[['i','j']].T.values)]

        # raw intensity data, will be partially redundant with df_reads
        for c in range(data.shape[-3]):
            df_spots[f'channel_{c}_intensity'] = data[c,df_spots['i'].values,df_spots['j'].values]

        # merge nucleus and cell info
        df_spots = (df_spots
                    .merge(df_nuclei_info[['cell','area','i','j']].rename(columns={'area':'nucleus_area','i':'nucleus_i','j':'nucleus_j'}),
                           how='left',on='cell',validate='many_to_one'
                           )
                    .assign(mean_nucleus_radius = lambda x: np.sqrt(x['nucleus_area']/np.pi))
        )
        df_spots = (df_spots
                    .merge(df_sbs_info[['cell','area','i','j']].rename(columns={'area':'cell_area','i':'cell_i','j':'cell_j'}),
                           how='left',on='cell',validate='many_to_one'
                           )
                    .assign(mean_cell_radius = lambda x: np.sqrt(x['cell_area']/np.pi))
        )

        # distance from centroids
        df_spots = (
            df_spots
            .assign(nucleus_centroid_distance=lambda x: np.sqrt(np.sum((x[['i','j']].values-x[['nucleus_i','nucleus_j']].values)**2,axis=1)),
                    cell_centroid_distance=lambda x: np.sqrt(np.sum((x[['i','j']].values-x[['cell_i','cell_j']].values)**2,axis=1))
                    )
        )
        # distance to nearest cell boundary
        # for spots within cells, the closest cell boundary will be the containing cell
        cell_outline = ops.annotate.outline_mask(cells, direction='inner')

        cell_boundary_distance_transform = distance_transform_edt(cell_outline==0)
        df_spots['cell_boundary_distance'] = cell_boundary_distance_transform[tuple(df_spots[['i','j']].values.T)]
        
        if df_spots.query('cell!=0').pipe(len)>0:
            # distance from nucleus centroid to cell boundary, along same axis as spot
            df_spots = (
                df_spots.assign(nucleus_centroid_slope = lambda x: (x['i']-x['nucleus_i'])/(x['j']-x['nucleus_j']),
                                nucleus_centroid_intercept = lambda x: x['nucleus_i'] - x['nucleus_centroid_slope']*x['nucleus_j']
                                )
            )
            # match up with edge points for corresponding cell, for each edge point compute slope*x-y+intercept. Minimum points are intersection points
            df_cell_outline_points = pd.DataFrame([cell_outline[cell_outline.nonzero()],*cell_outline.nonzero()],
                                                index=['cell','radial_edge_i','radial_edge_j']).T.astype(int)
            
            def compute_c(d):
                c = d['nucleus_centroid_slope']*d['radial_edge_j']-d['radial_edge_i']+d['nucleus_centroid_intercept']
                c[np.isinf(d['nucleus_centroid_slope'])] = d['edge_delta_j']  # fix infinite slope
                return c.values

            def get_edge_point(d):
                if d.query('spot_delta_i==spot_delta_j==0').pipe(len)>0: # spot is at nucleus centroid, any edge point is valid.
                    return d.sort_values('edge_distance')[['radial_edge_i','radial_edge_j']].iloc[0]
                elif d.query('(-1e-5<c<1e-5)').pipe(len)>0: # radial line aligns (within 1e-5 error) with one or more edge points
                    # select first intersecting edge point after the spot
                    return d.query('(-1e-5<c<1e-5)').sort_values('edge_distance')[['radial_edge_i','radial_edge_j']].iloc[0]
                elif d.pipe(len)==0:
                    raise ValueError('No edge points meet criteria.')
                else:
                    # get neighboring pairs with different signs of c
                    indices = np.array(list(itertools.combinations(range(d.pipe(len)),r=2)))
                    cutoff = np.sqrt(2)
                    df_pair = (pd.concat([
                            pd.DataFrame(pdist(d[['radial_edge_i','radial_edge_j']]),columns=['distance']),
                            d[['radial_edge_i','radial_edge_j','edge_distance','c']].iloc[indices[:,0]].add_prefix('A_').reset_index(drop=True),
                            d[['radial_edge_i','radial_edge_j','edge_distance','c']].iloc[indices[:,1]].add_prefix('B_').reset_index(drop=True)
                        ],axis=1)
                        .assign(c_product=lambda x: x['A_c']*x['B_c'],
                                min_edge_distance= lambda x: x[['A_edge_distance','B_edge_distance']].min(axis=1))
                        .query('(distance<=@cutoff)&(c_product<0)')
                        .nsmallest(1,'min_edge_distance')
                    )

                    if df_pair.pipe(len)==0:
                        raise ValueError('No edge points meet criteria.')

                    # roughly interpolate between nearest points by weighted average
                    return pd.Series(
                        [(df_pair[['A_radial_edge_i','B_radial_edge_i']].values*df_pair[['B_c','A_c']].abs().values/(df_pair[['A_c','B_c']].abs().values.sum())).sum(),
                        (df_pair[['A_radial_edge_j','B_radial_edge_j']].values*df_pair[['B_c','A_c']].abs().values/(df_pair[['A_c','B_c']].abs().values.sum())).sum()
                        ],
                        index=['radial_edge_i','radial_edge_j']
                    )
            
            df_radial_edge_points = (
                df_cell_outline_points
                .merge(df_spots[['cell','read','i','j','nucleus_i','nucleus_j',
                                'nucleus_centroid_distance','nucleus_centroid_slope','nucleus_centroid_intercept']],
                    how='left',on='cell'
                    )
                .assign(edge_delta_i=lambda x: x['radial_edge_i']-x['nucleus_i'],
                    edge_delta_j=lambda x: x['radial_edge_j']-x['nucleus_j'],
                    spot_delta_i=lambda x: x['i']-x['nucleus_i'],
                    spot_delta_j=lambda x: x['j']-x['nucleus_j'],
                    edge_distance=lambda x: np.sqrt(np.sum((x[['nucleus_i','nucleus_j']].values-x[['radial_edge_i','radial_edge_j']].values)**2,axis=1)),
                    c=lambda x: compute_c(x)
                )
                # filter edges on the same side of the nucleus, farther than the spot from the nucleus
                .query('(edge_delta_i*spot_delta_i>=0)&(edge_delta_j*spot_delta_j>=0)&(edge_distance>=nucleus_centroid_distance)')
                .groupby('read')
                .apply(get_edge_point)
            )

            df_spots = (
                df_spots
                .merge(df_radial_edge_points,how='left',on='read',validate='one_to_one')
                .assign(radial_distance=lambda x: np.sqrt(np.sum((x[['nucleus_i','nucleus_j']].values - x[['radial_edge_i','radial_edge_j']].values)**2,axis=1)),
                        radial_normalized_nucleus_centroid_distance = lambda x: x['nucleus_centroid_distance']/x['radial_distance']
                        )
            )
     

        # shortest distance to any nucleus centroid
        df_spots['any_nucleus_centroid_distance'] = cdist(df_spots[['i','j']],df_nuclei_info[['i','j']]).min(axis=1)

        # shortest distance to any nucleus boundary
        nuclei_outline = ops.annotate.outline_mask(nuclei, direction='inner')
        nuclei_boundary_distance_transform = distance_transform_edt(nuclei_outline==0)
        df_spots['any_nucleus_edge_distance'] = nuclei_boundary_distance_transform[tuple(df_spots[['i','j']].values.T)]

        # shortest distance to corresponding nucleus boundary
        df_nuclei_outline_points = pd.DataFrame([nuclei_outline[nuclei_outline.nonzero()],*nuclei_outline.nonzero()],
                                                index=['cell','edge_i','edge_j']).T.astype(int)
        df_nuclei_edge_distance = (
            df_nuclei_outline_points
            .merge(df_spots[['cell','read','i','j']],how='left',on='cell')
            .assign(nucleus_edge_distance=lambda x: np.sqrt(np.sum((x[['i','j']].values-x[['edge_i','edge_j']].values)**2,axis=1)))
            .groupby('read')
            ['nucleus_edge_distance']
            .min()
            .reset_index()
        )

        df_spots = df_spots.merge(df_nuclei_edge_distance,how='left',on='read',validate='one_to_one')

        return df_spots
    
    @staticmethod
    def _call_cells(df_reads, barcode_table=None, sbs_cycles=None, q_min=0, max_hamming_distance=0):
        """Call the most-common barcode reads for each cell. If df_pool is supplied,
        prioritizes reads mapping to expected sequences.

        Parameters
        ----------

        df_reads : pandas DataFrame
            Table of all called reads, output of Snake.call_reads()

        barcode_table : None or pandas DataFrame, default None
            Table of designed barcode sequences for mapping reads to expected barcodes. Expected
            columns are 'sgRNA', 'gene_symbol', and 'gene_id'.

        sbs_cycles : list of int
            List of cycles to use when extracting prefix from barcodes.

        q_min : float in the range [0,1)
            Minimum quality score for read inclusion in the cell calling process.

        max_hamming_distance : int, default 1
            Maximum Hamming distance for read mapping to expected barcodes.

        Returns
        -------

        df_cells : pandas DataFrame
            Table of all cells containing sequencing reads, listing top two most common barcode
            sequences. If df_pool is supplied, prioritizes reads mapping to expected sequences.
        """
        if df_reads is None:
            return
        
        if barcode_table is None:
            return (df_reads
                .query('Q_min >= @q_min')
                .pipe(ops.in_situ.call_cells))
        else:
            int_cycles = []
            for cycle in sbs_cycles:
                if isinstance(cycle,int):
                    int_cycles.append(cycle)
                elif isinstance(cycle,str):
                    int_cycles.append(int(re.split('[-_]',cycle)[0]))
            barcode_to_prefix = lambda x: ''.join(x[c - 1] for c in int_cycles)
            df_barcodes = (barcode_table
            .assign(prefix=lambda x: x['barcode'].apply(barcode_to_prefix))
            .assign(duplicate_prefix=lambda x: x['prefix'].duplicated(keep=False))
            )
            return (df_reads
                .query('Q_min >= @q_min')
                .pipe(ops.in_situ.call_cells_mapping, df_barcodes, max_hamming_distance))
        
    @staticmethod
    def _mask_local_otsu(data, stretch=False, return_thresholded=True):
        return ops.utils.mask_local_ubyte_otsu(data, stretch=stretch, return_thresholded=return_thresholded)
    
    # TIMELAPSE

    @staticmethod
    def _align_stage_drift(data,frames=10, zproject=False, zproject_method='max'):
        '''Correct minor stage drift across first frames of timelapse due to plate settling into
        plate holder. Currently works using the first channel for cross-correlation alignment.
        "frames" should be set such that the from the "frames"th frame on, there is approximately 
        no more stage drift.
        '''
        if zproject:
            data = Snake._zproject(data,method=zproject_method,axis=-4)

        offsets = []

        for source,target in zip(data[:(frames-1),0],data[1:frames,0]):
            windowed = Align.apply_window(np.array([target,source]),window=2)
            offsets.append(Align.calculate_offsets(windowed,upsample_factor=1))
        offsets = np.array([offset[1] for offset in offsets])
        # sum offsets from end -> beginning
        offsets = np.cumsum(offsets[::-1],axis=0)[::-1]
        aligned = np.empty(data.shape)
        for channel in range(aligned.shape[1]):
            aligned[:(frames-1), channel] = Align.apply_offsets(data[:(frames-1), channel], offsets)

        aligned[(frames-1):] = data[(frames-1):]

        return aligned[:,None]

    # PHENOTYPE FEATURE EXTRACTION

    @staticmethod
    def _annotate_SBS(log, df_reads, bases='GTAC', filter_reads=False):
        # convert reads to a stack of integer-encoded bases
        while log.ndim<4:
            log = log[None] # force CYCLES, CHANNELS, I, J
        cycles, channels, height, width = log.shape
        annotated = np.zeros((cycles, channels + 1, height, width), 
                            dtype=np.uint16)
        annotated[:, :channels] = log

        if df_reads is not None:
            if 'mapped' in df_reads.columns:
                if df_reads.query('mapped').pipe(len)>0:
                    annotated[:,channels] += ops.annotate.annotate_bases(df_reads.query('mapped'), bases=bases, width=3, shape=(height, width))
                if (df_reads.query('~mapped').pipe(len)>0) & (not filter_reads):
                    print(filter_reads)
                    if not filter_reads:
                        print('do not filter')
                        annotated[:,channels] += ops.annotate.annotate_bases(df_reads.query('~mapped'), bases=bases, shape=(height, width),
                                                                selem=[[1, 0, 1],
                                                                        [0, 1, 0],
                                                                        [1, 0, 1]])
            else:
                base_labels = ops.annotate.annotate_bases(df_reads, bases=bases, width=3, shape=(height, width))
                annotated[:, channels] = base_labels
        return annotated


    @staticmethod
    def _annotate_segment(data, nuclei, cells):
        """Show outlines of nuclei and cells on sequencing data.
        """
        from ops.annotate import outline_mask
        if data.ndim == 3:
            data = data[None]
        cycles, channels, height, width = data.shape
        annotated = np.zeros((cycles, channels + 1, height, width), 
                            dtype=np.uint16)

        mask = (  (outline_mask(nuclei, direction='inner') > 0)
                + (outline_mask(cells, direction='inner') > 0))
        annotated[:, :channels] = data
        annotated[:, channels] = mask

        return np.squeeze(annotated)
    
    def _annotate_SBS_segment(log, df_reads, cells, bases='GTAC', barcode_table=None, sbs_cycles=None, filter_reads=False):
        from ops.annotate import outline_mask

        if barcode_table is not None:
            # only annotate mapped reads
            int_cycles = []
            for cycle in sbs_cycles:
                if isinstance(cycle,int):
                    int_cycles.append(cycle)
                elif isinstance(cycle,str):
                    int_cycles.append(int(re.split('[-_]',cycle)[0]))
            barcode_to_prefix = lambda x: ''.join(x[c - 1] for c in int_cycles)
            barcodes = [barcode_to_prefix(x) for x in barcode_table['barcode']]
            try:
                df_reads['mapped'] = df_reads['barcode'].isin(barcodes)
            except TypeError:
                pass # df_reads is likely None

        annotate_SBS = Snake._annotate_SBS(log,df_reads,bases=bases,filter_reads=filter_reads)

        cycles, channels, height, width = annotate_SBS.shape
        annotated = np.zeros((cycles, channels+1, height, width), 
                            dtype=np.uint16)

        mask = (outline_mask(cells, direction='inner') > 0)
        annotated[:, :channels] = annotate_SBS
        annotated[:, channels] = mask

        return np.squeeze(annotated)

    def _annotate_ph_SBS(data_ph, data_SBS, nuclei, cells, autoscale=False):
        """Shows outlines of nuclei and cells on phenotype and sequencing data. First cycle and initial channels
        are phenotype data, followed by sequencing cycles and channels. First phenotype channel is assumed to be
        DAPI and is placed in the same channel as the sequencing DAPI data.
        """
        if autoscale:
            data_SBS = ops.utils.match_size(data_SBS,data_SBS.shape[:-2]+data_ph.shape[-2:])
            cells = ops.utils.match_size(cells, data_ph.shape[-2:],order=0)
            nuclei = ops.utils.match_size(nuclei, data_ph.shape[-2:],order=0)
        if data_SBS.ndim==3:
            data_SBS = data_SBS[None]
        if data_ph.ndim==4: # SLICES, CHANNELS, I, J
            data_ph = data_ph.max(axis=0) # CHANNELS, I, J
        cycles = data_SBS.shape[0]
        data = np.zeros((cycles+1,data_ph.shape[-3]+4)+data_ph.shape[-2:],dtype=data_ph.dtype)
        data[0,:data_ph.shape[-3]] = data_ph
        data[1:,data_ph.shape[-3]:] = data_SBS[:,1:]
        data[1:,0] = data_SBS[:,0] # assumes first phenotype channel is DAPI
        return Snake._annotate_segment(data,nuclei,cells)

    @staticmethod
    def _annotate_SBS_extra(log, peaks, df_reads, barcode_table, sbs_cycles):
        cycles, channels, height, width = log.shape
        annotated = np.zeros((cycles, 
            channels + 2, 
            # channels + 3, 
            height, width), dtype=np.uint16)
        annotated[:, :channels] = log
        
        if df_reads is None:
            return annotated
        
        int_cycles = []
        for cycle in sbs_cycles:
            if isinstance(cycle,int):
                int_cycles.append(cycle)
            elif isinstance(cycle,str):
                int_cycles.append(int(re.split('[-_]',cycle)[0]))
        barcode_to_prefix = lambda x: ''.join(x[c - 1] for c in int_cycles)
        barcodes = [barcode_to_prefix(x) for x in barcode_table['barcode']]

        df_reads['mapped'] = df_reads['barcode'].isin(barcodes)
        # convert reads to a stack of integer-encoded bases
        plus = [[0, 1, 0],
                [1, 1, 1],
                [0, 1, 0]]
        xcross = [[1, 0, 1],
                  [0, 1, 0],
                  [1, 0, 1]]
        notch = [[1, 1, 1],
                 [1, 1, 1],
                 [1, 1, 0]]
        notch2 = [[1, 1, 1],
                 [1, 1, 1],
                 [0, 1, 0]]
        top_right = [[0, 0, 0],
                     [0, 0, 0],
                     [1, 0, 0]]

        f = ops.annotate.annotate_bases
        base_labels  = f(df_reads.query('mapped'), selem=notch, shape=(height,width))
        base_labels += f(df_reads.query('~mapped'), selem=plus, shape=(height,width))
        # Q_min converted to 30 point integer scale
        Q_min = ops.annotate.annotate_points(df_reads, 'Q_min', selem=top_right, shape=(height,width))
        Q_30 = (Q_min * 30).astype(int)
        # a "donut" around each peak indicating the peak intensity
        peaks_donut = skimage.morphology.dilation(peaks, selem=np.ones((3, 3)))
        peaks_donut[peaks > 0] = 0 
        # nibble some more
        peaks_donut[base_labels.sum(axis=0) > 0] = 0
        peaks_donut[Q_30 > 0] = 0

        annotated[:, channels] = base_labels
        annotated[:, channels + 1] = peaks_donut
        # annotated[:, channels + 2] = Q_30

        return annotated[:, 1:]
    
    @staticmethod
    def _annotate_cell_calls(data, cells, df_cells, autoscale=False, 
                             cell_call_filter='(gene_symbol_0==gene_symbol_0)&(gene_symbol_1!=gene_symbol_1)',
                             label_queries=['gene_symbol_0=="nontargeting"','gene_symbol_0!="nontargeting"'],
                             outline='label',
                             outline_width=5
                             ):
        try:
            cycles, channels, height, width = data.shape
            annotated = np.zeros((cycles,channels+1,height,width))
        except:
            channels, height, width = data.shape
            annotated = np.zeros((channels+1,height,width))
        annotated[...,:-1,:,:] = data

        if autoscale:
            cells = ops.utils.match_size(cells,data.shape[-2:],order=0)

        if df_cells is None: # no cells with any reads called
            return annotated, pd.DataFrame([],columns=['value','query','color'])

        df_cells_filtered = df_cells.query(cell_call_filter)

        if df_cells_filtered.pipe(len)==0: # no cells passing filter
            return annotated, pd.DataFrame([],columns=['value','query','color'])

        df_labels = pd.concat([df_cells_filtered.query(q).assign(group=q) for q in label_queries])

        if df_labels.pipe(len)==0: # no cells matching given queries
            return annotated, pd.DataFrame([],columns=['value','query','color'])

        encoded_outlines,encoding = df_labels.pipe(ops.annotate.annotate_labels,'cell','group',label_mask=cells,outline=outline,outline_width=outline_width,return_key=True)

        df_encoding = pd.DataFrame([{'value':k,'query':v} for k,v in encoding.items()]).sort_values('value')

        colors = ['dark blue','orange','green','red-orange','dark pink','brown','light pink','gray','yellow','light blue']

        df_encoding['color'] = [c for _,c in zip(range(df_encoding.pipe(len)),itertools.cycle(colors))]

        annotated[...,-1,:,:] = encoded_outlines

        return annotated, df_encoding
    

    @staticmethod
    def _extract_features(data, labels, wildcards, features=None, threshold_image=None):
        """Extracts features in dictionary and combines with generic region
        features.

        Parameters
        ----------

        data : numpy array
            Image data of expected dimensions (CHANNEL, I, J)

        labels : numpy array
            Labeled segmentation mask defining objects to extract features from, dimensions mathcing
            trailing (I,J) dimensions of `data`.

        wildcards : dict
            Metadata to include in output table, e.g., well, tile, etc. In Snakemake, use wildcards
            object.

        features : None or dict of 'key':function, default None
            Features to extract from `data` within `labels` and their definining function calls on an
            skimage regionprops object. E.g., features={'max_intensity':lambda r: r.intensity_image[r.image].max()}.
            Many pre-defined feature functions and dictionaries are available in the features.py module.

        Returns
        -------

        df : pandas DataFrame
            Table of all labeled regions in `labels` and their corresponding `features` measurements from
            `data`.
        """
        from ops.process import feature_table
        from ops.features import features_basic
        features = features.copy() if features else dict()
        features.update(features_basic)

        df = feature_table(data, labels, features, threshold_image=threshold_image)

        if df.pipe(len)==0:
            return pd.DataFrame([],columns=list(features)+list(wildcards))
        else:
            for k,v in sorted(wildcards.items()):
                df[k] = v
            return df

    @staticmethod
    def _extract_named_features(data, labels, feature_names, wildcards, threshold_image=None, channel_names=list()):
        """Extracts features in dictionary and combines with generic region
        features.
        """
        features = ops.features.make_feature_dict(feature_names, channel_names=channel_names)
        return Snake._extract_features(data, labels, wildcards, features, threshold_image=threshold_image)

    @staticmethod
    def _extract_named_cell_nucleus_features(
            data, cells, nuclei, cell_features, nucleus_features, wildcards, 
            threshold_image=None, autoscale=True, join='inner', channel_names=list()):
        """Extract named features for cell and nucleus labels and join the results.

        :param autoscale: scale the cell and nuclei mask dimensions to the data
        """
        if autoscale:
            cells = ops.utils.match_size(cells, data[0].shape, order=0)
            nuclei = ops.utils.match_size(nuclei, data[0].shape, order=0)

        assert 'label' in cell_features and 'label' in nucleus_features
        df_phenotype = pd.concat([
            Snake._extract_named_features(data, cells, cell_features, {}, threshold_image=threshold_image,
                                          channel_names=channel_names)
                .set_index('label').rename(columns=lambda x: x + '_cell'),
            Snake._extract_named_features(data, nuclei, nucleus_features, {}, threshold_image=threshold_image,
                                          channel_names=channel_names)
                .set_index('label').rename(columns=lambda x: x + '_nucleus'),
        ], join=join, axis=1).reset_index().rename(columns={'label': 'cell'})
        
        for k,v in sorted(wildcards.items()):
            df_phenotype[k] = v

        return df_phenotype

    @staticmethod
    def _extract_phenotype_FR(data_phenotype, nuclei, wildcards):
        """Features for frameshift reporter phenotyped in DAPI, HA channels.
        """
        from ops.features import features_frameshift
        return (Snake._extract_features(data_phenotype, nuclei, wildcards, features_frameshift)
             .rename(columns={'label': 'cell'}))

    @staticmethod
    def _extract_phenotype_FR_myc(data_phenotype, nuclei, wildcards):
        """Features for frameshift reporter phenotyped in DAPI, HA, myc channels.
        """
        from ops.features import features_frameshift_myc
        return (Snake._extract_features(data_phenotype, nuclei, wildcards, features_frameshift_myc)
            .rename(columns={'label': 'cell'}))

    @staticmethod
    def _extract_phenotype_translocation(data_phenotype, nuclei, cells, wildcards):
        if (nuclei.max() == 0) or (cells.max() == 0):
            return

        import ops.features

        features_n = ops.features.features_translocation_nuclear
        features_c = ops.features.features_translocation_cell

        features_n = {k + '_nuclear': v for k,v in features_n.items()}
        features_c = {k + '_cell': v    for k,v in features_c.items()}

        df_n = (Snake._extract_features(data_phenotype, nuclei, wildcards, features_n)
            .rename(columns={'area': 'area_nuclear'}))

        df_c =  (Snake._extract_features(data_phenotype, cells, wildcards, features_c)
            .drop(['i', 'j'], axis=1).rename(columns={'area': 'area_cell'}))


        # inner join discards nuclei without corresponding cells
        df = (pd.concat([df_n.set_index('label'), df_c.set_index('label')], axis=1, join='inner')
                .reset_index())

        return (df
            .rename(columns={'label': 'cell'}))

    @staticmethod
    def _extract_phenotype_translocation_live(data, nuclei, wildcards):
        def _extract_phenotype_translocation_simple(data, nuclei, wildcards):
            import ops.features
            features = ops.features.features_translocation_nuclear_simple
            
            return (Snake._extract_features(data, nuclei, wildcards, features)
                .rename(columns={'label': 'cell'}))

        extract = _extract_phenotype_translocation_simple
        arr = []
        for i, (frame, nuclei_frame) in enumerate(zip(data, nuclei)):
            arr += [extract(frame, nuclei_frame, wildcards).assign(frame=i)]

        return pd.concat(arr)

    @staticmethod
    def _extract_phenotype_translocation_ring(data_phenotype, nuclei, wildcards, width=3):
        selem = np.ones((width, width))
        perimeter = skimage.morphology.dilation(nuclei, selem)
        perimeter[nuclei > 0] = 0

        inside = skimage.morphology.erosion(nuclei, selem)
        inner_ring = nuclei.copy()
        inner_ring[inside > 0] = 0

        return (Snake._extract_phenotype_translocation(data_phenotype, inner_ring, perimeter, wildcards)
            .rename(columns={'label': 'cell'}))

    @staticmethod
    def _extract_phenotype_minimal(data_phenotype, nuclei, wildcards):
        return (Snake._extract_features(data_phenotype, nuclei, wildcards, dict())
            .rename(columns={'label': 'cell'}))

    @staticmethod
    def _extract_phenotype_geom(labels, wildcards):
        from ops.features import features_geom
        return Snake._extract_features(labels, labels, wildcards, features_geom)

    @staticmethod
    def _analyze_single(data, alignment_ref, cells, peaks, 
                        threshold_peaks, wildcards, channel_ix=1):
        if alignment_ref.ndim == 3:
            alignment_ref = alignment_ref[0]
        data = np.array([[alignment_ref, alignment_ref], 
                          data[[0, channel_ix]]])
        aligned = ops.process.Align.align_between_cycles(data, 0, window=2)
        loged = Snake._transform_log(aligned[1, 1])
        maxed = Snake._max_filter(loged, width=3)
        return (Snake._extract_bases(maxed, peaks, cells, bases=['-'],
                    threshold_peaks=threshold_peaks, wildcards=wildcards))

    @staticmethod
    def _track_live_nuclei(nuclei, tolerance_per_frame=5):
        
        # if there are no nuclei, we will have problems
        count = nuclei.max(axis=(-2, -1))
        if (count == 0).any():
            error = 'no nuclei detected in frames: {}'
            print(error.format(np.where(count == 0)))
            return np.zeros_like(nuclei)

        import ops.timelapse

        # nuclei coordinates
        arr = []
        for i, nuclei_frame in enumerate(nuclei):
            extract = Snake._extract_phenotype_minimal
            arr += [extract(nuclei_frame, nuclei_frame, {'frame': i})]
        df_nuclei = pd.concat(arr)

        # track nuclei
        motion_threshold = len(nuclei) * tolerance_per_frame
        G = (df_nuclei
          .rename(columns={'cell': 'label'})
          .pipe(ops.timelapse.initialize_graph)
        )

        cost, path = ops.timelapse.analyze_graph(G)
        relabel = ops.timelapse.filter_paths(cost, path, 
                                    threshold=motion_threshold)
        nuclei_tracked = ops.timelapse.relabel_nuclei(nuclei, relabel)

        return nuclei_tracked

    # SNAKEMAKE

    @staticmethod
    def _concat_tables(tables):
        return pd.concat(tables)

    @staticmethod
    def _merge_sbs_phenotype(sbs_tables, phenotype_tables, barcode_table, sbs_cycles, 
                             join='outer'):
        """Combine sequencing and phenotype tables with one row per cell, using key 
        (well, tile, cell). The cell column labels must be the same in both tables (e.g., both 
        tables generated from the same cell or nuclei segmentation). The default method of joining
        (outer) preserves cells present in only the sequencing table or phenotype table (with null
        values for missing data).
        
        The barcode table is then joined using its `barcode` column to the most abundant 
        (`cell_barcode_0`) and second-most abundant (`cell_barcode_1`) barcodes for each cell. 
        The substring (prefix) of `barcode` used for joining is determined by the `sbs_cycles` 
        index. Duplicate prefixes are marked in the `duplicate_prefix_0` and `duplicate_prefix_1` 
        columns (e.g., if insufficient sequencing is available to disambiguate two barcodes).
        """
        if isinstance(sbs_tables, pd.DataFrame):
            sbs_tables = [sbs_tables]
        if isinstance(phenotype_tables, pd.DataFrame):
            phenotype_tables = [phenotype_tables]
        
        cols = ['well', 'tile', 'cell']
        df_sbs = pd.concat(sbs_tables).set_index(cols)
        df_phenotype = pd.concat(phenotype_tables).set_index(cols)
        df_combined = pd.concat([df_sbs, df_phenotype], join=join, axis=1).reset_index()
        
        int_cycles = []
        for cycle in sbs_cycles:
            if isinstance(cycle,int):
                int_cycles.append(cycle)
            elif isinstance(cycle,str):
                int_cycles.append(int(re.split('[-_]',cycle)[0]))
        barcode_to_prefix = lambda x: ''.join(x[c - 1] for c in int_cycles)
        df_barcodes = (barcode_table
         .assign(prefix=lambda x: x['barcode'].apply(barcode_to_prefix))
         .assign(duplicate_prefix=lambda x: x['prefix'].duplicated(keep=False))
         )

        if 'barcode' in df_barcodes and 'sgRNA' in df_barcodes:
            df_barcodes = df_barcodes.drop('barcode', axis=1)
        
        barcode_info = df_barcodes.set_index('prefix')

        if barcode_info.columns[0]+'_0' not in df_combined.columns:
            return (df_combined
                    .join(barcode_info.rename(columns=lambda x: x + '_0'), 
                        on='cell_barcode_0')
                    .join(barcode_info.rename(columns=lambda x: x + '_1'), 
                        on='cell_barcode_1')
                    )
        else: # barcode info already added in Snake.call_cells()
            return df_combined
        
    def _summarize_qc(sbs_info_tables, cells_tables, reads_tables, barcode_table, sbs_cycles, 
                      plate_layout=None, shape='square', snake_sites=True, start=0, destination='process'):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import ops.qc

        os.makedirs(destination,exist_ok=True)

        if isinstance(sbs_info_tables, pd.DataFrame):
            sbs_info_tables = [sbs_info_tables]
        if isinstance(cells_tables, pd.DataFrame):
            cells_tables = [cells_tables]
        if isinstance(reads_tables, pd.DataFrame):
            reads_tables = [reads_tables]
        
        df_sbs_info = pd.concat(sbs_info_tables)
        df_cells = pd.concat(cells_tables)
        df_reads = pd.concat(reads_tables)

        int_cycles = []
        for cycle in sbs_cycles:
            if isinstance(cycle,int):
                int_cycles.append(cycle)
            elif isinstance(cycle,str):
                int_cycles.append(int(re.split('[-_]',cycle)[0]))
        barcode_to_prefix = lambda x: ''.join(x[c - 1] for c in int_cycles)
        df_barcodes = (barcode_table
         .assign(prefix=lambda x: x['barcode'].apply(barcode_to_prefix))
        )

        axes_cell_count = ops.qc.plot_count_heatmap(
            df_sbs_info,plate=plate_layout,shape=shape,snake_sites=snake_sites,start=start
        )
        axes_cell_count[-1].ax.set_ylabel('total cell count')
        plt.savefig(os.path.join(destination,'cell_count_plate_map.png'),dpi=300,transparent=True,bbox_inches='tight')

        axes_cell_map_any = ops.qc.plot_cell_mapping_heatmap(
            df_cells, df_sbs_info, mapping_to='any',
            barcodes=df_barcodes['prefix'].tolist(), plate=plate_layout,
            shape=shape,snake_sites=snake_sites,start=start,vmin=0.3,vmax=1
        )
        axes_cell_map_any[-1].ax.set_ylabel('fraction of cells\nmapping to >=1 barcode')
        plt.savefig(os.path.join(destination,'cell_mapping_any_plate_map.png'),dpi=300,transparent=True,bbox_inches='tight')

        axes_cell_map_one = ops.qc.plot_cell_mapping_heatmap(
            df_cells, df_sbs_info, mapping_to='one',
            barcodes=df_barcodes['prefix'].tolist(),plate=plate_layout,
            shape=shape,snake_sites=snake_sites,start=start,vmin=0.3,vmax=1
        )
        axes_cell_map_one[-1].ax.set_ylabel('fraction of cells\nmapping to 1 barcode')
        plt.savefig(os.path.join(destination,'cell_mapping_one_plate_map.png'),dpi=300,transparent=True,bbox_inches='tight')

        axes_read_map = ops.qc.plot_read_mapping_heatmap(
            df_reads,barcodes=df_barcodes['prefix'].tolist(),plate=plate_layout,
            shape=shape,snake_sites=snake_sites,start=start,vmin=0.3,vmax=1,
        )
        plt.savefig(os.path.join(destination,'read_mapping_plate_map.png'),dpi=300,transparent=True,bbox_inches='tight')

        return df_sbs_info, df_cells, df_reads

    @staticmethod
    def _summarize_paramsearch_segmentation(data,segmentations):
        summary = np.stack([data[0],np.median(data[1:], axis=0)]+segmentations)
        return summary

    @staticmethod
    def _summarize_paramsearch_reads(barcode_table,reads_tables,sbs_info_tables,sbs_cycles,figure_output):
        import matplotlib
        import seaborn as sns

        matplotlib.use('Agg')
        int_cycles = []
        for cycle in sbs_cycles:
            if isinstance(cycle,int):
                int_cycles.append(cycle)
            elif isinstance(cycle,str):
                int_cycles.append(int(re.split('[-_]',cycle)[0]))
        barcode_to_prefix = lambda x: ''.join(x[c - 1] for c in int_cycles)
        barcodes = (barcode_table.assign(prefix=lambda x:
                            x['barcode'].apply(barcode_to_prefix))
                        ['prefix']
                        .pipe(set)
                        )

        df_reads = pd.concat(reads_tables)
        df_reads['mapped'] = df_reads['barcode'].isin(barcodes)

        df_sbs_info = pd.concat(sbs_info_tables)
        df_cell_counts = df_sbs_info.groupby(['well','tile']).size().rename('total_cells').reset_index()
        df_reads = df_reads.merge(df_cell_counts,how='left',on=['well','tile'])

        def catch_zero_value_counts(series,key):
            try:
                return series[key]
            except KeyError:
                return 0

        def summarize(df):
            return pd.Series({
                'reads':df.pipe(len),
                'reads_within_cells':df.query('cell!=0').pipe(len),
                'mapped_reads':catch_zero_value_counts(df['mapped'].value_counts(),True),
                'mapped_reads_within_cells':catch_zero_value_counts(df.query('cell!=0')['mapped'].value_counts(),True),
                'mapping_rate':catch_zero_value_counts(df['mapped'].value_counts(normalize=True),True),
                'mapping_rate_within_cells':catch_zero_value_counts(df.query('cell!=0')['mapped'].value_counts(normalize=True),True),
                'average_reads_per_cell':df.query('cell!=0').pipe(len)/df.iloc[0]['total_cells'],
                'average_mapped_reads_per_cell':df.query('(cell!=0)&(mapped)').pipe(len)/df.iloc[0]['total_cells'],
                'cells_with_reads':df.query('(cell!=0)')['cell'].nunique(),
                'cells_with_mapped_reads':df.query('(cell!=0)&(mapped)')['cell'].nunique(),
                'cells_with_unique_mapped_reads':(df.query('(cell!=0)&(mapped)').groupby('cell')['barcode'].nunique()==1).sum(),
                'total_cell_count':df.iloc[0]['total_cells']}
                )

        df_summary = df_reads.groupby(['well','tile','THRESHOLD_READS']).apply(summarize).reset_index()
        df_summary['fraction_cells_with_mapped_reads'] = df_summary['cells_with_mapped_reads']/df_summary['total_cell_count']
        df_summary['fraction_cells_with_unique_mapped_reads'] = df_summary['cells_with_unique_mapped_reads']/df_summary['total_cell_count']
        df_summary['fraction_mapped_reads_within_cells'] = df_summary['mapped_reads_within_cells']/df_summary['mapped_reads']
        df_summary['fraction_reads_within_cells'] = df_summary['reads_within_cells']/df_summary['reads']
 
        # plot
        _, axes = matplotlib.pyplot.subplots(3,1,figsize=(7,15),sharex=True)

        sns.lineplot(data=df_summary,x='THRESHOLD_READS',y='mapping_rate',
                     label='mapping rate,\nall reads',color=sns.color_palette()[0],ax=axes[0])
        sns.lineplot(data=df_summary,x='THRESHOLD_READS',y='mapping_rate_within_cells',
                     label='mapping rate,\nwithin cells',color=sns.color_palette()[0],linestyle='--',ax=axes[0])
        sns.lineplot(data=df_summary,x='THRESHOLD_READS',y='fraction_cells_with_mapped_reads',
                     label='cell mapping rate,\n>=1 barcode',color=sns.color_palette()[1],ax=axes[0])
        sns.lineplot(data=df_summary,x='THRESHOLD_READS',y='fraction_cells_with_unique_mapped_reads',
                     label='cell mapping rate,\n==1 barcode',color=sns.color_palette()[2],ax=axes[0])
        axes[0].set_ylabel('Mapping rate',fontsize=16)
        axes[0].set_ylim([0,1])
        axes[0].legend(loc='right')

        sns.lineplot(data=df_summary,x='THRESHOLD_READS',y='average_mapped_reads_per_cell',
                     label='mapped reads',color=sns.color_palette()[0],ax=axes[1])
        sns.lineplot(data=df_summary,x='THRESHOLD_READS',y='average_reads_per_cell',
                     label='all reads',color=sns.color_palette()[0],linestyle='--',ax=axes[1])
        axes[1].set_ylabel('Mean reads per cell',fontsize=16)
        axes[1].legend(loc=1)
        
        sns.lineplot(data=df_summary,x='THRESHOLD_READS',y='fraction_mapped_reads_within_cells',
                     label='mapped reads',color=sns.color_palette()[0],ax=axes[2])
        sns.lineplot(data=df_summary,x='THRESHOLD_READS',y='fraction_reads_within_cells',
                     label='all reads',color=sns.color_palette()[0],linestyle='--',ax=axes[2])
        axes[2].set_ylabel('Fraction of reads within cells',fontsize=16)
        axes[2].set_ylim([0,1])
        axes[2].legend()

        axes[2].set_xlabel('THRESHOLD_READS',fontsize=16)
        axes[2].set_xticks(df_summary['THRESHOLD_READS'].unique()[::2])

        matplotlib.pyplot.savefig(figure_output,dpi=300,bbox_inches='tight')

        return df_summary

    @staticmethod
    def add_method(class_, name, f):
        f = staticmethod(f)
        exec('%s.%s = f' % (class_, name))

    @staticmethod
    def load_methods():
        methods = inspect.getmembers(Snake)
        for name, f in methods:
            if name not in ('__doc__', '__module__') and name.startswith('_'):
                Snake.add_method('Snake', name[1:], Snake.call_from_snakemake(f))

    @staticmethod
    def call_from_snakemake(f):
        """Turn a function that acts on a mix of image data, table data and other 
        arguments and may return image or table data into a function that acts on 
        filenames for image and table data, plus other arguments.

        If output filename is provided, saves return value of function.

        Supported input and output filetypes are .pkl, .csv, and .tif.
        """
        def g(**kwargs):

            # split keyword arguments into input (needed for function)
            # and output (needed to save result)
            input_kwargs, output_kwargs = restrict_kwargs(kwargs, f)

            # load arguments provided as filenames
            input_kwargs = {k: load_arg(v) for k,v in input_kwargs.items()}

            results = f(**input_kwargs)

            if 'output' in output_kwargs:
                outputs = output_kwargs['output']
                
                if len(outputs) == 1:
                    results = [results]

                if len(outputs) != len(results):
                    error = '{0} output filenames provided for {1} results'
                    raise ValueError(error.format(len(outputs), len(results)))

                for output, result in zip(outputs, results):
                    save_output(output, result, **output_kwargs)
            else:
                return results

        return functools.update_wrapper(g, f)


Snake.load_methods()


def remove_channels(data, remove_index):
    """Remove channel or list of channels from array of shape (..., CHANNELS, I, J).
    """
    channels_mask = np.ones(data.shape[-3], dtype=bool)
    channels_mask[remove_index] = False
    data = data[..., channels_mask, :, :]
    return data


# IO


def load_arg(x):
    """Try loading data from `x` if it is a filename or list of filenames.
    Otherwise just return `x`.
    """
    one_file = load_file
    many_files = lambda x: [load_file(f) for f in x]
    
    for f in one_file, many_files:
        try:
            return f(x)
        except (TypeError, IOError):
            # wasn't a file, probably a string arg
            pass
    else:
        return x


def save_output(filename, data, **kwargs):
    """Saves `data` to `filename`. Guesses the save function based on the
    file extension. Saving as .tif passes on kwargs (luts, ...) from input.
    """
    filename = str(filename)
    if data is None:
        # need to save dummy output to satisfy Snakemake
        with open(filename, 'w') as fh:
            pass
        return
    if filename.endswith('.tif'):
        return save_tif(filename, data, **kwargs)
    elif filename.endswith('.pkl'):
        return save_pkl(filename, data)
    elif filename.endswith('.csv'):
        return save_csv(filename, data)
    elif filename.endswith('.png'):
        return save_png(filename, data)
    else:
        raise ValueError('not a recognized filetype: ' + filename)


def load_csv(filename):
    try:
        df = pd.read_csv(filename)
    except pd.errors.EmptyDataError:
        return None
    if len(df) == 0:
        return None
    return df


def load_pkl(filename):
    try:
        df = pd.read_pickle(filename)
    except pd.errors.EmptyDataError:
        return None
    if len(df) == 0:
        return None


def load_tif(filename):
    return ops.io.read_stack(filename)

def load_png(filename):
    return skimage.io.imread(filename)

def save_csv(filename, df):
    df.to_csv(filename, index=None)


def save_pkl(filename, df):
    df.to_pickle(filename)


def save_tif(filename, data_, **kwargs):
    kwargs, _ = restrict_kwargs(kwargs, ops.io.save_stack)
    # `data` can be an argument name for both the Snake method and `save_stack`
    # overwrite with `data_` 
    kwargs['data'] = data_
    ops.io.save_stack(filename, **kwargs)


def save_png(filename, data_):
    skimage.io.imsave(filename, data_)


def restrict_kwargs(kwargs, f):
    """Partition `kwargs` into two dictionaries based on overlap with default 
    arguments of function `f`.
    """
    f_kwargs = set(get_kwarg_defaults(f).keys()) | set(get_arg_names(f))
    keep, discard = {}, {}
    for key in kwargs.keys():
        if key in f_kwargs:
            keep[key] = kwargs[key]
        else:
            discard[key] = kwargs[key]
    return keep, discard


def load_file(filename):
    """Attempt to load file, raising an error if the file is not found or 
    the file extension is not recognized.
    """
    if not isinstance(filename, str):
        raise TypeError
    if not os.path.isfile(filename):
        raise IOError(2, 'Not a file: {0}'.format(filename))
    if filename.endswith('.tif'):
        return load_tif(filename)
    elif filename.endswith('.pkl'):
        return load_pkl(filename)
    elif filename.endswith('.csv'):
        return load_csv(filename)
    elif filename.endswith('.oir'):
        return oir.read_stack(filename)
    elif filename.endswith('.png'):
        return load_png(filename)
    else:
        raise IOError(filename)


def get_arg_names(f):
    """List of regular and keyword argument names from function definition.
    """
    argspec = inspect.getargspec(f)
    if argspec.defaults is None:
        return argspec.args
    n = len(argspec.defaults)
    return argspec.args[:-n]


def get_kwarg_defaults(f):
    """Get the kwarg defaults as a dictionary.
    """
    argspec = inspect.getargspec(f)
    if argspec.defaults is None:
        defaults = {}
    else:
        defaults = {k: v for k,v in zip(argspec.args[::-1], argspec.defaults[::-1])}
    return defaults


def load_well_tile_list(filename, include='all'):
    """Read and format a table of acquired wells and tiles for snakemake.

    Parameters
    ----------
    filename : str, path object, or file-like object
        File path to table of acquired wells and tiles.

    include : str or list of lists, default "all"
        If "all", keeps all wells and tiles defined in the supplied table. If any
        other str, this is used as a query of the well-tile table to restrict
        which sites are analyzed. If a list of [well,tile] pair lists, restricts
        analysis to this defined set of fields-of-view.

    Returns
    -------
    wells : np.ndarray
        Array of included wells, should be zipped with `tiles`.

    tiles : np.ndarray
        Array of included tiles, should be zipped with `wells`.
    """
    if filename.endswith('pkl'):
        df_wells_tiles = pd.read_pickle(filename)
    elif filename.endswith('csv'):
        df_wells_tiles = pd.read_csv(filename)

    if include=='all':
        wells,tiles = df_wells_tiles[['well','tile']].values.T

    elif isinstance(include,(list,tuple)):
        df_wells_tiles['well_tile'] = df_wells_tiles['well']+df_wells_tiles['tile'].astype(str)
        include_wells_tiles  = [''.join(map(str,well_tile)) for well_tile in include]
        wells, tiles = df_wells_tiles.query('well_tile==@include_wells_tiles')[['well', 'tile']].values.T

    else:
        wells, tiles = df_wells_tiles.query(include)[['well', 'tile']].values.T

    return wells, tiles


def processed_file(suffix, directory='process', magnification='10X', temp_tags=tuple()):
    """Format output file pattern, for example:
    processed_file('aligned.tif') => 'process/10X_{well}_Tile-{tile}.aligned.tif'
    """
    if any([suffix.endswith(ext) for ext in ['tif','png']]):
        directory += '/images'
    elif suffix.endswith('csv'):
        directory += '/tables'
    
    file_pattern = f'{directory}/{magnification}_{{well}}_Tile-{{tile}}.{suffix}'
    if suffix in temp_tags:
        from snakemake.io import temp
        file_pattern = temp(file_pattern)
    return file_pattern

def processed_files(suffix, directory='process', magnification='10X', wells=None, tiles=None):
    from snakemake.io import expand
    
    if any([suffix.endswith(ext) for ext in ['tif','png']]):
        directory += '/images'
    elif suffix.endswith('csv'):
        directory += '/tables'

    pattern = f'{directory}/{magnification}_{{well}}_Tile-{{tile}}.{suffix}'
    if (wells is not None) & (tiles is not None):
        expanded = expand(pattern,zip,well=wells,tile=tiles)
    elif tiles is not None:
        pattern = pattern.replace('well','{well}')
        expanded = expand(pattern,tile=set(tiles)) # problematic if different wells have different tiles
    elif wells is not None:
        pattern = pattern.replace('tile','{tile}')
        expanded = expand(pattern,well=set(wells))
    return expanded

def input_file(suffix, directory='input', magnification='10X'):
    pattern = (f'{directory}/{magnification}_{{cycle}}/'
               f'{magnification}_{{cycle}}_{{well}}_Tile-{{tile}}.{suffix}')
    return pattern


def input_files(suffix, cycles=None, directory='input', magnification='10X', wells=None, tiles=None):
    from snakemake.io import expand
    pattern = (f'{directory}/{magnification}_{{cycle}}/'
               f'{magnification}_{{cycle}}_{{{{well}}}}_Tile-{{{{tile}}}}.{suffix}')
    
    if cycles is not None:
        expanded = expand(pattern, cycle=cycles)
    else:
        expanded = [pattern.replace('cycle','{cycle}')
                    .replace('{well}','well')
                    .replace('{tile}','tile')
                    ]

    if (wells is not None) & (tiles is not None):
        expanded = expand(expanded,zip,well=wells,tile=tiles)
    elif tiles is not None:
        expanded = [e.replace('well','{well}') for e in expanded]
        expanded = expand(expanded,tile=set(tiles)) # problematic if different wells have different tiles
    elif wells is not None:
        expanded = [e.replace('tile','{tile}') for e in expanded]
        expanded = expand(expanded,well=set(wells))
    return expanded
