import numpy as np
import re
from scipy.stats import median_abs_deviation, rankdata, spearmanr, kendalltau
import skimage
from skimage.measure import label
from functools import partial
from . import utils

# FUNCTIONS

def masked(r, index):
    return r.intensity_image_full[index][r.image]

def masked_otsu(r, index, global_threshold=False):
    if global_threshold:
        return r.global_otsu_image[index][r.image]
    else:
        return (r.intensity_image_full>r.threshold_image)[index][r.image]
    
def spatial_masked_otsu(r, index, global_threshold=False):
    if global_threshold:
        return r.global_otsu_image[index]*r.image
    else:
        return (r.intensity_image_full>r.threshold_image)[index]*r.image
    
def otsu_statistic(r,c1,c2,func,global_threshold=False):
    """catch issues where no pixels are above threshold"""
    values = masked(r,c1)[masked_otsu(r,c2,global_threshold=global_threshold)]
    if values.size==0:
        return np.nan
    else:
        return func(values)

def otsu_fraction(r,index,global_threshold=False):
    A_thresh = masked_otsu(r,index, global_threshold=global_threshold)
    return A_thresh.sum()/r.area

def correlate_channels(r, first, second):
    """Cross-correlation between non-zero pixels. 
    Uses `first` and `second` to index channels from `r.intensity_image_full`.
    """
    A = masked(r,first)
    B = masked(r,second)

    filt = (A > 0)&(B > 0)
    if filt.sum() == 0:
        return np.nan

    A = A[filt]
    B  = B[filt]
    corr = (A - A.mean()) * (B - B.mean()) / (A.std() * B.std())

    return corr.mean()

def object_correlation(r, first, second, global_threshold=False):
    A = masked(r,first)
    B = masked(r,second)
    A_thresh = masked_otsu(r,first,global_threshold=global_threshold)
    B_thresh = masked_otsu(r,second,global_threshold=global_threshold)

    filt = (A_thresh)|(B_thresh)
    if filt.sum() == 0:
        return np.nan

    A = A[filt]
    B  = B[filt]
    corr = (A - A.mean()) * (B - B.mean()) / (A.std() * B.std())

    return corr.mean()

def lstsq_slope(r,first,second):
    A = masked(r,first)
    B = masked(r,second)
    
    filt = (A > 0)&(B > 0)
    if filt.sum() == 0:
        return np.nan
    A = A[filt]
    B  = B[filt]
    return np.linalg.lstsq(np.vstack([A,np.ones(len(A))]).T,B,rcond=-1)[0][0]

def overlap(r,first,second):
    A = masked(r,first)
    B = masked(r,second)
    return (A*B).sum()/np.sqrt((A**2).sum()*(B**2).sum())

def overlap_coefficient(r,first,second):
    A = masked(r,first)
    B = masked(r,second)
    return (A*B).sum()/(A**2).sum()

def manders_coefficient(r,first,second,global_threshold=False):
    A = masked(r,first)
    B_thresh = masked_otsu(r,second,global_threshold=global_threshold)
    return (A[B_thresh]).sum()/A.sum()

def filtered_manders_coefficient(r,first,second,global_threshold=False):
    A = masked(r,first)
    A_thresh = masked_otsu(r,first,global_threshold=global_threshold)
    B_thresh = masked_otsu(r,second,global_threshold=global_threshold)
    filt = (A_thresh)|(B_thresh)
    if filt.sum() == 0:
        return np.nan
    return (A[B_thresh]).sum()/A[filt].sum()
    
def rwc_coefficient(r,first,second,global_threshold=False):
    A = masked(r,first)
    B = masked(r,second)
    B_thresh = masked_otsu(r,second,global_threshold=global_threshold)
    A_ranks = rankdata(A,method='dense')
    B_ranks = rankdata(B,method='dense')
    R = max([A_ranks.max(),B_ranks.max()])
    weight = ((R-abs(A_ranks-B_ranks))/R)
    return ((A*weight)[B_thresh]).sum()/A.sum()

def iou(r,first,second,global_threshold=False):
    A_thresh = masked_otsu(r,first,global_threshold=global_threshold)
    B_thresh = masked_otsu(r,second,global_threshold=global_threshold)
    return (A_thresh&B_thresh).sum()/(A_thresh|B_thresh).sum()

def overlap_fraction(r,first,second,global_threshold=False):
    A_thresh = masked_otsu(r,first,global_threshold=global_threshold)
    B_thresh = masked_otsu(r,second,global_threshold=global_threshold)
    return (A_thresh&B_thresh).sum()/(A_thresh).sum()

def weighted_local_centroid_grayscale(intensity_image):
	if intensity_image.sum()==0:
		return (np.nan,)*2
	wm = skimage.measure.moments(intensity_image,order=3)
	return (wm[tuple(np.eye(intensity_image.ndim, dtype=int))] /
                wm[(0,) * intensity_image.ndim])

def mass_displacement_grayscale(local_centroid,intensity_image):
	weighted_local_centroid = weighted_local_centroid_grayscale(intensity_image)
	return np.sqrt(((np.array(local_centroid) - np.array(weighted_local_centroid))**2).sum())


# FEATURES
# these functions expect an `skimage.measure.regionprops` region as input

intensity = {
    'mean': lambda r: r.intensity_image[r.image].mean(),
    'median': lambda r: np.median(r.intensity_image[r.image]),
    'max': lambda r: r.intensity_image[r.image].max(),
    'min': lambda r: r.intensity_image[r.image].min(),
    }

geometry = {
    'area'    : lambda r: r.area,
    'i'       : lambda r: r.centroid[0],
    'j'       : lambda r: r.centroid[1],
    'bounds'  : lambda r: r.bbox,
    # 'contour' : lambda r: utils.binary_contours(r.image, fix=True, labeled=False)[0],
    'label'   : lambda r: r.label,
    # 'mask':     lambda r: utils.Mask(r.image),
    'eccentricity': lambda r: r.eccentricity,
    'solidity': lambda r: r.solidity,
    'convexarea': lambda r: r.convex_area,
    'perimeter': lambda r: r.perimeter,
	'formfactor': lambda r:4*np.pi*r.area/(r.perimeter)**2, #isoperimetric quotient
	'extent': lambda r: r.extent,
	'eulernumber': lambda r: r.euler_number,
	'centroidi': lambda r: r.local_centroid[0],
    'centroidj': lambda r: r.local_centroid[1],
	'majoraxis' : lambda r: r.major_axis_length,
    'minoraxis' : lambda r: r.minor_axis_length,
    'orientation' : lambda r: r.orientation,
	# compactness from centrosome.cpmorphology.ellipse_from_second_moments(): "variance of the radial distribution normalized by the area"
    'compactness' : lambda r: 2*np.pi*(r.moments_central[0,2]+r.moments_central[2,0])/(r.area**2),
    # 'radius' : lambda r: max_median_mean_radius(r.image),
	# feret diameter is relatively expensive, likely high correlation with major/minor axis; 
	# looks like max feret will be added to skimage regionprops, but not yet
    # 'feret_diameter' : lambda r: min_max_feret_diameter(r.coords),
    'maxferetdiameter' : lambda r: r.feret_diameter_max,
    # 'hu_moments': lambda r: r.moments_hu,
    # 'zernike' : lambda r: zernike_minimum_enclosing_circle(r.coords, degree=ZERNIKE_DEGREE)
    }

# DAPI, HA, myc
frameshift = {
    'dapi_ha_corr' : lambda r: correlate_channels(r, 0, 1),
    'dapi_myc_corr': lambda r: correlate_channels(r, 0, 2),
    'ha_median'    : lambda r: np.median(r.intensity_image_full[1]),
    'myc_median'   : lambda r: np.median(r.intensity_image_full[2]),
    'cell'         : lambda r: r.label,
    }

translocation = {
    'dapi_gfp_corr' : lambda r: correlate_channels(r, 0, 1),
    'dapi_mean'  : lambda r: masked(r, 0).mean(),
    'dapi_median': lambda r: np.median(masked(r, 0)),
    'gfp_median' : lambda r: np.median(masked(r, 1)),
    'gfp_mean'   : lambda r: masked(r, 1).mean(),
    'dapi_int'   : lambda r: masked(r, 0).sum(),
    'gfp_int'    : lambda r: masked(r, 1).sum(),
    'dapi_max'   : lambda r: masked(r, 0).max(),
    'gfp_max'    : lambda r: masked(r, 1).max(),
    }

viewRNA = {
    'cy3_median': lambda r: np.median(masked(r, 1)),
    'cy5_median': lambda r: np.median(masked(r, 2)),
    'cy5_80p'   : lambda r: np.percentile(masked(r, 2), 80),
    'cy3_int': lambda r: masked(r, 1).sum(),
    'cy5_int': lambda r: masked(r, 2).sum(),
    'cy5_mean': lambda r: masked(r, 2).sum(),
    'cy5_max': lambda r: masked(r, 2).max(),
}

all_features = [
    intensity, 
    geometry,
    translocation,
    frameshift,
    viewRNA
    ]

n1_features = {
    'mean': lambda c, r: masked(r, c).mean(),
    'median': lambda c, r: np.median(masked(r, c)),
    'max': lambda c, r: masked(r, c).max(),
    'min': lambda c, r: masked(r, c).min(),
    'int': lambda c, r: masked(r, c).sum(),
	'std': lambda c, r: np.std(masked(r, c)),
	# 'edge_intensity_feature': lambda r: edge_intensity_features(r.intensity_image,r.image,mode='inner',connectivity=EDGE_CONNECTIVITY),
    'massdisplacement': lambda c, r: mass_displacement_grayscale(r.local_centroid,r.intensity_image_full[c]*r.image),
    '10thpercentile': lambda c, r: np.percentile(masked(r, c),10),
    'lowerquartile': lambda c, r: np.percentile(masked(r, c),25),
    'mad': lambda c, r: median_abs_deviation(masked(r, c),scale=1),
    'upperquartile': lambda c, r: np.percentile(masked(r, c),75),
    '90thpercentile': lambda c, r: np.percentile(masked(r, c),90),
    '95thpercentile': lambda c, r: np.percentile(masked(r, c),95),
    '99thpercentile': lambda c, r: np.percentile(masked(r, c),99),
    'meanlocalotsu': lambda c, r: r.threshold_image[c,r.image].mean(),
    'globalotsu': lambda c, r: r.global_otsu[c],
    'localotsufraction': lambda c, r: otsu_fraction(r, c),
    'globalotsufraction': lambda c, r: otsu_fraction(r, c, global_threshold=True),
    'localotsuobjectcount': lambda c, r: label(spatial_masked_otsu(r, c)).max(),
    'globalotsuobjectcount': lambda c, r: label(spatial_masked_otsu(r, c, global_threshold=True)).max(),
}

n2_features = {
    'corr': lambda c1, c2, r: correlate_channels(r, c1, c2),
    'spearmancorr': lambda c1, c2, r: spearmanr(masked(r,c1),masked(r,c2)).statistic,
    'kendalltau': lambda c1, c2, r: kendalltau(masked(r,c1),masked(r,c2)).statistic,
    'localotsuobjectcorr': lambda c1, c2, r: object_correlation(r, c1, c2),
    'globalotsuobjectcorr': lambda c1, c2, r: object_correlation(r, c1, c2, global_threshold=True),
    'lstsqslope': lambda c1, c2, r: lstsq_slope(r, c1, c2),
    'overlap': lambda c1, c2, r: overlap(r, c1, c2),
    'overlapcoeff': lambda c1, c2, r: overlap_coefficient(r, c1, c2),
    'localotsumanderscoeff': lambda c1, c2, r: manders_coefficient(r, c1, c2),
    'globalotsumanderscoeff': lambda c1, c2, r: manders_coefficient(r, c1, c2,global_threshold=True),
    'localotsufiltmanderscoeff': lambda c1, c2, r: filtered_manders_coefficient(r, c1, c2),
    'globalotsufiltmanderscoeff': lambda c1, c2, r: filtered_manders_coefficient(r, c1, c2,global_threshold=True),
    'localotsurwccoeff': lambda c1, c2, r: rwc_coefficient(r, c1, c2),
    'globalotsurwccoeff': lambda c1, c2, r: rwc_coefficient(r, c1, c2,global_threshold=True),
    'localotsuiou': lambda c1, c2, r: iou(r, c1, c2),
    'globalotsuiou': lambda c1, c2, r: iou(r, c1, c2, global_threshold=True),
    'localotsuoverlapfraction': lambda c1, c2, r: overlap_fraction(r,c1,c2),
    'globalotsuoverlapfraction': lambda c1, c2, r: overlap_fraction(r,c1,c2,global_threshold=True),
    'localotsumeancoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,np.mean),
    'globalotsumeancoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,np.mean,global_threshold=True),
    'localotsumediancoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,np.median),
    'globalotsumediancoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,np.median,global_threshold=True),
    'localotsumaxcoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,np.max),
    'globalotsumaxcoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,np.max,global_threshold=True),
    'localotsumincoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,np.min),
    'globalotsumincoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,np.min,global_threshold=True),
    'localotsuintcoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,np.sum),
    'globalotsuintcoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,np.sum,global_threshold=True),
    'localotsustdcoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,np.std),
    'globalotsustdcoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,np.std,global_threshold=True),
    'localotsumadcoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,median_abs_deviation),
    'globalotsumadcoloc': lambda c1, c2, r: otsu_statistic(r,c1,c2,median_abs_deviation,global_threshold=True),
}

def validate_features():
    """Check for duplicate definitions.
    """
    names = sum(map(list, all_features), [])
    assert len(names) == len(set(names))


def indexed_feature(name,channel_names=list()):
    """Match a parameterized feature, e.g., c0_max => max of channel 0.
    """
    n1_pat = 'c(\d+)_(.*)'
    match = re.findall(n1_pat, name)
    if len(match) == 1:
        c, key = match[0]
        key = key.replace('-','')
        if key in n1_features:
            return partial(n1_features[key], int(c))
    
    n2_pat = 'c(\d+)c(\d+)_(.*)'
    match = re.findall(n2_pat, name)
    if len(match) == 1:
        c1, c2, key = match[0]
        key = key.replace('-','')
        if key in n2_features:
            return partial(n2_features[key], int(c1), int(c2))
        
    n1_ch_pat = '([^_]+)_([^_]+)$'
    match = re.findall(n1_ch_pat, name)
    if len(match) == 1:
        c, key = match[0]
        key = key.replace('-','')
        try:
            c = channel_names.index(c)
        except:
            raise ValueError(f'Channel "{c}" specified in feature "{name}" is not present in '
                             f'the `channel_names` list: {channel_names}.')
        if key in n1_features:
            return partial(n1_features[key], int(c))
        
    n2_ch_pat = '([^_]+)_([^_]+)_([^_]+)$'
    match = re.findall(n2_ch_pat,name)
    if len(match) == 1:
        c1, c2, key = match[0]
        key = key.replace('-','')
        try:
            c1 = channel_names.index(c1)
            c2 = channel_names.index(c2)
        except:
            raise ValueError(f'Either channel "{c1}" or "{c2}" specified in feature '
                             f' "{name}" is not present in the `channel_names` list: {channel_names}.')
        if key in n2_features:
            return partial(n2_features[key], int(c1), int(c2))
        
    # not recognized
    return


def make_feature_dict(feature_names, channel_names=list()):
    """Expand to allow (1) parameterized names (e.g., c0_sum, c0c1_corr) and 
    (2) a list of [name, label] (e.g., (c0_sum, dapi_sum)).
    """
    defined_features = {}
    [defined_features.update(d) for d in all_features]

    features = {}
    for name in feature_names:
        if isinstance(name, (list, tuple)):
            name, label = name
        else:
            label = name
        try:
            name = name.replace('-','')
            features[label] = defined_features[name]
        except KeyError:
            features[label] = indexed_feature(name, channel_names=channel_names)
            if features[label] is None:
                raise ValueError(f'feature {name} not recognized')

    return features

validate_features()

features_basic = make_feature_dict(('area', 'i', 'j', 'label'))

features_geom = make_feature_dict((
    'area', 'eccentricity', 'convex-area', 'perimeter'))

features_translocation_nuclear = make_feature_dict((
	'dapi_gfp_corr', 
	'eccentricity', 'solidity',
	'dapi_median', 'dapi_mean', 'dapi_int', 'dapi_max',
	'gfp_median',  'gfp_mean',  'gfp_int',  'gfp_max',
    'area'))

features_translocation_cell = make_feature_dict((	
	'dapi_gfp_corr', 
	'eccentricity', 'solidity',
	'dapi_median', 'dapi_mean', 'dapi_int', 'dapi_max',
	'gfp_median',  'gfp_mean',  'gfp_int',  'gfp_max',
    'area'))

features_frameshift = make_feature_dict((
    'dapi_ha_corr', 
    'dapi_median', 'dapi_max', 
    'ha_median'))

features_frameshift_myc = make_feature_dict((
    'dapi_ha_corr', 'dapi_myc_corr', 
    'dapi_median', 'dapi_max', 
    'ha_median', 'myc_median'))

features_translocation_nuclear_simple = make_feature_dict((
	'dapi_gfp_corr', 
	'dapi_mean', 'dapi_max', 'gfp_mean', 'gfp_max',
    'area'))