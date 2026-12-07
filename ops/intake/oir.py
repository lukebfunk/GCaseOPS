import fire
from glob import glob
from joblib import Parallel, delayed
import numpy as np
import os
import pandas as pd
import shutil
import subprocess
import sys
import warnings

from ops.filenames import parse_filename as parse, name_file as name
from ops.utils import QuitError

warnings.filterwarnings('ignore',message='Due to an issue with JPype 0.6.0')

FILE_PATTERN_EXTRACT = [
        r'((?P<home>.*)\/)?',
        r'(?P<dataset>.*?)\/',
        r'(?:(?P<subdir>.*)\/)*',
        r'(?P<mag>[0-9]+X).',
        r'(?:(?P<cycle>[^\.]*).*?)?',
        r'_A01_',
        r'(?P<well>G[0-9]*)',
        r'(?:_0*(?P<tile>([0-9]+)))?',
        r'\.(?P<ext>.*)']

FILE_PATTERN_EXTRACT_WELLPLATE = [
        r'((?P<home>[^\/]*)\/)?',
        r'(?P<dataset>[^\/]*)?\/',
        r'(?:(?P<subdir>.*)\/)*',
        r'(?P<mag>[0-9]+[Xx])?_?',
        r'(?P<cycle>[^\.]*)',
        r'_(?P<well>[A-H][0-9]+)_',
        r'(?P<group>G[0-9]+)',
        r'(?:_0*(?P<tile>([0-9]+)))?',
        r'\.(?P<ext>.*)'
]

FILE_PATTERN_FLEX = [
        r'((?P<home>.*)\/)?',
        r'(?P<dataset>.*?)\/',
        r'(?:(?P<subdir>.*)\/)*',
        r'.*',
        r'_A01_',
        r'(?P<well>G[0-9]*)',
        r'(?:_0*(?P<tile>([0-9]+)))?',
        r'\.(?P<ext>.*)']

FILE_PATTERN_EXTRACT_ABS = ''.join(FILE_PATTERN_EXTRACT)
FILE_PATTERN_EXTRACT_REL = ''.join(FILE_PATTERN_EXTRACT[2:])
FILE_PATTERN_EXTRACT_WELLPLATE_ABS = ''.join(FILE_PATTERN_EXTRACT_WELLPLATE)
FILE_PATTERN_EXTRACT_WELLPLATE_REL = ''.join(FILE_PATTERN_EXTRACT_WELLPLATE[2:])
FILE_PATTERN_FLEX_ABS = ''.join(FILE_PATTERN_FLEX)
FILE_PATTERN_FLEX_REL = ''.join(FILE_PATTERN_FLEX[2:])

def read_stack(filename, copy=True):
    from pims import Bioformats # delayed import
    axes = list('mtzcyx')
    with Bioformats(filename) as oir:
        oir.bundle_axes = [ax for ax in axes if ax in oir.axes]
        data = np.array(oir)

    # preserve inner singleton dimensions
    while data.shape[0] == 1:
        data = np.squeeze(data, axis=(0,))

    if copy:
        data = data.copy()

    return data

def get_acquisition_grid(omp2info, well_dict):
    df_metadata = (pd.read_xml(omp2info,
                               xpath='//matl:area',
                               namespaces={'matl':"http://www.olympus.co.jp/hpf/protocol/matl/model/matl"})
                    .rename(columns={'xIndex':'x_position','yIndex':'y_position'})
                    .dropna(subset='image')
                    )
    if well_dict is None:
        df_metadata[['well','tile']] = (df_metadata
                                        .apply(lambda x: parse_filename(x['image'],wellplate=True),
                                            axis=1,result_type='expand')
                                        [['well','tile']]
                                        )
    else:
        df_metadata[['well','tile']] = (df_metadata
                                        .apply(lambda x: parse_filename(x['image'],wellplate=False),
                                            axis=1,result_type='expand')
                                        [['well','tile']]
                                        )
        df_metadata['well'] = df_metadata['well'].map(well_dict)
    return df_metadata

def parse_filename(filename,wellplate=False):
    if wellplate:
        return parse(filename,custom_patterns=[FILE_PATTERN_EXTRACT_WELLPLATE_ABS,FILE_PATTERN_EXTRACT_WELLPLATE_REL])
    else:
        return parse(filename,custom_patterns=[FILE_PATTERN_EXTRACT_ABS,FILE_PATTERN_EXTRACT_REL,FILE_PATTERN_FLEX_ABS,FILE_PATTERN_FLEX_REL])

def rename_file(in_file, well_dict=None, cycle=None, tag='sbs', mag=None, home='input',**kwargs):
    if well_dict is None:
        description = parse_filename(in_file,wellplate=True)
    else:
        description = parse_filename(in_file,wellplate=False)
        description['well']=well_dict[description['well']]
    # update values
    if cycle is None:
        description['cycle']=description['home']
    else:
        description['cycle']=cycle
    if mag is not None:
        description['mag'] = mag
    description.update(kwargs)
    description['tag']=tag
    description['dataset']=None
    description['home']=home
    description['subdir']=f'{description["mag"]}_{description["cycle"]}'
    os.makedirs(os.path.join(description.get('home',''),description['subdir']),exist_ok=True)
    return name(description), description

def organize_file(in_file, well_dict, cycle=None, tag='sbs', home='input', **kwargs):
    '''Run from inside experiment folder to put all images from c*/* folders into input/c* folders'''
    out_file, description = rename_file(in_file, well_dict, cycle=cycle, tag=tag, home=home, **kwargs)
    shutil.copy(in_file,out_file)
    print(f'Copy {in_file} to {out_file}')
    return description

def organize_file_to_tif(in_file, well_dict, cycle=None, tag='sbs', home='input', **kwargs):
    '''Run from inside experiment folder to put all images from c*/* folders into input/c* folders and convert to tif'''
    kwargs['ext'] = 'tif'
    out_file, description = rename_file(in_file, well_dict, cycle=cycle, tag=tag, home=home, **kwargs)
    while os.path.exists(out_file):
        description['tile'] = int(description['tile']) + 1
        out_file = name(description)
    subprocess.check_call(f'$HOME/bftools/bfconvert -overwrite {in_file} {out_file}', shell=True)
    print(f'Converted {in_file} to {out_file}')
    return description

def file_to_tif(in_file):
    out_file = os.path.splitext(in_file)[0]+'.tif'
    subprocess.check_call(f'$HOME/bftools/bfconvert -overwrite {in_file} {out_file}', shell=True)
    print(f'Converted {in_file} to {out_file}')


def organize_files_parallel(filenames, group_well_list=None, cycle=None, n_jobs=-2, home='input', **kwargs):
    if isinstance(filenames,str):
        filenames = [filenames]
    
    files = []
    for fn in filenames:
        files.extend(glob(fn))
    
    if group_well_list is None:
        well_dict = None
    else:
        df_wells = pd.read_csv(group_well_list).set_index('group')
        well_dict = df_wells[['well']].to_dict()['well']

    print(f'Copying {len(files)} files...')
    descriptions = Parallel(n_jobs=n_jobs)(delayed(organize_file)(f,well_dict,cycle=cycle,home=home,**kwargs) for f in files)
    pd.DataFrame(descriptions)[['well','tile','group']].drop_duplicates().to_csv(f'{home}/well_tile_list.csv',index=False)
    print('Done!')

def organize_files_to_tif_parallel(filenames, group_well_list=None, cycle=None, n_jobs=-2, home='input', **kwargs):
    if isinstance(filenames,str):
        filenames = [filenames]
    
    files = []
    for fn in filenames:
        files.extend(glob(fn))
    if group_well_list is None:
        well_dict = None
    else:
        df_wells = pd.read_csv(group_well_list).set_index('group')
        well_dict = df_wells[['well']].to_dict()['well']
    print(f'Converting {len(files)} files...')
    descriptions = Parallel(n_jobs=n_jobs)(delayed(organize_file_to_tif)(f,well_dict,cycle=cycle,home=home,**kwargs) for f in files)
    df_well_tile_list = pd.DataFrame(descriptions)[['well','tile']].drop_duplicates()

    # get tile grid positions
    omp2info = []
    for fn in filenames:
        # find omp2info files
        omp2info.extend(glob(f'{os.path.dirname(fn)}/*.omp2info'))
    if len(omp2info)>0:
        df_metadata = (pd.concat([get_acquisition_grid(o2i,well_dict) 
                                 for o2i in omp2info])
                        .drop_duplicates(subset=['well','tile'])
                        )
        df_well_tile_list = df_well_tile_list.merge(
            df_metadata[['well','tile','x_position','y_position']],
            how='left',on=['well','tile'])
    df_well_tile_list.to_csv(f'{home}/well_tile_list.csv',index=False)
    print('Done!')

def files_to_tif_parallel(filenames, n_jobs=-2):
    if isinstance(filenames,str):
        filenames = [filenames]

    files = []
    for fn in filenames:
        files.extend(glob(fn))
    
    print(f'Converting {len(files)} files...')
    Parallel(n_jobs=n_jobs)(delayed(file_to_tif)(f) for f in files)
    print('Done!')

if __name__ == '__main__':
    commands = {
        'file_to_tif': file_to_tif,
        'organize_file': organize_file,
        'organize_files_parallel': organize_files_parallel,
        'organize_file_to_tif': organize_file_to_tif,
        'organize_files_to_tif_parallel': organize_files_to_tif_parallel,
        'files_to_tif_parallel': files_to_tif_parallel
    }
    try:
        fire.Fire(commands)
    except QuitError:
        sys.exit(1)