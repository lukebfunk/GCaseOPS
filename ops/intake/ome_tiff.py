import fire
from glob import glob
from joblib import Parallel, delayed
import os
import pandas as pd
import shutil
import sys

from ops.io import read_stack as read, save_stack as save, MAGENTA, GREEN, GRAY, CYAN, RED, BLUE
from ops.filenames import parse_filename as parse, name_file as name
from ops.external.tifffile_new import read_micromanager_metadata
from ops.utils import QuitError

FILE_PATTERN_FLEX = [
        r'((?P<home>.*)\/)?',
        # r'(?P<dataset>(?P<date>[0-9]{8}).*?)\/',
        r'(?P<dataset>.*?)\/',
        # r'(?:(?P<subdir>.*)\/)*',
        r'(?:(?P<subdir>.*)\/)*',
        # r'(MAX_)?(?P<mag>[0-9]+[Xx]).',
        # r'(?:(?P<cycle>[^_\.]*).*?',
        r'.*',
        r'((?:.*MMStack)?.)?',
        r'(?P<well>[A-H][0-9]*)',
        r'(?:[_-]Site[_-](?P<site>([0-9]+)))?',
        r'(?:_Tile-(?P<tile>([0-9]+)))?',
        r'(?:\.(?P<tag>.*))*\.(?P<ext>.*)']

FILE_PATTERN_FLEX_ABS = ''.join(FILE_PATTERN_FLEX)
FILE_PATTERN_FLEX_REL = ''.join(FILE_PATTERN_FLEX[2:])

def get_positions(f):
    with open(f,'rb') as image:
        m = read_micromanager_metadata(image)

    df_positions = pd.DataFrame(
        [{'label':s['Label'],
          'x_position':s['DevicePositions'][0]['Position_um'][0],
          'y_position':s['DevicePositions'][0]['Position_um'][1]}
          for s in m['Summary']['StagePositions']])
    df_positions[['well','tile']] = (df_positions
                                .apply(lambda x: parse(x['label'],
                                            [r'(?P<well>[A-H][0-9]*)(?:[_-]Site[_-](?P<tile>([0-9]+)))']),
                                        axis=1,result_type='expand')
                                [['well','tile']]
                                )
    return df_positions

def organize_file(in_file, home='input', tag='sbs', cycle=None, mag=None, fix_axes=False, **kwargs):
    '''Run from inside experiment folder to put all images from c*/* folders into input/c* folders'''
    description = parse(in_file,custom_patterns=[FILE_PATTERN_FLEX_ABS,FILE_PATTERN_FLEX_REL])
    try:
        description['tile'] = description.pop('site')
    except KeyError:
        pass
    if mag is not None:
        description['mag'] = mag
    if cycle is not None:
        description['cycle'] = cycle
    description['home'] = home
    description['subdir'] = f'{description["mag"]}_{description["cycle"]}'
    description['dataset'] = None
    description.update(kwargs)
    out_file = name(description, tag=tag)
    if fix_axes:
        data = read(in_file, fix_axes=fix_axes)
        save(out_file,data)
        print(f'Saving {in_file} to {out_file} and fixing axis order.')
    else:
        os.makedirs(os.path.join(description.get('home',''),description['subdir']),exist_ok=True)
        shutil.copy(in_file,out_file)
        print(f'Copy {in_file} to {out_file}')
    return description

def organize_files_parallel(filenames, n_jobs=-2, home='input', **kwargs):
    if isinstance(filenames,str):
        filenames = [filenames]
    
    files = []
    for fn in filenames:
        files.extend(glob(fn))

    print(f'Copying {len(files)} files...')
    descriptions = Parallel(n_jobs=n_jobs)(delayed(organize_file)(f, home=home, **kwargs) for f in files)
    df_well_tile_list = pd.DataFrame(descriptions)[['well','tile']].drop_duplicates()

    # get tile stage positions
    basetiffs = []
    dirs = set()
    for f in files:
        # get one example tiff for each directory (corresponds to separate acquisitions)
        dir = os.path.dirname(f)
        if dir not in dirs:
            basetiffs.append(f)
        dirs |= set([dir])
    df_metadata = (pd.concat([get_positions(bt) for bt in basetiffs])
                   .drop_duplicates(subset=['well','tile'])
                   )
    df_well_tile_list = df_well_tile_list.merge(
        df_metadata[['well','tile','x_position','y_position']],
        how='left',on=['well','tile'])
    df_well_tile_list.astype({'tile':int}).to_csv(os.path.join(home,'well_tile_list.csv'),index=False)
    print('Done!')

def preprocess_image(file, zproject=True, display_ranges=None, fix_axes=False):
    image = read(file, fix_axes=fix_axes)
    if zproject:
        if image.ndim<=4:
            print('projecting on axis 0')
            preprocessed = image.max(axis=0)
        else:
            print('projecting on axis 1')
            preprocessed = image.max(axis=1)
        tag = 'project'
    else:
        preprocessed = image
        tag = 'preprocess'
    base,ext = os.path.splitext(file)
    save(f'{base}.{tag}{ext}', preprocessed, luts = (GRAY, GREEN, MAGENTA, CYAN, RED, BLUE, GRAY), display_ranges=display_ranges)

def preprocess_images_parallel(filenames, zproject=True, display_ranges=None, fix_axes=False, n_jobs=-2):
    if isinstance(filenames,str):
        filenames = [filenames]
    
    files = []
    for fn in filenames:
        files.extend(glob(fn))

    print(f'Preprocessing {len(files)} files...')
    Parallel(n_jobs=n_jobs)(delayed(preprocess_image)(f, zproject=zproject, display_ranges=display_ranges, fix_axes=fix_axes) for f in files)
    print('Done!')

if __name__ == '__main__':
    commands = {
        'organize_file': organize_file,
        'organize_files_parallel': organize_files_parallel,
        'preprocess_image': preprocess_image,
        'preprocess_images_parallel': preprocess_images_parallel
    }
    try:
        fire.Fire(commands)
    except QuitError:
        sys.exit(1)
