from functools import partial
import numpy as np
import ops.annotate
import ops.firesnake
from ops.firesnake import Snake
from ops.models import PhenotypeOnlyConfig
import ops.io
import pandas as pd

# Validate Snakemake configuration and parse as an OpsConfig instance
ops_config = PhenotypeOnlyConfig.from_snakemake_config(config)

WELLS, TILES = ops.firesnake.load_well_tile_list(ops_config.WELL_TILE_LIST,include=ops_config.INCLUDE_WELLS_TILES)

# display options for saved .tif files (view in ImageJ)
LUTS = [getattr(ops.io, x) for x in ops_config.LUTS['PH']]
DISPLAY_RANGES = list(ops_config.DISPLAY_RANGES['PH'])

# make sure more is valid
if ops_config.MODE not in {'process', 'paramsearch_segmentation'}:
    raise ValueError(f'MODE="{ops_config.MODE}" not recognized, use either "process" or "paramsearch_segmentation"')

# naming convention for input and processed files
input_files = partial(ops.firesnake.input_files,
                      magnification=ops_config.MAGNIFICATION,
                      directory=ops_config.INPUT_DIRECTORY)

input_file = partial(ops.firesnake.input_file,
                      magnification=ops_config.MAGNIFICATION,
                      directory=ops_config.INPUT_DIRECTORY)

processed_input = partial(ops.firesnake.processed_file,
                         magnification=ops_config.MAGNIFICATION,
                         directory=ops_config.PROCESS_DIRECTORY,
                         )

processed_output = partial(ops.firesnake.processed_file,
                         magnification=ops_config.MAGNIFICATION,
                         directory=ops_config.PROCESS_DIRECTORY,
                         temp_tags=ops_config.TEMP_TAGS,
                         )


rule all:
    input:
        os.path.join(ops_config.PROCESS_DIRECTORY,  'ops_configuration.json'),
        # request individual files or list of files
        [expand(processed_input(x), zip, well=WELLS, tile=TILES)
            for x in ops_config.REQUESTED_TAGS],
        [os.path.join(ops_config.PROCESS_DIRECTORY, x) for x in ops_config.REQUESTED_FILES],

rule log_configuration:
    output:
        os.path.join(ops_config.PROCESS_DIRECTORY, 'ops_configuration.json')
    run:
        import json
        with open(output[0], "w") as fp:
            json.dump(ops_config.to_dict(), fp, indent=2)

if ops_config.CONVERT_PH:
    rule convert_ph_to_tif:
        priority: -1
        input:
            input_file(ops_config.PHENOTYPE_RAW_TAG)
        output:
            input_file(ops_config.PHENOTYPE_INPUT_TAG)
        shell:
            "$HOME/bftools/bfconvert -overwrite {input} {output}"

if (ops_config.ILLUMINATION_CORRECTION.PH)&(ops_config.ILLUMINATION_CORRECTION_MODE=="well-average"):
    rule correct_PH:
        priority: -1
        input:
            input_files(
                ops_config.PHENOTYPE_INPUT_TAG,
                tiles=TILES)
        output:
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'illumination_correction', '{well}_{cycle}.ph.tif')
        threads: workflow.cores
        run:
            from ops.process import calculate_illumination_correction

            if not isinstance(ops_config.ZPROJECT.PH,bool):
                zproject = ops_config.ZPROJECT.PH[ops_config.PHENOTYPE_CYCLE.index(wildcards['cycle'])]
            else:
                zproject = ops_config.ZPROJECT.PH

            icf = calculate_illumination_correction(input,zproject=zproject,
                    zproject_method=ops_config.ZPROJECT_METHOD,threads=threads)
            ops.io.save_stack(output[0],icf, luts=LUTS, display_ranges=DISPLAY_RANGES)

    rule prepare_phenotype:
        input:
            phenotype_input = input_files(ops_config.PHENOTYPE_INPUT_TAG, ops_config.PHENOTYPE_CYCLE),
            icf_input = expand(os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'illumination_correction', '{{well}}_{cycle}.ph.tif'),cycle=ops_config.PHENOTYPE_CYCLE)
        output:
            processed_output('phenotype_processed.tif'),
        run:
            if isinstance(ops_config.ZPROJECT.PH,bool):
                zproject = [ops_config.ZPROJECT.PH,]*len(input.phenotype_input)
            else:
                zproject = ops_config.ZPROJECT.PH

            arr = []
            for ph,icf,z in zip(input.phenotype_input,input.icf_input,zproject):
                if z:
                    data_ = Snake.zproject(data=ph,method=ops_config.ZPROJECT_METHOD)
                else:
                    data_ = ops.firesnake.load_file(ph)

                arr.append(Snake.apply_illumination_correction(data=data_, correction=icf))

            if len(arr)==1:
                corrected = arr[0]
            elif len(arr)==2:
                # if multiple phenotype cycles acquired, align by DAPI (assumption first channel of second cycle is DAPI).
                # TODO: alignment of channels within phenotype cycles first, then align phenotype cycles
                # TODO: don't assume first channel of second cycle is DAPI
                corrected = Snake.align_phenotype_channels(
                    data=np.concatenate(arr),
                    target=ops_config.PHENOTYPE_DAPI_CHANNEL_INDEX,
                    source=arr[0].shape[0],
                    riders=list(range(arr[0].shape[0]+1,arr[0].shape[0]+arr[1].shape[0])),
                    mode='cross-correlation',
                    remove='source',
                    window=1.5
                )
            else:
                # TODO
                raise ValueError('Alignment of data with only 1 or 2 phenotype cycles implemented')

            if ops_config.ALIGN_PHENOTYPE_CHANNELS.MODE != "disabled":
                Snake.align_phenotype_channels(output=output,
                    data=corrected,
                    target=ops_config.ALIGN_PHENOTYPE_CHANNELS.TARGET,
                    source=ops_config.ALIGN_PHENOTYPE_CHANNELS.SOURCE,
                    riders=ops_config.ALIGN_PHENOTYPE_CHANNELS.RIDERS,
                    mode=ops_config.ALIGN_PHENOTYPE_CHANNELS.MODE,
                    offsets=ops_config.ALIGN_PHENOTYPE_CHANNELS.OFFSETS,
                    remove=ops_config.ALIGN_PHENOTYPE_CHANNELS.REMOVE,
                    luts=LUTS, display_ranges=DISPLAY_RANGES
                    )
            else:
                ops.firesnake.save_output(output[0], data=corrected, luts=LUTS, display_ranges=DISPLAY_RANGES)
                

    rule get_channel_info:
        input:
            input_file(ops_config.PHENOTYPE_INPUT_TAG),
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'illumination_correction','{well}_{cycle}.ph.tif')
        output:
            processed_output('{cycle}_channel_info.csv'),
        run:
            data = ops.firesnake.load_file(input[0])

            if isinstance(ops_config.ZPROJECT.PH,bool):
                zproject = ops_config.ZPROJECT.PH
            else:
                zproject = ops_config.ZPROJECT.PH[ops_config.PHENOTYPE_CYCLE.index(wildcards['cycle'])]

            wildcards = dict(wildcards)
            if zproject:
                data,zslices = Snake.zproject(data=data,method=ops_config.ZPROJECT_METHOD,
                                                return_zslices=True)
                wildcards.update(zslices)

            corrected = Snake.apply_illumination_correction(data=data, correction=input[1])

            if ops_config.ALIGN_PHENOTYPE_CHANNELS.MODE == 'cross-correlation':
                Snake.get_alignment_offsets(output=output,
                    data=corrected,
                    target=ops_config.ALIGN_PHENOTYPE_CHANNELS.TARGET,
                    source=ops_config.ALIGN_PHENOTYPE_CHANNELS.SOURCE,
                    wildcards=wildcards
                    )
            else:
                ops.firesnake.save_output(output[0], pd.DataFrame([wildcards]))

elif (ops_config.ILLUMINATION_CORRECTION.PH)&(ops_config.ILLUMINATION_CORRECTION_MODE=="all"):
    rule correct_PH:
        priority: -1
        input:
            input_files(
                ops_config.PHENOTYPE_INPUT_TAG,
                tiles=TILES,
                wells=WELLS
                )
        output:
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'illumination_correction', '{cycle}.ph.tif')
        threads: workflow.cores
        run:
            from ops.process import calculate_illumination_correction

            if not isinstance(ops_config.ZPROJECT.PH,bool):
                zproject = ops_config.ZPROJECT.PH[ops_config.PHENOTYPE_CYCLE.index(wildcards['cycle'])]
            else:
                zproject = ops_config.ZPROJECT.PH

            icf = calculate_illumination_correction(input,zproject=zproject,
                    zproject_method=ops_config.ZPROJECT_METHOD,threads=threads)
            ops.io.save_stack(output[0],icf, luts=LUTS, display_ranges=DISPLAY_RANGES)

    rule prepare_phenotype:
        input:
            phenotype_input = input_files(ops_config.PHENOTYPE_INPUT_TAG, ops_config.PHENOTYPE_CYCLE),
            icf_input = expand(os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'illumination_correction', '{cycle}.ph.tif'),cycle=ops_config.PHENOTYPE_CYCLE)
        output:
            processed_output('phenotype_processed.tif'),
        run:
            if isinstance(ops_config.ZPROJECT.PH,bool):
                zproject = [ops_config.ZPROJECT.PH,]*len(input.phenotype_input)
            else:
                zproject = ops_config.ZPROJECT.PH

            arr = []
            for ph,icf,z in zip(input.phenotype_input,input.icf_input,zproject):
                if z:
                    data_ = Snake.zproject(data=ph,method=ops_config.ZPROJECT_METHOD)
                else:
                    data_ = ops.firesnake.load_file(ph)

                arr.append(Snake.apply_illumination_correction(data=data_, correction=icf))

            if len(arr)==1:
                corrected = arr[0]
            elif len(arr)==2:
                # if multiple phenotype cycles acquired, align by DAPI (assumption first channel of second cycle is DAPI).
                # TODO: alignment of channels within phenotype cycles first, then align phenotype cycles
                # TODO: don't assume first channel of second cycle is DAPI
                corrected = Snake.align_phenotype_channels(
                    data=np.concatenate(arr),
                    target=ops_config.PHENOTYPE_DAPI_CHANNEL_INDEX,
                    source=arr[0].shape[0],
                    riders=list(range(arr[0].shape[0]+1,arr[0].shape[0]+arr[1].shape[0])),
                    mode='cross-correlation',
                    remove='source',
                    window=1.5
                )
            else:
                # TODO
                raise ValueError('Alignment of data with only 1 or 2 phenotype cycles implemented')

            if ops_config.ALIGN_PHENOTYPE_CHANNELS.MODE != "disabled":
                Snake.align_phenotype_channels(output=output,
                    data=corrected,
                    target=ops_config.ALIGN_PHENOTYPE_CHANNELS.TARGET,
                    source=ops_config.ALIGN_PHENOTYPE_CHANNELS.SOURCE,
                    riders=ops_config.ALIGN_PHENOTYPE_CHANNELS.RIDERS,
                    mode=ops_config.ALIGN_PHENOTYPE_CHANNELS.MODE,
                    offsets=ops_config.ALIGN_PHENOTYPE_CHANNELS.OFFSETS,
                    remove=ops_config.ALIGN_PHENOTYPE_CHANNELS.REMOVE,
                    luts=LUTS, display_ranges=DISPLAY_RANGES
                    )
            else:
                ops.firesnake.save_output(output[0], data=corrected, luts=LUTS, display_ranges=DISPLAY_RANGES)
                

    rule get_channel_info:
        input:
            input_file(ops_config.PHENOTYPE_INPUT_TAG),
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'illumination_correction','{cycle}.ph.tif')
        output:
            processed_output('{cycle}_channel_info.csv'),
        run:
            data = ops.firesnake.load_file(input[0])

            if isinstance(ops_config.ZPROJECT.PH,bool):
                zproject = ops_config.ZPROJECT.PH
            else:
                zproject = ops_config.ZPROJECT.PH[ops_config.PHENOTYPE_CYCLE.index(wildcards['cycle'])]

            wildcards = dict(wildcards)
            if zproject:
                data,zslices = Snake.zproject(data=data,method=ops_config.ZPROJECT_METHOD,
                                                return_zslices=True)
                wildcards.update(zslices)

            corrected = Snake.apply_illumination_correction(data=data, correction=input[1])

            if ops_config.ALIGN_PHENOTYPE_CHANNELS.MODE == 'cross-correlation':
                Snake.get_alignment_offsets(output=output,
                    data=corrected,
                    target=ops_config.ALIGN_PHENOTYPE_CHANNELS.TARGET,
                    source=ops_config.ALIGN_PHENOTYPE_CHANNELS.SOURCE,
                    wildcards=wildcards
                    )
            else:
                ops.firesnake.save_output(output[0], pd.DataFrame([wildcards]))

else:
    rule prepare_phenotype:
        input:
            input_files(ops_config.PHENOTYPE_INPUT_TAG, ops_config.PHENOTYPE_CYCLE),
        output:
            processed_output('phenotype_processed.tif')
        run:
            if isinstance(ops_config.ZPROJECT.PH,bool):
                zproject = [ops_config.ZPROJECT.PH,]*len(input)
            else:
                zproject = ops_config.ZPROJECT.PH

            arr = []
            for ph,z in zip(input,zproject):
                if z:
                    arr.append(Snake.zproject(data=ph,method=ops_config.ZPROJECT_METHOD))
                else:
                    arr.append(ops.firesnake.load_file(ph))

            if len(arr)==1:
                data = arr[0]
            elif len(arr)==2:
                # if multiple phenotype cycles acquired, align by DAPI (assumption first channel of second cycle is DAPI).
                # TODO: alignment of channels within phenotype cycles first, then align phenotype cycles
                # TODO: don't assume first channel of second cycle is DAPI
                data = Snake.align_phenotype_channels(
                    data=np.concatenate(arr),
                    target=ops_config.PHENOTYPE_DAPI_CHANNEL_INDEX,
                    source=arr[0].shape[0],
                    riders=list(range(arr[0].shape[0]+1,arr[0].shape[0]+arr[1].shape[0])),
                    mode='cross-correlation',
                    remove='source',
                    window=1.5
                )
            else:
                # TODO
                raise ValueError('Alignment of data with only 1 or 2 phenotype cycles implemented')

            if ops_config.ALIGN_PHENOTYPE_CHANNELS.MODE != "disabled":
                Snake.align_phenotype_channels(output=output,
                    data=data,
                    target=ops_config.ALIGN_PHENOTYPE_CHANNELS.TARGET,
                    source=ops_config.ALIGN_PHENOTYPE_CHANNELS.SOURCE,
                    riders=ops_config.ALIGN_PHENOTYPE_CHANNELS.RIDERS,
                    mode=ops_config.ALIGN_PHENOTYPE_CHANNELS.MODE,
                    offsets=ops_config.ALIGN_PHENOTYPE_CHANNELS.OFFSETS,
                    remove=ops_config.ALIGN_PHENOTYPE_CHANNELS.REMOVE,
                    luts=LUTS, display_ranges=DISPLAY_RANGES
                    )
            else:
                ops.firesnake.save_output(output[0], data, luts=LUTS, display_ranges=DISPLAY_RANGES)
    
    rule get_channel_info:
        input:
            input_file(ops_config.PHENOTYPE_INPUT_TAG),
        output:
            processed_output('{cycle}_channel_info.csv'),
        run:           
            data = ops.firesnake.load_file(input[0])
            
            if isinstance(ops_config.ZPROJECT.PH,bool):
                zproject = ops_config.ZPROJECT.PH
            else:
                zproject = ops_config.ZPROJECT.PH[ops_config.PHENOTYPE_CYCLE.index(wildcards['cycle'])]

            wildcards = dict(wildcards)
            if zproject:
                data,zslices = Snake.zproject(data=data,method=ops_config.ZPROJECT_METHOD,
                                                return_zslices=True)
                wildcards.update(zslices)

            if ops_config.ALIGN_PHENOTYPE_CHANNELS.MODE=='cross-correlation':
                Snake.get_alignment_offsets(output=output,
                    data=data,
                    target=ops_config.ALIGN_PHENOTYPE_CHANNELS.TARGET,
                    source=ops_config.ALIGN_PHENOTYPE_CHANNELS.SOURCE,
                    wildcards=wildcards
                    )
            else:
                ops.firesnake.save_output(output[0], pd.DataFrame([wildcards]))

rule summarize_channel_info:
    input:
        expand(expand(processed_input('{{cycle}}_channel_info.csv'), zip, well=WELLS, tile=TILES), cycle=ops_config.PHENOTYPE_CYCLE)
    output:
        os.path.join(ops_config.PROCESS_DIRECTORY, 'tables', 'ph_channel_info.csv')
    run:
        Snake.concat_tables(output=output, tables=input)

rule segment:
    input:
        processed_input('phenotype_processed.tif'),
    output:
        processed_output('nuclei.tif'),
        processed_output('cells.tif'),
    threads: 5
    run:
        if ops_config.SEGMENT_METHOD == 'cell_2019':
            Snake.segment_cell_2019(
                output=output, 
                data=input[0],
                nuclei_threshold=ops_config.THRESHOLD_DAPI,
                nuclei_area_min=ops_config.NUCLEUS_AREA[0],
                nuclei_area_max=ops_config.NUCLEUS_AREA[1],
                cell_threshold=ops_config.THRESHOLD_CELL,
                compress=1
            )
        elif ops_config.SEGMENT_METHOD == 'cellpose':
            Snake.segment_cellpose(
                output=output, 
                data=input[0], 
                dapi_index=ops_config.PHENOTYPE_DAPI_CHANNEL_INDEX, 
                cyto_index=ops_config.CELLPOSE.CYTO_CHANNEL,
                nucleus_diameter=ops_config.CELLPOSE.NUCLEUS_DIAMETER,
                cyto_diameter=ops_config.CELLPOSE.CYTO_DIAMETER,
                nuclei=ops_config.CELLPOSE.NUCLEI,
                cells=ops_config.CELLPOSE.CELLS,
                floor_threshold=ops_config.CELLPOSE.FLOOR_THRESHOLD,
                bottom_percentile=ops_config.CELLPOSE.BOTTOM_PERCENTILE,
                reconcile=ops_config.CELLPOSE.RECONCILE,
                # empty dict default converts to list
                nuclei_eval_kwargs=ops_config.CELLPOSE.NUCLEI_EVAL_KWARGS,
                cyto_eval_kwargs=ops_config.CELLPOSE.CYTO_EVAL_KWARGS,
                compress=1
                )

rule prepare_cellpose:
    input:
        processed_input('phenotype_processed.tif'),
    output:
        processed_output('cellpose_input.png')
    run:
        luts = ops.io.RED, ops.io.GREEN, ops.io.BLUE
        Snake.prepare_cellpose(
            output=output,
            data=input[0],
            dapi_index=ops_config.PHENOTYPE_DAPI_CHANNEL_INDEX,
            cyto_index=ops_config.CELLPOSE.CYTO_CHANNEL,
            floor_threshold=ops_config.CELLPOSE.FLOOR_THRESHOLD,
            bottom_percentile=ops_config.CELLPOSE.BOTTOM_PERCENTILE,
            luts=luts)

rule estimate_cellpose_diameters:
    input:
        processed_input('cellpose_input.png')
    output:
        processed_output('cellpose_diameters.csv')
    run:
        Snake.estimate_cellpose_diameters(output=output,data=input[0],wildcards=wildcards)

rule summarize_cellpose_diameters:
    input:
        expand(processed_input('cellpose_diameters.csv'), zip, well=WELLS, tile=TILES)
    output:
        os.path.join(ops_config.PROCESS_DIRECTORY, 'tables', 'cellpose_diameters.csv')
    run:
        Snake.concat_tables(output=output, tables=input)

if not ops_config.LOCAL_OTSU_FEATURES:
    rule extract_phenotypes:
        input:
            processed_input('phenotype_processed.tif'),
            processed_input('cells.tif'),
            processed_input('nuclei.tif'),
        output:
            processed_output('phenotype.csv')
        run:
            Snake.extract_named_cell_nucleus_features(output=output, data=input[0],
                cells=input[1], nuclei=input[2],
                nucleus_features=ops_config.NUCLEUS_PHENOTYPE_FEATURES,
                cell_features=ops_config.CELL_PHENOTYPE_FEATURES,
                autoscale=ops_config.AUTOSCALE_PHENOTYPE,
                wildcards=wildcards,
                channel_names=ops_config.PHENOTYPE_CHANNEL_NAMES
                )

elif ops_config.LOCAL_OTSU_MODE=="tile":
    rule mask_local_otsu:
        input:
            processed_input('phenotype_processed.tif')
        output:
            processed_output('local_otsu.tif')
        run:
            Snake.mask_local_otsu(output=output,data=input[0],return_thresholded=False)

    rule extract_phenotypes:
        input:
            processed_input('phenotype_processed.tif'),
            processed_input('cells.tif'),
            processed_input('nuclei.tif'),
            processed_input('local_otsu.tif')
        output:
            processed_output('phenotype.csv')
        run:
            Snake.extract_named_cell_nucleus_features(output=output, data=input[0],
                cells=input[1], nuclei=input[2],
                nucleus_features=ops_config.NUCLEUS_PHENOTYPE_FEATURES,
                cell_features=ops_config.CELL_PHENOTYPE_FEATURES,
                autoscale=ops_config.AUTOSCALE_PHENOTYPE,
                wildcards=wildcards,
                threshold_image=input[3],
                channel_names=ops_config.PHENOTYPE_CHANNEL_NAMES
                )

elif ops_config.LOCAL_OTSU_MODE=="well-average":
    rule mean_local_otsu:
        input:
            ops.firesnake.processed_files(
                'phenotype_processed.tif',
                directory=ops_config.PROCESS_DIRECTORY,
                magnification=ops_config.MAGNIFICATION,
                tiles=TILES)
        output:
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'mean_local_otsu','{well}.ph.tif')
        threads: workflow.cores
        run:
            from ops.process import calculate_mean_local_otsu
            local_otsu = calculate_mean_local_otsu(input,threads=threads)
            ops.firesnake.save_output(output[0],local_otsu)

    rule extract_phenotypes:
        input:
            processed_input('phenotype_processed.tif'),
            processed_input('cells.tif'),
            processed_input('nuclei.tif'),
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'mean_local_otsu','{well}.ph.tif')
        output:
            processed_output('phenotype.csv')
        run:
            Snake.extract_named_cell_nucleus_features(output=output, data=input[0],
                cells=input[1], nuclei=input[2],
                nucleus_features=ops_config.NUCLEUS_PHENOTYPE_FEATURES,
                cell_features=ops_config.CELL_PHENOTYPE_FEATURES,
                autoscale=ops_config.AUTOSCALE_PHENOTYPE,
                wildcards=wildcards,
                threshold_image=input[3],
                channel_names=ops_config.PHENOTYPE_CHANNEL_NAMES
                )

elif ops_config.LOCAL_OTSU_MODE=="all-average":
    rule mean_local_otsu:
        input:
            ops.firesnake.processed_files(
                'phenotype_processed.tif',
                directory=ops_config.PROCESS_DIRECTORY,
                magnification=ops_config.MAGNIFICATION,
                tiles=TILES,
                wells=WELLS)
        output:
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'mean_local_otsu','ph.tif')
        threads: workflow.cores
        run:
            from ops.process import calculate_mean_local_otsu
            local_otsu = calculate_mean_local_otsu(input,threads=threads)
            ops.firesnake.save_output(output[0],local_otsu)

    rule extract_phenotypes:
        input:
            processed_input('phenotype_processed.tif'),
            processed_input('cells.tif'),
            processed_input('nuclei.tif'),
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'mean_local_otsu','ph.tif')
        output:
            processed_output('phenotype.csv')
        run:
            Snake.extract_named_cell_nucleus_features(output=output, data=input[0],
                cells=input[1], nuclei=input[2],
                nucleus_features=ops_config.NUCLEUS_PHENOTYPE_FEATURES,
                cell_features=ops_config.CELL_PHENOTYPE_FEATURES,
                autoscale=ops_config.AUTOSCALE_PHENOTYPE,
                wildcards=wildcards,
                threshold_image=input[3],
                channel_names=ops_config.PHENOTYPE_CHANNEL_NAMES
                )

elif ops_config.LOCAL_OTSU_MODE=="label_well-average":
    rule mean_local_otsu:
        input:
            data = ops.firesnake.processed_files(
                'phenotype_processed.tif',
                directory=ops_config.PROCESS_DIRECTORY,
                magnification=ops_config.MAGNIFICATION,
                tiles=TILES),
            labels = ops.firesnake.processed_files(
                'cells.tif',
                directory=ops_config.PROCESS_DIRECTORY,
                magnification=ops_config.MAGNIFICATION,
                tiles=TILES)
        output:
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'mean_local_otsu','{well}.ph.tif')
        threads: workflow.cores
        run:
            from ops.process import calculate_mean_label_otsu
            local_otsu = calculate_mean_label_otsu(
                files=input.data,
                labels=input.labels,
                smooth=ops_config.CELLPOSE.CYTO_DIAMETER/2,
                threads=threads)
            ops.firesnake.save_output(output[0],local_otsu)

    rule extract_phenotypes:
        input:
            processed_input('phenotype_processed.tif'),
            processed_input('cells.tif'),
            processed_input('nuclei.tif'),
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'mean_local_otsu','{well}.ph.tif')
        output:
            processed_output('phenotype.csv')
        benchmark:
            ops.firesnake.processed_file(
                'extract_phenotypes.log',directory='logs',magnification=ops_config.MAGNIFICATION
            )
        run:
            Snake.extract_named_cell_nucleus_features(output=output, data=input[0],
                cells=input[1], nuclei=input[2],
                nucleus_features=ops_config.NUCLEUS_PHENOTYPE_FEATURES,
                cell_features=ops_config.CELL_PHENOTYPE_FEATURES,
                autoscale=ops_config.AUTOSCALE_PHENOTYPE,
                wildcards=wildcards,
                threshold_image=input[3],
                channel_names=ops_config.PHENOTYPE_CHANNEL_NAMES
                )

elif ops_config.LOCAL_OTSU_MODE=="label_all-average":
    rule mean_local_otsu:
        input:
            data = ops.firesnake.processed_files(
                'phenotype_processed.tif',
                directory=ops_config.PROCESS_DIRECTORY,
                magnification=ops_config.MAGNIFICATION,
                tiles=TILES,
                wells=WELLS),
            labels = ops.firesnake.processed_files(
                'cells.tif',
                directory=ops_config.PROCESS_DIRECTORY,
                magnification=ops_config.MAGNIFICATION,
                tiles=TILES,
                wells=WELLS)
        output:
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'mean_local_otsu','ph.tif')
        threads: workflow.cores
        run:
            from ops.process import calculate_mean_label_otsu
            local_otsu = calculate_mean_label_otsu(
                files=input.data,
                labels=input.labels,
                smooth=ops_config.CELLPOSE.CYTO_DIAMETER/2,
                threads=threads)
            ops.firesnake.save_output(output[0],local_otsu)

    rule extract_phenotypes:
        input:
            processed_input('phenotype_processed.tif'),
            processed_input('cells.tif'),
            processed_input('nuclei.tif'),
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'mean_local_otsu','ph.tif')
        output:
            processed_output('phenotype.csv')
        benchmark:
            ops.firesnake.processed_file(
                'extract_phenotypes.log',directory='logs',magnification=ops_config.MAGNIFICATION
            )
        run:
            Snake.extract_named_cell_nucleus_features(output=output, data=input[0],
                cells=input[1], nuclei=input[2],
                nucleus_features=ops_config.NUCLEUS_PHENOTYPE_FEATURES,
                cell_features=ops_config.CELL_PHENOTYPE_FEATURES,
                autoscale=ops_config.AUTOSCALE_PHENOTYPE,
                wildcards=wildcards,
                threshold_image=input[3],
                channel_names=ops_config.PHENOTYPE_CHANNEL_NAMES
                )


rule annotate_segment:
    input:
        processed_input('phenotype_processed.tif'),
        processed_input('nuclei.tif'),
        processed_input('cells.tif'),
    output:
        processed_output('annotate_segment.tif'),
    run:
        luts = LUTS + [ops.io.GRAY]
        display_ranges = DISPLAY_RANGES + [[0, 1]]
        Snake.annotate_segment(output=output, data=input[0], nuclei=input[1],
            cells=input[2], luts=luts, compress=1, display_ranges=display_ranges)

if ops_config.MODE == 'paramsearch_segmentation':
    rule segment_nuclei_paramsearch:
        input:
            processed_input('phenotype_processed.tif')
        output:
            processed_output(f'nuclei.{ops_config.PARAMSPACES.NUCLEI_SEGMENTATION.wildcard_pattern}.tif')
        params:
            nuclei_segmentation = ops_config.PARAMSPACES.NUCLEI_SEGMENTATION.instance
        run:
            Snake.segment_nuclei(output=output, data=input[0],
                threshold=params.nuclei_segmentation['THRESHOLD_DAPI'],
                area_min=params.nuclei_segmentation['NUCLEUS_AREA_MIN'],
                area_max=params.nuclei_segmentation['NUCLEUS_AREA_MAX'])

    rule segment_cells_paramsearch:
        input:
            processed_input('phenotype_processed.tif'),
            processed_input(f'nuclei.{ops_config.PARAMSPACES.NUCLEI_SEGMENTATION.wildcard_pattern}.tif')
        output:
            processed_output(f'cells.{ops_config.PARAMSPACES.NUCLEI_SEGMENTATION.wildcard_pattern}.{ops_config.PARAMSPACES.CELL_SEGMENTATION.wildcard_pattern}.tif')
        params:
            cell_segmentation = ops_config.PARAMSPACES.CELL_SEGMENTATION.instance
        run:
            Snake.segment_cells(output=output,
                data=input[0], nuclei=input[1], threshold=params.cell_segmentation['THRESHOLD_CELL'][0])

    rule segment_paramsearch_summary:
        input:
            data = processed_input('phenotype_processed.tif'),
            segmentations = [processed_input(f'nuclei.{ops_config.PARAMSPACES.NUCLEI_SEGMENTATION.wildcard_pattern}.tif')]+
            [processed_input(f'cells.{ops_config.PARAMSPACES.NUCLEI_SEGMENTATION.wildcard_pattern}.'
                f'{cell_segmentation_instance}.tif')
                for cell_segmentation_instance in ops_config.PARAMSPACES.CELL_SEGMENTATION.instance_patterns
                ]
        output:
            processed_output(f'segmentation_summary.{ops_config.PARAMSPACES.NUCLEI_SEGMENTATION.wildcard_pattern}.'
                f'{"_".join(ops_config.PARAMSPACES.CELL_SEGMENTATION.instance_patterns)}.tif')
        run:
            Snake.summarize_paramsearch_segmentation(output=output,data=input.data[0],segmentations=input.segmentations,
                luts=LUTS[:2]+[ops.io.GLASBEY,]*len(input.segmentations)
                )

rule get_ph_info:
    input: 
        processed_input('cells.tif')
    output:
        processed_output('ph_info.csv')
    run:
        Snake.extract_phenotype_minimal(output=output, 
            data_phenotype=input[0], nuclei=input[0], wildcards=wildcards)

rule summarize_ph_info:
    input:
        expand(processed_input('ph_info.csv'), zip, well=WELLS, tile=TILES)
    output:
        os.path.join(ops_config.PROCESS_DIRECTORY, 'tables', 'ph_info.csv')
    run:
        Snake.concat_tables(output=output, tables=input)

rule summarize_ph:
    input:
        expand(processed_input('phenotype.csv'),zip, well=WELLS, tile=TILES)
    output:
        os.path.join(ops_config.PROCESS_DIRECTORY, 'tables', 'phenotype.csv')
    run:
        Snake.concat_tables(output=output, tables=input)
