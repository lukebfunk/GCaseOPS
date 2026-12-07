import os
from functools import partial
import numpy as np
import ops.annotate
import ops.firesnake
from ops.firesnake import Snake
from ops.models import OpsConfig, ListLike
import ops.io
import pandas as pd

# Validate Snakemake configuration and parse as an OpsConfig instance
ops_config = OpsConfig.from_snakemake_config(config)

WELLS, TILES = ops.firesnake.load_well_tile_list(ops_config.WELL_TILE_LIST,include=ops_config.INCLUDE_WELLS_TILES)

SBS_CYCLES = [ops_config.SBS_CYCLE_FORMAT.format(cycle=x) for x in ops_config.SBS_CYCLES]

# display options for saved .tif files (view in ImageJ)
channels = ('DAPI',) + tuple(f'SBS_{base}' for base in ops_config.BASES)
LUTS = [getattr(ops.io, ops_config.LUTS[x]) for x in channels]
LUTS_PH = [getattr(ops.io, x) for x in ops_config.LUTS['PH']]
GRMC = ops.annotate.build_discrete_lut([(0,0,0)]+[np.array(l[255::256])/255 for l in LUTS[1:]])
DISPLAY_RANGES = [ops_config.DISPLAY_RANGES[x] for x in channels]

if len(LUTS) != len([k for k in ops_config.LUTS.keys() if k != 'PH']):
    LUTS = []
    for ch,lut in ops_config.LUTS.items():
        if ch!="PH":
            LUTS.append(getattr(ops.io,lut))

if len(DISPLAY_RANGES) != len([k for k in ops_config.DISPLAY_RANGES.keys() if k != 'PH']):
    DISPLAY_RANGES = []
    for ch,dr in ops_config.DISPLAY_RANGES.items():
        if ch!="PH":
            DISPLAY_RANGES.append(dr)

# naming convention for input and processed files
input_files = partial(
    ops.firesnake.input_files,
    magnification=ops_config.MAGNIFICATION,
    directory=ops_config.INPUT_DIRECTORY,
)

input_file = partial(
    ops.firesnake.input_file,
    magnification=ops_config.MAGNIFICATION,
    directory=ops_config.INPUT_DIRECTORY,
)

processed_input = partial(
    ops.firesnake.processed_file,
    magnification=ops_config.MAGNIFICATION,
    directory=ops_config.PROCESS_DIRECTORY,
)

processed_output = partial(
    ops.firesnake.processed_file,
    magnification=ops_config.MAGNIFICATION,
    directory=ops_config.PROCESS_DIRECTORY,
    temp_tags=ops_config.TEMP_TAGS,
)

rule all:
    input:
        os.path.join(ops_config.PROCESS_DIRECTORY, 'ops_configuration.json'),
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

if ops_config.CONVERT_SBS:
    rule convert_sbs_to_tif:
        priority: -1
        input:
            input_file(ops_config.SBS_RAW_TAG)
        output:
            input_file(ops_config.SBS_INPUT_TAG)
        shell:
            "$HOME/bftools/bfconvert -overwrite {input} {output}"

if ops_config.CONVERT_PH:
    rule convert_ph_to_tif:
        priority: -1
        input:
            input_file(ops_config.PHENOTYPE_RAW_TAG)
        output:
            input_file(ops_config.PHENOTYPE_INPUT_TAG)
        shell:
            "$HOME/bftools/bfconvert -overwrite {input} {output}"

if ops_config.ILLUMINATION_CORRECTION.SBS:
    rule calculate_SBS_correction:
        priority: -1
        input:
            input_files(ops_config.SBS_INPUT_TAG, cycles=SBS_CYCLES, tiles=TILES)
        output:
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'illumination_correction', '{well}.sbs.tif')
        threads: workflow.cores
        run:
            from ops.process import calculate_illumination_correction
            icf = calculate_illumination_correction(
                input,
                zproject=ops_config.ZPROJECT.SBS,
                zproject_method=ops_config.ZPROJECT_METHOD,
                threads=threads
            )
            ops.io.save_stack(output[0], icf)

    rule align_SBS:
        priority: -1
        input:
            input_files(ops_config.SBS_INPUT_TAG, SBS_CYCLES),
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'illumination_correction', '{well}.sbs.tif')
        output:
            processed_output('aligned.tif'),
            processed_output('aligned.csv')
        run:
            Snake.align_SBS(
                output=output,
                data=input[:-1],
                correction=input[-1],
                method=ops_config.SBS_ALIGN_METHOD,
                normalization_percentile=ops_config.SBS_ALIGN_NORMALIZATION_PERCENTILE,
                align_within_cycles=ops_config.ALIGN_WITHIN_CYCLES,
                align_channels=slice(*ops_config.SBS_ALIGN_CHANNELS),
                keep_trailing=ops_config.KEEP_TRAILING,
                zproject=ops_config.ZPROJECT.SBS,
                zproject_method=ops_config.ZPROJECT_METHOD,
                remove_channels=ops_config.REMOVE_CHANNELS_ALIGN,
                return_offsets=True,
                wildcards=wildcards,
                display_ranges=DISPLAY_RANGES,
                luts=LUTS)

else:
    rule align_SBS:
        priority: -1
        input:
            input_files(ops_config.SBS_INPUT_TAG, SBS_CYCLES)
        output:
            processed_output('aligned.tif'),
            processed_output('aligned.csv')
        run:
            Snake.align_SBS(
                output=output,
                data=input,
                method=ops_config.SBS_ALIGN_METHOD,
                normalization_percentile=ops_config.SBS_ALIGN_NORMALIZATION_PERCENTILE,
                align_within_cycles=ops_config.ALIGN_WITHIN_CYCLES,
                align_channels=slice(*ops_config.SBS_ALIGN_CHANNELS),
                keep_trailing=ops_config.KEEP_TRAILING,
                zproject=ops_config.ZPROJECT.SBS,
                zproject_method=ops_config.ZPROJECT_METHOD,
                remove_channels=ops_config.REMOVE_CHANNELS_ALIGN,
                return_offsets=True,
                wildcards=wildcards,
                display_ranges=DISPLAY_RANGES,
                luts=LUTS)

if ops_config.ILLUMINATION_CORRECTION.PH:
    rule calculate_PH_correction:
        priority: -1
        input:
            input_files(
                ops_config.PHENOTYPE_INPUT_TAG,
                tiles=TILES
            )
        output:
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'illumination_correction', '{well}_{cycle}.ph.tif')
        threads: workflow.cores
        run:
            from ops.process import calculate_illumination_correction

            if not isinstance(ops_config.ZPROJECT.PH,bool):
                zproject = ops_config.ZPROJECT.PH[ops_config.PHENOTYPE_CYCLE.index(wildcards['cycle'])]
            else:
                zproject = ops_config.ZPROJECT.PH

            icf = calculate_illumination_correction(
                input,
                zproject=zproject,
                zproject_method=ops_config.ZPROJECT_METHOD,
                threads=threads
            )
            ops.io.save_stack(output[0],icf)

    rule align_prepare_phenotype:
        input:
            sbs_input = input_files(ops_config.SBS_INPUT_TAG, SBS_CYCLES[0]),
            phenotype_input = input_files(ops_config.PHENOTYPE_INPUT_TAG, ops_config.PHENOTYPE_CYCLE),
            icf_input = expand(os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'illumination_correction', '{{well}}_{cycle}.ph.tif'),cycle=ops_config.PHENOTYPE_CYCLE)
        output:
            processed_output('phenotype_aligned.tif'),
            processed_output('phenotype_aligned.csv')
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
                    data_ = ops.firesnake.loadfile(ph)

                arr.append(Snake.apply_illumination_correction(data=data_, correction=icf))
            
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
                corrected = Snake.align_phenotype_channels(
                    data=corrected,
                    target=ops_config.ALIGN_PHENOTYPE_CHANNELS.TARGET,
                    source=ops_config.ALIGN_PHENOTYPE_CHANNELS.SOURCE,
                    riders=ops_config.ALIGN_PHENOTYPE_CHANNELS.RIDERS,
                    mode=ops_config.ALIGN_PHENOTYPE_CHANNELS.MODE,
                    offsets=ops_config.ALIGN_PHENOTYPE_CHANNELS.OFFSETS,
                    remove=ops_config.ALIGN_PHENOTYPE_CHANNELS.REMOVE
                    )
            
            Snake.align_by_DAPI(
                output=output, data_1=input.sbs_input, data_2=corrected,
                channel_index_2=ops_config.PHENOTYPE_DAPI_CHANNEL_INDEX,
                autoscale=ops_config.AUTOSCALE_PHENOTYPE,
                return_offset=True,
                wildcards=wildcards,
                display_ranges=ops_config.DISPLAY_RANGES['PH'],
                luts=LUTS_PH
            )
        
    rule get_ph_channel_info:
        input:
            input_files(ops_config.PHENOTYPE_INPUT_TAG),
            os.path.join(ops_config.PROCESS_DIRECTORY, 'images', 'illumination_correction','{well}_{cycle}.ph.tif')
        output:
            processed_output('{cycle}_channel_info.csv'),
        run:
            if isinstance(ops_config.ZPROJECT.PH,bool):
                zproject = ops_config.ZPROJECT.PH
            else:
                zproject = ops_config.ZPROJECT.PH[ops_config.PHENOTYPE_CYCLE.index(wildcards['cycle'])]
            
            wildcards = dict(wildcards)
            if zproject:
                data,zslices = Snake.zproject(data=input[0],method=ops_config.ZPROJECT_METHOD,
                                                return_zslices=True)
                wildcards.update(zslices)
            else:
                data = ops.firesnake.load_file(input[0])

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
    rule align_prepare_phenotype:
        input:
            sbs_input = input_files(ops_config.SBS_INPUT_TAG, SBS_CYCLES[0]),
            phenotype_input = input_files(ops_config.PHENOTYPE_INPUT_TAG, ops_config.PHENOTYPE_CYCLE),
        output:
            processed_output('phenotype_aligned.tif'),
            processed_output('phenotype_aligned.csv')
        run:
            if isinstance(ops_config.ZPROJECT.PH,bool):
                zproject = [ops_config.ZPROJECT.PH,]*len(input.phenotype_input)
            else:
                zproject = ops_config.ZPROJECT.PH

            arr = []
            for ph,z in zip(input.phenotype_input,zproject):
                if z:
                    arr.append(Snake.zproject(data=ph,method=ops_config.ZPROJECT_METHOD))
                else:
                    arr.append(ops.firesnake.load_file(ph))

            if ops_config.ZPROJECT.SBS:
                sbs_data = Snake.zproject(data=input.sbs_input[0],method=ops_config.ZPROJECT_METHOD)
            else:
                sbs_data = ops.firesnake.load_file(input.sbs_input)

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
                data = Snake.align_phenotype_channels(
                    data=data,
                    target=ops_config.ALIGN_PHENOTYPE_CHANNELS.TARGET,
                    source=ops_config.ALIGN_PHENOTYPE_CHANNELS.SOURCE,
                    riders=ops_config.ALIGN_PHENOTYPE_CHANNELS.RIDERS,
                    mode=ops_config.ALIGN_PHENOTYPE_CHANNELS.MODE,
                    offsets=ops_config.ALIGN_PHENOTYPE_CHANNELS.OFFSETS,
                    remove=ops_config.ALIGN_PHENOTYPE_CHANNELS.REMOVE
                    )
            
            Snake.align_by_DAPI(
                output=output, data_1=sbs_data, data_2=data,
                channel_index_2=ops_config.PHENOTYPE_DAPI_CHANNEL_INDEX,
                autoscale=ops_config.AUTOSCALE_PHENOTYPE,
                return_offset=True,
                wildcards=wildcards,
                display_ranges=ops_config.DISPLAY_RANGES['PH'],
                luts=LUTS_PH
            )

    rule get_ph_channel_info:
        input:
            input_file(ops_config.PHENOTYPE_INPUT_TAG),
        output:
            processed_output('{cycle}_channel_info.csv'),
        run:
            if isinstance(ops_config.ZPROJECT.PH,bool):
                zproject = ops_config.ZPROJECT.PH
            else:
                zproject = ops_config.ZPROJECT.PH[ops_config.PHENOTYPE_CYCLE.index(wildcards['cycle'])]

            wildcards = dict(wildcards)
            if zproject:
                data,zslices = Snake.zproject(data=input[0],method=ops_config.ZPROJECT_METHOD,
                                                return_zslices=True)
                wildcards.update(zslices)
            else:
                data = ops.firesnake.load_file(input[0])

            if ops_config.ALIGN_PHENOTYPE_CHANNELS.MODE=='cross-correlation':
                Snake.get_alignment_offsets(output=output,
                    data=data,
                    target=ops_config.ALIGN_PHENOTYPE_CHANNELS.TARGET,
                    source=ops_config.ALIGN_PHENOTYPE_CHANNELS.SOURCE,
                    wildcards=wildcards
                    )
            else:
                ops.firesnake.save_output(output[0], pd.DataFrame([wildcards]))

rule align_timelapse_ph:
    input:
        input_files(ops_config.PHENOTYPE_INPUT_TAG, ops_config.PHENOTYPE_CYCLE)
    output:
        processed_output('phenotype_timelapse_aligned.tif')
    run:
        Snake.align_stage_drift(output=output,data=input[0],
            frames=ops_config.TIMELAPSE_ALIGNMENT_FRAMES,
            zproject=ops_config.ZPROJECT.PH,
            zproject_method=ops_config.ZPROJECT_METHOD,
            display_ranges=ops_config.DISPLAY_RANGES['PH'],
            luts=LUTS_PH
            )


rule summarize_ph_channel_info:
    input:
        expand(expand(processed_input('{{cycle}}_channel_info.csv'), zip, well=WELLS, tile=TILES), cycle=ops_config.PHENOTYPE_CYCLE)
    output:
        os.path.join(ops_config.PROCESS_DIRECTORY, 'tables', 'ph_channel_info.csv')
    run:
        Snake.concat_tables(output=output, tables=input)

rule get_laplacian_variance:
    input:
        input_files(ops_config.PHENOTYPE_INPUT_TAG, ops_config.PHENOTYPE_CYCLE),
    output:
        processed_output('ph_laplacian_variance.csv'),
    run:
        Snake.laplacian_variance(output=output, data=input[0], wildcards=wildcards)

rule summarize_laplacian_variance:
    input:
        expand(processed_input('ph_laplacian_variance.csv'), zip, well=WELLS, tile=TILES)
    output:
        os.path.join(ops_config.PROCESS_DIRECTORY, 'tables', 'ph_laplacian_variance.csv')
    run:
        Snake.concat_tables(output=output, tables=input)

rule transform_LoG:
    priority: -1
    input:
        processed_input('aligned.tif')
    output:
        processed_output('log.tif')
    run:
        Snake.transform_log(
            output=output, data=input, sigma=ops_config.LOG_SIGMA,
            skip_index=0, display_ranges=DISPLAY_RANGES, luts=LUTS
        )

rule compute_std:
    input:
        processed_input('log.tif')
    output:
        processed_output('std.tif')
    run:
        Snake.compute_std(output=output, data=input[0], remove_index=ops_config.REMOVE_CHANNELS_SEQ, method=ops_config.LOG_SUMMARIZE)

rule find_peaks:
    input:
        processed_input('std.tif')
    output:
        processed_output('peaks.tif')
    run:
        Snake.find_peaks(output=output, data=input[0], width=ops_config.PEAK_WIDTH, compress=1)

rule max_filter:
    """Dilates sequencing channels to compensate for single-pixel alignment error.
    """
    input:
        processed_input('log.tif')
    output:
        processed_output('maxed.tif')
    run:
        Snake.max_filter(output=output, data=input[0], width=ops_config.MAXED_WIDTH,
            remove_index=ops_config.REMOVE_CHANNELS_SEQ, display_ranges=DISPLAY_RANGES[1:], luts=LUTS[1:])

rule segment:
    input:
        processed_input('aligned.tif'),
    output:
        processed_output('nuclei.tif'),
        processed_output('cells.tif'),
    threads: max(workflow.cores/6, 1)
    run:
        if ops_config.SEGMENT_METHOD == 'cell_2019':
            Snake.segment_cell_2019(
                output=output, 
                data=input[0],
                dapi_index=0, 
                cyto_index=ops_config.CELLPOSE.CYTO_CHANNEL,
                nuclei_threshold=ops_config.THRESHOLD_DAPI,
                nuclei_area_min=ops_config.NUCLEUS_AREA[0],
                nuclei_area_max=ops_config.NUCLEUS_AREA[1],
                nuclei_radius=ops_config.CELLPOSE.NUCLEUS_DIAMETER//2,
                cell_threshold=ops_config.THRESHOLD_CELL,
                segment_cells=ops_config.CELLPOSE.CELLS,
                floor_threshold=ops_config.CELLPOSE.FLOOR_THRESHOLD,
                bottom_percentile=ops_config.CELLPOSE.BOTTOM_PERCENTILE,
                blur=ops_config.CELLPOSE.BLUR,
                logscale=ops_config.PREPROCESS_SEGMENTATION,
                remove_edges=ops_config.CELLPOSE.REMOVE_EDGES,
                nucleus_watershed_smooth=ops_config.NUCLEUS_WATERSHED_SMOOTH,
                compress=1
            )
        elif ops_config.SEGMENT_METHOD == 'cellpose':
            # last cycle
            cycle = ops_config.CELLPOSE.CYTO_CYCLE
            data = ops.io.read_stack(input[0])
            
            if data.ndim==3:
                pass
            elif isinstance(cycle, ListLike):
                data = data[slice(*cycle)]
            elif isinstance(cycle,int):
                data = data[cycle]

            Snake.segment_cellpose(
                output=output, 
                data=data, 
                dapi_index=0, 
                cyto_index=ops_config.CELLPOSE.CYTO_CHANNEL,
                nucleus_diameter=ops_config.CELLPOSE.NUCLEUS_DIAMETER,
                cyto_diameter=ops_config.CELLPOSE.CYTO_DIAMETER,
                nuclei=ops_config.CELLPOSE.NUCLEI,
                cells=ops_config.CELLPOSE.CELLS,
                floor_threshold=ops_config.CELLPOSE.FLOOR_THRESHOLD,
                bottom_percentile=ops_config.CELLPOSE.BOTTOM_PERCENTILE,
                dapi_percentile=ops_config.CELLPOSE.DAPI_PERCENTILE,
                blur=ops_config.CELLPOSE.BLUR,
                logscale=ops_config.PREPROCESS_SEGMENTATION,
                reconcile=ops_config.CELLPOSE.RECONCILE,
                remove_edges=ops_config.CELLPOSE.REMOVE_EDGES,
                # empty dict default converts to list
                nuclei_eval_kwargs=ops_config.CELLPOSE.NUCLEI_EVAL_KWARGS,
                cyto_eval_kwargs=ops_config.CELLPOSE.CYTO_EVAL_KWARGS,
                compress=1
            )
        elif ops_config.SEGMENT_METHOD == 'hybrid':
            # last cycle
            cycle = ops_config.CELLPOSE.CYTO_CYCLE
            data = ops.io.read_stack(input[0])
            
            if data.ndim==3:
                pass
            elif isinstance(cycle, ListLike):
                data = data[slice(*cycle)]
            elif isinstance(cycle,int):
                data = data[cycle]

            Snake.segment_hybrid(
                output=output, 
                data=data, 
                dapi_index=0, 
                cyto_index=ops_config.CELLPOSE.CYTO_CHANNEL,
                nucleus_diameter=ops_config.CELLPOSE.NUCLEUS_DIAMETER,
                cyto_diameter=ops_config.CELLPOSE.CYTO_DIAMETER,
                nuclei_min_area=ops_config.NUCLEUS_AREA[0],
                nuclei_max_area=ops_config.NUCLEUS_AREA[1],
                nuclei=True,
                cells=False,
                floor_threshold=ops_config.CELLPOSE.FLOOR_THRESHOLD,
                bottom_percentile=ops_config.CELLPOSE.BOTTOM_PERCENTILE,
                dapi_percentile=ops_config.CELLPOSE.DAPI_PERCENTILE,
                blur=ops_config.CELLPOSE.BLUR,
                logscale=ops_config.PREPROCESS_SEGMENTATION,
                remove_edges=ops_config.CELLPOSE.REMOVE_EDGES,
                # empty dict default converts to list
                nuclei_eval_kwargs=ops_config.CELLPOSE.NUCLEI_EVAL_KWARGS,
                cell_threshold=ops_config.THRESHOLD_CELL,
                compress=1
            )

rule prepare_cellpose:
    input:
        processed_input('aligned.tif'),
    output:
        processed_output('cellpose_input.png')
    run:
        cycle = ops_config.CELLPOSE.CYTO_CYCLE
        channel = ops_config.CELLPOSE.CYTO_CHANNEL
        data = ops.io.read_stack(input[0])

        if data.ndim==3:
            pass
        elif isinstance(cycle, ListLike):
            data = data[slice(*cycle)]
        elif isinstance(cycle,int):
            data = data[cycle]
            
        luts = ops.io.RED, ops.io.GREEN, ops.io.BLUE
        Snake.prepare_cellpose(
            output=output,
            data=data,
            dapi_index=0,
            cyto_index=channel,
            floor_threshold=ops_config.CELLPOSE.FLOOR_THRESHOLD,
            bottom_percentile=ops_config.CELLPOSE.BOTTOM_PERCENTILE,
            dapi_percentile=ops_config.CELLPOSE.DAPI_PERCENTILE,
            blur=ops_config.CELLPOSE.BLUR,
            luts=luts
        )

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
        os.path.join(ops_config.PROCESS_DIRECTORY,'tables', 'cellpose_diameters.csv')
    run:
        Snake.concat_tables(output=output, tables=input)

rule extract_background:
    input:
        processed_input('aligned.tif'),
        processed_input('cells.tif')
    output:
        processed_output('background.csv')
    run:
        Snake.extract_background(
            output=output,
            aligned=input[0],
            cells=input[1],
            bases=ops_config.BASES,
            sbs_cycles=ops_config.SBS_CYCLES,
            wildcards=wildcards
        )

rule extract_bases:
    input:
        processed_input('peaks.tif'),
        processed_input('maxed.tif'),
        processed_input('cells.tif'),
        processed_input('aligned.csv')
    output:
        processed_output('bases.csv')
    run:
        Snake.extract_bases(
            output=output,
            peaks=input[0],
            maxed=input[1],
            cells=input[2],
            df_offsets=input[3],
            threshold_peaks=ops_config.THRESHOLD_READS,
            bases=ops_config.BASES,
            wildcards=wildcards)

rule extract_raw_bases:
    input:
        processed_input('peaks.tif'),
        processed_input('aligned.tif'),
        processed_input('cells.tif'),
        processed_input('aligned.csv')
    output:
        processed_output('raw_bases.csv')
    run:
        maxed = Snake.max_filter(data=input[1], width=ops_config.MAXED_WIDTH, remove_index=ops_config.REMOVE_CHANNELS_SEQ)

        Snake.extract_bases(
            output=output,
            peaks=input[0],
            maxed=maxed,
            cells=input[2],
            df_offsets=input[3],
            threshold_peaks=ops_config.THRESHOLD_READS,
            bases=ops_config.BASES,
            wildcards=wildcards)

rule extract_do:
    input:
        processed_input('reads.csv'),
        processed_input('peaks.tif'),
        processed_input('phenotype_aligned.tif'),
        processed_input('cells.tif'),
        processed_input('aligned.csv')
    output:
        processed_output('reads_do.csv')
    run:
        Snake.extract_do_intensity(
            output=output,
            reads=input[0],
            peaks=input[1],
            do_aligned=input[2],
            cells=input[3],
            width=ops_config.MAXED_WIDTH,
            threshold_peaks=ops_config.THRESHOLD_READS,
            df_offsets=input[4]
        )

rule call_bases:
    input:
        processed_input('bases.csv')
    output:
        processed_output('called_bases.csv')
    run:
        Snake.call_bases(output=output, df_bases=input[0], bases=ops_config.BASES, correction=ops_config.BASE_CORRECTION)

rule call_reads:
    input:
    #TODO: ADD PEAK INTENSITY TO READS TABLE
        processed_input('bases.csv'),
        processed_input('peaks.tif'),
    output:
        processed_output('reads.csv')
    run:
        Snake.call_reads(output=output, df_bases=input[0], peaks=input[1], correction=ops_config.BASE_CORRECTION)

rule get_spot_statistics:
    input:
        processed_input('reads.csv'),
        processed_input('nuclei_info.csv'),
        processed_input('sbs_info.csv'),
        processed_input('cells.tif'),
        processed_input('nuclei.tif'),
        processed_input('aligned.tif')
    output:
        processed_output('spot_statistics.csv')
    run:
        Snake.spot_statistics(output=output,
            df_reads=input[0],
            df_nuclei_info=input[1],
            df_sbs_info=input[2],
            cells=input[3],
            nuclei=input[4],
            data=input[5]
        )

rule summarize_spot_statistics:
    input:
        expand(processed_input('spot_statistics.csv'), zip, well=WELLS, tile=TILES)
    output:
        os.path.join(ops_config.PROCESS_DIRECTORY, 'tables', 'spot_statistics.csv')
    run:
        Snake.concat_tables(output=output, tables=input)

rule call_cells:
    input:
        processed_input('reads.csv')
    output:
        processed_output('cells.csv')
    run:
        Snake.call_cells(output=output,
            df_reads=input[0],
            barcode_table=ops_config.BARCODE_TABLE,
            sbs_cycles=ops_config.SBS_CYCLES,
            max_hamming_distance=ops_config.BARCODE_HAMMING_DISTANCE,
        )

if not ops_config.LOCAL_OTSU_FEATURES:
    rule extract_phenotypes:
        input:
            processed_input('phenotype_aligned.tif'),
            processed_input('cells.tif'),
            processed_input('nuclei.tif'),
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
                channel_names=ops_config.PHENOTYPE_CHANNEL_NAMES
                )

elif ops_config.LOCAL_OTSU_MODE=="tile":
    rule mask_local_otsu:
        input:
            processed_input('phenotype_aligned.tif')
        output:
            processed_output('local_otsu.tif')
        run:
            Snake.mask_local_otsu(output=output,data=input[0],return_thresholded=False)

    rule extract_phenotypes:
        input:
            processed_input('phenotype_aligned.tif'),
            processed_input('cells.tif'),
            processed_input('nuclei.tif'),
            processed_input('local_otsu.tif')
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

elif ops_config.LOCAL_OTSU_MODE=="well-average":
    rule mean_local_otsu:
        input:
            ops.firesnake.processed_files(
                'phenotype_aligned.tif',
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
            processed_input('phenotype_aligned.tif'),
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

elif ops_config.LOCAL_OTSU_MODE=="label_well-average":
    rule mean_local_otsu:
        input:
            data = ops.firesnake.processed_files(
                'phenotype_aligned.tif',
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
            processed_input('phenotype_aligned.tif'),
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

rule summarize_phenotype:
    input:
        expand(processed_input('phenotype.csv'), zip, well=WELLS, tile=TILES)
    output:
        os.path.join(ops_config.PROCESS_DIRECTORY,'tables', 'phenotype.csv')
    run:
        Snake.concat_tables(output=output, tables=input)

rule get_sbs_info:
    input: 
        processed_input('cells.tif')
    output:
        processed_output('sbs_info.csv')
    run:
        Snake.extract_phenotype_minimal(output=output, 
            data_phenotype=input[0], nuclei=input[0], wildcards=wildcards)

rule get_nuclei_info:
    input: 
        processed_input('nuclei.tif')
    output:
        processed_output('nuclei_info.csv')
    run:
        Snake.extract_phenotype_minimal(output=output, 
            data_phenotype=input[0], nuclei=input[0], wildcards=wildcards)

rule merge_cell_tables:
    input:
        cells=expand(processed_input('cells.csv'), zip, well=WELLS, tile=TILES),
        phenotype=expand(processed_input('phenotype.csv'), zip, well=WELLS, tile=TILES),
        barcodes=ops_config.BARCODE_TABLE,
    output:
        os.path.join(ops_config.PROCESS_DIRECTORY, 'tables', 'combined.csv')
    run:
        Snake.merge_sbs_phenotype(output=output, sbs_tables=input.cells,
        phenotype_tables=input.phenotype, barcode_table=input.barcodes,
        sbs_cycles=ops_config.SBS_CYCLES)

rule summarize_qc:
    input:
        sbs_info=expand(processed_input('sbs_info.csv'), zip, well=WELLS, tile=TILES),
        cells=expand(processed_input('cells.csv'), zip, well=WELLS, tile=TILES),
        reads=expand(processed_input('reads.csv'), zip, well=WELLS, tile=TILES),
    output:
        tables = [os.path.join(ops_config.PROCESS_DIRECTORY, 'tables', f'{tag}.csv') for tag in ['sbs_info','cells','reads']],
        figures = [os.path.join(ops_config.PROCESS_DIRECTORY, 'tables', f'{metric}_plate_map.png') 
                    for metric in ['cell_count','cell_mapping_any','cell_mapping_one','read_mapping']]
    run:
        Snake.summarize_qc(output=output.tables,
            sbs_info_tables=input.sbs_info,
            cells_tables=input.cells,
            reads_tables=input.reads,
            barcode_table=ops_config.BARCODE_TABLE,
            sbs_cycles=ops_config.SBS_CYCLES,
            plate_layout=ops_config.QC_PLOTTING.PLATE_LAYOUT,
            shape=ops_config.QC_PLOTTING.SHAPE or ops_config.WELL_TILE_LIST,
            snake_sites=ops_config.QC_PLOTTING.SNAKE_SITES,
            start=ops_config.QC_PLOTTING.START,
            destination=os.path.join(ops_config.PROCESS_DIRECTORY, 'tables')
        )

rule annotate_raw_SBS:
    input:
        processed_input('aligned.tif'),
        processed_input('reads.csv'),
    output:
        processed_output('annotate_raw_SBS.tif'),
    run:
        luts = LUTS + [GRMC]
        display_ranges = DISPLAY_RANGES + [[0, len(ops_config.BASES)]]
        Snake.annotate_SBS(output=output, log=input[0], df_reads=input[1],
            bases=ops_config.BASES, display_ranges=display_ranges, luts=luts, compress=1)

rule annotate_log_SBS:
    input:
        processed_input('log.tif'),
        processed_input('reads.csv'),
    output:
        processed_output('annotate_log_SBS.tif'),
    run:
        luts = LUTS + [GRMC]
        display_ranges = DISPLAY_RANGES[:1] + [(a/4, b/4) for a,b in DISPLAY_RANGES[1:]] + [[0, len(ops_config.BASES)]]
        Snake.annotate_SBS(output=output, log=input[0], df_reads=input[1],
            bases=ops_config.BASES, display_ranges=display_ranges, luts=luts, compress=1)

rule annotate_log_SBS_mapped_segment:
    input:
        processed_input('log.tif'),
        processed_input('reads.csv'),
        processed_input('cells.tif')
    output:
        processed_output('annotate_log_SBS_mapped_segment.tif'),
    run:
        luts = LUTS + [GRMC, ops.io.GRAY]
        display_ranges = DISPLAY_RANGES[:1] + [(a/4, b/4) for a,b in DISPLAY_RANGES[1:]] + [[0, len(ops_config.BASES)],[0, 1]]
        Snake.annotate_SBS_segment(output=output, log=input[0], df_reads=input[1], cells=input[2],
            barcode_table=ops_config.BARCODE_TABLE, sbs_cycles=ops_config.SBS_CYCLES, bases=ops_config.BASES, filter_reads=ops_config.ANNOTATE_READ_FILTER,
            display_ranges=display_ranges, luts=luts, compress=1)

rule annotate_raw_SBS_mapped_segment:
    input:
        processed_input('aligned.tif'),
        processed_input('reads.csv'),
        processed_input('cells.tif')
    output:
        processed_output('annotate_raw_SBS_mapped_segment.tif'),
    run:
        luts = LUTS + [GRMC, ops.io.GRAY]
        display_ranges = DISPLAY_RANGES + [[0, len(ops_config.BASES)],[0, 1]]
        Snake.annotate_SBS_segment(output=output, log=input[0], df_reads=input[1], cells=input[2],
            barcode_table=ops_config.BARCODE_TABLE, sbs_cycles=ops_config.SBS_CYCLES, bases=ops_config.BASES, filter_reads=ops_config.ANNOTATE_READ_FILTER,
            display_ranges=display_ranges, luts=luts, compress=1)

rule annotate_log_SBS_segment:
    input:
        processed_input('log.tif'),
        processed_input('reads.csv'),
        processed_input('cells.tif')
    output:
        processed_output('annotate_log_SBS_segment.tif'),
    run:
        luts = LUTS + [GRMC, ops.io.GRAY]
        display_ranges = DISPLAY_RANGES[:1] + [(a/4, b/4) for a,b in DISPLAY_RANGES[1:]] + [[0, len(ops_config.BASES)],[0, 1]]
        Snake.annotate_SBS_segment(output=output, log=input[0], df_reads=input[1], cells=input[2],
            barcode_table=None, sbs_cycles=ops_config.SBS_CYCLES, bases=ops_config.BASES,
            display_ranges=display_ranges, luts=luts, compress=1)

rule annotate_raw_SBS_segment:
    input:
        processed_input('aligned.tif'),
        processed_input('reads.csv'),
        processed_input('cells.tif')
    output:
        processed_output('annotate_raw_SBS_segment.tif'),
    run:
        luts = LUTS + [GRMC, ops.io.GRAY]
        display_ranges = DISPLAY_RANGES + [[0, len(ops_config.BASES)],[0, 1]]
        Snake.annotate_SBS_segment(output=output, log=input[0], df_reads=input[1], cells=input[2],
            barcode_table=None, sbs_cycles=ops_config.SBS_CYCLES, bases=ops_config.BASES,
            display_ranges=display_ranges, luts=luts, compress=1)

rule annotate_segment:
    input:
        processed_input('aligned.tif'),
        processed_input('nuclei.tif'),
        processed_input('cells.tif'),
    output:
        processed_output('annotate_segment.tif'),
    run:
        luts = LUTS + [ops.io.GRAY, ops.io.GRAY]
        # display_ranges = [(a/4, b/4) for a,b in DISPLAY_RANGES] + [[0, 3], [0, 3]]
        Snake.annotate_segment(output=output, data=input[0], nuclei=input[1],
            cells=input[2], luts=luts, compress=1, display_ranges=DISPLAY_RANGES + [[0, 1]])

rule annotate_ph_SBS:
    input:
        processed_input('phenotype_aligned.tif'),
        processed_input('aligned.tif'),
        processed_input('nuclei.tif'),
        processed_input('cells.tif'),
    output:
        processed_output('annotate_ph_SBS.tif')
    run:
        luts = LUTS_PH+LUTS[1:]+[ops.io.GRAY]
        display_ranges = list(ops_config.DISPLAY_RANGES['PH'])+DISPLAY_RANGES[1:]+[[0,1]]
        
        Snake.annotate_ph_SBS(output=output,data_ph=input[0],data_SBS=input[1],nuclei=input[2],
            cells=input[3], autoscale=ops_config.AUTOSCALE_PHENOTYPE, 
            compress=1, luts=luts, display_ranges=display_ranges)

rule annotate_SBS_extra:
    input:
        processed_input('log.tif'),
        processed_input('peaks.tif'),
        processed_input('reads.csv'),
    output:
        processed_output('annotate_SBS_extra.tif'),
    run:
        luts = LUTS + [GRMC, ops.io.GRAY, ops.io.GRAY]
        display_ranges = [(a/4, b/4) for a,b in DISPLAY_RANGES]
        display_ranges += [[0, len(ops_config.BASES)], [0, ops_config.THRESHOLD_READS * 4], [0, 30]]
        barcodes = pd.read_csv(ops_config.BARCODE_TABLE)

        Snake.annotate_SBS_extra(output=output, log=input[0], peaks=input[1],
            df_reads=input[2], barcode_table=ops_config.BARCODE_TABLE,
            sbs_cycles=ops_config.SBS_CYCLES,
            display_ranges=display_ranges[1:], luts=luts[1:], compress=1)

rule annotate_cell_calls_ph:
    input:
        processed_input('phenotype_aligned.tif'),
        processed_input('cells.tif'),
        processed_input('cells.csv'),
    output:
        processed_output('annotate_cell_calls_ph.tif'),
        processed_output('annotate_cell_calls_ph_encoding.csv')
    run:
        from seaborn import color_palette
        luts = (LUTS_PH
            +[list(ops.annotate.build_discrete_lut(
                [(0,0,0)]+color_palette('colorblind',
                    n_colors=len(ops_config.ANNOTATE_CELL_CALLS_LABEL_QUERIES))))]
        )
        display_ranges = list(ops_config.DISPLAY_RANGES['PH']) + [[0,len(ops_config.ANNOTATE_CELL_CALLS_LABEL_QUERIES)]]
        Snake.annotate_cell_calls(output=output, data=input[0], cells=input[1], 
            df_cells=input[2], autoscale=ops_config.AUTOSCALE_PHENOTYPE,
            label_queries=ops_config.ANNOTATE_CELL_CALLS_LABEL_QUERIES,
            luts=luts,display_ranges=display_ranges
            )

if ops_config.MODE == 'paramsearch_segmentation':
    rule segment_nuclei_paramsearch:
        input:
            input_files(ops_config.SBS_INPUT_TAG, SBS_CYCLES[0]),
            # not used, just here to change the order of rule execution
            processed_input('log.tif'),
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
            input_files(ops_config.SBS_INPUT_TAG, SBS_CYCLES[0]),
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
            data = input_files(ops_config.SBS_INPUT_TAG, SBS_CYCLES[0]),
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

if ops_config.MODE == 'paramsearch_read-calling':
    rule extract_bases_paramsearch:
        input:
            processed_input('peaks.tif'),
            processed_input('maxed.tif'),
            processed_input('cells.tif'),
            processed_input('aligned.csv')
        output:
            processed_output(f'bases.{ops_config.PARAMSPACES.READ_CALLING.wildcard_pattern}.csv')
        params:
            read_calling = ops_config.PARAMSPACES.READ_CALLING.instance
        run:
            Snake.extract_bases(
                output=output,
                peaks=input[0],
                maxed=input[1],
                cells=input[2],
                df_offsets=input[3],
                threshold_peaks=params.read_calling['THRESHOLD_READS'],
                bases=ops_config.BASES,
                wildcards=wildcards
                )

    rule call_reads_paramsearch:
        input:
            processed_input(f'bases.{ops_config.PARAMSPACES.READ_CALLING.wildcard_pattern}.csv'),
            processed_input('peaks.tif'),
        output:
            processed_output(f'reads.{ops_config.PARAMSPACES.READ_CALLING.wildcard_pattern}.csv')
        run:
            Snake.call_reads(output=output, df_bases=input[0], peaks=input[1], correction=ops_config.BASE_CORRECTION)

    rule call_reads_paramsearch_summary:
        input:
            barcodes=ops_config.BARCODE_TABLE,
            reads=expand([processed_input(f'reads.{read_calling_instance}.csv')
                for read_calling_instance in ops_config.PARAMSPACES.READ_CALLING.instance_patterns],
                zip, well=WELLS, tile=TILES),
            sbs_info=expand(processed_input('sbs_info.csv'), zip, well=WELLS, tile=TILES)
        output:
            table=os.path.join(ops_config.PROCESS_DIRECTORY, 'tables', 'paramsearch_read-calling.summary.csv'),
            figure=os.path.join(ops_config.PROCESS_DIRECTORY, 'tables', 'paramsearch_read-calling.summary.pdf')
        run:
            Snake.summarize_paramsearch_reads(
                output=[output.table],barcode_table=input.barcodes,reads_tables=input.reads,
                sbs_info_tables=input.sbs_info,sbs_cycles=ops_config.SBS_CYCLES,figure_output=output.figure,
            )
