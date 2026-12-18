## Optical Pooled Screens

This is a repository for OPS analysis specifically designed for the GCase optical pooled screen in SH-SY5Y cells performed at Cajal Therapeutics, with application-specific functions, image features, etc. This is a modified version of the OPS repository associated with the [Nature Protocols paper](https://pubmed.ncbi.nlm.nih.gov/35022620/) found [here](https://github.com/feldman4/OpticalPooledScreens). 

For new projects, it is recommended to reference the Nature Protocols paper and associated resources. Also see [brieflow](https://github.com/cheeseman-lab/brieflow).

### Installation (OSX)

Download the repository (e.g., on Github use the green "Clone or download" button, then "Download ZIP").

#### Via [conda](https://conda.io/projects/conda/en/latest/user-guide/install/index.html)/[mamba](https://mamba.readthedocs.io/en/latest/installation/mamba-installation.html) (current recommendation, better across platforms, especially helpful for ARM-based Mac's)

In a terminal, create and activate a new conda environment, then install mamba:

```bash
conda create -n <env name> python=3.10
conda activate <env name>
conda install -c conda-forge mamba
```

Install dependencies:

```bash
mamba install -c conda-forge -c bioconda --file requirements_conda.txt
```

If using Olympus `*.oir` files, install the JDK and the bftools package from BioFormats (includes the desired `bfconvert` tool; script automatically install bftools in your `$HOME` directory where snakemake will expect it to be):

```bash
mamba install -c conda-forge openjdk
sh <path/to/OpticalPooledScreens>/scripts/setup_bfconvert_conda.sh
```

NOTE: may have to run `sudo apt install unzip` for the above script to run correctly if `unzip` is not already installed.

Next, the `ops` package is installed with `pip install -e`, so the source code in the `ops/` directory can be modified in place.

```bash
pip install -e .
```

For future use, be sure to first activate the corresponding conda environment:

```bash
conda activate <env name>
```

Additionally, if using the CellPose segmentation method, this must be installed in the conda environment:
```bash
mamba install -c conda-forge cellpose
```

**NOTE**: if installing CellPose on a system without a display (e.g., AWS EC2 instance), conda installs an incompatible version of opencv-python. In this case, easiest solution is to use `pip install cellpose` instead.

#### Via venv/pip (previous approach)

In Terminal, go to the OpticalPooledScreens project directory and create a Python 3 virtual environment using a command like:

```bash
python3 -m venv venv
```

If the python3 command isn't available, you might need to specify the full path. E.g., if [Miniconda](https://conda.io/miniconda.html) is installed in the home directory:

```bash
~/miniconda3/bin/python -m venv venv
```

This creates a virtual environment called `venv` for project-specific resources. The commands in `install.sh` add required packages to the virtual environment:

```bash
sh install.sh
```

Within this script, the `ops` package is installed with `pip install -e`, so the source code in the `ops/` directory can be modified in place.

Once install is complete, activate the virtual environment from the project directory:

```bash
source venv/bin/activate
```

Additionally, if using the CellPose segmentation method, this must be installed in the virtual environment:
```bash
pip install cellpose[gui]
```
Note that cellpose currently does not support Python version 3.11 — you can use the `python=<version>` argument to `conda create` to select a Python version when you create your conda environment.

## Running an example pipeline

To run the analysis pipeline with images from the [original OPS publication](https://doi.org/10.1016/j.cell.2019.09.016), first download and install the [IBM Aspera Command Line Interface](https://www.ibm.com/support/knowledgecenter/SS4F2E_3.9/navigation/cli_welcome.html) (includes `ascp`) for interaction with the Cell-IDR databse. Download the Aspera CLI from [here](http://www.ibm.com/support/fixcentral/swg/quickorder?parent=ibm%7EOther%20software&product=ibm/Other+software/IBM+Aspera+CLI&release=All&platform=All&function=all&source=fc), and complete the install by following the platform-specific user guides available [here](https://www.ibm.com/docs/en/aci/latest). Then, set up an example directory:

```bash
python -m ops.paper.cell_idr setup_example example --ascp=<path/to/ascp/executable>
```

Note that if `ascp` is in your path, you can use `--ascp==ascp`.

Run the pipeline on the example data using [snakemake](https://snakemake.readthedocs.io/en/stable/) (after activating the virtual environment):

```bash
cd example
snakemake --cores all --configfile=config.yaml
```

## Additional example data

An example tile of 12-cycle SBS data is available in the original OpticalPooledScreens repository [here](https://github.com/feldman4/OpticalPooledScreens_2019/tree/master/example_data).

Additionally, all screening data presented in the [original OPS publication](https://doi.org/10.1016/j.cell.2019.09.016) can be easily accessed from the public [Cell-IDR](https://idr.openmicroscopy.org/cell/) database (study `idr0071`) using `ascp` similar to above for the example pipeline:

```bash
python -m ops.paper.cell_idr get_cell_idr \
<destination> \
--experiment=<experiment> \
--well=<well> \
--tile=<tile> \
--ascp=<path/to/ascp/executable>
```
The following experiments are available:

| Cell-IDR experiment | Dataset |
|---------------------|---------|
| A | static p65-mNeonGreen screen in HeLa cells |
| B | static p65 antibody screen in HeLa cells |
| C | static p65 antibody screen in A549 cells |
| D | static p65 antibody screen in HCT-116 cells |
| E | Frameshift reporter screen in HeLa cells |
| F | Detection of combinatorial perturbations in HeLa cells |

Both `well` and `tile` can be set to `all` to download the full dataset. Figures 3 & 4 in the Nature Protocols manuscript were made using data from experiment C; functions for reproducing these figures are available [here](https://github.com/feldman4/NatureProtocols/tree/master/ops/paper).

## Preparing data from the FV3000

Create a csv file with the following format to match "group" names to well identities when acquiring data with a vanilla MATL set-up:

| group | well |
|-------|------|
| G001 | A1 |
| G002 | A2 |
| ... | ... |

Rename and organize files by running the following command, which expects to be run from within an experiment folder containing a separate subfolder for each cycle of sequencing (replace brackets with actual paths):

```bash
python -m ops.intake.oir organize_files_parallel "<glob/string/for/image/paths>" <path/to/group/well/table>
```

This will create a separate `input` subfolder with all images copied and re-named such that they are easily compatible with the snakemake workflow. A `well_tile_list.csv` will also be created that is used by snakemake. At this point, the data structure should be compatible with standard snakemake workflow execution; proceed by making an experiment-specific `config.yaml` file (examples in the `resources` folder).

## Running the pipeline with new data

Make a copy of a prior config yaml file (examples available in the `resources` folder of the repository), edit the following minimum parameters to correspond to the current dataset details:

- `WELL_TILE_LIST`: path to a table of well, tile combinations of data to process. This table can be auto-generated with by parsing standard filename patterns using the command `python -m ops.io create_well_tile_list --input_directory <path/to/parent/directory/of/input/images>`.
- `INPUT_DIRECTORY`: path to the parent directory of input images.
- `BARCODE_TABLE`: path to a table of expected barcode sequences listed in a `barcode` column.
- `BARCODE_HAMMING_DISTANCE`: the maximum Hamming distance to allow between a read and an expected barcode sequence. (Default: 0, exact matches only)
- `MAGNIFICATION`: objective lens magnification used during image acquisition, used as part of the standard filename pattern.
- `SBS_INPUT_TAG`: string matching the end of the input file names, including the file extension (will attempt to pre-convert images to `tif` if needed).
- `SBS_CYCLES`: list of cycles used for analysis, can omit cycles if acquisition errors occured.
- `BASES`: list of the order of acquisition for the sequencing channels. In prior work, 'GTAC'; currently with the FV3000 confocal have changed to 'GATC' for spectral reasons.

### Determine CellPose segmentation parameters

Edit the config file such that `MODE: 'process'` and `REQUESTED_TAGS: ['cellpose_input.png']`. Run the pipeline as normal:

```bash
snakemake -s <path/to/OpticalPooledScreens>/resources/OpticalPooledScreens.smk --configfile <path/to/config> --cores <number of cores>
```

Inspect the created `cellpose_input.png` files in the specified `PROCESS_DIRECTORY` to check if the input to the CellPose segmentation algorithm appears reasonable (e.g., clear separation of background from cytoplasm, even signal across the cytoplasm). This input is a log-scaled version of the raw sequencing images. If not, inspect the created `aligned.tif` files to identify the cycle and sequencing channel with highest background staining to use for the `CYTO_CHANNEL` and `CYTO_CYCLE` parameters in the config file. Each of these parameters can also be set to `median` to take the median over the respective axes, which can improve preprocessed data quality significantly. The `BOTTOM_PERCENTILE` (intensity percentile threshold applied before log-scaling) and `FLOOR_THRESHOLD` (intensity value threshold applied after log-scaling) CellPose parameters can also be modified in the config file to adjust noise levels included in the preprocessed data (first try decreasing `FLOOR_THRESHOLD` if the within-cell signal is splotchy). Rerun the above snakemake command, inspect the output, and adjust again until the CellPose input appears reasonable. Then, estimate the cell diameters using:

```bash
python -m ops.cellpose estimate_diameters <path/to/cellpose_input/png>
```

The estimated nuclear and cell diameters will be printed to the command line. Repeat this command for 2-5 tiles and then paste the averages into the config file `NUCLEUS_DIAMETER` and `CYTO_DIAMETER` CellPose parameters.

Edit the config file such that `REQUESTED_TAGS` includes `'annotate_segment.tif'` and run the pipeline again:

```bash
snakemake -s <path/to/OpticalPooledScreens>/resources/OpticalPooledScreens.smk --configfile <path/to/config> --cores <number of cores>
```

Inspect the resulting `cells.tif`, `nuclei.tif`, and `annotate_segment.tif` (overlays nuclear and cytoplasmic outlines on raw data) files to confirm sufficient segmentation.

### Determine threshold for identifying sequencing reads

Edit the config file such that the `MODE: 'paramsearch_read-calling'`. This will run the read-calling pipeline with varying values of the `THRESHOLD_READS` config parameter and output a summary plot. A default range of `THRESHOLD_READS` values will be set in this mode, which may not be appropriate for a given set of acquisition parameters. Instead of the default range, this range can be set by passing a list of values for `THRESHOLD_READS` in the config file. Then, run the pipeline:

```bash
snakemake -s <path/to/OpticalPooledScreens>/resources/OpticalPooledScreens.smk --configfile <path/to/config> --cores <number of cores>
```

After execution is complete, open and inspect the created summary plots saved as `<process/directory>/paramsearch_read-calling.summary.pdf`. Use these plots to guide empirical selection of a `THRESHOLD_READS` value. From the Nature Protocols manuscript:

> 142. ... The goal in choosing a ‘THRESHOLD_READS’ value is to identify all true sequencing spots while not including too many spots that are low intensity or the result of spurious noise. A straightforward way to achieve this goal is to vary the ‘THRESHOLD_READS’ value for a few example tiles and evaluate the resulting percentage of reads mapping to an expected barcode sequence (‘mapping rate’)...
>
> ...
>
> 145. Open the ‘paramsearch_read-calling.summary.pdf’ plots output to the defined ‘PROCESS_
DIRECTORY’ folder and select a value of ‘THRESHOLD_READS’ where the read mapping rate
begins to plateau (typical values are between 50 and 300, see Fig. 3c for an example plot)...

For current settings used on the FV3000 confocal, I have found typical values between 20 and 50 to work better, although it has been more difficult to separate mapping from non-mapping sequencing spots than on prior microscope configurations.

### Running the pipeline

Now the full pipeline is ready to run on the entire dataset! Edit the config file such that `MODE: 'process'` and confirm that `INCLUDE_WELLS_TILES: 'all'`. If the parameter testing was performed locally but the pipeline will be processed via e.g., an AWS EC2 instance, start the necessary computing resources, connect via ssh, and run the pipeline as before from within the experiment directory. Running the full pipeline on a large dataset can take several hours; it is highly recommended to run this full pipeline from within a `screen` or `tmux` session such that a loss of connection, etc. will not interupt the processing.

## Dockerfile

The `Dockerfile` included in this repository is intended to build base container images with most software dependencies pre-installed. The repository contents are intentionally not copied into the container. This way, the user can clone and checkout whatever branch/commit they wish to use. After cloning the repository, the user may wish to install from the `requirements.txt` file to install any missing dependencies in addition to an editable installation of the `ops` package (*i.e.* `pip install -e .`).
