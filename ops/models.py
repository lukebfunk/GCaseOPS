"""Models for OPS configuration.

Default factories are required when the default value is a mutable
object (e.g., lists, dictionaries). The nested dataclasses are frozen
(i.e., pseudo-immutable) to avoid default factories for attributes that
are typed with those dataclasses.

Using tuples instead of lists to avoid having to use `default_factory`.
For example: dataclasses.field(default_factory=lambda: ["foo", "bar"]).
Conveniently, Pydantic automatically casts YAML lists to tuples.
"""

import os
from dataclasses import asdict, field
from itertools import product
from pathlib import PurePath
from typing import Any, ClassVar, Optional, Literal, Union, TypeAlias

import psutil
import numpy as np
import pandas as pd
from dacite import from_dict, Config
from pydantic import field_validator, model_validator, ConfigDict
from pydantic.dataclasses import dataclass
from snakemake import logger
from snakemake.utils import Paramspace
from typing_extensions import Self


ListLike: TypeAlias = Union[tuple, list]

ValidTags: TypeAlias = tuple[Literal[
    "aligned.tif",
    "phenotype_processed.tif",
    "ph_channel_offsets.csv",
    "phenotype_aligned.tif",
    'phenotype_timelapse_aligned.tif',
    "log.tif",
    "std.tif",
    "peaks.tif",
    "maxed.tif",
    "nuclei.tif",
    "cells.tif",
    "cellpose_input.png",
    "cellpose_diameters.csv",
    "background.csv",
    "bases.csv",
    "raw_bases.csv",
    "reads_do.csv",
    "called_bases.csv",
    "reads.csv",
    "spot_statistics.csv",
    "cells.csv",
    "phenotype.csv",
    "sbs_info.csv",
    "nuclei_info.csv",
    "annotate_raw_SBS.tif",
    "annotate_log_SBS.tif",
    "annotate_log_SBS_mapped_segment.tif",
    "annotate_raw_SBS_mapped_segment.tif",
    "annotate_log_SBS_segment.tif",
    "annotate_raw_SBS_segment.tif",
    "annotate_segment.tif",
    "annotate_ph_SBS.tif",
    "annotate_cell_calls_ph.tif",
    "annotate_SBS_extra.tif"
], ...]


@dataclass(frozen=True)
class SbsPhConfig:
    """Configuration for SBS and PH.

    Attributes:
        SBS: Specifies whether to perform the operation for SBS data.
            tuple[bool] is for per-cycle specification.
        PH: Specifies whether to perform the operation for phenotype data.
            tuple[bool] is for per-cycle specification.
    """
    SBS: bool | tuple[bool,...] = False
    PH: bool | tuple[bool,...] = False


@dataclass(frozen=True)
class PhAlignConfig:
    """Configuration for alignment of phenotype channels.
    
    Attributes:
    """
    MODE: Literal["cross-correlation", "pre-computed","disabled"] = "disabled"
    OFFSETS: tuple[tuple[float,float],...] = ((0,0),)
    TARGET: int = 1
    SOURCE: int = 2
    RIDERS: tuple[Optional[int],...] = tuple()
    REMOVE: Literal[False,"source","target"] = False


@dataclass(frozen=True)
class CellposeConfig:
    """Cellpose configuration.

    Attributes:
        CYTO_CYCLE: -1 is the last cycle, 'median' is median across all cycles, list
            creates a slice of cycles to take the median over
        CYTO_CHANNEL: 0-indexed, 4=last channel from sequencing
        NUCLEUS_DIAMETER: Calculated by running CellPose calibration (e.g., from their
            GUI or ops.cellpose.estimate_diameters)
        CYTO_DIAMETER: Calculated by running CellPose calibration (e.g., from their GUI
            or ops.cellpose.estimate_diameters)
        NUCLEI: TBD
        CELLS: TBD
        FLOOR_THRESHOLD: Parameter for log-scale preprocessing
        BOTTOM_PERCENTILE: Parameter for log-scale preprocessing
        RECONCILE: TBD
        NUCLEI_EVAL_KWARGS: TBD
        CYTO_EVAL_KWARGS: TBD
    """

    CYTO_CYCLE: int | tuple[int, int] | Literal["median"] = "median"
    CYTO_CHANNEL: int | Literal["median"] = -1
    NUCLEUS_DIAMETER: float | Literal["None"] = 20.0
    CYTO_DIAMETER: float | Literal["None"] = 40.0
    NUCLEI: bool = True
    CELLS: bool = True
    FLOOR_THRESHOLD: int = 50
    BOTTOM_PERCENTILE: int = 10
    DAPI_PERCENTILE: float = 99.5
    BLUR: float | Literal["None"] = "None"
    RECONCILE: Literal["consensus", "contained_in_cells","maximal","contained_or_alone","disabled"] = "consensus"
    REMOVE_EDGES: bool = True
    NUCLEI_EVAL_KWARGS: dict[str, Any] = field(
        default_factory=lambda: {"flow_threshold": 0.4}
    )
    CYTO_EVAL_KWARGS: dict[str, Any] = field(
        default_factory=lambda: {"flow_threshold": 0.4}
    )


@dataclass(frozen=True)
class QcPlottingConfig:
    """Quality control plotting configuration."""

    PLATE_LAYOUT: Optional[str] = None
    SHAPE: Optional[str] = None
    SNAKE_SITES: bool = True
    START: int = 0


# Enabling arbitrary types to handle snakemake.util.Paramspace
@dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class Paramspaces:
    """Snakemake parameter spaces for parameter search mode.

    Attributes:
        NUCLEI_SEGMENTATION: TBD.
        CELL_SEGMENTATION: TBD.
        READ_CALLING: TBD.
    """

    NUCLEI_SEGMENTATION: Optional[Paramspace] = None
    CELL_SEGMENTATION: Optional[Paramspace] = None
    READ_CALLING: Optional[Paramspace] = None


# This dataclass isn't frozen because `init_paramspaces` modifies attributes.
@dataclass(kw_only=True)
class OpsConfig:
    """OPS configuration.

    Class Variables:
        THRESHOLD_RANGE_START: Default delta for start of thresholds range.
        THRESHOLD_RANGE_END: Default delta for end of thresholds range.
        THRESHOLD_RANGE_STEP: Default step for thresholds range.
        THRESHOLD_READS_START: Default delta for start of reads thresholds range.
        THRESHOLD_READS_END: Default delta for end of reads thresholds range.
        THRESHOLD_READS_STEP: Default step for reads thresholds range.
        THRESHOLD_READS_EXTRA: Default extra values for reads thresholds range.

    Attributes:
        PROCESS_DIRECTORY: TBD.
        MODE: 'paramsearch' options override the requested files and tags and performs
            a small grid search of NUCLEUS_AREA, THRESHOLD_DAPI, and THRESHOLD_CELL
            ('segmentation'), or of THRESHOLD_READS ('read-calling'). Segmentation
            parameters should be chosen either manually or by this parameter search
            prior to running 'paramsearch_read-calling'.
        REQUESTED_FILES: TBD.
        REQUESTED_TAGS: Final outputs.
        TEMP_TAGS: Discarded after processing to save space.
        WELL_TILE_LIST: TBD.
        INCLUDE_WELLS_TILES: Either 'all' or list of [well,tile] pair lists. If running
            in either paramsearch modes, sites must be restricted to a subset.
        INPUT_DIRECTORY: TBD.
        BARCODE_TABLE: TBD.
        BARCODE_HAMMING_DISTANCE: The maximum Hamming distance for a barcode to be considered a match.
        MAGNIFICATION: TBD.
        SBS_INPUT_TAG: TBD.
        SBS_CYCLES: Cycles to include for analysis.
        SBS_CYCLE_FORMAT: Python format string.
        ALIGN_WITHIN_CYCLES: If True, aligns channels within cycles prior to across-cycle alignment.
            If a tuple of 2-tuples are provided, these are used as pre-computed channel alignment [i,j] offsets.
        SBS_ALIGN_METHOD: TBD.
        KEEP_TRAILING: TBD.
        ILLUMINATION_CORRECTION: TBD.
        ZPROJECT: TBD.
        AUTOSCALE_PHENOTYPE: Set to True if different microscope binning used for
            sequencing and phenotype acquisitions
        PHENOTYPE_INPUT_TAG: TBD.
        PHENOTYPE_CYCLE: TBD.

        SEGMENT_METHOD: TBD.
        CELLPOSE: TBD.

        NUCLEUS_AREA: Min and max nucleus area in pixels, for paramsearch_segmentation
            mode can be list of [min,max] lists to test.
        THRESHOLD_DAPI: Threshold for segmenting nuclei, for paramsearch_segmentation
            mode can be list of thresholds to test.
        THRESHOLD_CELL: Threshold for segmenting cells, for paramsearch_segmentation
            mode can be list of thresholds to test.
        THRESHOLD_READS: Threshold for detecting reads, for paramsearch_read-calling
            mode can be list of thresholds to test.
        BASES: Order of bases in acquisition.

        LOG_SIGMA: sigma of laplacian-of-gaussian filter.

        MAXED_WIDTH: TBD.
        NUCLEUS_PHENOTYPE_FEATURES: TBD.
        CELL_PHENOTYPE_FEATURES: TBD.

        DISPLAY_RANGES: TBD.
        LUTS: TBD.
    """

    # Class variables
    THRESHOLD_RANGE_START: ClassVar[int] = 200
    THRESHOLD_RANGE_END: ClassVar[int] = 300
    THRESHOLD_RANGE_STEP: ClassVar[int] = 100
    THRESHOLD_READS_START: ClassVar[int] = 50
    THRESHOLD_READS_END: ClassVar[int] = 1050
    THRESHOLD_READS_STEP: ClassVar[int] = 50
    THRESHOLD_READS_EXTRA: ClassVar[tuple[int, ...]] = (10,)

    # Instance attributes
    PROCESS_DIRECTORY: str
    WELL_TILE_LIST: str = 'input/well_tile_list.csv'
    INCLUDE_WELLS_TILES: str | tuple[tuple[str,int], ...] = "all"
    INPUT_DIRECTORY: str = 'input'
    BARCODE_TABLE: str = 'barcodes.csv'
    BARCODE_HAMMING_DISTANCE: int = 0
    AUTOSCALE_PHENOTYPE: bool = False
    PHENOTYPE_INPUT_TAG: str = "ph.tif"
    PHENOTYPE_CYCLE: str | tuple[str, ...] = "ph"
    PHENOTYPE_DAPI_CHANNEL_INDEX: int = 0
    PHENOTYPE_CHANNEL_NAMES: tuple[str,...] =('DAPI',)
    LOCAL_OTSU_FEATURES: bool = False
    SEGMENT_METHOD: Literal["cell_2019", "cellpose", "hybrid"] = "cellpose"
    SBS_CYCLES: tuple[int, ...]

    MODE: Literal[
        "process",
        "paramsearch_segmentation",
        "paramsearch_read-calling",
    ] = "process"
    REQUESTED_FILES: tuple[str, ...] = ()
    REQUESTED_TAGS: ValidTags = (
        "cells.csv",
        "annotate_raw_SBS_mapped_segment.tif",
        "annotate_log_SBS_mapped_segment.tif"
    )
    TEMP_TAGS: ValidTags = ("peaks.tif", "maxed.tif", "std.tif")
    MAGNIFICATION: str = "10X"
    SBS_INPUT_TAG: str = "sbs.tif"
    SBS_CYCLE_FORMAT: str = "c{cycle}"
    SBS_ALIGN_CHANNELS: tuple[Optional[int], Optional[int]] = (1, None)
    REMOVE_CHANNELS_ALIGN: Optional[list[int]] = None
    REMOVE_CHANNELS_SEQ: Optional[list[int]] | int = 0
    ALIGN_WITHIN_CYCLES: bool | tuple[tuple[float,float],...] = True
    SBS_ALIGN_METHOD: Literal["DAPI","SBS_mean"] = "DAPI"
    SBS_ALIGN_NORMALIZATION_PERCENTILE: int = 100
    KEEP_TRAILING: bool = False
    ILLUMINATION_CORRECTION: SbsPhConfig = SbsPhConfig()
    ILLUMINATION_CORRECTION_MODE: Literal["all","well-average"] = "well-average"
    ZPROJECT: SbsPhConfig = SbsPhConfig()
    ZPROJECT_METHOD: Literal["max","laplacian_variance"] = "max"
    ALIGN_PHENOTYPE_CHANNELS: PhAlignConfig = PhAlignConfig()
    TIMELAPSE_ALIGNMENT_FRAMES: int = 10
    CELLPOSE: CellposeConfig = CellposeConfig()
    PREPROCESS_SEGMENTATION: bool = True
    NUCLEUS_AREA: tuple[int, int] = (40, 400)
    NUCLEUS_WATERSHED_SMOOTH: float = 1.35
    THRESHOLD_DAPI: int | Literal["otsu"] = 200
    THRESHOLD_CELL: int | Literal["otsu"] = 600
    THRESHOLD_READS: int | tuple[int, ...]
    BASES: str = "GTAC"
    BASE_CORRECTION: Literal["all","cells","None"] = "cells"
    LOG_SIGMA: int = 1
    LOG_SUMMARIZE: Literal["std","max"] = "std"
    PEAK_WIDTH: int = 5
    MAXED_WIDTH: int = 3
    LOCAL_OTSU_MODE: Literal["tile","well-average","all-average","label_well-average","label_all-average"] = "label_well-average"
    NUCLEUS_PHENOTYPE_FEATURES: tuple[str | tuple[str, str], ...] = (
        "label",  # required to join SBS and phenotype data
        "i",
        "j",
        # channel-independent named features
        "area",
        "bounds",
        "eccentricity",
        "extent",
        "centroid-i",
        "centroid-j",
        "major-axis",
        "minor-axis",
        "orientation",
        "compactness",
        # features defined by channel
        # list of [indexed feature name,output feature name], ops.features.indexed_feature_names
        # e.g., ['c0_mean','dapi_mean'] extracts the mean intensity of channel 0, which in the final table is named 'dapi_mean'
        ("c0_mean", "dapi_mean"),
        ("c0_max", "dapi_max"),
        ("c0_min", "dapi_min"),
        ("c0_int", "dapi_int"),
        ("c0_std", "dapi_std"),
        ("c0_10th-percentile", "dapi_10th-percentile"),
        ("c0_lower-quartile", "dapi_lower-quartile"),
        ("c0_mad", "dapi_mad"),
        ("c0_upper-quartile", "dapi_upper-quartile"),
        ("c0_90th-percentile", "dapi_90th-percentile"),
        # features defined by two channels
        # same format as above, with a prefix of two channel indices
        ("c0c1_corr", "dapi_af488_corr"),
    )
    CELL_PHENOTYPE_FEATURES: tuple[str | tuple[str, str], ...] = (
        # same format as above
        "label",  # required to join SBS and phenotype data
        "i",
        "j",
        # channel-independent named features
        "area",
        "bounds",
        "eccentricity",
        "extent",
        "centroid-i",
        "centroid-j",
        "major-axis",
        "minor-axis",
        "orientation",
        "compactness",
        # features defined by channel
        ("c0_mean", "dapi_mean"),
        ("c0_max", "dapi_max"),
        ("c0_min", "dapi_min"),
        ("c0_int", "dapi_int"),
        ("c0_std", "dapi_std"),
        ("c0_10th-percentile", "dapi_10th-percentile"),
        ("c0_lower-quartile", "dapi_lower-quartile"),
        ("c0_mad", "dapi_mad"),
        ("c0_upper-quartile", "dapi_upper-quartile"),
        ("c0_90th-percentile", "dapi_90th-percentile"),
        # features defined by two channels
        ("c0c1_corr", "dapi_af488_corr"),
    )
    DISPLAY_RANGES: dict[str, tuple[int, int] | tuple[tuple[int, int], ...]] = field(
        default_factory=lambda: {
            "DAPI": (200, 4000),
            "SBS_G": (300, 1500),
            "SBS_T": (300, 1100),
            "SBS_A": (150, 2000),
            "SBS_C": (200, 3500),
            "PH": ((150,750),(150,400)),
        }
    )
    LUTS: dict[str, str | tuple[str, ...]] = field(
        default_factory=lambda: {
            "DAPI": 'GRAY',
            "SBS_G": 'GREEN',
            "SBS_T": 'RED',
            "SBS_A": 'MAGENTA',
            "SBS_C": 'CYAN',
            "PH": ('MAGENTA','GREEN'),
        }
    )
    QC_PLOTTING: QcPlottingConfig = QcPlottingConfig()
    ANNOTATE_CELL_CALLS_LABEL_QUERIES: tuple[str, ...] = (
        'gene_symbol_0=="nontargeting"',
        'gene_symbol_0!="nontargeting"'
    )
    ANNOTATE_READ_FILTER: bool = False

    # Non-init attributes (set in __post_init__)
    _PARAMSPACES: Paramspaces = field(init=False)
    CONVERT_SBS: bool = field(init=False)
    SBS_RAW_TAG: Optional[str] = field(init=False)
    CONVERT_PH: bool = field(init=False)
    PHENOTYPE_RAW_TAG: Optional[str] = field(init=False)

    def __post_init__(self):
        self.init_paramspaces()
        self.init_sbs_input_tag()
        self.init_phenotype_input_tag()
        self.init_local_otsu()

    @classmethod
    def from_snakemake_config(cls, snakemake_config: dict[str, Any]) -> Self:
        """Construct instance from Snakemake config object.

        This constructor makes use of dacite to recursively
        create the dataclass objects. Dacite delegates validation
        to Pydantic. Dacite will raise an error if there are
        unexpected keys in the configuration (presumably typos).

        Args:
            snakemake_config: Snakemake configuration (`config` object).

        Returns:
            OPS configuration object.
        """
        # During parallelized runs, Snakemake will repeatedly run this.
        # We only want to log the config in the root Snakemake process.
        current_process = psutil.Process()
        parent_process = current_process.parent()
        parent_process_cmd = " ".join(parent_process.cmdline())
        is_root_process = "snakemake" not in parent_process_cmd

        if is_root_process:
            logger.info(f"Snakemake config (pre-validation): {snakemake_config}")
            logger.info("Parsing and validating Snakemake config...")

        dacite_config = Config(strict=True, check_types=False)
        ops_config = from_dict(cls, snakemake_config, dacite_config)

        if is_root_process:
            logger.info(f"Resolved OPS config (post-validation): {ops_config.to_dict()}")
        return ops_config

    @staticmethod
    def dict_factory(x) -> dict[str, Any]:
        """Dictionary factory for omitting private attributes.
        
        Returns:
            Dictionary of public attributes (without leading underscore).
        """
        return { k: v for (k, v) in x if not k.startswith("_") }

    def to_dict(self) -> dict[str, Any]:
        """Serialize instance to dictionary recursively.

        Returns:
            Configuration instance as a nested dictionary.
        """
        return asdict(self, dict_factory=self.dict_factory)

    @field_validator("WELL_TILE_LIST")
    def check_files(cls, v: str):
        """Check that the file exists."""
        if not os.path.exists(v) or not os.path.isfile(v):
            raise ValueError(f"File {v} does not exist")
        return v

    @model_validator(mode="after")
    def check_mode_and_wells_tiles(cls, m: Self):
        """Check that MODE and INCLUDE_WELLS_TILES are consistent."""
        if m.INCLUDE_WELLS_TILES == "all":
            if m.MODE in {"paramsearch_segmentation", "paramsearch_read-calling"}:
                message = (
                    'MODE="paramsearch_segmentation" or MODE="paramsearch_read-calling"'
                    "should not be run with all wells and tiles. Change the "
                    "INCLUDE_WELLS_TILES parameters to include only a subset of images."
                )
                raise ValueError(message)
        return m

    @model_validator(mode="after")
    def check_no_threshold_lists_for_process_mode(cls, m: Self):
        """Check that attributes aren't lists for 'process' MODE."""
        if m.MODE == "process":
            for attr in ["THRESHOLD_DAPI", "THRESHOLD_CELL", "THRESHOLD_READS"]:
                value = getattr(m, attr)
                if isinstance(value, ListLike):
                    raise ValueError(f'{attr} cannot be lists for MODE="process"')
        return m

    @model_validator(mode="after")
    def check_no_nested_lists_in_nucleus_area_for_process_mode(cls, m: Self):
        """Check that NUCLEUS_AREA does not contain nested list for 'process' MODE."""
        if m.MODE == "process" and isinstance(m.NUCLEUS_AREA[0], ListLike):
            message = 'NUCLEUS_AREA cannot be a list of lists for MODE="process"'
            raise ValueError(message)
        return m

    def init_paramspaces_segmentation(self) -> Paramspaces:
        """Generate paramspaces for segmentation parameter search."""

        if isinstance(self.THRESHOLD_DAPI, ListLike):
            # user supplied values to test
            thresholds_dapi = self.THRESHOLD_DAPI
        else:
            # default behavior
            thresholds_dapi = np.arange(
                self.THRESHOLD_DAPI - self.THRESHOLD_RANGE_START,
                self.THRESHOLD_DAPI + self.THRESHOLD_RANGE_END,
                self.THRESHOLD_RANGE_STEP,
                dtype=int,
            )

        if isinstance(self.NUCLEUS_AREA[0], ListLike):
            # user supplied values to test
            nucleus_areas = self.NUCLEUS_AREA
        else:
            # default, only test given `NUCLEUS_AREA` to keep grid search manageable
            nucleus_areas = [self.NUCLEUS_AREA]

        if isinstance(self.THRESHOLD_CELL, ListLike):
            # user supplied values to test
            thresholds_cell = self.THRESHOLD_CELL
        else:
            # default behavior
            thresholds_cell = np.arange(
                self.THRESHOLD_CELL - self.THRESHOLD_RANGE_START,
                self.THRESHOLD_CELL + self.THRESHOLD_RANGE_END,
                self.THRESHOLD_RANGE_STEP,
                dtype=int,
            )

        df_nuclei_segmentation = pd.DataFrame(
            [
                {
                    "THRESHOLD_DAPI": t_dapi,
                    "NUCLEUS_AREA_MIN": n_area_min,
                    "NUCLEUS_AREA_MAX": n_area_max,
                }
                for t_dapi, (n_area_min, n_area_max) in product(
                    thresholds_dapi, nucleus_areas
                )
            ]
        )

        df_cell_segmentation = pd.DataFrame(
            thresholds_cell, columns=["THRESHOLD_CELL"]
        )

        nuclei_segmentation_paramspace = Paramspace(
            df_nuclei_segmentation,
            filename_params=[
                "THRESHOLD_DAPI",
                "NUCLEUS_AREA_MIN",
                "NUCLEUS_AREA_MAX",
            ],
        )

        cell_segmentation_paramspace = Paramspace(
            df_cell_segmentation, filename_params=["THRESHOLD_CELL"]
        )

        self.REQUESTED_FILES = ()
        self.REQUESTED_TAGS = (
            f"segmentation_summary.{nuclei_segmentation_instance}."
            f'{"_".join(cell_segmentation_paramspace.instance_patterns)}.tif'
            for nuclei_segmentation_instance in nuclei_segmentation_paramspace.instance_patterns
        )
        self.TEMP_TAGS = (
            f"nuclei.{nuclei_segmentation_paramspace.wildcard_pattern}.tif",
            f"cells.{nuclei_segmentation_paramspace.wildcard_pattern}.{cell_segmentation_paramspace.wildcard_pattern}.tif",
        )

        return Paramspaces(
            NUCLEI_SEGMENTATION=nuclei_segmentation_paramspace,
            CELL_SEGMENTATION=cell_segmentation_paramspace
        )

    def init_paramspaces_readcalling(self) -> Paramspaces:
        """Generate paramspaces for read-calling parameter search."""

        if isinstance(self.THRESHOLD_READS, ListLike):
            # user supplied values to test
            thresholds_reads = self.THRESHOLD_READS
        else:
            # default behavior
            thresholds_reads = np.concatenate(
                [
                    np.array(self.THRESHOLD_READS_EXTRA, dtype=int),
                    np.arange(
                        self.THRESHOLD_READS_START,
                        self.THRESHOLD_READS_END,
                        self.THRESHOLD_READS_STEP,
                        dtype=int
                    ),
                ]
            )

        df_read_thresholds = pd.DataFrame(
            thresholds_reads, columns=["THRESHOLD_READS"]
        )

        read_calling_paramspace = Paramspace(
            df_read_thresholds, filename_params=["THRESHOLD_READS"]
        )

        self.REQUESTED_FILES = (
            "tables/paramsearch_read-calling.summary.csv",
            "tables/paramsearch_read-calling.summary.pdf",
        )
        self.REQUESTED_TAGS = ()
        self.TEMP_TAGS = (
            f"bases.{read_calling_paramspace.wildcard_pattern}.csv",
            f"reads.{read_calling_paramspace.wildcard_pattern}.csv",
        )

        return Paramspaces(READ_CALLING=read_calling_paramspace)

    def init_paramspaces(self) -> None:
        """Generate Snakemake paramspaces for parameter search."""
        if self.MODE == "paramsearch_segmentation":
            self._PARAMSPACES = self.init_paramspaces_segmentation()
        elif self.MODE == "paramsearch_read-calling":
            self._PARAMSPACES = self.init_paramspaces_readcalling()
        else:
            self._PARAMSPACES = Paramspaces()
    
    @property
    def PARAMSPACES(self) -> Paramspaces:
        return self._PARAMSPACES

    def init_sbs_input_tag(self) -> None:
        """Update SBS_INPUT_TAG if file conversion is needed."""
        if self.SBS_INPUT_TAG.endswith('tif'):
            self.CONVERT_SBS = False
            self.SBS_RAW_TAG = None
        else:
            self.CONVERT_SBS = True
            self.SBS_RAW_TAG = self.SBS_INPUT_TAG
            tag_path = PurePath(self.SBS_INPUT_TAG)
            self.SBS_INPUT_TAG = tag_path.with_suffix('.tif').as_posix()

    def init_phenotype_input_tag(self) -> None:
        """Update PHENOTYPE_INPUT_TAG if file conversion is needed."""
        if self.PHENOTYPE_INPUT_TAG.endswith('tif'):
            self.CONVERT_PH = False
            self.PHENOTYPE_RAW_TAG = None
        else:
            self.CONVERT_PH = True
            self.PHENOTYPE_RAW_TAG = self.PHENOTYPE_INPUT_TAG
            tag_path = PurePath(self.PHENOTYPE_INPUT_TAG)
            self.PHENOTYPE_INPUT_TAG = tag_path.with_suffix('.tif').as_posix()
    
    def init_local_otsu(self) -> None:
        """Update LOCAL_OTSU if relevant feature is requested."""
        def check_for_otsu(features) -> bool:
            for f in features:
                if isinstance(f,tuple):
                    f = f[0]
                if 'localotsu' in f:
                    return True
            return False
                
        if check_for_otsu(self.NUCLEUS_PHENOTYPE_FEATURES)|check_for_otsu(self.CELL_PHENOTYPE_FEATURES):
            self.LOCAL_OTSU_FEATURES = True

@dataclass(kw_only=True)
class PhenotypeOnlyConfig(OpsConfig):
    SBS_CYCLES: Optional[tuple[int, ...]]# = (1,)
    MODE: Literal[
        "process",
        "paramsearch_segmentation",
    ] = "process"
    THRESHOLD_READS: Optional[tuple] # = 0
