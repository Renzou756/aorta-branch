"""Figures for every phase, saved as PNG files the report can reuse.

Each ``plot_*`` function takes a phase's tables or images, returns a matplotlib figure, and
(if ``save_to`` is given) also writes it as a PNG. The two resolution groups always get the
same two colours.

Image views are reoriented to LPS for display only, so every case is shown the
same way: axial slices with the patient's right on the viewer's left and
anterior at the top (radiological convention), coronal and sagittal views with
superior at the top.

One module per phase (``plotting.phase1`` ... ``plotting.phase4``); every figure is also
available here as ``plotting.<name>``, as the notebooks and scripts use it.
"""

from aorta_branch.plotting._common import (
    CT_WINDOW_HU,
    GROUP_COLOURS,
    MASK_COLOUR,
    save,
)
from aorta_branch.plotting.phase1 import (
    LEVEL_COLOURS,
    coronal_slab_mip,
    make_gallery,
    plot_case_views,
    plot_contact_sheet,
    plot_coverage,
    plot_diameter_profiles,
    plot_edge_profiles,
    plot_flag_table,
    plot_lumen_hu,
    plot_noise,
    plot_peri_aortic_hu,
    plot_prepared_contact_sheet,
    plot_spacing,
)
from aorta_branch.plotting.phase2 import (
    CROP_COLOUR,
    CUTOFF_COLOUR,
    REMOVED_COLOUR,
    TISSUE_COLOUR,
    VALID_COLOUR,
    Origin,
    Outlines,
    patient_window,
    plot_clipping,
    plot_crop_box,
    plot_denoise_comparison,
    plot_denoise_overview,
    plot_fill_cleanup,
    plot_grid_closeup,
    plot_level_histograms,
    plot_mask_cleanup,
    plot_resample_tilt,
    plot_sweep,
    slab_and_axial,
)
from aorta_branch.plotting.phase3 import (
    BLOCKED_COLOUR,
    FACE_COLOUR,
    plot_ends,
    plot_match_curve,
)
from aorta_branch.plotting.phase4 import (
    RUN_LABELS,
    plot_memory_trace,
    plot_run_scatter,
)

__all__ = [
    "BLOCKED_COLOUR",
    "CROP_COLOUR",
    "CT_WINDOW_HU",
    "CUTOFF_COLOUR",
    "FACE_COLOUR",
    "GROUP_COLOURS",
    "LEVEL_COLOURS",
    "MASK_COLOUR",
    "Origin",
    "Outlines",
    "REMOVED_COLOUR",
    "RUN_LABELS",
    "TISSUE_COLOUR",
    "VALID_COLOUR",
    "coronal_slab_mip",
    "make_gallery",
    "patient_window",
    "plot_case_views",
    "plot_clipping",
    "plot_contact_sheet",
    "plot_coverage",
    "plot_crop_box",
    "plot_denoise_comparison",
    "plot_denoise_overview",
    "plot_diameter_profiles",
    "plot_edge_profiles",
    "plot_ends",
    "plot_fill_cleanup",
    "plot_flag_table",
    "plot_grid_closeup",
    "plot_level_histograms",
    "plot_lumen_hu",
    "plot_mask_cleanup",
    "plot_match_curve",
    "plot_memory_trace",
    "plot_noise",
    "plot_peri_aortic_hu",
    "plot_prepared_contact_sheet",
    "plot_resample_tilt",
    "plot_run_scatter",
    "plot_spacing",
    "plot_sweep",
    "save",
    "slab_and_axial",
]
