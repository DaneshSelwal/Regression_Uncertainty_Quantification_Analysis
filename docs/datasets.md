---
title: "Additional datasets"
description: >-
  Eight further engineering and environmental regression datasets (noise, pile, pile settlement, scour, sediment load, streamflow, water quality) run through the same uncertainty-quantification pipeline.
---

# Additional datasets

The same pipeline was run on eight further engineering and environmental datasets. Each folder holds its data, notebooks,
executed copies and Excel results, organised like the Concrete folder.

| Dataset | Domain | Target (column) | Features | Train / test | Folder |
|---|---|---|--:|--:|---|
| Noise | Environmental acoustics | Equivalent continuous sound level (`Leq`) | 5 | 168 / 60 | [`noise_uncertainty_analysis`](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/tree/version2.0/examples/noise_uncertainty_analysis) |
| Pile | Geotechnical engineering: piles | `Total` | 7 | 81 / 24 | [`pile_uncertainty_analysis`](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/tree/version2.0/examples/pile_uncertainty_analysis) |
| Pile settlement | Geotechnical engineering: piles | Measured settlement (`S_exp`) | 8 | 371 / 186 | [`pile_settlement_uncertainty_analysis`](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/tree/version2.0/examples/pile_settlement_uncertainty_analysis) |
| Scour | Hydraulic engineering | Scour depth (`Scour`) | 7 | 154 / 78 | [`scour_uncertainty_analysis`](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/tree/version2.0/examples/scour_uncertainty_analysis) |
| Sediment load | Hydrology | Sediment load at time t (`St`) | 3 | 1,095 / 365 | [`sediment_load_uncertainty_analysis`](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/tree/version2.0/examples/sediment_load_uncertainty_analysis) |
| Streamflow | Hydrology / water quality | Total dissolved solids (`TDS`) | 4 | 192 / 96 | [`streamflow_uncertainty_analysis`](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/tree/version2.0/examples/streamflow_uncertainty_analysis) |
| Water quality (EWQI) | Groundwater quality | Pre-monsoon entropy water quality index (`Pre monsoon EWQI`) | 14 | 47 / 47 | [`water_quality_ewqi_uncertainty_analysis`](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/tree/version2.0/examples/water_quality_ewqi_uncertainty_analysis) |
| Water quality (WQI) | Water quality | Water quality index (`WQI`) | 151 | 190 / 82 | [`water_quality_wqi_uncertainty_analysis`](https://github.com/DaneshSelwal/Regression_Uncertainty_Quantification_Analysis/tree/version2.0/examples/water_quality_wqi_uncertainty_analysis) |

Dataset-specific settings are listed in [`docs/DATASET_PARAMETERS.md`](DATASET_PARAMETERS.md).

## Results by dataset

- [Noise](examples/noise/index.md)
- [Pile](examples/pile/index.md)
- [Pile settlement](examples/pile_settlement/index.md)
- [Scour](examples/scour/index.md)
- [Sediment load](examples/sediment_load/index.md)
- [Streamflow](examples/streamflow/index.md)
- [Water quality (EWQI)](examples/water_quality_ewqi/index.md)
- [Water quality (WQI)](examples/water_quality_wqi/index.md)
