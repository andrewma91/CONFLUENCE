# CONFLUENCE

Official repository for CONFLUENCE, an empirical evaluation framework for whether graph neural network structure and cross-scale climate attention improve weekly-to-seasonal watershed ecosystem forecasting. Accepted at GeoAI '26.

## Overview

CONFLUENCE tests spatial structure assumptions on the Potomac River watershed (2010-2023) using a leakage-safe temporal split, a tuned LSTM baseline, and controlled ablations.

- Topological Ablation: Random-edge controls significantly outperform the geographic k-NN graph ($t = 4.12, p = .001$). Self-loops alone capture most of the performance gain over sequence baselines.
- Cross-Scale Attention: Cross-scale fusion adds no significant benefit over a local-only GCN encoder at matched capacity ($t = 0.92, p = .38$).
- Data Quality Guards: Includes regression tests for data-pipeline errors like out-of-basin gauges and constant-valued feature copying.


* v1 preprint: https://www.researchsquare.com/article/rs-11081048/v1
* Accepted geoAI: https://doi.org/10.1145/3849726.3856092

@inproceedings{ma2026confluence,
  title={CONFLUENCE: Does Cross-Scale Graph Attention Help Watershed Vegetation Forecasting?},
  author={Ma, Andrew},
  booktitle={The 9th International Workshop on AI for Geographic Knowledge Discovery (GeoAI '26)},
  year={2026}
}
