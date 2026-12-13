# Rapid post-drought canopy greening conceals persistent streamflow and groundwater deficits across global river basins

[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.26151701.svg)](https://doi.org/10.5281/zenodo.26151701)
[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.26151744.svg)](https://doi.org/10.5281/zenodo.26151744)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](environment.yml)

Official analysis, econometric de-confounding, Earth system model (ESM) projection, and visualization codebase for the manuscript:

> **Cao, H.** *Rapid post-drought canopy greening conceals persistent streamflow and groundwater deficits across global river basins.* (Submitted to *Nature Water*).

---

## 1. Overview

Operational drought monitoring widely relies on satellite vegetation greenness, implicitly assuming that resurgent canopies signal restored water supplies. This repository implements a five-tier observational and CMIP6 synthesis free of precipitation-minus-evapotranspiration ($P - \mathrm{ET}$) circularity across:

1. **Daily stream & baseflow gauges:** 4,638 Caravan catchments (2.50 million gauge-months; two-parameter Eckhardt and phase-compensated three-pass Lyne-Hollick digital filtering, supplemented by 134 qualified CAMELS-AUS v2 catchments in continental accounting);
2. **In situ daily groundwater wells:** 1,824 continuous daily recorder boreholes across 47 US states from USGS NWIS (`parameterCd=72019`, 547,200 well-months);
3. **Regional gravimetric storage:** 2,183 HydroBASINS Level-05 basins from CSR RL06.3 and JPL RL06.3v04 GRACE/GRACE-FO mascons, paired with four-ensemble residual groundwater-dominated storage anomalies (`GWSA`);
4. **Observed reservoir operations:** 241 gauged dams from ResOpsUS (1,045 severe droughts; 868 physical storage mass-balance closure episodes);
5. **Operational drought-coverage records:** 25 years (2000-2024) of weekly U.S. Drought Monitor (USDM) county drought-coverage series across 3,109 contiguous US counties;
6. **Coupled climate models:** 10 CMIP6 ESMs spanning 9 modelling families (including a strictly homogeneous 7-ESM core natively archiving `gpp`, `tran`, `mrro`, `mrros`, `mrso`, and `snw`) projected onto all 4,734 non-overlapping global HydroBASINS Level-05 land polygons (`134.97 x 10^6 km^2`).

---

## 2. System Requirements & Installation

- **Operating System:** Linux (tested on Ubuntu 22.04 LTS / WSL2) or macOS.
- **Hardware:** Standard workstation CPU (8+ cores, >= 32 GB RAM recommended for full global daily hydrograph filtering and CMIP6 cloud streaming; >= 8 GB RAM suffices to reproduce all tables and figures from processed basin ledgers). No GPU is required.
- **Dependencies:** All exact package versions are locked in [`environment.yml`](environment.yml).

```bash
git clone https://github.com/HongyeCao/global-green-blue-rewetting.git
cd global-green-blue-rewetting
conda env create -f environment.yml
conda activate nw_rewet
```

*Typical environment installation time on a standard desktop connection: **3-5 minutes**.*

---

## 3. Repository Structure

```text
global-green-blue-rewetting/
├── environment.yml          # Conda environment specification
├── RUN_ORDER.md             # Step-by-step execution order & script manifest
├── SHA256SUMS.txt           # SHA-256 cryptographic checksums for code integrity
├── LICENSE                  # MIT open-source license
└── code/
    ├── mvp/                 # Initial meteorological drought catalogues (SPEI-3) & baseline panels
    ├── phase2/              # Daily Eckhardt/Lyne-Hollick baseflow separation, 360-spec zero-PET
    │                        # Gringorten SPI-3/SPI-6 multiverse, 4-ensemble GWSA, & spatial conservation
    ├── phase5/              # 1,824 USGS daily boreholes, termination-season/PET FEs, conditional flux
    │                        # elasticity, p10 counterfactual decomposition, 25-yr USDM, & 10-ESM CMIP6
    ├── phase6/              # Pre-drought/lead placebo falsification, ResOpsUS storage mass-balance closure,
    │                        # homogeneous 7-ESM core audit, 4-term exposure closure, & spatial map ledgers
    ├── production/          # Locked summary ledgers & zero-collision vector rendering for Main Figs. 1-6,
    │                        # Extended Data Figs. 1-8, and Supplementary Figs. 1-25
    └── manuscript/          # Automated LaTeX table builders, Source_Data.xlsx exporter, & consistency audit
```

---

## 4. Reproduction Instructions & Expected Runtime

Detailed script-by-script execution commands are documented in [`RUN_ORDER.md`](RUN_ORDER.md).

1. **Verify script integrity:**
   ```bash
   sha256sum -c SHA256SUMS.txt
   ```
2. **Fast reproduction of figures, tables, and `Source_Data.xlsx` (from processed basin ledgers):**
   Run the figure-rendering and table-building scripts in `code/production/` and `code/manuscript/` per `RUN_ORDER.md` (*expected runtime: **~2-4 minutes** on a standard desktop CPU*).
3. **Full end-to-end pipeline reproduction (from raw daily gauges, boreholes, mascons, and Pangeo CMIP6 cloud Zarr stores):**
   Execute `code/mvp/` -> `code/phase2/` -> `code/phase5/` -> `code/phase6/` -> `code/production/` sequentially per `RUN_ORDER.md` (*expected runtime: **~2.5-4 hours** depending on network bandwidth*).

---

## 5. Data Availability

All primary observational and climate-model archives analysed in this study are publicly accessible:
- **Caravan v1.5 daily streamflow:** https://doi.org/10.5281/zenodo.14673536
- **USGS NWIS daily groundwater boreholes (`72019`):** https://waterservices.usgs.gov/nwis/dv/ & https://api.waterdata.usgs.gov/ogcapi/v0/
- **HydroBASINS & BasinATLAS v1.0:** https://www.hydrosheds.org/hydroatlas
- **CSR & JPL GRACE/GRACE-FO RL06.3 mascons:** https://www2.csr.utexas.edu/grace & https://grace.jpl.nasa.gov
- **GOSIF v2 GPP & MODIS MCD43C4 v061 NIRv:** https://globalecology.unh.edu/data/GOSIF.html & https://lpdaac.usgs.gov/products/mcd43c4v061/
- **GLEAM4 & PML-v2.2a transpiration:** https://www.gleam.eu & Google Earth Engine (`projects/pml_evapotranspiration/PML/OUTPUT/PML_V22a`)
- **GLDAS-2.1 Noah & ERA5-Land:** `NASA/GLDAS/V021/NOAH/G025/T3H` & `ECMWF/ERA5_LAND/MONTHLY_AGGR`
- **ResOpsUS reservoir operations:** https://doi.org/10.5281/zenodo.5893641
- **U.S. Drought Monitor county series:** https://droughtmonitor.unl.edu/DmData/DataDownload.aspx
- **Pangeo CMIP6 cloud archive:** https://storage.googleapis.com/cmip6/pangeo-cmip6.csv

Processed basin-level recovery ledgers and `Source_Data.xlsx` are permanently archived at Zenodo (https://doi.org/10.5281/zenodo.26151744), paired with the archived code release (https://doi.org/10.5281/zenodo.26151701).

---

## 6. License & Contact

Released under the [MIT License](LICENSE). Contact: **Hongye Cao** (`caohy@chd.edu.cn`).
