# Reproducibility & Execution Guide (`global-green-blue-rewetting`)

**Manuscript:** *Rapid post-drought canopy greening conceals persistent streamflow and groundwater deficits across global river basins* (*Nature Portfolio*)  
**Author:** Hongye Cao (Xianyang Normal University & Chang'an University; `caohy@chd.edu.cn`)  
**Repository:** `https://github.com/HongyeCao/global-green-blue-rewetting`

## 1. Environment Setup
```bash
conda env create -f environment.yml
conda activate global-green-blue-rewetting
```

## 2. Deterministic Pipeline Execution Order
1. **Methodological Stress-Test & Epoch-Local Baseline Suite**
   - `python code/mvp/05_mvp_audit_stress_tests.py`
2. **Hydrograph Separation, Physiography, Vertical GWSA, ResOpsUS, PML-v2, Multiverse & Iconic Cases**
   - `python code/phase2/01_daily_baseflow_separation.py`
   - `python code/phase2/02_hydrogeology_biome_modulators.py`
   - `python code/phase2/03_vertical_twsa_gwsa_cascade.py`
   - `python code/phase2/04_observed_reservoir_operations.py`
   - `python code/phase2/05_orthogonal_et_pmlv2_validation.py`
   - `python code/phase2/06_water_security_volume_exposure_ledger.py`
   - `python code/phase2/07_multiverse_specification_curve.py`
   - `python code/phase2/08_iconic_drought_case_studies.py`
3. **In-Situ USGS Boreholes, Seasonal/Radiative FE + Tripartite Law, Official USDM Blind Spot & CMIP6 Projections**
   - `python code/phase5/01_insitu_groundwater_boreholes.py`
   - `python code/phase5/02_seasonal_fe_and_tripartite_law.py`
   - `python code/phase5/03_usdm_operational_blindspot.py`
   - `python code/phase5/05_cmip6_watershed_diagnosis_and_projections.py`
4. **Authoritative Ledger Lock & All 36 Vector Figures (6 Main + 8 Extended Data + 22 Supplementary)**
   - `python code/production/01_compile_manuscript_statistics.py`
   - `python code/production/02_compile_fortress_si_and_lock_ledger.py`
   - `python code/production/03_plot_6_main_figures.py`
   - `python code/production/04_plot_8_extended_data_figures.py`
   - `python code/production/05_plot_22_supplementary_figures.py`
5. **Automated 25-Table LaTeX Generation, 15-Sheet `Source_Data.xlsx` & PDF Audit**
   - `python code/manuscript/01_build_latex_tables.py`
   - `python code/manuscript/02_compile_and_audit_pdfs.py`
