# Finnish Flood Observatory

Compare three aligned radar scenes, swipe between the first two, toggle change layers and export real georeferenced masks. The reference is reserved for scoring.

![Desktop view](docs/preview.png)

## First run from GitHub

Use Python 3.11 in an isolated environment. Run these commands from the repository directory in PowerShell.

```powershell
python -m pip install -r requirements-studio.txt
python prepare_example.py
$env:NEWGEN_DATA = (Resolve-Path .example-data).Path
python studio.py serve
```

Open [the local app](http://127.0.0.1:8806/) and stop it with Ctrl+C. For macOS or Linux, use `export NEWGEN_DATA="$PWD/.example-data"` in place of the PowerShell assignment. In the same environment, `python studio.py run` returns JSON. The setup script is a one-time step.

The setup generates a fictional river using three aligned dB rasters. It exercises classification and export without downloading satellite data. The real Muonio evidence and georeferenced inputs used in the validation section are separate. The preview contains modified Copernicus Sentinel data (2020) and Statistics Finland boundaries.

### Workstation setup

The development workspace keeps the larger study files outside Git. To use them, unset NEWGEN_DATA or set it to the full input directory. Some integration tests require those files and report skips on a standalone checkout.

Use the `rapid-flood-map` environment on this workstation. From this folder, run the following in PowerShell.

```powershell
& "$HOME\anaconda3\envs\rapid-flood-map\python.exe" -B studio.py serve
```

Open [the application](http://127.0.0.1:8806/). The server binds to loopback only. Stop with Ctrl+C. Use the same interpreter for batch operation and tests.

```powershell
python studio.py run
python studio.py run --request request.json --out result.json
python -m unittest -v test_engine
```

The first batch command uses the reference workflow. The second reads a UTF-8 JSON object and creates a new file. The default data location is two levels above this repository under `datasets/06`. Set NEWGEN_DATA to override. Keep sensitive source files, outputs and large weights outside Git.

## Reproduce the Muonio comparison

```powershell
python run_pipeline.py --series ../../datasets/06 --out ../../scratch/my-muonio --thr-s1 -17 --change 3
python -m unittest -v test_engine test_legacy
```

Supply single-band, projected metre-grid calibrated dB rasters named pre.tif, peak.tif and post.tif. Untagged units mean you confirm dB. Optional reference.tif and muonio.tif are aligned 0/1 masks for new water and a boundary. A request can instead specify individual `pre`, `peak`, `post`, `reference` and `municipality` paths. Only common valid pixels count. Keep the output folder new. The analysis holds the crop in memory.

A five-point cross median suppresses speckle except at edges and gaps. Existing water means the baseline was at or below the cut. New water also requires the baseline above the cut and an event drop of at least 3 dB. Remaining pixels still meet the water cut on the last date. The yellow overlay marks disagreements across ±1 dB. Outputs include water_mask.tif for all event water, flood_mask.tif for newly wet pixels, existing.tif, remaining.tif, uncertain.tif and metrics.json. Nodata is 255.

The original `--iceye` and `--s1` options accept two calibrated dB GeoTIFFs, optionally with `--ref` binary water labels. Single-date iceye_pipeline, iceye_fixed_pipeline and iceye_memory_safe also measure water only despite historical filenames. Percentile forcing is disabled. See --help. Use a fresh folder and crops that fit memory.

Contains modified Copernicus Sentinel data (2020). Sentinel-1B RTC VV, orbit 51 on May 28, June 9 and June 21. Event date need not be the peak. Reference from EU Copernicus EMSR441 AOI02 MONIT04, ITHACA and e-GEOS. Municipal mask from Statistics Finland 2020, CC BY 4.0. Local input notes and hashes accompany the rasters.

## Evidence and limits

Fourteen tests passed including 100 ten-metre pixels equalling one hectare, stable dry and wet controls, invalid registration and legacy sensor inputs. Muonio replay at −17 dB with a 3 dB drop detected 228.20 ha new and 69.59 ha still wet. Inside the municipal crop 132.51 ha compared with 137.91 ha in EMS. Whole-crop agreement F1 0.493 and IoU 0.327. The reference shares the event radar. ±1 dB changes the estimate to 197.60–240.80 ha.

**Remaining work.** Obtain independent labels and a longer dry-season baseline. Treat this as a sensitivity study. The single-date ICEYE path has synthetic checks only.

Browser measurements and screenshots for this workstation are in the programme evidence folder under 06. The screenshot is a local example. See [the plan](PLAN.md) for source lineage and intended validation. Preserve attribution to Juhani Merilehto. The original authors and institutions assume no liability for results. Original notices and dataset restrictions continue to apply.
