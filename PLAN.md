# 06 · Finnish Flood Observatory

## Purpose and compatibility

Measure new inundation separately from permanent water. Retain GeoTIFF and metrics outputs. Avoid any forced water threshold, invalid CRS guess or resize.

## Implementation

Map with synchronized before, peak and recovery rasters, local boundaries, change overlays, uncertainty and municipal breakdown. Work with calibrated aligned data. Keep nodata out of totals.

Extend SAR-flood-detection on a local new-gen branch. Preserve the upstream base and keep original command entry points working.

Use the same tested Python core for the loopback web app and batch CLI. Keep long jobs away from interaction handlers. Persist reproducible outputs and never silently substitute fixtures for missing inputs.

## Milestones and evidence

1. Inspect upstream code, pin data, record baseline and risks.
2. Test the computation and file interfaces independently of the browser.
3. Build the interface around a representative real example.
4. Verify edge cases, run offline, measure time and memory, inspect desktop and mobile layouts.
5. Record reproducible commands, screenshots, limitations and the next step. Commit locally.

Synthetic 10×10 wet pixels at 10 m equal one hectare. Reject invalid alignment, pass no-change and permanent-water controls. Replay a real Finnish flood. Assess label independence before reporting accuracy.

## Source revisions

- [SAR-flood-detection](https://github.com/juhanimerilehto/SAR-flood-detection/tree/3edef7cb87f4891314327e393c4678aff810e1f0) · main · `3edef7cb87f4891314327e393c4678aff810e1f0`
- [paikkatieto-kunnat-suomi](https://github.com/juhanimerilehto/paikkatieto-kunnat-suomi/tree/6e68f78297b10395f27f1f9bcb3161a67f9370c9) · main · `6e68f78297b10395f27f1f9bcb3161a67f9370c9`

Retain attribution and source-specific notices. Do not publish external data, private inputs or model weights as code.
Current status · Partially verified. Obtain independent labels and a longer dry-season baseline. Treat this as a sensitivity study. The single-date ICEYE path has synthetic checks only.

Review build · Keep large files, private sources and full study inputs separate. Use the new-gen review branch without changing the existing default branch.
