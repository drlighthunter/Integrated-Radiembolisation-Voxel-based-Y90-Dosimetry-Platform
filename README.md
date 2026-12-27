---
title: Integrated Radiembolisation Dosimetry
emoji: ☢️
colorFrom: red
colorTo: yellow
sdk: docker
pinned: false
---

# DrLighthunter Integrated Y90 Radioembolisation Dosimetry

Standalone web platform for interventional radiology Y-90 radioembolization planning/dosimetry.

Designed as a single workflow:
1. **Imaging & segmentation** — upload planning imaging (CBCT angio / triphasic CT / MRI) as DICOM ZIP or NRRD/NIfTI, create/upload liver and tumor masks, calculate volumes.
2. **SPECT / lung shunt & T:N** — upload SPECT/MAA DICOM or NRRD, compute lung shunt fraction and tumor-to-normal ratio from counts (or enter manually).
3. **MIRD / voxel dosimetry** — partition/MIRD mean-dose calculation (liver, tumor, normal liver, lung) and voxel dose map from SPECT + segmentation.
4. **Product ordering & printable report** — SIR-Spheres / TheraSphere / BhabhaSpheres activity planning (GBq or mCi) and a printable dosimetry calculation sheet.

> **Important:** Research/support tool only. Not a cleared medical device. Verify segmentations, volumes, LSF/T:N, assumptions, and all calculations against your clinical protocol and manufacturer IFU before treatment.

## Features

- **DICOM ZIP import** for CT/CBCT/MR/SPECT series (SimpleITK/GDCM) plus NRRD/NIfTI support
- **Assistive liver segmentation** for CT (HU threshold + morphology) with manual seed/parameter control (review required)
- **Optional AI auto-segmentation** via TotalSegmentator (liver + optional liver tumor) when installed
- **Tumor segmentation** by threshold within liver (from planning image or SPECT) or uploaded mask
- **Volume calculations** for liver/target, tumor, and normal liver
- **Lung shunt fraction** from SPECT counts (lung mask + liver mask) with manual override
- **T:N ratio** from SPECT counts (tumor/normal liver regions) with manual override
- **Partition/MIRD dosimetry** (Y-90 local deposition, 49.67 Gy·g/MBq)
- **Voxel dose map** from quantitative SPECT + mask (mean/median/max/P95, V100/V120, dose map export)
- **Product ordering assist**
  - SIR-Spheres (Sirtex): **GBq** (includes FLEXdose split/fraction planning helper)
  - TheraSphere (Boston Scientific): **GBq** (includes week 1/2 treatment-timing decay planning and standard vial-size suggestion: 3–20 GBq, 0.5 GBq steps per IFU)
  - BhabhaSpheres (BRIT - Bhabha Atomic Research Centre, India): **mCi**
- **Multi-angiosome / multi-vial planning**: per-target volumes/doses/LSF with summed total activity
- **Printable dosimetry calculation sheet** (HTML, print/save as PDF from browser)
- Exports: dose map NRRD, JSON report, mask NRRD, printable HTML report

## Run locally (standalone)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r app/backend/requirements.txt
streamlit run streamlit_app.py
```

### Optional: AI auto-segmentation (TotalSegmentator)

```bash
pip install totalsegmentator
```

Then use **AI auto-segmentation (TotalSegmentator)** in the Segmentation tab (CT only; models download on first run; CPU works but is slower).

Open http://localhost:8501.

## Run with Docker

```bash
docker build -t y90-dosimetry .
docker run --rm -p 7860:7860 y90-dosimetry
```

Open http://localhost:7860.

## Integrated stack (optional, Orthanc + API + OHIF)

```bash
docker compose up --build
```

Services:
- Orthanc: http://localhost:8042
- Dosimetry API: http://localhost:8000
- OHIF: http://localhost:3000

## API endpoints (optional backend)

- `GET /` — health
- `POST /calculate` — multipart upload (`spect_file`, `mask_file`, `activity_mbq`, `lung_shunt_percent`, `liver_label`, optional physics params). Returns metrics + `job_id`.
- `GET /download/{job_id}` — download generated `dose_map.nrrd`
- `POST /process-study` — Orthanc-driven workflow; computes dose and pushes RTDOSE.

## Tests

```bash
python -m unittest tests.test_dosimetry -v
```

## Notes / assumptions

- Y-90 local deposition factor: `49.67 Gy * g / MBq` (equivalent to 50 J/GBq convention used clinically; confirm local convention).
- Default liver density: `1.05 g/mL`.
- Default lung mass: `1000 g` (adjust per patient/protocol).
- Lung shunt calculation from SPECT counts is an assistive voxel-count method; planar MAA LSF may be entered manually.
- Assistive CT liver segmentation is threshold/morphology based and requires review/correction.
- This tool does not replace clinical judgement, TPS, or manufacturer planning software.

## Repo layout

```text
streamlit_app.py              # Standalone Streamlit platform UI
app/backend/core/logic/        # dosimetry engine, workflow helpers, DICOM/Orthanc helpers
app/backend/main.py            # FastAPI service (optional)
tests/                         # unit tests
tools/                         # sample data generator
Dockerfile                     # standalone container (Streamlit)
docker-compose.yml             # optional Orthanc/OHIF stack
```
