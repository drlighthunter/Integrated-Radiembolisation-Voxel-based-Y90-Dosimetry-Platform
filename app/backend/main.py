from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import uvicorn
import os
import shutil
import uuid
import httpx
import SimpleITK as sitk
import pydicom
import io
import logging

from app.backend.core.logic.dosimetry import DosimetryEngine
from app.backend.core.logic.orthanc_client import OrthancClient
from app.backend.core.logic.dicom_utils import create_rt_dose

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="DrLighthunter Dosimetry API", version="1.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

orthanc = OrthancClient()

UPLOAD_DIR = os.getenv("DOSIMETRY_UPLOAD_DIR", "/tmp/dosimetry_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

class DosimetryParams(BaseModel):
    activity_mbq: float
    lung_shunt_percent: float
    conversion_factor: float = 49.67
    liver_density: float = 1.05
    lung_mass: float = 1000.0
    liver_label: int = 1


def _safe_float(value, name):
    try:
        return float(value)
    except Exception:
        raise HTTPException(status_code=400, detail=f"Invalid numeric value for {name}")


def _result_payload(results: dict, job_id: str = None):
    payload = {
        "status": "success",
        "mean_liver_dose_gy": results["mean_liver_dose_gy"],
        "median_liver_dose_gy": results["median_liver_dose_gy"],
        "max_liver_dose_gy": results["max_liver_dose_gy"],
        "min_liver_dose_gy": results["min_liver_dose_gy"],
        "p95_liver_dose_gy": results["p95_liver_dose_gy"],
        "lung_dose_gy": results["lung_dose_gy"],
        "liver_volume_ml": results["liver_volume_ml"],
        "liver_mass_g": results["liver_mass_g"],
        "net_activity_mbq": results["net_activity_mbq"],
        "v100_ml": results["v100_ml"],
        "v120_ml": results["v120_ml"],
    }
    if job_id:
        payload["job_id"] = job_id
    return payload


@app.get("/")
async def root():
    return {"message": "DrLighthunter Dosimetry API is running", "version": "1.1.0"}


@app.post("/calculate")
async def calculate_dosimetry(
    activity_mbq: float = Form(...),
    lung_shunt_percent: float = Form(...),
    liver_label: int = Form(1),
    conversion_factor: float = Form(49.67),
    liver_density: float = Form(1.05),
    lung_mass: float = Form(1000.0),
    spect_file: UploadFile = File(...),
    mask_file: UploadFile = File(...),
):
    """Manual upload calculation endpoint."""
    job_id = str(uuid.uuid4())
    job_dir = os.path.join(UPLOAD_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    spect_path = os.path.join(job_dir, "spect.nrrd")
    mask_path = os.path.join(job_dir, "mask.nrrd")

    try:
        with open(spect_path, "wb") as buffer:
            shutil.copyfileobj(spect_file.file, buffer)
        with open(mask_path, "wb") as buffer:
            shutil.copyfileobj(mask_file.file, buffer)

        spect_img = sitk.ReadImage(spect_path)
        mask_img = sitk.ReadImage(mask_path)

        engine = DosimetryEngine(
            conversion_factor=conversion_factor,
            liver_density=liver_density,
            lung_mass=lung_mass,
        )
        results = engine.calculate_dose(
            spect_img, mask_img, liver_label, activity_mbq, lung_shunt_percent
        )

        output_path = os.path.join(job_dir, "dose_map.nrrd")
        sitk.WriteImage(results["dose_image"], output_path)

        return _result_payload(results, job_id=job_id)
    except ValueError as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Dosimetry calculation failed")
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Dosimetry calculation failed: {str(e)}")


@app.get("/download/{job_id}")
async def download_dose_map(job_id: str):
    """Download the generated dose map NRRD for a previous calculation."""
    safe_id = os.path.basename(job_id)
    path = os.path.join(UPLOAD_DIR, safe_id, "dose_map.nrrd")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Dose map not found for this job.")
    return FileResponse(path, media_type="application/octet-stream", filename=f"dose_map_{safe_id}.nrrd")


@app.post("/process-study")
async def process_study(
    study_uid: str = Form(...),
    spect_series_uid: str = Form(...),
    mask_series_uid: str = Form(...),
    activity_mbq: float = Form(...),
    lung_shunt_percent: float = Form(...),
    liver_label: int = Form(1),
):
    """Automated Orthanc integration endpoint."""
    job_dir = os.path.join(UPLOAD_DIR, str(uuid.uuid4()))
    os.makedirs(job_dir, exist_ok=True)
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            # Lookup SPECT
            resp = await client.post(f"{orthanc.base_url}/tools/lookup", content=spect_series_uid)
            resp.raise_for_status()
            matches = resp.json()
            if not matches:
                raise HTTPException(status_code=404, detail=f"SPECT series not found in Orthanc: {spect_series_uid}")
            spect_orthanc_id = matches[0]["ID"]

            # Lookup Mask
            resp = await client.post(f"{orthanc.base_url}/tools/lookup", content=mask_series_uid)
            resp.raise_for_status()
            matches = resp.json()
            if not matches:
                raise HTTPException(status_code=404, detail=f"Mask series not found in Orthanc: {mask_series_uid}")
            mask_orthanc_id = matches[0]["ID"]

            # Download NRRDs
            spect_nrrd = await orthanc.get_nrrd(spect_orthanc_id)
            mask_nrrd = await orthanc.get_nrrd(mask_orthanc_id)

            # Reference DICOM for tags
            ref_dicom_bytes, _ = await orthanc.fetch_series_instances(spect_series_uid)
            ref_ds = pydicom.dcmread(io.BytesIO(ref_dicom_bytes), force=True)

        spect_path = os.path.join(job_dir, "spect.nrrd")
        mask_path = os.path.join(job_dir, "mask.nrrd")
        with open(spect_path, "wb") as f:
            f.write(spect_nrrd)
        with open(mask_path, "wb") as f:
            f.write(mask_nrrd)

        spect_img = sitk.ReadImage(spect_path)
        mask_img = sitk.ReadImage(mask_path)

        engine = DosimetryEngine()
        results = engine.calculate_dose(spect_img, mask_img, liver_label, activity_mbq, lung_shunt_percent)

        rt_dose_ds = create_rt_dose(results["dose_image"], ref_ds)

        buffer = io.BytesIO()
        rt_dose_ds.save_as(buffer)
        await orthanc.upload_instance(buffer.getvalue())

        payload = _result_payload(results)
        payload["message"] = "Dose map generated and pushed to Orthanc as RTDOSE."
        return payload
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("process-study failed")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
