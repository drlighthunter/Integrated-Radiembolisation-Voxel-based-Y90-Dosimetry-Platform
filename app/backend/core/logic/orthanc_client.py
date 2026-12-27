import httpx
import logging
import os

ORTHANC_URL = os.getenv("ORTHANC_URL", "http://orthanc:8042")
logger = logging.getLogger(__name__)


class OrthancClient:
    def __init__(self, base_url=ORTHANC_URL, timeout=60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    async def fetch_series_instances(self, series_uid: str):
        """Fetches the first instance bytes and instance IDs for a series UID."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/tools/lookup", content=series_uid)
            resp.raise_for_status()
            results = resp.json()
            if not results:
                raise ValueError(f"Series {series_uid} not found in Orthanc")

            orthanc_series_id = results[0]["ID"]

            resp = await client.get(f"{self.base_url}/series/{orthanc_series_id}")
            resp.raise_for_status()
            series_info = resp.json()
            instance_ids = series_info.get("Instances", [])
            if not instance_ids:
                raise ValueError(f"Series {series_uid} has no instances in Orthanc")

            resp = await client.get(f"{self.base_url}/instances/{instance_ids[0]}/file")
            resp.raise_for_status()
            return resp.content, instance_ids

    async def upload_instance(self, dicom_bytes: bytes):
        """Uploads a DICOM instance to Orthanc."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/instances",
                content=dicom_bytes,
                headers={"Content-Type": "application/dicom"},
            )
            resp.raise_for_status()
            return resp.json()

    async def get_nrrd(self, orthanc_series_id: str):
        """Fetches a series as NRRD (requires Orthanc NRRD conversion support)."""
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(f"{self.base_url}/series/{orthanc_series_id}/nrrd")
            resp.raise_for_status()
            return resp.content
