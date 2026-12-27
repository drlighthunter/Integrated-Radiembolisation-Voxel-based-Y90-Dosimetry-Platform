import streamlit as st
import os
import tempfile
import shutil
import json
import datetime
import numpy as np
import SimpleITK as sitk

from app.backend.core.logic.dosimetry import DosimetryEngine
from app.backend.core.logic.workflow import (
    extract_zip_to_temp, list_dicom_series, read_dicom_series, read_volume_file,
    image_to_bytes, mask_volumes_ml, resample_to_reference,
    threshold_liver_ct, make_tumor_mask_inside_liver,
    compute_lung_shunt_and_tn, partition_dose, recommend_activity_for_target_dose,
    gbq_to_mci, mci_to_gbq, PRODUCTS,
    activity_at_calibration, therasphere_vial_suggestion, sirtex_flex_plan,
    plan_multi_angiosome, THERASPHERE_WEEK_PRESETS,
)

st.set_page_config(
    page_title="DrLighthunter Integrated Y90 Radioembolisation Dosimetry",
    page_icon="☢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Styling ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1500px; }
    .small-muted { color: #6b7280; font-size: 0.92rem; }
    .card { padding: 1rem; border: 1px solid #e5e7eb; border-radius: 12px; background: #fff; }
    .warn { padding: 0.75rem 1rem; border-radius: 10px; background: #fff7ed; border: 1px solid #fed7aa; color: #9a3412; }
    .ok { padding: 0.75rem 1rem; border-radius: 10px; background: #f0fdf4; border: 1px solid #bbf7d0; color: #166534; }
    .step { font-size:0.85rem; color:#6b7280; margin-bottom:0.2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("DrLighthunter Integrated Y90 Radioembolisation Dosimetry")
st.markdown(
    '<p class="small-muted">Standalone workflow for interventional radiology: imaging/segmentation → '
    'lung shunt & T:N from SPECT → MIRD/voxel dosimetry → product ordering → printable report. '
    '<b>Research/support tool only — not a cleared medical device. Verify all calculations clinically.</b></p>',
    unsafe_allow_html=True,
)

# ---------- Session state ----------
def _ss(key, default):
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]

for k, v in {
    "ct_img": None, "ct_name": None,
    "liver_mask_img": None, "liver_mask_name": None,
    "combined_mask_img": None,  # labels: 1=normal liver, 2=tumor
    "spect_img": None, "spect_name": None,
    "lung_mask_img": None,
    "lung_shunt_percent": 5.0,
    "tn_ratio": None,
    "dose_results": None,
    "partition_results": None,
    "report_payload": None,
}.items():
    _ss(k, v)


def _load_uploaded_volume(uploaded_file):
    name = uploaded_file.name or "volume"
    data = uploaded_file.getvalue()
    lower = name.lower()
    if lower.endswith(".zip"):
        tmpdir = extract_zip_to_temp(data)
        try:
            series = list_dicom_series(tmpdir)
            if not series:
                # maybe single-file DICOMs not in series structure; try reading as series by walking
                raise ValueError("No readable DICOM series found in ZIP.")
            return series, tmpdir
        except Exception:
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise
    else:
        return read_volume_file(name, data), None


def _display_slice(img: sitk.Image, mask: sitk.Image = None, slice_idx: int = None, window=None):
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    if slice_idx is None:
        slice_idx = arr.shape[0] // 2
    slice_idx = max(0, min(arr.shape[0]-1, int(slice_idx)))
    sl = arr[slice_idx]
    if window:
        lo, hi = window
        sl = np.clip(sl, lo, hi)
        denom = (hi - lo) if hi != lo else 1.0
        sl = (sl - lo) / denom
    else:
        p1, p99 = np.percentile(sl, 1), np.percentile(sl, 99)
        if p99 > p1:
            sl = np.clip((sl - p1) / (p99 - p1), 0, 1)
        else:
            mx = sl.max() if sl.size else 1.0
            sl = sl / mx if mx > 0 else sl
    rgb = np.stack([sl, sl, sl], axis=-1)
    if mask is not None:
        m = sitk.GetArrayFromImage(resample_to_reference(mask, img, is_label=True))
        ms = m[slice_idx]
        overlay = rgb.copy()
        # liver/normal = green, tumor = red
        overlay[ms == 1] = overlay[ms == 1] * 0.5 + np.array([0.1, 0.9, 0.2]) * 0.5
        overlay[ms == 2] = overlay[ms == 2] * 0.5 + np.array([0.95, 0.2, 0.1]) * 0.5
        overlay[ms > 2] = overlay[ms > 2] * 0.5 + np.array([0.2, 0.4, 0.95]) * 0.5
        return np.clip(overlay, 0, 1), arr.shape[0], slice_idx
    return np.clip(rgb, 0, 1), arr.shape[0], slice_idx


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Case / Patient")
    patient_id = st.text_input("Patient ID / MRN", value=_ss("patient_id", ""))
    st.session_state["patient_id"] = patient_id
    patient_name = st.text_input("Patient name (optional)", value=_ss("patient_name", ""))
    st.session_state["patient_name"] = patient_name
    treatment_date = st.date_input("Treatment/planning date", value=_ss("treatment_date", datetime.date.today()))
    st.session_state["treatment_date"] = treatment_date
    target_type = st.selectbox("Treatment type", ["Selective / segmental", "Lobar", "Whole liver", "Other"], index=0)
    notes = st.text_area("Clinical notes (optional)", value=_ss("notes", ""), height=80)
    st.session_state["notes"] = notes

    st.markdown("---")
    st.header("Global physics")
    lung_mass_g = st.number_input("Lung mass (g)", min_value=100.0, max_value=5000.0, value=1000.0, step=10.0)
    liver_density = st.number_input("Liver density (g/mL)", min_value=0.8, max_value=2.0, value=1.05, step=0.01)
    st.caption("Y-90 local deposition factor: 49.67 Gy·g/MBq (50 J/GBq convention also used; document your convention).")

# ---------- Main workflow ----------
tab1, tab2, tab3, tab4 = st.tabs([
    "1) Imaging & Segmentation",
    "2) SPECT Lung Shunt / T:N",
    "3) MIRD / Voxel Dosimetry",
    "4) Product Ordering & Print Report",
])

# ==================== TAB 1 ====================
with tab1:
    st.subheader("Imaging & segmentation")
    st.markdown('<p class="small-muted">Upload planning imaging (CBCT angio / triphasic CT / MRI) as DICOM ZIP or NRRD/NIfTI. Create or upload liver and tumor masks. Volumes are calculated automatically.</p>', unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("#### Planning image (CT / CBCT / MRI)")
        ct_file = st.file_uploader("Upload DICOM ZIP or NRRD/NIfTI", type=["zip", "nrrd", "nii", "gz", "mha", "mhd"], key="ct_upload")
        if ct_file is not None:
            try:
                loaded, tmpdir = _load_uploaded_volume(ct_file)
                if isinstance(loaded, list):
                    # DICOM series list
                    st.session_state["ct_series_list"] = loaded
                    st.session_state["ct_tmpdir"] = tmpdir
                    st.session_state["ct_img"] = None
                    st.success(f"Found {len(loaded)} DICOM series in ZIP. Select one below.")
                else:
                    st.session_state["ct_img"] = loaded
                    st.session_state["ct_name"] = ct_file.name
                    st.session_state["ct_series_list"] = None
                    st.success(f"Loaded image: {ct_file.name} ({loaded.GetSize()})")
            except Exception as e:
                st.error(f"Could not load image: {e}")

        series_list = st.session_state.get("ct_series_list")
        if series_list:
            opts = [f"[{s['modality'] or '?'}] {s['description'] or s['series_id'][:24]} — {s['n_files']} files" for s in series_list]
            sel = st.selectbox("Select DICOM series", options=list(range(len(opts))), format_func=lambda i: opts[i], key="ct_series_sel")
            if st.button("Load selected series", key="load_ct_series"):
                try:
                    img = read_dicom_series(series_list[sel]["files"])
                    st.session_state["ct_img"] = img
                    st.session_state["ct_name"] = opts[sel]
                    st.success(f"Loaded series: {img.GetSize()} voxels, spacing {img.GetSpacing()}")
                except Exception as e:
                    st.error(f"Failed to read series: {e}")

        ct_img = st.session_state.get("ct_img")
        if ct_img is not None:
            st.caption(f"Image: {st.session_state.get('ct_name','')} | size {ct_img.GetSize()} | spacing {tuple(round(x,2) for x in ct_img.GetSpacing())} mm")
            win_preset = st.selectbox("Window", ["Auto", "Soft tissue (W400 C40)", "Liver (W150 C90)", "Lung (W1500 C-600)", "Bone (W2000 C300)"], key="ct_window")
            presets = {
                "Soft tissue (W400 C40)": (40-200, 40+200),
                "Liver (W150 C90)": (90-75, 90+75),
                "Lung (W1500 C-600)": (-600-750, -600+750),
                "Bone (W2000 C300)": (300-1000, 300+1000),
            }
            window = presets.get(win_preset)
            z = st.slider("Slice (Z)", 0, max(0, ct_img.GetSize()[2]-1), int(ct_img.GetSize()[2]//2), key="ct_slice")
            rgb, n_slices, _ = _display_slice(ct_img, st.session_state.get("combined_mask_img"), z, window=window)
            st.image(rgb, use_container_width=True, clamp=True)

    with c2:
        st.markdown("#### Segmentation (liver / tumor)")
        st.caption("Use assistive threshold segmentation for CT, or upload an existing mask (NRRD/NIfTI/SEG-exported NRRD). Labels: 1 = liver/normal liver, 2 = tumor.")

        seg_mode = st.radio("Mask source", ["Upload mask", "Assistive CT threshold (liver)", "AI auto-segmentation (TotalSegmentator)", "Build combined mask (liver + tumor)"], horizontal=False, key="seg_mode")

        if seg_mode == "Upload mask":
            mask_file = st.file_uploader("Upload segmentation mask (NRRD/NIfTI)", type=["nrrd", "nii", "gz", "mha", "mhd"], key="mask_upload")
            if mask_file is not None:
                try:
                    m = read_volume_file(mask_file.name, mask_file.getvalue())
                    st.session_state["combined_mask_img"] = m
                    st.session_state["liver_mask_name"] = mask_file.name
                    st.success(f"Loaded mask: {mask_file.name}")
                except Exception as e:
                    st.error(f"Could not load mask: {e}")

        elif seg_mode == "Assistive CT threshold (liver)":
            if ct_img is None:
                st.info("Load a planning CT/CBCT image first.")
            else:
                colA, colB = st.columns(2)
                with colA:
                    lower_hu = st.number_input("Lower HU", value=-20, step=5)
                    upper_hu = st.number_input("Upper HU", value=180, step=5)
                    min_comp = st.number_input("Min component (mL)", value=200.0, step=50.0)
                with colB:
                    close_mm = st.number_input("Morphological closing (mm)", value=6.0, step=1.0)
                    seed_z = st.number_input("Seed Z (slice index, optional)", value=int(ct_img.GetSize()[2]//2), step=1)
                    seed_y = st.number_input("Seed Y", value=int(ct_img.GetSize()[1]//2), step=1)
                    seed_x = st.number_input("Seed X", value=int(ct_img.GetSize()[0]//2), step=1)
                if st.button("Generate liver mask (assistive)", key="gen_liver_mask"):
                    try:
                        with st.spinner("Segmenting liver (threshold + morphology)..."):
                            liver_mask = threshold_liver_ct(
                                ct_img, lower_hu=int(lower_hu), upper_hu=int(upper_hu),
                                seed_point_zyx=(int(seed_z), int(seed_y), int(seed_x)),
                                closing_radius_mm=float(close_mm), min_component_ml=float(min_comp),
                            )
                        st.session_state["combined_mask_img"] = liver_mask
                        st.session_state["liver_mask_name"] = "assistive_liver_mask"
                        vols = mask_volumes_ml(liver_mask)
                        st.success(f"Liver mask generated. Volumes (mL): {vols}")
                        st.warning("Assistive segmentation only — review and correct before clinical use.")
                    except Exception as e:
                        st.error(f"Segmentation failed: {e}")

        elif seg_mode == "AI auto-segmentation (TotalSegmentator)":
            st.caption("Runs TotalSegmentator AI segmentation for liver (and optionally liver tumor) on CT. Requires `pip install totalsegmentator` and model download on first run.")
            if ct_img is None:
                st.info("Load a planning CT image first.")
            else:
                colA, colB = st.columns(2)
                with colA:
                    include_tumor = st.checkbox("Also segment liver tumor (if supported)", value=True, key="ts_tumor")
                    fast = st.checkbox("Fast mode (lower resolution, quicker)", value=True, key="ts_fast")
                with colB:
                    device = st.selectbox("Device", ["cpu", "gpu", "mps"], index=0, key="ts_device")
                if st.button("Run AI segmentation", key="run_ts"):
                    try:
                        with st.spinner("Running TotalSegmentator (this may take a while on first run)..."):
                            from app.backend.core.logic.workflow import run_totalsegmentator_liver
                            ai_mask = run_totalsegmentator_liver(ct_img, include_tumor=bool(include_tumor), fast=bool(fast), device=str(device))
                        st.session_state["combined_mask_img"] = ai_mask
                        st.session_state["liver_mask_name"] = "totalsegmentator_liver_mask"
                        vols = mask_volumes_ml(ai_mask)
                        st.success(f"AI segmentation complete. Volumes (mL): {vols}")
                        if include_tumor and 2 not in vols:
                            st.info("No tumor label produced by the selected task. You can add tumor via threshold/manual step.")
                        st.warning("AI segmentation must be reviewed/corrected before clinical use.")
                    except Exception as e:
                        st.error(f"AI segmentation failed: {e}")
                        st.caption("If TotalSegmentator is not installed: `pip install totalsegmentator`")

        elif seg_mode == "Build combined mask (liver + tumor)":
            st.caption("Create a combined mask where label 1 = normal liver and label 2 = tumor. You can derive tumor by thresholding within the liver on the planning image or on SPECT.")
            base = st.session_state.get("combined_mask_img")
            if base is None:
                st.info("Load or generate a liver mask first (label 1).")
            else:
                source_choice = st.selectbox("Threshold source for tumor", ["Planning image (CT/MR)", "SPECT image"], key="tumor_source")
                src_img = ct_img if source_choice == "Planning image (CT/MR)" else st.session_state.get("spect_img")
                if src_img is None:
                    st.info("Load the selected source image first.")
                else:
                    thr = st.number_input("Tumor threshold (>=)", value=100.0, step=1.0, help="Voxels within liver with source value >= threshold become tumor (label 2).")
                    use_upper = st.checkbox("Use upper threshold", value=False)
                    upper = st.number_input("Upper threshold (<=)", value=10000.0, step=1.0) if use_upper else None
                    if st.button("Apply tumor threshold", key="apply_tumor_thr"):
                        try:
                            combined = make_tumor_mask_inside_liver(base, 1, resample_to_reference(src_img, base, is_label=False), threshold=float(thr), upper_threshold=float(upper) if upper is not None else None)
                            st.session_state["combined_mask_img"] = combined
                            st.success(f"Combined mask updated. Volumes: {mask_volumes_ml(combined)}")
                        except Exception as e:
                            st.error(f"Failed: {e}")

        # Volume summary
        mask_img = st.session_state.get("combined_mask_img")
        if mask_img is not None:
            vols = mask_volumes_ml(mask_img)
            st.markdown("#### Volumes")
            liver_vol = float(vols.get(1, 0.0)) + float(vols.get(2, 0.0)) if (1 in vols or 2 in vols) else sum(vols.values())
            tumor_vol = float(vols.get(2, 0.0))
            normal_vol = float(vols.get(1, 0.0))
            # if only one label present, treat as whole liver
            if 2 not in vols and len(vols) == 1:
                only = list(vols.keys())[0]
                liver_vol = float(vols[only])
                normal_vol = liver_vol
                tumor_vol = 0.0
            cols = st.columns(4)
            cols[0].metric("Liver/target volume", f"{liver_vol:.1f} mL")
            cols[1].metric("Tumor volume", f"{tumor_vol:.1f} mL")
            cols[2].metric("Normal liver volume", f"{normal_vol:.1f} mL")
            cols[3].metric("Labels found", ", ".join(str(k) for k in sorted(vols.keys())) or "none")
            st.caption("If your mask uses a different label scheme, you can still use it in dosimetry by selecting the target label(s).")

            # download mask
            st.download_button("Download current mask (NRRD)", data=image_to_bytes(mask_img, ".nrrd"), file_name="segmentation_mask.nrrd", mime="application/octet-stream")

# ==================== TAB 2 ====================
with tab2:
    st.subheader("SPECT / MAA — Lung shunt & Tumor-to-Normal ratio")
    st.markdown('<p class="small-muted">Upload SPECT (or MAA SPECT) DICOM ZIP/NRRD. Use liver/tumor masks to compute lung shunt fraction (LSF) and T:N ratio. You can also enter values manually.</p>', unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("#### SPECT image")
        spect_file = st.file_uploader("Upload SPECT DICOM ZIP or NRRD/NIfTI", type=["zip", "nrrd", "nii", "gz", "mha", "mhd"], key="spect_upload")
        if spect_file is not None:
            try:
                loaded, tmpdir = _load_uploaded_volume(spect_file)
                if isinstance(loaded, list):
                    st.session_state["spect_series_list"] = loaded
                    st.session_state["spect_tmpdir"] = tmpdir
                    st.session_state["spect_img"] = None
                    st.success(f"Found {len(loaded)} DICOM series in ZIP.")
                else:
                    st.session_state["spect_img"] = loaded
                    st.session_state["spect_name"] = spect_file.name
                    st.session_state["spect_series_list"] = None
                    st.success(f"Loaded SPECT: {spect_file.name} ({loaded.GetSize()})")
            except Exception as e:
                st.error(f"Could not load SPECT: {e}")

        series_list = st.session_state.get("spect_series_list")
        if series_list:
            opts = [f"[{s['modality'] or '?'}] {s['description'] or s['series_id'][:24]} — {s['n_files']} files" for s in series_list]
            sel = st.selectbox("Select SPECT series", options=list(range(len(opts))), format_func=lambda i: opts[i], key="spect_series_sel")
            if st.button("Load selected SPECT series", key="load_spect_series"):
                try:
                    img = read_dicom_series(series_list[sel]["files"])
                    st.session_state["spect_img"] = img
                    st.session_state["spect_name"] = opts[sel]
                    st.success(f"Loaded SPECT: {img.GetSize()} voxels, spacing {tuple(round(x,2) for x in img.GetSpacing())} mm")
                except Exception as e:
                    st.error(f"Failed to read SPECT series: {e}")

        spect_img = st.session_state.get("spect_img")
        if spect_img is not None:
            st.caption(f"SPECT: {st.session_state.get('spect_name','')} | size {spect_img.GetSize()} | spacing {tuple(round(x,2) for x in spect_img.GetSpacing())} mm")
            z = st.slider("SPECT slice (Z)", 0, max(0, spect_img.GetSize()[2]-1), int(spect_img.GetSize()[2]//2), key="spect_slice")
            rgb, _, _ = _display_slice(spect_img, st.session_state.get("combined_mask_img") if st.session_state.get("combined_mask_img") is not None else None, z)
            st.image(rgb, use_container_width=True, clamp=True)

    with c2:
        st.markdown("#### Lung shunt / T:N calculation")
        st.caption("Uses voxel counts in masks. Lung shunt % = lung counts / (lung counts + liver counts) × 100. T:N = mean tumor counts / mean normal-liver counts. For clinical MAA planar LSF, prefer manual entry if appropriate.")

        mask_img = st.session_state.get("combined_mask_img")
        spect_img = st.session_state.get("spect_img")

        # Optional lung mask upload
        lung_file = st.file_uploader("Lung mask (optional, NRRD/NIfTI; label 1 = lung)", type=["nrrd", "nii", "gz", "mha", "mhd"], key="lung_mask_upload")
        if lung_file is not None:
            try:
                lm = read_volume_file(lung_file.name, lung_file.getvalue())
                st.session_state["lung_mask_img"] = lm
                st.success(f"Loaded lung mask: {lung_file.name}")
            except Exception as e:
                st.error(f"Could not load lung mask: {e}")

        liver_label_for_calc = st.number_input("Liver/normal label in mask", min_value=1, value=1, step=1, key="lsf_liver_label")
        tumor_label_for_calc = st.number_input("Tumor label in mask (0 = none)", min_value=0, value=2, step=1, key="lsf_tumor_label")
        lung_label_for_calc = st.number_input("Lung label in lung mask", min_value=1, value=1, step=1, key="lsf_lung_label")

        can_calc = (spect_img is not None and mask_img is not None)
        if st.button("Calculate lung shunt & T:N from SPECT", disabled=not can_calc, key="calc_lsf"):
            try:
                with st.spinner("Computing counts..."):
                    res = compute_lung_shunt_and_tn(
                        spect_img,
                        mask_img,
                        liver_label=int(liver_label_for_calc),
                        tumor_label=int(tumor_label_for_calc) if int(tumor_label_for_calc) > 0 else None,
                        lung_mask_img=st.session_state.get("lung_mask_img"),
                        lung_label=int(lung_label_for_calc),
                    )
                st.session_state["lung_shunt_percent"] = float(res["lung_shunt_percent"])
                st.session_state["tn_ratio"] = res["tn_ratio"]
                st.session_state["lsf_result"] = res
                st.success("Calculated from SPECT counts.")
            except Exception as e:
                st.error(f"Calculation failed: {e}")

        res = st.session_state.get("lsf_result")
        if res:
            a,b,c = st.columns(3)
            a.metric("Lung shunt (%)", f"{res['lung_shunt_percent']:.2f}%")
            b.metric("T:N ratio", f"{res['tn_ratio']:.2f}" if res['tn_ratio'] is not None else "N/A")
            c.metric("Liver counts", f"{res['liver_counts']:.0f}")
            d,e,f = st.columns(3)
            d.metric("Lung counts", f"{res['lung_counts']:.0f}")
            e.metric("Tumor mean counts", f"{res['tumor_mean_counts']:.1f}" if res['tumor_mean_counts'] is not None else "N/A")
            f.metric("Normal mean counts", f"{res['normal_mean_counts']:.1f}" if res['normal_mean_counts'] is not None else "N/A")
            if not res.get("has_lung_mask"):
                st.warning("No lung mask provided — lung counts are 0 and LSF will be 0%. Upload a lung mask or enter LSF manually.")
            if not res.get("has_tumor"):
                st.info("No tumor label found in mask — T:N ratio not computed.")

        st.markdown("#### Manual override (use for planning)")
        lsf_manual = st.number_input("Lung shunt fraction (%)", min_value=0.0, max_value=99.9, value=float(st.session_state.get("lung_shunt_percent", 5.0)), step=0.1, key="lsf_manual")
        tn_manual = st.number_input("T:N ratio (0 = unknown)", min_value=0.0, value=float(st.session_state.get("tn_ratio") or 0.0), step=0.1, key="tn_manual")
        if st.button("Apply manual values", key="apply_manual_lsf"):
            st.session_state["lung_shunt_percent"] = float(lsf_manual)
            st.session_state["tn_ratio"] = float(tn_manual) if tn_manual > 0 else None
            st.success(f"Applied LSF={lsf_manual:.2f}%, T:N={tn_manual if tn_manual>0 else 'N/A'}")

# ==================== TAB 3 ====================
with tab3:
    st.subheader("Dosimetry (MIRD partition + voxel)")
    st.markdown('<p class="small-muted">Compute partition/MIRD doses from volumes and T:N, and/or voxel dose map from SPECT + mask. Both use the Y-90 local deposition model (49.67 Gy·g/MBq).</p>', unsafe_allow_html=True)

    mask_img = st.session_state.get("combined_mask_img")
    spect_img = st.session_state.get("spect_img")
    vols = mask_volumes_ml(mask_img) if mask_img is not None else {}

    # Defaults from previous steps
    default_liver_vol = 0.0
    default_tumor_vol = 0.0
    default_normal_vol = 0.0
    if vols:
        if 2 in vols or 1 in vols:
            default_tumor_vol = float(vols.get(2, 0.0))
            default_normal_vol = float(vols.get(1, 0.0))
            default_liver_vol = default_normal_vol + default_tumor_vol
        else:
            default_liver_vol = sum(vols.values())
            default_normal_vol = default_liver_vol

    colA, colB = st.columns([1, 1])
    with colA:
        st.markdown("#### Inputs")
        activity_mbq = st.number_input("Administered/planned activity (MBq)", min_value=0.1, max_value=50000.0, value=1500.0, step=10.0, key="dose_activity")
        lsf = st.number_input("Lung shunt (%)", min_value=0.0, max_value=99.9, value=float(st.session_state.get("lung_shunt_percent", 5.0)), step=0.1, key="dose_lsf")
        tn = st.number_input("T:N ratio (0 = unknown)", min_value=0.0, value=float(st.session_state.get("tn_ratio") or 0.0), step=0.1, key="dose_tn")
        liver_vol_ml = st.number_input("Treated liver volume (mL)", min_value=0.1, value=float(default_liver_vol) if default_liver_vol > 0 else 1000.0, step=10.0)
        tumor_vol_ml = st.number_input("Tumor volume (mL)", min_value=0.0, value=float(default_tumor_vol), step=5.0)
        normal_vol_ml = st.number_input("Normal liver volume (mL)", min_value=0.0, value=float(default_normal_vol) if default_normal_vol > 0 else max(0.0, liver_vol_ml - tumor_vol_ml), step=10.0)
        # keep consistency
        if abs((normal_vol_ml + tumor_vol_ml) - liver_vol_ml) > 1.0 and tumor_vol_ml > 0:
            st.caption(f"Note: tumor + normal = {tumor_vol_ml + normal_vol_ml:.1f} mL (treated liver entered as {liver_vol_ml:.1f} mL). Partition uses tumor/normal volumes.")

        st.markdown("#### Voxel dose inputs")
        target_label = st.number_input("Target mask label (treated volume)", min_value=1, value=1, step=1, key="dose_target_label")
        tumor_label = st.number_input("Tumor label for voxel stats (0 = none)", min_value=0, value=2, step=1, key="dose_tumor_label")
        include_tumor_in_target = st.checkbox("Target includes tumor label too (whole treated volume = label 1 + 2)", value=(2 in vols and 1 in vols))
        target_labels = [int(target_label)]
        if include_tumor_in_target and int(tumor_label) > 0 and int(tumor_label) not in target_labels:
            target_labels.append(int(tumor_label))

    with colB:
        st.markdown("#### Partition / MIRD (volume-based)")
        if st.button("Calculate partition dosimetry", type="primary", key="calc_partition"):
            try:
                # For partition, treat "liver volume" as treated target volume (tumor+normal)
                treated_vol = float(tumor_vol_ml + normal_vol_ml) if (tumor_vol_ml + normal_vol_ml) > 0 else float(liver_vol_ml)
                pr = partition_dose(
                    activity_mbq=float(activity_mbq),
                    lung_shunt_percent=float(lsf),
                    liver_volume_ml=treated_vol,
                    tumor_volume_ml=float(tumor_vol_ml),
                    tn_ratio=float(tn) if tn > 0 else None,
                    liver_density_g_ml=float(liver_density),
                    lung_mass_g=float(lung_mass_g),
                )
                st.session_state["partition_results"] = pr
                st.success("Partition dosimetry calculated.")
            except Exception as e:
                st.error(f"Partition calculation failed: {e}")

        pr = st.session_state.get("partition_results")
        if pr:
            m1,m2,m3 = st.columns(3)
            m1.metric("Mean target dose", f"{pr['mean_liver_dose_gy']:.2f} Gy")
            m2.metric("Tumor dose", f"{pr['tumor_dose_gy']:.2f} Gy" if pr['tumor_dose_gy'] is not None else "N/A")
            m3.metric("Normal liver dose", f"{pr['normal_liver_dose_gy']:.2f} Gy" if pr['normal_liver_dose_gy'] is not None else "N/A")
            m4,m5,m6 = st.columns(3)
            m4.metric("Lung dose (est.)", f"{pr['lung_dose_gy']:.2f} Gy")
            m5.metric("Net activity to liver", f"{pr['net_activity_mbq']:.1f} MBq")
            m6.metric("T:N used", f"{pr['tn_ratio']:.2f}" if pr['tn_ratio'] else "N/A")
            if pr.get("tumor_activity_mbq") is not None:
                st.caption(f"Tumor activity: {pr['tumor_activity_mbq']:.1f} MBq | Normal liver activity: {pr['normal_liver_activity_mbq']:.1f} MBq")

            # warnings
            if pr['lung_dose_gy'] > 30:
                st.warning(f"Lung dose estimate {pr['lung_dose_gy']:.1f} Gy exceeds 30 Gy (single-treatment caution threshold). Verify LSF and lung mass.")
            if pr['normal_liver_dose_gy'] is not None and pr['normal_liver_dose_gy'] > 70:
                st.warning(f"Normal liver dose {pr['normal_liver_dose_gy']:.1f} Gy is high. Verify indication/limits.")

        st.markdown("#### Voxel dosimetry (SPECT + mask)")
        if st.button("Calculate voxel dose map", key="calc_voxel"):
            if spect_img is None or mask_img is None:
                st.error("Need both SPECT image and segmentation mask loaded (Tabs 1 & 2).")
            else:
                try:
                    with st.spinner("Computing voxel dose map..."):
                        engine = DosimetryEngine(conversion_factor=49.67, liver_density=float(liver_density), lung_mass=float(lung_mass_g))
                        vr = engine.calculate_dose(
                            spect_img, mask_img, target_labels, float(activity_mbq), float(lsf),
                            tumor_label_value=int(tumor_label) if int(tumor_label) > 0 else None,
                        )
                    st.session_state["dose_results"] = vr
                    st.success("Voxel dosimetry calculated.")
                except Exception as e:
                    st.error(f"Voxel calculation failed: {e}")

        vr = st.session_state.get("dose_results")
        if vr:
            m1,m2,m3,m4 = st.columns(4)
            m1.metric("Mean target dose", f"{vr['mean_liver_dose_gy']:.2f} Gy")
            m2.metric("Max dose", f"{vr['max_liver_dose_gy']:.2f} Gy")
            m3.metric("Lung dose (est.)", f"{vr['lung_dose_gy']:.2f} Gy")
            m4.metric("Target volume", f"{vr['liver_volume_ml']:.1f} mL")
            m5,m6,m7,m8 = st.columns(4)
            m5.metric("Median", f"{vr['median_liver_dose_gy']:.2f} Gy")
            m6.metric("P95", f"{vr['p95_liver_dose_gy']:.2f} Gy")
            m7.metric("V100", f"{vr['v100_ml']:.1f} mL")
            m8.metric("V120", f"{vr['v120_ml']:.1f} mL")
            if vr.get("tumor_stats"):
                ts = vr["tumor_stats"]
                st.caption(f"Tumor (label {ts['label']}): mean {ts['mean_dose_gy']:.2f} Gy, volume {ts['volume_ml']:.1f} mL")
            if vr.get("normal_liver_stats"):
                ns = vr["normal_liver_stats"]
                st.caption(f"Normal liver: mean {ns['mean_dose_gy']:.2f} Gy, volume {ns['volume_ml']:.1f} mL")
            if vr.get("tn_ratio_voxel") is not None:
                st.caption(f"Voxel-derived T:N (dose ratio): {vr['tn_ratio_voxel']:.2f}")

            # preview
            dose_arr = vr["dose_array"]
            z_count = dose_arr.shape[0]
            default_slice = int(np.argmax(np.sum(dose_arr > 0, axis=(1, 2)))) if np.any(dose_arr > 0) else z_count // 2
            sl = st.slider("Dose slice (Z)", 0, max(0, z_count-1), int(default_slice), key="dose_slice")
            dose_slice = dose_arr[sl]
            spect_arr = sitk.GetArrayFromImage(resample_to_reference(spect_img, vr["dose_image"], is_label=False)).astype(np.float32) if spect_img is not None else None
            if spect_arr is not None:
                spect_slice = spect_arr[sl]
            else:
                spect_slice = np.zeros_like(dose_slice)
            def _norm(a):
                a = np.asarray(a, dtype=np.float32)
                mx = float(np.max(a)) if a.size else 0
                return a/mx if mx>0 else np.zeros_like(a)
            c1,c2 = st.columns(2)
            c1.caption("SPECT (normalized)")
            c1.image(_norm(spect_slice), clamp=True, use_container_width=True)
            c2.caption("Dose map (normalized)")
            c2.image(_norm(dose_slice), clamp=True, use_container_width=True)

            # downloads
            st.download_button("Download dose map (NRRD)", data=image_to_bytes(vr["dose_image"], ".nrrd"), file_name="y90_dose_map.nrrd", mime="application/octet-stream")
            report = {
                "generated_at": datetime.datetime.now().isoformat(),
                "patient": {"id": patient_id, "name": patient_name, "treatment_date": str(treatment_date)},
                "inputs": {
                    "administered_activity_mbq": float(activity_mbq),
                    "lung_shunt_percent": float(lsf),
                    "tn_ratio": float(tn) if tn > 0 else None,
                    "target_labels": target_labels,
                    "tumor_label": int(tumor_label) if int(tumor_label) > 0 else None,
                    "liver_density_g_per_ml": float(liver_density),
                    "lung_mass_g": float(lung_mass_g),
                },
                "voxel_results": {k: v for k, v in vr.items() if k not in ("dose_image", "dose_array")},
                "partition_results": st.session_state.get("partition_results"),
            }
            st.session_state["report_payload"] = report
            st.download_button("Download report (JSON)", data=json.dumps(report, indent=2), file_name="y90_dosimetry_report.json", mime="application/json")

# ==================== TAB 4 ====================
with tab4:
    st.subheader("Product ordering & printable dosimetry sheet")
    st.markdown('<p class="small-muted">Plan/order Y-90 product activity. SIR-Spheres and TheraSphere are ordered in <b>GBq</b>. BhabhaSpheres (BRIT) are ordered in <b>mCi</b>. Supports multi-angiosome/multi-vial planning, TheraSphere week 1/2 calibration decay planning, and SIR-Spheres FLEXdose split planning. Confirm vial availability, calibration time, and local IFU before ordering.</p>', unsafe_allow_html=True)

    pr = st.session_state.get("partition_results")
    vr = st.session_state.get("dose_results")
    mask_img = st.session_state.get("combined_mask_img")
    vols = mask_volumes_ml(mask_img) if mask_img is not None else {}
    if vols:
        default_tumor_vol = float(vols.get(2, 0.0))
        default_normal_vol = float(vols.get(1, 0.0)) if 1 in vols else (sum(vols.values()) - default_tumor_vol)
        default_liver_vol = default_normal_vol + default_tumor_vol if (1 in vols or 2 in vols) else sum(vols.values())
    else:
        default_normal_vol = 0.0
        default_tumor_vol = 0.0
        default_liver_vol = 0.0

    c1, c2 = st.columns([1, 1])
    with c1:
        product = st.selectbox("Product", list(PRODUCTS.keys()), key="product")
        pinfo = PRODUCTS[product]
        st.caption(f"Manufacturer: {pinfo['manufacturer']} | Ordering unit: {pinfo['ordering_unit']} | {pinfo['notes']}")

        plan_mode = st.radio("Planning mode", ["Single target", "Multi-angiosome / multi-vial"], horizontal=True, key="plan_mode")
        lsf_order = st.number_input("Default lung shunt (%)", min_value=0.0, max_value=99.9, value=float(st.session_state.get("lung_shunt_percent", 5.0)), step=0.1, key="order_lsf")
        liver_density_order = float(liver_density)

        order = None
        multi_plan = None

        if plan_mode == "Single target":
            planning_basis = st.selectbox("Planning basis", ["Target mean dose to treated liver/segment", "Target mean dose to tumor (partition)", "Manual activity entry"], key="plan_basis")
            target_dose_gy = st.number_input("Target dose (Gy)", min_value=1.0, value=120.0, step=5.0, key="target_dose")
            treated_vol = st.number_input("Treated volume for planning (mL)", min_value=0.1, value=float(default_liver_vol) if default_liver_vol > 0 else 1000.0, step=10.0, key="order_vol")
            tumor_vol = st.number_input("Tumor volume (mL) (for tumor-target planning)", min_value=0.0, value=float(default_tumor_vol), step=5.0, key="order_tumor_vol")
            tn_order = st.number_input("T:N ratio (for tumor-target planning)", min_value=0.0, value=float(st.session_state.get("tn_ratio") or 0.0), step=0.1, key="order_tn")
            manual_activity_mbq = st.number_input("Manual administered activity (MBq)", min_value=0.0, value=float(pr["administered_activity_mbq"]) if pr else 1500.0, step=10.0, key="manual_order_activity")

            if st.button("Calculate ordering activity", type="primary", key="calc_order"):
                try:
                    if planning_basis == "Manual activity entry":
                        admin_mbq = float(manual_activity_mbq)
                        rec = {
                            "target_dose_gy": None, "target_mass_g": None,
                            "required_net_activity_mbq": admin_mbq * (1.0 - float(lsf_order)/100.0),
                            "required_admin_activity_mbq": admin_mbq,
                            "required_admin_activity_gbq": admin_mbq/1000.0,
                            "required_admin_activity_mci": gbq_to_mci(admin_mbq/1000.0),
                        }
                    elif planning_basis == "Target mean dose to tumor (partition)":
                        if tumor_vol <= 0 or tn_order <= 0:
                            raise ValueError("Tumor-target planning requires tumor volume > 0 and T:N ratio > 0.")
                        normal_vol = max(treated_vol - tumor_vol, 0.0)
                        m_t = tumor_vol * liver_density_order
                        m_n = normal_vol * liver_density_order
                        cf = 49.67
                        a_tumor = (float(target_dose_gy) * m_t) / cf
                        a_normal = (a_tumor / (float(tn_order) * (m_t / m_n))) if (m_n > 0 and tn_order > 0) else 0.0
                        net_mbq = a_tumor + a_normal
                        admin_mbq = net_mbq / (1.0 - float(lsf_order)/100.0)
                        rec = {
                            "target_dose_gy": float(target_dose_gy), "target_mass_g": float(m_t),
                            "required_net_activity_mbq": float(net_mbq),
                            "required_admin_activity_mbq": float(admin_mbq),
                            "required_admin_activity_gbq": float(admin_mbq/1000.0),
                            "required_admin_activity_mci": float(gbq_to_mci(admin_mbq/1000.0)),
                            "tumor_activity_mbq": float(a_tumor),
                            "normal_liver_activity_mbq": float(a_normal),
                        }
                    else:
                        mass_g = float(treated_vol) * liver_density_order
                        rec = recommend_activity_for_target_dose(float(target_dose_gy), mass_g, float(lsf_order))
                    st.session_state["order_result"] = {"product": product, "planning_basis": planning_basis, **rec}
                    st.session_state["multi_plan"] = None
                except Exception as e:
                    st.error(f"Ordering calculation failed: {e}")
            order = st.session_state.get("order_result")
        else:
            st.caption("Enter one row per angiosome/target. Activity is calculated per target and summed (multi-vial / multi-angiosome).")
            default_rows = [
                {"name": "Angiosome 1 / Target 1", "volume_ml": float(default_liver_vol) if default_liver_vol > 0 else 500.0, "target_dose_gy": 120.0, "lung_shunt_percent": float(lsf_order), "tumor_volume_ml": float(default_tumor_vol), "tn_ratio": float(st.session_state.get("tn_ratio") or 0.0)},
            ]
            rows = st.data_editor(
                default_rows,
                num_rows="dynamic",
                use_container_width=True,
                key="multi_rows",
                column_config={
                    "name": st.column_config.TextColumn("Angiosome/target"),
                    "volume_ml": st.column_config.NumberColumn("Treated volume (mL)", min_value=0.0, step=10.0),
                    "target_dose_gy": st.column_config.NumberColumn("Target dose (Gy)", min_value=0.0, step=5.0),
                    "lung_shunt_percent": st.column_config.NumberColumn("LSF (%)", min_value=0.0, max_value=99.9, step=0.1),
                    "tumor_volume_ml": st.column_config.NumberColumn("Tumor vol (mL)", min_value=0.0, step=5.0),
                    "tn_ratio": st.column_config.NumberColumn("T:N (0=NA)", min_value=0.0, step=0.1),
                },
            )
            if st.button("Calculate multi-angiosome plan", type="primary", key="calc_multi"):
                try:
                    targets = []
                    for r in rows:
                        targets.append({
                            "name": r.get("name", "Target"),
                            "volume_ml": float(r.get("volume_ml") or 0),
                            "target_dose_gy": float(r.get("target_dose_gy") or 0),
                            "lung_shunt_percent": float(r.get("lung_shunt_percent") or lsf_order),
                            "tumor_volume_ml": float(r.get("tumor_volume_ml") or 0),
                            "tn_ratio": float(r.get("tn_ratio") or 0) or None,
                        })
                    mp = plan_multi_angiosome(targets, default_lung_shunt_percent=float(lsf_order), cf=49.67, liver_density_g_ml=liver_density_order)
                    st.session_state["multi_plan"] = mp
                    st.session_state["order_result"] = {
                        "product": product,
                        "planning_basis": "Multi-angiosome / multi-vial",
                        "required_admin_activity_mbq": mp["total_admin_activity_mbq"],
                        "required_admin_activity_gbq": mp["total_admin_activity_gbq"],
                        "required_admin_activity_mci": mp["total_admin_activity_mci"],
                        "required_net_activity_mbq": mp["total_net_activity_mbq"],
                        "target_dose_gy": None,
                    }
                except Exception as e:
                    st.error(f"Multi-angiosome calculation failed: {e}")
            multi_plan = st.session_state.get("multi_plan")
            order = st.session_state.get("order_result")
            if multi_plan and multi_plan.get("targets"):
                st.markdown("##### Per-angiosome plan")
                for t in multi_plan["targets"]:
                    st.write(f"- **{t['name']}**: {t['volume_ml']:.1f} mL, target {t['target_dose_gy']:.0f} Gy, LSF {t['lung_shunt_percent']:.1f}% → **{t['required_admin_activity_gbq']:.3f} GBq** ({t['required_admin_activity_mci']:.1f} mCi)")
                st.info(f"**Total:** {multi_plan['total_admin_activity_gbq']:.3f} GBq ({multi_plan['total_admin_activity_mci']:.1f} mCi | {multi_plan['total_admin_activity_mbq']:.0f} MBq)")

        # --- Product-specific options ---
        st.markdown("#### Product-specific planning")
        extra = {}
        if pinfo.get("supports_week_planning"):
            st.markdown("**TheraSphere treatment timing (week 1/2 / decay planning)**")
            preset = st.selectbox("Treatment timing (relative to calibration)", list(THERASPHERE_WEEK_PRESETS.keys()), key="ts_preset")
            hours = THERASPHERE_WEEK_PRESETS[preset]
            if hours is None:
                hours = st.number_input("Custom hours from calibration to treatment", min_value=0.0, value=72.0, step=1.0, key="ts_custom_hours")
            hours = float(hours)
            extra["treatment_hours_from_calibration"] = hours
            extra["treatment_timing"] = preset
            if order:
                req_treat_gbq = float(order["required_admin_activity_gbq"])
                req_cal_gbq = activity_at_calibration(req_treat_gbq, hours)
                vial = therasphere_vial_suggestion(req_cal_gbq)
                extra["required_gbq_at_treatment"] = req_treat_gbq
                extra["required_gbq_at_calibration"] = req_cal_gbq
                extra["therasphere_vial_suggestion"] = vial
                st.write(f"Activity needed at treatment: **{req_treat_gbq:.3f} GBq**")
                st.write(f"Activity needed at calibration ({hours:.0f} h earlier): **{req_cal_gbq:.3f} GBq**")
                st.write(f"Suggested TheraSphere vial (standard 3–20 GBq, 0.5 GBq steps): **{vial['suggested_vial_gbq']:.1f} GBq**")
                if not vial["within_standard_range"]:
                    st.warning("Required calibration activity is outside standard 3–20 GBq vial range; review planning (split dose / different timing / multi-vial).")
        elif pinfo.get("supports_flex_dose"):
            st.markdown("**SIR-Spheres FLEXdose planning**")
            cal_vial = st.number_input("Calibration vial activity (GBq) (confirm with Sirtex order)", min_value=0.1, value=3.0, step=0.1, key="sirtex_cal_vial")
            extra["calibration_vial_gbq"] = float(cal_vial)
            if order:
                flex = sirtex_flex_plan(float(order["required_admin_activity_gbq"]), calibration_gbq=float(cal_vial))
                extra["sirtex_flex_plan"] = flex
                st.write(f"Required administered activity: **{flex['required_admin_gbq']:.3f} GBq**")
                st.write(f"Fraction of {cal_vial:.2f} GBq calibration vial: **{flex['fraction_of_vial_percent']:.1f}%**")
                if not flex["within_single_vial"]:
                    st.warning("Required activity exceeds a single calibration vial. Plan multi-vial / split administration per IFU.")
                st.caption("FLEXdose Select supports patient-specific drawn activity and split dosing; confirm drawn volume/residual/waste and ordering with Sirtex.")
        else:
            st.caption("No product-specific week/flex calculator for this product; use standard activity ordering and local IFU.")

        st.session_state["order_extra"] = extra

    with c2:
        order = st.session_state.get("order_result")
        multi_plan = st.session_state.get("multi_plan")
        extra = st.session_state.get("order_extra") or {}
        st.markdown("#### Ordering summary")
        if not order:
            st.info("Calculate ordering activity to see the summary.")
        else:
            admin_gbq = float(order["required_admin_activity_gbq"])
            admin_mci = float(order["required_admin_activity_mci"])
            if PRODUCTS[order["product"]]["ordering_unit"] == "GBq":
                primary = f"{admin_gbq:.3f} GBq"
                secondary = f"({admin_mci:.1f} mCi | {admin_gbq*1000:.0f} MBq)"
            else:
                primary = f"{admin_mci:.1f} mCi"
                secondary = f"({admin_gbq:.3f} GBq | {admin_gbq*1000:.0f} MBq)"

            lines = [f"<b>Product:</b> {order['product']}", f"<b>Basis:</b> {order.get('planning_basis','—')}", f"<b>Default LSF:</b> {lsf_order:.2f}%"]
            if multi_plan and multi_plan.get("targets"):
                lines.append(f"<b>Targets:</b> {len(multi_plan['targets'])} (multi-angiosome/multi-vial)")
            if extra.get("required_gbq_at_calibration") is not None:
                lines.append(f"<b>At treatment:</b> {extra['required_gbq_at_treatment']:.3f} GBq")
                lines.append(f"<b>At calibration:</b> {extra['required_gbq_at_calibration']:.3f} GBq ({extra.get('treatment_timing','')})")
                if extra.get("therasphere_vial_suggestion"):
                    lines.append(f"<b>Suggested vial:</b> {extra['therasphere_vial_suggestion']['suggested_vial_gbq']:.1f} GBq")
            if extra.get("sirtex_flex_plan"):
                fp = extra["sirtex_flex_plan"]
                lines.append(f"<b>Flex fraction:</b> {fp['fraction_of_vial_percent']:.1f}% of {fp['calibration_vial_gbq']:.2f} GBq vial")
            st.markdown(f"<div class='card'><div class='step'>Recommended activity to order/administer</div>"
                        f"<div style='font-size:1.8rem;font-weight:700'>{primary}</div>"
                        f"<div class='small-muted'>{secondary}</div>"
                        f"<div style='margin-top:0.5rem'>{'<br/>'.join(lines)}</div></div>", unsafe_allow_html=True)
            st.warning("Ordering assist only. Confirm prescribed activity, decay/timing, calibration, vial sizes, residual/waste, and manufacturer IFU before placing order.")

    # ---------- Printable report ----------
    st.markdown("---")
    st.markdown("#### Printable dosimetry calculation sheet")

    order = st.session_state.get("order_result")
    pr = st.session_state.get("partition_results")
    vr = st.session_state.get("dose_results")
    multi_plan = st.session_state.get("multi_plan")
    extra = st.session_state.get("order_extra") or {}

    def _fmt(v, fmt="{:.2f}", suffix=""):
        if v is None:
            return "N/A"
        try:
            return fmt.format(v) + suffix
        except Exception:
            return str(v)

    report_rows = [
        ("Patient ID", patient_id or "—"),
        ("Patient name", patient_name or "—"),
        ("Date", str(treatment_date)),
        ("Treatment type", target_type),
        ("Product", (order or {}).get("product", "—")),
        ("Planning basis", (order or {}).get("planning_basis", "—")),
        ("Administered/planned activity", _fmt((pr or {}).get("administered_activity_mbq") or (order or {}).get("required_admin_activity_mbq"), "{:.1f}", " MBq")),
        ("Activity (GBq)", _fmt(((pr or {}).get("administered_activity_mbq") or (order or {}).get("required_admin_activity_mbq") or 0)/1000.0, "{:.4f}", " GBq")),
        ("Activity (mCi)", _fmt(gbq_to_mci(((pr or {}).get("administered_activity_mbq") or (order or {}).get("required_admin_activity_mbq") or 0)/1000.0), "{:.2f}", " mCi")),
        ("Lung shunt", _fmt(st.session_state.get('lung_shunt_percent'), "{:.2f}", " %")),
        ("T:N ratio", _fmt(st.session_state.get('tn_ratio'), "{:.2f}", "")),
        ("Treated liver volume", _fmt((pr or {}).get('liver_volume_ml') or default_liver_vol, "{:.1f}", " mL")),
        ("Tumor volume", _fmt((pr or {}).get('tumor_volume_ml') or default_tumor_vol, "{:.1f}", " mL")),
        ("Normal liver volume", _fmt((pr or {}).get('normal_liver_volume_ml') or default_normal_vol, "{:.1f}", " mL")),
        ("Mean target/liver dose (partition)", _fmt((pr or {}).get('mean_liver_dose_gy'), "{:.2f}", " Gy")),
        ("Tumor dose (partition)", _fmt((pr or {}).get('tumor_dose_gy'), "{:.2f}", " Gy")),
        ("Normal liver dose (partition)", _fmt((pr or {}).get('normal_liver_dose_gy'), "{:.2f}", " Gy")),
        ("Lung dose (partition est.)", _fmt((pr or {}).get('lung_dose_gy'), "{:.2f}", " Gy")),
        ("Mean target dose (voxel)", _fmt((vr or {}).get('mean_liver_dose_gy'), "{:.2f}", " Gy")),
        ("Max target dose (voxel)", _fmt((vr or {}).get('max_liver_dose_gy'), "{:.2f}", " Gy")),
        ("V100 (voxel)", _fmt((vr or {}).get('v100_ml'), "{:.1f}", " mL")),
        ("V120 (voxel)", _fmt((vr or {}).get('v120_ml'), "{:.1f}", " mL")),
    ]
    if extra.get("required_gbq_at_calibration") is not None:
        report_rows += [
            ("Treatment timing", str(extra.get("treatment_timing", ""))),
            ("Hours from calibration", _fmt(extra.get("treatment_hours_from_calibration"), "{:.0f}", " h")),
            ("Required activity at treatment", _fmt(extra.get("required_gbq_at_treatment"), "{:.3f}", " GBq")),
            ("Required activity at calibration", _fmt(extra.get("required_gbq_at_calibration"), "{:.3f}", " GBq")),
            ("Suggested TheraSphere vial", _fmt((extra.get("therasphere_vial_suggestion") or {}).get("suggested_vial_gbq"), "{:.1f}", " GBq")),
        ]
    if extra.get("sirtex_flex_plan"):
        fp = extra["sirtex_flex_plan"]
        report_rows += [
            ("SIR-Spheres calibration vial", _fmt(fp.get("calibration_vial_gbq"), "{:.2f}", " GBq")),
            ("SIR-Spheres flex fraction", _fmt(fp.get("fraction_of_vial_percent"), "{:.1f}", " %")),
        ]
    report_rows += [
        ("Lung mass assumption", _fmt(lung_mass_g, "{:.0f}", " g")),
        ("Liver density assumption", _fmt(liver_density, "{:.2f}", " g/mL")),
        ("Notes", notes or "—"),
    ]

    multi_rows_html = ""
    if multi_plan and multi_plan.get("targets"):
        mrows = "".join([f"<tr><td style='padding:4px 6px;border-bottom:1px solid #eee'>{t['name']}</td><td>{t['volume_ml']:.1f}</td><td>{t['target_dose_gy']:.0f}</td><td>{t['lung_shunt_percent']:.1f}%</td><td>{t['required_admin_activity_gbq']:.3f}</td><td>{t['required_admin_activity_mci']:.1f}</td></tr>" for t in multi_plan['targets']])
        multi_rows_html = f"""<h2 style='font-size:14px;margin-top:16px'>Multi-angiosome / multi-vial plan</h2>
<table style='border-collapse:collapse;width:100%;max-width:900px;font-size:12px'>
<tr><th style='text-align:left'>Target</th><th>Vol (mL)</th><th>Dose (Gy)</th><th>LSF</th><th>GBq</th><th>mCi</th></tr>
{mrows}
<tr><th style='text-align:left;padding-top:6px'>Total</th><th></th><th></th><th></th><th>{multi_plan['total_admin_activity_gbq']:.3f}</th><th>{multi_plan['total_admin_activity_mci']:.1f}</th></tr>
</table>"""

    html_rows = "".join([f"<tr><th style='text-align:left;padding:6px 8px;border-bottom:1px solid #eee;width:38%'>{k}</th><td style='padding:6px 8px;border-bottom:1px solid #eee'>{v}</td></tr>" for k,v in report_rows])
    report_html = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>Y-90 Dosimetry Report</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;margin:24px;color:#111}}
h1{{font-size:20px;margin-bottom:4px}} .muted{{color:#555;font-size:12px}}
table{{border-collapse:collapse;width:100%;max-width:900px;margin-top:14px}}
.disc{{margin-top:16px;font-size:12px;color:#7a2e00;background:#fff7ed;border:1px solid #fed7aa;padding:10px;border-radius:8px;max-width:900px}}
@media print{{button{{display:none}}}}
</style></head><body>
<h1>DrLighthunter Integrated Y90 Radioembolisation Dosimetry — Calculation Sheet</h1>
<div class='muted'>Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
<table>{html_rows}</table>
{multi_rows_html}
<div class='disc'><b>Disclaimer:</b> Research/support calculation sheet only. Not a cleared medical device. Verify all segmentations, volumes, assumptions (lung mass, density, LSF, T:N), dose calculations, decay/timing, vial selection, and product ordering details against clinical protocol and manufacturer IFU before treatment.</div>
<p><button onclick='window.print()' style='margin-top:12px;padding:8px 14px'>Print / Save as PDF</button></p>
</body></html>"""

    st.download_button("Download printable report (HTML)", data=report_html, file_name="y90_dosimetry_calc_sheet.html", mime="text/html")
    with st.expander("Preview report", expanded=False):
        st.components.v1.html(report_html, height=700, scrolling=True)
