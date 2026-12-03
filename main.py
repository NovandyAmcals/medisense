import json
import os
import shutil
from datetime import datetime
from typing import Optional

import joblib
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
from sqlalchemy.orm import Session
from starlette.middleware.sessions import SessionMiddleware

from database import Base, HospitalPolicy, MedicalSupplyStock, ScanPredictionRecord, StaffUser, engine, get_db

Base.metadata.create_all(bind=engine)

app = FastAPI(title="MediSense — Sistem Diagnostik Citra Medis AI & Manajemen Rumah Sakit")
app.add_middleware(SessionMiddleware, secret_key="medisense-uas-2026-secret")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

UPLOAD_DIR = "static/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

MODEL_PATH = "vision_ai_model.joblib"
METRICS_PATH = "vision_metrics.json"

vision_model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
with open(METRICS_PATH, "r") as f:
    vision_metrics = json.load(f)


def extract_image_features(img: Image.Image) -> np.ndarray:
    gray = img.convert("L").resize((128, 128))
    arr = np.asarray(gray, dtype=np.float32) / 255.0

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    p25, p50, p75, p90 = [float(x) for x in np.percentile(arr, [25, 50, 75, 90])]
    iqr_val = p75 - p25

    gx = np.abs(np.diff(arr, axis=1))
    gy = np.abs(np.diff(arr, axis=0))
    grad_mean = float(np.mean(gx) + np.mean(gy)) * 0.5
    grad_std = float(np.std(gx) + np.std(gy)) * 0.5

    center = arr[36:92, 36:92]
    periphery_mask = np.ones_like(arr, dtype=bool)
    periphery_mask[36:92, 36:92] = False
    focal_ratio = float(np.mean(center)) / (float(np.mean(arr[periphery_mask])) + 1e-5)

    bright_frac = float(np.mean(arr > 0.72))
    dark_frac = float(np.mean(arr < 0.22))

    return np.array([[
        mean_val, std_val, p25, p50, p75, p90,
        iqr_val, grad_mean, grad_std, focal_ratio,
        bright_frac, dark_frac
    ]], dtype=np.float32)


def seed_database(db: Session):
    if db.query(StaffUser).count() == 0:
        db.add_all([
            StaffUser(full_name="Dr. Hendra Wijaya, Sp.PD", username="admin", email="admin@medisense.id", phone="081211112222", password="admin123", role="admin", department="Administrasi Rumah Sakit", shift="Shift Harian (08:00-17:00)"),
            StaffUser(full_name="Dr. Clarissa Tan, Sp.P", username="dr.clarissa", email="clarissa@medisense.id", phone="081233334444", password="doctor123", role="doctor", department="Pulmonologi & Radiologi", shift="Pagi (07:00-15:00)"),
            StaffUser(full_name="Ns. Rina Marlina, S.Kep", username="ns.rina", email="rina@medisense.id", phone="081255556666", password="nurse123", role="nurse", department="Triase Diagnostik", shift="Siang (14:00-22:00)"),
            StaffUser(full_name="Budi Santoso", username="budi.log", email="budi.log@medisense.id", phone="081277778888", password="staff123", role="staff", department="Logistik Medis", shift="Pagi (07:00-15:00)"),
        ])

    if db.query(MedicalSupplyStock).count() == 0:
        db.add_all([
            MedicalSupplyStock(supply_code="MED001", supply_name="Digital X-Ray Detector Cassette", category="Radiologi", unit="Unit", stock_qty=12, reorder_level=5),
            MedicalSupplyStock(supply_code="MED002", supply_name="Masker Respirator N95 Steril", category="APD", unit="Kotak", stock_qty=78, reorder_level=25),
            MedicalSupplyStock(supply_code="MED003", supply_name="Sensor Probe Pulse Oximeter", category="Diagnostik", unit="Pak", stock_qty=34, reorder_level=15),
            MedicalSupplyStock(supply_code="MED004", supply_name="Nebulizer Chamber & Tubing Kit", category="Respirasi", unit="Pak", stock_qty=11, reorder_level=15),
            MedicalSupplyStock(supply_code="MED005", supply_name="Spuit Media Kontras 50ml", category="Radiologi", unit="Kotak", stock_qty=46, reorder_level=20),
        ])

    if db.query(HospitalPolicy).count() == 0:
        db.add(HospitalPolicy(triage_sla_hours=24, high_risk_alert_threshold=75.0, max_active_cases_per_doctor=25))

    sample_copies = [
        ("model_training/sample_images/abnormal/abnormal_1.png", "static/uploads/seed_abnormal_1.png"),
        ("model_training/sample_images/normal/normal_1.png", "static/uploads/seed_normal_1.png"),
        ("model_training/sample_images/abnormal/abnormal_2.png", "static/uploads/seed_abnormal_2.png"),
    ]
    for src, dst in sample_copies:
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)

    if db.query(ScanPredictionRecord).count() == 0:
        db.add_all([
            ScanPredictionRecord(
                case_code="SCN-2026-001", patient_name="Siti Rahmawati", patient_age=47,
                gender="Perempuan", scan_type="Thoracic Scan", image_filename="seed_abnormal_1.png",
                mean_intensity=0.582, edge_density=0.048, focal_ratio=1.34,
                prediction_label="Abnormal / High Risk", risk_severity="High Risk",
                confidence_score=96.40,
                clinical_notes="Terdeteksi klaster opasitas fokal tinggi; disarankan evaluasi lanjutan dokter spesialis.",
                reviewed_by="Dr. Clarissa Tan, Sp.P"
            ),
            ScanPredictionRecord(
                case_code="SCN-2026-002", patient_name="Andi Pratama", patient_age=31,
                gender="Laki-laki", scan_type="Thoracic Scan", image_filename="seed_normal_1.png",
                mean_intensity=0.341, edge_density=0.021, focal_ratio=0.98,
                prediction_label="Normal", risk_severity="Low Risk",
                confidence_score=98.10,
                clinical_notes="Pola jaringan dasar seragam tanpa kelainan fokal.",
                reviewed_by="Ns. Rina Marlina, S.Kep"
            ),
            ScanPredictionRecord(
                case_code="SCN-2026-003", patient_name="Dewi Kusuma", patient_age=54,
                gender="Perempuan", scan_type="Cellular Microscopy", image_filename="seed_abnormal_2.png",
                mean_intensity=0.619, edge_density=0.055, focal_ratio=1.42,
                prediction_label="Abnormal / High Risk", risk_severity="High Risk",
                confidence_score=93.85,
                clinical_notes="Terdeteksi mikro-klaster kontras tinggi; ditandai untuk triase prioritas.",
                reviewed_by="Dr. Clarissa Tan, Sp.P"
            ),
        ])
    db.commit()


@app.on_event("startup")
def startup_event():
    db = next(get_db())
    seed_database(db)


def current_user(request: Request):
    return request.session.get("user")


# ==================== HALAMAN PUBLIK & PREDIKSI AI DOKTER/PERAWAT ====================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request, db: Session = Depends(get_db)):
    total_scans = db.query(ScanPredictionRecord).count()
    high_risk_scans = db.query(ScanPredictionRecord).filter(ScanPredictionRecord.risk_severity == "High Risk").count()
    return templates.TemplateResponse("home.html", {
        "request": request,
        "user": current_user(request),
        "metrics": vision_metrics,
        "total_scans": total_scans,
        "high_risk_scans": high_risk_scans,
        "active_page": "home"
    })


@app.get("/predict", response_class=HTMLResponse)
async def predict_view(
    request: Request,
    q: Optional[str] = "",
    risk_filter: Optional[str] = "all",
    db: Session = Depends(get_db)
):
    """Operasi READ: Menampilkan Formulir Unggah Pemindaian + Seluruh Hasil Prediksi AI"""
    query = db.query(ScanPredictionRecord)
    if q:
        query = query.filter(
            (ScanPredictionRecord.patient_name.ilike(f"%{q}%")) |
            (ScanPredictionRecord.case_code.ilike(f"%{q}%"))
        )
    if risk_filter == "high":
        query = query.filter(ScanPredictionRecord.risk_severity == "High Risk")
    elif risk_filter == "low":
        query = query.filter(ScanPredictionRecord.risk_severity == "Low Risk")

    records = query.order_by(ScanPredictionRecord.id.desc()).all()

    return templates.TemplateResponse("predict.html", {
        "request": request,
        "user": current_user(request),
        "records": records,
        "q": q,
        "risk_filter": risk_filter,
        "active_page": "predict"
    })


@app.post("/predict/create")
async def predict_create(
    request: Request,
    patient_name: str = Form(...),
    patient_age: int = Form(...),
    gender: str = Form("Perempuan"),
    scan_type: str = Form("Thoracic Scan"),
    clinical_notes: str = Form(""),
    scan_file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """Operasi CREATE: Menyimpan gambar pemindaian, menjalankan model AI, & menyimpan ke database"""
    ext = os.path.splitext(scan_file.filename)[1].lower()
    if ext not in [".png", ".jpg", ".jpeg", ".webp"]:
        ext = ".png"

    ts = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    saved_filename = f"scan_{ts}{ext}"
    saved_path = os.path.join(UPLOAD_DIR, saved_filename)

    with open(saved_path, "wb") as buffer:
        shutil.copyfileobj(scan_file.file, buffer)

    img = Image.open(saved_path)
    feats = extract_image_features(img)

    if vision_model is not None:
        pred_cls = int(vision_model.predict(feats)[0])
        proba = vision_model.predict_proba(feats)[0]
        confidence = round(float(proba[pred_cls]) * 100, 2)
        if pred_cls == 1:
            label = "Abnormal / High Risk"
            severity = "High Risk"
        else:
            label = "Normal"
            severity = "Low Risk"
    else:
        label = "Abnormal / High Risk"
        severity = "High Risk"
        confidence = 90.0

    count = db.query(ScanPredictionRecord).count() + 1
    case_code = f"SCN-2026-{count:03d}"
    user = current_user(request)
    reviewer = user["full_name"] if user else "Dr. Clarissa Tan, Sp.P"

    new_record = ScanPredictionRecord(
        case_code=case_code,
        patient_name=patient_name,
        patient_age=patient_age,
        gender=gender,
        scan_type=scan_type,
        image_filename=saved_filename,
        mean_intensity=round(float(feats[0][0]), 4),
        edge_density=round(float(feats[0][7]), 4),
        focal_ratio=round(float(feats[0][9]), 4),
        prediction_label=label,
        risk_severity=severity,
        confidence_score=confidence,
        clinical_notes=clinical_notes or "Skrining biomarker citra medis AI selesai diproses.",
        reviewed_by=reviewer
    )
    db.add(new_record)
    db.commit()
    return RedirectResponse(url="/predict", status_code=303)


@app.post("/predict/delete/{record_id}")
async def predict_delete(record_id: int, redirect_to: str = Form("/predict"), db: Session = Depends(get_db)):
    """Operasi DELETE: Menghapus data hasil prediksi dari database & penyimpanan"""
    rec = db.query(ScanPredictionRecord).filter(ScanPredictionRecord.id == record_id).first()
    if rec:
        img_path = os.path.join(UPLOAD_DIR, rec.image_filename)
        if os.path.exists(img_path) and not rec.image_filename.startswith("seed_"):
            try:
                os.remove(img_path)
            except OSError:
                pass
        db.delete(rec)
        db.commit()
    return RedirectResponse(url=redirect_to, status_code=303)


@app.get("/about", response_class=HTMLResponse)
async def about(request: Request):
    return templates.TemplateResponse("about.html", {
        "request": request,
        "user": current_user(request),
        "metrics": vision_metrics,
        "active_page": "about"
    })


@app.get("/contact", response_class=HTMLResponse)
async def contact(request: Request):
    return templates.TemplateResponse("contact.html", {
        "request": request,
        "user": current_user(request),
        "active_page": "contact"
    })


# ==================== AUTENTIKASI (MASUK & DAFTAR) ====================

@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, error: Optional[str] = None):
    return templates.TemplateResponse("login.html", {"request": request, "error": error})


@app.post("/login")
async def login_post(
    request: Request,
    identifier: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db)
):
    user = db.query(StaffUser).filter(
        (StaffUser.username == identifier) | (StaffUser.email == identifier)
    ).first()
    if not user or user.password != password:
        return templates.TemplateResponse("login.html", {
            "request": request,
            "error": "Username/email atau kata sandi salah. Coba admin / admin123 atau dr.clarissa / doctor123."
        })

    request.session["user"] = {
        "id": user.id,
        "full_name": user.full_name,
        "username": user.username,
        "role": user.role,
        "department": user.department
    }
    if user.role in ["admin", "doctor", "nurse", "staff"]:
        return RedirectResponse(url="/admin/dashboard", status_code=303)
    return RedirectResponse(url="/predict", status_code=303)


@app.get("/register", response_class=HTMLResponse)
async def register_page(request: Request, error: Optional[str] = None):
    return templates.TemplateResponse("register.html", {"request": request, "error": error})


@app.post("/register")
async def register_post(
    request: Request,
    full_name: str = Form(...),
    email: str = Form(...),
    phone: str = Form(...),
    password: str = Form(...),
    confirm_password: str = Form(...),
    db: Session = Depends(get_db)
):
    if password != confirm_password:
        return templates.TemplateResponse("register.html", {
            "request": request,
            "error": "Konfirmasi kata sandi tidak cocok."
        })
    if db.query(StaffUser).filter(StaffUser.email == email).first():
        return templates.TemplateResponse("register.html", {
            "request": request,
            "error": "Email sudah terdaftar dalam sistem."
        })

    base_user = email.split("@")[0].replace(".", "_")
    username = f"{base_user}_{db.query(StaffUser).count() + 1}"
    db.add(StaffUser(
        full_name=full_name,
        username=username,
        email=email,
        phone=phone,
        password=password,
        role="nurse",
        department="Triase Klinis",
        shift="Pagi (07:00-15:00)"
    ))
    db.commit()
    return RedirectResponse(url="/login", status_code=303)


@app.get("/logout")
async def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/", status_code=303)


# ==================== KONSOL ADMIN / DOKTER / PERAWAT ====================

@app.get("/admin/dashboard", response_class=HTMLResponse)
async def admin_dashboard(request: Request, db: Session = Depends(get_db)):
    total_scans = db.query(ScanPredictionRecord).count()
    high_risk_count = db.query(ScanPredictionRecord).filter(ScanPredictionRecord.risk_severity == "High Risk").count()
    normal_count = db.query(ScanPredictionRecord).filter(ScanPredictionRecord.risk_severity == "Low Risk").count()
    staff_count = db.query(StaffUser).count()
    low_stock_items = db.query(MedicalSupplyStock).filter(MedicalSupplyStock.stock_qty <= MedicalSupplyStock.reorder_level).all()

    recent_scans = db.query(ScanPredictionRecord).order_by(ScanPredictionRecord.id.desc()).limit(5).all()
    supplies_preview = db.query(MedicalSupplyStock).order_by(MedicalSupplyStock.stock_qty.asc()).limit(4).all()

    return templates.TemplateResponse("admin_dashboard.html", {
        "request": request,
        "user": current_user(request),
        "total_scans": total_scans,
        "high_risk_count": high_risk_count,
        "normal_count": normal_count,
        "staff_count": staff_count,
        "low_stock_count": len(low_stock_items),
        "recent_scans": recent_scans,
        "supplies_preview": supplies_preview,
        "active_admin": "dashboard"
    })


@app.get("/admin/logs", response_class=HTMLResponse)
async def admin_logs(request: Request, tab: Optional[str] = "all", db: Session = Depends(get_db)):
    q = db.query(ScanPredictionRecord)
    if tab == "high":
        q = q.filter(ScanPredictionRecord.risk_severity == "High Risk")
    elif tab == "low":
        q = q.filter(ScanPredictionRecord.risk_severity == "Low Risk")
    logs = q.order_by(ScanPredictionRecord.id.desc()).all()
    return templates.TemplateResponse("admin_logs.html", {
        "request": request,
        "user": current_user(request),
        "logs": logs,
        "tab": tab,
        "active_admin": "logs"
    })


@app.get("/admin/supplies", response_class=HTMLResponse)
async def admin_supplies(request: Request, q: Optional[str] = "", db: Session = Depends(get_db)):
    query = db.query(MedicalSupplyStock)
    if q:
        query = query.filter(
            (MedicalSupplyStock.supply_name.ilike(f"%{q}%")) |
            (MedicalSupplyStock.supply_code.ilike(f"%{q}%")) |
            (MedicalSupplyStock.category.ilike(f"%{q}%"))
        )
    supplies = query.order_by(MedicalSupplyStock.id.asc()).all()
    return templates.TemplateResponse("admin_supplies.html", {
        "request": request,
        "user": current_user(request),
        "supplies": supplies,
        "q": q,
        "active_admin": "supplies"
    })


@app.post("/admin/supplies/add")
async def add_supply(
    supply_code: str = Form(...),
    supply_name: str = Form(...),
    category: str = Form(...),
    unit: str = Form(...),
    stock_qty: int = Form(...),
    reorder_level: int = Form(15),
    db: Session = Depends(get_db)
):
    db.add(MedicalSupplyStock(
        supply_code=supply_code,
        supply_name=supply_name,
        category=category,
        unit=unit,
        stock_qty=stock_qty,
        reorder_level=reorder_level
    ))
    db.commit()
    return RedirectResponse(url="/admin/supplies", status_code=303)


@app.post("/admin/supplies/stock/{supply_id}")
async def update_supply_qty(
    supply_id: int,
    stock_qty: int = Form(...),
    reorder_level: Optional[int] = Form(None),
    db: Session = Depends(get_db)
):
    item = db.query(MedicalSupplyStock).filter(MedicalSupplyStock.id == supply_id).first()
    if item:
        item.stock_qty = stock_qty
        if reorder_level is not None:
            item.reorder_level = reorder_level
        item.updated_at = datetime.utcnow()
        db.commit()
    return RedirectResponse(url="/admin/supplies", status_code=303)

@app.post("/admin/supplies/edit/{supply_id}")
async def edit_supply_full(
    supply_id: int,
    supply_code: str = Form(...),
    supply_name: str = Form(...),
    category: str = Form("Diagnostik"),
    unit: str = Form(...),
    stock_qty: int = Form(...),
    reorder_level: int = Form(15),
    db: Session = Depends(get_db)
):
    item = db.query(MedicalSupplyStock).filter(MedicalSupplyStock.id == supply_id).first()
    if item:
        item.supply_code = supply_code
        item.supply_name = supply_name
        item.category = category or item.category
        item.unit = unit
        item.stock_qty = stock_qty
        item.reorder_level = reorder_level
        item.updated_at = datetime.utcnow()
        db.commit()
    return RedirectResponse(url="/admin/supplies", status_code=303)


@app.post("/admin/supplies/delete/{supply_id}")
async def delete_supply(supply_id: int, db: Session = Depends(get_db)):
    item = db.query(MedicalSupplyStock).filter(MedicalSupplyStock.id == supply_id).first()
    if item:
        db.delete(item)
        db.commit()
    return RedirectResponse(url="/admin/supplies", status_code=303)


@app.get("/admin/settings", response_class=HTMLResponse)
async def admin_settings(request: Request, db: Session = Depends(get_db)):
    policy = db.query(HospitalPolicy).first()
    staff_list = db.query(StaffUser).order_by(StaffUser.id.asc()).all()
    return templates.TemplateResponse("admin_settings.html", {
        "request": request,
        "user": current_user(request),
        "policy": policy,
        "staff_list": staff_list,
        "active_admin": "settings"
    })


@app.post("/admin/settings/policy")
async def save_policy(
    triage_sla_hours: int = Form(...),
    high_risk_alert_threshold: float = Form(...),
    max_active_cases_per_doctor: int = Form(...),
    db: Session = Depends(get_db)
):
    policy = db.query(HospitalPolicy).first()
    if policy:
        policy.triage_sla_hours = triage_sla_hours
        policy.high_risk_alert_threshold = high_risk_alert_threshold
        policy.max_active_cases_per_doctor = max_active_cases_per_doctor
        policy.updated_at = datetime.utcnow()
        db.commit()
    return RedirectResponse(url="/admin/settings", status_code=303)


@app.post("/admin/settings/staff/add")
async def add_staff_member(
    full_name: str = Form(...),
    username: str = Form(...),
    email: str = Form(...),
    role: str = Form(...),
    department: str = Form(...),
    shift: str = Form("Shift Pagi (07:00-15:00)"),
    temp_password: str = Form(...),
    db: Session = Depends(get_db)
):
    db.add(StaffUser(
        full_name=full_name,
        username=username,
        email=email,
        role=role,
        department=department,
        shift=shift,
        password=temp_password,
        status="Active"
    ))
    db.commit()
    return RedirectResponse(url="/admin/settings", status_code=303)


@app.post("/admin/settings/staff/update/{user_id}")
async def update_staff_member(
    user_id: int,
    full_name: Optional[str] = Form(None),
    username: Optional[str] = Form(None),
    email: Optional[str] = Form(None),
    department: str = Form(...),
    shift: str = Form(...),
    role: str = Form(...),
    db: Session = Depends(get_db)
):
    member = db.query(StaffUser).filter(StaffUser.id == user_id).first()
    if member:
        if full_name:
            member.full_name = full_name
        if username and member.username != "admin":
            member.username = username
        if email:
            member.email = email
        member.department = department
        member.shift = shift
        if member.username != "admin":
            member.role = role
        db.commit()
    return RedirectResponse(url="/admin/settings", status_code=303)


@app.post("/admin/settings/staff/role/{user_id}")
async def change_staff_role(user_id: int, role: str = Form(...), db: Session = Depends(get_db)):
    member = db.query(StaffUser).filter(StaffUser.id == user_id).first()
    if member:
        member.role = role
        db.commit()
    return RedirectResponse(url="/admin/settings", status_code=303)


@app.post("/admin/settings/staff/delete/{user_id}")
async def remove_staff(user_id: int, db: Session = Depends(get_db)):
    member = db.query(StaffUser).filter(StaffUser.id == user_id).first()
    if member and member.username != "admin":
        db.delete(member)
        db.commit()
    return RedirectResponse(url="/admin/settings", status_code=303)