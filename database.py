import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from pathlib import Path
from dotenv import load_dotenv


ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)
# Neon / Render PostgreSQL connection string via DATABASE_URL env var
# Example: postgresql://user:pass@ep-xyz.region.aws.neon.tech/neondb?sslmode=require
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./medisense_pro.db")

if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,  
    pool_recycle=300,    
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class StaffUser(Base):
    __tablename__ = "staff_users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=False)
    username = Column(String(80), unique=True, index=True, nullable=False)
    email = Column(String(120), unique=True, index=True, nullable=False)
    phone = Column(String(30), nullable=True)
    password = Column(String(255), nullable=False)
    role = Column(String(30), default="doctor")  # admin, doctor, nurse, staff, patient
    department = Column(String(80), default="Pulmonology & Diagnostics")
    shift = Column(String(40), default="Morning (07:00-15:00)")
    status = Column(String(20), default="Active")
    created_at = Column(DateTime, default=datetime.utcnow)


class ScanPredictionRecord(Base):
    """Core AI Image Prediction Table supporting Create, Read, and Delete (Exam Item 3)"""
    __tablename__ = "scan_predictions"

    id = Column(Integer, primary_key=True, index=True)
    case_code = Column(String(30), index=True, nullable=False)
    patient_name = Column(String(120), nullable=False)
    patient_age = Column(Integer, nullable=False)
    gender = Column(String(20), default="Female")
    scan_type = Column(String(60), default="Chest / Cellular Scan")
    image_filename = Column(String(255), nullable=False)
    mean_intensity = Column(Float, nullable=False)
    edge_density = Column(Float, nullable=False)
    focal_ratio = Column(Float, nullable=False)
    prediction_label = Column(String(60), nullable=False)  # 'Normal' or 'Abnormal / High Risk'
    risk_severity = Column(String(30), nullable=False)     # 'Low Risk' or 'High Risk'
    confidence_score = Column(Float, nullable=False)
    clinical_notes = Column(Text, nullable=True)
    reviewed_by = Column(String(120), default="Dr. Clarissa Tan")
    created_at = Column(DateTime, default=datetime.utcnow)


class MedicalSupplyStock(Base):
    """Hospital Medical Supply Stock Table (Mirrors Aksara Book Stock CRUD)"""
    __tablename__ = "medical_supplies"

    id = Column(Integer, primary_key=True, index=True)
    supply_code = Column(String(30), unique=True, nullable=False)
    supply_name = Column(String(150), nullable=False)
    category = Column(String(60), nullable=False)
    unit = Column(String(30), default="Box")
    stock_qty = Column(Integer, default=0)
    reorder_level = Column(Integer, default=15)
    updated_at = Column(DateTime, default=datetime.utcnow)


class HospitalPolicy(Base):
    """Hospital & Triage Configuration Table (Mirrors Aksara Left-Side Settings)"""
    __tablename__ = "hospital_policies"

    id = Column(Integer, primary_key=True, index=True)
    triage_sla_hours = Column(Integer, default=24)
    high_risk_alert_threshold = Column(Float, default=75.0)
    max_active_cases_per_doctor = Column(Integer, default=25)
    updated_at = Column(DateTime, default=datetime.utcnow)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
