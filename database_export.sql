-- PostgreSQL Schema & Seed Data for MediSense (Neon / Render Ready)
DROP TABLE IF EXISTS scan_predictions CASCADE;
DROP TABLE IF EXISTS medical_supplies CASCADE;
DROP TABLE IF EXISTS hospital_policies CASCADE;
DROP TABLE IF EXISTS staff_users CASCADE;

CREATE TABLE staff_users (
    id SERIAL PRIMARY KEY,
    full_name VARCHAR(120) NOT NULL,
    username VARCHAR(80) UNIQUE NOT NULL,
    email VARCHAR(120) UNIQUE NOT NULL,
    phone VARCHAR(30),
    password VARCHAR(255) NOT NULL,
    role VARCHAR(30) DEFAULT 'doctor',
    department VARCHAR(80) DEFAULT 'Pulmonology & Diagnostics',
    shift VARCHAR(40) DEFAULT 'Morning (07:00-15:00)',
    status VARCHAR(20) DEFAULT 'Active',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE scan_predictions (
    id SERIAL PRIMARY KEY,
    case_code VARCHAR(30) NOT NULL,
    patient_name VARCHAR(120) NOT NULL,
    patient_age INTEGER NOT NULL,
    gender VARCHAR(20) DEFAULT 'Female',
    scan_type VARCHAR(60) DEFAULT 'Chest / Cellular Scan',
    image_filename VARCHAR(255) NOT NULL,
    mean_intensity DOUBLE PRECISION NOT NULL,
    edge_density DOUBLE PRECISION NOT NULL,
    focal_ratio DOUBLE PRECISION NOT NULL,
    prediction_label VARCHAR(60) NOT NULL,
    risk_severity VARCHAR(30) NOT NULL,
    confidence_score DOUBLE PRECISION NOT NULL,
    clinical_notes TEXT,
    reviewed_by VARCHAR(120) DEFAULT 'Dr. Clarissa Tan',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE medical_supplies (
    id SERIAL PRIMARY KEY,
    supply_code VARCHAR(30) UNIQUE NOT NULL,
    supply_name VARCHAR(150) NOT NULL,
    category VARCHAR(60) NOT NULL,
    unit VARCHAR(30) DEFAULT 'Box',
    stock_qty INTEGER DEFAULT 0,
    reorder_level INTEGER DEFAULT 15,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE hospital_policies (
    id SERIAL PRIMARY KEY,
    triage_sla_hours INTEGER DEFAULT 24,
    high_risk_alert_threshold DOUBLE PRECISION DEFAULT 75.0,
    max_active_cases_per_doctor INTEGER DEFAULT 25,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

INSERT INTO staff_users (full_name, username, email, phone, password, role, department, shift, status) VALUES
('Dr. Hendra Wijaya, Sp.PD', 'admin', 'admin@medisense.id', '081211112222', 'admin123', 'admin', 'Hospital Administration', 'Day Shift', 'Active'),
('Dr. Clarissa Tan, Sp.P', 'dr.clarissa', 'clarissa@medisense.id', '081233334444', 'doctor123', 'doctor', 'Pulmonology & Radiology', 'Morning (07:00-15:00)', 'Active'),
('Ns. Rina Marlina, S.Kep', 'ns.rina', 'rina@medisense.id', '081255556666', 'nurse123', 'nurse', 'Diagnostic Triage', 'Afternoon (14:00-22:00)', 'Active'),
('Budi Santoso (Staff Logistics)', 'budi.log', 'budi.log@medisense.id', '081277778888', 'staff123', 'staff', 'Medical Logistics', 'Morning (07:00-15:00)', 'Active');

INSERT INTO medical_supplies (supply_code, supply_name, category, unit, stock_qty, reorder_level) VALUES
('MED001', 'Digital X-Ray Detector Cassette', 'Imaging', 'Unit', 12, 5),
('MED002', 'Sterile N95 Respirator Masks', 'PPE', 'Box', 78, 25),
('MED003', 'Pulse Oximeter Sensor Probes', 'Diagnostic', 'Pack', 34, 15),
('MED004', 'Nebulizer Chamber & Tubing Kit', 'Respiratory', 'Pack', 11, 15),
('MED005', 'Contrast Media Syringe 50ml', 'Radiology', 'Box', 46, 20);

INSERT INTO hospital_policies (triage_sla_hours, high_risk_alert_threshold, max_active_cases_per_doctor) VALUES
(24, 75.0, 25);

INSERT INTO scan_predictions (case_code, patient_name, patient_age, gender, scan_type, image_filename, mean_intensity, edge_density, focal_ratio, prediction_label, risk_severity, confidence_score, clinical_notes, reviewed_by) VALUES
('SCN-2026-001', 'Siti Rahmawati', 47, 'Female', 'Thoracic Scan', 'abnormal_1.png', 0.582, 0.048, 1.34, 'Abnormal / High Risk', 'High Risk', 96.40, 'Focal high-opacity patch detected in right mid-zone; urgent pulmonologist review advised.', 'Dr. Clarissa Tan, Sp.P'),
('SCN-2026-002', 'Andi Pratama', 31, 'Male', 'Thoracic Scan', 'normal_1.png', 0.341, 0.021, 0.98, 'Normal', 'Low Risk', 98.10, 'Clear lung fields and symmetric baseline density.', 'Ns. Rina Marlina, S.Kep'),
('SCN-2026-003', 'Dewi Kusuma', 54, 'Female', 'Cellular Microscopy', 'abnormal_2.png', 0.619, 0.055, 1.42, 'Abnormal / High Risk', 'High Risk', 93.85, 'Elevated focal cluster density; recommended secondary imaging.', 'Dr. Clarissa Tan, Sp.P');
