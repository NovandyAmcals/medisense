# MediSense — AI Scan Diagnostics & Hospital Management (FastAPI + PostgreSQL)

## Run Locally
```bash
pip install -r requirements.txt
python model_training/train_vision_ai.py
uvicorn main:app --reload
```
Open `http://127.0.0.1:8000` (Admin: `admin` / `admin123`, Doctor: `dr.clarissa` / `doctor123`).

## Deploy to Neon PostgreSQL & Render
1. Create a Neon PostgreSQL database and run `database_export.sql` (or let SQLAlchemy auto-create tables on startup).
2. Create a Render Web Service:
   - **Build Command:** `pip install -r requirements.txt && python model_training/train_vision_ai.py`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Env Var:** `DATABASE_URL` = postgresql://neondb_owner:npg_e2OtU8dPTBvH@ep-steep-wave-bis7zxqk-pooler.c-5.ap-southeast-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require