import os
from fastapi import FastAPI, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from .data_loader import BankDataLoader
_USE_DEEP_ENV = os.getenv("USE_DEEP", "auto").lower()  # "auto" | "true" | "false"
_USE_DEEP = False
trainer = None

if _USE_DEEP_ENV == "false":
    from .model_trainer import ModelTrainer
    trainer = ModelTrainer()
elif _USE_DEEP_ENV in ("true", "auto"):
    try:
        from .deep_model_trainer import DeepModelTrainer
        trainer = DeepModelTrainer()
        _USE_DEEP = True
    except Exception:
        from .model_trainer import ModelTrainer
        trainer = ModelTrainer()
import pandas as pd

app = FastAPI(title="Smart Budget Assistant", description="AI-powered financial insights")

# Mount static files
app.mount("/static", StaticFiles(directory="src/static"), name="static")

# Setup templates
templates = Jinja2Templates(directory="src/templates")

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/status")
async def status():
    return {
        "mode": "deep" if _USE_DEEP else "classic",
        "use_deep_env": _USE_DEEP_ENV,
    }

@app.post("/upload")
async def upload_transactions(file: UploadFile):
    """Endpoint for uploading and processing transaction data"""
    try:
        # Validate file type
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="Only CSV files are allowed")

        # Create temp directory
        safe_name = os.path.basename(file.filename)
        file_path = os.path.join("temp_uploads", safe_name)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        # Save uploaded file
        try:
            with open(file_path, "wb") as f:
                f.write(await file.read())
        except IOError as e:
            raise HTTPException(status_code=500, detail=f"File storage failed: {str(e)}")

        # Process data
        try:
            loader = BankDataLoader(file_path)
            df = loader.load_data()
            df = loader.categorize_transactions(df)
            clustered_df = trainer.train_clustering_model(df)
            analyzed_df = trainer.detect_anomalies(clustered_df)
            budget = trainer.generate_budget_recommendations(analyzed_df)
            trainer.save_models()
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Data processing error: {str(e)}")
        finally:
            # Cleanup temp file
            if os.path.exists(file_path):
                os.remove(file_path)

        return {
            "message": "Data processed successfully",
            "budget_recommendations": budget,
            "anomalies_count": analyzed_df['is_anomaly'].value_counts().to_dict()
        }

    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Modern HTML interface for file upload"""
    return templates.TemplateResponse("index.html", {"request": request})