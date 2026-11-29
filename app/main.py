from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings

from app.api.routes.upload import router as upload_router
from app.api.routes.dataset import router as dataset_router
from app.api.routes.eda import router as eda_router
from app.api.routes.cleaning import router as cleaning_router
from app.api.routes.preprocessing import router as preprocessing_router
from app.api.routes.feature_engineering import router as feature_router
from app.api.routes.hypothesis import router as hypothesis_router
from app.api.routes.machine_learning import router as ml_router
from app.api.routes.ai import router as ai_router
from app.api.routes.export import router as export_router

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="InsightLab AI – Complete AI-Powered Data Science Workspace API"
)

# Configure CORS — includes Netlify domain + local dev
# FRONTEND_URL is set via Render env var (e.g. https://your-app.netlify.app)
origins = [
    settings.FRONTEND_URL,
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
]

# In development allow all origins; in production restrict to known domains
if settings.ENVIRONMENT != "production":
    origins.append("*")

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount all API routers under /api
app.include_router(upload_router, prefix="/api", tags=["Upload"])
app.include_router(dataset_router, prefix="/api", tags=["Dataset"])
app.include_router(eda_router, prefix="/api", tags=["EDA & Understanding"])
app.include_router(cleaning_router, prefix="/api", tags=["Data Cleaning"])
app.include_router(preprocessing_router, prefix="/api", tags=["Preprocessing"])
app.include_router(feature_router, prefix="/api", tags=["Feature Engineering"])
app.include_router(hypothesis_router, prefix="/api", tags=["Hypothesis Testing"])
app.include_router(ml_router, prefix="/api", tags=["Machine Learning"])
app.include_router(ai_router, prefix="/api", tags=["AI & Gemini"])
app.include_router(export_router, prefix="/api", tags=["Reports & Export"])

@app.get("/")
async def root():
    return {
        "name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "online",
        "message": "Welcome to InsightLab AI Workspace API"
    }

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "gemini_model": settings.GEMINI_MODEL,
        "api_key_configured": bool(settings.GEMINI_API_KEY and settings.GEMINI_API_KEY != "your_actual_api_key_here")
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.BACKEND_HOST, port=settings.BACKEND_PORT, reload=True)
