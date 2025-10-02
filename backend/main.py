# backend/app/main.py
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from datetime import datetime
import logging
from typing import List

from .request_response import (
    ChecklistRequest, ChecklistResponse, ExplanationRequest, 
    ExplanationResponse, ErrorResponse, IFRSStandard
)
from .ifrs_processor import IFRSProcessor
from .file_handler import FinancialTextExtractor
from .llm_integration import check_model_availability

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="IFRS Audit Checklist AI System",
    description="AI-powered system for automated IFRS compliance checklist generation",
    version="2.0.0"
)

# Enable CORS (restrict in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
ifrs_processor = IFRSProcessor()
text_extractor = FinancialTextExtractor()

class SystemState:
    def __init__(self):
        self.is_initialized = False
        self.initialization_error = None

system_state = SystemState()

@app.on_event("startup")
async def startup_event():
    try:
        logger.info("Initializing IFRS AI System...")
        if not check_model_availability():
            logger.warning("LLM model may not be available")
        system_state.is_initialized = True
        logger.info("System initialized successfully")
    except Exception as e:
        system_state.initialization_error = str(e)
        logger.error(f"Initialization failed: {e}")

async def check_system_ready():
    if not system_state.is_initialized:
        raise HTTPException(status_code=503, detail="System not ready")
    return True

@app.get("/")
async def root():
    return {
        "message": "IFRS Audit Checklist AI System",
        "version": "2.0.0",
        "status": "ready" if system_state.is_initialized else "initializing",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/generate-checklist", response_model=ChecklistResponse)
async def generate_checklist(
    file: UploadFile = File(...),
    standards: List[IFRSStandard] = [IFRSStandard.IFRS_16],
    ready: bool = Depends(check_system_ready)
):
    """Generate checklist from uploaded financial statement"""
    try:
        file_type = file.filename.split('.')[-1].lower()
        if file_type not in ["pdf", "docx", "xlsx", "txt"]:
            raise HTTPException(status_code=400, detail="Unsupported file type")

        file_content = await file.read()
        if not file_content:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        extracted_text = text_extractor.extract_relevant_text(file_content, file_type, standards)
        result = ifrs_processor.process_financial_statement(extracted_text["text"], [s.value for s in standards])

        return ChecklistResponse(**result)

    except Exception as e:
        logger.error(f"Checklist generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.post("/explain-item", response_model=ExplanationResponse)
async def explain_checklist_item(
    request: ExplanationRequest,
    ready: bool = Depends(check_system_ready)
):
    """Explain checklist item"""
    try:
        return ifrs_processor.explain_item(request.item_id)
    except Exception as e:
        logger.error(f"Explanation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")

@app.get("/supported-standards")
async def supported_standards():
    return {"standards": [s.value for s in IFRSStandard]}

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(error=exc.detail).dict()
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(error="Internal server error", details=str(exc)).dict()
    )
