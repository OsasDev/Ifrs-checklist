from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from ifrs_processor import IFRSProcessor
import uvicorn

app = FastAPI(title="IFRS Checklist Validator")

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins; replace with your frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize processor
processor = IFRSProcessor()

@app.post("/validate_checklist/")
async def validate_checklist(
    standard: str = Form(...),
    file: UploadFile = File(None),
    text: str = Form(None)
):
    if file is not None:
        content = await file.read()
        financial_text = content.decode("utf-8")
    elif text:
        financial_text = text
    else:
        return JSONResponse(
            status_code=400,
            content={"error": "Please provide either a file or text."}
        )

    results = processor.generate_validated_checklist(financial_text, standard)
    return JSONResponse(content={"standard": standard, "results": results})

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
