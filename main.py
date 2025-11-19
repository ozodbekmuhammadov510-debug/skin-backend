from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import uvicorn
import shutil
import os

app = FastAPI()

# Fayllarni saqlash papkasi
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    # Yuklangan faylni saqlash
    file_location = f"{UPLOAD_FOLDER}/{file.filename}"
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Hozircha demo natija qaytaramiz
    # Keyinchalik bu yerda ML modeli ulaymiz
    response = {
        "status": "success",
        "filename": file.filename,
        "prediction": "acne",  # vaqtinchalik
        "confidence": 0.87,    # vaqtinchalik
        "description": "Bu vaqtinchalik demo natija. Keyin model bizga haqiqiy tahlil beradi."
    }

    return JSONResponse(content=response)


if __name__ == "__main__":
    # Backend serverni ishga tushirish
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
