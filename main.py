from fastapi import FastAPI
from dotenv import load_dotenv

load_dotenv()

from src.env import env_loader
env_loader.init()

from src.vietocr.controllers.vietocr_controller import ocr_vietocr_router

import time 
from src.vietocr.services.vietocr_service import lifespan

tags_metadata = [
    {
        "name": "OCR VietOCR",
        "description": "API for Vietnamese OCR using VietOCR model.",
    },
]

app = FastAPI(openapi_tags=tags_metadata, lifespan = lifespan)

# Include routers
app.include_router(ocr_vietocr_router, tags=["OCR VietOCR"])


if __name__ == '__main__':
    env = env_loader.get_env()
    uvicorn.run("main:app", host=APP_HOST, port=APP_PORT, reload=True)

