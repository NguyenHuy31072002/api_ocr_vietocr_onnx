from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import io
import json

from src.vietocr.services.vietocr_service import (
    model_data,
    LogTime,
    check_gpu,
    crop_add_box_encode_jpeg,
    model_run,
    generate_uuid
)

ocr_vietocr_router = APIRouter(prefix="/vietocr")


@ocr_vietocr_router.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        if not model_data:
            raise HTTPException(status_code=503, detail="Models not loaded yet")
        
        log_time = LogTime()
        gpu_status = check_gpu()
        print("gpu_status", gpu_status)

        contents = await file.read()
        img = Image.open(io.BytesIO(contents))
        
        text = model_run(img)
        log_time.end("predict_one_image")
        
        return JSONResponse(content={
            "success": True,
            "text": text,
            "filename": file.filename
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@ocr_vietocr_router.post("/predict-batch")
async def do_predict_batch(file: UploadFile = File(...), rec_boxes: str = Form(...)):
    log_time = LogTime()
    file_data = await file.read()
    img_data = Image.open(io.BytesIO(file_data))
    rec_boxes_data = json.loads(rec_boxes)

    contents_1 = []
    total = len(rec_boxes_data)

    for idx, box in enumerate(rec_boxes_data):
        print(f"Line {idx + 1}/{total}")
        box_id = generate_uuid()
        img_cropped_res = crop_add_box_encode_jpeg(box, img_data)
        img_cropped_data = img_cropped_res["img_cropped_data"]
        content = model_run(img_cropped_data)
        contents_1.append({
            "box_id": box_id,
            "box": box,
            "content": content
        })
    log_time.end("predict_batch_total_time")
    return JSONResponse(content=contents_1)
