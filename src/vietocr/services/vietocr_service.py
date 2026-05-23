# app/vietocr/services/service.py
from PIL import Image
import io
import time
import torch
import onnxruntime
import numpy as np
from contextlib import asynccontextmanager
from io import BytesIO
import uuid
import cv2
import json

from vietocr_onnx.tool.config import Cfg
from vietocr_onnx.tool.translate import build_model, process_input
from vietocr_onnx.core.config.constant import Seq2Seq, CNN_ONNX, ENCODER_ONNX, DECODER_ONNX

import os
import yaml
import boto3
from botocore.client import Config

from src.env import env_loader

# Global variables để lưu model và sessions
model_data = {}

class LogTime:
    def __init__(self):
        self.start_time = time.time()
        self.end_time = None
        self.diff_time = None

    def end(self, title):
        self.end_time = time.time()
        self.diff_time = self.end_time - self.start_time
        print(f"{title}: {self.diff_time:.2f} giây")
        print(f"{title}: start_time :{self.start_time}")
        print(f"{title}: end_time   :{self.end_time}")


def download_models_from_minio():
    """Tải các file model .onnx và .onnx.data từ MinIO về thư mục /models"""
    os.makedirs(env_loader.get_env().MODEL_DIR, exist_ok=True)

    # Tạo client S3/MinIO
    s3 = boto3.client(
        "s3",
        endpoint_url=env_loader.get_env().ENDPOINT_URL,
        aws_access_key_id=env_loader.get_env().ACCESS_KEY_ID,
        aws_secret_access_key=env_loader.get_env().SECURE_ACCESS_KEY,
        region_name=env_loader.get_env().REGION,
        config=Config(signature_version="s3v4"),
    )

    bucket = env_loader.get_env().BUCKET_NAME
    prefix = env_loader.get_env().PREFIX

    try:
        response = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
        if "Contents" not in response:
            print("⚠️ Không tìm thấy file nào trong bucket/prefix chỉ định.")
            return

        # Lọc ra các file .onnx và .onnx.data
        model_files = [
            obj["Key"] 
            for obj in response["Contents"] 
            if obj["Key"].endswith(".onnx") or obj["Key"].endswith(".onnx.data")
        ]

        if not model_files:
            print("⚠️ Không có file .onnx hoặc .onnx.data nào trong bucket/prefix.")
            return

        # Tách riêng để track
        onnx_files = [f for f in model_files if f.endswith(".onnx")]
        data_files = [f for f in model_files if f.endswith(".onnx.data")]

        print(f"📦 Found {len(onnx_files)} .onnx files and {len(data_files)} .onnx.data files")

        # Download tất cả files
        downloaded_files = []
        failed_files = []

        for s3_key in model_files:
            fname = os.path.basename(s3_key)
            local_path = os.path.join(env_loader.get_env().MODEL_DIR, fname)

            try:
                # Lấy size của file
                head_response = s3.head_object(Bucket=bucket, Key=s3_key)
                file_size_mb = head_response['ContentLength'] / (1024 * 1024)
                
                print(f"⬇️  Downloading {bucket}/{s3_key} ({file_size_mb:.2f} MB) → {local_path}")
                
                s3.download_file(bucket, s3_key, local_path)
                
                # Verify file đã download
                if os.path.exists(local_path):
                    local_size_mb = os.path.getsize(local_path) / (1024 * 1024)
                    print(f"   ✓ Downloaded successfully ({local_size_mb:.2f} MB)")
                    downloaded_files.append(fname)
                else:
                    print(f"   ❌ File not found after download: {local_path}")
                    failed_files.append(fname)
                    
            except Exception as e:
                print(f"❌ Failed to download {s3_key}: {e}")
                failed_files.append(fname)
                raise

        # Verify integrity
        print("\n" + "="*60)
        print("🔍 Verifying model integrity...")
        
        for onnx_file in onnx_files:
            onnx_basename = os.path.basename(onnx_file)
            onnx_local_path = os.path.join(env_loader.get_env().MODEL_DIR, onnx_basename)
            
            # Check file .onnx.data tương ứng
            data_basename = onnx_basename + ".data"
            data_local_path = os.path.join(env_loader.get_env().MODEL_DIR, data_basename)
            
            if os.path.exists(onnx_local_path):
                onnx_size = os.path.getsize(onnx_local_path) / (1024 * 1024)
                
                if os.path.exists(data_local_path):
                    data_size = os.path.getsize(data_local_path) / (1024 * 1024)
                    print(f"✅ {onnx_basename}: {onnx_size:.2f} MB + {data_basename}: {data_size:.2f} MB")
                else:
                    # Không có .data file - có thể là model nhỏ
                    print(f"ℹ️  {onnx_basename}: {onnx_size:.2f} MB (no external data)")
            else:
                print(f"❌ {onnx_basename}: MISSING!")
                failed_files.append(onnx_basename)

        print("="*60)
        
        # Summary
        if failed_files:
            print(f"\n❌ Some files failed to download: {failed_files}")
            raise Exception(f"Failed to download files: {failed_files}")
        else:
            print(f"\n✅ All model files downloaded successfully!")
            print(f"   - Total files: {len(downloaded_files)}")
            print(f"   - .onnx files: {len(onnx_files)}")
            print(f"   - .onnx.data files: {len(data_files)}")
            
            # List all downloaded files
            print(f"\n📁 Files in {env_loader.get_env().MODEL_DIR}:")
            for fname in sorted(os.listdir(env_loader.get_env().MODEL_DIR)):
                fpath = os.path.join(env_loader.get_env().MODEL_DIR, fname)
                if os.path.isfile(fpath):
                    size_mb = os.path.getsize(fpath) / (1024 * 1024)
                    print(f"   - {fname}: {size_mb:.2f} MB")

    except Exception as e:
        print(f"❌ Error listing or downloading from MinIO: {e}")
        raise


def verify_onnx_models_loadable():
    """
    Verify rằng các ONNX models có thể load được
    Gọi sau khi download xong để đảm bảo models OK
    """
    try:
        model_dir = env_loader.get_env().MODEL_DIR
        onnx_files = [f for f in os.listdir(model_dir) if f.endswith('.onnx')]
        
        print("\n🔍 Verifying ONNX models can be loaded...")
        
        all_ok = True
        providers = ["CUDAExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
        
        for onnx_file in onnx_files:
            onnx_path = os.path.join(model_dir, onnx_file)
            try:
                # Try to create inference session
                session = onnxruntime.InferenceSession(
                    onnx_path,
                    providers=providers
                )
                
                # Get model info
                inputs = session.get_inputs()
                outputs = session.get_outputs()
                
                print(f"✅ {onnx_file}")
                print(f"   Inputs: {[inp.name for inp in inputs]}")
                print(f"   Outputs: {[out.name for out in outputs]}")
                
            except Exception as e:
                print(f"❌ {onnx_file}: Failed to load - {e}")
                all_ok = False
        
        if all_ok:
            print("\n✅ All ONNX models are loadable!")
        else:
            print("\n❌ Some ONNX models failed to load!")
            raise Exception("Model verification failed")
            
    except Exception as e:
        print(f"❌ Model verification error: {e}")
        raise


def translate_onnx(img, session, vocab, max_seq_length=128, sos_token=1, eos_token=2):
    cnn_session, encoder_session, decoder_session = session
    
    cnn_input = {cnn_session.get_inputs()[0].name: img}
    src = cnn_session.run(None, cnn_input)

    encoder_input = {encoder_session.get_inputs()[0].name: src[0]}
    encoder_outputs, hidden = encoder_session.run(None, encoder_input)

    translated_sentence = [[sos_token] * len(img)]
    max_length = 0

    while max_length <= max_seq_length and not all(
        np.any(np.asarray(translated_sentence).T == eos_token, axis=1)
    ):
        tgt_inp = translated_sentence
        decoder_input = {
            decoder_session.get_inputs()[0].name: tgt_inp[-1],
            decoder_session.get_inputs()[1].name: hidden,
            decoder_session.get_inputs()[2].name: encoder_outputs,
        }

        output, hidden, _ = decoder_session.run(None, decoder_input)
        output = np.expand_dims(output, axis=1)
        output = torch.Tensor(output)

        _, indices = torch.topk(output, 1)
        indices = indices[:, -1, 0].tolist()

        translated_sentence.append(indices)
        max_length += 1
        del output

    translated_sentence = np.asarray(translated_sentence).T
    return translated_sentence


@asynccontextmanager
async def lifespan(app):
    """Load models khi startup, cleanup khi shutdown"""
    print("🚀 Loading VietOCR model from MinIO...")
    
    # Download models từ MinIO
    download_models_from_minio()
    
    # Verify models có thể load được
    verify_onnx_models_loadable()

    # Load config
    config = Cfg.load_config_from_file(Seq2Seq)
    config["cnn"]["pretrained"] = False
    config["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    model, vocab = build_model(config)

    # Đường dẫn tới models
    cnn_path = os.path.join(env_loader.get_env().MODEL_DIR, "cnn.onnx")
    enc_path = os.path.join(env_loader.get_env().MODEL_DIR, "encoder.onnx")
    dec_path = os.path.join(env_loader.get_env().MODEL_DIR, "decoder.onnx")

    # Verify files exist
    for path, name in [(cnn_path, "CNN"), (enc_path, "Encoder"), (dec_path, "Decoder")]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"❌ {name} model file not found: {path}")
        print(f"✓ Found {name}: {path}")

    # Create ONNX Runtime sessions
    providers = ["CUDAExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
    print(f"Using providers: {providers}")

    try:
        cnn_session = onnxruntime.InferenceSession(cnn_path, providers=providers)
        print("✅ CNN session created")
        
        encoder_session = onnxruntime.InferenceSession(enc_path, providers=providers)
        print("✅ Encoder session created")
        
        decoder_session = onnxruntime.InferenceSession(dec_path, providers=providers)
        print("✅ Decoder session created")
    except Exception as e:
        print(f"❌ Failed to create ONNX Runtime sessions: {e}")
        raise

    model_data["config"] = config
    model_data["vocab"] = vocab
    model_data["sessions"] = (cnn_session, encoder_session, decoder_session)

    print("✅ VietOCR model loaded successfully!")
    yield
    
    print("🧹 Cleaning up...")
    model_data.clear()


def check_gpu():
    is_available = torch.cuda.is_available()
    device_count = torch.cuda.device_count() if is_available else None
    device_name = torch.cuda.get_device_name(0) if is_available else None
    return {
        "is_available": is_available,
        "device_count": device_count,
        "device_name": device_name,
    }


def crop_add_box_encode_jpeg(box, img_data, dpi=300):
    img_np = np.array(img_data)
    x1, y1, x2, y2 = map(int, box)
    cropped = img_np[y1:y2, x1:x2]
    pil_img = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))

    vertical_border = 10
    side_border = 50
    new_width = pil_img.width + 2 * side_border
    new_height = pil_img.height + 2 * vertical_border

    new_img = Image.new("RGB", (new_width, new_height), color=(255, 255, 255))
    new_img.paste(pil_img, (side_border, vertical_border))

    buffer = BytesIO()
    new_img.save(buffer, format="JPEG")
    buffer.seek(0)
    return {"img_cropped_data": new_img, "img_cropped_bytes": buffer}


def model_run(img):
    config = model_data["config"]
    vocab = model_data["vocab"]
    sessions = model_data["sessions"]

    img_processed = process_input(
        img,
        config["dataset"]["image_height"],
        config["dataset"]["image_min_width"],
        config["dataset"]["image_max_width"],
    )
    img_processed = img_processed.to(config["device"])

    result = translate_onnx(np.array(img_processed.cpu()), sessions, vocab)[0].tolist()
    text = vocab.decode(result)
    return text


def generate_uuid():
    return str(uuid.uuid4())