FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3.10 python3.10-venv python3.10-dev python3.10-distutils \
    python3-pip build-essential ffmpeg git libgl1 libglib2.0-0

RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    python -m pip install --upgrade pip



WORKDIR /workspace
COPY requirements.txt .
RUN pip install -r requirements.txt
RUN apt-get update && apt-get install -y poppler-utils && rm -rf /var/lib/apt/lists/*
RUN pip install onnxruntime-gpu

COPY sample_data ./sample_data
COPY .env ./.env
COPY src ./src
COPY vietocr_onnx ./vietocr_onnx
COPY main.py ./main.py

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
