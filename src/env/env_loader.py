import os

from dotenv import load_dotenv
load_dotenv()
from src.env.env_dto import EnvDto

APP_HOST = os.getenv("APP_HOST")
APP_PORT = int(os.getenv("APP_PORT"))
ENDPOINT_URL=os.getenv("ENDPOINT_URL")
ACCESS_KEY_ID=os.getenv("ACCESS_KEY_ID")
SECURE_ACCESS_KEY=os.getenv("SECURE_ACCESS_KEY")
BUCKET_NAME=os.getenv("BUCKET_NAME")
REGION=os.getenv("REGION")
SECURE=os.getenv("SECURE")
PREFIX=os.getenv("PREFIX")
MODEL_DIR=os.getenv("MODEL_DIR")
MINIO_CONFIG_PATH=os.getenv("MINIO_CONFIG_PATH")

env_dto = None

def init():
    global env_dto

    env_dto = EnvDto()
    env_dto.APP_HOST = APP_HOST
    env_dto.APP_PORT = APP_PORT
    env_dto.ENDPOINT_URL = ENDPOINT_URL
    env_dto.ACCESS_KEY_ID = ACCESS_KEY_ID
    env_dto.SECURE_ACCESS_KEY = SECURE_ACCESS_KEY
    env_dto.BUCKET_NAME = BUCKET_NAME
    env_dto.REGION = REGION
    env_dto.SECURE = SECURE
    env_dto.PREFIX = PREFIX
    env_dto.MODEL_DIR = MODEL_DIR
    env_dto.MINIO_CONFIG_PATH = MINIO_CONFIG_PATH

def get_env() -> EnvDto:
    return env_dto