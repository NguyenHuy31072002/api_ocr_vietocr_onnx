import json
import os

def is_path_exist(file_path):
    if os.path.exists(file_path):
        return True
    else:
        return False

def read_json(file_path):
    content = None
    with open(file_path, "r", encoding="utf-8") as f:
        content = json.load(f)
    return content

def read_json_data(file_path):
    content = None
    with open(file_path, "r", encoding="utf-8") as f:
        content = json.load(f)
        data = content.get("data")
        return data
    return content

def save_json(file_path, file_content):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(file_content, f, ensure_ascii=False, indent=2)