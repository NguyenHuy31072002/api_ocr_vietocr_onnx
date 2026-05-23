import json
import logging

def safe_get(string_json, col):
    try:
        data_json = json.loads(string_json)
        data = data_json[col]
        return data
    except Exception as e:
        logging.error(e)
    return None