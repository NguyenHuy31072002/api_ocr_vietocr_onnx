from datetime import datetime

def get_now():
    now_date = datetime.utcnow().timestamp()
    return now_date