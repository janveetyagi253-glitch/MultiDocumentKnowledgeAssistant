import os
import json
import urllib.request
import urllib.error
from dotenv import load_dotenv

load_dotenv(".env", override=True)

key = os.getenv("GEMINI_API_KEY", "").strip()

url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"

payload = {
    "contents": [{
        "parts": [{"text": "Reply with only: Gemini working"}]
    }]
}

req = urllib.request.Request(
    url,
    data=json.dumps(payload).encode(),
    headers={
        "Content-Type": "application/json",
        "x-goog-api-key": key
    },
    method="POST"
)

try:
    with urllib.request.urlopen(req, timeout=60) as response:
        print("STATUS:", response.status)
        print(response.read().decode())

except urllib.error.HTTPError as e:
    print("STATUS:", e.code)
    print(e.read().decode())

except Exception as e:
    print("ERROR:", str(e))
