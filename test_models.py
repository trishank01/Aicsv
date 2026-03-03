import os, json
from dotenv import load_dotenv
from google import genai

load_dotenv()
client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))
models = [m.name for m in client.models.list() if 'flash' in m.name]
with open('models.json', 'w') as f:
    json.dump(models, f)
