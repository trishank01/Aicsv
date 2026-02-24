from google import genai
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
print(f"Using API Key: {api_key[:10]}...")

try:
    client = genai.Client(api_key=api_key)
    print("Listing models...")
    # The new SDK might have a different way to list models, checking the most common pattern or just trying to generate with a known stable model if list fails.
    # For v1.0, it's client.models.list()
    with open("models.txt", "w") as f:
        for m in client.models.list():
            f.write(f"{m.name}\n")
    print("Models written to models.txt")
except Exception as e:
    print(f"Error: {e}")
