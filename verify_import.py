try:
    from google import genai
    print("SUCCESS: google.genai imported")
    print(genai.__file__)
except ImportError as e:
    print(f"FAILURE: {e}")
except Exception as e:
    print(f"ERROR: {e}")
