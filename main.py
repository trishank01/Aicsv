import os
import io
import json
import logging
import pandas as pd
from google import genai
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from typing import List, Dict, Any

# Load environment variables
load_dotenv()

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure Gemini Client
api_key = os.getenv("GEMINI_API_KEY")
client = None
if not api_key:
    logger.warning("GEMINI_API_KEY not found in environment variables. AI features will not work.")
else:
    try:
        client = genai.Client(api_key=api_key)
    except Exception as e:
        logger.error(f"Failed to initialize Gemini client: {e}")

app = FastAPI(title="AI Data Consultant API")

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://aicsv-frontend.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "AI Data Consultant API is running"}

def parse_csv(file_content: bytes) -> Dict[str, Any]:
    try:
        df = pd.read_csv(io.BytesIO(file_content))
        
        # Basic helper to convert numpy types to python types for JSON serialization
        def serialize(obj):
            if isinstance(obj, (int, float, str, bool, type(None))):
                return obj
            return str(obj)

        summary = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": df.columns.tolist(),
            "missing_values": df.isnull().sum().to_dict(),
            "numeric_summary": df.describe().to_dict(),
            # Get output for first 50 rows to give context
            "head": df.head(50).to_dict(orient='records') 
        }
        
        # Identify categorical columns and get value counts (limit to top 10)
        categorical_summary = {}
        for col in df.select_dtypes(include=['object', 'category']).columns:
            categorical_summary[col] = df[col].value_counts().head(10).to_dict()
        
        summary['categorical_summary'] = categorical_summary
        
        return summary
    except Exception as e:
        logger.error(f"Error parsing CSV: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {str(e)}")

def generate_gemini_analysis(summary: Dict[str, Any]) -> Dict[str, Any]:
    if not client:
         raise HTTPException(status_code=500, detail="Gemini Client not initialized (check API Key).")

    prompt = f"""
    You are a Senior Strategic Consultant (McKinsey/BCG style). 
    Your goal is to provide a sharp, human-written analysis of the following dataset.
    
    DATASET SUMMARY:
    {json.dumps(summary, indent=2, default=str)}
    
    WRITING STYLE RULES (CRITICAL):
    1.  STRICTLY AVOID AI-style fluff: NO "In summary", "It's important to note", "Comprehensive analysis", or "Certainly!".
    2.  Use active voice and direct, authoritative language (e.g., "The data highlights a leak in..." instead of "It can be observed that...").
    3.  Variable sentence structure. Write like a busy, high-level executive who values brevity and raw insight over generic explanations.
    4.  Use authentic business terminology (e.g., "Operational friction", "Growth levers", "Drop-off points") only where it adds specific meaning.
    
    JSON SCHEMA REQUIREMENTS:
    1.  Return ONLY valid JSON. No Markdown block markers. No preamble.
    2.  The JSON must strictly follow this schema:
    {{
      "title": "A sharp, non-generic title",
      "executive_summary": "A 2-3 sentence 'bottom line' that cuts straight to the core business impact. No fluff.",
      "key_insights": [
        {{"title": "Direct insight", "description": "Specific finding based on data values.", "severity": "High/Medium/Low"}}
      ],
      "strategic_recommendations": [
        {{"title": "Actionable move", "description": "What should be done tomorrow? Be specific.", "impact": "High/Medium/Low", "difficulty": "Easy/Medium/Hard"}}
      ],
       "feature_improvements": [
        {{"feature": "Name", "proposal": "Specific fix", "expected_benefit": "Measured outcome"}}
      ],
      "data_quality_assessment": {{
        "overall_score": 0-100,
        "findings": ["Direct quality findings"],
        "remediation_steps": "Actionable cleanup steps"
      }},
      "visualizations": [
        {{
            "title": "String", 
            "type": "bar" OR "pie", 
            "data": [{{"label": "String", "value": Number}}] 
        }}
      ]
    }}
    3. Provide EXACTLY 2 distinct visualizations.
    4. Provide 3-4 insights and 3 recommendations.
    """

    try:
        logger.info("--- CALLING GEMINI API ---")
        print("🚀 Sending data to Gemini API for analysis...")
        
        response = client.models.generate_content(
            model='gemini-flash-latest',
            contents=prompt
        )
        
        text_response = response.text.replace("```json", "").replace("```", "").strip()
        return json.loads(text_response)
    except Exception as e:
        logger.error(f"Gemini Error: {str(e)}")
        # Simple Retry Logic (Once)
        try:
            logger.info("Retrying Gemini request...")
            response = client.models.generate_content(
                model='gemini-flash-latest',
                contents=prompt
            )
            text_response = response.text.replace("```json", "").replace("```", "").strip()
            return json.loads(text_response)
        except Exception as retry_e:
             raise HTTPException(status_code=500, detail=f"Failed to generate analysis: {str(retry_e)}")

@app.post("/analyze")
async def analyze_csv(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed.")
    
    content = await file.read()
    
    # 1. Parse CSV
    data_summary = parse_csv(content)
    
    # 2. Call Gemini
    analysis_result = generate_gemini_analysis(data_summary)
    
    return analysis_result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
