from fastapi import FastAPI, File, UploadFile
import requests

app = FastAPI()

# Use Docker service name for internal networking
AI_BACKEND_URL = "http://ai_backend:8000/predict"

@app.post("/upload-image/")
async def upload_image(file: UploadFile = File(...)):
    files = {"file": (file.filename, await file.read(), file.content_type)}
    response = requests.post(AI_BACKEND_URL, files=files)
    
    # Save JSON response to mounted volume
    output_json_path = "/app/outputs/output.json"
    with open(output_json_path, "w") as f:
        f.write(response.text)
    
    return response.json()