from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import io, torch
import torchvision.transforms as transforms
import uvicorn

app = FastAPI(title="SkinScan API")

MODEL_PATH = "model_ts.pt"
device = torch.device("cpu")
model = torch.jit.load(MODEL_PATH, map_location=device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

labels = ["acne","eczema","rosacea","normal"]

@app.get("/")
def root():
    return {"status":"running"}

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Image file required")
    content = await file.read()
    img = Image.open(io.BytesIO(content)).convert("RGB")
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        probs = torch.nn.functional.softmax(out, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)
    return JSONResponse({
        "status":"success",
        "prediction": labels[int(idx)],
        "confidence": float(conf.item()),
        "all_probs": {labels[i]: float(probs[i]) for i in range(len(labels))}
    })

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000)
