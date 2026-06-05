from fastapi import FastAPI, File, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import torch
from model import ColorizerUNet
from utils import preprocess_image, postprocess_output
from io import BytesIO

app = FastAPI()

#Allow React (port 3000) to communicate with FastAPI (port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins= ["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

#Load model
model = ColorizerUNet()
model.load_state_dict(torch.load('colorizer_smooth1_30ep_1000.pth', map_location='cpu'))
model.eval()

@app.post("/colorize")
async def colorize(file: UploadFile = File(...)):
    #Read uploaded image bytes
    image_bytes = await file.read()
    
    #Preprocess image
    L_tensor, original_lab = preprocess_image(image_bytes)
    original_size = (256, 256)
    
    #Run model
    with torch.no_grad():
        ab_output = model(L_tensor)
        print("Output Min:",ab_output.min().item())
        print("Output Max:",ab_output.max().item())
    # Postprocess output
    result_image = postprocess_output(L_tensor, ab_output,original_size)
    
    #Convert result to bytes and send back
    img_byte_arr = BytesIO()
    result_image.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)
    
    return StreamingResponse(img_byte_arr, media_type = "image/png")
