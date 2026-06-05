import numpy as np
import cv2
from PIL import Image
import torch
import torchvision.transforms as transforms
from io import BytesIO

def preprocess_image(image_bytes,size=256):
    #Open image and convert to RGB
    image = Image.open(BytesIO(image_bytes)).convert('RGB')
    image = image.resize((size, size))
    
    #convert to numpy array
    image_np = np.array(image).astype(np.float32)/ 255.0
    
    #Convert RGB to Lab
    lab = cv2.cvtColor(image_np, cv2.COLOR_RGB2LAB)
    
    #Extract L channel only (grayscale input)
    L = lab[:,:, 0]/100.0
    
    #Convert to tensor for model
    L_tensor = torch.tensor(L).unsqueeze(0).unsqueeze(0)
     
    return L_tensor, lab

def postprocess_output(L_tensor, ab_output, original_size):
    #Get L channel back
    L = L_tensor.squeeze().numpy() * 100.0
    
    #Get predicted a and b channels
    ab = ab_output.squeeze().detach().numpy()
    ab = ab.transpose(1,2,0) * 128.0
    ab[:,:,0] *= 0.50 #reduce image magenta
    ab[:,:,1] *= 1.00
    ab *= 1.20
    
    #Resize ab to match L size
    ab_resized = cv2.resize(ab,(L.shape[1], L.shape[0]))
    
    #Merge L + ab into full Lab image
    lab = np.zeros((L.shape[0],L.shape[1],3),dtype=np.float32)
    lab[:,:,0] = L
    lab[:,:,1:] = ab_resized
    
    #Convert Lab back to RGB
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    rgb = np.clip(rgb, 0,1)
    rgb = (rgb * 255).astype(np.uint8)
    
    #Resize back to original size
    result = Image.fromarray(rgb).resize(original_size)
    return result