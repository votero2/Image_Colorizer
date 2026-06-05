import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from model import ColorizerUNet
import numpy as np
import cv2
import ssl
import torch.nn.functional as F
ssl._create_default_https_context = ssl._create_unverified_context

#Download CIFAR-10 automatically (163MB, 60,000 small color images)
transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

dataset = datasets.CIFAR10(
    root='./data',
    train=True,   #download automatically
    download=True,
    transform=transform
)

#use only 2000 images for quick training
subset = torch.utils.data.Subset(dataset, range(10000))
dataloader = DataLoader(subset, batch_size=16,shuffle=True)

#Initialize model and optimizer
model = ColorizerUNet()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.SmoothL1Loss()

#Training loop
num_epochs = 30

for epoch in range(num_epochs):
    total_loss = 0
    
    for batch_idx, (images, _) in enumerate(dataloader):
        #Convert images to numpy for Lab conversion
        images_np = images.permute(0,2,3,1).numpy()
        
        L_batch = []
        ab_batch = []
        
        for img in images_np:
            #Convert to Lab
            lab = cv2.cvtColor(img,cv2.COLOR_RGB2LAB)
            L = lab[:, :, 0]/100.0
            ab = lab[:,:,1:] / 128.0
            L_batch.append(L)
            ab_batch.append(ab)
            
        #Convert to tensors
        L_tensor = torch.tensor(np.array(L_batch)).unsqueeze(1).float()
        ab_tensor = torch.tensor(np.array(ab_batch)).permute(0,3,1,2).float()
        ab_tensor = torch.nn.functional.interpolate(ab_tensor,size=(128,128))
        
        
        #Forward pass
        optimizer.zero_grad()
        output = model(L_tensor)
        
        
        output = torch.nn.functional.interpolate(
            output,
            size=ab_tensor.shape[2:],
            mode="bilinear",
            align_corners=False
        )
        loss = criterion(output, ab_tensor)
        
        #Backward pass
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    print(f"Epoch {epoch + 1}/{num_epochs} Loss: {total_loss/len(dataloader):.4f}")
    
#Save model weights
torch.save(model.state_dict(), 'colorizer_smooth1_30ep_1000.pth')
print("Model saved to colorizer_smooth1_30ep_1000.pth!")