import torch
import torch.nn as nn
import torchvision.models as models

class ColorizerUNet(nn.Module):
    def __init__(self):
        super(ColorizerUNet, self).__init__()
        # encoder - pretrained ResNet18
        resnet = models.resnet18(pretrained=True)
        
        #modify first layer to accept 1 channel (grayscale) instead of (RGB)
        resnet.conv1 = nn.Conv2d(1, 64,kernel_size=7, stride=2, padding=3, bias=False)
        
        #extract encoder layers for skip connections
        self.encoder1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder2 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.encoder3 = resnet.layer2
        self.encoder4 = resnet.layer3
        self.encoder5 = resnet.layer4
        
        #decoders - upsampling layers
        self.decoder4 = self._decoder_block(512, 256)
        self.decoder3 = self._decoder_block(512, 128)
        self.decoder2 = self._decoder_block(256, 64)
        self.decoder1 = self._decoder_block(128, 64)
        
        #final output layer - predicts a and b channels
        self.final = nn.Sequential(
            nn.Conv2d(64, 2, kernel_size=1),
            nn.Tanh()
        )
        
    def _decoder_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3,padding=1),
            nn.ReLU(inplace=True)
        )
        
    
    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        e5 = self.encoder5(e4)
        
        d4 = self.decoder4(e5)
        d3 = self.decoder3(torch.cat([d4, e4], dim=1))
        d2 = self.decoder2(torch.cat([d3, e3], dim=1))
        d1 = self.decoder1(torch.cat([d2,e2], dim=1))
        
        return self.final(d1)