AI Image Colorizer
This project uses Deep Learning and Convolutional Neural Network(CNNs) to automatically colorize grayscale images. The model learn color patterns from training dataset and predict realistic colors for black and white images.

The application demonstrates the use of Computer Vision and Machine Learning Techniques for image restoration and enhancement.

Features 
1- Convert grayscale image into color images
2- Deep Learning-based color prediction
3- Image processing and normalization
4- Model training using Torch TorchVision
5- Support for custom image testing 
6- Save colorized images to disk

Technologies used 
. Python
.Pytorch, Torch, Torchvision
.NumPy
.OpenCV
.Pillow
.React JS (UI)
.Fastapi


Image Colorizer
dataset
   train
   validation
models
colorizer_models.h5

train
utils
model
main
App.js


Installation
UI - npm start
Backend: source venv/Scripts/activate
train data: python train.py
  run api: python -m uvicorn main:app --reload


The model will learn color mapping from training dataset and save the trained model to the model 
directory 

1-Loan the trained model
2-Process grayscale image
3-Generate color prediction
4-Save colorized result


WorkFlow
Grayscale Image
-> 
Preprocessing
->
CNN Model
->
Color Prediction
->
Colorized Output

Result
The model was trained for 30 epochs using 5000 images first then 10000 images.

Result show that the model successfully reconstruct color for images complexity and training
data diversity.

Future improvement
.Increase training dataset size
.Train for additional epoch
.Experiment with U-Net architecture
.Improve color consistency
.Deploy as a web application
.Add real-time colorization

Educational Purposes
This project was developed as part of a Machine Learning / Artificial Intelligence learning process to explore:
 
Convolutional Neural Network
Computer Vision
Image Processing 
Deep Learning Model Training
PyTorch Development

Author 
Vladimir Rubi
Bachelor of Science in Artificial Intelligence

