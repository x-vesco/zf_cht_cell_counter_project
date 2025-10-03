## using micro-sam_env for this package -- clip, torch, must be installed
## for setup pin to Setuptools<81 -- need to understand better
import torch
import torch.nn.functional as F
import clip
from PIL import Image
import os


### list of datasets to compare 
## cellpose-sam
###    - cyto2: https://www.cellpose.org/dataset?utm_source=chatgpt.com
###    - cyto2:

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)




with torch.no_grad():
    cos = torch.nn.CosineSimilarity(dim=0)
    
    image1_preprocess = preprocess(Image.open(im1_p)).unsqueeze(0).to(device)
    image1_features = model.encode_image( image1_preprocess)
    
    image2_preprocess = preprocess(Image.open(im2_p)).unsqueeze(0).to(device)
    image2_features = model.encode_image( image2_preprocess)
    
    similarity = cos(image1_features[0],image2_features[0]).item()
    print("Image similarity", similarity)



sim = F.cosine_similarity(f1, f2).item()   # in [-1, 1]

