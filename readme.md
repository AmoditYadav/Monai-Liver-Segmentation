# 🩺 Liver CT Segmentation using SwinUNETR  
### 3D Medical Image Segmentation – 95.6% Dice Score – MONAI + PyTorch – HuggingFace Deployment

This repository contains a full deep-learning pipeline for **3D liver segmentation on CT scans**, using **SwinUNETR**, a state-of-the-art transformer-based medical imaging architecture from MONAI.

The model is trained on the **Medical Segmentation Decathlon – Task03 Liver** dataset and deployed using a **Gradio app** on HuggingFace Spaces for interactive demo and inference.

---

# 🚀 Highlights

- **✓ 3D SwinUNETR (Transformer-based UNet)**
- **✓ 95.6% Dice Score** on held-out test dataset
- **✓ Full preprocessing pipeline (spacing, orientation, cropping)**
- **✓ Trained on RTX 3060 12GB**
- **✓ Sliding-window inference for large volumes**
- **✓ HuggingFace Space for public demo**
- **✓ Code structured for future liver + tumor multi-class segmentation**
- **✓ Professional-level training + evaluation workflow**

---

# 🎯 Project Objective

Develop a complete **end-to-end 3D medical imaging pipeline** capable of:

1. Loading large CT volumes  
2. Applying robust preprocessing  
3. Training a high-performance segmentation model  
4. Evaluating with reliable metrics  
5. Deploying a public inference app  

This project demonstrates strong understanding of **medical AI**, **3D computer vision**, and **deep learning engineering**.

---

# 🧠 Model Architecture

This project uses **SwinUNETR**, a hybrid CNN + Vision Transformer architecture designed for 3D segmentation.

Key features:

- Hierarchical window-based self-attention  
- Multi-resolution encoder  
- UNet-style skip connections  
- Transformer-based global context modeling  
- Robust performance on medical datasets  

### Model Configuration (matches training)

```python
model = SwinUNETR(
    in_channels=1,
    out_channels=2,
    patch_size=2,
    depths=(2, 2, 2, 2),
    num_heads=(3, 6, 12, 24),
    window_size=7,
    feature_size=48,
    norm_name="instance",
    spatial_dims=3,
)
```

# Repo Structure
```
Monai-Liver-Segmentation/
│
├── src/
│   ├── preprocess_monai.py        # Preprocessing (spacing, RAS, cropping)
│   ├── train_unet_liver.py        # SwinUNETR training script
│   ├── utilities.py               # Dice, metrics, training helpers
│   ├── eval_checkpoint.py         # Evaluate saved checkpoints
│   └── app_gradio.py              # Deployment app (HuggingFace Space)
│
├── results/
│   └── liver_swinunetr/
│       └── best_metric_model.pth  # Trained model weights (not included in repo)
│
├── requirements.txt
├── README.md
└── .gitignore
```

Dataset Link:
https://medicaldecathlon.com/
### Labels:
```
0 = Background
1 = Liver
(Optional future work) 2 = Tumor
```

Epochs: 170–200 (best model saved automatically)

Hardware: RTX 3060 (12GB)


