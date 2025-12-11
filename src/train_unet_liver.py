from monai.networks.nets import SwinUNETR
from monai.losses import DiceLoss
import torch
from preprocess_monai import prepare  # your updated prepare()
from utilities import train
import os


data_dir = r"D:\Monai\LiverData"
model_dir = r"D:\Monai\results\liver_swinunetr"


os.makedirs(model_dir, exist_ok=True)



if __name__ == "__main__":
    
    
    print("Preparing data...")
    data_in = prepare(data_dir, cache=True)
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # SwinUNETR instead of UNet
    model = SwinUNETR(
        in_channels=1,
        out_channels=2,
        patch_size=2,
        depths=(2, 2, 2, 2),
        num_heads=(3, 6, 12, 24),
        window_size=7,
        feature_size=48,
        norm_name="instance",
        use_checkpoint=True,
        spatial_dims=3,
    ).to(device)

    # loss_function uses softmax=True to match out_channels=2
    loss_function = DiceLoss(
        to_onehot_y=True,
        softmax=True,  # <- key fix vs tutorial
        squared_pred=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-5,
    )

    print("Starting training...")
    train(model, data_in, loss_function, optimizer, 300, model_dir, device=device)
