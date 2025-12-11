import os
from glob import glob

from monai.transforms import (
    Compose,
    EnsureChannelFirstD,
    LoadImaged,
    Resized,
    ToTensord,
    Spacingd,
    Orientationd,
    ScaleIntensityRanged,
    CropForegroundd,
)
from monai.data import DataLoader, Dataset, CacheDataset
from monai.utils import set_determinism

def prepare(
    in_dir,
    pixdim=(1.0, 1.0, 1.0),
    a_min=-250,
    a_max=250,
    spatial_size=(160, 160, 96),
    cache=True,
):
    """
    Preprocess data into MONAI DataLoaders.
    """

    set_determinism(seed=0)

    path_train_volumes = sorted(
        glob(os.path.join(in_dir, "TrainVolumes", "*.nii.gz"))
    )
    path_train_segmentation = sorted(
        glob(os.path.join(in_dir, "TrainSegmentation", "*.nii.gz"))
    )

    path_test_volumes = sorted(
        glob(os.path.join(in_dir, "TestVolumes", "*.nii.gz"))
    )
    path_test_segmentation = sorted(
        glob(os.path.join(in_dir, "TestSegmentation", "*.nii.gz"))
    )

    if not path_train_volumes or not path_train_segmentation:
        raise RuntimeError("No train volumes/segmentations found. Check paths & names.")

    if len(path_train_volumes) != len(path_train_segmentation):
        raise RuntimeError(
            f"Train vols/seg count mismatch: "
            f"{len(path_train_volumes)} vs {len(path_train_segmentation)}"
        )

    if len(path_test_volumes) != len(path_test_segmentation):
        raise RuntimeError(
            f"Test vols/seg count mismatch: "
            f"{len(path_test_volumes)} vs {len(path_test_segmentation)}"
        )

    train_files = [
        {"vol": image_name, "seg": label_name}
        for image_name, label_name in zip(path_train_volumes, path_train_segmentation)
    ]
    test_files = [
        {"vol": image_name, "seg": label_name}
        for image_name, label_name in zip(path_test_volumes, path_test_segmentation)
    ]

    train_transforms = Compose(
        [
            LoadImaged(keys=["vol", "seg"]),
            EnsureChannelFirstD(keys=["vol", "seg"]),
            Spacingd(keys=["vol", "seg"], pixdim=pixdim, mode=("bilinear", "nearest")),
            Orientationd(keys=["vol", "seg"], axcodes="RAS"),
            ScaleIntensityRanged(
                keys=["vol"],
                a_min=a_min,
                a_max=a_max,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
            CropForegroundd(keys=["vol", "seg"], source_key="vol"),
            Resized(keys=["vol", "seg"], spatial_size=spatial_size),
            ToTensord(keys=["vol", "seg"]),
        ]
    )

    test_transforms = Compose(
        [
            LoadImaged(keys=["vol", "seg"]),
            EnsureChannelFirstD(keys=["vol", "seg"]),
            Spacingd(keys=["vol", "seg"], pixdim=pixdim, mode=("bilinear", "nearest")),
            Orientationd(keys=["vol", "seg"], axcodes="RAS"),
            ScaleIntensityRanged(
                keys=["vol"],
                a_min=a_min,
                a_max=a_max,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            ),
            CropForegroundd(keys=["vol", "seg"], source_key="vol"),
            Resized(keys=["vol", "seg"], spatial_size=spatial_size),
            ToTensord(keys=["vol", "seg"]),
        ]
    )

    # Cache dataset: pre-load into RAM
    if cache:
        train_ds = CacheDataset(data=train_files, transform=train_transforms, cache_rate=1.0, num_workers=4)
        test_ds = CacheDataset(data=test_files, transform=test_transforms, cache_rate=1.0, num_workers=4)
    else:
        train_ds = Dataset(data=train_files, transform=train_transforms)
        test_ds = Dataset(data=test_files, transform=test_transforms)

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4)

    return train_loader, test_loader

 

if __name__ == "__main__":
    # Quick sanity check run
    data_root = r"D:\Monai\LiverData"
    train_loader, test_loader = prepare(data_root, cache=True)

    print("Train batches:", len(train_loader))
    print("Test batches:", len(test_loader))

    batch = next(iter(train_loader))
    print("vol shape:", batch["vol"].shape)
    print("seg shape:", batch["seg"].shape)