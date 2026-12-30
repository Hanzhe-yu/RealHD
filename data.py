from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets.folder import IMG_EXTENSIONS

from features import extract, perturb

CLASSES = ("0_real", "1_fake")
EXTENSIONS = IMG_EXTENSIONS + (".gif",)


def find_images(root):
    samples = []
    for label, name in enumerate(CLASSES):
        folder = Path(root) / name
        paths = sorted(
            path
            for path in folder.rglob("*")
            if path.suffix.lower() in EXTENSIONS and path.is_file()
        )
        if not paths:
            raise FileNotFoundError(f"No images found in {folder}")
        samples.extend((path, label) for path in paths)
    return samples


def read_image(path, features, condition=("clean", None), seed=0):
    with Image.open(path) as source:
        image = source.convert("RGB")
        jpeg_source = source.format == "JPEG"
    image = perturb(image, *condition, seed)
    return extract(image, features, jpeg_source)


class DetectionDataset(Dataset):
    def __init__(self, samples, features, training, condition, seed):
        self.samples = samples
        self.features = features
        self.condition = condition
        self.seed = seed
        steps = [transforms.Resize((224, 224))]
        if training:
            steps.extend([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()])
        else:
            steps.append(transforms.CenterCrop(224))
        self.transform = transforms.Compose(
            [
                *steps,
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = read_image(path, self.features, self.condition, self.seed + index)
        return self.transform(image), label


def make_loader(samples, args, training=False, condition=("clean", None)):
    dataset = DetectionDataset(samples, args.features, training, condition, args.seed)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=training,
        num_workers=args.workers,
        pin_memory=args.device.type == "cuda",
        persistent_workers=args.workers > 0 and training,
    )
