import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm


class IndexedImageFolder(ImageFolder):
    def __getitem__(self, index):
        img, label = super().__getitem__(index)
        return img, label, index


class FeatureExtractor(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.features = nn.Sequential(*list(backbone.children())[:-1])

    def forward(self, x):
        return torch.flatten(self.features(x), 1)


@torch.no_grad()
def extract(loader, feature_model, classifier):
    all_features, all_logits, all_indices = [], [], []
    for images, _, indices in loader:
        images = images.cuda(non_blocking=True)
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            feats = feature_model(images)
            logits = classifier(feats)
        all_features.append(F.normalize(feats, dim=1).float().cpu())
        all_logits.append(logits.float().cpu())
        all_indices.append(indices)
    return torch.cat(all_features), torch.cat(all_logits), torch.cat(all_indices)


def load_or_extract(args, dataset, class_entries, class_id, feature_model, classifier):
    path = os.path.join(args.cache_dir, f'{args.arch_name}_class{class_id:04d}.pt')
    if os.path.exists(path):
        cached = torch.load(path, map_location='cpu')
        if cached['indices'].numel() == len(class_entries):
            return cached['features'], cached['logits'], cached['indices']

    loader = DataLoader(Subset(dataset, class_entries), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=False)
    features, logits, indices = extract(loader, feature_model, classifier)
    tmp_path = f'{path}.tmp.{os.getpid()}'
    torch.save({'features': features, 'logits': logits, 'indices': indices}, tmp_path)
    os.replace(tmp_path, path)
    return features, logits, indices


def spectral_selection(features, confidence, ipc, beta):
    remaining = list(range(features.shape[0]))
    first = int(torch.argmax(confidence).item())
    selected = [first]
    remaining.remove(first)

    basis = features[first:first + 1].T
    col_norm = basis.norm(p=2)
    if col_norm > 1e-12:
        basis = basis / col_norm

    for _ in range(ipc - 1):
        candidates = features[remaining]
        residual = candidates - (candidates @ basis) @ basis.T
        score = torch.norm(residual, dim=1)
        if beta != 0:
            conf = confidence[torch.tensor(remaining, dtype=torch.long)].clamp_min(0.0)
            score = (conf ** float(beta)) * score

        chosen = remaining[int(torch.argmax(score).item())]
        selected.append(chosen)
        remaining.remove(chosen)

        new_vec = features[chosen]
        orth = new_vec - basis @ (basis.T @ new_vec)
        orth_norm = orth.norm()
        if orth_norm > 1e-6:
            basis = torch.cat([basis, (orth / orth_norm).unsqueeze(1)], dim=1)

    return selected


def denormalize(image_tensor):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    for c in range(3):
        image_tensor[:, c] = torch.clamp(image_tensor[:, c] * std[c] + mean[c], 0, 1)
    return image_tensor


def save_image(args, image, class_id, ipc_id):
    image = denormalize(image.unsqueeze(0))[0]
    dir_path = f'{args.syn_data_path}/new{class_id:03d}'
    os.makedirs(dir_path, exist_ok=True)
    image_np = image.cpu().numpy().transpose((1, 2, 0))
    Image.fromarray((image_np * 255).astype(np.uint8)).save(f'{dir_path}/class{class_id:03d}_id{ipc_id:03d}.jpg')


def main():
    parser = argparse.ArgumentParser('E2D spectral initialization on ImageNet-1K')
    parser.add_argument('--train-data-path', type=str, required=True, help='ImageNet-1K training set')
    parser.add_argument('--syn-data-path', type=str, default='./syn_data/init', help='output folder of the selected images')
    parser.add_argument('--ipc-number', type=int, default=50, help='images per class')
    parser.add_argument('--conf-beta', type=float, default=2.0, help='confidence exponent beta (0 disables confidence weighting)')
    parser.add_argument('--teacher-temp', type=float, default=20, help='softmax temperature of the teacher confidence')
    parser.add_argument('--arch-name', type=str, default='resnet18', help='torchvision ResNet teacher')
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--gpu-id', type=str, default='0')
    parser.add_argument('--cache-dir', type=str, default=None,
                        help='teacher features and logits per class (default: spectral_cache next to --syn-data-path)')
    args = parser.parse_args()
    print(args)

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    if args.cache_dir is None:
        args.cache_dir = os.path.join(os.path.dirname(os.path.abspath(args.syn_data_path)), 'spectral_cache')
    os.makedirs(args.syn_data_path, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = IndexedImageFolder(root=args.train_data_path, transform=transform)

    backbone = models.__dict__[args.arch_name](pretrained=True).cuda().eval()
    if not hasattr(backbone, 'fc'):
        raise NotImplementedError('only ResNet-style teachers (with .fc) are supported')
    feature_model = FeatureExtractor(backbone).cuda().eval()
    for p in feature_model.parameters():
        p.requires_grad = False
    classifier = backbone.fc.cuda().eval()

    class_to_indices = {}
    for dataset_idx, label in enumerate(dataset.targets):
        class_to_indices.setdefault(label, []).append(dataset_idx)

    selected = []
    for class_id in tqdm(range(len(dataset.classes)), desc='Selecting'):
        class_entries = class_to_indices.get(class_id, [])
        if len(class_entries) == 0:
            continue
        features, logits, indices = load_or_extract(args, dataset, class_entries, class_id, feature_model, classifier)
        confidence = torch.softmax(logits / args.teacher_temp, dim=1)[:, class_id]
        chosen = spectral_selection(features, confidence, min(args.ipc_number, len(class_entries)), args.conf_beta)
        selected += [(int(indices[i].item()), class_id, ipc_id) for ipc_id, i in enumerate(chosen)]

    print(f'Selected {len(selected)} images')
    for dataset_idx, class_id, ipc_id in tqdm(selected, desc='Saving'):
        save_image(args, dataset[dataset_idx][0], class_id, ipc_id)
    print(f'Saved to {args.syn_data_path}')


if __name__ == '__main__':
    main()
