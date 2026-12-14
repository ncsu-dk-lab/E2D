import argparse
import collections
import os
import random

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as F

from utils import BNFeatureHook, load_model_weights, lr_cosine_policy, ShufflePatches, FastPreImgPathCache


class ExplorationExploitationAug:
    def __init__(self, batch_size, K):
        self.cropper = transforms.RandomResizedCrop(224, scale=(0.5, 1))
        self.flipper = transforms.RandomHorizontalFlip()
        self.K = K
        self.last_crops = [None] * batch_size
        self.selected_indices = [None] * batch_size

    def __call__(self, imgs, iteration, high_loss_crops, high_loss_values):
        cropped_imgs = []
        for img_idx in range(imgs.shape[0]):
            if iteration > self.K and high_loss_crops[img_idx]:
                loss_weights = torch.tensor(high_loss_values[img_idx], device=imgs.device)
                selection_probs = torch.nn.functional.softmax(loss_weights, dim=0)
                selected_idx = torch.multinomial(selection_probs, 1).item()
                i, j, h, w = high_loss_crops[img_idx][selected_idx]
                self.selected_indices[img_idx] = selected_idx
            else:
                self.selected_indices[img_idx] = None
                i, j, h, w = self.cropper.get_params(imgs[img_idx], self.cropper.scale, self.cropper.ratio)

            self.last_crops[img_idx] = (i, j, h, w)
            cropped_img = F.resized_crop(imgs[img_idx], i, j, h, w, self.cropper.size)
            cropped_imgs.append(self.flipper(cropped_img))

        return torch.stack(cropped_imgs)


def get_images(args, model_teacher, ipc_id):
    print("get_images call")
    save_every = 25
    batch_size = args.batch_size

    loss_r_feature_layers = []
    for module in model_teacher.modules():
        if isinstance(module, nn.BatchNorm2d):
            loss_r_feature_layers.append(BNFeatureHook(module))

    targets_all = torch.LongTensor(np.arange(10450))

    if args.initial_img_dir != "None":
        initial_img_cache = FastPreImgPathCache(args.initial_img_dir, transforms=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            ShufflePatches(2)],
        ))

    print("Image Cache is initialized with", args.initial_img_dir)
    saved_iterations = 0
    K = args.K
    loss_threshold = args.loss_threshold
    for kk in range(0, 10450, batch_size):
        targets = targets_all[kk : min(kk + batch_size, 10450)].to("cuda")
        print("Targets list: ", targets)

        data_type = torch.float
        if args.initial_img_dir != "None":
            sampled_images = [initial_img_cache.random_img_sample(_target) for _target in targets.tolist()]
            inputs = torch.stack(sampled_images, 0).cuda().to(data_type)
            inputs.requires_grad_(True)
        else:
            inputs = torch.randn((targets.shape[0], 3, 224, 224), requires_grad=True, device="cuda", dtype=data_type)

        iterations_per_layer = args.iteration
        lim_0, lim_1 = args.jitter, args.jitter

        optimizer = optim.Adam([inputs], lr=args.lr, betas=[0.5, 0.9], eps=1e-8)
        lr_scheduler = lr_cosine_policy(args.lr, 0, iterations_per_layer)

        high_loss_crops = [[] for _ in range(batch_size)]
        high_loss_values = [[] for _ in range(batch_size)]
        aug_function = ExplorationExploitationAug(batch_size, K)

        for iteration in range(iterations_per_layer):
            if iteration > K and all(len(crops) == 0 for crops in high_loss_crops):
                print(f"No more high-loss crops remaining. Early stopping at iteration {iteration}")
                saved_iterations += iterations_per_layer - iteration
                break

            lr_scheduler(optimizer, iteration, iteration)

            inputs_jit = aug_function(inputs, iteration, high_loss_crops, high_loss_values)
            selected_indices = aug_function.selected_indices

            off1 = random.randint(0, lim_0)
            off2 = random.randint(0, lim_1)
            inputs_jit = torch.roll(inputs_jit, shifts=(off1, off2), dims=(2, 3))

            optimizer.zero_grad()
            outputs = model_teacher(inputs_jit)

            criterion_ce = nn.CrossEntropyLoss(reduction='none').cuda()
            loss_ce_all = criterion_ce(outputs.float(), targets)
            loss_ce = loss_ce_all.mean()

            rescale = [args.first_bn_multiplier] + [1.0 for _ in range(len(loss_r_feature_layers) - 1)]
            loss_r_bn_feature = sum([mod.r_feature * rescale[idx] for (idx, mod) in enumerate(loss_r_feature_layers)])

            loss_aux = args.r_bn * loss_r_bn_feature

            loss = loss_ce + loss_aux

            loss_vals = loss_ce_all.detach().cpu().numpy()

            for img_idx, crop in enumerate(aug_function.last_crops[:targets.shape[0]]):
                if crop is None:
                    continue
                i, j, h, w = crop
                if loss_vals[img_idx] > loss_threshold and iteration <= K:
                    crop_tuple = (i, j, h, w)
                    if crop_tuple in high_loss_crops[img_idx]:
                        crop_idx = high_loss_crops[img_idx].index(crop_tuple)
                        high_loss_values[img_idx][crop_idx] = loss_vals[img_idx]
                    else:
                        high_loss_crops[img_idx].append(crop_tuple)
                        high_loss_values[img_idx].append(loss_vals[img_idx])

                if selected_indices[img_idx] is not None:
                    new_loss = loss_vals[img_idx]
                    sel_idx = selected_indices[img_idx]
                    if new_loss > loss_threshold:
                        high_loss_values[img_idx][sel_idx] = new_loss
                    else:
                        del high_loss_crops[img_idx][sel_idx]
                        del high_loss_values[img_idx][sel_idx]

            if iteration % save_every == 0 or iteration == iterations_per_layer - 1:
                print("------------iteration {}----------".format(iteration))
                print("loss_ce", loss_ce.item())
                print("loss_r_bn_feature", loss_r_bn_feature.item())
                print("loss_total", loss.item())

            loss.backward()
            optimizer.step()

            inputs.data = inputs.data.clamp(0, 1)

        if args.store_best_images:
            best_inputs = inputs.data.clone()
            save_images(args, best_inputs, targets, ipc_id)

        optimizer.state = collections.defaultdict(dict)
    print("Saved iteration: ", saved_iterations)
    torch.cuda.empty_cache()


def save_images(args, images, targets, ipc_id):
    for id in range(images.shape[0]):
        if targets.ndimension() == 1:
            class_id = targets[id].item()
        else:
            class_id = targets[id].argmax().item()

        os.makedirs(args.syn_data_path, exist_ok=True)

        dir_path = "{}/new{:05d}".format(args.syn_data_path, class_id)
        place_to_store = dir_path + "/class{:05d}_id{:03d}.jpg".format(class_id, ipc_id)
        os.makedirs(dir_path, exist_ok=True)
        image_np = images[id].data.cpu().numpy().transpose((1, 2, 0))
        pil_image = Image.fromarray((image_np * 255).astype(np.uint8))
        pil_image.save(place_to_store)


def main_syn(args, ipc_id):
    os.makedirs(args.syn_data_path, exist_ok=True)

    model_teacher = timm.create_model(args.arch_name, pretrained=False, num_classes=10450)
    model_teacher = load_model_weights(
        model_teacher,
        args.arch_path,
    )

    model_teacher = nn.DataParallel(model_teacher).cuda()
    model_teacher.eval()
    for p in model_teacher.parameters():
        p.requires_grad = False

    get_images(args, model_teacher, ipc_id)


def parse_args():
    parser = argparse.ArgumentParser("E2D synthesis on ImageNet-21K")
    parser.add_argument("--exp-name", type=str, default="test", help="name of the experiment, subfolder under syn_data_path")
    parser.add_argument("--syn-data-path", type=str, default="./syn-data", help="where to store synthetic data")
    parser.add_argument("--store-best-images", action="store_true", help="whether to store the synthetic images")
    parser.add_argument("--batch-size", type=int, default=100, help="number of images to optimize at the same time")
    parser.add_argument("--iteration", type=int, default=1000, help="num of iterations to optimize the synthetic data")
    parser.add_argument("--lr", type=float, default=0.1, help="learning rate for optimization")
    parser.add_argument("--jitter", default=32, type=int, help="random shift on the synthetic data")
    parser.add_argument("--r-bn", type=float, default=0.05, help="coefficient for BN feature distribution regularization")
    parser.add_argument("--first-bn-multiplier", type=float, default=10.0, help="additional multiplier on first bn layer of R_bn")
    parser.add_argument("--arch-name", type=str, default="resnet18", help="timm model name of the teacher")
    parser.add_argument("--arch-path", type=str, default="", help="path to the pretrained teacher")
    parser.add_argument("--G", default="-1", type=str, help="CUDA_VISIBLE_DEVICES")
    parser.add_argument("--ipc-start", default=0, type=int, help="first IPC slot to synthesize")
    parser.add_argument("--ipc-end", default=1, type=int, help="last IPC slot (exclusive)")
    parser.add_argument('--initial-img-dir', type=str, default="None", help="imgs used for initialization")
    parser.add_argument('--K', type=int, default=700,
                        help="the iteration threshold for selective cropping")
    parser.add_argument('--loss-threshold', type=float, default=0.7,
                        help="loss threshold for selective cropping")

    args = parser.parse_args()

    if args.G != "-1":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.G
        print("set CUDA_VISIBLE_DEVICES to ", args.G)

    args.syn_data_path = os.path.join(args.syn_data_path, args.exp_name)
    return args


if __name__ == "__main__":
    args = parse_args()
    for ipc_id in range(args.ipc_start, args.ipc_end):
        print("ipc = ", ipc_id)
        main_syn(args, ipc_id)
    print("Done.")
