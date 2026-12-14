import os
import random
import warnings
import argparse

import torch
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.transforms import InterpolationMode

from tqdm import tqdm
from utils_fkd import ImageFolder_FKD_MIX, ComposeWithCoords, RandomResizedCropWithCoords, RandomHorizontalFlipWithRes, \
    mix_aug, ShufflePatchesWithIndex

parser = argparse.ArgumentParser(description='FKD Soft Label Generation on ImageNet-1K w/ Mix Augmentation')
parser.add_argument('--data', metavar='DIR',
                    help='path to dataset')
parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                    help='number of data loading workers (default: 4)')
parser.add_argument('-b', '--batch-size', default=4, type=int,
                    metavar='N',
                    help='mini-batch size, must match the batch size of student training')
parser.add_argument('--world-size', default=-1, type=int,
                    help='number of nodes for distributed training')
parser.add_argument('--rank', default=-1, type=int,
                    help='node rank for distributed training')
parser.add_argument('--dist-url', default='tcp://224.66.41.62:23456', type=str,
                    help='url used to set up distributed training')
parser.add_argument('--dist-backend', default='nccl', type=str,
                    help='distributed backend')
parser.add_argument('--seed', default=None, type=int,
                    help='seed for initializing training. ')
parser.add_argument('--gpu', default=None, type=int,
                    help='GPU id to use.')
parser.add_argument('--multiprocessing-distributed', action='store_true',
                    help='Use multi-processing distributed training to launch '
                         'N processes per node, which has N GPUs.')
parser.add_argument('--epochs', default=300, type=int)
parser.add_argument('--input-size', default=224, type=int, metavar='S',
                    help='argument in RandomResizedCrop')
parser.add_argument("--min-scale-crops", type=float, default=0.08,
                    help="argument in RandomResizedCrop")
parser.add_argument("--max-scale-crops", type=float, default=1.,
                    help="argument in RandomResizedCrop")
parser.add_argument('--fkd-path', default='./FKD_soft_label',
                    type=str, help='path to save soft labels')
parser.add_argument('--use-fp16', dest='use_fp16', action='store_true',
                    help='save soft labels as `fp16`')
parser.add_argument('--mode', default='fkd_save', type=str, metavar='N', )
parser.add_argument('--fkd-seed', default=42, type=int, metavar='N')
parser.add_argument('--candidate-number', default=4, type=int,
                    help='number of teachers taken from the default teacher list')
parser.add_argument('--mix-type', default=None, type=str, choices=['mixup', 'cutmix', None],
                    help='mixup or cutmix or None')
parser.add_argument('--mixup', type=float, default=0.8,
                    help='mixup alpha, mixup enabled if > 0. (default: 0.8)')
parser.add_argument('--cutmix', type=float, default=1.0,
                    help='cutmix alpha, cutmix enabled if > 0. (default: 1.0)')
parser.add_argument('--new-multi-teacher', action='store_true',
                    help='use the ResNet-18, MobileNet-V2, ShuffleNet-V2 and DenseNet-121 ensemble '
                         '(overrides --candidate-number)')


def main():
    args = parser.parse_args()

    if not os.path.exists(args.fkd_path):
        os.makedirs(args.fkd_path, exist_ok=True)

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    if args.dist_url == "env://" and args.world_size == -1:
        args.world_size = int(os.environ["WORLD_SIZE"])

    args.distributed = args.world_size > 1 or args.multiprocessing_distributed

    ngpus_per_node = torch.cuda.device_count()
    if args.multiprocessing_distributed:
        args.world_size = ngpus_per_node * args.world_size
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        main_worker(args.gpu, ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, args):
    args.gpu = gpu

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url,
                                world_size=args.world_size, rank=args.rank)
    aux_teacher = ["resnet18", "mobilenet_v2", "shufflenet_v2_x0_5", "alexnet",
                   "efficientnet_b0", "wide_resnet50_2", "densenet121", "convnext_tiny"][:args.candidate_number]
    if args.new_multi_teacher:
        aux_teacher = ["resnet18", "mobilenet_v2", "shufflenet_v2_x0_5", "densenet121"]
    print("=> using pytorch pre-trained model '{}'".format(aux_teacher))
    model_teacher = []
    for name in aux_teacher:
        model_teacher.append(models.__dict__[name](pretrained=True))
    model = model_teacher

    if not torch.cuda.is_available():
        print('using CPU, this will be slow')
    elif args.distributed:
        if args.gpu is not None:
            torch.cuda.set_device(args.gpu)
            for _model in model:
                _model.cuda(args.gpu)
                _model = torch.nn.parallel.DistributedDataParallel(_model, device_ids=[args.gpu])
            args.batch_size = int(args.batch_size / ngpus_per_node)
            args.workers = int((args.workers + ngpus_per_node - 1) / ngpus_per_node)
        else:
            for _model in model:
                _model.cuda()
                _model = torch.nn.parallel.DistributedDataParallel(_model)
    elif args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        for _model in model:
            _model = _model.cuda(args.gpu)
    else:
        for _model in model:
            _model = _model.cuda(gpu)

    for _model in model:
        for name, param in _model.named_parameters():
            param.requires_grad = False

    cudnn.benchmark = True

    print("process data from {}".format(args.data))
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    train_dataset = ImageFolder_FKD_MIX(
        fkd_path=args.fkd_path,
        mode=args.mode,
        root=args.data,
        seed=args.fkd_seed,
        transform=ComposeWithCoords(ap_shuffle=False, transforms=[
            transforms.ToTensor(),
            ShufflePatchesWithIndex(factor=int(1 / args.min_scale_crops)),
            RandomResizedCropWithCoords(size=args.input_size,
                                        scale=(args.min_scale_crops,
                                               args.max_scale_crops),
                                        interpolation=InterpolationMode.BILINEAR),
            RandomHorizontalFlipWithRes(),
            normalize,
        ]))

    generator = torch.Generator()
    generator.manual_seed(args.fkd_seed)
    sampler = torch.utils.data.RandomSampler(train_dataset, generator=generator)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        num_workers=args.workers, pin_memory=True)

    for epoch in tqdm(range(0, args.epochs)):
        dir_path = os.path.join(args.fkd_path, 'epoch_{}'.format(epoch))
        if not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)
        save(train_loader, model, dir_path, args)


@torch.no_grad()
def save(train_loader, model, dir_path, args):
    for _model in model:
        _model.eval()
    total_acc = 0.
    for batch_idx, (images, target, flip_status, coords_status, indices_status, index) in enumerate(train_loader):
        images = images.cuda()
        split_point = int(images.shape[0] // 2)
        images, mix_index, mix_lam, mix_bbox = mix_aug(images, args)
        total_output = []
        for _model in model:
            cat_output = []
            output = _model(images[:split_point])
            cat_output.append(output)
            output = _model(images[split_point:])
            cat_output.append(output)
            output = torch.cat(cat_output, 0)
            total_output.append(output)

        output = torch.stack(total_output, 0)
        output = output.mean(0)
        acc = (output.argmax(1) == target.to(output.device)).float().sum() / output.shape[0]
        total_acc += acc
        if args.use_fp16:
            output = output.half()
        batch_config = [coords_status, flip_status, mix_index, mix_lam, mix_bbox, output.cpu(), index, indices_status]
        batch_config_path = os.path.join(dir_path, 'batch_{}.tar'.format(batch_idx))
        torch.save(batch_config, batch_config_path)
    print("Top 1-Acc.:", round(total_acc.item() / len(train_loader) * 100, 3))


if __name__ == '__main__':
    main()
