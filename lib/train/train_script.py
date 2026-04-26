import os
from lib.utils.box_ops import giou_loss
from torch.nn.functional import l1_loss
from lib.train.trainers import LTRTrainer
from torch.nn.parallel import DistributedDataParallel as DDP
from .base_functions import *
from lib.models.mitracker import build_mitracker, build_mitracker_stage1
from lib.train.actors import MITrackerSotActor, MITrackerMotActor
import importlib
from ..utils.focal_loss import FocalLoss


def run(settings):
    settings.description = 'Training script for MITracker'

    # update the default configs with config file
    if not os.path.exists(settings.cfg_file): 
        raise ValueError("%s doesn't exist." % settings.cfg_file)
    config_module = importlib.import_module("lib.config.%s.config" % settings.script_name) 
    cfg = config_module.cfg
    config_module.update_config_from_file(settings.cfg_file) # update the cfg with the yaml file
    if settings.local_rank in [-1, 0]:
        print("New configuration is shown below.")
        for key in cfg.keys():
            print("%s configuration:" % key, cfg[key])
            print('\n')

    # update settings based on cfg
    update_settings(settings, cfg)

    # Record the training log
    log_dir = os.path.join(settings.save_dir, 'logs')
    if settings.local_rank in [-1, 0]:
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
    settings.log_file = os.path.join(log_dir, "%s-%s.log" % (settings.script_name, settings.config_name))

    # Build dataloaders
    loader_train, loader_val = build_dataloaders(cfg, settings)

    if "RepVGG" in cfg.MODEL.BACKBONE.TYPE or "swin" in cfg.MODEL.BACKBONE.TYPE or "LightTrack" in cfg.MODEL.BACKBONE.TYPE:
        cfg.ckpt_dir = settings.save_dir

    # Create network
    if "mitracker_stage1" in settings.script_name:
        net = build_mitracker_stage1(cfg)
    elif "mitracker" == settings.script_name:
        net = build_mitracker(cfg)
    else:
        raise ValueError("illegal script name")

    # wrap networks to distributed one
    net.cuda()
    if settings.local_rank != -1:
        # net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)  # add syncBN converter
        net = DDP(net, device_ids=[settings.local_rank], find_unused_parameters=True)
        settings.device = torch.device("cuda:%d" % settings.local_rank)
    else:
        settings.device = torch.device("cuda:0")
        
    # 深度监督设置：是否启用深度监督训练，默认关闭
    settings.deep_sup = getattr(cfg.TRAIN, "DEEP_SUPERVISION", False)
    # 知识蒸馏设置：是否启用知识蒸馏训练，默认关闭
    settings.distill = getattr(cfg.TRAIN, "DISTILL", False)
    # 知识蒸馏损失类型：指定蒸馏使用的损失函数类型，默认为KL散度(KL)，也支持L1等
    settings.distill_loss_type = getattr(cfg.TRAIN, "DISTILL_LOSS_TYPE", "KL")
    # 每个epoch保存模型：是否在每个训练epoch结束后保存模型权重，默认关闭
    settings.save_every_epoch = getattr(cfg.TRAIN, "SAVE_EVERY_EPOCH", False)
    # 开始保存模型的epoch：指定从第几个epoch开始保存模型权重，默认从第0个epoch开始
    settings.save_start_epoch = getattr(cfg.TRAIN, "SAVE_START_EPOCH", 0)
    # 梯度累计步数
    settings.grad_accum_steps = getattr(cfg.TRAIN, "GRAD_ACCUM_STEPS", 1)
    # 梯度检查点
    settings.gradient_checkpointing = getattr(cfg.TRAIN, "GRADIENT_CHECKPOINTING", False)
    
    # Loss functions and Actors
    if settings.script_name == "mitracker_stage1":
        focal_loss = FocalLoss()
        objective = {'giou': giou_loss, 'l1': l1_loss, 'focal': focal_loss}
        loss_weight = {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1.0}
        actor = MITrackerSotActor(net=net, objective=objective, loss_weight=loss_weight, settings=settings, cfg=cfg)
    elif settings.script_name == "mitracker":
        focal_loss = FocalLoss()
        objective = {'giou': giou_loss, 'l1': l1_loss, 'bev_heatmap': focal_loss, 'score_map': focal_loss}
        loss_weight = {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'bev_heatmap': cfg.TRAIN.BEV_WEIGHT, 'score_map': 1.0}
        actor = MITrackerMotActor(net=net, objective=objective, loss_weight=loss_weight, settings=settings, cfg=cfg)
    else:
        raise ValueError("illegal script name")

    # Optimizer, parameters, and learning rates
    # 优化器、参数和学习率设置
    # 创建优化器和学习率调度器
    optimizer, lr_scheduler = get_optimizer_scheduler(net, cfg, settings)
    # 获取是否使用混合精度训练的配置（默认关闭）
    use_amp = getattr(cfg.TRAIN, "AMP", False)
    # 创建LTR训练器实例
    # 参数：演员对象、数据加载器列表、优化器、设置、学习率调度器、是否使用混合精度
    trainer = LTRTrainer(actor, [loader_train, loader_val], optimizer, settings, lr_scheduler, use_amp=use_amp)

    # train process
    # 训练过程
    # 开始训练，参数：最大训练轮数、是否加载最新权重、是否启用故障安全机制
    trainer.train(cfg.TRAIN.EPOCH, load_latest=True, fail_safe=True)
