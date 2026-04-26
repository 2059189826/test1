import os
import torch
from torch import nn
from torch.nn.modules.transformer import _get_clones
from typing import List
import numpy as np
import lib.utils.basic as basic
from lib.utils import vox
from lib.utils.cameras import adjust_camera_parameters, _get_cam
from lib.utils.box_ops import box_xyxy_to_cxcywh
from lib.models.layers.head import build_box_head, CenterPredictorBEV
from lib.models.layers.layernorm2d import LayerNorm2d
from lib.models.layers.bev import Res_Block
from lib.models.mitracker.vit_dinov2 import vit_large_patch14_518_dinov2, vit_base_patch14_518_dinov2
from timm.models.vision_transformer import Block as TransformerBlock


class MITracker(nn.Module):
    """ MITracker: 多视图交互跟踪器 """

    def __init__(self, transformer, box_head, projectlayer=None, aux_loss=False, head_type="CORNER", training=True,
                 token_len=1, embed_dim=768, patch_size=14, feat_tp=None, max_view_num=None, heatmap_channel=32,
                 cameras=None,
                 resolution=None, world_shape=None, worldgrid_shape=None, z_sign=1, fixed_cam_num=False):
        super().__init__()
        self.training = training

        # ==================== 骨干网络和预测头 ====================
        self.backbone = transformer
        self.box_head = box_head
        self.embed_dim = embed_dim
        self.head_type = head_type

        if head_type == "CORNER" or head_type == "CENTER":
            self.feat_sz_s = int(box_head.feat_sz)
            self.feat_len_s = int(box_head.feat_sz ** 2)
        self.feat_len_t = int(feat_tp ** 2)

        # ==================== 损失和克隆 ====================
        self.aux_loss = aux_loss
        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)

        # ==================== 查询向量初始化 ====================
        self.track_view_querys = [None for i in range(max_view_num)]
        self.cube_querys = None
        self.token_len = token_len

        # ==================== 3D特征投影和聚合 ====================
        self.heatmap_channel = heatmap_channel
        self.world_shape = world_shape
        self.z_sign = z_sign
        self.fixed_cam_num = fixed_cam_num
        self.cameras = cameras
        self.Y, self.Z, self.X = resolution

        worldcoord_from_worldgrid_mat = np.array([
            [world_shape[0] / worldgrid_shape[0], 0, 0],
            [0, world_shape[1] / worldgrid_shape[1], 0],
            [0, 0, 1]
        ])
        worldcoord_from_worldgrid = torch.eye(4)
        worldcoord_from_worldgrid2d = torch.tensor(worldcoord_from_worldgrid_mat, dtype=torch.float32)
        worldcoord_from_worldgrid[:2, :2] = worldcoord_from_worldgrid2d[:2, :2]
        worldcoord_from_worldgrid[:2, 3] = worldcoord_from_worldgrid2d[:2, 2]
        worldcoord_from_worldgrid[2, 2] = world_shape[2] / worldgrid_shape[2]
        self.ref_T_global = torch.inverse(worldcoord_from_worldgrid)

        # ==================== 网络层定义 ====================
        self.resblock = Res_Block(heatmap_channel, embed_dim, layers=2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.transformer_block = nn.Sequential(*[TransformerBlock(dim=embed_dim, num_heads=8) for _ in range(3)])

        activation = nn.GELU
        self.upsample_enc = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 256, kernel_size=patch_size // 2, stride=patch_size // 2),
            LayerNorm2d(256),
            activation(),
            nn.ConvTranspose2d(256, self.heatmap_channel, kernel_size=2, stride=2),
            nn.ReLU(),
        )

        self.one_chan_heatmap = nn.Conv2d(heatmap_channel, 1, kernel_size=1, stride=1)
        self.project_layer = projectlayer
        self.softmax = nn.Softmax(dim=-1)
        self.bevhead = CenterPredictorBEV(inplanes=heatmap_channel, img_sz=self.X)

        self.cam_compressor = nn.Sequential(
            nn.Conv3d(heatmap_channel * max_view_num, heatmap_channel, kernel_size=3, padding=1, stride=1),
            nn.InstanceNorm3d(heatmap_channel), nn.ReLU(),
            nn.Conv3d(heatmap_channel, heatmap_channel, kernel_size=1),
        )

        self.bev_compressor = nn.Sequential(
            nn.Conv2d(self.heatmap_channel * self.Z, heatmap_channel, kernel_size=3, padding=1),
            nn.InstanceNorm2d(heatmap_channel), nn.ReLU(),
            nn.Conv2d(heatmap_channel, heatmap_channel, kernel_size=1),
        )

        # ==================== 视图质量评估模块 ====================
        self.view_quality_decoder = nn.Sequential(
            nn.Conv3d(heatmap_channel, heatmap_channel // 2, kernel_size=3, padding=1),
            nn.InstanceNorm3d(heatmap_channel // 2),
            nn.ReLU(),
            nn.Conv3d(heatmap_channel // 2, heatmap_channel // 4, kernel_size=3, padding=1),
            nn.InstanceNorm3d(heatmap_channel // 4),
            nn.ReLU(),
            # 修复：沿Z轴（深度）池化为1，保留Y和X，形成真正的BEV
            nn.AdaptiveAvgPool3d((1, self.Y, self.X)),
            nn.Conv3d(heatmap_channel // 4, 1, kernel_size=1),
        )

    def forward(self, template: List[List[torch.Tensor]],
                search: List[List[torch.Tensor]],
                search_resize_transform: List[List[torch.Tensor]],
                search_crop_bbox: List[List[torch.Tensor]],
                seq_view_id=None,
                scene_names=None,
                ref_T_global=None,
                return_last_attn=False,
                ):
        assert isinstance(search, torch.Tensor)
        Ns, Nv, B, _, H, W = search.shape
        Nt = template.shape[0]

        enc_opt_all = []
        enc_tp_all = []
        featuremaps_sc_all = []

        for view_id in range(search.shape[1]):
            for search_index in range(search.shape[0]):
                x, aux_dict = self.backbone(
                    z=template[:, view_id],
                    x=search[search_index][view_id],
                    return_last_attn=return_last_attn,
                    track_query=self.track_view_querys[view_id],
                    token_len=self.token_len
                )

                feat_last = x
                if isinstance(x, list):
                    feat_last = x[-1]

                enc_sc = feat_last[:, -self.feat_len_s:]
                enc_tp = feat_last[:, -self.feat_len_s - self.feat_len_t * Nt:-self.feat_len_s]

                if self.backbone.add_cls_token:
                    self.track_query = (x[:, :self.token_len].clone()).detach()

                att = torch.matmul(enc_sc, x[:, :1].transpose(1, 2))
                opt = (enc_sc.unsqueeze(-1) * att.unsqueeze(-2)).permute((0, 3, 2, 1)).contiguous()

                enc_opt_all.append(opt)
                enc_tp = enc_tp.permute((0, 2, 1)).contiguous()
                enc_tp_all.append(enc_tp)

                enc_sc_patched = enc_sc.transpose(1, 2).reshape(B, self.embed_dim, self.feat_sz_s, self.feat_sz_s)
                featuremap_sc = self.upsample_enc(enc_sc_patched)
                featuremaps_sc_all.append(featuremap_sc)

        enc_opt_all = torch.stack(enc_opt_all, dim=0).reshape(Nv, Ns, *opt.shape).transpose(0, 1).squeeze(3).transpose(-1, -2)
        enc_tp_all = torch.stack(enc_tp_all, dim=0).reshape(Nv, Ns, *enc_tp.shape).transpose(0, 1)
        featuremaps_sc_all = torch.stack(featuremaps_sc_all, dim=0).reshape(Nv, Ns, *featuremap_sc.shape).transpose(0, 1)

        out_dict = self.forward_vox(seq_view_id, featuremaps_sc_all, search_crop_bbox, search_resize_transform,
                                    scene_names, ref_T_global, enc_opt_all, search_images=search)
        return out_dict

    def forward_vox(self, seq_view_id, featuremaps_sc_all, search_crop_bbox, search_resize_transform, scene_names,
                    ref_T_global, enc_opt_all, search_images=None):  # <-- 新增 search_images
        Ns, Nv, B = featuremaps_sc_all.shape[:3]

        if self.cameras is not None:
            if not self.training:
                ref_T_global = self.ref_T_global

            global_T_cams_, pixel_T_cams_ = self.cam_params(search_resize_transform, search_crop_bbox, seq_view_id, scene_names)

            ref_T_global_ = ref_T_global.unsqueeze(0).repeat(B, 1, 1).unsqueeze(1).repeat(Ns, Nv, 1, 1).double()
            global_T_cams_ = global_T_cams_.reshape(Ns * Nv * B, 4, 4)
            ref_T_global_ = ref_T_global_.reshape(Ns * Nv * B, 4, 4).to(global_T_cams_.device)
            pixel_T_cams_ = pixel_T_cams_.reshape(Ns * Nv * B, 4, 4)

            ref_T_cams_ = torch.matmul(ref_T_global_, global_T_cams_)
            cams_T_ref_ = torch.inverse(ref_T_cams_)

            feat_cams_ = featuremaps_sc_all.reshape(Ns * Nv * B, *featuremaps_sc_all.shape[3:]).double()
            featpix_T_cams_ = pixel_T_cams_

            feat_mems = self.project_layer.unproject_image_to_mem(
                feat_cams_,
                basic.matmul2(featpix_T_cams_, cams_T_ref_),
                cams_T_ref_, self.Y, self.Z, self.X,
                xyz_refA=None, z_sign=self.z_sign)

            feat_mems = feat_mems.reshape(Ns, Nv, B, *feat_mems.shape[1:])
            feat_mems = feat_mems.transpose(1, 2)
            feat_mems = feat_mems.reshape(Ns * B, Nv, *feat_mems.shape[3:])

            if self.fixed_cam_num:
                feat_mem = self.cam_compressor(feat_mems.flatten(1, 2))
            else:
                # ==================== 基于视图质量的加权融合 ====================
                # 1. 为每个视图生成高斯热力图用于质量评估
                C_dim = feat_mems.shape[2]
                feat_mems_5d = feat_mems.reshape(Ns * B * Nv, C_dim, self.Z, self.Y, self.X).float()
                view_heatmaps = self.view_quality_decoder(feat_mems_5d)  # 得到 [Ns*B*Nv, 1, 1, Y, X]
                
                view_heatmaps = view_heatmaps.reshape(Ns * B, Nv, self.Y, self.X)
                
                # 2. 计算每个视图的权重参数
                view_heatmaps_flat = view_heatmaps.reshape(Ns * B, Nv, -1)  # [Ns*B, Nv, Y*X]
                view_peak_values, _ = view_heatmaps_flat.max(dim=-1, keepdim=True)  # 峰值 [Ns*B, Nv, 1]
                view_mean_values = view_heatmaps_flat.mean(dim=-1, keepdim=True)    # 均值 [Ns*B, Nv, 1]
                
                # 峰值/均值
                view_weights = view_peak_values / (view_mean_values + 1e-6)  # [Ns*B, Nv, 1]
                
                # 3. 处理无效视图 (Padding View)
                feat_mems = feat_mems.reshape(Ns, B, Nv, C_dim, self.Z, self.Y, self.X)
                view_weights = view_weights.reshape(Ns, B, Nv, 1)
                
                for b in range(B):
                    for v in range(Nv):
                        view_id = int(seq_view_id[b, v])
                        if view_id == 0:  
                            feat_mems[:, b, v] = 0.0  
                            view_weights[:, b, v] = 0.0 
                
                # 4. 归一化权重
                view_weights = view_weights / (view_weights.sum(dim=2, keepdim=True) + 1e-6)  # [Ns, B, Nv, 1]
                
                # ==================== 可视化输出建档逻辑 ====================
                # 这里设置触发概率为 0.05（5%的batch会输出）。你可以为了马上看效果先改为 1.0 (必定输出)
                if self.training and torch.rand(1).item() < 0.3 and search_images is not None:
                    try:
                        import os
                        import time
                        import matplotlib.pyplot as plt

                        # 在当前目录下新建时间戳命名的文件夹
                        timestamp = time.strftime("%Y%m%d_%H%M%S")
                        save_dir = os.path.join(".", f"view_quality_debug_{timestamp}")
                        os.makedirs(save_dir, exist_ok=True)

                        # 为了防止保存太多，我们只抽查当前 Batch 的第一个样本的第一帧搜索区域
                        b_idx, s_idx = 0, 0 
                        
                        # 创建一个 txt 文件记录各项数值
                        log_txt_path = os.path.join(save_dir, "metrics_log.txt")
                        with open(log_txt_path, "w") as f:
                            f.write(f"===== Debug Logs (Timestamp: {timestamp}) =====\n\n")

                        for v in range(Nv):
                            view_id = int(seq_view_id[b_idx, v])
                            if view_id == 0: continue  # 跳过无用的 padding 视角

                            # 提取标量（移回 CPU 变为普通数字）
                            v_peak = view_peak_values[s_idx * B + b_idx, v, 0].item()
                            v_mean = view_mean_values[s_idx * B + b_idx, v, 0].item()
                            v_ratio = v_peak / (v_mean + 1e-6)
                            v_weight = view_weights[s_idx, b_idx, v, 0].item()

                            # 写入 txt
                            with open(log_txt_path, "a") as f:
                                f.write(f"--- View {view_id} (Index {v}) ---\n")
                                f.write(f"Peak       : {v_peak:.6f}\n")
                                f.write(f"Mean       : {v_mean:.6f}\n")
                                f.write(f"Peak/Mean  : {v_ratio:.6f}\n")
                                f.write(f"Final Wt   : {v_weight:.6f}\n\n")

                            # --- 保存原图 ---
                            # search_images 形状: [Ns, Nv, B, 3, H, W]
                            img_tensor = search_images[s_idx, v, b_idx]
                            # 简单 min-max 归一化，确保 plt.imsave 不会因为数值范围报错
                            img_min, img_max = img_tensor.min(), img_tensor.max()
                            img_vis = (img_tensor - img_min) / (img_max - img_min + 1e-6)
                            # 从 [C, H, W] 变为 [H, W, C] 并转为 numpy
                            img_np = img_vis.permute(1, 2, 0).detach().cpu().numpy()
                            plt.imsave(os.path.join(save_dir, f"view_{view_id}_original.png"), img_np)

                            # --- 保存热力图 ---
                            # view_heatmaps 形状: [Ns*B, Nv, Y, X] 
                            hm_tensor = view_heatmaps[s_idx * B + b_idx, v]
                            hm_np = hm_tensor.detach().cpu().numpy()
                            # 用 jet 伪彩映射保存，颜色越红值越大
                            plt.imsave(os.path.join(save_dir, f"view_{view_id}_heatmap.png"), hm_np, cmap='jet')

                    except Exception as e:
                        print(f"[Warning] Failed to save visualizations: {e}")
                # ==========================================================

                # 5. 应用加权融合
                feat_mems = feat_mems.reshape(Ns * B, Nv, C_dim, self.Z, self.Y, self.X)
                view_weights_exp = view_weights.reshape(Ns * B, Nv, 1, 1, 1, 1)  # 广播维度
                
                feat_mem = (feat_mems * view_weights_exp).sum(dim=1).float()  # [Ns*B, C, Z, Y, X]

            feat_bev_ = feat_mem.permute(0, 1, 3, 2, 4).reshape(Ns * B, self.heatmap_channel * self.Z, self.Y, self.X)
            feat_bev = self.bev_compressor(feat_bev_)
            bev_scoremap = self.bevhead(feat_bev)
            bev_scoremap = bev_scoremap.reshape(Ns, B, *bev_scoremap.shape[2:])

            bev_token = self.resblock(feat_bev)
            bev_token = self.adaptive_pool(bev_token).reshape(Ns, B, self.embed_dim, 1).unsqueeze(2).repeat(1, 1, Nv, 1, 1).transpose(1, 2)
            bev_token = bev_token.reshape(Ns, Nv * B, 1, self.embed_dim)

        out_dict = []
        if self.cameras is None:
            enc_opt_all = enc_opt_all.unsqueeze(-3).transpose(-1, -2)

        for search_idx in range(Ns):
            if self.cameras is not None:
                sctokens = enc_opt_all[search_idx].reshape(Nv * B, *enc_opt_all.shape[-2:])
                sctokens = torch.cat([bev_token[search_idx], sctokens], dim=1)
                head_in = self.transformer_block(sctokens)
                head_in = head_in[:, 1:].transpose(1, 2).unsqueeze(1)
            else:
                head_in = enc_opt_all[search_idx].reshape(-1, 1, self.embed_dim, self.feat_len_s)

            out = self.forward_head(head_in, None)

            if self.cameras is not None:
                out['bev_heatmap'] = bev_scoremap[search_idx]
                out['view_weights'] = view_weights[search_idx] # 将该帧的视角权重输出到字典

            multi_chan_heatmap = featuremaps_sc_all[search_idx].reshape(Nv * B, *featuremaps_sc_all.shape[-3:])
            heatmap = self.one_chan_heatmap(multi_chan_heatmap).squeeze(-3).reshape(Nv * B, -1)
            normalized_heatmaps = (heatmap - heatmap.min(-1, keepdim=True)[0]) / (
                        heatmap.max(-1, keepdim=True)[0] - heatmap.min(-1, keepdim=True)[0] + 1e-6)
            normalized_heatmaps = normalized_heatmaps.view(Nv * B, *featuremaps_sc_all.shape[-2:])
            out['heatmap'] = normalized_heatmaps

            out_dict.append(out)

        return out_dict

    def forward_head(self, opt, gt_score_map=None):
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s)

        if self.head_type == "CORNER":
            pred_box, score_map = self.box_head(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {
                'pred_boxes': outputs_coord_new,
                'score_map': score_map,
            }
            return out

        elif self.head_type == "CENTER":
            score_map_ctr, bbox, size_map, offset_map = self.box_head(opt_feat, gt_score_map)
            outputs_coord = bbox
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {
                'pred_boxes': outputs_coord_new,
                'score_map': score_map_ctr,
                'size_map': size_map,
                'offset_map': offset_map
            }
            return out
        else:
            raise NotImplementedError

    def cam_params(self, search_resize_transform, search_crop_bbox, seq_view_id, scene_names):
        device = search_resize_transform.device
        global_T_cams_all = []
        pixel_T_cams_all = []
        Ns, Nv, B = search_crop_bbox.shape[:3]
        translation_shift = np.array([self.world_shape[0] / 2, self.world_shape[1] / 2, 0]).reshape(-1, 1)

        for search_idx in range(Ns):
            for c in range(Nv):
                for b in range(B):
                    view_id = int(seq_view_id[b, c])
                    if view_id == 0:
                        fix = torch.tensor([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 1]],
                                           dtype=torch.double).to(device)
                        global_T_cams_all.append(fix)
                        pixel_T_cams_all.append(fix)
                        continue

                    scene = scene_names[b]
                    cam = self.cameras[scene][str(view_id)].copy()
                    crop_info = search_crop_bbox[search_idx, c, b]
                    resize_transform = search_resize_transform[search_idx, c, b]
                    pix_T_cams = adjust_camera_parameters(cam, crop_info, resize_transform)

                    pix_T_cams_ = torch.eye(4, dtype=torch.double)
                    pix_T_cams_[0, 0] = pix_T_cams['fx']
                    pix_T_cams_[1, 1] = pix_T_cams['fy']
                    pix_T_cams_[0, 2] = pix_T_cams['cx']
                    pix_T_cams_[1, 2] = pix_T_cams['cy']
                    pixel_T_cams_all.append(pix_T_cams_.to(device))

                    R = np.array(cam['R'])
                    T = np.array(cam['T'] / 1000).reshape(-1, 1)
                    T = T - R @ translation_shift

                    R = R.T
                    T = -R @ T
                    global_T_cams = np.concatenate((R, T), axis=1)
                    global_T_cams = np.concatenate((global_T_cams, np.array([[0, 0, 0, 1]])), axis=0)
                    global_T_cams = torch.tensor(global_T_cams, dtype=torch.double).to(device)
                    global_T_cams_all.append(global_T_cams)

        global_T_cams_ = torch.stack(global_T_cams_all, dim=0).reshape(Ns, Nv, B, 4, 4)
        pixel_T_cams_ = torch.stack(pixel_T_cams_all, dim=0).reshape(Ns, Nv, B, 4, 4)
        return global_T_cams_, pixel_T_cams_



def build_mitracker(cfg, training=True):
    """ 构建MITracker模型 """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pretrained_path = os.path.join(current_dir, '../../../pretrained_networks')

    # 加载预训练权重
    if cfg.MODEL.PRETRAIN_FILE != " " and training:
        pretrained = os.path.join(pretrained_path, cfg.MODEL.PRETRAIN_FILE)
        if not os.path.exists(pretrained):
            raise ValueError("Pretrained model not found at: {}".format(pretrained))
    else:
        pretrained = ''

    # 选择骨干网络
    use_checkpoint = getattr(cfg.TRAIN, "GRADIENT_CHECKPOINTING", False)
    if cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch14_518_dinov2':
        backbone = vit_base_patch14_518_dinov2(
            pretrained,
            drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
            add_cls_token=cfg.MODEL.BACKBONE.ADD_CLS_TOKEN,
            attn_type=cfg.MODEL.BACKBONE.ATTN_TYPE,
            use_checkpoint=use_checkpoint,
        )
    elif cfg.MODEL.BACKBONE.TYPE == 'vit_large_patch14_518_dinov2':
        backbone = vit_large_patch14_518_dinov2(
            pretrained,
            drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
            add_cls_token=cfg.MODEL.BACKBONE.ADD_CLS_TOKEN,
            attn_type=cfg.MODEL.BACKBONE.ATTN_TYPE,
            use_checkpoint=use_checkpoint,
        )
    else:
        raise NotImplementedError

    hidden_dim = backbone.embed_dim
    patch_start_index = 1
    backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)  # 微调跟踪任务

    # 初始化3D投影层
    if training and cfg.MODEL.PROJECT.CAMERAS != ' ':
        cameras = _get_cam([cfg.MODEL.PROJECT.CAMERA_PATH_MVTRACK], cfg.MODEL.PROJECT.CAMERAS)
        scene_centroid = torch.tensor(cfg.MODEL.PROJECT.SCENE_CENTROID).reshape([1, 3])
        Y, Z, X = cfg.MODEL.PROJECT.RESOLUTION
        bounds = cfg.MODEL.PROJECT.BOUNDS
        projectlayer = vox.VoxelUtil(Y, Z, X, scene_centroid=scene_centroid, bounds=bounds)
    elif not training and cfg.TEST.CAMERAS != ' ':
        cameras = _get_cam([cfg.TEST.CAMERA_PATH_MVTRACK], cfg.TEST.CAMERAS)
        scene_centroid = torch.tensor(cfg.TEST.SCENE_CENTROID).reshape([1, 3])
        Y, Z, X = cfg.TEST.RESOLUTION
        bounds = cfg.TEST.BOUNDS
        projectlayer = vox.VoxelUtil(Y, Z, X, scene_centroid=scene_centroid, bounds=bounds)
    else:
        cameras = None
        projectlayer = None

    # 构建边界框预测头
    box_head = build_box_head(cfg, hidden_dim)

    # 创建MITracker模型
    model = MITracker(
        backbone,
        box_head,
        projectlayer=projectlayer,
        head_type=cfg.MODEL.HEAD.TYPE,
        training=training,
        token_len=cfg.MODEL.BACKBONE.TOKEN_LEN,
        embed_dim=hidden_dim,
        patch_size=16 if '16' in cfg.MODEL.BACKBONE.TYPE else 14,
        feat_tp=int(cfg.DATA.TEMPLATE.SIZE / cfg.MODEL.BACKBONE.STRIDE),
        max_view_num=cfg.DATA.TRAIN.DATASETS_MAXVIEW,
        heatmap_channel=cfg.MODEL.BACKBONE.HEATMAP_CHANNEL,
        cameras=cameras,
        resolution=cfg.MODEL.PROJECT.RESOLUTION if training else cfg.TEST.RESOLUTION,
        world_shape=cfg.MODEL.PROJECT.WORLD_SHAPE if training else cfg.TEST.WORLD_SHAPE,
        worldgrid_shape=[cfg.MODEL.PROJECT.BOUNDS[1], cfg.MODEL.PROJECT.BOUNDS[3],
                         cfg.MODEL.PROJECT.BOUNDS[5]] if training else [cfg.TEST.BOUNDS[1], cfg.TEST.BOUNDS[3],
                                                                        cfg.TEST.BOUNDS[5]],
        z_sign=cfg.MODEL.PROJECT.ZSIGN,
    )

    # 加载预训练权重
    load_from = cfg.MODEL.PRETRAIN_PTH
    if load_from == " ":
        return model

    if training:
        layerstoload = cfg.MODEL.PRETRAIN_LAYER
        checkpoint = torch.load(load_from, map_location="cpu")
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in checkpoint["net"].items() if k.split('.')[0] in layerstoload}
        model_dict.update(pretrained_dict)
        missing_keys, unexpected_keys = model.load_state_dict(model_dict, strict=False)
        print('Load pretrained model from: ' + load_from)

    if 'sequence' in cfg.MODEL.PRETRAIN_FILE and training:
        print("i change myself")
        checkpoint = torch.load(cfg.MODEL.PRETRAIN_FILE, map_location="cpu")
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)
        print('Load pretrained model from: ' + cfg.MODEL.PRETRAIN_FILE)

    return model