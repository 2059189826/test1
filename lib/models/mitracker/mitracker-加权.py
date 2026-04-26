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
        """ 初始化模型
        Parameters:
            transformer: Transformer骨干网络
            box_head: 边界框预测头
            projectlayer: 3D投影层
            aux_loss: 是否使用辅助损失
            head_type: 预测头类型
            training: 训练模式
        """
        super().__init__()
        self.training = training

        # ==================== 骨干网络和预测头 ====================
        self.backbone = transformer  # Transformer骨干网络
        self.box_head = box_head  # 边界框预测头
        self.embed_dim = embed_dim  # 特征维度
        self.head_type = head_type  # 预测头类型："CORNER"或"CENTER"

        # 特征图尺寸计算
        if head_type == "CORNER" or head_type == "CENTER":
            self.feat_sz_s = int(box_head.feat_sz)  # 搜索区域特征图大小
            self.feat_len_s = int(box_head.feat_sz ** 2)  # 搜索区域特征长度
        self.feat_len_t = int(feat_tp ** 2)  # 模板特征长度

        # ==================== 损失和克隆 ====================
        self.aux_loss = aux_loss
        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)  # 克隆6个预测头用于深层监督

        # ==================== 查询向量初始化 ====================
        """
        max_view_num 是最大视图数量，表示系统能处理的同时输入的最大相机视图数。
        """
        self.track_view_querys = [None for i in range(max_view_num)]  # 跟踪查询向量
        self.cube_querys = None  # 3D立方体查询向量
        self.token_len = token_len  # token长度

        # ==================== 3D特征投影和聚合 ====================
        self.heatmap_channel = heatmap_channel
        self.world_shape = world_shape
        self.z_sign = z_sign
        self.fixed_cam_num = fixed_cam_num
        self.cameras = cameras
        self.Y, self.Z, self.X = resolution  # 3D体素网格分辨率

        # 世界坐标系变换矩阵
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
        self.ref_T_global = torch.inverse(worldcoord_from_worldgrid)  # 全局到参考系变换

        # ==================== 网络层定义 ====================
        # 3D特征处理
        self.resblock = Res_Block(heatmap_channel, embed_dim, layers=2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.transformer_block = nn.Sequential(*[TransformerBlock(dim=embed_dim, num_heads=8) for _ in range(3)])

        # 特征上采样
        activation = nn.GELU
        self.upsample_enc = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 256, kernel_size=patch_size // 2, stride=patch_size // 2),
            LayerNorm2d(256),
            activation(),
            nn.ConvTranspose2d(256, self.heatmap_channel, kernel_size=2, stride=2),
            nn.ReLU(),
        )

        # 热图生成
        """
        nn.Conv2d 强制要求输入格式为 [N, C, H, W],第1维(索引1)必须是通道维度
        """
        self.one_chan_heatmap = nn.Conv2d(heatmap_channel, 1, kernel_size=1, stride=1)

        # 投影和BEV头
        self.project_layer = projectlayer
        self.softmax = nn.Softmax(dim=-1)
        self.bevhead = CenterPredictorBEV(inplanes=heatmap_channel, img_sz=self.X)

        # 3D特征压缩
        self.cam_compressor = nn.Sequential(
            nn.Conv3d(heatmap_channel * max_view_num, heatmap_channel, kernel_size=3, padding=1, stride=1),
            nn.InstanceNorm3d(heatmap_channel), nn.ReLU(),
            nn.Conv3d(heatmap_channel, heatmap_channel, kernel_size=1),
        )

        # BEV特征压缩
        self.bev_compressor = nn.Sequential(
            nn.Conv2d(self.heatmap_channel * self.Z, heatmap_channel, kernel_size=3, padding=1),
            nn.InstanceNorm2d(heatmap_channel), nn.ReLU(),
            nn.Conv2d(heatmap_channel, heatmap_channel, kernel_size=1),
        )

        # ==================== 视图质量评估模块 ====================
        # 轻量级decoder，用于从3D体素特征生成高斯热力图
        self.view_quality_decoder = nn.Sequential(
            nn.Conv3d(heatmap_channel, heatmap_channel // 2, kernel_size=3, padding=1),
            nn.InstanceNorm3d(heatmap_channel // 2),
            nn.ReLU(),
            nn.Conv3d(heatmap_channel // 2, heatmap_channel // 4, kernel_size=3, padding=1),
            nn.InstanceNorm3d(heatmap_channel // 4),
            nn.ReLU(),
            # 沿Z轴池化到1通道
            nn.AdaptiveAvgPool3d((None, None, 1)),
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
        """
        前向传播
        Args:
            template: (num_template, num_view, batch, 3, H, W) 模板图像
            search: (num_search, num_view, batch, 3, H, W) 搜索图像
            search_resize_transform: 搜索图像变换矩阵
            search_crop_bbox: 搜索区域边界框
            seq_view_id: 序列视图ID
            scene_names: 场景名称
            ref_T_global: 参考系到全局的变换
        """
        assert isinstance(search, torch.Tensor)
        # 获取输入维度
        Ns, Nv, B, _, H, W = search.shape  # Ns:搜索数, Nv:视图数, B:批次大小
        Nt = template.shape[0]  # 模板数

        # ==================== 特征提取 ====================
        enc_opt_all = []  # 存储搜索区域特征
        enc_tp_all = []  # 存储模板特征
        featuremaps_sc_all = []  # 存储上采样后的特征图

        # 对每个视图和每个搜索区域提取特征
        for view_id in range(search.shape[1]):
            for search_index in range(search.shape[0]):
                # 通过骨干网络提取特征
                x, aux_dict = self.backbone(
                    z=template[:, view_id],
                    x=search[search_index][view_id],
                    return_last_attn=return_last_attn,
                    track_query=self.track_view_querys[view_id],
                    token_len=self.token_len
                )

                feat_last = x
                if isinstance(x, list):
                    feat_last = x[-1]  # 取最后一层特征

                # 分割特征：搜索区域特征和模板特征
                enc_sc = feat_last[:, -self.feat_len_s:]  # 搜索区域特征 (B, N_x, C)
                enc_tp = feat_last[:, -self.feat_len_s - self.feat_len_t * Nt:-self.feat_len_s]  # 模板特征 (B, N_t, C)

                # 更新跟踪查询向量
                if self.backbone.add_cls_token:
                    self.track_query = (x[:, :self.token_len].clone()).detach()  # (B, 1, C)

                # 计算注意力权重
                att = torch.matmul(enc_sc, x[:, :1].transpose(1, 2))
                # 应用注意力权重到特征
                opt = (enc_sc.unsqueeze(-1) * att.unsqueeze(-2)).permute((0, 3, 2, 1)).contiguous()  # (B, 1, C, N_x)

                enc_opt_all.append(opt)  # 保存搜索区域特征
                enc_tp = enc_tp.permute((0, 2, 1)).contiguous()
                enc_tp_all.append(enc_tp)  # 保存模板特征

                # 上采样特征图用于可视化
                enc_sc_patched = enc_sc.transpose(1, 2).reshape(B, self.embed_dim, self.feat_sz_s, self.feat_sz_s)
                featuremap_sc = self.upsample_enc(enc_sc_patched)
                featuremaps_sc_all.append(featuremap_sc)

                # ==================== 特征重组 ====================
        # 将列表特征重组为张量
        """
        Nv = 视图数（view number）= 摄像头数
        Ns = 搜索次数（search number）= 每个摄像头有多少搜索帧

        torch.stack(enc_opt_all, dim=0)
        enc_opt_all 是一个列表，比如收集了不同视图（view）或不同搜索帧的 opt。
        stack：在新的维度上拼起来。
        若每个 opt.shape = (B, 1, C, N)，
        则堆叠后 (Nv * Ns, B, 1, C, N)。
        torch.stack：把多个同形张量沿新维度堆叠（类似 np.stack）。
        """
        enc_opt_all = torch.stack(enc_opt_all, dim=0).reshape(Nv, Ns, *opt.shape).transpose(0, 1).squeeze(3).transpose(
            -1, -2)
        enc_tp_all = torch.stack(enc_tp_all, dim=0).reshape(Nv, Ns, *enc_tp.shape).transpose(0, 1)
        """
        类似逻辑，只不过堆叠的是 搜索图像 backbone 提取的原始特征图。
        featuremap_sc 形状通常是 (B, C, H, W)
        reshape 后 (Nv, Ns, B, C, H, W)
        transpose → (Ns, Nv, B, C, H, W)
        对应“每个搜索帧、每个视图、每个batch样本的特征图”。
        
        B 是同时处理的模板-搜索对的数量，
        每个 batch 里是若干“单目标 tracking 样本”。
        """
        featuremaps_sc_all = torch.stack(featuremaps_sc_all, dim=0).reshape(Nv, Ns, *featuremap_sc.shape).transpose(0,
                                                                                                                    1)

        # ==================== 3D体素处理 ====================
        out_dict = self.forward_vox(seq_view_id, featuremaps_sc_all, search_crop_bbox, search_resize_transform,
                                    scene_names, ref_T_global, enc_opt_all)
        return out_dict

    def forward_vox(self, seq_view_id, featuremaps_sc_all, search_crop_bbox, search_resize_transform, scene_names,
                    ref_T_global, enc_opt_all):
        """
        3D体素特征处理
        Args:
            seq_view_id: 序列视图ID [B, Nv]
            featuremaps_sc_all: 特征图 [Ns, Nv, B, 32, 364, 364]
            search_crop_bbox: 搜索区域边界框 [Ns, Nv, B, 4]
            search_resize_transform: 搜索变换矩阵 [Ns, Nv, B, 2, 3]
            scene_names: 场景名称 [B]
            enc_opt_all: 搜索特征 [Ns, Nv, B, 26*26, 768]
        """
        Ns, Nv, B = featuremaps_sc_all.shape[:3]  # 搜索数, 视图数, 批次大小

        if self.cameras is not None:
            # ==================== 相机参数处理 ====================
            """
            这个BEV是用几何变换映射得到的
            """
            if not self.training:
                ref_T_global = self.ref_T_global  # 使用预定义的变换矩阵

            # 获取相机参数
            global_T_cams_, pixel_T_cams_ = self.cam_params(search_resize_transform, search_crop_bbox, seq_view_id,
                                                            scene_names)

            # 扩展变换矩阵维度以匹配批量大小
            ref_T_global_ = ref_T_global.unsqueeze(0).repeat(B, 1, 1).unsqueeze(1).repeat(Ns, Nv, 1, 1).double()
            global_T_cams_ = global_T_cams_.reshape(Ns * Nv * B, 4, 4)
            ref_T_global_ = ref_T_global_.reshape(Ns * Nv * B, 4, 4).to(global_T_cams_.device)
            pixel_T_cams_ = pixel_T_cams_.reshape(Ns * Nv * B, 4, 4)

            # 计算参考系到相机的变换
            ref_T_cams_ = torch.matmul(ref_T_global_, global_T_cams_)
            cams_T_ref_ = torch.inverse(ref_T_cams_)  # 相机到参考系的变换

            # ==================== 3D投影 ====================
            feat_cams_ = featuremaps_sc_all.reshape(Ns * Nv * B, *featuremaps_sc_all.shape[3:]).double()
            featpix_T_cams_ = pixel_T_cams_

            # 将2D图像特征反投影到3D体素网格
            feat_mems = self.project_layer.unproject_image_to_mem(
                feat_cams_,
                basic.matmul2(featpix_T_cams_, cams_T_ref_),
                cams_T_ref_, self.Y, self.Z, self.X,
                xyz_refA=None, z_sign=self.z_sign)

            # ==================== 多视图特征融合 ====================
            feat_mems = feat_mems.reshape(Ns, Nv, B, *feat_mems.shape[1:])
            feat_mems = feat_mems.transpose(1, 2)
            feat_mems = feat_mems.reshape(Ns * B, Nv, *feat_mems.shape[3:])

            if self.fixed_cam_num:
                # 固定相机数量：使用3D卷积融合
                feat_mem = self.cam_compressor(feat_mems.flatten(1, 2))
            else:
                # ==================== 基于视图质量的加权融合 ====================
                # 1. 为每个视图生成高斯热力图用于质量评估
                # feat_mems形状: [Ns*B, Nv, C, Z, Y, X]
                view_heatmaps = self.view_quality_decoder(feat_mems)  # [Ns*B, Nv, 1, 1, Y, X]
                view_heatmaps = view_heatmaps.squeeze(2).squeeze(2)  # [Ns*B, Nv, Y, X]
                
                # 2. 计算每个视图的权重
                # 形状: [Ns*B, Nv, Y, X]
                view_heatmaps_flat = view_heatmaps.reshape(Ns * B, Nv, -1)
                
                # 计算每个视图热力图的最高峰值
                view_peak_values, _ = view_heatmaps_flat.max(dim=-1, keepdim=True)  # [Ns*B, Nv, 1]
                
                # 计算每个视图热力图的平均值
                view_mean_values = view_heatmaps_flat.mean(dim=-1, keepdim=True)  # [Ns*B, Nv, 1]
                
                # 计算权重：峰值/均值（方案2）
                # 添加小常数避免除零
                view_weights = view_peak_values / (view_mean_values + 1e-6)  # [Ns*B, Nv, 1]
                
                # 3. 处理无效视图
                feat_mems = feat_mems.reshape(Ns, B, Nv, *feat_mems.shape[2:])
                view_weights = view_weights.reshape(Ns, B, Nv, 1)
                for b in range(B):
                    for v in range(Nv):
                        view_id = int(seq_view_id[b, v])
                        if view_id == 0:  # 无效视图，权重设为0
                            feat_mems[:, b, v] = torch.zeros_like(feat_mems[:, b, v])
                            view_weights[:, b, v] = 0.0
                
                # 4. 归一化权重（沿视图维度）
                view_weights = view_weights / (view_weights.sum(dim=2, keepdim=True) + 1e-6)  # [Ns, B, Nv, 1]
                
                # 5. 应用加权融合
                feat_mems = feat_mems.reshape(Ns * B, Nv, *feat_mems.shape[3:])
                view_weights = view_weights.reshape(Ns * B, Nv, 1, 1, 1, 1)  # [Ns*B, Nv, 1, 1, 1, 1]
                
                # 加权求和
                feat_mem = (feat_mems * view_weights).sum(dim=1)  # [Ns*B, C, Z, Y, X]

            # ==================== BEV特征生成 ====================
            # 将3D体素特征转换为BEV（鸟瞰图）特征
            feat_bev_ = feat_mem.permute(0, 1, 3, 2, 4).reshape(Ns * B, self.heatmap_channel * self.Z, self.Y, self.X)
            feat_bev = self.bev_compressor(feat_bev_)  # BEV特征压缩
            bev_scoremap = self.bevhead(feat_bev)  # BEV得分图
            bev_scoremap = bev_scoremap.reshape(Ns, B, *bev_scoremap.shape[2:])

            # ==================== BEV Token生成 ====================
            bev_token = self.resblock(feat_bev)  # BEV特征处理
            bev_token = self.adaptive_pool(bev_token).reshape(Ns, B, self.embed_dim, 1).unsqueeze(2).repeat(1, 1, Nv, 1,
                                                                                                            1).transpose(
                1, 2)
            bev_token = bev_token.reshape(Ns, Nv * B, 1, self.embed_dim)  # BEV token

        # ==================== 输出生成 ====================
        out_dict = []
        if self.cameras is None:
            enc_opt_all = enc_opt_all.unsqueeze(-3).transpose(-1, -2)

        for search_idx in range(Ns):  # 对每个搜索区域
            if self.cameras is not None:
                # 融合BEV token和搜索特征
                sctokens = enc_opt_all[search_idx].reshape(Nv * B, *enc_opt_all.shape[-2:])
                sctokens = torch.cat([bev_token[search_idx], sctokens], dim=1)  # 拼接BEV token
                head_in = self.transformer_block(sctokens)  # Transformer处理
                """
                .unsqueeze(1) 的作用：
                .unsqueeze(1) 不是在最后加维度，而是在指定位置插入一个新维度。
                在维度1的位置插入一个大小为1的新维度
                原来的维度会向后移动
                
                变成[batch_size, 1, feature_dim, seq_len]，现在类似于1通道的特征图
                """
                head_in = head_in[:, 1:].transpose(1, 2).unsqueeze(1)  # 移除CLS token
            else:
                head_in = enc_opt_all[search_idx].reshape(-1, 1, self.embed_dim, self.feat_len_s)

            # 通过预测头生成输出
            out = self.forward_head(head_in, None)

            if self.cameras is not None:
                out['bev_heatmap'] = bev_scoremap[search_idx]  # 添加BEV热图

            # 生成2D热图
            """
            取特定搜索区域的特征 [Nv, B, 32, 364, 364]
            重塑为: [Nv*B, 32, 364, 364] (合并视图和批次维度)
            """
            multi_chan_heatmap = featuremaps_sc_all[search_idx].reshape(Nv * B, *featuremaps_sc_all.shape[-3:])
            """
            self.one_chan_heatmap: 将32通道特征压缩为1通道
            输入: [Nv*B, 32, 364, 364] → 输出: [Nv*B, 1, 364, 364]
            .squeeze(-3): 移除通道维度 → [Nv*B, 364, 364]
            """
            heatmap = self.one_chan_heatmap(multi_chan_heatmap).squeeze(-3).reshape(Nv * B, -1)
            # 热图归一化
            normalized_heatmaps = (heatmap - heatmap.min(-1, keepdim=True)[0]) / (
                        heatmap.max(-1, keepdim=True)[0] - heatmap.min(-1, keepdim=True)[0] + 1e-6)
            normalized_heatmaps = normalized_heatmaps.view(Nv * B, *featuremaps_sc_all.shape[-2:])
            out['heatmap'] = normalized_heatmaps  # 添加2D热图

            out_dict.append(out)

        return out_dict

    def forward_head(self, opt, gt_score_map=None):
        """
        预测头前向传播
        Args:
            opt: 输入特征 (bs, Nq, C, HW)
            gt_score_map: 真实得分图（训练时使用）
        """
        bs, Nq, C, HW = opt.size()  # 批次大小, token数, 通道数, 特征长度
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s)  # 重塑为特征图

        if self.head_type == "CORNER":
            # 角点预测头
            pred_box, score_map = self.box_head(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)  # 转换框格式
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {
                'pred_boxes': outputs_coord_new,
                'score_map': score_map,
            }
            return out

        elif self.head_type == "CENTER":
            # 中心预测头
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
        """
        计算相机参数
        Args:
            search_resize_transform: 搜索变换矩阵 [Ns, Nv, B, 2, 3]
            search_crop_bbox: 搜索边界框 [Ns, Nv, B, 4]
            seq_view_id: 序列视图ID [B, Nv]
            scene_names: 场景名称 [B]
        Returns:
            相机变换矩阵
        """
        device = search_resize_transform.device
        global_T_cams_all = []  # 全局到相机的变换
        pixel_T_cams_all = []  # 像素到相机的变换
        Ns, Nv, B = search_crop_bbox.shape[:3]
        translation_shift = np.array([self.world_shape[0] / 2, self.world_shape[1] / 2, 0]).reshape(-1, 1)  # 平移偏移

        # 为每个搜索区域、视图和批次计算相机参数
        for search_idx in range(Ns):
            for c in range(Nv):
                for b in range(B):
                    view_id = int(seq_view_id[b, c])
                    if view_id == 0:  # 无效视图
                        fix = torch.tensor([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 1]],
                                           dtype=torch.double).to(device)
                        global_T_cams_all.append(fix)
                        pixel_T_cams_all.append(fix)
                        continue

                    # 获取相机参数并调整
                    scene = scene_names[b]
                    cam = self.cameras[scene][str(view_id)].copy()
                    crop_info = search_crop_bbox[search_idx, c, b]
                    resize_transform = search_resize_transform[search_idx, c, b]
                    pix_T_cams = adjust_camera_parameters(cam, crop_info, resize_transform)

                    # 构建像素到相机的变换矩阵
                    pix_T_cams_ = torch.eye(4, dtype=torch.double)
                    pix_T_cams_[0, 0] = pix_T_cams['fx']  # 焦距x
                    pix_T_cams_[1, 1] = pix_T_cams['fy']  # 焦距y
                    pix_T_cams_[0, 2] = pix_T_cams['cx']  # 主点x
                    pix_T_cams_[1, 2] = pix_T_cams['cy']  # 主点y
                    pixel_T_cams_all.append(pix_T_cams_.to(device))

                    # 构建全局到相机的变换矩阵
                    R = np.array(cam['R'])  # 旋转矩阵
                    T = np.array(cam['T'] / 1000).reshape(-1, 1)  # 平移向量（米为单位）
                    T = T - R @ translation_shift  # 应用平移偏移

                    R = R.T  # 转置旋转矩阵
                    T = -R @ T  # 调整平移向量
                    global_T_cams = np.concatenate((R, T), axis=1)  # 构建变换矩阵
                    global_T_cams = np.concatenate((global_T_cams, np.array([[0, 0, 0, 1]])), axis=0)  # 齐次坐标
                    global_T_cams = torch.tensor(global_T_cams, dtype=torch.double).to(device)
                    global_T_cams_all.append(global_T_cams)

        # 堆叠所有变换矩阵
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