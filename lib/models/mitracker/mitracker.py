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
import torch.nn.functional as F
import time
import matplotlib.pyplot as plt

class MSAA_Module(nn.Module):
    """
    MSAA: Multi-Scale Attention Aggregation
    1. 内存安全：彻底修复了 Batch 和 View 的维度穿插问题。
    2. 多尺度：3x3, 5x5, 7x7 三路 CNN 并行提取特征。
    3. 域保护：3通道 RGB 残差 + 零初始化，保护预训练权重。
    4. 可视化：5% 概率触发，输出原图及网络学习到的 RGB 补偿热力图。
    """
    def __init__(self, in_channels=3, embed_dim=64, num_heads=8):
        super().__init__()
        
        # 将 64 维平分给三个尺度的卷积分支，控制显存开销
        dim_3 = embed_dim // 3
        dim_5 = embed_dim // 3
        dim_7 = embed_dim - dim_3 - dim_5 # 保证总和严格等于 embed_dim

        # --- 阶段 1: 多尺度 CNN 特征提取 (输入皆为 3 通道 RGB) ---
        self.cnn_3x3 = nn.Conv2d(in_channels, dim_3, kernel_size=3, stride=2, padding=1)
        self.cnn_5x5 = nn.Conv2d(in_channels, dim_5, kernel_size=5, stride=2, padding=2)
        self.cnn_7x7 = nn.Conv2d(in_channels, dim_7, kernel_size=7, stride=2, padding=3)

        # 融合多尺度并二次下采样，空间尺寸变为 1/4
        self.proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1)

        # --- 阶段 2: 跨视角全局共享 MHSA ---
        self.global_mhsa = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

        # --- 阶段 3: 解码重构 ---
        self.up1 = nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=4, stride=2, padding=1)
        self.up2 = nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=4, stride=2, padding=1)

        # --- 阶段 4: RGB 像素级残差映射 ---
        # 将 64 维特征投射回 3 通道的 RGB 空间
        self.to_rgb_offset = nn.Conv2d(embed_dim, in_channels, kernel_size=3, stride=1, padding=1)
        
        # 魔法：零初始化。保证初始状态下，网络完全等同于恒等映射 (Identity)
        nn.init.zeros_(self.to_rgb_offset.weight)
        nn.init.zeros_(self.to_rgb_offset.bias)

    def forward(self, template, seq_view_id):
        # 原始 shape: [Nt, Nv, B, C, H, W]
        Nt, Nv, B, C, H, W = template.shape
        bs = Nt * B

        # ==================== 🚨 维度修复 🚨 ====================
        # 先将维度转为 [Nt, B, Nv, C, H, W]，让同一 Batch 的视角在内存中连续！
        template_permuted = template.permute(0, 2, 1, 3, 4, 5).contiguous()
        # 安全展平: [bs*Nv, 3, H, W]
        x_flat = template_permuted.view(bs * Nv, C, H, W)
        # ========================================================

        # --- 第一阶段：多尺度CNN特征提取 ---
        feat_3 = self.cnn_3x3(x_flat)
        feat_5 = self.cnn_5x5(x_flat)
        feat_7 = self.cnn_7x7(x_flat)
        
        # 在通道维度拼接，总通道数为 embed_dim
        feat_multi = torch.cat([feat_3, feat_5, feat_7], dim=1) 
        feat = F.relu(self.proj(feat_multi))

        _, _, h_f, w_f = feat.shape
        L = h_f * w_f
        feat_tokens = feat.flatten(2).transpose(1, 2) # [bs*Nv, L, embed_dim]

        # --- 第二阶段：拼接多视角做全局 MHSA (特征共享) ---
        feat_tokens_b = feat_tokens.view(bs, Nv, L, -1).reshape(bs, Nv * L, -1)

        key_padding_mask = None
        if seq_view_id is not None:
            view_mask = (seq_view_id == 0) # [B, Nv] (True 为无效填充)
            if Nt > 1:
                view_mask = view_mask.unsqueeze(0).repeat(Nt, 1, 1).view(bs, Nv)
            key_padding_mask = view_mask.unsqueeze(-1).repeat(1, 1, L).view(bs, Nv * L)

        global_out, _ = self.global_mhsa(
            feat_tokens_b, feat_tokens_b, feat_tokens_b,
            key_padding_mask=key_padding_mask
        )
        feat_tokens_b = self.norm(feat_tokens_b + global_out)

        # --- 第三阶段：上采样与尺寸修复 ---
        feat_restored = feat_tokens_b.view(bs, Nv, L, -1).reshape(bs * Nv, -1, h_f, w_f)

        res = F.relu(self.up1(feat_restored))
        res = F.relu(self.up2(res)) # [bs*Nv, embed_dim, H', W']
        
        # 强制空间尺寸对齐 (修复奇偶像素偏差报错)
        if res.shape[-2:] != (H, W):
            res = F.interpolate(res, size=(H, W), mode='bilinear', align_corners=False)

        # --- 第四阶段：转换为 3 通道 RGB 偏移量并残差相加 ---
        rgb_offset = self.to_rgb_offset(res) # [bs*Nv, 3, H, W]
        out_template_flat = x_flat + rgb_offset 

        # --- 可视化输出建档 (0.05 概率玄学触发) ---
        if self.training and torch.rand(1).item() < 0.05:
            self._visualize_msaa_features(template_permuted, rgb_offset, seq_view_id, B, Nv, bs)

        # ==================== 🚨 维度恢复 🚨 ====================
        # 先变回 [Nt, B, Nv, C, H, W]
        out_template = out_template_flat.view(Nt, B, Nv, C, H, W)
        # 最后 permute 回原代码需要的 [Nt, Nv, B, C, H, W] 顺序
        return out_template.permute(0, 2, 1, 3, 4, 5).contiguous()
        # ========================================================

    def _visualize_msaa_features(self, original_template, rgb_offset, seq_view_id, B, Nv, bs):
        """
        保存可见视角ID、原图以及网络学习到的 RGB 补偿(偏移量)图
        """
        try:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            save_dir = os.path.join(".", "output_z", timestamp)
            os.makedirs(save_dir, exist_ok=True)

            b_idx = 0 
            t_idx = 0 
            
            # 提取并写入可见视角 ID
            visible_views = []
            for v in range(Nv):
                view_id = int(seq_view_id[b_idx, v])
                if view_id != 0:
                    visible_views.append(view_id)
            
            txt_path = os.path.join(save_dir, "visible_view_ids.txt")
            with open(txt_path, "w") as f:
                f.write(f"Visible View IDs for Batch {b_idx}: {visible_views}\n")

            # 提取我们要画的那个 batch (包含 Nv 个视角) 的偏移量
            # rgb_offset shape: [bs*Nv, 3, H, W] -> 重新取 b_idx 和 t_idx 对应的部分
            offset_spatial = rgb_offset.view(bs // B, B, Nv, 3, rgb_offset.shape[-2], rgb_offset.shape[-1])
            offset_spatial = offset_spatial[t_idx, b_idx] # [Nv, 3, H, W]

            for v in range(Nv):
                view_id = int(seq_view_id[b_idx, v])
                if view_id == 0: continue

                # --- 1. 保存原图 ---
                img_tensor = original_template[t_idx, b_idx, v] # 现在的原始输入已经正确排布
                img_np = img_tensor.permute(1, 2, 0).detach().cpu().numpy()
                img_min, img_max = np.percentile(img_np, 1), np.percentile(img_np, 99)
                img_vis = np.clip((img_np - img_min) / (img_max - img_min + 1e-6), 0, 1)
                plt.imsave(os.path.join(save_dir, f"view_{view_id}_1_original.png"), img_vis)

                # --- 2. 保存网络学习到的补偿量热力图 ---
                # 因为输出直接是 [3, H, W]，尺寸已经和原图对齐了，直接算 L2 范数
                act = torch.norm(offset_spatial[v].float(), p=2, dim=0).detach().cpu().numpy()
                if act.max() > 0:
                    act_norm = (act - act.min()) / (act.max() - act.min() + 1e-6)
                else:
                    act_norm = act # 初始状态下全为 0
                plt.imsave(os.path.join(save_dir, f"view_{view_id}_2_rgb_offset_heatmap.png"), act_norm, cmap='jet')

        except Exception as e:
            print(f"[MSAA Visualizer Warning] Failed to save visualizations: {e}")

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

        # ==================== MSAA 模板共享前置模块 ====================
        # 使用较小的通道数(64)保证显存占用可控
        # self.msaa_preprocessor = MSAA_Module(in_channels=3, embed_dim=64, num_heads=8)
        # ===============================================================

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

        # ===========================================================================
        # 创新点植入：在进入主Backbone之前，通过 MSAA 模块对模板特征进行细化+共享
        # 处理可能出现的遮挡，利用 seq_view_id 屏蔽不可见视角，互补特征。
        # ===========================================================================
        # template = self.msaa_preprocessor(template, seq_view_id)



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
                # 动态相机数量：使用掩码平均融合
                feat_mems = feat_mems.reshape(Ns, B, Nv, *feat_mems.shape[2:])
                for b in range(B):
                    for v in range(Nv):
                        view_id = int(seq_view_id[b, v])
                        if view_id == 0:  # 无效视图
                            feat_mems[:, b, v] = torch.zeros_like(feat_mems[:, b, v])
                feat_mems = feat_mems.reshape(Ns * B, Nv, *feat_mems.shape[3:])
                mask_mems = (torch.abs(feat_mems) > 0).float()  # 创建有效视图掩码
                feat_mem = basic.reduce_masked_mean(feat_mems, mask_mems, dim=1).float()  # 掩码平均

            # else:
            #     import torch.nn.functional as F
                
            #     # ==================== 终极方案：Top-K 信噪比 + Softmax ====================
            #     # featuremaps_sc_all: [Ns, Nv, B, C, H, W]
            #     Ns, Nv, B, C_dim, H_dim, W_dim = featuremaps_sc_all.shape
                
            #     # 1. 计算特征图的空间响应烈度 (L2范数)
            #     feat_activation = torch.norm(featuremaps_sc_all.float(), p=2, dim=3)  # [Ns, Nv, B, H, W]
            #     feat_act_flat = feat_activation.view(Ns, Nv, B, -1)  # [Ns, Nv, B, H*W]

            #     # 2. 计算 Top-K 信噪比 (假设前景像素约占 5%)
            #     K = max(1, int(H_dim * W_dim * 0.05)) 
                
            #     # 获取最亮的前 K 个像素
            #     topk_vals, _ = torch.topk(feat_act_flat, K, dim=-1)
            #     topk_mean = topk_vals.mean(dim=-1)  # 前景能量 [Ns, Nv, B]
                
            #     # 计算剩余背景的平均值
            #     total_sum = feat_act_flat.sum(dim=-1)
            #     topk_sum = topk_vals.sum(dim=-1)
            #     bg_mean = (total_sum - topk_sum) / (H_dim * W_dim - K + 1e-6)  # 背景能量 [Ns, Nv, B]

            #     # 视角质量得分 = 前景能量 / 背景能量
            #     view_scores = topk_mean / (bg_mean + 1e-6)  # [Ns, Nv, B]

            #     # 3. 处理无效视图 (Padding View)，将无效视角的得分设为极小值 (-1e9) 以便 Softmax 后变为 0
            #     for b in range(B):
            #         for v in range(Nv):
            #             view_id = int(seq_view_id[b, v])
            #             if view_id == 0:  
            #                 view_scores[:, v, b] = -1e9  

            #     # 4. 使用 Softmax 将得分转化为真实的概率权重
            #     # dim=1 表示在 Nv (视角) 维度上进行 Softmax
            #     view_weights = F.softmax(view_scores, dim=1)  # [Ns, Nv, B]
                
            #     # 调整维度以匹配后续操作: 转换为 [Ns, B, Nv, 1]
            #     view_weights = view_weights.permute(0, 2, 1).unsqueeze(-1)  # [Ns, B, Nv, 1]

            #     # 5. 将无效视图的 3D 体素特征清零
            #     feat_mems = feat_mems.reshape(Ns, B, Nv, *feat_mems.shape[2:])
            #     for b in range(B):
            #         for v in range(Nv):
            #             view_id = int(seq_view_id[b, v])
            #             if view_id == 0:  
            #                 feat_mems[:, b, v] = 0.0  

            #     # ==================== 可视化输出建档逻辑 ====================
            #     if self.training and torch.rand(1).item() < 0.05 and search_images is not None:
            #         try:
            #             import os
            #             import time
            #             import matplotlib.pyplot as plt
            #             import numpy as np

            #             timestamp = time.strftime("%Y%m%d_%H%M%S")
            #             save_dir = os.path.join(".", "output_tmp_test", f"view_quality_debug_{timestamp}")
            #             os.makedirs(save_dir, exist_ok=True)

            #             b_idx, s_idx = 0, 0 
            #             log_txt_path = os.path.join(save_dir, "metrics_log.txt")
                        
            #             with open(log_txt_path, "w") as f:
            #                 f.write(f"===== Top-K SNR + Softmax Debug =====\n\n")

            #             for v in range(Nv):
            #                 view_id = int(seq_view_id[b_idx, v])
            #                 if view_id == 0: continue  

            #                 v_topk = topk_mean[s_idx, v, b_idx].item()
            #                 v_bg = bg_mean[s_idx, v, b_idx].item()
            #                 v_score = view_scores[s_idx, v, b_idx].item()
            #                 v_weight = view_weights[s_idx, b_idx, v, 0].item()

            #                 with open(log_txt_path, "a") as f:
            #                     f.write(f"--- View {view_id} (Index {v}) ---\n")
            #                     f.write(f"Top-5% Mean (FG) : {v_topk:.6f}\n")
            #                     f.write(f"Rest Mean (BG)   : {v_bg:.6f}\n")
            #                     f.write(f"SNR Score        : {v_score:.6f}\n")
            #                     f.write(f"Softmax Weight   : {v_weight:.6f}\n\n")

            #                 # --- 保存 1：透视原图 ---
            #                 img_tensor = search_images[s_idx, v, b_idx]
            #                 img_np = img_tensor.permute(1, 2, 0).detach().cpu().numpy()
            #                 img_min, img_max = np.percentile(img_np, 1), np.percentile(img_np, 99)
            #                 img_vis = np.clip((img_np - img_min) / (img_max - img_min + 1e-6), 0, 1)
            #                 plt.imsave(os.path.join(save_dir, f"view_{view_id}_1_original.png"), img_vis)

            #                 # --- 保存 2：原始特征图 (通道均值) ---
            #                 # 这就是你说的“特征图太难看”的原始状态，保留下来做对比
            #                 raw_feat = featuremaps_sc_all[s_idx, v, b_idx].mean(dim=0).detach().cpu().numpy()
            #                 plt.imsave(os.path.join(save_dir, f"view_{view_id}_2_raw_feature.png"), raw_feat, cmap='viridis')

            #                 # --- 保存 3：激活热力图 (L2 范数，呈现“甜甜圈”边缘响应) ---
            #                 activation_tensor = feat_activation[s_idx, v, b_idx] 
            #                 act_np = activation_tensor.detach().cpu().numpy()
            #                 act_norm = (act_np - act_np.min()) / (act_np.max() - act_np.min() + 1e-6)
            #                 plt.imsave(os.path.join(save_dir, f"view_{view_id}_3_activation_heatmap.png"), act_norm, cmap='jet')

            #         except Exception as e:
            #             print(f"[Warning] Failed to save visualizations: {e}")
            #     # ==========================================================

            #     # 6. 应用加权融合到 3D 投影特征上
            #     feat_mems = feat_mems.reshape(Ns * B, Nv, *feat_mems.shape[3:])
            #     view_weights_exp = view_weights.reshape(Ns * B, Nv, 1, 1, 1, 1)  
                
            #     feat_mem = (feat_mems * view_weights_exp).sum(dim=1).float()  # [Ns*B, C, Z, Y, X]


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
                # out['view_weights'] = view_weights[search_idx] # 将该帧的视角权重输出到字典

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