from . import BaseActor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch
from ...utils.heapmap_utils import generate_heatmap, get_bev_gt
import torch.nn.functional as F
from lib.utils.grid_indexer import GridIndexer
import numpy as np
import lib.utils.geom as geom
from lib.utils import vox


class MITrackerMotActor(BaseActor):
    """ Actor for training MITracker models with optional AR proxy supervision """
    
    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize
        self.cfg = cfg
        self.max_view_num = settings.max_view_num
        self.bevgt = GridIndexer([8000.0, 8000.0, 3000.0], [0, 0, 1450.0], [400, 400, 150])
        
        self.Y, self.Z, self.X = self.cfg.MODEL.PROJECT.RESOLUTION
        self.vox_util = vox.VoxelUtil(
            self.Y, self.Z, self.X,
            scene_centroid=torch.tensor(self.cfg.MODEL.PROJECT.SCENE_CENTROID).reshape([1, 3]),
            bounds=self.cfg.MODEL.PROJECT.BOUNDS,
            assert_cube=False
        )
        
        world_shape = self.cfg.MODEL.PROJECT.WORLD_SHAPE
        worldgrid_shape = [
            cfg.MODEL.PROJECT.BOUNDS[1],
            cfg.MODEL.PROJECT.BOUNDS[3],
            cfg.MODEL.PROJECT.BOUNDS[5]
        ]
        self.worldcoord_from_worldgrid_mat = np.array([
            [world_shape[0] / worldgrid_shape[0], 0, 0],
            [0, world_shape[1] / worldgrid_shape[1], 0],
            [0, 0, 1]
        ])
        self.world_shape = world_shape
        self.worldgrid_shape = worldgrid_shape
        
        # AR configuration
        # self.enable_ar = getattr(cfg.MODEL, 'ENABLE_AR', False) if hasattr(cfg, 'MODEL') else False
        self.enable_ar = True
        self.ar_weight_reproj = getattr(cfg.TRAIN, 'AR_WEIGHT_REPROJ', 200.0) if hasattr(cfg, 'TRAIN') else 200.0
        self.ar_weight_temporal = getattr(cfg.TRAIN, 'AR_WEIGHT_TEMPORAL', 200.0) if hasattr(cfg, 'TRAIN') else 200.0
        self.ar_min_views = 2
        
        # Store previous frame's 3D predictions for temporal smoothness
        self.prev_world_coords = None

    def __call__(self, data):
        out_dict, augment = self.forward_pass(data)
        loss, status = self.compute_losses(out_dict, data, augment)
        return loss, status

    def forward_pass(self, data):
        worldcoord_from_worldgrid = torch.eye(4)
        worldcoord_from_worldgrid2d = torch.tensor(
            self.worldcoord_from_worldgrid_mat, dtype=torch.float32
        )
        worldcoord_from_worldgrid[:2, :2] = worldcoord_from_worldgrid2d[:2, :2]
        worldcoord_from_worldgrid[:2, 3] = worldcoord_from_worldgrid2d[:2, 2]
        worldcoord_from_worldgrid[2, 2] = self.world_shape[2] / self.worldgrid_shape[2]
        worldgrid_T_worldcoord = torch.inverse(worldcoord_from_worldgrid)
        
        if self.net.training:
            Rz = torch.eye(3)
            scene_center = torch.tensor([0., 0., 0.], dtype=torch.float32)
            off = 0.08
            scene_center[:2].uniform_(-off, off)
            augment = geom.merge_rt(Rz.unsqueeze(0), -scene_center.unsqueeze(0)).squeeze()
            worldgrid_T_worldcoord = torch.matmul(augment, worldgrid_T_worldcoord)
        else:
            augment = torch.eye(4)
        
        # Get model reference (handle both DDP and non-DDP)
        model = self.net.module if hasattr(self.net, 'module') else self.net
        
        out_dict = model(
            template=data['template_images'].reshape(
                self.max_view_num, -1, *data['template_images'].shape[1:]
            ).transpose(0, 1),
            search=data['search_images'].reshape(
                self.max_view_num, -1, *data['search_images'].shape[1:]
            ).transpose(0, 1),
            search_resize_transform=data['search_resize_transform'].reshape(
                self.max_view_num, -1, *data['search_resize_transform'].shape[1:]
            ).transpose(0, 1),
            seq_view_id=data['seq_view_id'].transpose(0, 1),
            search_crop_bbox=data['search_crop_bbox'].reshape(
                self.max_view_num, -1, *data['search_crop_bbox'].shape[1:]
            ).transpose(0, 1),
            scene_names=data['scene_name'],
            ref_T_global=worldgrid_T_worldcoord,
            return_last_attn=False
        )
        return out_dict, augment

    def compute_losses(self, pred_dict, gt_dict, augment, return_status=True):
        assert isinstance(pred_dict, list)
        total_loss = torch.tensor(0.0, device=gt_dict['search_anno'].device)
        total_status = {}
        
        Ns = len(pred_dict)
        gt_dict['search_anno'] = gt_dict['search_anno'].reshape(
            self.max_view_num, -1, *gt_dict['search_anno'].shape[1:]
        ).transpose(0, 1).reshape(Ns, -1, 4)
        
        visible_masks = gt_dict['search_visible'].reshape(
            self.max_view_num, -1, *gt_dict['search_visible'].shape[1:]
        ).transpose(0, 1).reshape(Ns, -1)
        
        # Generate ground truth heatmaps
        if 'score_map' in pred_dict[0] and self.loss_weight.get('score_map', 0) > 0:
            gt_gaussian_maps_list = generate_heatmap(
                gt_dict['search_anno'],
                self.cfg.DATA.SEARCH.SIZE,
                self.cfg.MODEL.BACKBONE.STRIDE
            )
        
        if 'bev_heatmap' in pred_dict[0] and self.loss_weight.get('bev_heatmap', 0) > 0:
            worldgrid_pts_org = self.bevgt.compute_indices_2d(
                gt_dict['bev_xys']
            ).float().reshape(-1, 2)
            worldgrid_pts = torch.cat(
                (worldgrid_pts_org, torch.zeros_like(worldgrid_pts_org[:, 0:1])),
                dim=1
            ).unsqueeze(1)
            worldgrid_pts = geom.apply_4x4(
                augment.unsqueeze(0).to(worldgrid_pts.device),
                worldgrid_pts
            )
            mem_pts = self.vox_util.Ref2Mem(worldgrid_pts, self.Y, self.Z, self.X)
            center_bev = get_bev_gt(mem_pts.squeeze(1), self.Y, self.X)
            gt_bev_maps_list = center_bev.view(Ns, -1, self.Y, self.X).to(gt_dict['bev_xys'].device)
        
        # Per-frame losses
        for i in range(Ns):
            loss_dict = {}
            gt_bbox = gt_dict['search_anno'][i]
            gt_gaussian_maps = gt_gaussian_maps_list[i].unsqueeze(1)
            pred_boxes = pred_dict[i]['pred_boxes']
            
            if torch.isnan(pred_boxes).any():
                raise ValueError("Network outputs contain NaN")
            
            num_queries = pred_boxes.size(1)
            pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)
            gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :].repeat(
                1, num_queries, 1
            ).view(-1, 4).clamp(0.0, 1.0)
            
            # GIoU / IoU loss
            try:
                giou_loss, iou = self.objective['giou'](
                    pred_boxes_vec, gt_boxes_vec, visible_masks[i]
                )
            except:
                giou_loss = torch.tensor(0.0, device=pred_boxes.device)
                iou = torch.tensor(0.0, device=pred_boxes.device)
            loss_dict['giou'] = giou_loss
            
            # L1 loss
            if visible_masks[i].sum() == 0:
                l1_loss = torch.tensor(0.0, device=giou_loss.device)
            else:
                l1_loss = self.objective['l1'](
                    pred_boxes_vec, gt_boxes_vec, reduction='none'
                )
                l1_loss = l1_loss[visible_masks[i] != 0].mean()
            loss_dict['l1'] = l1_loss
            
            # Score map loss
            if 'score_map' in pred_dict[i] and self.loss_weight.get('score_map', 0) > 0:
                location_loss = self.objective['score_map'](
                    pred_dict[i]['score_map'], gt_gaussian_maps, visible_masks[i]
                )
                if not torch.isfinite(location_loss):
                    location_loss = torch.tensor(0.0, device=l1_loss.device)
            else:
                location_loss = torch.tensor(0.0, device=l1_loss.device)
            loss_dict['score_map'] = location_loss
            
            # BEV heatmap loss
            if 'bev_heatmap' in pred_dict[i] and self.loss_weight.get('bev_heatmap', 0) > 0:
                bevmap_loss = self.objective['bev_heatmap'](
                    pred_dict[i]['bev_heatmap'], gt_bev_maps_list[i]
                )
                if not torch.isfinite(bevmap_loss):
                    bevmap_loss = torch.tensor(0.0, device=l1_loss.device)
            else:
                bevmap_loss = torch.tensor(0.0, device=l1_loss.device)
            loss_dict['bev_heatmap'] = bevmap_loss
            
            # Weighted sum
            frame_loss = sum(
                loss_dict[k] * self.loss_weight.get(k, 0) for k in loss_dict
            )
            total_loss += frame_loss
            
            if return_status:
                total_status.update({
                    f"{i}frame_Loss/total": frame_loss.item(),
                    f"{i}frame_Loss/giou": giou_loss.item(),
                    f"{i}frame_Loss/l1": l1_loss.item(),
                    f"{i}frame_Loss/location": location_loss.item(),
                    f"{i}frame_IoU": iou.mean().item(),
                    f"{i}frame_Loss/bev_map": bevmap_loss.item(),
                })
        
        # AR proxy supervision
        if self.enable_ar:
            ar_losses = self._compute_ar_losses(
                pred_dict, gt_dict, visible_masks, augment, Ns
            )
            
            if ar_losses['reproj'] is not None:
                total_loss += self.ar_weight_reproj * ar_losses['reproj']
                total_status["AR_Loss/reproj"] = ar_losses['reproj'].item()
            else:
                total_status["AR_Loss/reproj"] = 0.0
            
            if ar_losses['temporal'] is not None:
                total_loss += self.ar_weight_temporal * ar_losses['temporal']
                total_status["AR_Loss/temporal"] = ar_losses['temporal'].item()
            else:
                total_status["AR_Loss/temporal"] = 0.0
            
            # Update previous coordinates for next iteration
            if 'pred_world_coord' in pred_dict[-1]:
                self.prev_world_coords = pred_dict[-1]['pred_world_coord'].detach()
        
        return total_loss, total_status

    def _compute_ar_losses(self, pred_dict, gt_dict, visible_masks, augment, Ns):
        """
        Compute AR losses: reprojection + temporal smoothness.
        Returns dict with 'reproj' and 'temporal' losses.
        """
        device = gt_dict['search_anno'].device
        ar_losses = {'reproj': None, 'temporal': None}
        
        # Prepare data
        search_resize_transform = gt_dict['search_resize_transform'].reshape(
            self.max_view_num, -1, *gt_dict['search_resize_transform'].shape[1:]
        ).transpose(0, 1)
        
        search_crop_bbox = gt_dict['search_crop_bbox'].reshape(
            self.max_view_num, -1, *gt_dict['search_crop_bbox'].shape[1:]
        ).transpose(0, 1)
        
        seq_view_id = gt_dict['seq_view_id'].transpose(0, 1)
        
        # Get model and camera parameters (handle DDP)
        model = self.net.module if hasattr(self.net, 'module') else self.net
        global_T_cams_, pixel_T_cams_ = model.cam_params(
            search_resize_transform,
            search_crop_bbox,
            seq_view_id,
            gt_dict['scene_name']
        )
        
        global_T_cams_ = global_T_cams_.float()
        pixel_T_cams_ = pixel_T_cams_.float()
        
        # Compute reprojection loss (vectorized)
        ar_losses['reproj'] = self._compute_reproj_loss_vectorized(
            pred_dict, gt_dict, visible_masks, Ns, seq_view_id,
            global_T_cams_, pixel_T_cams_, device
        )
        
        # Compute temporal smoothness loss
        ar_losses['temporal'] = self._compute_temporal_loss(pred_dict, Ns, device)
        
        return ar_losses

    def _compute_reproj_loss_vectorized(self, pred_dict, gt_dict, visible_masks, Ns,
                                       seq_view_id, global_T_cams_, pixel_T_cams_, device):
        """Vectorized reprojection loss computation"""
        S = float(self.cfg.DATA.SEARCH.SIZE)
        reproj_loss = torch.tensor(0.0, device=device)
        num_valid = 0
        
        for i in range(Ns):
            if 'pred_world_coord' not in pred_dict[i]:
                continue
            
            world_xyz = pred_dict[i]['pred_world_coord']  # [B, 3]
            if not torch.isfinite(world_xyz).all():
                continue
            
            B = world_xyz.shape[0]
            
            # Expand to all views: [B, Nv, 3]
            world_xyz_exp = world_xyz.unsqueeze(1).expand(-1, self.max_view_num, -1)
            
            # Homogeneous coordinates: [B, Nv, 4]
            world_hom = torch.cat([world_xyz_exp, torch.ones(B, self.max_view_num, 1, device=device)], dim=-1)
            
            # Get camera matrices for this frame: [Nv, B, 4, 4]
            global_T_cam = global_T_cams_[i]  # [Nv, B, 4, 4]
            pixel_T_cam = pixel_T_cams_[i]  # [Nv, B, 4, 4]
            
            # Reshape for batch matmul: [B*Nv, 4, 4]
            global_T_cam_flat = global_T_cam.transpose(0, 1).reshape(B * self.max_view_num, 4, 4)
            pixel_T_cam_flat = pixel_T_cam.transpose(0, 1).reshape(B * self.max_view_num, 4, 4)
            world_hom_flat = world_hom.reshape(B * self.max_view_num, 4, 1)
            
            # World to camera: [B*Nv, 4, 1]
            world_to_cam = self.net.module.safe_inverse(global_T_cam_flat) if hasattr(self.net, 'module') else self.net.safe_inverse(global_T_cam_flat)
            cam_hom = torch.bmm(world_to_cam, world_hom_flat).squeeze(-1)  # [B*Nv, 4]
            
            # Check depth
            depth = cam_hom[:, 2]
            valid_depth = depth > 1e-3
            
            # Project to pixels: [B*Nv, 4]
            pix_hom = torch.bmm(pixel_T_cam_flat, cam_hom.unsqueeze(-1)).squeeze(-1)
            proj_depth = pix_hom[:, 2]
            
            # Avoid division by zero
            proj_depth_safe = torch.where(torch.abs(proj_depth) > 1e-6, proj_depth, torch.ones_like(proj_depth))
            
            # Normalized pixel coordinates
            u_norm = pix_hom[:, 0] / proj_depth_safe / S
            v_norm = pix_hom[:, 1] / proj_depth_safe / S
            
            # Check validity
            valid_proj = torch.isfinite(u_norm) & torch.isfinite(v_norm)
            valid_range = (u_norm >= 0.0) & (u_norm <= 1.0) & (v_norm >= 0.0) & (v_norm <= 1.0)
            
            # Reshape visibility mask: [B*Nv]
            vis_mask_flat = visible_masks[i].reshape(B * self.max_view_num)
            view_id_flat = seq_view_id.reshape(B * self.max_view_num)
            valid_view = view_id_flat != 0
            
            # Combined validity
            valid = valid_depth & valid_proj & valid_range & (vis_mask_flat != 0) & valid_view
            
            if valid.sum() == 0:
                continue
            
            # Get GT coordinates: [B*Nv, 2]
            gt_coords = gt_dict['search_anno'][i].reshape(B * self.max_view_num, 4)[:, :2]
            
            # Compute L1 error for valid samples
            reproj_error = (torch.abs(u_norm[valid] - gt_coords[valid, 0]) + 
                          torch.abs(v_norm[valid] - gt_coords[valid, 1]))
            
            # Filter outliers
            reasonable = reproj_error < 2.0
            if reasonable.sum() > 0:
                reproj_loss += reproj_error[reasonable].sum()
                num_valid += reasonable.sum().item()
        
        if num_valid > 0:
            return reproj_loss / num_valid
        else:
            return None

    def _compute_temporal_loss(self, pred_dict, Ns, device):
        """Temporal smoothness loss between consecutive frames"""
        if self.prev_world_coords is None or Ns < 2:
            return None
        
        temporal_loss = torch.tensor(0.0, device=device)
        num_valid = 0
        
        # Loss between first frame and previous sequence's last frame
        if 'pred_world_coord' in pred_dict[0]:
            curr_coords = pred_dict[0]['pred_world_coord']  # [B, 3]
            if curr_coords.shape[0] == self.prev_world_coords.shape[0]:
                diff = torch.abs(curr_coords - self.prev_world_coords)
                temporal_loss += diff.mean()
                num_valid += 1
        
        # Loss between consecutive frames in current sequence
        for i in range(Ns - 1):
            if 'pred_world_coord' in pred_dict[i] and 'pred_world_coord' in pred_dict[i + 1]:
                curr = pred_dict[i]['pred_world_coord']
                next_frame = pred_dict[i + 1]['pred_world_coord']
                
                if curr.shape == next_frame.shape:
                    diff = torch.abs(next_frame - curr)
                    temporal_loss += diff.mean()
                    num_valid += 1
        
        if num_valid > 0:
            return temporal_loss / num_valid
        else:
            return None