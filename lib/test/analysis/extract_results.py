import os
import sys
import numpy as np
from lib.test.utils.load_text import load_text
import torch
from tqdm import tqdm
from lib.test.evaluation.environment import env_settings

env_path = os.path.join(os.path.dirname(__file__), '../../..')
if env_path not in sys.path:
    sys.path.append(env_path)

def calc_err_center(pred_bb, anno_bb, normalized=False):
    pred_center = pred_bb[:, :2] + 0.5 * (pred_bb[:, 2:] - 1.0)
    anno_center = anno_bb[:, :2] + 0.5 * (anno_bb[:, 2:] - 1.0)

    if normalized:
        pred_center = pred_center / anno_bb[:, 2:]
        anno_center = anno_center / anno_bb[:, 2:]

    err_center = ((pred_center - anno_center)**2).sum(1).sqrt()
    return err_center

def calc_iou_overlap(pred_bb, anno_bb):
    tl = torch.max(pred_bb[:, :2], anno_bb[:, :2])
    br = torch.min(pred_bb[:, :2] + pred_bb[:, 2:] - 1.0, anno_bb[:, :2] + anno_bb[:, 2:] - 1.0)
    sz = (br - tl + 1.0).clamp(0)
    intersection = sz.prod(dim=1)
    union = pred_bb[:, 2:].prod(dim=1) + anno_bb[:, 2:].prod(dim=1) - intersection

    return intersection / union


def calc_seq_err_robust(pred_bb, anno_bb, dataset, target_visible=None):
    pred_bb = pred_bb.clone()
    if torch.isnan(pred_bb).any() or (pred_bb[:, 2:] < 0.0).any():
        raise Exception('Error: Invalid results')

    if torch.isnan(anno_bb).any():
        if dataset == 'uav':
            pass
        else:
            raise Exception('Warning: NaNs in annotation')

    if (pred_bb[:, 2:] == 0.0).any():
        for i in range(1, pred_bb.shape[0]):
            if (pred_bb[i, 2:] == 0.0).any() and not torch.isnan(anno_bb[i, :]).any():
                pred_bb[i, :] = pred_bb[i-1, :]

    if pred_bb.shape[0] != anno_bb.shape[0]:
        if dataset == 'lasot':
            if pred_bb.shape[0] > anno_bb.shape[0]:
                pred_bb = pred_bb[:anno_bb.shape[0], :]
            else:
                raise Exception('Mis-match in tracker prediction and GT lengths')
        else:
            if pred_bb.shape[0] > anno_bb.shape[0]:
                pred_bb = pred_bb[:anno_bb.shape[0], :]
            else:
                pad = torch.zeros((anno_bb.shape[0] - pred_bb.shape[0], 4)).type_as(pred_bb)
                pred_bb = torch.cat((pred_bb, pad), dim=0)

    pred_bb[0, :] = anno_bb[0, :]

    if target_visible is not None:
        target_visible = target_visible.bool()
        valid = ((anno_bb[:, 2:] > 0.0).sum(1) == 2) & target_visible
    else:
        valid = ((anno_bb[:, 2:] > 0.0).sum(1) == 2)

    err_center = calc_err_center(pred_bb, anno_bb)
    err_center_normalized = calc_err_center(pred_bb, anno_bb, normalized=True)
    err_overlap = calc_iou_overlap(pred_bb, anno_bb)

    if dataset in ['uav']:
        err_center[~valid] = -1.0
    else:
        err_center[~valid] = float("Inf")
    err_center_normalized[~valid] = -1.0
    err_overlap[~valid] = -1.0

    if dataset == 'lasot':
        err_center_normalized[~target_visible] = float("Inf")
        err_center[~target_visible] = float("Inf")

    if torch.isnan(err_overlap).any():
        raise Exception('Nans in calculated overlap')
    return err_overlap, err_center, err_center_normalized, valid

def recovery_frames(err_overlap, valid_frame):
    seq_len = len(err_overlap)
    rec_frames_list = []
    rec_idx_list = []
    for idx in range(1, seq_len):
        if valid_frame[idx] and not valid_frame[idx-1]:
            rec_idx_list.append(idx)
    for idx in rec_idx_list:
        frame_number = 1
        for i in range(idx, seq_len):
            if err_overlap[i] < 0.5 and valid_frame[i]:
                frame_number += 1
            elif not valid_frame[i]:
                continue
            else:
                break
        rec_frames_list.append(frame_number)
    return rec_frames_list

def extract_results(trackers, dataset, report_name, skip_missing_seq=False, plot_bin_gap=0.05,
                    exclude_invalid_frames=False):
    settings = env_settings()
    eps = 1e-16
    result_plot_path = os.path.join(settings.result_plot_path, report_name)

    if not os.path.exists(result_plot_path):
        os.makedirs(result_plot_path)

    threshold_set_overlap = torch.arange(0.0, 1.0 + plot_bin_gap, plot_bin_gap, dtype=torch.float64)
    threshold_set_center = torch.arange(0, 51, dtype=torch.float64)
    threshold_set_center_norm = torch.arange(0, 51, dtype=torch.float64) / 100.0

    # 初始化评估指标数组（兼容多子序列场景）
    total_subseqs = 0
    for seq in dataset:
        if isinstance(seq, list):
            total_subseqs += len(seq)
        else:
            total_subseqs += 1

    avg_overlap_all = torch.zeros((total_subseqs, len(trackers)), dtype=torch.float64)
    ave_success_rate_plot_overlap = torch.zeros((total_subseqs, len(trackers), threshold_set_overlap.numel()),
                                                dtype=torch.float32)
    ave_success_rate_plot_center = torch.zeros((total_subseqs, len(trackers), threshold_set_center.numel()),
                                               dtype=torch.float32)
    ave_success_rate_plot_center_norm = torch.zeros((total_subseqs, len(trackers), threshold_set_center.numel()),
                                                    dtype=torch.float32)

    valid_sequence = torch.ones(total_subseqs, dtype=torch.uint8)
    seq_recovery_frames = {}
    seq_restart = {}
    subseq_id = 0  # 用于索引多子序列的全局ID

    for seq_id, seq in enumerate(tqdm(dataset)):
        # 处理多视图子序列（MOT场景）或单序列（SOT场景）
        if isinstance(seq, list):
            sub_seqs = seq
        else:
            sub_seqs = [seq]

        for sub_seq in sub_seqs:
            # 加载子序列标注
            anno_bb = torch.tensor(sub_seq.ground_truth_rect)
            target_visible = torch.tensor(sub_seq.target_visible, dtype=torch.uint8) if sub_seq.target_visible is not None else None
            
            for trk_id, trk in enumerate(trackers):
                # 加载跟踪结果（使用子序列名称）
                base_results_path = f'{trk.results_dir}/{trk.result_type}/{sub_seq.name}'
                results_path = f'{base_results_path}.txt'
                
                if os.path.isfile(results_path):
                    pred_bb = torch.tensor(load_text(str(results_path), delimiter=('\t', ',', ' '), dtype=np.float64))
                else:
                    if skip_missing_seq:
                        valid_sequence[subseq_id] = 0
                        break
                    else:
                        raise Exception(f'Result not found: {results_path}')

                # 计算评估指标
                err_overlap, err_center, err_center_normalized, valid_frame = calc_seq_err_robust(
                    pred_bb, anno_bb, sub_seq.dataset, target_visible)

                avg_overlap_all[subseq_id, trk_id] = err_overlap[valid_frame].mean()

                # 计算恢复帧
                recovery_frames_list = recovery_frames(err_overlap, valid_frame)
                if trk_id not in seq_recovery_frames:
                    seq_recovery_frames[trk_id] = recovery_frames_list
                else:
                    seq_recovery_frames[trk_id].extend(recovery_frames_list)
                
                # 计算重启次数
                res_name = f'{sub_seq.name.split("-")[0]}-{trk_id}'
                res_count = 0
                max_length = 0
                init_pos_path = f'{results_path.split(".")[0]}_initpos.txt'
                
                if os.path.isfile(init_pos_path):
                    init_pos = load_text(str(init_pos_path)).tolist()
                    if not isinstance(init_pos, list):
                        init_pos = [init_pos]
                    res_count = len(init_pos)
                    init_pos.insert(0, 0)
                    init_pos.append(len(sub_seq.frames))

                    for i in range(len(init_pos)-1):
                        if init_pos[i+1] - init_pos[i] > max_length:
                            max_length = init_pos[i+1] - init_pos[i] + 1
                else:
                    max_length = len(sub_seq.frames)

                if res_name not in seq_restart:
                    seq_restart[res_name] = [[res_count], [max_length]]
                else:
                    seq_restart[res_name][0].append(res_count)
                    seq_restart[res_name][1].append(max_length)

                # 处理无效帧
                if exclude_invalid_frames:
                    seq_length = valid_frame.long().sum()
                    err_overlap = err_overlap[valid_frame]
                    err_center = err_center[valid_frame]
                    err_center_normalized = err_center_normalized[valid_frame]
                else:
                    seq_length = anno_bb.shape[0]

                if seq_length <= 0:
                    raise Exception('Sequence length is zero')

                # 计算成功率曲线
                ave_success_rate_plot_overlap[subseq_id, trk_id, :] = (err_overlap.view(-1, 1) > threshold_set_overlap.view(1, -1)).sum(0).float() / seq_length
                ave_success_rate_plot_center[subseq_id, trk_id, :] = (err_center.view(-1, 1) <= threshold_set_center.view(1, -1)).sum(0).float() / seq_length
                ave_success_rate_plot_center_norm[subseq_id, trk_id, :] = (err_center_normalized.view(-1, 1) <= threshold_set_center_norm.view(1, -1)).sum(0).float() / seq_length

            subseq_id += 1  # 递增全局子序列ID

    print(f'\nComputed results over {valid_sequence.long().sum().item()} / {valid_sequence.shape[0]} sequences')

    # 准备保存的评估数据
    seq_names = []
    for seq in dataset:
        if isinstance(seq, list):
            seq_names.extend([s.name for s in seq])
        else:
            seq_names.append(seq.name)

    tracker_names = [{'name': t.name, 'param': t.parameter_name, 'run_id': t.run_id, 'disp_name': t.display_name}
                     for t in trackers]

    eval_data = {
        'sequences': seq_names,
        'trackers': tracker_names,
        'valid_sequence': valid_sequence.tolist(),
        'ave_success_rate_plot_overlap': ave_success_rate_plot_overlap.tolist(),
        'ave_success_rate_plot_center': ave_success_rate_plot_center.tolist(),
        'ave_success_rate_plot_center_norm': ave_success_rate_plot_center_norm.tolist(),
        'avg_overlap_all': avg_overlap_all.tolist(),
        'threshold_set_overlap': threshold_set_overlap.tolist(),
        'threshold_set_center': threshold_set_center.tolist(),
        'threshold_set_center_norm': threshold_set_center_norm.tolist(),
        'seq_recovery_frames': seq_recovery_frames,
        'seq_restart': seq_restart
    }

    return eval_data