"""
预计算 ScanNet 场景中每个实例的 3D 边界框（中心点 + 尺寸）。
输入：场景点云数据 (.pth)，输出：每个场景的边界框 (.npy)
"""
import os
import argparse
import numpy as np
from tqdm import tqdm
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pcd_data_dir')
    parser.add_argument('bbox_out_dir')
    args = parser.parse_args()

    os.makedirs(args.bbox_out_dir, exist_ok=True)

    scan_ids = [x.split('.')[0] for x in os.listdir(args.pcd_data_dir)]
    scan_ids.sort()

    for scan_id in tqdm(scan_ids):
        points, colors, _, inst_labels = torch.load(
            os.path.join(args.pcd_data_dir, '%s.pth' % scan_id)
        )
        if inst_labels is None:
            continue
        num_insts = inst_labels.max()
        outs = []
        for i in range(num_insts + 1):
            inst_mask = inst_labels == i
            inst_points = points[inst_mask]
            if len(inst_points) == 0:
                print(scan_id, i, 'empty bbox')
                outs.append(np.zeros(7, ).astype(np.float32))
            else:
                inst_points_centered = inst_points - inst_points.mean(0)
                cov = inst_points_centered.T @ inst_points_centered
                eigvals, eigvecs = np.linalg.eigh(cov)
                principal_axis = eigvecs[:, -1]
                yaw = np.arctan2(principal_axis[1], principal_axis[0])
                bbox_center = inst_points.mean(0)
                bbox_size = inst_points.max(0) - inst_points.min(0)
                outs.append(np.concatenate([bbox_center, bbox_size, [yaw]], 0))
        outs = np.stack(outs, 0).astype(np.float32)

        np.save(os.path.join(args.bbox_out_dir, '%s.npy' % scan_id), outs)


if __name__ == '__main__':
    main()

