# Pose-Aware Spatial Attention for 3D Referral Expression

## Motivation

在 3D Transformer 的 spatial attention 中加入物体朝向（yaw），形成 Pose-aware Spatial Attention，使 attention 不仅依赖位置，还能感知物体间的相对朝向。帮助模型理解如"门朝北开"、"椅子对着桌子"等涉及朝向的自然语言描述。

## Design

### Data Flow

保持 `obj_locs: [B, N, 6]` (xyz + whl) 不变，新增独立张量 `obj_yaw: [B, N, 1]`：

```
Dataset → ReferIt3DNet.forward(batch) → CMT.forward(..., obj_yaw) → calc_pairwise_locs(..., obj_yaw)
```

### Yaw 数据来源

因当前 AABB 预处理不包含朝向，新增 PCA 主方向估计。

**输出范围**：`yaw ∈ [-π, π]`，由 `np.arctan2` 保证。

**算法**：
1. 计算物体点云中心 `points_centered = inst_points - inst_points.mean(0)`
2. 计算协方差矩阵 `cov = points_centered.T @ points_centered`
3. 特征分解，取最大特征值对应特征向量作为主轴
4. 主轴在 XY 平面投影，`yaw = np.arctan2(principal_axis[1], principal_axis[0])`

**关于对称物体**：PCA 对对称物体（如桌子、圆柱）可能产生 ±π/2 模糊。此问题在 delta_yaw 的 sin/cos 编码下部分缓解（sin/cos 对符号变化敏感），但建议在 ablation 中验证影响。

预处理输出从 6D `[x,y,z,w,h,l]` 扩展为 7D `[x,y,z,w,h,l,yaw]`，存入同一 `.npy` 文件。

### calc_pairwise_locs 改动

当前 5 维：`[d_ij, h_diff/d, d_2d/d, dy/d_2d, dx/d_2d]`

改为 7 维，追加 `sin(delta_yaw)` 和 `cos(delta_yaw)`：

```python
delta_yaw = obj_yaw[:, :, None] - obj_yaw[:, None, :]  # [B, N, N]
yaw_feat = torch.stack([torch.sin(delta_yaw), torch.cos(delta_yaw)], dim=-1)
pairwise_locs = torch.cat([pairwise_locs, yaw_feat], dim=-1)  # [B, N, N, 7]
```

**delta_yaw 范围处理**：`delta_yaw = yaw_i - yaw_j` 自动落在 `[-2π, 2π]` 范围内。sin/cos 编码天然具有周期性，因此不需要额外做 `mod 2π` 归一化。

**向后兼容**：`obj_yaw` 默认为 `None`；实现中使用 `spatial_dim` 判断：

```python
if spatial_dim >= 7 and obj_yaw is not None:
    delta_yaw = obj_yaw[:, :, None] - obj_yaw[:, None, :]
    yaw_feat = torch.stack([torch.sin(delta_yaw), torch.cos(delta_yaw)], dim=-1)
    pairwise_locs = torch.cat([pairwise_locs, yaw_feat], dim=-1)
```

当 `spatial_dim == 5` 或 `obj_yaw is None` 时跳过 yaw 拼接，完全兼容原模型。

### MultiHeadAttentionSpatial

零改动。`cond` 融合模式下 `self.lang_cond_fc = Linear(d_model, n_head * (spatial_dim + 1))`，`spatial_dim` 从 5 → 7 时 weight 自动适配。

### Config 变更

| 配置项 | 旧值 | 新值 |
|--------|------|------|
| `spatial_dim` | 5 | 7 |
| `dim_loc` | 6 | 6（不变） |

通过 `spatial_dim: 5/7` 切换是否启用 Pose-aware。

### 受影响的文件

| 文件 | 改动 |
|------|------|
| `preprocess/scannetv2/precompute_instance_bboxes.py` | 新增 PCA 估计 yaw，bbox 输出 6D → 7D |
| `og3d_src/data/gtlabel_dataset.py` | 加载后拆分 obj_locs(6D) + obj_yaw(1D) |
| `og3d_src/data/gtpcd_dataset.py` | 同上 |
| `og3d_src/data/gtlabelpcd_dataset.py` | 同上 |
| `og3d_src/model/referit3d_net.py` | forward 传递 obj_yaw |
| `og3d_src/model/referit3d_net_mix.py` | 同上 |
| `og3d_src/model/cmt_module.py` | `calc_pairwise_locs` 新增 obj_yaw 参数 |
| config yaml 文件 | `spatial_dim: 5 → 7` |

### Data Augmentation 兼容

数据增强中 `random_rotate` 会旋转物体位置，yaw 也需要跟随旋转，并做 modulo 归一化：

```python
obj_locs[:, :3] = np.matmul(obj_locs[:, :3], rot_matrix.transpose())
obj_yaw[:] = (obj_yaw + theta + np.pi) % (2 * np.pi) - np.pi  # 确保范围 [-π, π]
```

`+ π` 后再 mod 再减 π 将旋转后的 yaw 归一化回 `[-π, π]` 范围，与 PCA 输出范围一致。
