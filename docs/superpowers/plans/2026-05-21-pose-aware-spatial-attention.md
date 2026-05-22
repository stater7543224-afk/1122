# Pose-Aware Spatial Attention Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add object yaw (orientation) to the 3D Transformer's spatial attention, creating a Pose-aware Spatial Attention that encodes relative orientation between objects.

**Architecture:** Extend the preprocessing pipeline to estimate yaw via PCA on instance point clouds, split the 7D location data into `obj_locs(6D)` + `obj_yaw(1D)` at the dataset level, and augment `calc_pairwise_locs` in CMT to produce 7D (was 5D) pairwise spatial features including `sin(delta_yaw), cos(delta_yaw)`. The attention fusion module (`MultiHeadAttentionSpatial`) needs zero code changes — the `cond` fusion mode's `Linear(d_model, n_head * (spatial_dim+1))` adapts automatically.

**Tech Stack:** PyTorch, NumPy, PCA via `np.linalg.eigh`, ScanNet 3D scene data.

---

### Task 1: Add PCA yaw estimation in preprocessing

**Files:**
- Modify: `preprocess/scannetv2/precompute_instance_bboxes.py:31-43`

This task extends the bbox preprocessing to compute yaw from instance point clouds via PCA, changing the output from 6D `[x,y,z,w,h,l]` to 7D `[x,y,z,w,h,l,yaw]`.

- [ ] **Step 1: Add PCA yaw computation and extend output dim**

Replace the loop body (lines 37-40) to compute PCA-based yaw and output 7D:

```python
# old (lines 37-40):
#     bbox_center = inst_points.mean(0)
#     bbox_size = inst_points.max(0) - inst_points.min(0)
#     outs.append(np.concatenate([bbox_center, bbox_size], 0))

# new:
inst_points_centered = inst_points - inst_points.mean(0)
cov = inst_points_centered.T @ inst_points_centered
eigvals, eigvecs = np.linalg.eigh(cov)
principal_axis = eigvecs[:, -1]  # largest eigenvalue eigenvector
yaw = np.arctan2(principal_axis[1], principal_axis[0])  # [-π, π]
bbox_center = inst_points.mean(0)
bbox_size = inst_points.max(0) - inst_points.min(0)
outs.append(np.concatenate([bbox_center, bbox_size, [yaw]], 0))
```

Also update the dimension comment and the zeros fallback (line 36):

```python
# line 36: pad empty instances with 7 zeros
outs.append(np.zeros(7, ).astype(np.float32))
```

- [ ] **Step 2: Verify the preprocessing script runs**

Run: `python preprocess/scannetv2/precompute_instance_bboxes.py --help`
Expected: help text, no import errors.

---

### Task 2: Split obj_locs/obj_yaw in GTLabelDataset

**Files:**
- Modify: `og3d_src/data/gtlabel_dataset.py:64-74` (load comment)
- Modify: `og3d_src/data/gtlabel_dataset.py:132-138` (rotation augmentation)
- Modify: `og3d_src/data/gtlabel_dataset.py:196-209` (output dict)
- Modify: `og3d_src/data/gtlabel_dataset.py:213-237` (collate fn)

This task splits the 7D `inst_locs` into `obj_locs(6D)` + `obj_yaw(1D)` at load time, handles backward compatibility with old 6D files, applies rotation augmentation to yaw, and passes `obj_yaw` through the batch pipeline.

- [ ] **Step 1: Update __init__ — split loaded locs into locs + yaw**

After the existing load at line 72, add yaw split:

```python
# In __init__, after line 72:
self.scans[scan_id] = {
    'inst_labels': inst_labels,
    'inst_locs': inst_locs[:, :6],        # (n_obj, 6) center xyz, whl
    'inst_yaw': inst_locs[:, 6:7],        # (n_obj, 1) yaw [-π, π], or 0 if 6D
}
```

Handle backward compatibility — if saved file is 6D (old format), pad yaw with zeros:

```python
inst_locs = np.load(os.path.join(scan_dir, 'instance_id_to_loc', '%s.npy' % scan_id))
if inst_locs.shape[1] == 6:
    inst_locs = np.concatenate([inst_locs, np.zeros((inst_locs.shape[0], 1))], axis=1)
```

Do the same for the `gt_scan_dir` block (lines 77-92).

- [ ] **Step 2: Update _get_obj_inputs — add yaw rotation**

In `_get_obj_inputs`, add `obj_yaw` parameter and apply rotation:

```python
def _get_obj_inputs(self, obj_labels, obj_locs, obj_colors, obj_ids, tgt_obj_idx, theta=None, obj_yaw=None):
    # ... existing selection logic unchanged ...
    
    # At line 132-138, after rotation, also rotate yaw:
    if (theta is not None) and (theta != 0):
        rot_matrix = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ], dtype=np.float32)
        obj_locs[:, :3] = np.matmul(obj_locs[:, :3], rot_matrix.transpose())
        if obj_yaw is not None:
            obj_yaw = (obj_yaw + theta + np.pi) % (2 * np.pi) - np.pi  # normalize to [-π, π]
    
    return obj_labels, obj_locs, obj_colors, obj_ids, tgt_obj_idx, obj_yaw
```

The `obj_yaw` in the returned tuple must be unwrapped if it's a 0-d array:

```python
# At the return, if obj_yaw is a 0-d array (single scalar from empty filter), wrap it
if isinstance(obj_yaw, np.ndarray) and obj_yaw.ndim == 0:
    obj_yaw = np.array([obj_yaw])
```

- [ ] **Step 3: Update __getitem__ — pass obj_yaw through the pipeline**

In `__getitem__`, add yaw to the scene data dict usage:

```python
# After line 154-163 (or equivalently 155-174), add yaw loading:
obj_labels = self.scans[scan_id]['inst_labels']
obj_locs = self.scans[scan_id]['inst_locs']
obj_yaw = self.scans[scan_id]['inst_yaw']  # NEW
obj_colors = self.scans[scan_id]['inst_colors']
```

Same for the gt_scan_dir alternative (lines 158-162):

```python
obj_labels = self.scans[scan_id]['gt_inst_labels']
obj_locs = self.scans[scan_id]['gt_inst_locs']
obj_yaw = self.scans[scan_id]['gt_inst_yaw']  # NEW
obj_colors = self.scans[scan_id]['gt_inst_colors']
```

Add yaw to the index filter for background removal (around line 168-173):

```python
if not self.keep_background:
    selected_obj_idxs = [i for i, obj_label in enumerate(obj_labels)
                         if obj_label not in ['wall', 'floor', 'ceiling']]
    tgt_obj_idx = selected_obj_idxs.index(tgt_obj_idx)
    obj_labels = [obj_labels[i] for i in selected_obj_idxs]
    obj_locs = obj_locs[selected_obj_idxs]
    obj_yaw = obj_yaw[selected_obj_idxs]  # NEW
    obj_colors = [obj_colors[i] for i in selected_obj_idxs]
    obj_ids = [obj_ids[i] for i in selected_obj_idxs]
```

Update the `_get_obj_inputs` call (lines 182-186) to pass yaw:

```python
aug_obj_labels, aug_obj_locs, aug_obj_colors, aug_obj_ids, aug_tgt_obj_idx, aug_obj_yaw = \
    self._get_obj_inputs(
        obj_labels, obj_locs, obj_colors, obj_ids, tgt_obj_idx,
        theta=theta, obj_yaw=obj_yaw
    )
```

Add `obj_yaw` to the output dict (around lines 196-209):

```python
outs = {
    # ... existing keys ...
    'obj_locs': aug_obj_locs,
    'obj_yaw': aug_obj_yaw,          # NEW: [N, 1] or scalar
    # ... existing keys ...
}
```

- [ ] **Step 4: Update gtlabel_collate_fn — batch obj_yaw**

In the collate function, add `obj_yaw` batching. `obj_yaw` is per-object so it needs padding like `obj_locs`:

```python
# After line 227 (obj_locs padding):
outs['obj_yaw'] = pad_tensors(outs['obj_yaw'], lens=outs['obj_lens'], pad=0)
```

Handle the case where `obj_yaw` might be a scalar (single object, no filter):

```python
# Before pad_tensors, ensure consistent shape:
for i in range(len(outs['obj_yaw'])):
    if isinstance(outs['obj_yaw'][i], (int, float, np.integer, np.floating)):
        outs['obj_yaw'][i] = torch.tensor([[outs['obj_yaw'][i]]])
    elif isinstance(outs['obj_yaw'][i], np.ndarray):
        outs['obj_yaw'][i] = torch.from_numpy(outs['obj_yaw'][i]).float()
    if outs['obj_yaw'][i].dim() == 1:
        outs['obj_yaw'][i] = outs['obj_yaw'][i].unsqueeze(-1)
```

---

### Task 3: Split obj_locs/obj_yaw in GTPcdDataset

**Files:**
- Modify: `og3d_src/data/gtpcd_dataset.py:69-129` (`_get_obj_inputs`)
- Modify: `og3d_src/data/gtpcd_dataset.py:131-188` (`__getitem__`)
- Modify: `og3d_src/data/gtpcd_dataset.py:191-212` (collate fn)

- [ ] **Step 1: Update _get_obj_inputs — add yaw computation from pcd + rotation**

`GTPcdDataset._get_obj_inputs` computes `obj_locs` on-the-fly from point clouds (no precomputed locs). Add yaw estimation here and handle rotation:

```python
def _get_obj_inputs(self, obj_pcds, obj_colors, obj_labels, obj_ids, tgt_obj_idx, theta=None):
    # ... existing selection logic unchanged (lines 77-94) ...
    
    if (theta is not None) and (theta != 0):
        rot_matrix = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ], dtype=np.float32)
    else:
        rot_matrix = None

    obj_fts, obj_locs, obj_yaw = [], [], []  # ADD obj_yaw list
    for obj_pcd in obj_pcds:
        if rot_matrix is not None:
            obj_pcd[:, :3] = np.matmul(obj_pcd[:, :3], rot_matrix.transpose())
        obj_center = obj_pcd[:, :3].mean(0)
        obj_size = obj_pcd[:, :3].max(0) - obj_pcd[:, :3].min(0)
        obj_locs.append(np.concatenate([obj_center, obj_size], 0))
        
        # --- NEW: PCA yaw estimation ---
        pcd_centered = obj_pcd[:, :3] - obj_center
        cov = pcd_centered.T @ pcd_centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal_axis = eigvecs[:, -1]
        yaw = np.arctan2(principal_axis[1], principal_axis[0])
        obj_yaw.append(yaw)
        # --- END NEW ---
        
        # ... existing point sampling unchanged ...
    
    obj_fts = np.stack(obj_fts, 0)
    obj_locs = np.array(obj_locs)
    obj_yaw = np.array(obj_yaw)[:, None]  # [N, 1]
    obj_colors = np.array(obj_colors)
    return obj_fts, obj_locs, obj_colors, obj_labels, obj_ids, tgt_obj_idx, obj_yaw  # ADD obj_yaw
```

- [ ] **Step 2: Update __getitem__ — extract obj_yaw from return tuple**

```python
# Replace line 163-167 (the unpacking):
aug_obj_fts, aug_obj_locs, aug_obj_gmm_colors, aug_obj_labels, \
    aug_obj_ids, aug_tgt_obj_idx, aug_obj_yaw = self._get_obj_inputs(
        obj_pcds, obj_gmm_colors, obj_labels, obj_ids, tgt_obj_idx,
        theta=theta
    )

# Add to output dict (after line 180):
outs['obj_yaw'] = torch.from_numpy(aug_obj_yaw).float()  # NEW
```

- [ ] **Step 3: Update gtpcd_collate_fn — pad obj_yaw**

```python
# After line 202 (obj_locs padding):
outs['obj_yaw'] = pad_tensors(outs['obj_yaw'], lens=outs['obj_lens'], pad=0)
```

---

### Task 4: Split obj_locs/obj_yaw in GTLabelPcdDataset

**Files:**
- Modify: `og3d_src/data/gtlabelpcd_dataset.py:85-137` (`_get_obj_inputs`)
- Modify: `og3d_src/data/gtlabelpcd_dataset.py:139-208` (`__getitem__`)
- Modify: `og3d_src/data/gtlabelpcd_dataset.py:211-233` (collate fn)

- [ ] **Step 1: Update _get_obj_inputs — add yaw computation**

Same change as GTPcdDataset Task 3 Step 1 — add PCA yaw in the loop and append `obj_yaw` to the return tuple.

```python
# In the obj_pcd loop (lines 115-132), after obj_size computation:
obj_locs.append(np.concatenate([obj_center, obj_size], 0))

# --- NEW: PCA yaw estimation ---
pcd_centered = obj_pcd[:, :3] - obj_center
cov = pcd_centered.T @ pcd_centered
eigvals, eigvecs = np.linalg.eigh(cov)
principal_axis = eigvecs[:, -1]
yaw = np.arctan2(principal_axis[1], principal_axis[0])
obj_yaw.append(yaw)
# --- END NEW ---

# At the return, add obj_yaw:
obj_yaw = np.array(obj_yaw)[:, None]  # [N, 1]
return obj_fts, obj_locs, obj_colors, obj_labels, obj_ids, tgt_obj_idx, obj_yaw
```

- [ ] **Step 2: Update __getitem__ — extract obj_yaw**

```python
# Replace line 177-181 unpacking:
aug_obj_fts, aug_obj_locs, aug_obj_gmm_colors, aug_obj_labels, \
    aug_obj_ids, aug_tgt_obj_idx, aug_obj_yaw = self._get_obj_inputs(
        obj_pcds, obj_gmm_colors, obj_labels, obj_ids, tgt_obj_idx,
        theta=theta
    )

# Add to output dict (around line 193-207):
outs['obj_yaw'] = torch.from_numpy(aug_obj_yaw).float()
```

- [ ] **Step 3: Update gtlabelpcd_collate_fn — pad obj_yaw**

```python
# After line 223 (obj_locs padding):
outs['obj_yaw'] = pad_tensors(outs['obj_yaw'], lens=outs['obj_lens'], pad=0)
```

---

### Task 5: Core model — add yaw feature to calc_pairwise_locs

**Files:**
- Modify: `og3d_src/model/cmt_module.py:289-348` (`calc_pairwise_locs`)
- Modify: `og3d_src/model/cmt_module.py:349-405` (`forward`)

- [ ] **Step 1: Update calc_pairwise_locs signature and body**

Add `obj_yaw` parameter. After the existing 5D feature construction, conditionally append yaw features when `spatial_dim >= 7`:

```python
def calc_pairwise_locs(self, obj_centers, obj_whls, eps=1e-10, pairwise_rel_type='center', obj_yaw=None):
    """
    Returns (batch, n_objs, n_objs, spatial_dim) tensor.
    When obj_yaw is provided and spatial_dim >= 7, includes sin(delta_yaw), cos(delta_yaw).
    """
    # ... existing pairwise_locs computation unchanged (lines 300-347) ...
    # At the end, after the pairwise_rel_type blocks and spatial_dim 4 check:

    # --- NEW: Append yaw features ---
    if self.config.spatial_dim >= 7 and obj_yaw is not None:
        # obj_yaw: [B, N, 1]
        yaw_i = obj_yaw[:, :, None, :]   # [B, N, 1, 1]
        yaw_j = obj_yaw[:, None, :, :]   # [B, 1, N, 1]
        delta_yaw = yaw_i - yaw_j         # [B, N, N, 1]
        yaw_feat = torch.cat([torch.sin(delta_yaw), torch.cos(delta_yaw)], dim=-1)  # [B, N, N, 2]
        pairwise_locs = torch.cat([pairwise_locs, yaw_feat], dim=-1)  # [B, N, N, 7]
    # --- END NEW ---

    return pairwise_locs
```

- [ ] **Step 2: Update CMT.forward signature and call site**

Add `obj_yaw=None` parameter to `CMT.forward` and pass it to `calc_pairwise_locs`:

```python
def forward(
    self, txt_embeds, txt_masks, obj_embeds, obj_locs, obj_masks,
    output_attentions=False, output_hidden_states=False,
    obj_yaw=None,  # NEW
):
    if self.config.spatial_dec:
        pairwise_locs = self.calc_pairwise_locs(
            obj_locs[:, :, :3], obj_locs[:, :, 3:],
            pairwise_rel_type=self.config.pairwise_rel_type,
            obj_yaw=obj_yaw,  # NEW
        )
    # ... rest unchanged ...
```

---

### Task 6: Integration — referit3d_net.py

**Files:**
- Modify: `og3d_src/model/referit3d_net.py:133-168` (`forward`)

- [ ] **Step 1: Pass obj_yaw from batch to mm_encoder**

In `ReferIt3DNet.forward`, add `obj_yaw` to the `mm_encoder` call:

```python
# Line 163-168, replace:
out_embeds = self.mm_encoder(
    txt_embeds, batch['txt_masks'],
    obj_embeds, batch['obj_locs'], batch['obj_masks'],
    output_attentions=output_attentions,
    output_hidden_states=output_hidden_states,
    obj_yaw=batch.get('obj_yaw', None),  # NEW: defaults to None if not present
)
```

---

### Task 7: Integration — referit3d_net_mix.py

**Files:**
- Modify: `og3d_src/model/referit3d_net_mix.py:70-77` (teacher batch dict)

- [ ] **Step 1: Add obj_yaw to teacher batch dict and student forward**

In `ReferIt3DNetMix.forward`, add `obj_yaw` to the teacher batch (line 70-77) — the student gets it from the full `batch` already:

```python
batch_teacher = {
    'obj_fts': batch['obj_gt_fts'],
    'obj_colors': batch['obj_colors'],
    'obj_locs': batch['obj_locs'],
    'obj_yaw': batch['obj_yaw'],          # NEW
    'obj_masks': batch['obj_masks'],
    'txt_ids': batch['txt_ids'],
    'txt_masks': batch['txt_masks']
}
```

---

### Task 8: Update config files

**Files:**
- Modify: `og3d_src/configs/nr3d_gtlabel_model.yaml:45` (`spatial_dim: 5 → 7`)
- Modify: `og3d_src/configs/nr3d_gtpcd_model.yaml:48` (same)
- Modify: `og3d_src/configs/sr3d_gtlabel_model.yaml:45` (same)
- Modify: `og3d_src/configs/scanrefer_gtlabel_model.yaml:45` (same)
- Modify: `og3d_src/configs/nr3d_gtlabelpcd_mix_model.yaml:55` (same)
- Modify: `og3d_src/configs/sr3d_gtlabelpcd_mix_model.yaml:55` (same)
- Modify: `og3d_src/configs/scanrefer_gtlabelpcd_mix_model.yaml:55` (same)

- [ ] **Step 1: Change spatial_dim: 5 to spatial_dim: 7 in all configs**

For each config file, replace `spatial_dim: 5` with `spatial_dim: 7`:

```yaml
    spatial_dim: 7  # 5 (no yaw), 7 (with yaw)
```

The comment makes it clear that `5` is the backward-compatible option.

---

### Dependency Order

Tasks should be implemented in this order:
1. **Task 5** (core model) — can be tested independently, no data dependency
2. **Task 2** (GTLabelDataset) — foundational dataset, others extend it
3. **Task 3** (GTPcdDataset) — extends GTLabelDataset
4. **Task 4** (GTLabelPcdDataset) — extends GTLabelDataset
5. **Task 6** (referit3d_net) — integration, depends on dataset + model changes
6. **Task 7** (referit3d_net_mix) — depends on Task 6
7. **Task 1** (preprocessing) — independent, can run anytime
8. **Task 8** (configs) — final step after everything is verified
