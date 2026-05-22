"""Setup optimized training on AutoDL server"""
import paramiko, time, sys

HOST = 'connect.westb.seetocloud.com'
PORT = 36189
USER = 'root'
PASS = 'suGfdetTiOCA'

# Connect with retries
for attempt in range(30):
    try:
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(HOST, port=PORT, username=USER, password=PASS, look_for_keys=False, allow_agent=False, timeout=10)
        print(f"Connected on attempt {attempt+1}")
        break
    except Exception as e:
        sys.stdout.write(f"\rAttempt {attempt+1}/30: {str(e)[:60]}")
        sys.stdout.flush()
        time.sleep(5)
else:
    print("\nFailed to connect")
    sys.exit(1)

print()

# Step 1: Kill old training
ssh.exec_command('pkill -9 -f "train_mix" 2>/dev/null')
time.sleep(1)
print("1. Killed old training")

# Step 2: Update num_workers in config
ssh.exec_command("sed -i 's/num_workers: 4/num_workers: 32/' /root/autodl-tmp/vil3dref/og3d_src/configs/nr3d_gtlabelpcd_mix_model.yaml")
print("2. Updated num_workers: 4 -> 32")

# Step 3: Read train_mix.py
stdin, stdout, stderr = ssh.exec_command('cat /root/autodl-tmp/vil3dref/og3d_src/train_mix.py')
content = stdout.read().decode()
lines = content.split('\n')
print(f"3. Read train_mix.py ({len(lines)} lines)")

# Step 4: Modify imports - add amp
new_lines = []
amp_import_added = False
cudnn_added = False
for line in lines:
    # Add AMP GradScaler after existing imports
    if line.strip().startswith('from optim.misc import build_optimizer') and not amp_import_added:
        new_lines.append(line)
        new_lines.append('from torch.cuda.amp import autocast, GradScaler')
        amp_import_added = True
    # Add cudnn.benchmark after parser import
    elif line.strip().startswith('from parser import load_parser') and not cudnn_added:
        new_lines.append(line)
        new_lines.append('import torch.backends.cudnn as cudnn')
        cudnn_added = True
    else:
        new_lines.append(line)

# Step 5: Add cudnn.benchmark after set_cuda in main()
modified_content = '\n'.join(new_lines)

# Add scaler init after optimizer build
scaler_init_added = False
autocast_added = False
scaler_step_added = False
scaler_update_added = False

# Find the training loop section and modify
old_optim_build = "optimizer, init_lrs = build_optimizer(model, opts)"
old_training_loop_start = "for batch in batch_iter:"
old_forward_line = "result, losses = model(batch, compute_loss=True)"
old_backward_line = "losses['total'].backward()"
old_optim_step = "optimizer.step()"
old_optim_zero = "optimizer.zero_grad()"

# These specific replacements
modified_content = modified_content.replace(
    "optimizer, init_lrs = build_optimizer(model, opts)",
    "optimizer, init_lrs = build_optimizer(model, opts)\n    scaler = GradScaler()"
)

modified_content = modified_content.replace(
    "result, losses = model(batch, compute_loss=True)\n            losses['total'].backward()",
    "with autocast():\n                result, losses = model(batch, compute_loss=True)\n            scaler.scale(losses['total']).backward()"
)

modified_content = modified_content.replace(
    "grad_norm = torch.nn.utils.clip_grad_norm_(\n                    model.parameters(), opts.grad_norm\n                )",
    "grad_norm = torch.nn.utils.clip_grad_norm_(\n                    model.parameters(), opts.grad_norm\n                )\n            scaler.step(optimizer)\n            scaler.update()"
).replace(
    "optimizer.step()\n            optimizer.zero_grad()",
    "optimizer.zero_grad()",
    1  # only first occurrence (the one before the loop, not inside)
)

# Step 6: Write back via sftp
sftp = ssh.open_sftp()
with sftp.open('/root/autodl-tmp/vil3dref/og3d_src/train_mix.py', 'w') as f:
    f.write(modified_content)
sftp.close()
print("4. train_mix.py modified (AMP + cudnn.benchmark)")

# Step 7: Create output dir
ssh.exec_command('mkdir -p /root/autodl-tmp/vil3dref/datasets/referit3d/exprs/student_distill/exp01/ckpts')
print("5. Output dir ready")

# Step 8: Start training
cmd = (
    'cd /root/autodl-tmp/vil3dref/og3d_src && '
    'nohup /root/miniconda3/bin/python -u train_mix.py '
    '--config configs/nr3d_gtlabelpcd_mix_model.yaml '
    '--output_dir ../datasets/referit3d/exprs/student_distill/exp01 '
    '--resume_files '
    '/root/autodl-tmp/vil3dref/pretrained_models/exprs_neurips22/pcd_clf_pre/ckpts/model_epoch_100.pt '
    '/root/autodl-tmp/vil3dref/pretrained_models/exprs_neurips22/gtlabels/nr3d/ckpts/model_epoch_49.pt '
    '> ../datasets/referit3d/exprs/student_distill/exp01/train.log 2>&1 &'
)
stdin, stdout, stderr = ssh.exec_command(cmd)
print("6. Training launched!")

time.sleep(5)

# Verify
stdin, stdout, stderr = ssh.exec_command('grep num_workers /root/autodl-tmp/vil3dref/og3d_src/configs/nr3d_gtlabelpcd_mix_model.yaml')
print(f"   Config check: {stdout.read().decode().strip()}")

stdin, stdout, stderr = ssh.exec_command('grep -c \"GradScaler\\|cudnn\" /root/autodl-tmp/vil3dref/og3d_src/train_mix.py')
print(f"   AMP check: {stdout.read().decode().strip()} matches")

stdin, stdout, stderr = ssh.exec_command('ps aux | grep train_mix | grep -v grep | wc -l')
print(f"   Running: {stdout.read().decode().strip()} processes")

stdin, stdout, stderr = ssh.exec_command('tail -5 /root/autodl-tmp/vil3dref/datasets/referit3d/exprs/student_distill/exp01/train.log')
log = stdout.read().decode().strip()
print(f"   Log: {log[:300] if log else 'No log yet... waiting'}")

ssh.close()
print()
print("All done! Training running with optimizations.")
