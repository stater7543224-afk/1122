"""ViL3DRel Training Monitor - Real-time progress display"""
import paramiko, time, sys, re, os

HOST = 'connect.westb.seetacloud.com'
PORT = 36189
USER = 'root'
PASS = 'suGfdetTiOCA'
LOG_PATH = '/root/autodl-tmp/vil3dref/datasets/referit3d/exprs/student_distill/exp01/train.log'

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, port=PORT, username=USER, password=PASS, look_for_keys=False, allow_agent=False)

print("=" * 65)
print("  ViL3DRel Student Distillation Training Monitor")
print("  RTX 4080 SUPER | NR3D | 100 epochs | batch_size=64")
print("=" * 65)
print()

prev_epoch = -1
val_history = []

while True:
    try:
        # Fetch tail of log
        stdin, stdout, stderr = ssh.exec_command('tail -5 ' + LOG_PATH)
        log_data = stdout.read().decode()

        # Parse epoch training line
        ep_match = re.search(r'Epoch (\d+), lr: ([\d.e-]+).*?loss/og3d: ([\d.]+),.*?loss/total: ([\d.]+)', log_data)
        epoch_str = ep_match.group(1) if ep_match else "?"
        lr_str = ep_match.group(2) if ep_match else "?"
        loss_str = ep_match.group(3) if ep_match else "?"
        total_str = ep_match.group(4) if ep_match else "?"

        # Parse validation accuracy from latest acc/og3d line
        stdin2, stdout2, stderr2 = ssh.exec_command('grep "acc/og3d:" ' + LOG_PATH + ' | tail -1')
        val_line = stdout2.read().decode().strip()
        acc_match = re.search(r'acc/og3d: ([\d.]+)', val_line)
        acc_val = acc_match.group(1) if acc_match else "?"
        acc_pct = float(acc_val) * 100 if acc_val != "?" else 0

        if acc_val != "?":
            ep_num = int(epoch_str) if epoch_str != "?" else 0
            if ep_num not in [v[0] for v in val_history] and ep_num > 0:
                val_history.append((ep_num, acc_pct))

        # Parse progress bar
        prog_match = re.search(r'(\d+)%\|.*?(\d+)/(\d+).*?<([^,]+)', log_data)
        if prog_match:
            pct = prog_match.group(1)
            batch = prog_match.group(2)
            total = prog_match.group(3)
            eta = prog_match.group(4)
            prog_str = f"Batch [{batch}/{total}] {pct}%  ETA: {eta}"
        else:
            prog_str = "Validating..." if "validation" in log_data else "Waiting..."

        # How many training processes
        stdin3, stdout3, stderr3 = ssh.exec_command('ps aux | grep "python.*train_mix" | grep -v grep | wc -l')
        running = stdout3.read().decode().strip()

        # Display
        os.system('cls' if os.name == 'nt' else 'clear')

        print("=" * 65)
        print("  ViL3DRel Student Distillation Training Monitor")
        print("  RTX 4080 SUPER | NR3D | 100 epochs | batch_size=64")
        print("=" * 65)
        print()

        print(f"  Epoch:        {epoch_str} / 100")
        print(f"  Train Loss:   {loss_str}  (total: {total_str})")
        print(f"  LR:           {lr_str}")
        print(f"  Progress:     {prog_str}")
        print(f"  Process:      {'RUNNING' if running != '0' else 'STOPPED'}")
        print()
        print(f"  Latest acc/og3d:  {acc_pct:.2f}%")

        if val_history:
            print()
            print("  Validation History:")
            for ep, acc in sorted(val_history):
                bar = "█" * int(acc / 2)
                print(f"    Epoch {ep:2d}:  {acc:.2f}%  {bar}")

        print()

        # Estimate final
        if val_history:
            best_acc = max(v[1] for v in val_history)
            print(f"  Best so far: {best_acc:.2f}%  (target: ~64%)")
            remaining = 100 - (int(epoch_str) if epoch_str != "?" else 0)
            print(f"  Remaining: ~{remaining * 8} min ({remaining * 8 // 60}h {remaining * 8 % 60}m)")

        print()
        print("  Last updated: " + time.strftime("%H:%M:%S"))
        print("  Ctrl+C to stop monitoring")

    except Exception as e:
        print(f"\n  Error: {e}")

    time.sleep(15)
