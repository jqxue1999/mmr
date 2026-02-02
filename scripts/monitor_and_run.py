#!/usr/bin/env python3
"""
Monitor 30B generation and automatically start judge evaluation when complete
"""

import time
import json
import subprocess
from datetime import datetime
from pathlib import Path

def count_completed():
    """Count completed conversations in strong_responses.jsonl"""
    try:
        with open('/home/ji757406.ucf/mmr/data/strong_responses.jsonl', 'r') as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0

def check_job_status(job_name_pattern="strong-30b"):
    """Check if generation job is still running"""
    result = subprocess.run(
        ['squeue', '-u', 'ji757406.ucf', '--format=%j', '--noheader'],
        capture_output=True, text=True
    )
    return job_name_pattern in result.stdout

def backup_to_blue(completed_count):
    """Backup current results to blue storage"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    backup_file = f"/blue/qi855292.ucf/ji757406.ucf/mmr_results/strong_responses_30b_{completed_count}_{timestamp}.jsonl"
    subprocess.run([
        'cp',
        '/home/ji757406.ucf/mmr/data/strong_responses.jsonl',
        backup_file
    ])
    print(f"  Backed up to: {backup_file}")

def submit_judge_job():
    """Submit the judge evaluation job"""
    result = subprocess.run(
        ['sbatch', '/home/ji757406.ucf/mmr/scripts/run_judge.slurm'],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        job_id = result.stdout.strip().split()[-1]
        print(f"✅ Judge job submitted! Job ID: {job_id}")
        return job_id
    else:
        print(f"❌ Failed to submit judge job: {result.stderr}")
        return None

def main():
    target_count = 2000
    check_interval = 600  # 10 minutes

    print("="*60)
    print("MMR Monitoring Script - Auto-progression")
    print("="*60)
    print(f"Target: {target_count} conversations")
    print(f"Check interval: {check_interval/60} minutes")
    print("="*60)

    last_backup_count = 0

    while True:
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        completed = count_completed()
        percentage = (completed / target_count) * 100

        print(f"\n[{current_time}] Progress: {completed}/{target_count} ({percentage:.1f}%)")

        # Backup every 500 conversations
        if completed > last_backup_count + 500:
            backup_to_blue(completed)
            last_backup_count = completed

        # Check if generation is complete
        if completed >= target_count:
            print(f"✅ Generation complete! {completed} conversations processed.")

            # Final backup
            backup_to_blue(completed)

            # Wait a moment for file to be fully written
            time.sleep(10)

            # Submit judge job
            print("\nStarting judge evaluation...")
            judge_job_id = submit_judge_job()

            if judge_job_id:
                print(f"\n🎯 Next steps:")
                print(f"  1. Monitor judge job: squeue -j {judge_job_id}")
                print(f"  2. Check logs: tail -f /home/ji757406.ucf/mmr/logs/judge_{judge_job_id}.log")
                print(f"  3. After judge completes, run analysis:")
                print(f"     uv run python scripts/04_analyze_difficulty.py")

            break

        # Check if job is still running
        if not check_job_status():
            print("⚠️  Generation job is no longer running!")
            print(f"   Completed: {completed}/{target_count}")

            # Check for errors in the last responses
            error_count = 0
            with open('/home/ji757406.ucf/mmr/data/strong_responses.jsonl', 'r') as f:
                for line in f:
                    data = json.loads(line)
                    for turn in data['turns']:
                        if turn.get('resp_strong', '').startswith('[ERROR]'):
                            error_count += 1

            print(f"   Errors found: {error_count}")

            if completed >= 1900:  # Close enough
                print("   Close enough to target, proceeding with judge evaluation...")
                judge_job_id = submit_judge_job()
                break
            else:
                print("   Job ended prematurely. Please check logs and restart if needed.")
                break

        # Estimate completion time
        if completed > 0:
            # Get actual runtime
            result = subprocess.run(
                ['squeue', '-u', 'ji757406.ucf', '--format=%M', '--noheader'],
                capture_output=True, text=True
            )
            runtime_str = result.stdout.strip().split('\n')[0] if result.stdout else "0:00"

            try:
                parts = runtime_str.split(':')
                if len(parts) == 2:
                    runtime_mins = int(parts[0]) + int(parts[1])/60
                else:
                    runtime_mins = int(parts[0])*60 + int(parts[1]) + int(parts[2])/60

                rate = completed / runtime_mins
                remaining = (target_count - completed) / rate
                print(f"  Rate: {rate:.1f} convos/min")
                print(f"  ETA: {remaining:.0f} minutes ({remaining/60:.1f} hours)")
            except:
                pass

        # Wait for next check
        print(f"  Next check in {check_interval/60} minutes...")
        time.sleep(check_interval)

if __name__ == "__main__":
    main()