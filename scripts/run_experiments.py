"""
批量实验运行脚本
自动化运行所有消融实验
"""
import os
import sys
import subprocess
import json
from datetime import datetime
from typing import List, Dict
import pandas as pd

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# 实验配置
EXPERIMENTS = {
    # 单模态基线
    "text_only_bertweet": {
        "text_encoder": "vinai/bertweet-base",
        "fusion_method": "late",
        "modality_dropout": 1.0,  # 丢弃图像
    },
    "text_only_roberta": {
        "text_encoder": "roberta-base",
        "fusion_method": "late",
        "modality_dropout": 1.0,
    },
    "image_only_vit": {
        "image_encoder": "google/vit-base-patch16-224",
        "fusion_method": "late",
        # 需要特殊处理丢弃文本
    },
    
    # 融合方法对比
    "fusion_late": {
        "fusion_method": "late",
    },
    "fusion_gated": {
        "fusion_method": "gated",
    },
    "fusion_film": {
        "fusion_method": "film",
    },
    "fusion_mlb": {
        "fusion_method": "mlb",
    },
    
    # 预处理对比
    "preprocess_t0": {
        "text_preprocess": "t0",
    },
    "preprocess_t1": {
        "text_preprocess": "t1",
    },
    "preprocess_t2": {
        "text_preprocess": "t2",
    },
    
    # 图像增强对比
    "augment_basic": {
        "image_augment": "basic",
    },
    "augment_strong": {
        "image_augment": "strong",
    },
    
    # Loss 对比
    "loss_ce": {
        "loss_type": "ce",
    },
    "loss_weighted_ce": {
        "loss_type": "weighted_ce",
    },
    "loss_focal": {
        "loss_type": "focal",
    },
    
    # Modality Dropout 对比
    "modality_dropout_0": {
        "modality_dropout": 0.0,
    },
    "modality_dropout_01": {
        "modality_dropout": 0.1,
    },
    "modality_dropout_02": {
        "modality_dropout": 0.2,
    },
    
    # 对齐 Loss 对比
    "align_loss_0": {
        "use_align_loss": False,
    },
    "align_loss_005": {
        "use_align_loss": True,
        "align_lambda": 0.05,
    },
    "align_loss_01": {
        "use_align_loss": True,
        "align_lambda": 0.1,
    },
}


def build_command(experiment_name: str, config: Dict, base_config: str = "configs/base.yaml") -> List[str]:
    """构建训练命令"""
    cmd = [
        "python", "src/train.py",
        "--config", base_config,
        "--experiment_name", experiment_name,
    ]
    
    for key, value in config.items():
        if key == "use_align_loss" and value:
            cmd.append("--use_align_loss")
        elif key != "use_align_loss":
            cmd.extend([f"--{key}", str(value)])
    
    return cmd


def run_experiment(experiment_name: str, config: Dict, dry_run: bool = False) -> Dict:
    """运行单个实验"""
    print(f"\n{'='*60}")
    print(f"Running experiment: {experiment_name}")
    print(f"Config: {config}")
    print(f"{'='*60}")
    
    cmd = build_command(experiment_name, config)
    print(f"Command: {' '.join(cmd)}")
    
    if dry_run:
        return {"status": "dry_run", "experiment": experiment_name}
    
    start_time = datetime.now()
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600 * 2  # 2小时超时
        )
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        if result.returncode == 0:
            print(f"✓ Experiment {experiment_name} completed in {duration:.1f}s")
            return {
                "status": "success",
                "experiment": experiment_name,
                "duration": duration,
                "stdout": result.stdout[-1000:] if result.stdout else ""
            }
        else:
            print(f"✗ Experiment {experiment_name} failed")
            print(f"Error: {result.stderr[-500:]}")
            return {
                "status": "failed",
                "experiment": experiment_name,
                "error": result.stderr[-500:]
            }
    
    except subprocess.TimeoutExpired:
        print(f"✗ Experiment {experiment_name} timed out")
        return {
            "status": "timeout",
            "experiment": experiment_name
        }
    except Exception as e:
        print(f"✗ Experiment {experiment_name} error: {e}")
        return {
            "status": "error",
            "experiment": experiment_name,
            "error": str(e)
        }


def run_all_experiments(experiments: Dict = None, dry_run: bool = False):
    """运行所有实验"""
    if experiments is None:
        experiments = EXPERIMENTS
    
    results = []
    
    for name, config in experiments.items():
        result = run_experiment(name, config, dry_run)
        results.append(result)
    
    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"experiment_results_{timestamp}.json"
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    # 打印总结
    print("\n" + "="*60)
    print("Experiment Summary")
    print("="*60)
    
    success = sum(1 for r in results if r["status"] == "success")
    failed = sum(1 for r in results if r["status"] == "failed")
    timeout = sum(1 for r in results if r["status"] == "timeout")
    
    print(f"Total: {len(results)}")
    print(f"Success: {success}")
    print(f"Failed: {failed}")
    print(f"Timeout: {timeout}")
    print(f"\nResults saved to: {results_file}")
    
    return results


def collect_results(output_dir: str = "outputs") -> pd.DataFrame:
    """收集所有实验结果"""
    results = []
    
    for exp_name in os.listdir(output_dir):
        exp_path = os.path.join(output_dir, exp_name)
        results_file = os.path.join(exp_path, 'results.json')
        
        if os.path.exists(results_file):
            with open(results_file, 'r') as f:
                result = json.load(f)
            
            results.append({
                'experiment': exp_name,
                'val_f1': result.get('best_val_f1', 0),
                'val_acc': result.get('final_val_metrics', {}).get('accuracy', 0),
                **result.get('config', {})
            })
    
    df = pd.DataFrame(results)
    df = df.sort_values('val_f1', ascending=False)
    
    return df


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry_run', action='store_true', help='Print commands without running')
    parser.add_argument('--experiments', nargs='+', help='Specific experiments to run')
    parser.add_argument('--collect', action='store_true', help='Collect results from output dir')
    
    args = parser.parse_args()
    
    if args.collect:
        df = collect_results()
        print(df.to_string())
        df.to_csv('experiment_summary.csv', index=False)
    else:
        if args.experiments:
            experiments = {k: EXPERIMENTS[k] for k in args.experiments if k in EXPERIMENTS}
        else:
            experiments = EXPERIMENTS
        
        run_all_experiments(experiments, args.dry_run)
