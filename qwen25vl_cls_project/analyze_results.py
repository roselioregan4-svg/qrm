#!/usr/bin/env python3
"""
详细分析训练结果 - 对比 zero-shot 和 fine-tuned 模型的性能
"""
import json
import csv
from pathlib import Path
from collections import defaultdict
import argparse


def load_predictions(pred_file: Path):
    """加载预测结果"""
    preds = []
    with pred_file.open('r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                preds.append(json.loads(line))
    return preds


def load_ground_truth(test_dir: Path):
    """从测试集目录加载真实标签"""
    gt = {}
    for class_dir in test_dir.iterdir():
        if class_dir.is_dir():
            label = class_dir.name
            for img in class_dir.glob('*'):
                if img.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    gt[str(img)] = label
    return gt


def analyze_per_class(preds, gt):
    """按类别分析准确率"""
    class_stats = defaultdict(lambda: {'total': 0, 'correct': 0})
    
    for pred in preds:
        img_path = pred['image']
        pred_label = pred['pred_label']
        
        # 查找真实标签
        true_label = None
        for gt_path, gt_label in gt.items():
            if Path(gt_path).name == Path(img_path).name:
                true_label = gt_label
                break
        
        if true_label:
            class_stats[true_label]['total'] += 1
            if pred_label == true_label:
                class_stats[true_label]['correct'] += 1
    
    return class_stats


def compare_models(zeroshot_file, finetuned_file, test_dir, output_file):
    """对比 zero-shot 和 fine-tuned 模型"""
    
    print("=" * 80)
    print("模型性能对比分析")
    print("=" * 80)
    
    # 加载数据
    zeroshot_preds = load_predictions(zeroshot_file)
    finetuned_preds = load_predictions(finetuned_file)
    gt = load_ground_truth(test_dir)
    
    # 分析每个类别
    zeroshot_stats = analyze_per_class(zeroshot_preds, gt)
    finetuned_stats = analyze_per_class(finetuned_preds, gt)
    
    # 打印结果
    print("\n📊 各类别准确率对比：\n")
    print(f"{'类别':<40} {'Zero-shot':<15} {'Fine-tuned':<15} {'提升':<10}")
    print("-" * 80)
    
    results = []
    for class_name in sorted(zeroshot_stats.keys()):
        z_total = zeroshot_stats[class_name]['total']
        z_correct = zeroshot_stats[class_name]['correct']
        z_acc = z_correct / z_total if z_total > 0 else 0
        
        f_total = finetuned_stats[class_name]['total']
        f_correct = finetuned_stats[class_name]['correct']
        f_acc = f_correct / f_total if f_total > 0 else 0
        
        improvement = f_acc - z_acc
        
        print(f"{class_name:<40} {z_acc:>6.2%} ({z_correct}/{z_total})"
              f"    {f_acc:>6.2%} ({f_correct}/{f_total})"
              f"    {improvement:>+6.2%}")
        
        results.append({
            'class': class_name,
            'zeroshot_acc': z_acc,
            'zeroshot_correct': z_correct,
            'zeroshot_total': z_total,
            'finetuned_acc': f_acc,
            'finetuned_correct': f_correct,
            'finetuned_total': f_total,
            'improvement': improvement
        })
    
    # 总体统计
    z_total_correct = sum(s['correct'] for s in zeroshot_stats.values())
    z_total_samples = sum(s['total'] for s in zeroshot_stats.values())
    z_overall = z_total_correct / z_total_samples if z_total_samples > 0 else 0
    
    f_total_correct = sum(s['correct'] for s in finetuned_stats.values())
    f_total_samples = sum(s['total'] for s in finetuned_stats.values())
    f_overall = f_total_correct / f_total_samples if f_total_samples > 0 else 0
    
    print("-" * 80)
    print(f"{'总体':<40} {z_overall:>6.2%} ({z_total_correct}/{z_total_samples})"
          f"    {f_overall:>6.2%} ({f_total_correct}/{f_total_samples})"
          f"    {f_overall - z_overall:>+6.2%}")
    
    # 保存详细结果
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'class', 'zeroshot_acc', 'zeroshot_correct', 'zeroshot_total',
            'finetuned_acc', 'finetuned_correct', 'finetuned_total', 'improvement'
        ])
        writer.writeheader()
        writer.writerows(results)
    
    print(f"\n✅ 详细结果已保存到: {output_file}")
    
    # 分析改进和退化
    improved = [r for r in results if r['improvement'] > 0]
    degraded = [r for r in results if r['improvement'] < 0]
    
    if improved:
        print(f"\n✅ 改进的类别 ({len(improved)}):")
        for r in sorted(improved, key=lambda x: x['improvement'], reverse=True):
            print(f"  - {r['class']}: +{r['improvement']:.2%}")
    
    if degraded:
        print(f"\n❌ 退化的类别 ({len(degraded)}):")
        for r in sorted(degraded, key=lambda x: x['improvement']):
            print(f"  - {r['class']}: {r['improvement']:.2%}")


def main():
    parser = argparse.ArgumentParser(description='分析和对比模型性能')
    parser.add_argument('--zeroshot', type=str, required=True, help='Zero-shot 预测结果文件')
    parser.add_argument('--finetuned', type=str, required=True, help='Fine-tuned 预测结果文件')
    parser.add_argument('--test_dir', type=str, required=True, help='测试集目录')
    parser.add_argument('--output', type=str, default='comparison_results.csv', help='输出文件')
    
    args = parser.parse_args()
    
    compare_models(
        Path(args.zeroshot),
        Path(args.finetuned),
        Path(args.test_dir),
        args.output
    )


if __name__ == '__main__':
    main()
