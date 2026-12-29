# image_loder_cl.py
import os
import sys
import json
import argparse

# 添加当前目录到 Python 路径，以便导入 utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.image_loader import smart_batch_from_directory

def main():
    parser = argparse.ArgumentParser(description="Generate ComfyUI-compatible image batches from a directory.")
    parser.add_argument("input_dir", help="Input directory containing images")
    parser.add_argument("--max-memory", type=float, default=1024.0, help="Max memory per batch in MB (default: 1024)")
    parser.add_argument("--output", "-o", help="Output JSON file (optional). If not given, print to stdout.")
    parser.add_argument("--list", "-l", action="store_true", help="List each batch's image_paths_json for manual copy-paste")

    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"Error: Directory not found: {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Scanning directory: {args.input_dir}")
    print(f"Max memory per batch: {args.max_memory} MB")
    print("-" * 60)

    try:
        batches = smart_batch_from_directory(
            root_dir=args.input_dir,
            max_memory_mb=args.max_memory
        )
    except Exception as e:
        print(f"Error during batch generation: {e}", file=sys.stderr)
        sys.exit(1)

    if not batches:
        print("No images found.")
        return

    print(f"Generated {len(batches)} batches:\n")

    # 准备输出数据
    output_data = {
        "input_directory": os.path.abspath(args.input_dir),
        "max_memory_mb": args.max_memory,
        "total_batches": len(batches),
        "batches": batches
    }

    if args.list:
        # 人类友好格式：逐行打印每个批次的 JSON 字符串（可直接复制）
        for i, batch in enumerate(batches):
            print(f"--- Batch {i} ({batch['batch_id']}) ---")
            print(batch["image_paths_json"])
            print()
    else:
        # 标准 JSON 输出
        result = json.dumps(output_data, indent=2, ensure_ascii=False)
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(result)
            print(f"Output written to: {args.output}")
        else:
            print(result)

if __name__ == "__main__":
    main()