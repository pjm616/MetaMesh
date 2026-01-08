from __future__ import annotations

import argparse
import json
from typing import Any, Dict

from . import meta_mesh_train_and_test


def _parse_override(value: str) -> Any:
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _collect_overrides(pairs: list[str]) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"无效的覆盖参数格式: '{pair}'，应为 key=value")
        key, raw = pair.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"覆盖参数 key 不能为空: '{pair}'")
        overrides[key] = _parse_override(raw.strip())
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m meta_mesh_agent",
        description="Meta Mesh Agent 统一入口，可选择执行训练与/或测试。",
    )
    parser.add_argument("--train", action="store_true", help="执行训练阶段")
    parser.add_argument(
        "--test",
        action="store_true",
        help="执行测试阶段，如果省略则默认不执行",
    )
    parser.add_argument(
        "--base-path",
        type=str,
        default="",
        help="基础路径前缀，用于在不同运行环境下定位数据与日志目录",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="运行设备，例如 'cpu' 或 'cuda:0'，默认自动检测",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="可选模型权重路径，相对 base_path 解析",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="key=value",
        help="覆盖 MetaMeshConfig 字段，可重复指定",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式打印完整结果，便于管道消费",
    )

    args = parser.parse_args()

    train_flag = bool(args.train)
    test_flag = bool(args.test)
    if not train_flag and not test_flag:
        print("提示: 未开启 --train 或 --test，将以 dry-run 模式仅初始化配置。")

    try:
        overrides = _collect_overrides(args.override)
    except ValueError as exc:
        parser.error(str(exc))
        return

    result = meta_mesh_train_and_test(
        train=train_flag,
        test=test_flag,
        base_path=args.base_path or None,
        device=args.device or None,
        checkpoint=args.checkpoint or None,
        config_overrides=overrides or None,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        train_msg = result.get("train_result")
        eval_msg = result.get("evaluate_result")
        print("=== Meta Mesh Agent 结果 ===")
        if train_msg:
            print(f"训练: {train_msg}")
        if eval_msg:
            print(f"测试: {eval_msg}")
        extra = result.get("extra_info", {})
        if extra:
            print("附加信息:")
            print(json.dumps(extra, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
