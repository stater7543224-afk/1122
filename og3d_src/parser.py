import argparse
import sys
import yaml


def load_parser():
    """创建参数解析器，支持命令行参数和 YAML 配置文件"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML 配置文件路径")
    parser.add_argument('--output_dir', help='输出目录')
    parser.add_argument('--resume_files', nargs='+', help='要恢复的模型权重文件')
    parser.add_argument('--resume_optimizer', default=None, help='要恢复的优化器状态')
    parser.add_argument('--test', default=False, action='store_true', help='测试模式（跳过训练）')
    # 分布式训练参数
    parser.add_argument("--local_rank", type=int, default=-1, help="当前 GPU 的本地 rank")
    parser.add_argument("--node_rank", type=int, default=0, help="当前节点 ID")
    parser.add_argument("--world_size", type=int, default=1, help="所有节点上的 GPU 总数")
    return parser


def parse_with_config(parser):
    """
    解析参数：先读取命令行参数，再加载 YAML 配置文件。
    命令行参数优先级高于配置文件。
    """
    args = parser.parse_args()
    if args.config is not None:
        config_args = yaml.safe_load(open(args.config))
        # 记录哪些参数已经在命令行中指定（不会被配置文件覆盖）
        override_keys = {
            arg[2:].split("=")[0] for arg in sys.argv[1:] if arg.startswith("--")
        }
        for k, v in config_args.items():
            if k not in override_keys:
                setattr(args, k, v)
    del args.config
    return args