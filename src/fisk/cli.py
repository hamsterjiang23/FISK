"""Commands are inert until explicitly invoked; importing the CLI does not load models."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="fisk")
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("convert-api")
    convert.add_argument("--source", required=True)
    convert.add_argument("--output", required=True)
    convert.add_argument("--seed", type=int, default=42)

    curvature = commands.add_parser("prepare-curvature")
    curvature.add_argument("--model", required=True)
    curvature.add_argument("--data", required=True)
    curvature.add_argument("--output", required=True)
    curvature.add_argument("--rank", type=int, default=128)
    curvature.add_argument("--zero-threshold", type=float, default=1e-12)
    curvature.add_argument("--max-new-tokens", type=int, default=64)
    curvature.add_argument("--code-weight", type=float, default=0.5)
    curvature.add_argument("--seed", type=int, default=42)
    curvature.add_argument("--device", default="cuda:0")

    teacher = commands.add_parser("export-teacher")
    teacher.add_argument("--model", required=True)
    teacher.add_argument("--student", required=True)
    teacher.add_argument("--data", required=True)
    teacher.add_argument("--output", required=True)
    teacher.add_argument("--top-k", type=int, default=64)
    teacher.add_argument("--temperature", type=float, default=1.0)
    teacher.add_argument("--max-length", type=int, default=2048)

    train = commands.add_parser("train")
    train.add_argument("--config", required=True)
    args = parser.parse_args()
    if args.command == "convert-api":
        from fisk.data import convert_api

        convert_api(args.source, args.output, args.seed)
    elif args.command == "prepare-curvature":
        from fisk.curvature import prepare_curvature

        prepare_curvature(
            args.model, args.data, args.output, args.rank, args.zero_threshold,
            args.max_new_tokens, args.seed, args.code_weight, args.device,
        )
    elif args.command == "export-teacher":
        from fisk.teacher import export_teacher

        export_teacher(
            args.model, args.student, args.data, args.output,
            args.top_k, args.temperature, args.max_length,
        )
    else:
        from fisk.config import load_config
        from fisk.runner import Runner

        Runner(load_config(args.config)).run()


if __name__ == "__main__":
    main()
