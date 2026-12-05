import argparse

def parse_args():    
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=50, help="")
    parser.add_argument("--adapter", choices=("LoDS24", "LoDS", "LoRA", "LoKR", "LoCon"),
                        help="Defaults to LoDS24 for SAM2 Large when no rank is specified")
    parser.add_argument("--rank", type=int, help="Defaults to 24 for LoDS24 and 8 for other adapters")
    parser.add_argument("--model_type", type=str, default="large") # base_plus, large
    parser.add_argument("--dataset", type=str, default="3M") # 3M, 6M, ROSE, Soul
    parser.add_argument("--data_type", type=str, default="sequence") # sequence, single
    parser.add_argument("--label_type", type=str, default="Artery") # FAZ, RV, Artery, Vein
    parser.add_argument("--is_local", type=str, default="Local") # Local, Global
    parser.add_argument("--metrics", type=str, nargs='+', default=["Dice", "Jaccard", "clDice","HD95"])
    parser.add_argument("--pretrained_weight_path", type=str, default="")
    
    parser.add_argument("--model_name", type=str, default="SwinUNETR") # "SwinUNETR", "DiNTS", "SegResNet"
    parser.add_argument("--batch_size", type=int, default=4)

    # sequence
    parser.add_argument("--frame_length", type=int, nargs='+', default=[8]) 
    parser.add_argument("--prompt_frames", type=int, nargs='+', default=[2])
    parser.add_argument("--prompt_num", type=int, nargs='+', default=[2])
    parser.add_argument("--prompt_type", type=str, default="point")

    args = parser.parse_args()
    if args.adapter is None:
        args.adapter = "LoDS24" if args.model_type == "large" and args.rank is None else "LoDS"
    if args.rank is None:
        args.rank = 24 if args.adapter == "LoDS24" else 8
    if args.adapter == "LoDS24" and (args.model_type != "large" or args.rank != 24):
        parser.error("LoDS24 requires --model_type large and --rank 24")
    return args
