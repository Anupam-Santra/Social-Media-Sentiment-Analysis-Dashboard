# ============================================================
# main.py
# Master Entry Point — Run the Full Pipeline
#
# This file lets you run the entire project with one command.
# Choose which stage you want to run via command-line flags.
#
# Usage:
#   python main.py --all              → Run full pipeline (preprocess → train → evaluate)
#   python main.py --preprocess       → Only preprocess data
#   python main.py --train            → Only train the model
#   python main.py --evaluate         → Only evaluate (model must exist)
#   python main.py --predict          → Run demo predictions
#   python main.py --dashboard        → Launch the Dash dashboard
# ============================================================

import argparse
import sys
import os

# Make sure imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(
        description="Social Media Sentiment Analysis Dashboard — Master Pipeline"
    )
    parser.add_argument("--all",        action="store_true", help="Run full pipeline")
    parser.add_argument("--preprocess", action="store_true", help="Run data preprocessing")
    parser.add_argument("--train",      action="store_true", help="Train the model")
    parser.add_argument("--evaluate",   action="store_true", help="Evaluate the model")
    parser.add_argument("--predict",    action="store_true", help="Run demo predictions")
    parser.add_argument("--dashboard",  action="store_true", help="Launch Dash dashboard")

    args = parser.parse_args()

    # Default: show help if no flag given
    if not any(vars(args).values()):
        parser.print_help()
        print("\n📌 Quick Start:")
        print("  Step 1: python main.py --preprocess")
        print("  Step 2: python main.py --train")
        print("  Step 3: python main.py --evaluate")
        print("  Step 4: python main.py --dashboard")
        return

    # ---- Preprocess ----------------------------------------
    if args.preprocess or args.all:
        print("\n" + "=" * 60)
        print("STAGE 1: DATA PREPROCESSING")
        print("=" * 60)
        from src.preprocess import preprocess
        preprocess(save=True)

    # ---- Train ---------------------------------------------
    if args.train or args.all:
        print("\n" + "=" * 60)
        print("STAGE 2: MODEL TRAINING")
        print("=" * 60)
        from src.train import train
        train()

    # ---- Evaluate ------------------------------------------
    if args.evaluate or args.all:
        print("\n" + "=" * 60)
        print("STAGE 3: EVALUATION & VISUALIZATION")
        print("=" * 60)
        from src.evaluate import evaluate
        evaluate()

    # ---- Predict Demo --------------------------------------
    if args.predict:
        print("\n" + "=" * 60)
        print("DEMO PREDICTIONS")
        print("=" * 60)
        from src.predict import main as predict_main
        predict_main()

    # ---- Dashboard -----------------------------------------
    if args.dashboard:
        print("\n" + "=" * 60)
        print("LAUNCHING DASHBOARD")
        print("=" * 60)
        # Import and run the Dash app
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "dashboard",
            os.path.join(os.path.dirname(__file__), "app", "dashboard.py")
        )
        dash_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dash_module)
        dash_module.app.run(debug=False, host="127.0.0.1", port=8050)


if __name__ == "__main__":
    main()
