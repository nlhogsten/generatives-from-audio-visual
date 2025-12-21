import argparse
import os
from datetime import datetime

from app.runtime import run_visualizer
from app.data.collector import collect_session


def build_parser():
    parser = argparse.ArgumentParser(
        description="Audio-Visual CLI: run visualizer, collect data, and prepare for training."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the interactive visualizer")
    run_p.add_argument("--camera-id", type=int, default=0, help="Camera index (default: 0)")
    run_p.add_argument("--mode", choices=["video", "abstract", "edges"], default=None, help="Start mode")
    run_p.add_argument("--record", action="store_true", help="Start with recording ON")
    run_p.add_argument("--outdir", default="recordings", help="Directory to save recordings")

    col_p = sub.add_parser("collect", help="Collect feature data to CSV for training")
    col_p.add_argument("--duration", type=float, default=30.0, help="Total duration in seconds")
    col_p.add_argument("--interval", type=float, default=1.0, help="Window size in seconds")
    col_p.add_argument("--camera-id", type=int, default=0, help="Camera index (default: 0)")
    col_p.add_argument("--outdir", default="data/sessions", help="Directory to store CSV outputs")

    train_p = sub.add_parser("train", help="Train a simple model from a CSV dataset (optional deps)")
    train_p.add_argument("--csv", required=True, help="Path to CSV dataset produced by 'collect'")
    train_p.add_argument(
        "--targets",
        required=True,
        help="Comma-separated target column names (e.g., param1,param2). For now, pass 'rms' to test.",
    )

    gui_p = sub.add_parser("gui", help="Launch the GUI with sliders, recording, and mode selection")
    gui_p.add_argument("--camera-id", type=int, default=0, help="Camera index (default: 0)")
    gui_p.add_argument("--outdir", default="recordings", help="Directory to save GUI recordings")

    return parser


 


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        run_visualizer(
            camera_id=args.camera_id,
            start_mode=args.mode,
            start_recording=args.record,
            recordings_dir=args.outdir,
        )
    elif args.command == "collect":
        os.makedirs(args.outdir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(args.outdir, f"session_{ts}.csv")
        collect_session(
            output_csv=out_path,
            duration_seconds=args.duration,
            interval_seconds=args.interval,
            camera_id=args.camera_id,
        )
        print(f"Saved dataset to {out_path}")
    elif args.command == "train":
        # Lazy import to keep base runtime light if ML deps aren't installed
        try:
            from app.ml.train_model import train_from_csv
        except Exception as e:
            print("Training dependencies not installed. Please `pip install -r requirements-ml.txt`.")
            raise
        target_cols = [c.strip() for c in args.targets.split(",") if c.strip()]
        model_path = train_from_csv(args.csv, target_cols)
        print(f"Saved model to {model_path}")
    elif args.command == "gui":
        try:
            from PySide6 import QtWidgets
            from app.gui.main_window import MainWindow
        except Exception:
            print("GUI dependencies not installed. Please `pip install PySide6` or add it to requirements.txt.")
            raise
        app = QtWidgets.QApplication([])
        win = MainWindow(camera_id=args.camera_id, recordings_dir=args.outdir)
        win.show()
        app.exec()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
