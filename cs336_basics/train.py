from cs336_basics.training.train import Training
import logging
import argparse
import shutil
from pathlib import Path
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(description="Train model.")
    parser.add_argument("--config_path", type=Path, default=Path(__file__).resolve().parent / "training" / "training_config.yaml")
    args = parser.parse_args()    
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_dir = Path(__file__).resolve().parent.parent / "output" / run_name

    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_dir / "train.log", encoding="utf-8"),
        ],
    )

    logger = logging.getLogger(__name__)
    logger.info("start training")

    shutil.copy(args.config_path, log_dir / "config.yaml")


    train = Training(config_path=args.config_path)

    train.train_loop()

if __name__ == "__main__":
    main()
    
