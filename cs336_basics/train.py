from cs336_basics.training.train import Training
import logging

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    train = Training(config_path="cs336_basics/training/training_config.yaml")

    train.train_loop()

if __name__ == "__main__":
    main()
    
