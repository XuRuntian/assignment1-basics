from cs336_basics.training.train import Training

def main():
    train = Training(config_path="cs336_basics/training/training_config.yaml")

    train.train_loop()

if __name__ == "__main__":
    main()
    