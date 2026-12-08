import os
import sys
import time
import argparse
from training.train import training_manager

def main():
    parser = argparse.ArgumentParser(description="Train Musical Instrument Classifier")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    args = parser.parse_args()

    print(f"Starting training: {args.epochs} epochs, batch size {args.batch_size}, lr {args.lr}")
    ok, msg = training_manager.start_training(epochs=args.epochs, lr=args.lr, batch_size=args.batch_size)
    if not ok:
        print(f"Failed to start training: {msg}")
        return

    # Wait for thread and display progress
    while True:
        status = training_manager.get_status()
        print(f"\r[Epoch {status['current_epoch']}/{status['total_epochs']}] Batch {status['current_batch']}/{status['total_batches']} | "
              f"Train Acc: {status['train_acc']}% | Val Acc: {status['val_acc']}% | Loss: {status['current_loss']} | {status['status_message']}", end="", flush=True)

        if not status["is_training"]:
            print("\n" + status["status_message"])
            break
        time.sleep(2)

if __name__ == "__main__":
    main()
