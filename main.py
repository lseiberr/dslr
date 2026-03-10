import sys
import os
import time

def main():
    '''

    '''
    #lauch the describe script
    path_train = ""
    path_test = ""
    if len(sys.argv) >= 2:
        if os.path.exists(sys.argv[1]) and os.path.isfile(sys.argv[1]) and sys.argv[1].endswith('.csv') and os.path.getsize(sys.argv[1]) > 0:
            path_train = sys.argv[1]
        else:
            print(f"Train dataset path '{sys.argv[1]}' does not exist or is not a csv or is empty.")
            sys.exit(1)
    if len(sys.argv) == 3:
        if os.path.exists(sys.argv[2]) and os.path.isfile(sys.argv[2]) and sys.argv[1].endswith('.csv') and os.path.getsize(sys.argv[2]) > 0:
            path_test = sys.argv[2]
        else:
            print(f"Test dataset path '{sys.argv[2]}' does not exist or is not a csv or is empty.")
            sys.exit(1)
    if len(sys.argv) > 3:
        print("Usage: python main.py [path_to_train_dataset] [path_to_test_dataset]")
        sys.exit(1)
    print("Launching describe script...")
    os.system(f'python -m visualization.describe {path_train}')
    print("Describe script finished.")
    input("Press Enter to continue to the next step...")
    os.system('cls' if os.name == 'nt' else 'clear')
    print ("Launching histogram script...")
    os.system(f'python -m visualization.histogram {path_train}')
    print("Histogram script finished.")
    input("Press Enter to continue to the next step...")
    os.system('cls' if os.name == 'nt' else 'clear')
    print("Launching scatter plot script...")
    os.system(f'python -m visualization.scatter_plot {path_train}')
    input("Press Enter to continue to the next step...")
    os.system('cls' if os.name == 'nt' else 'clear')
    print("Scatter plot script finished.")
    print("Launching pair plot script...")
    os.system(f'python -m visualization.pair_plot {path_train}')
    input("Press Enter to continue to the next step...")
    os.system('cls' if os.name == 'nt' else 'clear')
    print("Pair plot script finished.")
    print("Launching training script...")
    os.system(f'python -m model.train {path_train}')
    input("Press Enter to continue to the next step...")
    os.system('cls' if os.name == 'nt' else 'clear')
    print("Training script finished.")
    print("Launching evaluate script...")
    os.system(f'python -m model.evaluate {path_train}')
    input("Press Enter to continue to the next step...")
    os.system('cls' if os.name == 'nt' else 'clear')
    print("Evaluating script finished.")
    print("Launching predict script...")
    os.system(f'python -m model.predict {path_test} ')
    print("Predict script finished.")
    print("All tasks completed.")

if __name__ == "__main__":
    main()



