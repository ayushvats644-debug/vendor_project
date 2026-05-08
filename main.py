from freight_preprocessing import run_eda
from freight_model_evaluation import run_evaluation

def main():
    print("="*50)
    print("RUNNING FREIGHT DATA EXPLORATION (EDA)")
    print("="*50)
    run_eda()
    
    print("\n" + "="*50)
    print("RUNNING FREIGHT MODEL EVALUATION")
    print("="*50)
    run_evaluation()

if __name__ == "__main__":
    main()
