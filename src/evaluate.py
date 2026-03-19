import numpy as np
import joblib
import matplotlib.pyplot as plt  
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
def load_artifacts():
    X_test=np.load("data/X_test.npy")
    y_test=np.load("data/y_test.npy")
    model=joblib.load("models/best_model.pkl")
    return model,X_test,y_test
def print_report(y_test,y_pred):
    print("\n---Classification Report ----")
    print(classification_report(y_test,y_pred,target_names=["no churn","churn"]))
    def print_confusion_matrix(y_test,y_pred):
        tn,fp,fn,tp=confusion_matrix(y_test,y_pred).ravel()
        print("__ confusion matrix___")
        print(f"TN:{tn} FP:{fp}")
        print(f"FN{fn} TP:{tp}")
def plot_roc_auc(y_test,y_probs):
    auc=roc_auc_score(y_test,y_probs)
    fpr,tpr,_=roc_curve(y_test,y_probs)
    plt.figure(figsize=(6,5))
    plt.plot(fpr,tpr,color='darkorange',label=f"AUC={auc:.4f}")
    plt.plot([0,1],[0,1],linestyle="--",color='navy',label='Random')
    plt.xlabel('false positive rate')
    plt.ylabel('true positive rate')
    plt.title('ROC Curve - Customer Churn')
    plt.legend()
    plt.tight_layout()
    plt.savefig("notebooks/roc_curve.png")
    plt.show()
    print(f"\nroc-auc score:{auc:.4f}")
def run_evaluation_pipeline():
    model,X_test,y_test=load_artifacts()
    y_pred=model.predict(X_test)
    y_probs=model.predict_proba(X_test)[:,1]
    print_report(y_test,y_pred)
    plot_roc_auc(y_test,y_probs)
if __name__=="__main__":
    run_evaluation_pipeline()


