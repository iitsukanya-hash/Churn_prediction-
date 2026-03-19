import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
def load_data():
    X_train=np.load('data/X_train.npy')
    X_test=np.load('data/X_test.npy')
    y_train=np.load('data/y_train.npy')
    y_test=np.load('data/y_test.npy')
    return X_train,X_test,y_train,y_test
def get_models():
    return {
        'Logistic Regression' : LogisticRegression(max_iter=1000,random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100,random_state=42),
        'XGBoost':XGBClassifier(n_estimators=100,eval_metric='logloss',random_state=42)
        
    }
def train_and_select(X_train,X_test,y_train,y_test):
    models=get_models()
    best_score=0
    best_model=None
    best_name=''
    for name, model in models.items():
        model.fit(X_train,y_train)
        y_probs=model.predict_proba(X_test)[:,1]
        score=roc_auc_score(y_test,y_probs)
        print(f"{name:<22} AUC: {score:.4f}")
        if score>best_score:
            best_score=score
            best_model=model
            best_name=name
    print(f"\nbest modle: {best_name} (AUC ={best_score:.4f})")
    return best_model

def save_model(model):
    joblib.dump(model,'models/best_model.pkl')
    print('model saved---modles/best_model.pkl')
def run_training_pipeline():
    X_train,X_test,y_train,y_test=load_data()
    best_model=train_and_select(X_train,X_test,y_train,y_test)
    save_model(best_model)
if __name__=="__main__":
    run_training_pipeline()




