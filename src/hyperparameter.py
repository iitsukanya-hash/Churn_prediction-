import  numpy as np
import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import roc_auc_score,classification_report
def run_hyperparameter_tuning():
    # load data 
    X_train=np.load('data/X_train.npy')
    X_test=np.load('data/X_test.npy')
    y_train=np.load('data/y_train.npy')
    y_test=np.load('data/y_test.npy')
    #  models and their params 
    models={
        'Logistic Regression':(
        LogisticRegression(max_iter=1000,random_state=42),
        {'C':[0.01,0.1,1,10]}
        ),
        'Random Forest':(
            RandomForestClassifier(random_state=42),
            {'n_estimators':[100,200],'max_depth':[5,10,None]}
        ),
        'XGBoost':(
            XGBClassifier(eval_metric='logloss',scale_pos_weight=1033/374,random_state=42),
            {'n_estimators':[100,200],'max_depth':[3,5],'learning_rate':[0.05,0.1]}
        )
        }
    best_score=0
    best_model=None
    best_name=''
    for name,(model,params) in models.items():
        print(f"{name}....")
        search=RandomizedSearchCV(model,params,n_iter=10,cv=3,scoring='roc_auc',random_state=42,n_jobs=-1)
        search.fit(X_train,y_train)
        auc=roc_auc_score(y_test,search.best_estimator_.predict_proba(X_test)[:,1])
        print(f"AUC:{auc:.4f}")
        if auc>best_score:
            best_score=auc
            best_model=search.best_estimator_
            best_name=name
    # print result
    print(f"\nbest model:{best_model} (AUC={best_score:.4f})")
    y_pred=best_model.predict(X_test)
    print(classification_report(y_test,y_pred,target_names=['no churn','churn']))
    # save the best model
    joblib.dump(best_model,'models/best_model.pkl')
    print('best model saved- models/best_model.pkl')

if __name__ =="__main__":
    run_hyperparameter_tuning()




