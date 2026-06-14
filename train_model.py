import os 
import numpy as np 
import pandas as pd 
import joblib 
from sklearn .model_selection import train_test_split 
from sklearn .ensemble import RandomForestRegressor 
from sklearn .metrics import mean_absolute_error ,mean_squared_error ,r2_score 

def generate_dataset (n_samples =1200 ):
    """
    Generates a synthetic student dataset with realistic relationships between features.
    
    Features:
    - Study_Hours: Hours spent studying per week (1.0 to 20.0)
    - Attendance_Percentage: Percentage of classes attended (50.0 to 100.0)
    - Assignments_Completed: Number of completed assignments out of 10 (0 to 10)
    - Previous_Exam_Score: Score in previous exam (40.0 to 100.0)
    
    Target:
    - Final_Score: Final exam score (0.0 to 100.0)
    """

    np .random .seed (42 )


    study_hours =np .random .uniform (1.0 ,20.0 ,size =n_samples )


    attendance =np .random .normal (80.0 ,12.0 ,size =n_samples )
    attendance =np .clip (attendance ,50.0 ,100.0 )


    assignments =np .random .binomial (n =10 ,p =0.7 ,size =n_samples )


    prev_scores =np .random .normal (68.0 ,12.0 ,size =n_samples )
    prev_scores =np .clip (prev_scores ,40.0 ,100.0 )


    base_score =(
    15.0 +
    1.5 *study_hours +
    0.22 *attendance +
    1.8 *assignments +
    0.32 *prev_scores 
    )


    noise =np .random .normal (0 ,3.0 ,size =n_samples )
    final_score =base_score +noise 


    final_score =np .clip (final_score ,0.0 ,100.0 )


    df =pd .DataFrame ({
    'Study_Hours':np .round (study_hours ,1 ),
    'Attendance_Percentage':np .round (attendance ,1 ),
    'Assignments_Completed':assignments .astype (int ),
    'Previous_Exam_Score':np .round (prev_scores ,1 ),
    'Final_Score':np .round (final_score ,1 )
    })

    return df 

def main ():
    print ("Generating synthetic student performance dataset...")
    df =generate_dataset (n_samples =1200 )


    current_dir =os .path .dirname (os .path .abspath (__file__ ))
    os .makedirs (current_dir ,exist_ok =True )


    dataset_path =os .path .join (current_dir ,'dataset.csv')
    df .to_csv (dataset_path ,index =False )
    print (f"Dataset generated successfully and saved to: {dataset_path}")
    print (f"Dataset shape: {df.shape}")


    X =df .drop (columns =['Final_Score'])
    y =df ['Final_Score']


    X_train ,X_test ,y_train ,y_test =train_test_split (X ,y ,test_size =0.2 ,random_state =42 )

    print ("\nTraining Random Forest Regressor model...")

    model =RandomForestRegressor (
    n_estimators =100 ,
    max_depth =10 ,
    random_state =42 ,
    n_jobs =-1 
    )


    model .fit (X_train ,y_train )


    y_pred =model .predict (X_test )


    mae =mean_absolute_error (y_test ,y_pred )
    rmse =np .sqrt (mean_squared_error (y_test ,y_pred ))
    r2 =r2_score (y_test ,y_pred )

    print ("\n=== Model Training and Evaluation Complete ===")
    print (f"Mean Absolute Error (MAE): {mae:.4f}")
    print (f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    print (f"R-squared (R²) Score: {r2:.4f}")


    model_path =os .path .join (current_dir ,'model.pkl')
    joblib .dump (model ,model_path )
    print (f"Trained model successfully serialized and saved to: {model_path}\n")

if __name__ =="__main__":
    main ()
