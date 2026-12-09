# Build the Power BI dashboard (about 45 minutes)

I cannot create a .pbix file for you, so this is the recipe. Do it yourself in Power BI Desktop (free).

1. Get Data > Text/CSV: load the four files in this folder. Keep patients_scored.csv as table "Patients".
2. Paste the measures from DAX_measures.txt (Modeling > New measure).
3. Page 1 "Risk patterns": KPI cards (Total Patients, Diabetes Rate, High Risk %); clustered columns of
   Diabetes_Rate by Group from risk_by_group.csv with a slicer on Dimension (AgeGroup, BMICategory, GlucoseBand);
   scatter Glucose vs BMI coloured by Actual; slicers for AgeGroup and BMICategory.
4. Page 2 "Model performance": cards for Precision, Recall, F1 (page filter Split = Test); table from
   model_metrics.csv comparing both models; bar chart of feature_importance.csv (RF_Importance);
   stacked column of Patients count by Risk_Band split by Actual (filter Split = Test).
5. Add a text box on both pages: "Educational model on a public dataset. Not a medical diagnosis."
6. Save as powerbi/diabetes_risk_dashboard.pbix and screenshot both pages into outputs/figures/.
Only after this is done may you list the dashboard on your CV.
